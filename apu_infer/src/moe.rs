//! 3-Tier (`GPU VRAM -> CPU RAM -> NVMe SSD`) Sparse MoE Engine for `apu_infer`.
//!
//! Cold experts stay on NVMe SSD with zero RAM/VRAM footprint until routed, are loaded
//! lock-free via `seek_read` / `read_at` in parallel with `rayon`, and executed via
//! `MoeExpertBackend` (CPU AVX2 today, `M2ApuBackend` tomorrow).

use crate::backend::MoeExpertBackend;
use candle_core::quantized::{ggml_file, gguf_file, GgmlDType, QMatMul, QTensor};
use candle_core::{DType, Device, Result, Tensor};
use candle_nn::{Linear, Module};
use half::{bf16, f16};
use rayon::prelude::*;
use serde::Serialize;
use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fs::File;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::mpsc::{channel, sync_channel};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::Instant;

fn profile_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("APU_PROFILE").is_some())
}

fn force_cpu_decode() -> bool {
    static FORCE: OnceLock<bool> = OnceLock::new();
    *FORCE.get_or_init(|| std::env::var_os("APU_MOE_CPU_DECODE").is_some())
}

fn disable_pinned_staging() -> bool {
    static DISABLE: OnceLock<bool> = OnceLock::new();
    *DISABLE.get_or_init(|| std::env::var_os("APU_PINNED_STAGING").is_none())
}

// ---------------------------------------------------------------------------
// Telemetry
// ---------------------------------------------------------------------------

#[derive(Default)]
pub struct MoeStatsAtomic {
    pub gpu_hits: AtomicU64,
    pub ram_hits: AtomicU64,
    pub ssd_reads: AtomicU64,
    pub ssd_bytes_read: AtomicU64,
    pub router_ns: AtomicU64,
    pub ssd_ns: AtomicU64,
    pub gpu_ns: AtomicU64,
    pub cpu_ns: AtomicU64,
    pub prefetch_issued: AtomicU64,
    pub prefetch_hits: AtomicU64,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct MoeStatsSnapshot {
    pub gpu_hits: u64,
    pub ram_hits: u64,
    pub ssd_reads: u64,
    pub ssd_mb_read: f64,
    pub gpu_experts_resident: usize,
    pub ram_experts_resident: usize,
    pub total_experts: usize,
    #[serde(skip)]
    pub router_ms: f64,
    #[serde(skip)]
    pub ssd_ms: f64,
    #[serde(skip)]
    pub gpu_ms: f64,
    #[serde(skip)]
    pub cpu_ms: f64,
    #[serde(skip)]
    pub prefetch_issued: u64,
    #[serde(skip)]
    pub prefetch_hits: u64,
}

// ---------------------------------------------------------------------------
// Disk Expert Descriptor & Lock-Free Parallel Reader
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct TensorSliceSpec {
    pub dtype: GgmlDType,
    pub base_offset: u64,
    pub out_dim: usize,
    pub in_dim: usize,
    pub expert_bytes: usize,
    pub per_expert_offsets: Option<Arc<Vec<u64>>>,
}

impl TensorSliceSpec {
    pub fn offset_for(&self, expert_id: usize) -> u64 {
        if let Some(offs) = &self.per_expert_offsets {
            offs[expert_id]
        } else {
            self.base_offset + (expert_id as u64) * (self.expert_bytes as u64)
        }
    }

    pub fn from_gguf_info(ct: &gguf_file::Content, name: &str) -> Result<(usize, Self)> {
        let info = ct
            .tensor_infos
            .get(name)
            .ok_or_else(|| candle_core::Error::Msg(format!("missing GGUF tensor: {name}")))?;
        let (num_experts, out_dim, in_dim) = info.shape.dims3()?;
        let elems = out_dim * in_dim;
        let bs = info.ggml_dtype.block_size();
        if !elems.is_multiple_of(bs) {
            candle_core::bail!(
                "expert tensor {name} slice {out_dim}x{in_dim} not divisible by block size {bs}"
            );
        }
        let expert_bytes = elems / bs * info.ggml_dtype.type_size();
        Ok((
            num_experts,
            Self {
                dtype: info.ggml_dtype,
                base_offset: ct.tensor_data_offset.saturating_add(info.offset),
                out_dim,
                in_dim,
                expert_bytes,
                per_expert_offsets: None,
            },
        ))
    }

    pub fn from_gguf_split_experts(
        ct: &gguf_file::Content,
        layer_prefix: &str,
        role: &str,
        num_experts: usize,
    ) -> Result<(usize, Self)> {
        if num_experts == 0 {
            candle_core::bail!("split expert load requested with num_experts=0");
        }
        let name0 = format!("{layer_prefix}.ffn_{role}.0.weight");
        let info0 = ct
            .tensor_infos
            .get(&name0)
            .ok_or_else(|| candle_core::Error::Msg(format!("missing GGUF tensor: {name0}")))?;
        let (out_dim, in_dim) = info0.shape.dims2()?;
        let dtype = info0.ggml_dtype;
        let elems = out_dim * in_dim;
        let bs = dtype.block_size();
        if !elems.is_multiple_of(bs) {
            candle_core::bail!(
                "expert tensor {name0} shape {out_dim}x{in_dim} not divisible by block size {bs}"
            );
        }
        let expert_bytes = elems / bs * dtype.type_size();
        let mut offsets = Vec::with_capacity(num_experts);
        for e in 0..num_experts {
            let name = format!("{layer_prefix}.ffn_{role}.{e}.weight");
            let info = ct
                .tensor_infos
                .get(&name)
                .ok_or_else(|| candle_core::Error::Msg(format!("missing GGUF tensor: {name}")))?;
            if info.ggml_dtype != dtype || info.shape.dims2()? != (out_dim, in_dim) {
                candle_core::bail!(
                    "inconsistent split expert {name}: dtype={:?} shape={:?} != ({:?}, {out_dim}x{in_dim})",
                    info.ggml_dtype,
                    info.shape,
                    dtype
                );
            }
            offsets.push(ct.tensor_data_offset.saturating_add(info.offset));
        }
        Ok((
            num_experts,
            Self {
                dtype,
                base_offset: offsets[0],
                out_dim,
                in_dim,
                expert_bytes,
                per_expert_offsets: Some(Arc::new(offsets)),
            },
        ))
    }

    pub fn from_gguf_layer_role(
        ct: &gguf_file::Content,
        layer_prefix: &str,
        role: &str,
        num_experts: usize,
    ) -> Result<(usize, Self)> {
        let stacked_name = format!("{layer_prefix}.ffn_{role}_exps.weight");
        if ct.tensor_infos.contains_key(&stacked_name) {
            Self::from_gguf_info(ct, &stacked_name)
        } else {
            Self::from_gguf_split_experts(ct, layer_prefix, role, num_experts)
        }
    }
}

#[derive(Clone)]
pub struct LayerExpertDisk {
    pub file: Arc<File>,
    pub gate: TensorSliceSpec,
    pub up: TensorSliceSpec,
    pub down: TensorSliceSpec,
}

impl LayerExpertDisk {
    pub fn expert_bytes(&self) -> usize {
        self.gate.expert_bytes + self.up.expert_bytes + self.down.expert_bytes
    }

    fn load_tensor(
        &self,
        spec: &TensorSliceSpec,
        expert_id: usize,
        dev: &Device,
    ) -> Result<Arc<QTensor>> {
        let offset = spec.offset_for(expert_id);
        let qt = ggml_file::qtensor_from_ggml_reader(
            spec.dtype,
            vec![spec.out_dim, spec.in_dim],
            dev,
            |buf| read_exact_at(&self.file, offset, buf),
        )?;
        Ok(Arc::new(qt))
    }

    fn load_expert(&self, expert_id: usize, dev: &Device) -> Result<ExpertWeights> {
        let g = self.load_tensor(&self.gate, expert_id, dev)?;
        let u = self.load_tensor(&self.up, expert_id, dev)?;
        let d = self.load_tensor(&self.down, expert_id, dev)?;
        Ok(ExpertWeights {
            gate_qt: g.clone(),
            up_qt: u.clone(),
            down_qt: d.clone(),
            gate: QMatMul::from_arc(g)?,
            up: QMatMul::from_arc(u)?,
            down: QMatMul::from_arc(d)?,
        })
    }
}

fn read_exact_at(file: &File, offset: u64, mut buf: &mut [u8]) -> std::io::Result<()> {
    let mut cur = offset;
    while !buf.is_empty() {
        #[cfg(windows)]
        let n = {
            use std::os::windows::fs::FileExt;
            file.seek_read(buf, cur)?
        };
        #[cfg(unix)]
        let n = {
            use std::os::unix::fs::FileExt;
            file.read_at(buf, cur)?
        };
        if n == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "unexpected EOF reading GGUF expert slice",
            ));
        }
        cur += n as u64;
        buf = &mut buf[n..];
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Expert Weights, Background Lookahead Prefetcher & 3-Tier Cache
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct ExpertWeights {
    gate_qt: Arc<QTensor>,
    up_qt: Arc<QTensor>,
    down_qt: Arc<QTensor>,
    gate: QMatMul,
    up: QMatMul,
    down: QMatMul,
}

const PF_QUEUED: u8 = 0;
const PF_READING: u8 = 1;
const PF_READY: u8 = 2;
const PF_CANCELLED: u8 = 3;

struct PrefetchSlot {
    state: AtomicU8,
    result: Mutex<Option<Result<ExpertWeights>>>,
    ready: Condvar,
}

impl PrefetchSlot {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            state: AtomicU8::new(PF_QUEUED),
            result: Mutex::new(None),
            ready: Condvar::new(),
        })
    }

    fn wait(self: Arc<Self>) -> Result<ExpertWeights> {
        let mut guard = self.result.lock().unwrap();
        while guard.is_none() {
            guard = self.ready.wait(guard).unwrap();
        }
        guard.take().unwrap()
    }
}

struct PrefetchJob {
    layer_idx: usize,
    eid: usize,
    disk: LayerExpertDisk,
    slot: Arc<PrefetchSlot>,
}

struct PrefetchQueue {
    jobs: VecDeque<PrefetchJob>,
    min_layer: usize,
    shutdown: bool,
}

struct PrefetchShared {
    queue: Mutex<PrefetchQueue>,
    cv: Condvar,
    slots: Mutex<HashMap<(usize, usize), Arc<PrefetchSlot>>>,
}

enum PrefetchClaim {
    Ready(Result<ExpertWeights>),
    InFlight(Arc<PrefetchSlot>),
    Miss,
}

/// Persistent background NVMe I/O worker pool for cross-layer lookahead expert prefetching.
pub struct MoePrefetcher {
    shared: Arc<PrefetchShared>,
    workers: Vec<std::thread::JoinHandle<()>>,
}

impl MoePrefetcher {
    pub fn new(num_workers: usize) -> Self {
        let num_workers = num_workers.max(1);
        let shared = Arc::new(PrefetchShared {
            queue: Mutex::new(PrefetchQueue {
                jobs: VecDeque::new(),
                min_layer: 0,
                shutdown: false,
            }),
            cv: Condvar::new(),
            slots: Mutex::new(HashMap::new()),
        });
        let mut workers = Vec::with_capacity(num_workers);
        for wid in 0..num_workers {
            let sh = Arc::clone(&shared);
            let handle = std::thread::Builder::new()
                .name(format!("moe-prefetch-{wid}"))
                .spawn(move || {
                    loop {
                        let job = {
                            let mut q = sh.queue.lock().unwrap();
                            loop {
                                if q.shutdown {
                                    return;
                                }
                                if let Some(j) = q.jobs.pop_front() {
                                    if j.layer_idx < q.min_layer {
                                        let _ = j.slot.state.compare_exchange(
                                            PF_QUEUED,
                                            PF_CANCELLED,
                                            Ordering::AcqRel,
                                            Ordering::Acquire,
                                        );
                                        continue;
                                    }
                                    break j;
                                }
                                q = sh.cv.wait(q).unwrap();
                            }
                        };
                        if job
                            .slot
                            .state
                            .compare_exchange(
                                PF_QUEUED,
                                PF_READING,
                                Ordering::AcqRel,
                                Ordering::Acquire,
                            )
                            .is_err()
                        {
                            continue;
                        }
                        let res = job.disk.load_expert(job.eid, &Device::Cpu);
                        {
                            let mut rg = job.slot.result.lock().unwrap();
                            *rg = Some(res);
                        }
                        job.slot.state.store(PF_READY, Ordering::Release);
                        job.slot.ready.notify_all();
                    }
                })
                .expect("spawn moe-prefetch worker");
            workers.push(handle);
        }
        Self { shared, workers }
    }

    pub fn submit(
        &self,
        layer_idx: usize,
        eids: &[usize],
        disk: LayerExpertDisk,
        stats: &MoeStatsAtomic,
    ) {
        if eids.is_empty() {
            return;
        }
        let mut added = Vec::with_capacity(eids.len());
        {
            let mut slots = self.shared.slots.lock().unwrap();
            for &eid in eids {
                if let std::collections::hash_map::Entry::Vacant(ent) = slots.entry((layer_idx, eid))
                {
                    let slot = PrefetchSlot::new();
                    ent.insert(Arc::clone(&slot));
                    added.push(PrefetchJob {
                        layer_idx,
                        eid,
                        disk: disk.clone(),
                        slot,
                    });
                }
            }
        }
        if added.is_empty() {
            return;
        }
        stats
            .prefetch_issued
            .fetch_add(added.len() as u64, Ordering::Relaxed);
        {
            let mut q = self.shared.queue.lock().unwrap();
            for j in added {
                if j.layer_idx >= q.min_layer {
                    q.jobs.push_back(j);
                }
            }
        }
        self.shared.cv.notify_all();
    }

    fn try_claim(&self, layer_idx: usize, eid: usize) -> PrefetchClaim {
        let slot = {
            let mut slots = self.shared.slots.lock().unwrap();
            slots.remove(&(layer_idx, eid))
        };
        let Some(slot) = slot else {
            return PrefetchClaim::Miss;
        };
        let st = slot.state.load(Ordering::Acquire);
        if st == PF_READY {
            let res = slot.result.lock().unwrap().take();
            if let Some(r) = res {
                return PrefetchClaim::Ready(r);
            }
            return PrefetchClaim::Miss;
        }
        if st == PF_QUEUED
            && slot
                .state
                .compare_exchange(PF_QUEUED, PF_CANCELLED, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        {
            return PrefetchClaim::Miss;
        }
        PrefetchClaim::InFlight(slot)
    }

    /// Cancels and drops any queued or completed slots strictly older than `keep_from_layer`.
    pub fn discard_before(&self, keep_from_layer: usize) {
        {
            let mut q = self.shared.queue.lock().unwrap();
            q.min_layer = keep_from_layer;
            while let Some(front) = q.jobs.front() {
                if front.layer_idx < keep_from_layer {
                    let old = q.jobs.pop_front().unwrap();
                    let _ = old.slot.state.compare_exchange(
                        PF_QUEUED,
                        PF_CANCELLED,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    );
                } else {
                    break;
                }
            }
        }
        let mut slots = self.shared.slots.lock().unwrap();
        slots.retain(|&(layer_idx, _), slot| {
            if layer_idx < keep_from_layer {
                let _ = slot.state.compare_exchange(
                    PF_QUEUED,
                    PF_CANCELLED,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                );
                false
            } else {
                true
            }
        });
    }
}

impl Drop for MoePrefetcher {
    fn drop(&mut self) {
        {
            let mut q = self.shared.queue.lock().unwrap();
            q.shutdown = true;
            q.jobs.clear();
        }
        self.shared.cv.notify_all();
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

impl ExpertWeights {
    fn upload_to_device(&self, dev: &Device) -> Result<Self> {
        let upload_one = |qt: &QTensor| -> Result<Arc<QTensor>> {
            let dims = qt.shape().dims().to_vec();
            let raw = qt.data()?;
            let gpu_qt = ggml_file::qtensor_from_ggml(qt.dtype(), raw.as_ref(), dims, dev)?;
            Ok(Arc::new(gpu_qt))
        };
        let g = upload_one(&self.gate_qt)?;
        let u = upload_one(&self.up_qt)?;
        let d = upload_one(&self.down_qt)?;
        Ok(Self {
            gate_qt: g.clone(),
            up_qt: u.clone(),
            down_qt: d.clone(),
            gate: QMatMul::from_arc(g)?,
            up: QMatMul::from_arc(u)?,
            down: QMatMul::from_arc(d)?,
        })
    }

    fn forward_gpu(&self, x: &Tensor) -> Result<Tensor> {
        let g = self.gate.forward(x)?;
        let u = self.up.forward(x)?;
        self.down.forward(&(candle_nn::ops::silu(&g)? * u)?)
    }
}

#[cfg(feature = "cuda")]
mod cuda_staging {
    use super::{ExpertWeights, LayerExpertDisk, TieredMoeLayer};
    use candle_core::cuda_backend::cudarc::driver::{
        result, sys, CudaContext, CudaEvent, CudaStream,
    };
    use candle_core::cuda_backend::WrapErr;
    use candle_core::quantized::{ggml_file, GgmlDType, QMatMul, QTensor};
    use candle_core::{Device, Result, Tensor};
    use std::collections::BTreeMap;
    use std::sync::Arc;

    struct PinnedHostBuf {
        ptr: *mut u8,
        len: usize,
        ctx: Arc<CudaContext>,
    }

    unsafe impl Send for PinnedHostBuf {}

    impl PinnedHostBuf {
        fn new(ctx: Arc<CudaContext>, len: usize) -> Result<Self> {
            ctx.bind_to_thread().w()?;
            let ptr = unsafe { result::malloc_host(len.max(1), 0) }.w()? as *mut u8;
            Ok(Self { ptr, len, ctx })
        }

        #[inline]
        fn as_slice(&self) -> &[u8] {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }

        #[inline]
        fn as_mut_slice(&mut self) -> &mut [u8] {
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }

    impl Drop for PinnedHostBuf {
        fn drop(&mut self) {
            let _ = self.ctx.bind_to_thread();
            if !self.ptr.is_null() {
                unsafe {
                    let _ = result::free_host(self.ptr as *mut std::ffi::c_void);
                }
                self.ptr = std::ptr::null_mut();
            }
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    struct StagingLayout {
        gate: (GgmlDType, usize, usize, usize),
        up: (GgmlDType, usize, usize, usize),
        down: (GgmlDType, usize, usize, usize),
    }

    impl StagingLayout {
        fn from_disk(disk: &LayerExpertDisk) -> Self {
            Self {
                gate: (
                    disk.gate.dtype,
                    disk.gate.out_dim,
                    disk.gate.in_dim,
                    disk.gate.expert_bytes,
                ),
                up: (
                    disk.up.dtype,
                    disk.up.out_dim,
                    disk.up.in_dim,
                    disk.up.expert_bytes,
                ),
                down: (
                    disk.down.dtype,
                    disk.down.out_dim,
                    disk.down.in_dim,
                    disk.down.expert_bytes,
                ),
            }
        }

        fn supports_raw_qtensor(&self) -> bool {
            let is_q = |dt: GgmlDType| !matches!(dt, GgmlDType::F32 | GgmlDType::F16 | GgmlDType::BF16);
            is_q(self.gate.0) && is_q(self.up.0) && is_q(self.down.0)
        }
    }

    struct StagingSlot {
        gpu: ExpertWeights,
        gate_ptr: sys::CUdeviceptr,
        up_ptr: sys::CUdeviceptr,
        down_ptr: sys::CUdeviceptr,
        pinned: PinnedHostBuf,
        gate_bytes: usize,
        up_bytes: usize,
        down_bytes: usize,
        h2d_done: Option<CudaEvent>,
    }

    /// Reusable 2-slot pinned-host single-stream staging buffer for CUDA MoE experts.
    /// Eliminates per-expert `cuMemAllocAsync`/`cuMemFreeAsync` and cross-stream WDDM waits.
    pub struct CudaExpertStaging {
        layout: Option<StagingLayout>,
        slots: Vec<StagingSlot>,
        stream: Option<Arc<CudaStream>>,
    }

    impl CudaExpertStaging {
        pub fn new() -> Self {
            Self {
                layout: None,
                slots: Vec::with_capacity(2),
                stream: None,
            }
        }

        fn sync_and_clear(&mut self) {
            if let Some(s) = &self.stream {
                let _ = s.synchronize();
            }
            self.slots.clear();
            self.layout = None;
        }

        pub fn ensure_layout(&mut self, disk: &LayerExpertDisk, dev: &Device) -> Result<bool> {
            if cfg!(not(test)) && super::disable_pinned_staging() {
                return Ok(false);
            }
            let Device::Cuda(cuda_dev) = dev else {
                return Ok(false);
            };
            let wanted = StagingLayout::from_disk(disk);
            if !wanted.supports_raw_qtensor() {
                return Ok(false);
            }
            if self.layout == Some(wanted) && self.slots.len() == 2 {
                return Ok(true);
            }

            self.sync_and_clear();

            let stream = cuda_dev.cuda_stream();
            let ctx = stream.context().clone();

            let alloc_qt = |dt: GgmlDType, out_d: usize, in_d: usize, bytes: usize| -> Result<Arc<QTensor>> {
                let zeros = vec![0u8; bytes];
                Ok(Arc::new(ggml_file::qtensor_from_ggml(
                    dt,
                    &zeros,
                    vec![out_d, in_d],
                    dev,
                )?))
            };

            let mut new_slots = Vec::with_capacity(2);
            for _ in 0..2 {
                let g_qt = alloc_qt(wanted.gate.0, wanted.gate.1, wanted.gate.2, wanted.gate.3)?;
                let u_qt = alloc_qt(wanted.up.0, wanted.up.1, wanted.up.2, wanted.up.3)?;
                let d_qt = alloc_qt(wanted.down.0, wanted.down.1, wanted.down.2, wanted.down.3)?;
                let gpu = ExpertWeights {
                    gate_qt: g_qt.clone(),
                    up_qt: u_qt.clone(),
                    down_qt: d_qt.clone(),
                    gate: QMatMul::from_arc(g_qt.clone())?,
                    up: QMatMul::from_arc(u_qt.clone())?,
                    down: QMatMul::from_arc(d_qt.clone())?,
                };
                if !matches!(
                    (&gpu.gate, &gpu.up, &gpu.down),
                    (QMatMul::QTensor(_), QMatMul::QTensor(_), QMatMul::QTensor(_))
                ) {
                    return Ok(false);
                }
                let gate_ptr = g_qt.device_ptr()? as usize as sys::CUdeviceptr;
                let up_ptr = u_qt.device_ptr()? as usize as sys::CUdeviceptr;
                let down_ptr = d_qt.device_ptr()? as usize as sys::CUdeviceptr;
                let total_bytes = wanted.gate.3 + wanted.up.3 + wanted.down.3;
                let pinned = PinnedHostBuf::new(Arc::clone(&ctx), total_bytes)?;
                new_slots.push(StagingSlot {
                    gpu,
                    gate_ptr,
                    up_ptr,
                    down_ptr,
                    pinned,
                    gate_bytes: wanted.gate.3,
                    up_bytes: wanted.up.3,
                    down_bytes: wanted.down.3,
                    h2d_done: None,
                });
            }

            self.slots = new_slots;
            self.stream = Some(stream);
            self.layout = Some(wanted);
            Ok(true)
        }

        pub(super) fn run_slot(
            &mut self,
            slot_idx: usize,
            cpu_w: &ExpertWeights,
            pairs: &[(usize, f32)],
            xs_2d: &Tensor,
            acc_gpu: &mut Tensor,
            n_tok: usize,
            dev: &Device,
        ) -> Result<()> {
            let stream = self
                .stream
                .as_ref()
                .ok_or_else(|| candle_core::Error::Msg("CudaExpertStaging stream missing".into()))?;
            stream.context().bind_to_thread().w()?;
            let slot = &mut self.slots[slot_idx];
            if let Some(ev) = slot.h2d_done.take() {
                ev.synchronize().w()?;
            }

            let g_src = cpu_w.gate_qt.data()?;
            let u_src = cpu_w.up_qt.data()?;
            let d_src = cpu_w.down_qt.data()?;
            let g_len = slot.gate_bytes;
            let u_len = slot.up_bytes;
            let d_len = slot.down_bytes;
            if g_src.len() != g_len || u_src.len() != u_len || d_src.len() != d_len {
                candle_core::bail!(
                    "staged expert size mismatch: ({}, {}, {}) != ({}, {}, {})",
                    g_src.len(),
                    u_src.len(),
                    d_src.len(),
                    g_len,
                    u_len,
                    d_len
                );
            }

            {
                let dst = slot.pinned.as_mut_slice();
                dst[..g_len].copy_from_slice(g_src.as_ref());
                dst[g_len..g_len + u_len].copy_from_slice(u_src.as_ref());
                dst[g_len + u_len..g_len + u_len + d_len].copy_from_slice(d_src.as_ref());
            }

            let raw_stream = stream.cu_stream();
            let src = slot.pinned.as_slice();
            unsafe {
                result::memcpy_htod_async(slot.gate_ptr, &src[..g_len], raw_stream).w()?;
                result::memcpy_htod_async(slot.up_ptr, &src[g_len..g_len + u_len], raw_stream).w()?;
                result::memcpy_htod_async(
                    slot.down_ptr,
                    &src[g_len + u_len..g_len + u_len + d_len],
                    raw_stream,
                )
                .w()?;
            }
            slot.h2d_done = Some(
                stream
                    .record_event(Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING))
                    .w()?,
            );
            TieredMoeLayer::run_single_gpu_expert(&slot.gpu, pairs, xs_2d, acc_gpu, n_tok, dev)?;
            Ok(())
        }

        pub(super) fn run_ping_pong_batch(
            &mut self,
            items: &[(usize, &ExpertWeights)],
            expert_groups: &BTreeMap<usize, Vec<(usize, f32)>>,
            xs_2d: &Tensor,
            acc_gpu: &mut Tensor,
            n_tok: usize,
            dev: &Device,
        ) -> Result<()> {
            for (i, &(eid, cpu_w)) in items.iter().enumerate() {
                self.run_slot(i & 1, cpu_w, &expert_groups[&eid], xs_2d, acc_gpu, n_tok, dev)?;
            }
            Ok(())
        }
    }

    impl Default for CudaExpertStaging {
        fn default() -> Self {
            Self::new()
        }
    }

    impl Drop for CudaExpertStaging {
        fn drop(&mut self) {
            self.sync_and_clear();
        }
    }
}

#[cfg(feature = "cuda")]
pub use cuda_staging::CudaExpertStaging;

#[cfg(not(feature = "cuda"))]
#[derive(Default)]
pub struct CudaExpertStaging;

#[cfg(not(feature = "cuda"))]
impl CudaExpertStaging {
    pub fn new() -> Self {
        Self
    }
}

struct CachedExpert {
    weights: ExpertWeights,
    last_used: u64,
    hits: u64,
}

pub struct DenseMlp {
    pub gate: QMatMul,
    pub up: QMatMul,
    pub down: QMatMul,
}

impl Module for DenseMlp {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let w1 = self.gate.forward(xs)?;
        let w3 = self.up.forward(xs)?;
        self.down.forward(&(candle_nn::ops::silu(&w1)? * w3)?)
    }
}

pub struct TieredMoeLayer {
    gate: Linear,
    shared_expert: Option<DenseMlp>,
    shared_gate: Option<Linear>,
    num_experts: usize,
    num_experts_per_tok: usize,
    norm_topk_prob: bool,
    disk: LayerExpertDisk,

    max_gpu_experts: usize,
    max_ram_experts: usize,
    gpu_cache: HashMap<usize, CachedExpert>,
    ram_cache: HashMap<usize, CachedExpert>,
    freq: Vec<u64>,
    step: u64,
    stats: Arc<MoeStatsAtomic>,
}

impl TieredMoeLayer {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        gate: Linear,
        shared_expert: Option<DenseMlp>,
        shared_gate: Option<Linear>,
        num_experts: usize,
        num_experts_per_tok: usize,
        norm_topk_prob: bool,
        disk: LayerExpertDisk,
        max_gpu_experts: usize,
        max_ram_experts: usize,
        stats: Arc<MoeStatsAtomic>,
    ) -> Self {
        Self {
            gate,
            shared_expert,
            shared_gate,
            num_experts,
            num_experts_per_tok,
            norm_topk_prob,
            disk,
            max_gpu_experts,
            max_ram_experts,
            gpu_cache: HashMap::with_capacity(max_gpu_experts),
            ram_cache: HashMap::with_capacity(max_ram_experts),
            freq: vec![0u64; num_experts],
            step: 0,
            stats,
        }
    }

    pub fn resident_counts(&self) -> (usize, usize, usize) {
        (self.gpu_cache.len(), self.ram_cache.len(), self.num_experts)
    }

    pub fn expert_bytes(&self) -> usize {
        self.disk.expert_bytes()
    }

    pub fn num_experts(&self) -> usize {
        self.num_experts
    }

    pub fn num_experts_per_tok(&self) -> usize {
        self.num_experts_per_tok
    }

    pub fn max_gpu_experts(&self) -> usize {
        self.max_gpu_experts
    }

    pub fn gate_logits(&self, xs_2d: &Tensor) -> Result<Tensor> {
        self.gate.forward(xs_2d)
    }

    pub fn disk_clone(&self) -> LayerExpertDisk {
        self.disk.clone()
    }

    /// Selects up to `max_prefetch` top-K routed experts absent from both GPU and RAM caches.
    pub fn predict_cold_topk(&self, logits_1d: &[f32], max_prefetch: usize) -> Vec<usize> {
        if max_prefetch == 0 || logits_1d.len() < self.num_experts {
            return Vec::new();
        }
        let k = self.num_experts_per_tok.min(self.num_experts);
        let mut idx_buf: Vec<(usize, f32)> = logits_1d[..self.num_experts]
            .iter()
            .copied()
            .enumerate()
            .collect();
        if k < self.num_experts {
            idx_buf.select_nth_unstable_by(k, |a, b| b.1.total_cmp(&a.1));
        }
        let topk = &mut idx_buf[..k];
        topk.sort_by(|a, b| b.1.total_cmp(&a.1));
        topk.iter()
            .map(|&(eid, _)| eid)
            .filter(|eid| !self.gpu_cache.contains_key(eid) && !self.ram_cache.contains_key(eid))
            .take(max_prefetch)
            .collect()
    }

    /// Expands `max_gpu_experts` up to `new_max_gpu` and immediately promotes hottest RAM experts.
    pub fn expand_gpu_budget_and_promote(
        &mut self,
        new_max_gpu: usize,
        dev: &Device,
    ) -> Result<usize> {
        if !dev.is_cuda() {
            return Ok(0);
        }
        let target = new_max_gpu.min(self.num_experts).max(self.max_gpu_experts);
        self.max_gpu_experts = target;
        if self.gpu_cache.capacity() < target {
            self.gpu_cache.reserve(target - self.gpu_cache.capacity());
        }
        let mut promoted = 0usize;
        while self.gpu_cache.len() < self.max_gpu_experts && !self.ram_cache.is_empty() {
            let Some(best_eid) = self
                .ram_cache
                .iter()
                .max_by_key(|(_, v)| (v.hits, v.last_used))
                .map(|(&eid, _)| eid)
            else {
                break;
            };
            let entry = self.ram_cache.remove(&best_eid).unwrap();
            let gpu_w = entry.weights.upload_to_device(dev)?;
            let hits = entry.hits.max(self.freq[best_eid]);
            self.gpu_cache.insert(
                best_eid,
                CachedExpert {
                    weights: gpu_w,
                    last_used: self.step,
                    hits,
                },
            );
            promoted += 1;
        }
        Ok(promoted)
    }

    /// Compresses prefill-skewed expert hit counters down to `[1..=4]` so Decode-only experts
    /// can trigger GPU promotion hysteresis (`f >= 4 && f > victim_hits + 2`) in a few steps.
    pub fn normalize_freq_for_decode(&mut self) {
        let max_f = self.freq.iter().copied().max().unwrap_or(0);
        if max_f <= 4 {
            return;
        }
        for f in &mut self.freq {
            if *f > 0 {
                *f = 1 + ((*f * 3) / max_f).min(3);
            }
        }
        for (&eid, entry) in self.gpu_cache.iter_mut() {
            entry.hits = self.freq[eid];
        }
        for (&eid, entry) in self.ram_cache.iter_mut() {
            entry.hits = self.freq[eid];
        }
    }

    pub fn set_cache_limits(&mut self, max_gpu_experts: usize, max_ram_experts: usize) {
        self.max_gpu_experts = max_gpu_experts.min(self.num_experts);
        self.max_ram_experts = max_ram_experts.min(self.num_experts);
        if self.gpu_cache.capacity() < self.max_gpu_experts {
            self.gpu_cache
                .reserve(self.max_gpu_experts - self.gpu_cache.capacity());
        }
        if self.ram_cache.capacity() < self.max_ram_experts {
            self.ram_cache
                .reserve(self.max_ram_experts - self.ram_cache.capacity());
        }
    }

    fn find_gpu_victim(&self) -> Option<(usize, u64)> {
        self.gpu_cache
            .iter()
            .filter(|(_, v)| v.last_used < self.step)
            .min_by_key(|(_, v)| (v.hits, v.last_used))
            .map(|(&k, v)| (k, v.hits))
    }

    fn insert_ram_with_lru(&mut self, eid: usize, entry: CachedExpert) {
        if self.max_ram_experts == 0 || self.gpu_cache.contains_key(&eid) {
            return;
        }
        if !self.ram_cache.contains_key(&eid) && self.ram_cache.len() >= self.max_ram_experts {
            if let Some((victim, victim_hits, victim_last)) = self
                .ram_cache
                .iter()
                .min_by_key(|(_, v)| (v.hits, v.last_used))
                .map(|(&k, v)| (k, v.hits, v.last_used))
            {
                if entry.hits < victim_hits && self.step.saturating_sub(victim_last) < 64 {
                    return;
                }
                self.ram_cache.remove(&victim);
            }
        }
        self.ram_cache.insert(eid, entry);
    }

    fn maybe_promote_to_gpu(
        &mut self,
        eid: usize,
        cpu_weights: &ExpertWeights,
        dev: &Device,
    ) -> Result<bool> {
        if !dev.is_cuda() || self.max_gpu_experts == 0 {
            return Ok(false);
        }
        if self.gpu_cache.contains_key(&eid) {
            return Ok(true);
        }
        let f = self.freq[eid];
        if self.gpu_cache.len() < self.max_gpu_experts {
            let gpu_w = cpu_weights.upload_to_device(dev)?;
            self.gpu_cache.insert(
                eid,
                CachedExpert {
                    weights: gpu_w,
                    last_used: self.step,
                    hits: f,
                },
            );
            self.ram_cache.remove(&eid);
            return Ok(true);
        }
        if let Some((victim_id, victim_hits)) = self.find_gpu_victim() {
            if f >= 4 && f > victim_hits.saturating_add(2) {
                self.gpu_cache.remove(&victim_id);
                let gpu_w = cpu_weights.upload_to_device(dev)?;
                self.gpu_cache.insert(
                    eid,
                    CachedExpert {
                        weights: gpu_w,
                        last_used: self.step,
                        hits: f,
                    },
                );
                self.ram_cache.remove(&eid);
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn run_single_gpu_expert(
        weights: &ExpertWeights,
        pairs: &[(usize, f32)],
        xs_2d: &Tensor,
        acc_gpu: &mut Tensor,
        n_tok: usize,
        dev: &Device,
    ) -> Result<()> {
        if n_tok == 1 {
            let w = pairs[0].1 as f64;
            let out = (weights.forward_gpu(xs_2d)? * w)?;
            *acc_gpu = (&*acc_gpu + out)?;
            return Ok(());
        }
        for chunk in pairs.chunks(2048) {
            let toks: Vec<u32> = chunk.iter().map(|&(t, _)| t as u32).collect();
            let ws: Vec<f32> = chunk.iter().map(|&(_, w)| w).collect();
            let m = toks.len();
            let idx_t = Tensor::from_slice(&toks, m, dev)?;
            let inp = xs_2d.index_select(&idx_t, 0)?;
            let raw_out = weights.forward_gpu(&inp)?;

            let mut fused_ok = false;
            #[cfg(feature = "cuda")]
            if dev.is_cuda() {
                let raw_contig = raw_out.contiguous()?;
                let w_f32 = Tensor::from_slice(&ws, m, dev)?;
                fused_ok = crate::cuda_sandwich::try_weighted_index_add_inplace(
                    acc_gpu,
                    &idx_t,
                    &raw_contig,
                    &w_f32,
                )?;
            }
            if !fused_ok {
                let w_t = match xs_2d.dtype() {
                    DType::BF16 => {
                        let ws16: Vec<bf16> = ws.iter().map(|&x| bf16::from_f32(x)).collect();
                        Tensor::from_vec(ws16, (m, 1), dev)?
                    }
                    DType::F16 => {
                        let ws16: Vec<f16> = ws.iter().map(|&x| f16::from_f32(x)).collect();
                        Tensor::from_vec(ws16, (m, 1), dev)?
                    }
                    _ => Tensor::from_slice(&ws, (m, 1), dev)?,
                };
                let weighted = raw_out.broadcast_mul(&w_t)?;
                *acc_gpu = acc_gpu.index_add(&idx_t, &weighted, 0)?;
            }
        }
        Ok(())
    }

    fn enqueue_gpu_experts(
        gpu_exec_ids: &[usize],
        gpu_cache: &HashMap<usize, CachedExpert>,
        expert_groups: &BTreeMap<usize, Vec<(usize, f32)>>,
        xs_2d: &Tensor,
        acc_gpu: &mut Tensor,
        n_tok: usize,
        dev: &Device,
    ) -> Result<()> {
        for &eid in gpu_exec_ids {
            let pairs = &expert_groups[&eid];
            let entry = &gpu_cache[&eid];
            Self::run_single_gpu_expert(&entry.weights, pairs, xs_2d, acc_gpu, n_tok, dev)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments, dead_code)]
    fn exec_and_cache_ssd_expert_gpu(
        &mut self,
        eid: usize,
        cpu_w: ExpertWeights,
        expert_groups: &BTreeMap<usize, Vec<(usize, f32)>>,
        xs_2d: &Tensor,
        acc_gpu: &mut Tensor,
        step: u64,
        dev: &Device,
    ) -> Result<()> {
        if self.maybe_promote_to_gpu(eid, &cpu_w, dev)? {
            let w_ref = &self.gpu_cache[&eid].weights;
            Self::run_single_gpu_expert(w_ref, &expert_groups[&eid], xs_2d, acc_gpu, 1, dev)?;
        } else {
            let gpu_w = cpu_w.upload_to_device(dev)?;
            Self::run_single_gpu_expert(&gpu_w, &expert_groups[&eid], xs_2d, acc_gpu, 1, dev)?;
            drop(gpu_w);
            if self.max_ram_experts > 0 {
                let hits = self.freq[eid];
                self.insert_ram_with_lru(
                    eid,
                    CachedExpert {
                        weights: cpu_w,
                        last_used: step,
                        hits,
                    },
                );
            }
        }
        Ok(())
    }

    pub fn forward(&mut self, xs: &Tensor, backend: &dyn MoeExpertBackend) -> Result<Tensor> {
        self.forward_impl(xs, None, None, 0, None, None, backend)
    }

    /// Decode entry point supporting optional batched lookahead logits and background `MoePrefetcher`.
    pub fn forward_decode_with_prefetch(
        &mut self,
        xs: &Tensor,
        precomputed_logits_1d: Option<&[f32]>,
        layer_idx: usize,
        prefetcher: Option<&MoePrefetcher>,
        backend: &dyn MoeExpertBackend,
    ) -> Result<Tensor> {
        self.forward_impl(
            xs,
            None,
            precomputed_logits_1d,
            layer_idx,
            prefetcher,
            None,
            backend,
        )
    }

    /// Staged Decode entry point reusing pinned-host + async copy-stream buffers across layers.
    pub fn forward_decode_with_prefetch_staged(
        &mut self,
        xs: &Tensor,
        precomputed_logits_1d: Option<&[f32]>,
        layer_idx: usize,
        prefetcher: Option<&MoePrefetcher>,
        staging: Option<&mut CudaExpertStaging>,
        backend: &dyn MoeExpertBackend,
    ) -> Result<Tensor> {
        self.forward_impl(
            xs,
            None,
            precomputed_logits_1d,
            layer_idx,
            prefetcher,
            staging,
            backend,
        )
    }

    /// Computes MoE FFN and adds it into `residual` (`xs` and `residual` must share `(batch, seq, hidden)` shape).
    /// May update `residual` in-place via fused CUDA scatter when contiguous and unaliased.
    pub fn forward_into_residual(
        &mut self,
        xs: &Tensor,
        residual: Tensor,
        backend: &dyn MoeExpertBackend,
    ) -> Result<Tensor> {
        self.forward_impl(xs, Some(residual), None, 0, None, None, backend)
    }

    /// Staged residual-accumulating Prefill entry point reusing pinned-host + async copy-stream buffers.
    pub fn forward_into_residual_staged(
        &mut self,
        xs: &Tensor,
        residual: Tensor,
        staging: Option<&mut CudaExpertStaging>,
        backend: &dyn MoeExpertBackend,
    ) -> Result<Tensor> {
        self.forward_impl(xs, Some(residual), None, 0, None, staging, backend)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_impl(
        &mut self,
        xs: &Tensor,
        residual: Option<Tensor>,
        precomputed_logits_1d: Option<&[f32]>,
        layer_idx: usize,
        prefetcher: Option<&MoePrefetcher>,
        mut staging: Option<&mut CudaExpertStaging>,
        backend: &dyn MoeExpertBackend,
    ) -> Result<Tensor> {
        let (batch, seq_len, hidden_dim) = xs.dims3()?;
        let dev = xs.device();
        let in_dtype = xs.dtype();
        let xs_2d = xs.reshape((batch * seq_len, hidden_dim))?.contiguous()?;
        let n_tok = batch * seq_len;

        let prof = profile_enabled();
        let t_router0 = prof.then(Instant::now);

        // 1. Router probabilities (reuse pre-computed host logits when lookahead batch already D2H'd them)
        let routing_host: Vec<f32> = if n_tok == 1 {
            if let Some(raw) = precomputed_logits_1d {
                let slice = &raw[..self.num_experts];
                let max_l = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut probs = Vec::with_capacity(self.num_experts);
                let mut sum = 0.0f32;
                for &v in slice {
                    let e = (v - max_l).exp();
                    sum += e;
                    probs.push(e);
                }
                if sum > 0.0 {
                    let inv = 1.0 / sum;
                    for p in &mut probs {
                        *p *= inv;
                    }
                }
                probs
            } else {
                let router_logits = self.gate.forward(&xs_2d)?;
                let routing_weights =
                    candle_nn::ops::softmax_last_dim(&router_logits.to_dtype(DType::F32)?)?;
                routing_weights.flatten_all()?.to_vec1::<f32>()?
            }
        } else {
            let router_logits = self.gate.forward(&xs_2d)?;
            let routing_weights =
                candle_nn::ops::softmax_last_dim(&router_logits.to_dtype(DType::F32)?)?;
            routing_weights.flatten_all()?.to_vec1::<f32>()?
        };

        // 2. Top-K selection & expert grouping on CPU (parallel for large batches)
        let k = self.num_experts_per_tok.min(self.num_experts);
        let mut expert_groups: BTreeMap<usize, Vec<(usize, f32)>> = BTreeMap::new();
        if n_tok >= 512 {
            let num_exp = self.num_experts;
            let norm_topk = self.norm_topk_prob;
            let per_tok: Vec<Vec<(usize, f32)>> = (0..n_tok)
                .into_par_iter()
                .map_init(
                    || Vec::with_capacity(num_exp),
                    |idx_buf, t| {
                        let row = &routing_host[t * num_exp..(t + 1) * num_exp];
                        idx_buf.clear();
                        for (e, &w) in row.iter().enumerate() {
                            idx_buf.push((e, w));
                        }
                        if k < num_exp {
                            idx_buf.select_nth_unstable_by(k, |a, b| b.1.total_cmp(&a.1));
                        }
                        let topk = &mut idx_buf[..k];
                        if norm_topk {
                            let sum: f32 = topk.iter().map(|x| x.1).sum();
                            if sum > 0.0 {
                                let inv = 1.0 / sum;
                                for item in topk.iter_mut() {
                                    item.1 *= inv;
                                }
                            }
                        }
                        topk.to_vec()
                    },
                )
                .collect();
            for (t, topk) in per_tok.into_iter().enumerate() {
                for (eid, w) in topk {
                    expert_groups.entry(eid).or_default().push((t, w));
                }
            }
        } else {
            let mut idx_buf: Vec<(usize, f32)> = Vec::with_capacity(self.num_experts);
            for t in 0..n_tok {
                let row = &routing_host[t * self.num_experts..(t + 1) * self.num_experts];
                idx_buf.clear();
                for (e, &w) in row.iter().enumerate() {
                    idx_buf.push((e, w));
                }
                if k < self.num_experts {
                    idx_buf.select_nth_unstable_by(k, |a, b| b.1.total_cmp(&a.1));
                }
                let topk = &mut idx_buf[..k];
                if self.norm_topk_prob {
                    let sum: f32 = topk.iter().map(|x| x.1).sum();
                    if sum > 0.0 {
                        let inv = 1.0 / sum;
                        for item in topk.iter_mut() {
                            item.1 *= inv;
                        }
                    }
                }
                for &(eid, w) in topk.iter() {
                    expert_groups.entry(eid).or_default().push((t, w));
                }
            }
        }

        // 3. Classify into Tier 1 (GPU), Tier 2 (RAM), Tier 3 (SSD miss)
        if let Some(t0) = t_router0 {
            self.stats
                .router_ns
                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        self.step += 1;
        if self.step % 256 == 0 {
            for f in &mut self.freq {
                *f >>= 1;
            }
            for entry in self.gpu_cache.values_mut() {
                entry.hits >>= 1;
            }
            for entry in self.ram_cache.values_mut() {
                entry.hits >>= 1;
            }
        }
        let step = self.step;
        let use_gpu_stream = n_tok > 1 && dev.is_cuda();

        let mut acc_gpu = if let Some(res) = residual {
            let r2d = res.reshape((n_tok, hidden_dim))?;
            let shares = r2d.id() == xs_2d.id() || {
                let (sr, _) = r2d.storage_and_layout();
                let (sx, _) = xs_2d.storage_and_layout();
                std::ptr::eq(&*sr as *const _, &*sx as *const _)
            };
            if shares {
                (&r2d * 1.0)?
            } else {
                r2d.contiguous()?
            }
        } else {
            Tensor::zeros((n_tok, hidden_dim), in_dtype, dev)?
        };

        if use_gpu_stream {
            let mut gpu_exec_ids: Vec<usize> = Vec::new();
            let mut ram_hit_ids: Vec<usize> = Vec::new();
            let mut ssd_miss_ids: Vec<usize> = Vec::new();

            for (&eid, pairs) in &expert_groups {
                let freq_inc = ((pairs.len() as u64) + 31) / 32;
                self.freq[eid] = self.freq[eid].saturating_add(freq_inc);
                if let Some(entry) = self.gpu_cache.get_mut(&eid) {
                    entry.last_used = step;
                    entry.hits = entry.hits.saturating_add(freq_inc);
                    self.stats.gpu_hits.fetch_add(1, Ordering::Relaxed);
                    gpu_exec_ids.push(eid);
                } else if let Some(entry) = self.ram_cache.get_mut(&eid) {
                    entry.last_used = step;
                    entry.hits = entry.hits.saturating_add(freq_inc);
                    self.stats.ram_hits.fetch_add(1, Ordering::Relaxed);
                    ram_hit_ids.push(eid);
                } else {
                    ssd_miss_ids.push(eid);
                }
            }

            // Pre-plan GPU/RAM promotion targets by descending popularity, then read SSD sequentially
            let mut ranked: Vec<usize> = ram_hit_ids
                .iter()
                .copied()
                .chain(ssd_miss_ids.iter().copied())
                .collect();
            ranked.sort_by_key(|&eid| Reverse((self.freq[eid], expert_groups[&eid].len())));
            let want_gpu: HashSet<usize> = ranked
                .iter()
                .copied()
                .take(self.max_gpu_experts)
                .collect();
            let want_ram: HashSet<usize> = ranked
                .iter()
                .copied()
                .take(self.max_gpu_experts + self.max_ram_experts)
                .collect();

            ram_hit_ids.sort_by_key(|&eid| Reverse((self.freq[eid], expert_groups[&eid].len())));
            ssd_miss_ids.sort_unstable();

            #[cfg(feature = "cuda")]
            let use_staging = match staging.as_deref_mut() {
                Some(st) => st.ensure_layout(&self.disk, dev)?,
                None => false,
            };
            #[cfg(not(feature = "cuda"))]
            let use_staging = false;

            if use_staging {
                #[cfg(feature = "cuda")]
                {
                    let st = staging.as_deref_mut().unwrap();
                    let mut transient_ram: Vec<(usize, ExpertWeights)> = Vec::new();
                    for eid in ram_hit_ids {
                        let cpu_w = self.ram_cache[&eid].weights.clone();
                        if want_gpu.contains(&eid) && self.maybe_promote_to_gpu(eid, &cpu_w, dev)? {
                            gpu_exec_ids.push(eid);
                        } else {
                            transient_ram.push((eid, cpu_w));
                        }
                    }
                    // Execute GPU-resident & shared experts immediately on CUDA
                    let t_gpu0 = prof.then(Instant::now);
                    Self::enqueue_gpu_experts(
                        &gpu_exec_ids,
                        &self.gpu_cache,
                        &expert_groups,
                        &xs_2d,
                        &mut acc_gpu,
                        n_tok,
                        dev,
                    )?;
                    if let Some(shared) = &self.shared_expert {
                        let mut s_out = shared.forward(&xs_2d)?;
                        if let Some(sg) = &self.shared_gate {
                            let g = candle_nn::ops::sigmoid(&sg.forward(&xs_2d)?)?;
                            s_out = s_out.broadcast_mul(&g)?;
                        }
                        acc_gpu = (acc_gpu + s_out)?;
                    }
                    let ram_refs: Vec<(usize, &ExpertWeights)> =
                        transient_ram.iter().map(|(eid, w)| (*eid, w)).collect();
                    st.run_ping_pong_batch(
                        &ram_refs,
                        &expert_groups,
                        &xs_2d,
                        &mut acc_gpu,
                        n_tok,
                        dev,
                    )?;
                    if let Some(t0) = t_gpu0 {
                        self.stats
                            .gpu_ns
                            .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }

                    // Tier 3 (NVMe SSD) -> double-buffered sequential SSD-to-GPU staged pipeline
                    if !ssd_miss_ids.is_empty() {
                        let t_tier3_0 = prof.then(Instant::now);
                        let mut tier3_gpu_ns = 0u64;
                        let (tx, rx) = sync_channel::<Vec<(usize, Result<ExpertWeights>)>>(3);
                        let disk = self.disk.clone();
                        let bytes_per_exp = disk.expert_bytes() as u64;
                        let stats = Arc::clone(&self.stats);
                        let mut loop_res: Result<()> = Ok(());
                        std::thread::scope(|s| {
                            let miss_ref = &ssd_miss_ids;
                            s.spawn(move || {
                                for chunk in miss_ref.chunks(8) {
                                    let batch: Vec<(usize, Result<ExpertWeights>)> = chunk
                                        .par_iter()
                                        .map(|&eid| (eid, disk.load_expert(eid, &Device::Cpu)))
                                        .collect();
                                    if tx.send(batch).is_err() {
                                        break;
                                    }
                                }
                                drop(tx);
                            });
                            for batch in &rx {
                                stats.ssd_reads.fetch_add(batch.len() as u64, Ordering::Relaxed);
                                stats
                                    .ssd_bytes_read
                                    .fetch_add(batch.len() as u64 * bytes_per_exp, Ordering::Relaxed);
                                let t_batch_gpu0 = prof.then(Instant::now);
                                let mut transient_batch: Vec<(usize, ExpertWeights)> =
                                    Vec::with_capacity(batch.len());
                                for (eid, res) in batch {
                                    let cpu_w = match res {
                                        Ok(w) => w,
                                        Err(e) => {
                                            loop_res = Err(e);
                                            return;
                                        }
                                    };
                                    let promoted = if want_gpu.contains(&eid) {
                                        match self.maybe_promote_to_gpu(eid, &cpu_w, dev) {
                                            Ok(p) => p,
                                            Err(e) => {
                                                loop_res = Err(e);
                                                return;
                                            }
                                        }
                                    } else {
                                        false
                                    };
                                    if promoted {
                                        let w_ref = &self.gpu_cache[&eid].weights;
                                        if let Err(e) = Self::run_single_gpu_expert(
                                            w_ref,
                                            &expert_groups[&eid],
                                            &xs_2d,
                                            &mut acc_gpu,
                                            n_tok,
                                            dev,
                                        ) {
                                            loop_res = Err(e);
                                            return;
                                        }
                                    } else {
                                        if self.max_ram_experts > 0 && want_ram.contains(&eid) {
                                            let hits = self.freq[eid];
                                            self.insert_ram_with_lru(
                                                eid,
                                                CachedExpert {
                                                    weights: cpu_w.clone(),
                                                    last_used: step,
                                                    hits,
                                                },
                                            );
                                        }
                                        transient_batch.push((eid, cpu_w));
                                    }
                                }
                                if !transient_batch.is_empty() {
                                    let item_refs: Vec<(usize, &ExpertWeights)> = transient_batch
                                        .iter()
                                        .map(|(eid, w)| (*eid, w))
                                        .collect();
                                    if let Err(e) = st.run_ping_pong_batch(
                                        &item_refs,
                                        &expert_groups,
                                        &xs_2d,
                                        &mut acc_gpu,
                                        n_tok,
                                        dev,
                                    ) {
                                        loop_res = Err(e);
                                        return;
                                    }
                                }
                                if let Some(t0) = t_batch_gpu0 {
                                    tier3_gpu_ns += t0.elapsed().as_nanos() as u64;
                                }
                            }
                            drop(rx);
                        });
                        loop_res?;
                        if let Some(t0) = t_tier3_0 {
                            let tot_ns = t0.elapsed().as_nanos() as u64;
                            self.stats.gpu_ns.fetch_add(tier3_gpu_ns, Ordering::Relaxed);
                            self.stats
                                .ssd_ns
                                .fetch_add(tot_ns.saturating_sub(tier3_gpu_ns), Ordering::Relaxed);
                        }
                    }

                    return acc_gpu.reshape((batch, seq_len, hidden_dim));
                }
            }

            // Fallback non-staged path (F32/F16/BF16 expert tensors or APU_NO_PINNED_STAGING=1)
            let t_gpu0 = prof.then(Instant::now);
            Self::enqueue_gpu_experts(
                &gpu_exec_ids,
                &self.gpu_cache,
                &expert_groups,
                &xs_2d,
                &mut acc_gpu,
                n_tok,
                dev,
            )?;
            if let Some(shared) = &self.shared_expert {
                let mut s_out = shared.forward(&xs_2d)?;
                if let Some(sg) = &self.shared_gate {
                    let g = candle_nn::ops::sigmoid(&sg.forward(&xs_2d)?)?;
                    s_out = s_out.broadcast_mul(&g)?;
                }
                acc_gpu = (acc_gpu + s_out)?;
            }
            if let Some(t0) = t_gpu0 {
                self.stats
                    .gpu_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }

            // Double-buffered CudaEvent ring bounds transient GPU experts (<= 8 live) without draining stream
            let mut prev_ring: Vec<ExpertWeights> = Vec::with_capacity(4);
            let mut cur_ring: Vec<ExpertWeights> = Vec::with_capacity(4);
            #[cfg(feature = "cuda")]
            let mut prev_ev: Option<candle_core::cuda_backend::cudarc::driver::CudaEvent> = None;

            // Tier 2 (RAM) -> GPU staging execution (or promote into GPU tier)
            let t_ram_gpu0 = prof.then(Instant::now);
            for eid in ram_hit_ids {
                let cpu_w = self.ram_cache[&eid].weights.clone();
                if want_gpu.contains(&eid) && self.maybe_promote_to_gpu(eid, &cpu_w, dev)? {
                    let w_ref = &self.gpu_cache[&eid].weights;
                    Self::run_single_gpu_expert(
                        w_ref,
                        &expert_groups[&eid],
                        &xs_2d,
                        &mut acc_gpu,
                        n_tok,
                        dev,
                    )?;
                } else {
                    let gpu_w = cpu_w.upload_to_device(dev)?;
                    Self::run_single_gpu_expert(
                        &gpu_w,
                        &expert_groups[&eid],
                        &xs_2d,
                        &mut acc_gpu,
                        n_tok,
                        dev,
                    )?;
                    cur_ring.push(gpu_w);
                    if cur_ring.len() >= 4 {
                        #[cfg(feature = "cuda")]
                        if let Some(ev) = prev_ev.take() {
                            ev.synchronize().map_err(|e| {
                                candle_core::Error::Msg(format!("cuda event sync: {e:?}"))
                            })?;
                        }
                        prev_ring.clear();
                        #[cfg(feature = "cuda")]
                        if let Device::Cuda(cuda_dev) = dev {
                            let ev = cuda_dev.cuda_stream().record_event(None).map_err(|e| {
                                candle_core::Error::Msg(format!("cuda record event: {e:?}"))
                            })?;
                            prev_ev = Some(ev);
                        }
                        std::mem::swap(&mut prev_ring, &mut cur_ring);
                    }
                }
            }
            if let Some(t0) = t_ram_gpu0 {
                self.stats
                    .gpu_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }

            // Tier 3 (NVMe SSD) -> double-buffered sequential SSD-to-GPU pipeline
            if !ssd_miss_ids.is_empty() {
                let t_tier3_0 = prof.then(Instant::now);
                let mut tier3_gpu_ns = 0u64;
                let (tx, rx) = sync_channel::<Vec<(usize, Result<ExpertWeights>)>>(3);
                let disk = self.disk.clone();
                let bytes_per_exp = disk.expert_bytes() as u64;
                let stats = Arc::clone(&self.stats);
                let mut loop_res: Result<()> = Ok(());
                std::thread::scope(|s| {
                    let miss_ref = &ssd_miss_ids;
                    s.spawn(move || {
                        for chunk in miss_ref.chunks(8) {
                            let batch: Vec<(usize, Result<ExpertWeights>)> = chunk
                                .par_iter()
                                .map(|&eid| (eid, disk.load_expert(eid, &Device::Cpu)))
                                .collect();
                            if tx.send(batch).is_err() {
                                break;
                            }
                        }
                        drop(tx);
                    });
                    for batch in &rx {
                        stats.ssd_reads.fetch_add(batch.len() as u64, Ordering::Relaxed);
                        stats
                            .ssd_bytes_read
                            .fetch_add(batch.len() as u64 * bytes_per_exp, Ordering::Relaxed);
                        let t_batch_gpu0 = prof.then(Instant::now);
                        for (eid, res) in batch {
                            let cpu_w = match res {
                                Ok(w) => w,
                                Err(e) => {
                                    loop_res = Err(e);
                                    return;
                                }
                            };
                            let promoted = if want_gpu.contains(&eid) {
                                match self.maybe_promote_to_gpu(eid, &cpu_w, dev) {
                                    Ok(p) => p,
                                    Err(e) => {
                                        loop_res = Err(e);
                                        return;
                                    }
                                }
                            } else {
                                false
                            };
                            if promoted {
                                let w_ref = &self.gpu_cache[&eid].weights;
                                if let Err(e) = Self::run_single_gpu_expert(
                                    w_ref,
                                    &expert_groups[&eid],
                                    &xs_2d,
                                    &mut acc_gpu,
                                    n_tok,
                                    dev,
                                ) {
                                    loop_res = Err(e);
                                    return;
                                }
                            } else {
                                let gpu_w = match cpu_w.upload_to_device(dev) {
                                    Ok(w) => w,
                                    Err(e) => {
                                        loop_res = Err(e);
                                        return;
                                    }
                                };
                                let run_r = Self::run_single_gpu_expert(
                                    &gpu_w,
                                    &expert_groups[&eid],
                                    &xs_2d,
                                    &mut acc_gpu,
                                    n_tok,
                                    dev,
                                );
                                if let Err(e) = run_r {
                                    loop_res = Err(e);
                                    return;
                                }
                                if self.max_ram_experts > 0 && want_ram.contains(&eid) {
                                    let hits = self.freq[eid];
                                    self.insert_ram_with_lru(
                                        eid,
                                        CachedExpert {
                                            weights: cpu_w,
                                            last_used: step,
                                            hits,
                                        },
                                    );
                                }
                                cur_ring.push(gpu_w);
                                if cur_ring.len() >= 4 {
                                    #[cfg(feature = "cuda")]
                                    if let Some(ev) = prev_ev.take() {
                                        if let Err(e) = ev.synchronize() {
                                            loop_res = Err(candle_core::Error::Msg(format!(
                                                "cuda event sync: {e:?}"
                                            )));
                                            return;
                                        }
                                    }
                                    prev_ring.clear();
                                    #[cfg(feature = "cuda")]
                                    if let Device::Cuda(cuda_dev) = dev {
                                        match cuda_dev.cuda_stream().record_event(None) {
                                            Ok(ev) => prev_ev = Some(ev),
                                            Err(e) => {
                                                loop_res = Err(candle_core::Error::Msg(format!(
                                                    "cuda record event: {e:?}"
                                                )));
                                                return;
                                            }
                                        }
                                    }
                                    std::mem::swap(&mut prev_ring, &mut cur_ring);
                                }
                            }
                        }
                        if let Some(t0) = t_batch_gpu0 {
                            tier3_gpu_ns += t0.elapsed().as_nanos() as u64;
                        }
                    }
                    drop(rx);
                });
                loop_res?;
                if let Some(t0) = t_tier3_0 {
                    let tot_ns = t0.elapsed().as_nanos() as u64;
                    self.stats.gpu_ns.fetch_add(tier3_gpu_ns, Ordering::Relaxed);
                    self.stats
                        .ssd_ns
                        .fetch_add(tot_ns.saturating_sub(tier3_gpu_ns), Ordering::Relaxed);
                }
            }

            #[cfg(feature = "cuda")]
            drop(prev_ev);
            drop(prev_ring);
            drop(cur_ring);

            return acc_gpu.reshape((batch, seq_len, hidden_dim));
        }

        // Overlapped GPU-Staged Decode (`n_tok == 1 && dev.is_cuda()` unless APU_MOE_CPU_DECODE is set):
        // overlap GPU-tier & RAM-tier execution on CUDA with parallel NVMe reads, streaming each SSD
        // expert via reusable pinned-host + async copy-stream buffers (or falling back to upload_to_device).
        if n_tok == 1 && dev.is_cuda() && !force_cpu_decode() {
            let mut gpu_exec_ids: Vec<usize> = Vec::new();
            let mut ram_hit_ids: Vec<usize> = Vec::new();
            let mut ssd_miss_ids: Vec<usize> = Vec::new();

            for &eid in expert_groups.keys() {
                self.freq[eid] = self.freq[eid].saturating_add(1);
                if let Some(entry) = self.gpu_cache.get_mut(&eid) {
                    entry.last_used = step;
                    entry.hits += 1;
                    self.stats.gpu_hits.fetch_add(1, Ordering::Relaxed);
                    gpu_exec_ids.push(eid);
                } else if self.ram_cache.contains_key(&eid) {
                    self.stats.ram_hits.fetch_add(1, Ordering::Relaxed);
                    let entry = self.ram_cache.get_mut(&eid).unwrap();
                    entry.last_used = step;
                    entry.hits += 1;
                    ram_hit_ids.push(eid);
                } else {
                    ssd_miss_ids.push(eid);
                }
            }

            #[cfg(feature = "cuda")]
            let use_staging = match staging.as_deref_mut() {
                Some(st) => st.ensure_layout(&self.disk, dev)?,
                None => false,
            };
            #[cfg(not(feature = "cuda"))]
            let use_staging = false;

            if ssd_miss_ids.is_empty() {
                let t_g0 = prof.then(Instant::now);
                let mut transient_ram: Vec<(usize, ExpertWeights)> = Vec::new();
                for eid in ram_hit_ids {
                    let cpu_w = self.ram_cache[&eid].weights.clone();
                    if self.maybe_promote_to_gpu(eid, &cpu_w, dev)? {
                        gpu_exec_ids.push(eid);
                    } else {
                        transient_ram.push((eid, cpu_w));
                    }
                }
                if use_staging {
                    #[cfg(feature = "cuda")]
                    {
                        let st = staging.as_deref_mut().unwrap();
                        Self::enqueue_gpu_experts(
                            &gpu_exec_ids,
                            &self.gpu_cache,
                            &expert_groups,
                            &xs_2d,
                            &mut acc_gpu,
                            1,
                            dev,
                        )?;
                        if let Some(shared) = &self.shared_expert {
                            let mut s_out = shared.forward(&xs_2d)?;
                            if let Some(sg) = &self.shared_gate {
                                let g = candle_nn::ops::sigmoid(&sg.forward(&xs_2d)?)?;
                                s_out = s_out.broadcast_mul(&g)?;
                            }
                            acc_gpu = (acc_gpu + s_out)?;
                        }
                        let ram_refs: Vec<(usize, &ExpertWeights)> =
                            transient_ram.iter().map(|(eid, w)| (*eid, w)).collect();
                        st.run_ping_pong_batch(
                            &ram_refs,
                            &expert_groups,
                            &xs_2d,
                            &mut acc_gpu,
                            1,
                            dev,
                        )?;
                    }
                } else {
                    Self::enqueue_gpu_experts(
                        &gpu_exec_ids,
                        &self.gpu_cache,
                        &expert_groups,
                        &xs_2d,
                        &mut acc_gpu,
                        1,
                        dev,
                    )?;
                    if let Some(shared) = &self.shared_expert {
                        let mut s_out = shared.forward(&xs_2d)?;
                        if let Some(sg) = &self.shared_gate {
                            let g = candle_nn::ops::sigmoid(&sg.forward(&xs_2d)?)?;
                            s_out = s_out.broadcast_mul(&g)?;
                        }
                        acc_gpu = (acc_gpu + s_out)?;
                    }
                    for (eid, cpu_w) in transient_ram {
                        let gpu_w = cpu_w.upload_to_device(dev)?;
                        Self::run_single_gpu_expert(
                            &gpu_w,
                            &expert_groups[&eid],
                            &xs_2d,
                            &mut acc_gpu,
                            1,
                            dev,
                        )?;
                    }
                }
                if let Some(t0) = t_g0 {
                    self.stats
                        .gpu_ns
                        .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
            } else {
                ssd_miss_ids.sort_unstable();
                let mut ready_prefetched: Vec<(usize, Result<ExpertWeights>)> = Vec::new();
                let mut inflight_prefetched: Vec<(usize, Arc<PrefetchSlot>)> = Vec::new();
                let mut unprefetched_miss_ids: Vec<usize> = Vec::new();

                if let Some(pf) = prefetcher {
                    for eid in ssd_miss_ids {
                        match pf.try_claim(layer_idx, eid) {
                            PrefetchClaim::Ready(res) => {
                                self.stats.prefetch_hits.fetch_add(1, Ordering::Relaxed);
                                ready_prefetched.push((eid, res));
                            }
                            PrefetchClaim::InFlight(slot) => {
                                self.stats.prefetch_hits.fetch_add(1, Ordering::Relaxed);
                                inflight_prefetched.push((eid, slot));
                            }
                            PrefetchClaim::Miss => unprefetched_miss_ids.push(eid),
                        }
                    }
                } else {
                    unprefetched_miss_ids = ssd_miss_ids;
                }

                let disk = self.disk.clone();
                let bytes_per_exp = disk.expert_bytes() as u64;
                let stats = Arc::clone(&self.stats);
                let (tx, rx) = channel::<(usize, Result<ExpertWeights>)>();
                let mut loop_res: Result<()> = Ok(());
                let mut ssd_wait_ns = 0u64;
                let mut gpu_exec_ns = 0u64;

                std::thread::scope(|s| {
                    let miss_ref = &unprefetched_miss_ids;
                    if miss_ref.is_empty() {
                        drop(tx);
                    } else {
                        s.spawn(move || {
                            if miss_ref.len() == 1 {
                                let eid = miss_ref[0];
                                let _ = tx.send((eid, disk.load_expert(eid, &Device::Cpu)));
                            } else {
                                miss_ref.par_iter().for_each_with(tx, |tx, &eid| {
                                    let _ = tx.send((eid, disk.load_expert(eid, &Device::Cpu)));
                                });
                            }
                        });
                    }

                    let t_g0 = prof.then(Instant::now);
                    let mut ready_transient: Vec<(usize, ExpertWeights)> = Vec::new();
                    for eid in ram_hit_ids {
                        let cpu_w = self.ram_cache[&eid].weights.clone();
                        match self.maybe_promote_to_gpu(eid, &cpu_w, dev) {
                            Ok(true) => gpu_exec_ids.push(eid),
                            Ok(false) => ready_transient.push((eid, cpu_w)),
                            Err(e) => {
                                loop_res = Err(e);
                                drop(rx);
                                return;
                            }
                        }
                    }
                    for (eid, res) in ready_prefetched {
                        stats.ssd_reads.fetch_add(1, Ordering::Relaxed);
                        stats
                            .ssd_bytes_read
                            .fetch_add(bytes_per_exp, Ordering::Relaxed);
                        let cpu_w = match res {
                            Ok(w) => w,
                            Err(e) => {
                                loop_res = Err(e);
                                drop(rx);
                                return;
                            }
                        };
                        match self.maybe_promote_to_gpu(eid, &cpu_w, dev) {
                            Ok(true) => gpu_exec_ids.push(eid),
                            Ok(false) => {
                                if self.max_ram_experts > 0 {
                                    let hits = self.freq[eid];
                                    self.insert_ram_with_lru(
                                        eid,
                                        CachedExpert {
                                            weights: cpu_w.clone(),
                                            last_used: step,
                                            hits,
                                        },
                                    );
                                }
                                ready_transient.push((eid, cpu_w));
                            }
                            Err(e) => {
                                loop_res = Err(e);
                                drop(rx);
                                return;
                            }
                        }
                    }

                    if let Err(e) = Self::enqueue_gpu_experts(
                        &gpu_exec_ids,
                        &self.gpu_cache,
                        &expert_groups,
                        &xs_2d,
                        &mut acc_gpu,
                        1,
                        dev,
                    ) {
                        loop_res = Err(e);
                        drop(rx);
                        return;
                    }
                    if let Some(shared) = &self.shared_expert {
                        let res_s = (|| -> Result<Tensor> {
                            let mut s_out = shared.forward(&xs_2d)?;
                            if let Some(sg) = &self.shared_gate {
                                let g = candle_nn::ops::sigmoid(&sg.forward(&xs_2d)?)?;
                                s_out = s_out.broadcast_mul(&g)?;
                            }
                            Ok(s_out)
                        })();
                        match res_s {
                            Ok(s_out) => match &acc_gpu + s_out {
                                Ok(sum) => acc_gpu = sum,
                                Err(e) => {
                                    loop_res = Err(e);
                                    drop(rx);
                                    return;
                                }
                            },
                            Err(e) => {
                                loop_res = Err(e);
                                drop(rx);
                                return;
                            }
                        }
                    }
                    if use_staging {
                        #[cfg(feature = "cuda")]
                        {
                            let st = staging.as_deref_mut().unwrap();
                            let ready_refs: Vec<(usize, &ExpertWeights)> =
                                ready_transient.iter().map(|(eid, w)| (*eid, w)).collect();
                            if let Err(e) = st.run_ping_pong_batch(
                                &ready_refs,
                                &expert_groups,
                                &xs_2d,
                                &mut acc_gpu,
                                1,
                                dev,
                            ) {
                                loop_res = Err(e);
                                drop(rx);
                                return;
                            }
                        }
                    } else {
                        for (eid, cpu_w) in ready_transient {
                            let run_r = (|| -> Result<()> {
                                let gpu_w = cpu_w.upload_to_device(dev)?;
                                Self::run_single_gpu_expert(
                                    &gpu_w,
                                    &expert_groups[&eid],
                                    &xs_2d,
                                    &mut acc_gpu,
                                    1,
                                    dev,
                                )
                            })();
                            if let Err(e) = run_r {
                                loop_res = Err(e);
                                drop(rx);
                                return;
                            }
                        }
                    }
                    if let Some(t0) = t_g0 {
                        gpu_exec_ns += t0.elapsed().as_nanos() as u64;
                    }

                    #[allow(unused_variables, unused_mut)]
                    let mut next_slot = 0usize;
                    let mut handle_ssd_expert = |eid: usize, cpu_w: ExpertWeights| -> Result<()> {
                        if self.maybe_promote_to_gpu(eid, &cpu_w, dev)? {
                            let w_ref = &self.gpu_cache[&eid].weights;
                            Self::run_single_gpu_expert(
                                w_ref,
                                &expert_groups[&eid],
                                &xs_2d,
                                &mut acc_gpu,
                                1,
                                dev,
                            )?;
                            return Ok(());
                        }
                        if use_staging {
                            #[cfg(feature = "cuda")]
                            {
                                let st = staging.as_deref_mut().unwrap();
                                st.run_slot(
                                    next_slot,
                                    &cpu_w,
                                    &expert_groups[&eid],
                                    &xs_2d,
                                    &mut acc_gpu,
                                    1,
                                    dev,
                                )?;
                                next_slot ^= 1;
                            }
                        } else {
                            let gpu_w = cpu_w.upload_to_device(dev)?;
                            Self::run_single_gpu_expert(
                                &gpu_w,
                                &expert_groups[&eid],
                                &xs_2d,
                                &mut acc_gpu,
                                1,
                                dev,
                            )?;
                        }
                        if self.max_ram_experts > 0 {
                            let hits = self.freq[eid];
                            self.insert_ram_with_lru(
                                eid,
                                CachedExpert {
                                    weights: cpu_w,
                                    last_used: step,
                                    hits,
                                },
                            );
                        }
                        Ok(())
                    };

                    for (eid, slot) in inflight_prefetched {
                        let t_w = prof.then(Instant::now);
                        let res = slot.wait();
                        if let Some(t0) = t_w {
                            ssd_wait_ns += t0.elapsed().as_nanos() as u64;
                        }
                        stats.ssd_reads.fetch_add(1, Ordering::Relaxed);
                        stats
                            .ssd_bytes_read
                            .fetch_add(bytes_per_exp, Ordering::Relaxed);
                        let t_g = prof.then(Instant::now);
                        let cpu_w = match res {
                            Ok(w) => w,
                            Err(e) => {
                                loop_res = Err(e);
                                drop(rx);
                                return;
                            }
                        };
                        if let Err(e) = handle_ssd_expert(eid, cpu_w) {
                            loop_res = Err(e);
                            drop(rx);
                            return;
                        }
                        if let Some(t0) = t_g {
                            gpu_exec_ns += t0.elapsed().as_nanos() as u64;
                        }
                    }

                    loop {
                        let t_w = prof.then(Instant::now);
                        let Ok((eid, res)) = rx.recv() else {
                            break;
                        };
                        if let Some(t0) = t_w {
                            ssd_wait_ns += t0.elapsed().as_nanos() as u64;
                        }
                        stats.ssd_reads.fetch_add(1, Ordering::Relaxed);
                        stats
                            .ssd_bytes_read
                            .fetch_add(bytes_per_exp, Ordering::Relaxed);

                        let t_g = prof.then(Instant::now);
                        let cpu_w = match res {
                            Ok(w) => w,
                            Err(e) => {
                                loop_res = Err(e);
                                drop(rx);
                                return;
                            }
                        };
                        if let Err(e) = handle_ssd_expert(eid, cpu_w) {
                            loop_res = Err(e);
                            drop(rx);
                            return;
                        }
                        if let Some(t0) = t_g {
                            gpu_exec_ns += t0.elapsed().as_nanos() as u64;
                        }
                    }
                    drop(rx);
                });
                loop_res?;
                if prof {
                    self.stats.ssd_ns.fetch_add(ssd_wait_ns, Ordering::Relaxed);
                    self.stats.gpu_ns.fetch_add(gpu_exec_ns, Ordering::Relaxed);
                }
            }

            return acc_gpu.reshape((batch, seq_len, hidden_dim));
        }

        // Decode (n_tok == 1) or CPU device (!dev.is_cuda()): 3-tier GPU + overlapped SSD + CPU AVX2 backend
        let mut gpu_exec_ids: Vec<usize> = Vec::new();
        let mut cpu_exec_ids: Vec<usize> = Vec::new();
        let mut transient_cpu: HashMap<usize, ExpertWeights> = HashMap::new();
        let mut ssd_miss_ids: Vec<usize> = Vec::new();

        for &eid in expert_groups.keys() {
            self.freq[eid] = self.freq[eid].saturating_add(1);
            if let Some(entry) = self.gpu_cache.get_mut(&eid) {
                entry.last_used = step;
                entry.hits += 1;
                self.stats.gpu_hits.fetch_add(1, Ordering::Relaxed);
                gpu_exec_ids.push(eid);
            } else if self.ram_cache.contains_key(&eid) {
                self.stats.ram_hits.fetch_add(1, Ordering::Relaxed);
                let cpu_w = {
                    let entry = self.ram_cache.get_mut(&eid).unwrap();
                    entry.last_used = step;
                    entry.hits += 1;
                    entry.weights.clone()
                };
                if self.maybe_promote_to_gpu(eid, &cpu_w, dev)? {
                    gpu_exec_ids.push(eid);
                } else {
                    cpu_exec_ids.push(eid);
                }
            } else {
                ssd_miss_ids.push(eid);
            }
        }

        // Fetch flat host copy of activations BEFORE launching GPU kernels so CPU/SSD work
        // doesn't wait behind GPU expert execution for a tiny D2H copy.
        let xs_cpu_flat = if !cpu_exec_ids.is_empty() || !ssd_miss_ids.is_empty() {
            match in_dtype {
                DType::BF16 => {
                    let v16 = xs_2d.flatten_all()?.to_vec1::<bf16>()?;
                    Some(v16.into_iter().map(|x| x.to_f32()).collect::<Vec<f32>>())
                }
                DType::F16 => {
                    let v16 = xs_2d.flatten_all()?.to_vec1::<f16>()?;
                    Some(v16.into_iter().map(|x| x.to_f32()).collect::<Vec<f32>>())
                }
                _ => Some(xs_2d.flatten_all()?.to_vec1::<f32>()?),
            }
        } else {
            None
        };

        // 4a. Immediately enqueue initial GPU-tier & shared experts asynchronously on CUDA so
        // they execute concurrently with NVMe SSD reads below.
        let t_gpu_b0 = prof.then(Instant::now);
        Self::enqueue_gpu_experts(
            &gpu_exec_ids,
            &self.gpu_cache,
            &expert_groups,
            &xs_2d,
            &mut acc_gpu,
            n_tok,
            dev,
        )?;
        if let Some(shared) = &self.shared_expert {
            let mut s_out = shared.forward(&xs_2d)?;
            if let Some(sg) = &self.shared_gate {
                let g = candle_nn::ops::sigmoid(&sg.forward(&xs_2d)?)?;
                s_out = s_out.broadcast_mul(&g)?;
            }
            acc_gpu = (acc_gpu + s_out)?;
        }
        if let Some(t0) = t_gpu_b0 {
            self.stats
                .gpu_ns
                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }

        // 4b. Lock-free NVMe SSD read for missing experts (overlapped with GPU kernels, sorted monotonically)
        let mut late_gpu_exec_ids: Vec<usize> = Vec::new();
        if !ssd_miss_ids.is_empty() {
            let t_ssd_b0 = prof.then(Instant::now);
            ssd_miss_ids.sort_unstable();
            let bytes_per_exp = self.disk.expert_bytes() as u64;
            let loaded: Vec<(usize, Result<ExpertWeights>)> = if ssd_miss_ids.len() == 1 {
                let eid = ssd_miss_ids[0];
                vec![(eid, self.disk.load_expert(eid, &Device::Cpu))]
            } else {
                ssd_miss_ids
                    .par_iter()
                    .map(|&eid| (eid, self.disk.load_expert(eid, &Device::Cpu)))
                    .collect()
            };

            self.stats
                .ssd_reads
                .fetch_add(loaded.len() as u64, Ordering::Relaxed);
            self.stats
                .ssd_bytes_read
                .fetch_add(loaded.len() as u64 * bytes_per_exp, Ordering::Relaxed);

            for (eid, res) in loaded {
                let cpu_w = res?;
                let promoted = self.maybe_promote_to_gpu(eid, &cpu_w, dev)?;
                if promoted {
                    late_gpu_exec_ids.push(eid);
                } else {
                    transient_cpu.insert(eid, cpu_w);
                    cpu_exec_ids.push(eid);
                }
            }
            if let Some(t0) = t_ssd_b0 {
                self.stats
                    .ssd_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
        }

        // 5. Enqueue late-promoted SSD experts on CUDA before CPU expert compute so both overlap
        if !late_gpu_exec_ids.is_empty() {
            let t_lg0 = prof.then(Instant::now);
            Self::enqueue_gpu_experts(
                &late_gpu_exec_ids,
                &self.gpu_cache,
                &expert_groups,
                &xs_2d,
                &mut acc_gpu,
                n_tok,
                dev,
            )?;
            if let Some(t0) = t_lg0 {
                self.stats
                    .gpu_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
        }

        // 6. Execute CPU/APU-tier experts sequentially so candle's internal BarrierPool runs
        // across all cores without mutex contention or thread oversubscription.
        if !cpu_exec_ids.is_empty() {
            let t_cpu0 = prof.then(Instant::now);
            let xs_flat = xs_cpu_flat.as_deref().expect("missing cpu activations");
            let mut acc_cpu = vec![0.0f32; n_tok * hidden_dim];

            if n_tok == 1 {
                let x_one = Tensor::from_slice(xs_flat, (1, hidden_dim), &Device::Cpu)?;
                for eid in &cpu_exec_ids {
                    let ew = self
                        .ram_cache
                        .get(eid)
                        .map(|c| &c.weights)
                        .or_else(|| transient_cpu.get(eid))
                        .expect("missing cpu expert weights");
                    let w = expert_groups[eid][0].1;
                    let y_sub = backend.forward_expert_cpu(&x_one, &ew.gate, &ew.up, &ew.down)?;
                    let y_vec = y_sub.flatten_all()?.to_vec1::<f32>()?;
                    for j in 0..hidden_dim {
                        acc_cpu[j] += y_vec[j] * w;
                    }
                }
            } else {
                for eid in &cpu_exec_ids {
                    let ew = self
                        .ram_cache
                        .get(eid)
                        .map(|c| &c.weights)
                        .or_else(|| transient_cpu.get(eid))
                        .expect("missing cpu expert weights");
                    let pairs = &expert_groups[eid];
                    let m = pairs.len();
                    let mut x_buf = Vec::with_capacity(m * hidden_dim);
                    for &(t, _) in pairs.iter() {
                        x_buf.extend_from_slice(&xs_flat[t * hidden_dim..(t + 1) * hidden_dim]);
                    }
                    let x_sub = Tensor::from_vec(x_buf, (m, hidden_dim), &Device::Cpu)?;
                    let y_sub = backend.forward_expert_cpu(&x_sub, &ew.gate, &ew.up, &ew.down)?;
                    let y_vec = y_sub.flatten_all()?.to_vec1::<f32>()?;
                    for (row_i, &(t, w)) in pairs.iter().enumerate() {
                        let src = &y_vec[row_i * hidden_dim..(row_i + 1) * hidden_dim];
                        let dst = &mut acc_cpu[t * hidden_dim..(t + 1) * hidden_dim];
                        for j in 0..hidden_dim {
                            dst[j] += src[j] * w;
                        }
                    }
                }
            }

            let cpu_delta = match in_dtype {
                DType::BF16 => {
                    let delta16: Vec<bf16> = acc_cpu.into_iter().map(bf16::from_f32).collect();
                    Tensor::from_vec(delta16, (n_tok, hidden_dim), dev)?
                }
                DType::F16 => {
                    let delta16: Vec<f16> = acc_cpu.into_iter().map(f16::from_f32).collect();
                    Tensor::from_vec(delta16, (n_tok, hidden_dim), dev)?
                }
                _ => Tensor::from_vec(acc_cpu, (n_tok, hidden_dim), dev)?,
            };
            acc_gpu = (acc_gpu + cpu_delta)?;
            if let Some(t0) = t_cpu0 {
                self.stats
                    .cpu_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
        }

        // Commit newly loaded SSD experts into Tier 2 RAM cache after batch execution completes.
        if self.max_ram_experts > 0 {
            for (eid, cpu_w) in transient_cpu.into_iter() {
                let hits = self.freq[eid];
                self.insert_ram_with_lru(
                    eid,
                    CachedExpert {
                        weights: cpu_w,
                        last_used: step,
                        hits,
                    },
                );
            }
        }

        acc_gpu.reshape((batch, seq_len, hidden_dim))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::CpuAvx2Backend;
    use std::io::Write;

    #[test]
    fn tiered_moe_three_tier_accuracy_and_counters() -> Result<()> {
        let num_experts = 6usize;
        let hidden = 32usize;
        let inter = 64usize;
        let mut seed = 135792468u64;
        let mut next_f32 = |scale: f32| -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((seed >> 33) as f32 / 2147483648.0) - 1.0) * scale
        };

        let mut gate_all = Vec::with_capacity(num_experts * inter * hidden);
        let mut up_all = Vec::with_capacity(num_experts * inter * hidden);
        let mut down_all = Vec::with_capacity(num_experts * hidden * inter);
        for _ in 0..num_experts * inter * hidden {
            gate_all.push(next_f32(0.15));
            up_all.push(next_f32(0.15));
        }
        for _ in 0..num_experts * hidden * inter {
            down_all.push(next_f32(0.15));
        }

        // Quantize to Q4_0 and write concatenated experts to a temporary disk file.
        let mut q_gates = Vec::new();
        let mut q_ups = Vec::new();
        let mut q_downs = Vec::new();
        let mut blob = Vec::<u8>::new();

        let gate_off = 0u64;
        for e in 0..num_experts {
            let t = Tensor::from_slice(
                &gate_all[e * inter * hidden..(e + 1) * inter * hidden],
                (inter, hidden),
                &Device::Cpu,
            )?;
            let qt = QTensor::quantize(&t, GgmlDType::Q4_0)?;
            blob.write_all(qt.data()?.as_ref()).unwrap();
            q_gates.push(QMatMul::from_qtensor(qt)?);
        }
        let up_off = blob.len() as u64;
        for e in 0..num_experts {
            let t = Tensor::from_slice(
                &up_all[e * inter * hidden..(e + 1) * inter * hidden],
                (inter, hidden),
                &Device::Cpu,
            )?;
            let qt = QTensor::quantize(&t, GgmlDType::Q4_0)?;
            blob.write_all(qt.data()?.as_ref()).unwrap();
            q_ups.push(QMatMul::from_qtensor(qt)?);
        }
        let down_off = blob.len() as u64;
        for e in 0..num_experts {
            let t = Tensor::from_slice(
                &down_all[e * hidden * inter..(e + 1) * hidden * inter],
                (hidden, inter),
                &Device::Cpu,
            )?;
            let qt = QTensor::quantize(&t, GgmlDType::Q4_0)?;
            blob.write_all(qt.data()?.as_ref()).unwrap();
            q_downs.push(QMatMul::from_qtensor(qt)?);
        }

        let tmp_path = std::env::temp_dir().join("apu_moe_tier_test.bin");
        std::fs::write(&tmp_path, &blob).unwrap();
        let bs = GgmlDType::Q4_0.block_size();
        let ts = GgmlDType::Q4_0.type_size();
        let gate_bytes = inter * hidden / bs * ts;
        let down_bytes = hidden * inter / bs * ts;
        let mut router_w = Vec::with_capacity(num_experts * hidden);
        for _ in 0..num_experts * hidden {
            router_w.push(next_f32(1.0));
        }

        let mut total_bytes = 0usize;
        for dev in &[
            Device::Cpu,
            #[cfg(feature = "cuda")]
            Device::new_cuda(0)?,
        ] {
            let file = Arc::new(File::open(&tmp_path).unwrap());
            let disk = LayerExpertDisk {
                file,
                gate: TensorSliceSpec {
                    dtype: GgmlDType::Q4_0,
                    base_offset: gate_off,
                    out_dim: inter,
                    in_dim: hidden,
                    expert_bytes: gate_bytes,
                    per_expert_offsets: None,
                },
                up: TensorSliceSpec {
                    dtype: GgmlDType::Q4_0,
                    base_offset: up_off,
                    out_dim: inter,
                    in_dim: hidden,
                    expert_bytes: gate_bytes,
                    per_expert_offsets: None,
                },
                down: TensorSliceSpec {
                    dtype: GgmlDType::Q4_0,
                    base_offset: down_off,
                    out_dim: hidden,
                    in_dim: inter,
                    expert_bytes: down_bytes,
                    per_expert_offsets: None,
                },
            };
            let router_t = Tensor::from_slice(&router_w, (num_experts, hidden), dev)?;
            let stats = Arc::new(MoeStatsAtomic::default());
            let mut layer = TieredMoeLayer::new(
                Linear::new(router_t.clone(), None),
                None,
                None,
                num_experts,
                2,
                true,
                disk,
                2,
                2,
                stats.clone(),
            );

            let backend = CpuAvx2Backend::new();
            let n_tok = 8usize;
            let mut seed_x = 424242u64;
            let mut next_x = || -> f32 {
                seed_x = seed_x
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((seed_x >> 33) as f32 / 2147483648.0) - 1.0
            };
            let mut x_host = Vec::with_capacity(n_tok * hidden);
            for _ in 0..n_tok * hidden {
                x_host.push(next_x());
            }
            let x_dev = Tensor::from_slice(&x_host, (1, n_tok, hidden), dev)?;
            let x_cpu = Tensor::from_slice(&x_host, (n_tok, hidden), &Device::Cpu)?;

            let mut last_out = None;
            for _ in 0..4 {
                last_out = Some(layer.forward(&x_dev, &backend)?);
            }
            let out_vec = last_out
                .unwrap()
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;

            let r_cpu = Linear::new(router_t.to_device(&Device::Cpu)?, None);
            let probs = candle_nn::ops::softmax_last_dim(&r_cpu.forward(&x_cpu)?)?
                .to_vec2::<f32>()?;
            let mut ref_vec = vec![0.0f32; n_tok * hidden];
            for t in 0..n_tok {
                let mut pairs: Vec<(usize, f32)> = probs[t].iter().copied().enumerate().collect();
                pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
                let s = pairs[0].1 + pairs[1].1;
                let x_row = x_cpu.narrow(0, t, 1)?;
                for &(eid, w) in &pairs[..2] {
                    let g = q_gates[eid].forward(&x_row)?;
                    let u = q_ups[eid].forward(&x_row)?;
                    let y = q_downs[eid]
                        .forward(&(candle_nn::ops::silu(&g)? * u)?)?
                        .flatten_all()?
                        .to_vec1::<f32>()?;
                    for j in 0..hidden {
                        ref_vec[t * hidden + j] += y[j] * (w / s);
                    }
                }
            }

            let max_err = out_vec
                .iter()
                .zip(ref_vec.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let max_ref = ref_vec.iter().map(|v| v.abs()).fold(1e-6f32, f32::max);
            let rel_err = max_err / max_ref;
            let ssd_r = stats.ssd_reads.load(Ordering::Relaxed);
            let ram_h = stats.ram_hits.load(Ordering::Relaxed);
            let gpu_h = stats.gpu_hits.load(Ordering::Relaxed);
            println!(
                "  [MoE 3-Tier] device={dev:?} ssd_reads={ssd_r} ram_hits={ram_h} gpu_hits={gpu_h} max_abs_err={max_err:.3e} rel_err={rel_err:.3e} out0={:.4} ref0={:.4}",
                out_vec[0], ref_vec[0]
            );
            total_bytes += ssd_r as usize;
            assert!(ssd_r > 0 && (ram_h > 0 || gpu_h > 0));
            if dev.is_cuda() {
                assert!(rel_err < 5e-3, "rel_err {rel_err} >= 5e-3 (device={dev:?})");
            } else {
                assert!(max_err < 1e-4, "max_err {max_err} >= 1e-4 (device={dev:?})");
            }
        }
        let _ = total_bytes;
        let _ = std::fs::remove_file(&tmp_path);
        Ok(())
    }

    #[test]
    fn tiered_moe_frequency_decay_and_reconfigure() -> Result<()> {
        let num_experts = 4usize;
        let hidden = 32usize;
        let inter = 64usize;
        let mut seed = 424242u64;
        let mut next_f32 = |scale: f32| -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((seed >> 33) as f32 / 2147483648.0) - 1.0) * scale
        };

        let tmp_path = std::env::temp_dir().join(format!(
            "apu_moe_decay_test_{}.bin",
            std::process::id()
        ));
        let mut g_all = Vec::with_capacity(num_experts * inter * hidden);
        let mut u_all = Vec::with_capacity(num_experts * inter * hidden);
        let mut d_all = Vec::with_capacity(num_experts * hidden * inter);
        for _ in 0..num_experts {
            for _ in 0..inter * hidden {
                g_all.push(next_f32(0.4));
                u_all.push(next_f32(0.4));
            }
            for _ in 0..hidden * inter {
                d_all.push(next_f32(0.4));
            }
        }

        let exp_g_bytes = num_experts * inter * hidden * 4;
        let exp_u_bytes = num_experts * inter * hidden * 4;
        let mut blob = Vec::with_capacity(exp_g_bytes * 3);
        for &v in g_all.iter().chain(u_all.iter()).chain(d_all.iter()) {
            blob.extend_from_slice(&v.to_le_bytes());
        }
        {
            use std::io::Write;
            let mut f = std::fs::File::create(&tmp_path).expect("create temp moe file");
            f.write_all(&blob).expect("write temp moe blob");
        }

        let file = Arc::new(std::fs::File::open(&tmp_path).expect("open temp moe file"));
        let disk = LayerExpertDisk {
            file,
            gate: TensorSliceSpec {
                dtype: GgmlDType::F32,
                base_offset: 0,
                out_dim: inter,
                in_dim: hidden,
                expert_bytes: inter * hidden * 4,
                per_expert_offsets: None,
            },
            up: TensorSliceSpec {
                dtype: GgmlDType::F32,
                base_offset: exp_g_bytes as u64,
                out_dim: inter,
                in_dim: hidden,
                expert_bytes: inter * hidden * 4,
                per_expert_offsets: None,
            },
            down: TensorSliceSpec {
                dtype: GgmlDType::F32,
                base_offset: (exp_g_bytes + exp_u_bytes) as u64,
                out_dim: hidden,
                in_dim: inter,
                expert_bytes: hidden * inter * 4,
                per_expert_offsets: None,
            },
        };
        let router_t = Tensor::from_vec(
            vec![10.0f32; hidden]
                .into_iter()
                .chain(vec![0.0f32; (num_experts - 1) * hidden])
                .collect::<Vec<_>>(),
            (num_experts, hidden),
            &Device::Cpu,
        )?;
        let gate = Linear::new(router_t, None);
        let stats = Arc::new(MoeStatsAtomic::default());
        let mut layer =
            TieredMoeLayer::new(gate, None, None, num_experts, 1, true, disk, 0, 2, stats);

        // Verify set_cache_limits clamps cleanly to num_experts.
        layer.set_cache_limits(99, 2);
        assert_eq!(layer.max_gpu_experts, num_experts);
        assert_eq!(layer.max_ram_experts, 2);
        layer.set_cache_limits(0, 2);

        let backend = CpuAvx2Backend::new();
        let x_cpu = Tensor::from_vec(vec![0.1f32; hidden], (1, 1, hidden), &Device::Cpu)?;
        for _ in 0..255 {
            let _ = layer.forward(&x_cpu, &backend)?;
        }
        assert_eq!(layer.freq[0], 255);
        assert_eq!(layer.ram_cache.get(&0).map(|e| e.hits), Some(255));

        // Step 256 halves prior frequencies/hits before crediting this step's hit.
        let _ = layer.forward(&x_cpu, &backend)?;
        assert_eq!(layer.freq[0], (255 >> 1) + 1);
        assert_eq!(layer.ram_cache.get(&0).map(|e| e.hits), Some((255 >> 1) + 1));

        let _ = std::fs::remove_file(&tmp_path);
        Ok(())
    }

    #[test]
    fn tiered_moe_forward_into_residual_matches_forward() -> Result<()> {
        let num_experts = 6usize;
        let hidden = 32usize;
        let inter = 64usize;
        let mut seed = 777111u64;
        let mut next_f32 = |scale: f32| -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((seed >> 33) as f32 / 2147483648.0) - 1.0) * scale
        };

        let mut gate_all = Vec::with_capacity(num_experts * inter * hidden);
        let mut up_all = Vec::with_capacity(num_experts * inter * hidden);
        let mut down_all = Vec::with_capacity(num_experts * hidden * inter);
        for _ in 0..num_experts * inter * hidden {
            gate_all.push(next_f32(0.15));
            up_all.push(next_f32(0.15));
        }
        for _ in 0..num_experts * hidden * inter {
            down_all.push(next_f32(0.15));
        }

        let mut blob = Vec::<u8>::new();
        let gate_off = 0u64;
        for e in 0..num_experts {
            let t = Tensor::from_slice(
                &gate_all[e * inter * hidden..(e + 1) * inter * hidden],
                (inter, hidden),
                &Device::Cpu,
            )?;
            let qt = QTensor::quantize(&t, GgmlDType::Q4_0)?;
            std::io::Write::write_all(&mut blob, qt.data()?.as_ref()).unwrap();
        }
        let up_off = blob.len() as u64;
        for e in 0..num_experts {
            let t = Tensor::from_slice(
                &up_all[e * inter * hidden..(e + 1) * inter * hidden],
                (inter, hidden),
                &Device::Cpu,
            )?;
            let qt = QTensor::quantize(&t, GgmlDType::Q4_0)?;
            std::io::Write::write_all(&mut blob, qt.data()?.as_ref()).unwrap();
        }
        let down_off = blob.len() as u64;
        for e in 0..num_experts {
            let t = Tensor::from_slice(
                &down_all[e * hidden * inter..(e + 1) * hidden * inter],
                (hidden, inter),
                &Device::Cpu,
            )?;
            let qt = QTensor::quantize(&t, GgmlDType::Q4_0)?;
            std::io::Write::write_all(&mut blob, qt.data()?.as_ref()).unwrap();
        }

        let tmp_path = std::env::temp_dir().join(format!(
            "apu_moe_residual_test_{}.bin",
            std::process::id()
        ));
        std::fs::write(&tmp_path, &blob).unwrap();

        let bs = GgmlDType::Q4_0.block_size();
        let ts = GgmlDType::Q4_0.type_size();
        let gate_bytes = inter * hidden / bs * ts;
        let down_bytes = hidden * inter / bs * ts;
        let mut router_w = Vec::with_capacity(num_experts * hidden);
        for _ in 0..num_experts * hidden {
            router_w.push(next_f32(1.0));
        }

        let n_tok = 32usize;
        let mut x_host = Vec::with_capacity(n_tok * hidden);
        let mut r_host = Vec::with_capacity(n_tok * hidden);
        for _ in 0..n_tok * hidden {
            x_host.push(next_f32(0.8));
            r_host.push(next_f32(0.8));
        }
        let backend = CpuAvx2Backend::new();

        for dev in &[
            Device::Cpu,
            #[cfg(feature = "cuda")]
            Device::new_cuda(0)?,
        ] {
            let file = Arc::new(File::open(&tmp_path).unwrap());
            let disk = LayerExpertDisk {
                file,
                gate: TensorSliceSpec {
                    dtype: GgmlDType::Q4_0,
                    base_offset: gate_off,
                    out_dim: inter,
                    in_dim: hidden,
                    expert_bytes: gate_bytes,
                    per_expert_offsets: None,
                },
                up: TensorSliceSpec {
                    dtype: GgmlDType::Q4_0,
                    base_offset: up_off,
                    out_dim: inter,
                    in_dim: hidden,
                    expert_bytes: gate_bytes,
                    per_expert_offsets: None,
                },
                down: TensorSliceSpec {
                    dtype: GgmlDType::Q4_0,
                    base_offset: down_off,
                    out_dim: hidden,
                    in_dim: inter,
                    expert_bytes: down_bytes,
                    per_expert_offsets: None,
                },
            };
            let router_t = Tensor::from_slice(&router_w, (num_experts, hidden), dev)?;
            let stats = Arc::new(MoeStatsAtomic::default());
            let mut layer = TieredMoeLayer::new(
                Linear::new(router_t, None),
                None,
                None,
                num_experts,
                2,
                true,
                disk,
                2,
                2,
                stats,
            );
            let x_dev = Tensor::from_slice(&x_host, (1, n_tok, hidden), dev)?;
            let res_a = Tensor::from_slice(&r_host, (1, n_tok, hidden), dev)?;
            let res_b = Tensor::from_slice(&r_host, (1, n_tok, hidden), dev)?;

            let ref_sum = (layer.forward(&x_dev, &backend)? + &res_a)?;
            let got = layer.forward_into_residual(&x_dev, res_b, &backend)?;

            let ref_v = ref_sum.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
            let got_v = got.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
            let max_err = ref_v
                .iter()
                .zip(got_v.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            println!("  [MoE Residual Prefill] device={dev:?} max_err={max_err:.3e}");
            assert!(max_err < 1e-4, "device={dev:?} max_err={max_err} >= 1e-4");
        }

        let _ = std::fs::remove_file(&tmp_path);
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn tiered_moe_decode_single_token_gpu_matches_cpu() -> Result<()> {
        let Ok(cuda) = Device::new_cuda(0) else {
            return Ok(());
        };
        let num_experts = 6usize;
        let hidden = 32usize;
        let inter = 64usize;
        let mut seed = 918273645u64;
        let mut next_f32 = |scale: f32| -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((seed >> 33) as f32 / 2147483648.0) - 1.0) * scale
        };

        let mut gate_all = Vec::with_capacity(num_experts * inter * hidden);
        let mut up_all = Vec::with_capacity(num_experts * inter * hidden);
        let mut down_all = Vec::with_capacity(num_experts * hidden * inter);
        for _ in 0..num_experts * inter * hidden {
            gate_all.push(next_f32(0.15));
            up_all.push(next_f32(0.15));
        }
        for _ in 0..num_experts * hidden * inter {
            down_all.push(next_f32(0.15));
        }

        let mut blob = Vec::<u8>::new();
        let gate_off = 0u64;
        for e in 0..num_experts {
            let t = Tensor::from_slice(
                &gate_all[e * inter * hidden..(e + 1) * inter * hidden],
                (inter, hidden),
                &Device::Cpu,
            )?;
            let qt = QTensor::quantize(&t, GgmlDType::Q4_0)?;
            std::io::Write::write_all(&mut blob, qt.data()?.as_ref()).unwrap();
        }
        let up_off = blob.len() as u64;
        for e in 0..num_experts {
            let t = Tensor::from_slice(
                &up_all[e * inter * hidden..(e + 1) * inter * hidden],
                (inter, hidden),
                &Device::Cpu,
            )?;
            let qt = QTensor::quantize(&t, GgmlDType::Q4_0)?;
            std::io::Write::write_all(&mut blob, qt.data()?.as_ref()).unwrap();
        }
        let down_off = blob.len() as u64;
        for e in 0..num_experts {
            let t = Tensor::from_slice(
                &down_all[e * hidden * inter..(e + 1) * hidden * inter],
                (hidden, inter),
                &Device::Cpu,
            )?;
            let qt = QTensor::quantize(&t, GgmlDType::Q4_0)?;
            std::io::Write::write_all(&mut blob, qt.data()?.as_ref()).unwrap();
        }

        let tmp_path = std::env::temp_dir().join(format!(
            "apu_moe_gpu_decode_test_{}.bin",
            std::process::id()
        ));
        std::fs::write(&tmp_path, &blob).unwrap();

        let bs = GgmlDType::Q4_0.block_size();
        let ts = GgmlDType::Q4_0.type_size();
        let gate_bytes = inter * hidden / bs * ts;
        let down_bytes = hidden * inter / bs * ts;
        let mut router_w = Vec::with_capacity(num_experts * hidden);
        for _ in 0..num_experts * hidden {
            router_w.push(next_f32(1.0));
        }

        let make_layer = |dev: &Device, max_gpu: usize, max_ram: usize| -> Result<TieredMoeLayer> {
            let file = Arc::new(File::open(&tmp_path).unwrap());
            let disk = LayerExpertDisk {
                file,
                gate: TensorSliceSpec {
                    dtype: GgmlDType::Q4_0,
                    base_offset: gate_off,
                    out_dim: inter,
                    in_dim: hidden,
                    expert_bytes: gate_bytes,
                    per_expert_offsets: None,
                },
                up: TensorSliceSpec {
                    dtype: GgmlDType::Q4_0,
                    base_offset: up_off,
                    out_dim: inter,
                    in_dim: hidden,
                    expert_bytes: gate_bytes,
                    per_expert_offsets: None,
                },
                down: TensorSliceSpec {
                    dtype: GgmlDType::Q4_0,
                    base_offset: down_off,
                    out_dim: hidden,
                    in_dim: inter,
                    expert_bytes: down_bytes,
                    per_expert_offsets: None,
                },
            };
            let router_t = Tensor::from_slice(&router_w, (num_experts, hidden), dev)?;
            Ok(TieredMoeLayer::new(
                Linear::new(router_t, None),
                None,
                None,
                num_experts,
                2,
                true,
                disk,
                max_gpu,
                max_ram,
                Arc::new(MoeStatsAtomic::default()),
            ))
        };

        let mut layer_cpu = make_layer(&Device::Cpu, 0, 4)?;
        let mut layer_gpu = make_layer(&cuda, 2, 2)?;
        let backend = CpuAvx2Backend::new();

        for step in 0..6usize {
            let mut x_host = Vec::with_capacity(hidden);
            for _ in 0..hidden {
                x_host.push(next_f32(0.8));
            }
            let x_cpu = Tensor::from_slice(&x_host, (1, 1, hidden), &Device::Cpu)?;
            let x_gpu = Tensor::from_slice(&x_host, (1, 1, hidden), &cuda)?;
            let y_cpu = layer_cpu.forward(&x_cpu, &backend)?.flatten_all()?.to_vec1::<f32>()?;
            let y_gpu = layer_gpu
                .forward(&x_gpu, &backend)?
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;

            let max_err = y_cpu
                .iter()
                .zip(y_gpu.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let max_ref = y_cpu.iter().map(|v| v.abs()).fold(1e-6f32, f32::max);
            let rel_err = max_err / max_ref;
            println!("  [MoE GPU Decode step={step}] max_err={max_err:.3e} rel_err={rel_err:.3e}");
            assert!(
                rel_err < 1e-2 && max_err < 3e-2,
                "step={step} max_err={max_err} rel_err={rel_err} exceeded Q4_0 tolerance"
            );
        }

        let _ = std::fs::remove_file(&tmp_path);
        Ok(())
    }

    #[test]
    fn moe_prefetcher_ready_and_cancel_behavior() -> Result<()> {
        let num_experts = 4usize;
        let hidden = 32usize;
        let inter = 64usize;
        let mut blob = Vec::<u8>::new();
        for _ in 0..num_experts * 2 {
            let t = Tensor::zeros((inter, hidden), DType::F32, &Device::Cpu)?;
            let qt = QTensor::quantize(&t, GgmlDType::Q4_0)?;
            std::io::Write::write_all(&mut blob, qt.data()?.as_ref()).unwrap();
        }
        for _ in 0..num_experts {
            let t = Tensor::zeros((hidden, inter), DType::F32, &Device::Cpu)?;
            let qt = QTensor::quantize(&t, GgmlDType::Q4_0)?;
            std::io::Write::write_all(&mut blob, qt.data()?.as_ref()).unwrap();
        }
        let tmp_path = std::env::temp_dir().join(format!(
            "apu_moe_prefetcher_test_{}.bin",
            std::process::id()
        ));
        std::fs::write(&tmp_path, &blob).unwrap();

        let bs = GgmlDType::Q4_0.block_size();
        let ts = GgmlDType::Q4_0.type_size();
        let gate_bytes = inter * hidden / bs * ts;
        let down_bytes = hidden * inter / bs * ts;
        let g_tot = (num_experts * gate_bytes) as u64;
        let disk = LayerExpertDisk {
            file: Arc::new(File::open(&tmp_path).unwrap()),
            gate: TensorSliceSpec {
                dtype: GgmlDType::Q4_0,
                base_offset: 0,
                out_dim: inter,
                in_dim: hidden,
                expert_bytes: gate_bytes,
                per_expert_offsets: None,
            },
            up: TensorSliceSpec {
                dtype: GgmlDType::Q4_0,
                base_offset: g_tot,
                out_dim: inter,
                in_dim: hidden,
                expert_bytes: gate_bytes,
                per_expert_offsets: None,
            },
            down: TensorSliceSpec {
                dtype: GgmlDType::Q4_0,
                base_offset: g_tot * 2,
                out_dim: hidden,
                in_dim: inter,
                expert_bytes: down_bytes,
                per_expert_offsets: None,
            },
        };

        let stats = MoeStatsAtomic::default();
        let prefetcher = MoePrefetcher::new(2);
        prefetcher.submit(3, &[0, 1, 2], disk.clone(), &stats);
        prefetcher.submit(1, &[0], disk, &stats);
        std::thread::sleep(std::time::Duration::from_millis(60));

        // Older layer < 3 should be discarded cleanly.
        prefetcher.discard_before(3);
        assert!(matches!(prefetcher.try_claim(1, 0), PrefetchClaim::Miss));

        // Claiming layer 3 expert 0 must yield Ready (or InFlight), never Miss.
        let got = match prefetcher.try_claim(3, 0) {
            PrefetchClaim::Ready(r) => r?,
            PrefetchClaim::InFlight(slot) => slot.wait()?,
            PrefetchClaim::Miss => panic!("expected Ready or InFlight for prefetched expert"),
        };
        assert_eq!(got.gate_qt.shape().dims(), &[inter, hidden]);
        assert!(stats.prefetch_issued.load(Ordering::Relaxed) >= 3);

        drop(prefetcher);
        let _ = std::fs::remove_file(&tmp_path);
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn tiered_moe_expand_gpu_budget_promotes_hottest_ram() -> Result<()> {
        let Ok(cuda) = Device::new_cuda(0) else {
            return Ok(());
        };
        let num_experts = 5usize;
        let hidden = 32usize;
        let inter = 64usize;
        let mut blob = Vec::<u8>::new();
        for _ in 0..num_experts * 2 {
            let t = Tensor::zeros((inter, hidden), DType::F32, &Device::Cpu)?;
            let qt = QTensor::quantize(&t, GgmlDType::Q4_0)?;
            std::io::Write::write_all(&mut blob, qt.data()?.as_ref()).unwrap();
        }
        for _ in 0..num_experts {
            let t = Tensor::zeros((hidden, inter), DType::F32, &Device::Cpu)?;
            let qt = QTensor::quantize(&t, GgmlDType::Q4_0)?;
            std::io::Write::write_all(&mut blob, qt.data()?.as_ref()).unwrap();
        }
        let tmp_path = std::env::temp_dir().join(format!(
            "apu_moe_expand_test_{}.bin",
            std::process::id()
        ));
        std::fs::write(&tmp_path, &blob).unwrap();

        let bs = GgmlDType::Q4_0.block_size();
        let ts = GgmlDType::Q4_0.type_size();
        let gate_bytes = inter * hidden / bs * ts;
        let down_bytes = hidden * inter / bs * ts;
        let g_tot = (num_experts * gate_bytes) as u64;
        let disk = LayerExpertDisk {
            file: Arc::new(File::open(&tmp_path).unwrap()),
            gate: TensorSliceSpec {
                dtype: GgmlDType::Q4_0,
                base_offset: 0,
                out_dim: inter,
                in_dim: hidden,
                expert_bytes: gate_bytes,
                per_expert_offsets: None,
            },
            up: TensorSliceSpec {
                dtype: GgmlDType::Q4_0,
                base_offset: g_tot,
                out_dim: inter,
                in_dim: hidden,
                expert_bytes: gate_bytes,
                per_expert_offsets: None,
            },
            down: TensorSliceSpec {
                dtype: GgmlDType::Q4_0,
                base_offset: g_tot * 2,
                out_dim: hidden,
                in_dim: inter,
                expert_bytes: down_bytes,
                per_expert_offsets: None,
            },
        };

        let mut layer = TieredMoeLayer::new(
            Linear::new(Tensor::zeros((num_experts, hidden), DType::F32, &cuda)?, None),
            None,
            None,
            num_experts,
            2,
            true,
            disk,
            1,
            3,
            Arc::new(MoeStatsAtomic::default()),
        );
        for (eid, hits) in [(0usize, 10u64), (1, 50), (2, 25)] {
            let w = layer.disk.load_expert(eid, &Device::Cpu)?;
            layer.insert_ram_with_lru(
                eid,
                CachedExpert {
                    weights: w,
                    last_used: eid as u64,
                    hits,
                },
            );
        }
        let promoted = layer.expand_gpu_budget_and_promote(3, &cuda)?;
        assert_eq!(promoted, 3);
        assert_eq!(layer.resident_counts(), (3, 0, 5));
        assert!(layer.gpu_cache.contains_key(&1));
        assert!(layer.gpu_cache.contains_key(&2));
        assert!(layer.gpu_cache.contains_key(&0));

        let _ = std::fs::remove_file(&tmp_path);
        Ok(())
    }

    #[test]
    fn tiered_moe_normalize_freq_for_decode_unlocks_promotion() -> Result<()> {
        let num_experts = 4usize;
        let hidden = 32usize;
        let inter = 64usize;
        let mut blob = Vec::<u8>::new();
        for _ in 0..num_experts * 2 {
            let t = Tensor::zeros((inter, hidden), DType::F32, &Device::Cpu)?;
            let qt = QTensor::quantize(&t, GgmlDType::Q4_0)?;
            std::io::Write::write_all(&mut blob, qt.data()?.as_ref()).unwrap();
        }
        for _ in 0..num_experts {
            let t = Tensor::zeros((hidden, inter), DType::F32, &Device::Cpu)?;
            let qt = QTensor::quantize(&t, GgmlDType::Q4_0)?;
            std::io::Write::write_all(&mut blob, qt.data()?.as_ref()).unwrap();
        }
        let tmp_path = std::env::temp_dir().join(format!(
            "apu_moe_norm_freq_test_{}.bin",
            std::process::id()
        ));
        std::fs::write(&tmp_path, &blob).unwrap();

        let bs = GgmlDType::Q4_0.block_size();
        let ts = GgmlDType::Q4_0.type_size();
        let gate_bytes = inter * hidden / bs * ts;
        let down_bytes = hidden * inter / bs * ts;
        let g_tot = (num_experts * gate_bytes) as u64;
        let disk = LayerExpertDisk {
            file: Arc::new(File::open(&tmp_path).unwrap()),
            gate: TensorSliceSpec {
                dtype: GgmlDType::Q4_0,
                base_offset: 0,
                out_dim: inter,
                in_dim: hidden,
                expert_bytes: gate_bytes,
                per_expert_offsets: None,
            },
            up: TensorSliceSpec {
                dtype: GgmlDType::Q4_0,
                base_offset: g_tot,
                out_dim: inter,
                in_dim: hidden,
                expert_bytes: gate_bytes,
                per_expert_offsets: None,
            },
            down: TensorSliceSpec {
                dtype: GgmlDType::Q4_0,
                base_offset: g_tot * 2,
                out_dim: hidden,
                in_dim: inter,
                expert_bytes: down_bytes,
                per_expert_offsets: None,
            },
        };

        let mut layer = TieredMoeLayer::new(
            Linear::new(Tensor::zeros((num_experts, hidden), DType::F32, &Device::Cpu)?, None),
            None,
            None,
            num_experts,
            2,
            true,
            disk,
            1,
            3,
            Arc::new(MoeStatsAtomic::default()),
        );
        layer.freq = vec![300, 150, 20, 0];
        let w0 = layer.disk.load_expert(0, &Device::Cpu)?;
        layer.gpu_cache.insert(
            0,
            CachedExpert {
                weights: w0,
                last_used: 1,
                hits: 300,
            },
        );
        let w2 = layer.disk.load_expert(2, &Device::Cpu)?;
        layer.ram_cache.insert(
            2,
            CachedExpert {
                weights: w2,
                last_used: 1,
                hits: 20,
            },
        );

        layer.normalize_freq_for_decode();
        assert_eq!(layer.freq, vec![4, 2, 1, 0]);
        assert_eq!(layer.gpu_cache[&0].hits, 4);
        assert_eq!(layer.ram_cache[&2].hits, 1);

        // With victim_hits=4, after 7 hits expert 3 reaches freq=7 > 4 + 2 and unlocks eviction.
        layer.step = 10;
        let w3 = layer.disk.load_expert(3, &Device::Cpu)?;
        for _ in 0..7 {
            layer.freq[3] += 1;
        }
        assert!(layer.freq[3] >= 4 && layer.freq[3] > layer.find_gpu_victim().unwrap().1 + 2);
        let _ = w3;

        let _ = std::fs::remove_file(&tmp_path);
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_expert_staging_matches_upload_to_device() -> Result<()> {
        let Ok(cuda) = Device::new_cuda(0) else {
            return Ok(());
        };
        let num_experts = 4usize;
        let hidden = 32usize;
        let inter = 64usize;
        let mut seed = 11223344u64;
        let mut rand_vec = |len: usize, scale: f32| -> Vec<f32> {
            let mut v = Vec::with_capacity(len);
            for _ in 0..len {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                v.push((((seed >> 33) as f32 / 2147483648.0) - 1.0) * scale);
            }
            v
        };

        let mut blob = Vec::<u8>::new();
        for _ in 0..num_experts * 2 {
            let t = Tensor::from_vec(rand_vec(inter * hidden, 0.5), (inter, hidden), &Device::Cpu)?;
            let qt = QTensor::quantize(&t, GgmlDType::Q4_0)?;
            std::io::Write::write_all(&mut blob, qt.data()?.as_ref()).unwrap();
        }
        for _ in 0..num_experts {
            let t = Tensor::from_vec(rand_vec(hidden * inter, 0.5), (hidden, inter), &Device::Cpu)?;
            let qt = QTensor::quantize(&t, GgmlDType::Q4_0)?;
            std::io::Write::write_all(&mut blob, qt.data()?.as_ref()).unwrap();
        }
        let tmp_path = std::env::temp_dir().join(format!(
            "apu_moe_staging_test_{}.bin",
            std::process::id()
        ));
        std::fs::write(&tmp_path, &blob).unwrap();

        let bs = GgmlDType::Q4_0.block_size();
        let ts = GgmlDType::Q4_0.type_size();
        let gate_bytes = inter * hidden / bs * ts;
        let down_bytes = hidden * inter / bs * ts;
        let g_tot = (num_experts * gate_bytes) as u64;
        let disk = LayerExpertDisk {
            file: Arc::new(File::open(&tmp_path).unwrap()),
            gate: TensorSliceSpec {
                dtype: GgmlDType::Q4_0,
                base_offset: 0,
                out_dim: inter,
                in_dim: hidden,
                expert_bytes: gate_bytes,
                per_expert_offsets: None,
            },
            up: TensorSliceSpec {
                dtype: GgmlDType::Q4_0,
                base_offset: g_tot,
                out_dim: inter,
                in_dim: hidden,
                expert_bytes: gate_bytes,
                per_expert_offsets: None,
            },
            down: TensorSliceSpec {
                dtype: GgmlDType::Q4_0,
                base_offset: g_tot * 2,
                out_dim: hidden,
                in_dim: inter,
                expert_bytes: down_bytes,
                per_expert_offsets: None,
            },
        };

        let experts: Vec<ExpertWeights> = (0..num_experts)
            .map(|eid| disk.load_expert(eid, &Device::Cpu))
            .collect::<Result<Vec<_>>>()?;
        let x_vec = rand_vec(hidden, 0.6);
        let xs_2d = Tensor::from_slice(&x_vec, (1, hidden), &cuda)?;
        let weights = [0.4f32, 0.25, 0.2, 0.15];

        let mut ref_acc = Tensor::zeros((1, hidden), DType::F32, &cuda)?;
        let mut expert_groups: BTreeMap<usize, Vec<(usize, f32)>> = BTreeMap::new();
        for (eid, &w) in weights.iter().enumerate() {
            let gpu_w = experts[eid].upload_to_device(&cuda)?;
            TieredMoeLayer::run_single_gpu_expert(
                &gpu_w,
                &[(0, w)],
                &xs_2d,
                &mut ref_acc,
                1,
                &cuda,
            )?;
            expert_groups.insert(eid, vec![(0, w)]);
        }

        let mut staging = CudaExpertStaging::new();
        assert!(staging.ensure_layout(&disk, &cuda)?);
        let mut got_acc = Tensor::zeros((1, hidden), DType::F32, &cuda)?;
        let items: Vec<(usize, &ExpertWeights)> =
            experts.iter().enumerate().collect();
        staging.run_ping_pong_batch(&items, &expert_groups, &xs_2d, &mut got_acc, 1, &cuda)?;
        cuda.synchronize()?;

        let r_v = ref_acc.flatten_all()?.to_vec1::<f32>()?;
        let g_v = got_acc.flatten_all()?.to_vec1::<f32>()?;
        let max_err = r_v
            .iter()
            .zip(g_v.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-5,
            "CudaExpertStaging ping-pong mismatch max_err={max_err:.3e}"
        );

        drop(staging);
        let _ = std::fs::remove_file(&tmp_path);
        Ok(())
    }

    #[test]
    fn split_expert_offsets_load_correctly() -> Result<()> {
        let num_experts = 3usize;
        let hidden = 32usize;
        let inter = 32usize;
        let bs = GgmlDType::Q4_0.block_size();
        let ts = GgmlDType::Q4_0.type_size();
        let bytes = inter * hidden / bs * ts;

        let mut blob = vec![0u8; 64]; // header padding
        let mut offsets = Vec::new();
        for e in 0..num_experts {
            let t = Tensor::full((e + 1) as f32, (inter, hidden), &Device::Cpu)?;
            let qt = QTensor::quantize(&t, GgmlDType::Q4_0)?;
            offsets.push(blob.len() as u64);
            std::io::Write::write_all(&mut blob, qt.data()?.as_ref()).unwrap();
            // Interleave arbitrary gap between split expert tensors
            blob.extend_from_slice(&[0u8; 32]);
        }
        let tmp_path = std::env::temp_dir().join(format!(
            "apu_moe_split_offsets_test_{}.bin",
            std::process::id()
        ));
        std::fs::write(&tmp_path, &blob).unwrap();

        let spec = TensorSliceSpec {
            dtype: GgmlDType::Q4_0,
            base_offset: offsets[0],
            out_dim: inter,
            in_dim: hidden,
            expert_bytes: bytes,
            per_expert_offsets: Some(Arc::new(offsets.clone())),
        };
        let disk = LayerExpertDisk {
            file: Arc::new(File::open(&tmp_path).unwrap()),
            gate: spec.clone(),
            up: spec.clone(),
            down: spec,
        };
        for e in 0..num_experts {
            let w = disk.load_expert(e, &Device::Cpu)?;
            let val = w.gate_qt.dequantize(&Device::Cpu)?.mean_all()?.to_scalar::<f32>()?;
            assert!((val - (e + 1) as f32).abs() < 0.25, "expert {e} mean={val}");
        }
        let _ = std::fs::remove_file(&tmp_path);
        Ok(())
    }
}
