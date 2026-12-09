//! Attention & MoE offload backend abstraction (`AttentionBackend`, `MoeExpertBackend`, `ApuBackend`) and CPU AVX2 implementation.

use candle_core::quantized::QMatMul;
use candle_core::{Result, Tensor};
use candle_nn::Module;
use std::ffi::c_int;

pub const D: usize = 128;
pub const PACKED: usize = 64;

/// Unified backend interface for Middle-segment INT4 attention decoding.
///
/// Future hardware backends (e.g., `M2ApuBackend`) only need to implement
/// `decode_middle`, while `decode_middle_strided_into` provides a zero-allocation
/// path for pre-allocated `[h_kv, kv_stride, 64]` memory pools.
pub trait AttentionBackend: Send + Sync {
    fn name(&self) -> &'static str;

    #[allow(clippy::too_many_arguments)]
    fn decode_middle(
        &self,
        q: &[f32],
        k_data: &[u8],
        k_scale: &[f32],
        v_data: &[u8],
        v_scale: &[f32],
        h_q: usize,
        h_kv: usize,
        s_middle: usize,
        attn_scale: f32,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>);

    #[allow(clippy::too_many_arguments)]
    fn decode_middle_strided_into(
        &self,
        q: &[f32],
        k_data: &[u8],
        k_scale: &[f32],
        v_data: &[u8],
        v_scale: &[f32],
        h_q: usize,
        h_kv: usize,
        s_middle: usize,
        kv_stride: usize,
        attn_scale: f32,
        out_o: &mut [f32],
        out_m: &mut [f32],
        out_l: &mut [f32],
    ) {
        assert!(kv_stride >= s_middle);
        if kv_stride == s_middle {
            let (o, m, l) = self.decode_middle(
                q, k_data, k_scale, v_data, v_scale, h_q, h_kv, s_middle, attn_scale,
            );
            out_o[..h_q * D].copy_from_slice(&o);
            out_m[..h_q].copy_from_slice(&m);
            out_l[..h_q].copy_from_slice(&l);
            return;
        }
        let mut kd = Vec::with_capacity(h_kv * s_middle * PACKED);
        let mut ks = Vec::with_capacity(h_kv * s_middle);
        let mut vd = Vec::with_capacity(h_kv * s_middle * PACKED);
        let mut vs = Vec::with_capacity(h_kv * s_middle);
        for kv_h in 0..h_kv {
            let db = kv_h * kv_stride * PACKED;
            let sb = kv_h * kv_stride;
            kd.extend_from_slice(&k_data[db..db + s_middle * PACKED]);
            vd.extend_from_slice(&v_data[db..db + s_middle * PACKED]);
            ks.extend_from_slice(&k_scale[sb..sb + s_middle]);
            vs.extend_from_slice(&v_scale[sb..sb + s_middle]);
        }
        let (o, m, l) =
            self.decode_middle(q, &kd, &ks, &vd, &vs, h_q, h_kv, s_middle, attn_scale);
        out_o[..h_q * D].copy_from_slice(&o);
        out_m[..h_q].copy_from_slice(&m);
        out_l[..h_q].copy_from_slice(&l);
    }
}

/// Cold-expert execution primitive for future APU / CPU near-memory offload.
pub trait MoeExpertBackend: Send + Sync {
    fn forward_expert_cpu(
        &self,
        x_cpu: &Tensor,
        gate: &QMatMul,
        up: &QMatMul,
        down: &QMatMul,
    ) -> Result<Tensor>;
}

/// Unified APU offload hardware abstraction covering both long-context INT4 KV attention
/// and sparse MoE cold-expert execution.
pub trait ApuBackend: AttentionBackend + MoeExpertBackend {}

/// CPU AVX2/FMA INT4 backend statically linked against `apu_cpu_kernel` (zero FFI overhead).
pub struct CpuAvx2Backend;

impl CpuAvx2Backend {
    pub fn new() -> Self {
        if std::env::var_os("APU_BLOCK_SIZE").is_none() {
            // Lock auto L2 + thread-scaling mode without per-call env lookups.
            apu_cpu_kernel::apu_set_block_size(-1);
        }
        Self
    }

    pub fn hardware_summary(&self) -> String {
        let info = apu_cpu_kernel::apu_dispatch_info();
        let avx2 = (info & 1) != 0;
        let avx512 = (info & 2) != 0;
        format!(
            "CpuAvx2Backend(AVX2+FMA={}, AVX512F={}, L2={} KB, threads={}, base_block={})",
            avx2,
            avx512,
            apu_cpu_kernel::apu_l2_cache_kb(),
            apu_cpu_kernel::apu_num_threads(),
            apu_cpu_kernel::apu_block_size()
        )
    }
}

impl Default for CpuAvx2Backend {
    fn default() -> Self {
        Self::new()
    }
}

impl AttentionBackend for CpuAvx2Backend {
    fn name(&self) -> &'static str {
        "CpuAvx2Backend"
    }

    fn decode_middle(
        &self,
        q: &[f32],
        k_data: &[u8],
        k_scale: &[f32],
        v_data: &[u8],
        v_scale: &[f32],
        h_q: usize,
        h_kv: usize,
        s_middle: usize,
        attn_scale: f32,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut out_o = vec![0.0f32; h_q * D];
        let mut out_m = vec![0.0f32; h_q];
        let mut out_l = vec![0.0f32; h_q];
        self.decode_middle_strided_into(
            q, k_data, k_scale, v_data, v_scale, h_q, h_kv, s_middle, s_middle, attn_scale,
            &mut out_o, &mut out_m, &mut out_l,
        );
        (out_o, out_m, out_l)
    }

    fn decode_middle_strided_into(
        &self,
        q: &[f32],
        k_data: &[u8],
        k_scale: &[f32],
        v_data: &[u8],
        v_scale: &[f32],
        h_q: usize,
        h_kv: usize,
        s_middle: usize,
        kv_stride: usize,
        attn_scale: f32,
        out_o: &mut [f32],
        out_m: &mut [f32],
        out_l: &mut [f32],
    ) {
        assert!(kv_stride >= s_middle);
        assert!(q.len() >= h_q * D);
        assert!(out_o.len() >= h_q * D);
        assert!(out_m.len() >= h_q);
        assert!(out_l.len() >= h_q);
        if s_middle > 0 {
            let need_d = h_kv * kv_stride * PACKED;
            let need_s = h_kv * kv_stride;
            assert!(k_data.len() >= need_d && v_data.len() >= need_d);
            assert!(k_scale.len() >= need_s && v_scale.len() >= need_s);
        }
        unsafe {
            if kv_stride == s_middle {
                apu_cpu_kernel::apu_int4_attn_decode_d128(
                    q.as_ptr(),
                    k_data.as_ptr(),
                    k_scale.as_ptr(),
                    v_data.as_ptr(),
                    v_scale.as_ptr(),
                    h_q as c_int,
                    h_kv as c_int,
                    s_middle as c_int,
                    attn_scale,
                    out_o.as_mut_ptr(),
                    out_m.as_mut_ptr(),
                    out_l.as_mut_ptr(),
                );
            } else {
                apu_cpu_kernel::apu_int4_attn_decode_d128_strided(
                    q.as_ptr(),
                    k_data.as_ptr(),
                    k_scale.as_ptr(),
                    v_data.as_ptr(),
                    v_scale.as_ptr(),
                    h_q as c_int,
                    h_kv as c_int,
                    s_middle as c_int,
                    kv_stride as c_int,
                    attn_scale,
                    out_o.as_mut_ptr(),
                    out_m.as_mut_ptr(),
                    out_l.as_mut_ptr(),
                );
            }
        }
    }
}

impl MoeExpertBackend for CpuAvx2Backend {
    fn forward_expert_cpu(
        &self,
        x_cpu: &Tensor,
        gate: &QMatMul,
        up: &QMatMul,
        down: &QMatMul,
    ) -> Result<Tensor> {
        let g = gate.forward(x_cpu)?;
        let u = up.forward(x_cpu)?;
        down.forward(&(candle_nn::ops::silu(&g)? * u)?)
    }
}

impl ApuBackend for CpuAvx2Backend {}
