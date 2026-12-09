//! Pure-Rust Double-Sandwich KV-Cache (`ApuSandwichCache`) + Split-Half INT4 codec.

use crate::backend::{AttentionBackend, D, PACKED};
use candle_core::{DType, Device, Result, Shape, Tensor};
use half::{bf16, f16};
use rayon::prelude::*;
use std::collections::{HashMap, VecDeque};
use std::sync::OnceLock;

const MAX_RECENT_EVICTED: usize = 16;

fn cached_attn_score_budget_bytes(dev: &Device) -> usize {
    if dev.is_cuda() {
        static GPU_SCORE_BUDGET: OnceLock<usize> = OnceLock::new();
        *GPU_SCORE_BUDGET.get_or_init(|| {
            let hw = crate::auto_tune::HardwareProfile::probe(dev);
            crate::auto_tune::compute_attn_score_budget_bytes(&hw)
        })
    } else {
        64 * 1024 * 1024
    }
}

fn tensor_to_f32_vec(t: &Tensor) -> Result<Vec<f32>> {
    match t.dtype() {
        DType::BF16 => {
            let v = t.flatten_all()?.to_vec1::<bf16>()?;
            Ok(v.into_iter().map(|x| x.to_f32()).collect())
        }
        DType::F16 => {
            let v = t.flatten_all()?.to_vec1::<f16>()?;
            Ok(v.into_iter().map(|x| x.to_f32()).collect())
        }
        _ => t.flatten_all()?.to_vec1::<f32>(),
    }
}

fn f32_slice_to_tensor<S: Into<Shape>>(
    v: &[f32],
    shape: S,
    dtype: DType,
    dev: &Device,
) -> Result<Tensor> {
    match dtype {
        DType::BF16 => {
            let v16: Vec<bf16> = v.iter().map(|&x| bf16::from_f32(x)).collect();
            Tensor::from_vec(v16, shape, dev)
        }
        DType::F16 => {
            let v16: Vec<f16> = v.iter().map(|&x| f16::from_f32(x)).collect();
            Tensor::from_vec(v16, shape, dev)
        }
        _ => Tensor::from_slice(v, shape, dev),
    }
}

// ---------------------------------------------------------------------------
// Split-Half INT4 codec (D=128 -> 64 bytes + f32 scale)
// ---------------------------------------------------------------------------

#[inline]
fn pack_int4_split_half_one_scalar(x: &[f32]) -> ([u8; PACKED], f32) {
    debug_assert_eq!(x.len(), D);
    let mut maxv = 0.0f32;
    for &v in &x[..D] {
        let a = v.abs();
        if a > maxv {
            maxv = a;
        }
    }
    let scale = maxv / 7.0;
    let mut packed = [0u8; PACKED];
    if maxv > 0.0 && scale.is_finite() {
        let inv = 1.0 / scale;
        for j in 0..PACKED {
            let q0 = (x[j] * inv).round().clamp(-7.0, 7.0) as i32 + 7;
            let q1 = (x[j + PACKED] * inv).round().clamp(-7.0, 7.0) as i32 + 7;
            packed[j] = (q0 as u8) | ((q1 as u8) << 4);
        }
    } else {
        packed.fill(0x77);
    }
    (packed, if scale.is_finite() { scale } else { 0.0 })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pack_int4_split_half_one_avx2(x: &[f32]) -> ([u8; PACKED], f32) {
    use std::arch::x86_64::*;
    let ptr = x.as_ptr();
    let sign_mask = _mm256_set1_ps(-0.0f32);
    let mut vmax = _mm256_setzero_ps();
    for c in 0..16 {
        let v = _mm256_loadu_ps(ptr.add(c * 8));
        vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sign_mask, v));
    }
    let mut lanes = [0.0f32; 8];
    _mm256_storeu_ps(lanes.as_mut_ptr(), vmax);
    let mut maxv = 0.0f32;
    for &v in &lanes {
        if !v.is_finite() {
            return ([0x77u8; PACKED], 0.0);
        }
        if v > maxv {
            maxv = v;
        }
    }
    let scale = maxv / 7.0;
    if scale == 0.0 || !scale.is_finite() {
        return ([0x77u8; PACKED], 0.0);
    }
    let vinv = _mm256_set1_ps(1.0 / scale);
    let vmin = _mm256_set1_ps(-7.0);
    let vmax_q = _mm256_set1_ps(7.0);
    let voff = _mm256_set1_epi32(7);
    let shuf = _mm256_setr_epi8(
        0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    );
    let mut packed = [0u8; PACKED];
    let dst_ptr = packed.as_mut_ptr();
    for c in 0..8 {
        let x0 = _mm256_loadu_ps(ptr.add(c * 8));
        let x1 = _mm256_loadu_ps(ptr.add(PACKED + c * 8));
        let r0 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(x0, vinv), vmin), vmax_q);
        let r1 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(x1, vinv), vmin), vmax_q);
        let q0 = _mm256_add_epi32(_mm256_cvtps_epi32(r0), voff);
        let q1 = _mm256_add_epi32(_mm256_cvtps_epi32(r1), voff);
        let combined = _mm256_or_si256(q0, _mm256_slli_epi32::<4>(q1));
        let bytes256 = _mm256_shuffle_epi8(combined, shuf);
        let lo32 = _mm_cvtsi128_si32(_mm256_castsi256_si128(bytes256)) as u32;
        let hi32 = _mm_cvtsi128_si32(_mm256_extracti128_si256::<1>(bytes256)) as u32;
        let packed8 = (lo32 as u64) | ((hi32 as u64) << 32);
        std::ptr::copy_nonoverlapping(packed8.to_le_bytes().as_ptr(), dst_ptr.add(c * 8), 8);
    }
    (packed, scale)
}

#[inline]
pub fn pack_int4_split_half_one(x: &[f32]) -> ([u8; PACKED], f32) {
    debug_assert_eq!(x.len(), D);
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            return unsafe { pack_int4_split_half_one_avx2(x) };
        }
    }
    pack_int4_split_half_one_scalar(x)
}

#[inline]
fn pack_int4_split_half_bf16_scalar(x: &[bf16]) -> ([u8; PACKED], f32) {
    debug_assert_eq!(x.len(), D);
    let mut vals = [0.0f32; D];
    let mut maxv = 0.0f32;
    for d in 0..D {
        let v = x[d].to_f32();
        vals[d] = v;
        let a = v.abs();
        if a > maxv {
            maxv = a;
        }
    }
    let scale = maxv / 7.0;
    let mut packed = [0u8; PACKED];
    if maxv > 0.0 && scale.is_finite() {
        let inv = 1.0 / scale;
        for j in 0..PACKED {
            let q0 = (vals[j] * inv).round().clamp(-7.0, 7.0) as i32 + 7;
            let q1 = (vals[j + PACKED] * inv).round().clamp(-7.0, 7.0) as i32 + 7;
            packed[j] = (q0 as u8) | ((q1 as u8) << 4);
        }
    } else {
        packed.fill(0x77);
    }
    (packed, if scale.is_finite() { scale } else { 0.0 })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pack_int4_split_half_bf16_avx2(x: &[bf16]) -> ([u8; PACKED], f32) {
    use std::arch::x86_64::*;

    #[repr(align(32))]
    struct AlignedF32([f32; D]);

    let mut vals = AlignedF32([0.0; D]);
    let src_u16 = x.as_ptr() as *const u16;
    let val_ptr = vals.0.as_mut_ptr();
    let sign_mask = _mm256_set1_ps(-0.0f32);
    let mut vmax = _mm256_setzero_ps();

    for c in 0..16 {
        let raw16 = _mm_loadu_si128(src_u16.add(c * 8) as *const __m128i);
        let i32s = _mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(raw16));
        let vf = _mm256_castsi256_ps(i32s);
        _mm256_store_ps(val_ptr.add(c * 8), vf);
        vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sign_mask, vf));
    }

    let mut lanes = [0.0f32; 8];
    _mm256_storeu_ps(lanes.as_mut_ptr(), vmax);
    let mut maxv = 0.0f32;
    for &v in &lanes {
        if !v.is_finite() {
            return ([0x77u8; PACKED], 0.0);
        }
        if v > maxv {
            maxv = v;
        }
    }
    let scale = maxv / 7.0;
    if scale == 0.0 || !scale.is_finite() {
        return ([0x77u8; PACKED], 0.0);
    }

    let vinv = _mm256_set1_ps(1.0 / scale);
    let vmin = _mm256_set1_ps(-7.0);
    let vmax_q = _mm256_set1_ps(7.0);
    let voff = _mm256_set1_epi32(7);
    let shuf = _mm256_setr_epi8(
        0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    );
    let mut packed = [0u8; PACKED];
    let dst_ptr = packed.as_mut_ptr();
    for c in 0..8 {
        let x0 = _mm256_load_ps(val_ptr.add(c * 8));
        let x1 = _mm256_load_ps(val_ptr.add(PACKED + c * 8));
        let r0 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(x0, vinv), vmin), vmax_q);
        let r1 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(x1, vinv), vmin), vmax_q);
        let q0 = _mm256_add_epi32(_mm256_cvtps_epi32(r0), voff);
        let q1 = _mm256_add_epi32(_mm256_cvtps_epi32(r1), voff);
        let combined = _mm256_or_si256(q0, _mm256_slli_epi32::<4>(q1));
        let bytes256 = _mm256_shuffle_epi8(combined, shuf);
        let lo32 = _mm_cvtsi128_si32(_mm256_castsi256_si128(bytes256)) as u32;
        let hi32 = _mm_cvtsi128_si32(_mm256_extracti128_si256::<1>(bytes256)) as u32;
        let packed8 = (lo32 as u64) | ((hi32 as u64) << 32);
        std::ptr::copy_nonoverlapping(packed8.to_le_bytes().as_ptr(), dst_ptr.add(c * 8), 8);
    }
    (packed, scale)
}

#[inline]
pub fn pack_int4_split_half_bf16(x: &[bf16]) -> ([u8; PACKED], f32) {
    debug_assert_eq!(x.len(), D);
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            return unsafe { pack_int4_split_half_bf16_avx2(x) };
        }
    }
    pack_int4_split_half_bf16_scalar(x)
}

#[inline]
pub fn dequant_int4_split_half_one(packed: &[u8], scale: f32, out: &mut [f32]) {
    debug_assert!(packed.len() >= PACKED && out.len() >= D);
    for j in 0..PACKED {
        let b = packed[j];
        out[j] = ((b & 0x0f) as i32 - 7) as f32 * scale;
        out[j + PACKED] = ((b >> 4) as i32 - 7) as f32 * scale;
    }
}

/// Fast table-lookup dequantisation directly to `half::f16` for prefill Tensor Core tiles.
#[inline]
pub fn dequant_int4_split_half_f16(packed: &[u8], scale: f32, out: &mut [f16]) {
    debug_assert!(packed.len() >= PACKED && out.len() >= D);
    let mut lut = [f16::ZERO; 16];
    for (q, slot) in lut.iter_mut().enumerate().take(15) {
        *slot = f16::from_f32((q as i32 - 7) as f32 * scale);
    }
    for j in 0..PACKED {
        let b = packed[j];
        out[j] = lut[(b & 0x0f) as usize];
        out[j + PACKED] = lut[(b >> 4) as usize];
    }
}

// ---------------------------------------------------------------------------
// Online Softmax merge (CPU slice & Tensor variants)
// ---------------------------------------------------------------------------

pub fn online_softmax_merge_cpu(
    o1: &[f32],
    m1: &[f32],
    l1: &[f32],
    o2: &[f32],
    m2: &[f32],
    l2: &[f32],
    h_q: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut out_o = vec![0.0f32; h_q * D];
    let mut out_m = vec![0.0f32; h_q];
    let mut out_l = vec![0.0f32; h_q];
    for h in 0..h_q {
        let m = m1[h].max(m2[h]);
        let w1 = l1[h] * (m1[h] - m).exp();
        let w2 = l2[h] * (m2[h] - m).exp();
        let l = w1 + w2;
        out_m[h] = m;
        out_l[h] = if l > 0.0 { l } else { 1.0 };
        if l > 0.0 {
            let inv = 1.0 / l;
            let base = h * D;
            for j in 0..D {
                out_o[base + j] = (o1[base + j] * w1 + o2[base + j] * w2) * inv;
            }
        }
    }
    (out_o, out_m, out_l)
}

pub fn online_softmax_merge_tensor(
    o1: &Tensor,
    m1: &Tensor,
    l1: &Tensor,
    o2: &Tensor,
    m2: &Tensor,
    l2: &Tensor,
) -> Result<(Tensor, Tensor, Tensor)> {
    let m = m1.gt(m2)?.where_cond(m1, m2)?;
    let e1 = m1.broadcast_sub(&m)?.exp()?;
    let e2 = m2.broadcast_sub(&m)?.exp()?;
    let w1 = (l1 * &e1)?;
    let w2 = (l2 * &e2)?;
    let l_sum = (&w1 + &w2)?;
    let ones = l_sum.ones_like()?;
    let l_safe = l_sum.gt(0.0f32)?.where_cond(&l_sum, &ones)?;
    let num = (o1.broadcast_mul(&w1.unsqueeze(2)?)? + o2.broadcast_mul(&w2.unsqueeze(2)?)?)?;
    let o = num.broadcast_div(&l_safe.unsqueeze(2)?)?;
    Ok((o, m, l_safe))
}

// ---------------------------------------------------------------------------
// Zero-repeat_kv Grouped Causal Attention
// ---------------------------------------------------------------------------

pub fn grouped_causal_attn(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    index_pos: usize,
    attn_scale: f32,
) -> Result<Tensor> {
    let (_b, h_q, q_len, d) = q.dims4()?;
    let (_b2, h_kv, kv_len, _d2) = k.dims4()?;
    let group = h_q / h_kv;
    let in_dtype = q.dtype();

    let q_3d = q.contiguous()?.reshape((h_kv, group * q_len, d))?;

    let score_budget = cached_attn_score_budget_bytes(q.device());
    let tile_k = crate::auto_tune::compute_attn_tile_k(h_q, q_len, score_budget);
    if q_len > 1 && kv_len > tile_k && index_pos > 0 && kv_len == index_pos + q_len {
        let mut acc: Option<(Tensor, Tensor, Tensor)> = None;
        for t0 in (0..index_pos).step_by(tile_k) {
            let t1 = (t0 + tile_k).min(index_pos);
            let t_len = t1 - t0;
            let k_tile = k.narrow(2, t0, t_len)?.contiguous()?.reshape((h_kv, t_len, d))?;
            let v_tile = v.narrow(2, t0, t_len)?.contiguous()?.reshape((h_kv, t_len, d))?;
            let mut raw_sc = q_3d.matmul(&k_tile.t()?)?;
            if in_dtype != DType::F32 {
                raw_sc = raw_sc.to_dtype(DType::F32)?;
            }
            let scores = (raw_sc * (attn_scale as f64))?.reshape((h_q, q_len, t_len))?;
            let m_t = scores.max(2)?;
            let p_t = scores.broadcast_sub(&m_t.unsqueeze(2)?)?.exp()?;
            let l_t = p_t.sum(2)?;
            let p_mat = if in_dtype != DType::F32 {
                p_t.to_dtype(in_dtype)?
            } else {
                p_t
            };
            let mut o_t = p_mat
                .reshape((h_kv, group * q_len, t_len))?
                .matmul(&v_tile)?
                .reshape((h_q, q_len, d))?;
            if in_dtype != DType::F32 {
                o_t = o_t.to_dtype(DType::F32)?;
            }
            let o_t = o_t.broadcast_div(&l_t.unsqueeze(2)?)?;
            acc = Some(match acc {
                None => (o_t, m_t, l_t),
                Some((o_prev, m_prev, l_prev)) => {
                    online_softmax_merge_tensor(&o_prev, &m_prev, &l_prev, &o_t, &m_t, &l_t)?
                }
            });
        }

        let k_cur = k
            .narrow(2, index_pos, q_len)?
            .contiguous()?
            .reshape((h_kv, q_len, d))?;
        let v_cur = v
            .narrow(2, index_pos, q_len)?
            .contiguous()?
            .reshape((h_kv, q_len, d))?;
        let mask = candle_transformers::utils::build_additive_causal_mask(
            q_len,
            0,
            None,
            q.device(),
            DType::F32,
        )?;
        let mut raw_sc = q_3d.matmul(&k_cur.t()?)?;
        if in_dtype != DType::F32 {
            raw_sc = raw_sc.to_dtype(DType::F32)?;
        }
        let scores = (raw_sc * (attn_scale as f64))?
            .reshape((1, h_q, q_len, q_len))?
            .broadcast_add(&mask)?
            .reshape((h_q, q_len, q_len))?;
        let m_cur = scores.max(2)?;
        let p_cur = scores.broadcast_sub(&m_cur.unsqueeze(2)?)?.exp()?;
        let l_cur = p_cur.sum(2)?;
        let p_mat = if in_dtype != DType::F32 {
            p_cur.to_dtype(in_dtype)?
        } else {
            p_cur
        };
        let mut o_cur = p_mat
            .reshape((h_kv, group * q_len, q_len))?
            .matmul(&v_cur)?
            .reshape((h_q, q_len, d))?;
        if in_dtype != DType::F32 {
            o_cur = o_cur.to_dtype(DType::F32)?;
        }
        let o_cur = o_cur.broadcast_div(&l_cur.unsqueeze(2)?)?;

        let (o_acc, _, _) = match acc {
            Some((o_prev, m_prev, l_prev)) => {
                online_softmax_merge_tensor(&o_prev, &m_prev, &l_prev, &o_cur, &m_cur, &l_cur)?
            }
            None => (o_cur, m_cur, l_cur),
        };
        let out = if in_dtype != DType::F32 {
            o_acc.to_dtype(in_dtype)?
        } else {
            o_acc
        };
        return out.unsqueeze(0);
    }

    let k_3d = k.contiguous()?.reshape((h_kv, kv_len, d))?;
    let v_3d = v.contiguous()?.reshape((h_kv, kv_len, d))?;

    let mut scores = q_3d.matmul(&k_3d.t()?)?;
    if in_dtype != DType::F32 {
        scores = scores.to_dtype(DType::F32)?;
    }
    let mut att = (scores * (attn_scale as f64))?.reshape((1, h_q, q_len, kv_len))?;
    if q_len > 1 {
        let mask = candle_transformers::utils::build_additive_causal_mask(
            q_len,
            index_pos,
            None,
            q.device(),
            DType::F32,
        )?;
        att = att.broadcast_add(&mask)?;
    }
    let att = candle_nn::ops::softmax_last_dim(&att)?;
    let att_v = if in_dtype != DType::F32 {
        att.to_dtype(in_dtype)?
    } else {
        att
    };
    att_v
        .reshape((h_kv, group * q_len, kv_len))?
        .matmul(&v_3d)?
        .reshape((1, h_q, q_len, d))
}

// ---------------------------------------------------------------------------
// Native Full-GPU Layer Cache (for layer 0, layer N-1, or --apu-offload=false)
// ---------------------------------------------------------------------------

pub struct FullGpuLayerCache {
    h_kv: usize,
    head_dim: usize,
    k_buf: Option<Tensor>,
    v_buf: Option<Tensor>,
    len: usize,
    cap: usize,
}

impl FullGpuLayerCache {
    pub fn new(h_kv: usize) -> Self {
        Self::new_with_head_dim(h_kv, D)
    }

    pub fn new_with_head_dim(h_kv: usize, head_dim: usize) -> Self {
        Self {
            h_kv,
            head_dim,
            k_buf: None,
            v_buf: None,
            len: 0,
            cap: 0,
        }
    }

    pub fn clear(&mut self) {
        self.len = 0;
    }

    pub fn truncate_tail(&mut self, n_discard: usize) {
        self.len = self.len.saturating_sub(n_discard);
    }

    fn ensure_capacity(&mut self, needed: usize, dtype: DType, device: &Device) -> Result<()> {
        if needed <= self.cap && self.k_buf.is_some() {
            return Ok(());
        }
        let new_cap = if needed > 4096 {
            needed.next_multiple_of(1024)
        } else {
            512usize.max(self.cap * 2).max(needed)
        };
        let new_k = Tensor::zeros((1, self.h_kv, new_cap, self.head_dim), dtype, device)?;
        let new_v = Tensor::zeros((1, self.h_kv, new_cap, self.head_dim), dtype, device)?;
        if self.len > 0 {
            if let (Some(old_k), Some(old_v)) = (&self.k_buf, &self.v_buf) {
                let uk = old_k.narrow(2, 0, self.len)?.contiguous()?;
                let uv = old_v.narrow(2, 0, self.len)?.contiguous()?;
                new_k.slice_set(&uk, 2, 0)?;
                new_v.slice_set(&uv, 2, 0)?;
            }
        }
        self.k_buf = Some(new_k);
        self.v_buf = Some(new_v);
        self.cap = new_cap;
        Ok(())
    }

    pub fn forward_attn(
        &mut self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        attn_scale: f32,
    ) -> Result<Tensor> {
        let index_pos = self.len;
        let q_len = q.dim(2)?;
        self.ensure_capacity(self.len + q_len, k.dtype(), k.device())?;
        let k_c = k.contiguous()?;
        let v_c = v.contiguous()?;
        self.k_buf.as_ref().unwrap().slice_set(&k_c, 2, self.len)?;
        self.v_buf.as_ref().unwrap().slice_set(&v_c, 2, self.len)?;
        self.len += q_len;

        let k_act = self.k_buf.as_ref().unwrap().narrow(2, 0, self.len)?;
        let v_act = self.v_buf.as_ref().unwrap().narrow(2, 0, self.len)?;
        grouped_causal_attn(q, &k_act, &v_act, index_pos, attn_scale)
    }

    pub fn gpu_kv_bytes(&self) -> usize {
        let elem = self
            .k_buf
            .as_ref()
            .map(|t| t.dtype().size_in_bytes())
            .unwrap_or(4);
        self.len * self.h_kv * self.head_dim * elem * 2
    }
}

// ---------------------------------------------------------------------------
// Sandwich Layer Cache (GPU Sink+Local FP32 + CPU INT4 Middle Pool)
// ---------------------------------------------------------------------------

pub struct PrefillScratch {
    mask_cache: HashMap<(usize, usize), Tensor>,
    k_f16_buf: Vec<f16>,
    v_f16_buf: Vec<f16>,
    k_f32_buf: Vec<f32>,
    v_f32_buf: Vec<f32>,
    #[cfg(feature = "cuda")]
    cuda_mid: crate::cuda_sandwich::CudaMiddleStaging,
}

impl PrefillScratch {
    pub fn new() -> Self {
        Self {
            mask_cache: HashMap::new(),
            k_f16_buf: Vec::new(),
            v_f16_buf: Vec::new(),
            k_f32_buf: Vec::new(),
            v_f32_buf: Vec::new(),
            #[cfg(feature = "cuda")]
            cuda_mid: crate::cuda_sandwich::CudaMiddleStaging::default(),
        }
    }

    pub fn get_causal_mask(
        &mut self,
        q_len: usize,
        offset: usize,
        dev: &Device,
    ) -> Result<Tensor> {
        if let Some(m) = self.mask_cache.get(&(q_len, offset)) {
            return Ok(m.clone());
        }
        let m = candle_transformers::utils::build_additive_causal_mask(
            q_len,
            offset,
            None,
            dev,
            DType::F32,
        )?;
        if self.mask_cache.len() > 32 {
            self.mask_cache.clear();
        }
        self.mask_cache.insert((q_len, offset), m.clone());
        Ok(m)
    }

    /// Releases prefill host/device scratch buffers (causal masks, host staging, GPU INT4 staging).
    pub fn clear(&mut self) {
        self.mask_cache.clear();
        self.k_f16_buf = Vec::new();
        self.v_f16_buf = Vec::new();
        self.k_f32_buf = Vec::new();
        self.v_f32_buf = Vec::new();
        #[cfg(feature = "cuda")]
        self.cuda_mid.clear();
    }
}

impl Default for PrefillScratch {
    fn default() -> Self {
        Self::new()
    }
}

pub struct SandwichCheckpoint {
    sink_len: usize,
    local_len: usize,
    ring_head: usize,
    total_len: usize,
    mid_len: usize,
    k_gpu_host: Option<Vec<f32>>,
    v_gpu_host: Option<Vec<f32>>,
    k_mean_host: Option<Vec<f32>>,
}

pub struct SandwichLayerCache {
    h_q: usize,
    h_kv: usize,
    group: usize,
    sink: usize,
    local: usize,
    gpu_cap: usize,
    init_mid_cap: usize,

    k_gpu_buf: Option<Tensor>,
    v_gpu_buf: Option<Tensor>,
    k_mean: Option<Tensor>,

    sink_len: usize,
    local_len: usize,
    ring_head: usize,
    pub total_len: usize,

    pub mid_len: usize,
    pub mid_cap: usize,
    k_packed: Vec<u8>,
    v_packed: Vec<u8>,
    k_scale: Vec<f32>,
    v_scale: Vec<f32>,

    out_o_cpu: Vec<f32>,
    out_m_cpu: Vec<f32>,
    out_l_cpu: Vec<f32>,

    recent_evicted: VecDeque<(Vec<f32>, Vec<f32>)>,
    generation: u64,
}

impl SandwichLayerCache {
    pub fn new(
        h_q: usize,
        h_kv: usize,
        sink: usize,
        local: usize,
        init_mid_cap: usize,
    ) -> Self {
        assert!(h_q > 0 && h_kv > 0 && h_q % h_kv == 0 && local > 0);
        Self {
            h_q,
            h_kv,
            group: h_q / h_kv,
            sink,
            local,
            gpu_cap: sink + local,
            init_mid_cap: init_mid_cap.max(64),
            k_gpu_buf: None,
            v_gpu_buf: None,
            k_mean: None,
            sink_len: 0,
            local_len: 0,
            ring_head: 0,
            total_len: 0,
            mid_len: 0,
            mid_cap: 0,
            k_packed: Vec::new(),
            v_packed: Vec::new(),
            k_scale: Vec::new(),
            v_scale: Vec::new(),
            out_o_cpu: vec![0.0f32; h_q * D],
            out_m_cpu: vec![0.0f32; h_q],
            out_l_cpu: vec![0.0f32; h_q],
            recent_evicted: VecDeque::with_capacity(MAX_RECENT_EVICTED),
            generation: 0,
        }
    }

    pub fn clear(&mut self) {
        self.sink_len = 0;
        self.local_len = 0;
        self.ring_head = 0;
        self.total_len = 0;
        self.mid_len = 0;
        self.k_mean = None;
        self.recent_evicted.clear();
        self.generation = self.generation.wrapping_add(1);
    }

    fn record_evicted_token(&mut self, k_tok: Vec<f32>, v_tok: Vec<f32>) {
        if self.recent_evicted.len() >= MAX_RECENT_EVICTED {
            self.recent_evicted.pop_front();
        }
        self.recent_evicted.push_back((k_tok, v_tok));
    }

    pub fn would_cross_gpu_cap(&self, cur_pos: usize, add_len: usize) -> bool {
        cur_pos <= self.gpu_cap && cur_pos + add_len > self.gpu_cap
    }

    pub fn truncate_tail(&mut self, n_discard: usize) -> Result<()> {
        if n_discard == 0 {
            return Ok(());
        }
        if n_discard > self.total_len {
            candle_core::bail!(
                "truncate_tail: n_discard={n_discard} > total_len={}",
                self.total_len
            );
        }
        if self.mid_len == 0 {
            self.total_len -= n_discard;
            self.sink_len = self.total_len.min(self.sink);
            self.local_len = self.total_len.saturating_sub(self.sink);
            self.ring_head = 0;
            return Ok(());
        }
        if n_discard > self.local || n_discard > self.mid_len || n_discard > self.recent_evicted.len()
        {
            candle_core::bail!(
                "truncate_tail: cannot discard n_discard={n_discard} (local={}, mid_len={}, recent_evicted={})",
                self.local,
                self.mid_len,
                self.recent_evicted.len()
            );
        }
        let kb = self.k_gpu_buf.as_ref().expect("k_gpu_buf missing during truncate_tail");
        let vb = self.v_gpu_buf.as_ref().expect("v_gpu_buf missing during truncate_tail");
        let dev = kb.device().clone();
        let dtype = kb.dtype();
        for _ in 0..n_discard {
            let (k_ev, v_ev) = self.recent_evicted.pop_back().unwrap();
            self.ring_head = (self.ring_head + self.local - 1) % self.local;
            let slot = self.sink + self.ring_head;
            let tk = f32_slice_to_tensor(&k_ev, (1, self.h_kv, 1, D), dtype, &dev)?;
            let tv = f32_slice_to_tensor(&v_ev, (1, self.h_kv, 1, D), dtype, &dev)?;
            kb.slice_set(&tk, 2, slot)?;
            vb.slice_set(&tv, 2, slot)?;
            self.mid_len -= 1;
            self.total_len -= 1;
        }
        self.generation = self.generation.wrapping_add(1);
        Ok(())
    }

    fn ensure_gpu_buf(&mut self, dtype: DType, device: &Device) -> Result<()> {
        if self.k_gpu_buf.is_none() {
            self.k_gpu_buf = Some(Tensor::zeros(
                (1, self.h_kv, self.gpu_cap, D),
                dtype,
                device,
            )?);
            self.v_gpu_buf = Some(Tensor::zeros(
                (1, self.h_kv, self.gpu_cap, D),
                dtype,
                device,
            )?);
        }
        Ok(())
    }

    fn ensure_mid_capacity(&mut self, needed: usize) {
        if needed <= self.mid_cap {
            return;
        }
        let new_cap = if needed > 4096 {
            needed.next_multiple_of(1024)
        } else {
            self.init_mid_cap.max(self.mid_cap * 2).max(needed)
        };
        let mut new_kp = vec![0u8; self.h_kv * new_cap * PACKED];
        let mut new_vp = vec![0u8; self.h_kv * new_cap * PACKED];
        let mut new_ks = vec![0.0f32; self.h_kv * new_cap];
        let mut new_vs = vec![0.0f32; self.h_kv * new_cap];
        if self.mid_len > 0 {
            let n = self.mid_len;
            for kv_h in 0..self.h_kv {
                let old_db = kv_h * self.mid_cap * PACKED;
                let new_db = kv_h * new_cap * PACKED;
                new_kp[new_db..new_db + n * PACKED]
                    .copy_from_slice(&self.k_packed[old_db..old_db + n * PACKED]);
                new_vp[new_db..new_db + n * PACKED]
                    .copy_from_slice(&self.v_packed[old_db..old_db + n * PACKED]);

                let old_sb = kv_h * self.mid_cap;
                let new_sb = kv_h * new_cap;
                new_ks[new_sb..new_sb + n].copy_from_slice(&self.k_scale[old_sb..old_sb + n]);
                new_vs[new_sb..new_sb + n].copy_from_slice(&self.v_scale[old_sb..old_sb + n]);
            }
        }
        self.k_packed = new_kp;
        self.v_packed = new_vp;
        self.k_scale = new_ks;
        self.v_scale = new_vs;
        self.mid_cap = new_cap;
    }

    /// Quantise `[1, h_kv, n_tok, D]` flattened host buffers into head-major INT4 pool.
    fn append_middle_centered(&mut self, k_c_host: &[f32], v_host: &[f32], n_tok: usize) {
        if n_tok == 0 {
            return;
        }
        self.ensure_mid_capacity(self.mid_len + n_tok);
        if n_tok < 64 {
            for kv_h in 0..self.h_kv {
                for t in 0..n_tok {
                    let src_off = (kv_h * n_tok + t) * D;
                    let (pk, sk) = pack_int4_split_half_one(&k_c_host[src_off..src_off + D]);
                    let (pv, sv) = pack_int4_split_half_one(&v_host[src_off..src_off + D]);
                    let dst_idx = kv_h * self.mid_cap + self.mid_len + t;
                    let db = dst_idx * PACKED;
                    self.k_packed[db..db + PACKED].copy_from_slice(&pk);
                    self.v_packed[db..db + PACKED].copy_from_slice(&pv);
                    self.k_scale[dst_idx] = sk;
                    self.v_scale[dst_idx] = sv;
                }
            }
        } else {
            let cap = self.mid_cap;
            let mid0 = self.mid_len;
            for kv_h in 0..self.h_kv {
                let p_start = (kv_h * cap + mid0) * PACKED;
                let p_len = n_tok * PACKED;
                let s_start = kv_h * cap + mid0;
                let src_h = kv_h * n_tok * D;

                let kp_dst = &mut self.k_packed[p_start..p_start + p_len];
                let ks_dst = &mut self.k_scale[s_start..s_start + n_tok];
                kp_dst
                    .par_chunks_mut(PACKED)
                    .zip(ks_dst.par_iter_mut())
                    .enumerate()
                    .for_each(|(t, (dst_p, dst_s))| {
                        let off = src_h + t * D;
                        let (pk, sk) = pack_int4_split_half_one(&k_c_host[off..off + D]);
                        dst_p.copy_from_slice(&pk);
                        *dst_s = sk;
                    });

                let vp_dst = &mut self.v_packed[p_start..p_start + p_len];
                let vs_dst = &mut self.v_scale[s_start..s_start + n_tok];
                vp_dst
                    .par_chunks_mut(PACKED)
                    .zip(vs_dst.par_iter_mut())
                    .enumerate()
                    .for_each(|(t, (dst_p, dst_s))| {
                        let off = src_h + t * D;
                        let (pv, sv) = pack_int4_split_half_one(&v_host[off..off + D]);
                        dst_p.copy_from_slice(&pv);
                        *dst_s = sv;
                    });
            }
        }
        self.mid_len += n_tok;
    }

    /// Quantise `[1, h_kv, n_tok, D]` flattened BF16 host buffers directly into head-major INT4 pool.
    fn append_middle_centered_bf16(&mut self, k_c_host: &[bf16], v_host: &[bf16], n_tok: usize) {
        if n_tok == 0 {
            return;
        }
        self.ensure_mid_capacity(self.mid_len + n_tok);
        if n_tok < 64 {
            for kv_h in 0..self.h_kv {
                for t in 0..n_tok {
                    let src_off = (kv_h * n_tok + t) * D;
                    let (pk, sk) = pack_int4_split_half_bf16(&k_c_host[src_off..src_off + D]);
                    let (pv, sv) = pack_int4_split_half_bf16(&v_host[src_off..src_off + D]);
                    let dst_idx = kv_h * self.mid_cap + self.mid_len + t;
                    let db = dst_idx * PACKED;
                    self.k_packed[db..db + PACKED].copy_from_slice(&pk);
                    self.v_packed[db..db + PACKED].copy_from_slice(&pv);
                    self.k_scale[dst_idx] = sk;
                    self.v_scale[dst_idx] = sv;
                }
            }
        } else {
            let cap = self.mid_cap;
            let mid0 = self.mid_len;
            for kv_h in 0..self.h_kv {
                let p_start = (kv_h * cap + mid0) * PACKED;
                let p_len = n_tok * PACKED;
                let s_start = kv_h * cap + mid0;
                let src_h = kv_h * n_tok * D;

                let kp_dst = &mut self.k_packed[p_start..p_start + p_len];
                let ks_dst = &mut self.k_scale[s_start..s_start + n_tok];
                kp_dst
                    .par_chunks_mut(PACKED)
                    .zip(ks_dst.par_iter_mut())
                    .enumerate()
                    .for_each(|(t, (dst_p, dst_s))| {
                        let off = src_h + t * D;
                        let (pk, sk) = pack_int4_split_half_bf16(&k_c_host[off..off + D]);
                        dst_p.copy_from_slice(&pk);
                        *dst_s = sk;
                    });

                let vp_dst = &mut self.v_packed[p_start..p_start + p_len];
                let vs_dst = &mut self.v_scale[s_start..s_start + n_tok];
                vp_dst
                    .par_chunks_mut(PACKED)
                    .zip(vs_dst.par_iter_mut())
                    .enumerate()
                    .for_each(|(t, (dst_p, dst_s))| {
                        let off = src_h + t * D;
                        let (pv, sv) = pack_int4_split_half_bf16(&v_host[off..off + D]);
                        dst_p.copy_from_slice(&pv);
                        *dst_s = sv;
                    });
            }
        }
        self.mid_len += n_tok;
    }

    fn ordered_gpu_kv(&self, device: &Device) -> Result<(Tensor, Tensor)> {
        if self.total_len == 0 {
            let empty = Tensor::zeros((1, self.h_kv, 0, D), DType::F32, device)?;
            return Ok((empty.clone(), empty));
        }
        let kb = self.k_gpu_buf.as_ref().unwrap();
        let vb = self.v_gpu_buf.as_ref().unwrap();
        let sk = kb.narrow(2, 0, self.sink_len)?;
        let sv = vb.narrow(2, 0, self.sink_len)?;
        if self.local_len == 0 {
            return Ok((sk.contiguous()?, sv.contiguous()?));
        }
        if self.sink_len == self.sink && (self.local_len < self.local || self.ring_head == 0) {
            let n = self.sink_len + self.local_len;
            return Ok((kb.narrow(2, 0, n)?, vb.narrow(2, 0, n)?));
        }
        if self.local_len < self.local || self.ring_head == 0 {
            let lk = kb.narrow(2, self.sink, self.local_len)?;
            let lv = vb.narrow(2, self.sink, self.local_len)?;
            return Ok((
                Tensor::cat(&[&sk, &lk], 2)?.contiguous()?,
                Tensor::cat(&[&sv, &lv], 2)?.contiguous()?,
            ));
        }
        let s = self.sink;
        let rh = self.ring_head;
        let lk1 = kb.narrow(2, s + rh, self.local - rh)?;
        let lk2 = kb.narrow(2, s, rh)?;
        let lv1 = vb.narrow(2, s + rh, self.local - rh)?;
        let lv2 = vb.narrow(2, s, rh)?;
        Ok((
            Tensor::cat(&[&sk, &lk1, &lk2], 2)?.contiguous()?,
            Tensor::cat(&[&sv, &lv1, &lv2], 2)?.contiguous()?,
        ))
    }

    fn ingest_initial_prefill(
        &mut self,
        k: &Tensor,
        v: &Tensor,
        #[cfg(feature = "cuda")] mut scratch: Option<&mut PrefillScratch>,
        #[cfg(not(feature = "cuda"))] _scratch: Option<&mut PrefillScratch>,
    ) -> Result<()> {
        let dtype = k.dtype();
        self.ensure_gpu_buf(dtype, k.device())?;
        let l = k.dim(2)?;
        let k_buf = self.k_gpu_buf.as_ref().unwrap();
        let v_buf = self.v_gpu_buf.as_ref().unwrap();

        if l <= self.sink {
            k_buf.slice_set(&k.contiguous()?, 2, 0)?;
            v_buf.slice_set(&v.contiguous()?, 2, 0)?;
            self.sink_len = l;
            self.local_len = 0;
            self.ring_head = 0;
        } else if l <= self.gpu_cap {
            k_buf.slice_set(&k.contiguous()?, 2, 0)?;
            v_buf.slice_set(&v.contiguous()?, 2, 0)?;
            self.sink_len = self.sink;
            self.local_len = l - self.sink;
            self.ring_head = 0;
        } else {
            let mean = if dtype != DType::F32 {
                k.to_dtype(DType::F32)?.mean_keepdim(2)?.to_dtype(dtype)?
            } else {
                k.mean_keepdim(2)?
            };
            let k_c = k.broadcast_sub(&mean)?;
            self.k_mean = Some(mean);

            let sk = k_c.narrow(2, 0, self.sink)?.contiguous()?;
            let sv = v.narrow(2, 0, self.sink)?.contiguous()?;
            k_buf.slice_set(&sk, 2, 0)?;
            v_buf.slice_set(&sv, 2, 0)?;

            let lk = k_c.narrow(2, l - self.local, self.local)?.contiguous()?;
            let lv = v.narrow(2, l - self.local, self.local)?.contiguous()?;
            k_buf.slice_set(&lk, 2, self.sink)?;
            v_buf.slice_set(&lv, 2, self.sink)?;

            self.sink_len = self.sink;
            self.local_len = self.local;
            self.ring_head = 0;

            let n_mid = l - self.gpu_cap;
            let km_t = k_c.narrow(2, self.sink, n_mid)?.contiguous()?;
            let vm_t = v.narrow(2, self.sink, n_mid)?.contiguous()?;
            #[allow(unused_mut)]
            let mut gpu_packed = false;
            #[cfg(feature = "cuda")]
            if let Some(sc) = scratch.as_deref_mut() {
                let layer_tag = (self as *const SandwichLayerCache) as usize;
                if sc.cuda_mid.is_deferred_for(layer_tag, self.generation) {
                    gpu_packed = crate::cuda_sandwich::try_pack_middle_kv_cuda(
                        &km_t,
                        &vm_t,
                        self.h_kv,
                        n_mid,
                        layer_tag,
                        self.generation,
                        &mut sc.cuda_mid,
                    )?;
                    if !gpu_packed {
                        sc.cuda_mid.cancel_deferred_if(layer_tag, self.generation);
                    }
                }
            }
            if !gpu_packed {
                if dtype == DType::BF16 {
                    let k_mid = km_t.flatten_all()?.to_vec1::<bf16>()?;
                    let v_mid = vm_t.flatten_all()?.to_vec1::<bf16>()?;
                    self.append_middle_centered_bf16(&k_mid, &v_mid, n_mid);
                } else {
                    let k_mid = tensor_to_f32_vec(&km_t)?;
                    let v_mid = tensor_to_f32_vec(&vm_t)?;
                    self.append_middle_centered(&k_mid, &v_mid, n_mid);
                }
            }
        }
        self.total_len = l;
        Ok(())
    }

    fn ingest_one(&mut self, k_tok: &Tensor, v_tok: &Tensor) -> Result<()> {
        let dtype = k_tok.dtype();
        self.ensure_gpu_buf(dtype, k_tok.device())?;
        let k_c_tok = k_tok.contiguous()?;
        let v_c_tok = v_tok.contiguous()?;

        if self.total_len < self.sink {
            let pos = self.sink_len;
            self.k_gpu_buf.as_ref().unwrap().slice_set(&k_c_tok, 2, pos)?;
            self.v_gpu_buf.as_ref().unwrap().slice_set(&v_c_tok, 2, pos)?;
            self.sink_len += 1;
        } else if self.total_len < self.gpu_cap {
            let pos = self.sink + self.local_len;
            self.k_gpu_buf.as_ref().unwrap().slice_set(&k_c_tok, 2, pos)?;
            self.v_gpu_buf.as_ref().unwrap().slice_set(&v_c_tok, 2, pos)?;
            self.local_len += 1;
        } else if self.total_len == self.gpu_cap {
            let kb = self.k_gpu_buf.as_ref().unwrap();
            let vb = self.v_gpu_buf.as_ref().unwrap();
            let existing = kb.narrow(2, 0, self.gpu_cap)?;
            let all_k = Tensor::cat(&[&existing, &k_c_tok], 2)?;
            let mean = if dtype != DType::F32 {
                all_k.to_dtype(DType::F32)?.mean_keepdim(2)?.to_dtype(dtype)?
            } else {
                all_k.mean_keepdim(2)?
            };
            let centered = existing.broadcast_sub(&mean)?.contiguous()?;
            kb.slice_set(&centered, 2, 0)?;

            let k_new_c = k_c_tok.broadcast_sub(&mean)?.contiguous()?;
            self.k_mean = Some(mean);

            let slot = self.sink;
            let k_ev = tensor_to_f32_vec(&kb.narrow(2, slot, 1)?.contiguous()?)?;
            let v_ev = tensor_to_f32_vec(&vb.narrow(2, slot, 1)?.contiguous()?)?;
            kb.slice_set(&k_new_c, 2, slot)?;
            vb.slice_set(&v_c_tok, 2, slot)?;
            self.append_middle_centered(&k_ev, &v_ev, 1);
            self.record_evicted_token(k_ev, v_ev);
            self.ring_head = 1 % self.local;
        } else {
            let kb = self.k_gpu_buf.as_ref().unwrap();
            let vb = self.v_gpu_buf.as_ref().unwrap();
            let mean = self.k_mean.as_ref().unwrap();
            let k_new_c = k_c_tok.broadcast_sub(mean)?.contiguous()?;

            let slot = self.sink + self.ring_head;
            let k_ev = tensor_to_f32_vec(&kb.narrow(2, slot, 1)?.contiguous()?)?;
            let v_ev = tensor_to_f32_vec(&vb.narrow(2, slot, 1)?.contiguous()?)?;
            kb.slice_set(&k_new_c, 2, slot)?;
            vb.slice_set(&v_c_tok, 2, slot)?;
            self.append_middle_centered(&k_ev, &v_ev, 1);
            self.record_evicted_token(k_ev, v_ev);
            self.ring_head = (self.ring_head + 1) % self.local;
        }

        self.total_len += 1;
        Ok(())
    }

    fn merge_decode_outputs(
        &self,
        gpu_pack: &Tensor,
        out_dtype: DType,
        dev: &Device,
    ) -> Result<Tensor> {
        let gpu_host = gpu_pack.to_vec1::<f32>()?;
        let od = self.h_q * D;
        let o_gpu = &gpu_host[..od];
        let m_gpu = &gpu_host[od..od + self.h_q];
        let l_gpu = &gpu_host[od + self.h_q..od + 2 * self.h_q];
        let (merged_o, _, _) = online_softmax_merge_cpu(
            o_gpu,
            m_gpu,
            l_gpu,
            &self.out_o_cpu,
            &self.out_m_cpu,
            &self.out_l_cpu,
            self.h_q,
        );
        f32_slice_to_tensor(&merged_o, (1, self.h_q, 1, D), out_dtype, dev)
    }

    #[allow(dead_code)]
    pub fn forward_attn(
        &mut self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        attn_scale: f32,
        backend: &dyn AttentionBackend,
    ) -> Result<Tensor> {
        self.forward_attn_inner(q, k, v, attn_scale, backend, None)
    }

    pub fn forward_attn_inner(
        &mut self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        attn_scale: f32,
        backend: &dyn AttentionBackend,
        scratch: Option<&mut PrefillScratch>,
    ) -> Result<Tensor> {
        let q_len = q.dim(2)?;
        let dev = q.device();
        let dtype = q.dtype();

        // Case 1: Initial prefill on empty cache
        if self.total_len == 0 && q_len > 1 {
            let out = grouped_causal_attn(q, k, v, 0, attn_scale)?;
            self.ingest_initial_prefill(k, v, scratch)?;
            return Ok(out);
        }

        // Case 2: Single-token incremental decode
        if q_len == 1 {
            // Steady-state fast path: batch D2H [q, k_ev, v_ev] into 1 sync, launch GPU
            // Sink+Local async before running CPU INT4 pack + AVX2 attention, then merge on GPU.
            if self.total_len > self.gpu_cap {
                self.ensure_gpu_buf(dtype, dev)?;
                let slot = self.sink + self.ring_head;
                let k_new_c = {
                    let mean = self.k_mean.as_ref().unwrap();
                    k.contiguous()?.broadcast_sub(mean)?.contiguous()?
                };
                let v_c_tok = v.contiguous()?;

                let q_flat = q.contiguous()?.flatten_all()?;
                let (k_ev_flat, v_ev_flat) = {
                    let kb = self.k_gpu_buf.as_ref().unwrap();
                    let vb = self.v_gpu_buf.as_ref().unwrap();
                    (
                        kb.narrow(2, slot, 1)?.contiguous()?.flatten_all()?,
                        vb.narrow(2, slot, 1)?.contiguous()?.flatten_all()?,
                    )
                };
                let d2h_t = Tensor::cat(&[&q_flat, &k_ev_flat, &v_ev_flat], 0)?;
                let d2h = tensor_to_f32_vec(&d2h_t)?;
                let q_len_f = self.h_q * D;
                let kv_len_f = self.h_kv * D;
                let q_host = &d2h[..q_len_f];
                let k_ev = &d2h[q_len_f..q_len_f + kv_len_f];
                let v_ev = &d2h[q_len_f + kv_len_f..q_len_f + 2 * kv_len_f];

                let gpu_pack = {
                    let kb = self.k_gpu_buf.as_ref().unwrap();
                    let vb = self.v_gpu_buf.as_ref().unwrap();
                    kb.slice_set(&k_new_c, 2, slot)?;
                    vb.slice_set(&v_c_tok, 2, slot)?;
                    let gpu_len = self.gpu_cap;
                    let k_act = kb.reshape((self.h_kv, gpu_len, D))?;
                    let v_act = vb.reshape((self.h_kv, gpu_len, D))?;
                    let q_3d = q.contiguous()?.reshape((self.h_kv, self.group, D))?;
                    let mut raw_sc = q_3d.matmul(&k_act.t()?)?;
                    if dtype != DType::F32 {
                        raw_sc = raw_sc.to_dtype(DType::F32)?;
                    }
                    let scores = (raw_sc * (attn_scale as f64))?.reshape((self.h_q, gpu_len))?;
                    let m_gpu_t = scores.max(1)?;
                    let p_gpu = scores.broadcast_sub(&m_gpu_t.unsqueeze(1)?)?.exp()?;
                    let l_gpu_t = p_gpu.sum(1)?;
                    let p_mat = if dtype != DType::F32 {
                        p_gpu.to_dtype(dtype)?
                    } else {
                        p_gpu
                    };
                    let mut o_gpu_t = p_mat
                        .reshape((self.h_kv, self.group, gpu_len))?
                        .matmul(&v_act)?
                        .reshape((self.h_q, D))?;
                    if dtype != DType::F32 {
                        o_gpu_t = o_gpu_t.to_dtype(DType::F32)?;
                    }
                    let o_gpu_t = o_gpu_t.broadcast_div(&l_gpu_t.unsqueeze(1)?)?;
                    Tensor::cat(&[&o_gpu_t.flatten_all()?, &m_gpu_t, &l_gpu_t], 0)?
                };

                self.append_middle_centered(k_ev, v_ev, 1);
                self.record_evicted_token(k_ev.to_vec(), v_ev.to_vec());
                self.ring_head = (self.ring_head + 1) % self.local;
                self.total_len += 1;

                backend.decode_middle_strided_into(
                    q_host,
                    &self.k_packed,
                    &self.k_scale,
                    &self.v_packed,
                    &self.v_scale,
                    self.h_q,
                    self.h_kv,
                    self.mid_len,
                    self.mid_cap,
                    attn_scale,
                    &mut self.out_o_cpu,
                    &mut self.out_m_cpu,
                    &mut self.out_l_cpu,
                );
                return self.merge_decode_outputs(&gpu_pack, dtype, dev);
            }

            self.ingest_one(k, v)?;
            let gpu_len = self.sink_len + self.local_len;
            let k_act = self
                .k_gpu_buf
                .as_ref()
                .unwrap()
                .narrow(2, 0, gpu_len)?
                .contiguous()?
                .reshape((self.h_kv, gpu_len, D))?;
            let v_act = self
                .v_gpu_buf
                .as_ref()
                .unwrap()
                .narrow(2, 0, gpu_len)?
                .contiguous()?
                .reshape((self.h_kv, gpu_len, D))?;

            let q_vec = if self.mid_len > 0 {
                Some(tensor_to_f32_vec(&q.contiguous()?)?)
            } else {
                None
            };

            let q_3d = q.contiguous()?.reshape((self.h_kv, self.group, D))?;
            let mut raw_sc = q_3d.matmul(&k_act.t()?)?;
            if dtype != DType::F32 {
                raw_sc = raw_sc.to_dtype(DType::F32)?;
            }
            let scores = (raw_sc * (attn_scale as f64))?.reshape((self.h_q, gpu_len))?;
            let m_gpu_t = scores.max(1)?;
            let p_gpu = scores.broadcast_sub(&m_gpu_t.unsqueeze(1)?)?.exp()?;
            let l_gpu_t = p_gpu.sum(1)?;
            let p_mat = if dtype != DType::F32 {
                p_gpu.to_dtype(dtype)?
            } else {
                p_gpu
            };
            let mut o_gpu_t = p_mat
                .reshape((self.h_kv, self.group, gpu_len))?
                .matmul(&v_act)?
                .reshape((self.h_q, D))?;
            if dtype != DType::F32 {
                o_gpu_t = o_gpu_t.to_dtype(DType::F32)?;
            }
            let o_gpu_t = o_gpu_t.broadcast_div(&l_gpu_t.unsqueeze(1)?)?;

            if self.mid_len == 0 {
                let out = if dtype != DType::F32 {
                    o_gpu_t.to_dtype(dtype)?
                } else {
                    o_gpu_t
                };
                return out.reshape((1, self.h_q, 1, D));
            }

            let gpu_pack = Tensor::cat(&[&o_gpu_t.flatten_all()?, &m_gpu_t, &l_gpu_t], 0)?;
            let q_host = q_vec.unwrap();
            backend.decode_middle_strided_into(
                &q_host,
                &self.k_packed,
                &self.k_scale,
                &self.v_packed,
                &self.v_scale,
                self.h_q,
                self.h_kv,
                self.mid_len,
                self.mid_cap,
                attn_scale,
                &mut self.out_o_cpu,
                &mut self.out_m_cpu,
                &mut self.out_l_cpu,
            );

            return self.merge_decode_outputs(&gpu_pack, dtype, dev);
        }

        // Case 3: Chunked prefill continuation (total_len > 0 && q_len > 1)
        self.ensure_gpu_buf(dtype, dev)?;
        let (mut k_past_gpu, v_past_gpu) = self.ordered_gpu_kv(dev)?;
        let mut k_new = k.contiguous()?;
        if self.k_mean.is_none() && (self.total_len + q_len) > self.gpu_cap {
            let cat = Tensor::cat(&[&k_past_gpu, &k_new], 2)?;
            let mean = if dtype != DType::F32 {
                cat.to_dtype(DType::F32)?.mean_keepdim(2)?.to_dtype(dtype)?
            } else {
                cat.mean_keepdim(2)?
            };
            k_past_gpu = k_past_gpu.broadcast_sub(&mean)?;
            self.k_mean = Some(mean);
        }
        if let Some(mean) = &self.k_mean {
            k_new = k_new.broadcast_sub(mean)?;
        }

        let gpu_len = k_past_gpu.dim(2)?;
        let k_cat = Tensor::cat(&[&k_past_gpu, &k_new], 2)?.contiguous()?;
        let v_cat = Tensor::cat(&[&v_past_gpu, &v.contiguous()?], 2)?.contiguous()?;
        let total_cat = gpu_len + q_len;

        let q_3d = q.contiguous()?.reshape((self.h_kv, self.group * q_len, D))?;
        let k_cat_3d = k_cat.reshape((self.h_kv, total_cat, D))?;
        let v_cat_3d = v_cat.reshape((self.h_kv, total_cat, D))?;

        let mut local_scratch;
        let sc_ref = match scratch {
            Some(s) => s,
            None => {
                local_scratch = PrefillScratch::new();
                &mut local_scratch
            }
        };
        let mask = sc_ref.get_causal_mask(q_len, gpu_len, dev)?;
        let mut raw_sc = q_3d.matmul(&k_cat_3d.t()?)?;
        if dtype != DType::F32 {
            raw_sc = raw_sc.to_dtype(DType::F32)?;
        }
        let scores = (raw_sc * (attn_scale as f64))?
            .reshape((1, self.h_q, q_len, total_cat))?
            .broadcast_add(&mask)?
            .reshape((self.h_q, q_len, total_cat))?;

        let m_gpu = scores.max(2)?; // [h_q, q_len]
        let p_gpu = scores.broadcast_sub(&m_gpu.unsqueeze(2)?)?.exp()?;
        let l_gpu = p_gpu.sum(2)?;
        let p_mat = if dtype != DType::F32 {
            p_gpu.to_dtype(dtype)?
        } else {
            p_gpu
        };
        let mut o_gpu = p_mat
            .reshape((self.h_kv, self.group * q_len, total_cat))?
            .matmul(&v_cat_3d)?
            .reshape((self.h_q, q_len, D))?;
        if dtype != DType::F32 {
            o_gpu = o_gpu.to_dtype(DType::F32)?;
        }
        let o_gpu = o_gpu.broadcast_div(&l_gpu.unsqueeze(2)?)?;

        let layer_tag = (self as *const SandwichLayerCache) as usize;
        let generation = self.generation;
        #[cfg(feature = "cuda")]
        let active_mid_len = sc_ref
            .cuda_mid
            .active_mid_len(layer_tag, generation, self.mid_len);
        #[cfg(not(feature = "cuda"))]
        let active_mid_len = self.mid_len;

        let (mut o_acc, mut m_acc, mut l_acc) = (o_gpu, m_gpu, l_gpu);
        let mut fused_out: Option<Tensor> = None;
        if active_mid_len > 0 {
            let mid_cap = self.mid_cap;
            let k_packed = &self.k_packed;
            let k_scale = &self.k_scale;
            let v_packed = &self.v_packed;
            let v_scale = &self.v_scale;

            if dev.is_cuda() {
                let mut used_direct_cuda = false;
                #[cfg(feature = "cuda")]
                {
                    let q_head = q.squeeze(0)?.contiguous()?;
                    if let Some((o_mid, m_mid, l_mid)) =
                        crate::cuda_sandwich::try_prefill_middle_int4_cuda_any(
                            &q_head,
                            k_packed,
                            k_scale,
                            v_packed,
                            v_scale,
                            self.h_q,
                            self.h_kv,
                            q_len,
                            active_mid_len,
                            mid_cap,
                            layer_tag,
                            generation,
                            attn_scale,
                            &mut sc_ref.cuda_mid,
                        )?
                    {
                        if let Some(merged) = crate::cuda_sandwich::try_online_softmax_merge_cuda(
                            &o_acc, &m_acc, &l_acc, &o_mid, &m_mid, &l_mid, dtype,
                        )? {
                            fused_out = Some(merged);
                        } else {
                            (o_acc, m_acc, l_acc) = online_softmax_merge_tensor(
                                &o_acc, &m_acc, &l_acc, &o_mid, &m_mid, &l_mid,
                            )?;
                        }
                        used_direct_cuda = true;
                    }
                }
                if !used_direct_cuda {
                    let score_budget = cached_attn_score_budget_bytes(dev);
                    let tile = crate::auto_tune::compute_middle_fallback_tile(
                        self.h_q,
                        self.h_kv,
                        q_len,
                        D,
                        2,
                        score_budget,
                    );
                    let q_3d_f16 = if dtype == DType::F16 {
                        (&q_3d * (attn_scale as f64))?
                    } else {
                        (&q_3d.to_dtype(DType::F32)? * (attn_scale as f64))?.to_dtype(DType::F16)?
                    };
                    for t0 in (0..self.mid_len).step_by(tile) {
                        let t1 = (t0 + tile).min(self.mid_len);
                        let t_len = t1 - t0;
                        let need = self.h_kv * t_len * D;
                        if sc_ref.k_f16_buf.len() < need {
                            sc_ref.k_f16_buf.resize(need, f16::ZERO);
                            sc_ref.v_f16_buf.resize(need, f16::ZERO);
                        }
                        let k_slice = &mut sc_ref.k_f16_buf[..need];
                        let v_slice = &mut sc_ref.v_f16_buf[..need];
                        rayon::join(
                            || {
                                k_slice.par_chunks_mut(D).enumerate().for_each(|(row, dst)| {
                                    let kv_h = row / t_len;
                                    let t = row % t_len;
                                    let idx = kv_h * mid_cap + t0 + t;
                                    dequant_int4_split_half_f16(
                                        &k_packed[idx * PACKED..(idx + 1) * PACKED],
                                        k_scale[idx],
                                        dst,
                                    );
                                });
                            },
                            || {
                                v_slice.par_chunks_mut(D).enumerate().for_each(|(row, dst)| {
                                    let kv_h = row / t_len;
                                    let t = row % t_len;
                                    let idx = kv_h * mid_cap + t0 + t;
                                    dequant_int4_split_half_f16(
                                        &v_packed[idx * PACKED..(idx + 1) * PACKED],
                                        v_scale[idx],
                                        dst,
                                    );
                                });
                            },
                        );
                        let k_t = Tensor::from_slice(k_slice, (self.h_kv, t_len, D), dev)?;
                        let v_t = Tensor::from_slice(v_slice, (self.h_kv, t_len, D), dev)?;
                        let sc_t = q_3d_f16
                            .matmul(&k_t.t()?)?
                            .to_dtype(DType::F32)?
                            .reshape((self.h_q, q_len, t_len))?;
                        let m_t = sc_t.max(2)?;
                        let p_t = sc_t.broadcast_sub(&m_t.unsqueeze(2)?)?.exp()?;
                        let l_t = p_t.sum(2)?;
                        let o_t = p_t
                            .to_dtype(DType::F16)?
                            .reshape((self.h_kv, self.group * q_len, t_len))?
                            .matmul(&v_t)?
                            .to_dtype(DType::F32)?
                            .reshape((self.h_q, q_len, D))?
                            .broadcast_div(&l_t.unsqueeze(2)?)?;
                        (o_acc, m_acc, l_acc) =
                            online_softmax_merge_tensor(&o_acc, &m_acc, &l_acc, &o_t, &m_t, &l_t)?;
                    }
                }
            } else {
                let score_budget = cached_attn_score_budget_bytes(dev);
                let tile = crate::auto_tune::compute_middle_fallback_tile(
                    self.h_q,
                    self.h_kv,
                    q_len,
                    D,
                    4,
                    score_budget,
                );
                for t0 in (0..self.mid_len).step_by(tile) {
                    let t1 = (t0 + tile).min(self.mid_len);
                    let t_len = t1 - t0;
                    let need = self.h_kv * t_len * D;
                    if sc_ref.k_f32_buf.len() < need {
                        sc_ref.k_f32_buf.resize(need, 0.0);
                        sc_ref.v_f32_buf.resize(need, 0.0);
                    }
                    let k_slice = &mut sc_ref.k_f32_buf[..need];
                    let v_slice = &mut sc_ref.v_f32_buf[..need];
                    rayon::join(
                        || {
                            k_slice.par_chunks_mut(D).enumerate().for_each(|(row, dst)| {
                                let kv_h = row / t_len;
                                let t = row % t_len;
                                let idx = kv_h * mid_cap + t0 + t;
                                dequant_int4_split_half_one(
                                    &k_packed[idx * PACKED..(idx + 1) * PACKED],
                                    k_scale[idx],
                                    dst,
                                );
                            });
                        },
                        || {
                            v_slice.par_chunks_mut(D).enumerate().for_each(|(row, dst)| {
                                let kv_h = row / t_len;
                                let t = row % t_len;
                                let idx = kv_h * mid_cap + t0 + t;
                                dequant_int4_split_half_one(
                                    &v_packed[idx * PACKED..(idx + 1) * PACKED],
                                    v_scale[idx],
                                    dst,
                                );
                            });
                        },
                    );
                    let k_t = Tensor::from_slice(k_slice, (self.h_kv, t_len, D), dev)?;
                    let v_t = Tensor::from_slice(v_slice, (self.h_kv, t_len, D), dev)?;
                    let sc_t = (q_3d.matmul(&k_t.t()?)? * (attn_scale as f64))?
                        .reshape((self.h_q, q_len, t_len))?;
                    let m_t = sc_t.max(2)?;
                    let p_t = sc_t.broadcast_sub(&m_t.unsqueeze(2)?)?.exp()?;
                    let l_t = p_t.sum(2)?;
                    let o_t = p_t
                        .reshape((self.h_kv, self.group * q_len, t_len))?
                        .matmul(&v_t)?
                        .reshape((self.h_q, q_len, D))?
                        .broadcast_div(&l_t.unsqueeze(2)?)?;
                    (o_acc, m_acc, l_acc) =
                        online_softmax_merge_tensor(&o_acc, &m_acc, &l_acc, &o_t, &m_t, &l_t)?;
                }
            }
        }

        // Bulk-update GPU [Sink | Local] and CPU INT4 Middle pool
        let kb = self.k_gpu_buf.as_ref().unwrap();
        let vb = self.v_gpu_buf.as_ref().unwrap();
        if total_cat <= self.sink {
            kb.slice_set(&k_cat, 2, 0)?;
            vb.slice_set(&v_cat, 2, 0)?;
            self.sink_len = total_cat;
            self.local_len = 0;
            self.ring_head = 0;
        } else if total_cat <= self.gpu_cap {
            kb.slice_set(&k_cat, 2, 0)?;
            vb.slice_set(&v_cat, 2, 0)?;
            self.sink_len = self.sink;
            self.local_len = total_cat - self.sink;
            self.ring_head = 0;
        } else {
            let sk = k_cat.narrow(2, 0, self.sink)?.contiguous()?;
            let sv = v_cat.narrow(2, 0, self.sink)?.contiguous()?;
            kb.slice_set(&sk, 2, 0)?;
            vb.slice_set(&sv, 2, 0)?;

            let n_mid = total_cat - self.gpu_cap;
            let lk = k_cat.narrow(2, total_cat - self.local, self.local)?.contiguous()?;
            let lv = v_cat.narrow(2, total_cat - self.local, self.local)?.contiguous()?;
            let km_t = k_cat.narrow(2, self.sink, n_mid)?.contiguous()?;
            let vm_t = v_cat.narrow(2, self.sink, n_mid)?.contiguous()?;
            kb.slice_set(&lk, 2, self.sink)?;
            vb.slice_set(&lv, 2, self.sink)?;
            #[allow(unused_mut)]
            let mut gpu_packed = false;
            #[cfg(feature = "cuda")]
            if sc_ref.cuda_mid.is_deferred_for(layer_tag, generation) {
                gpu_packed = crate::cuda_sandwich::try_pack_middle_kv_cuda(
                    &km_t,
                    &vm_t,
                    self.h_kv,
                    n_mid,
                    layer_tag,
                    generation,
                    &mut sc_ref.cuda_mid,
                )?;
                if !gpu_packed {
                    sc_ref.cuda_mid.cancel_deferred_if(layer_tag, generation);
                }
            }
            if !gpu_packed {
                if dtype == DType::BF16 {
                    let km_flat = km_t.flatten_all()?;
                    let vm_flat = vm_t.flatten_all()?;
                    let half_n = km_flat.elem_count();
                    let kv_mid = Tensor::cat(&[&km_flat, &vm_flat], 0)?.to_vec1::<bf16>()?;
                    let (k_mid, v_mid) = kv_mid.split_at(half_n);
                    self.append_middle_centered_bf16(k_mid, v_mid, n_mid);
                    let keep = n_mid.min(MAX_RECENT_EVICTED);
                    for t in (n_mid - keep)..n_mid {
                        let mut kt = Vec::with_capacity(self.h_kv * D);
                        let mut vt = Vec::with_capacity(self.h_kv * D);
                        for h in 0..self.h_kv {
                            let off = (h * n_mid + t) * D;
                            kt.extend(k_mid[off..off + D].iter().map(|x| x.to_f32()));
                            vt.extend(v_mid[off..off + D].iter().map(|x| x.to_f32()));
                        }
                        self.record_evicted_token(kt, vt);
                    }
                } else {
                    let k_mid = tensor_to_f32_vec(&km_t)?;
                    let v_mid = tensor_to_f32_vec(&vm_t)?;
                    self.append_middle_centered(&k_mid, &v_mid, n_mid);
                    let keep = n_mid.min(MAX_RECENT_EVICTED);
                    for t in (n_mid - keep)..n_mid {
                        let mut kt = Vec::with_capacity(self.h_kv * D);
                        let mut vt = Vec::with_capacity(self.h_kv * D);
                        for h in 0..self.h_kv {
                            let off = (h * n_mid + t) * D;
                            kt.extend_from_slice(&k_mid[off..off + D]);
                            vt.extend_from_slice(&v_mid[off..off + D]);
                        }
                        self.record_evicted_token(kt, vt);
                    }
                }
            }
            self.sink_len = self.sink;
            self.local_len = self.local;
            self.ring_head = 0;
        }
        self.total_len += q_len;
        let out = if let Some(out_merged) = fused_out {
            out_merged
        } else if dtype != DType::F32 {
            o_acc.to_dtype(dtype)?
        } else {
            o_acc
        };
        out.unsqueeze(0)
    }

    pub fn gpu_kv_bytes(&self) -> usize {
        let elem = self
            .k_gpu_buf
            .as_ref()
            .map(|t| t.dtype().size_in_bytes())
            .unwrap_or(4);
        let mut b = (self.sink_len + self.local_len) * self.h_kv * D * elem * 2;
        if self.k_mean.is_some() {
            b += self.h_kv * D * elem;
        }
        b
    }

    pub fn cpu_int4_bytes(&self) -> usize {
        self.mid_len * self.h_kv * (PACKED + 4) * 2
    }

    pub fn snapshot(&self) -> Result<SandwichCheckpoint> {
        let k_gpu_host = match &self.k_gpu_buf {
            Some(kb) if self.sink_len + self.local_len > 0 => Some(tensor_to_f32_vec(kb)?),
            _ => None,
        };
        let v_gpu_host = match &self.v_gpu_buf {
            Some(vb) if self.sink_len + self.local_len > 0 => Some(tensor_to_f32_vec(vb)?),
            _ => None,
        };
        let k_mean_host = match &self.k_mean {
            Some(m) => Some(tensor_to_f32_vec(m)?),
            None => None,
        };
        Ok(SandwichCheckpoint {
            sink_len: self.sink_len,
            local_len: self.local_len,
            ring_head: self.ring_head,
            total_len: self.total_len,
            mid_len: self.mid_len,
            k_gpu_host,
            v_gpu_host,
            k_mean_host,
        })
    }

    pub fn restore(&mut self, ckpt: &SandwichCheckpoint) -> Result<()> {
        if ckpt.mid_len > self.mid_cap {
            candle_core::bail!(
                "cannot restore checkpoint with mid_len={} > current mid_cap={}",
                ckpt.mid_len,
                self.mid_cap
            );
        }
        self.sink_len = ckpt.sink_len;
        self.local_len = ckpt.local_len;
        self.ring_head = ckpt.ring_head;
        self.total_len = ckpt.total_len;
        self.mid_len = ckpt.mid_len;
        self.generation = self.generation.wrapping_add(1);

        if let (Some(kg), Some(vg)) = (&ckpt.k_gpu_host, &ckpt.v_gpu_host) {
            let kb = self.k_gpu_buf.as_ref().expect("k_gpu_buf missing during restore");
            let vb = self.v_gpu_buf.as_ref().expect("v_gpu_buf missing during restore");
            let dev = kb.device().clone();
            let dtype = kb.dtype();
            let src_k = f32_slice_to_tensor(kg, (1, self.h_kv, self.gpu_cap, D), dtype, &dev)?;
            let src_v = f32_slice_to_tensor(vg, (1, self.h_kv, self.gpu_cap, D), dtype, &dev)?;
            kb.slice_set(&src_k, 2, 0)?;
            vb.slice_set(&src_v, 2, 0)?;
        }
        self.k_mean = match &ckpt.k_mean_host {
            Some(km) => {
                let kb = self
                    .k_gpu_buf
                    .as_ref()
                    .expect("k_gpu_buf missing during k_mean restore");
                let dev = kb.device().clone();
                let dtype = kb.dtype();
                Some(f32_slice_to_tensor(km, (1, self.h_kv, 1, D), dtype, &dev)?)
            }
            None => None,
        };
        self.recent_evicted.clear();
        Ok(())
    }

    #[cfg(test)]
    fn dequant_full_effective_kv(&self, device: &Device) -> Result<(Tensor, Tensor)> {
        let (k_gpu, v_gpu) = self.ordered_gpu_kv(device)?;
        if self.mid_len == 0 {
            return Ok((k_gpu, v_gpu));
        }
        let mut k_mid = vec![0.0f32; self.h_kv * self.mid_len * D];
        let mut v_mid = vec![0.0f32; self.h_kv * self.mid_len * D];
        for kv_h in 0..self.h_kv {
            for t in 0..self.mid_len {
                let idx = kv_h * self.mid_cap + t;
                let dst = (kv_h * self.mid_len + t) * D;
                dequant_int4_split_half_one(
                    &self.k_packed[idx * PACKED..(idx + 1) * PACKED],
                    self.k_scale[idx],
                    &mut k_mid[dst..dst + D],
                );
                dequant_int4_split_half_one(
                    &self.v_packed[idx * PACKED..(idx + 1) * PACKED],
                    self.v_scale[idx],
                    &mut v_mid[dst..dst + D],
                );
            }
        }
        let km = Tensor::from_vec(k_mid, (1, self.h_kv, self.mid_len, D), device)?;
        let vm = Tensor::from_vec(v_mid, (1, self.h_kv, self.mid_len, D), device)?;
        let ks = k_gpu.narrow(2, 0, self.sink)?;
        let kl = k_gpu.narrow(2, self.sink, self.local_len)?;
        let vs = v_gpu.narrow(2, 0, self.sink)?;
        let vl = v_gpu.narrow(2, self.sink, self.local_len)?;
        Ok((
            Tensor::cat(&[&ks, &km, &kl], 2)?.contiguous()?,
            Tensor::cat(&[&vs, &vm, &vl], 2)?.contiguous()?,
        ))
    }
}

// ---------------------------------------------------------------------------
// ApuSandwichCache (Layer-Depth Sandwich Container)
// ---------------------------------------------------------------------------

pub enum LayerCache {
    FullGpu(FullGpuLayerCache),
    Sandwich(SandwichLayerCache),
}

pub struct CacheStats {
    pub total_len: usize,
    pub mid_len: usize,
    pub offloaded_layers: usize,
    pub gpu_kv_mb: f64,
    pub cpu_int4_mb: f64,
}

pub enum LayerCheckpoint {
    FullGpu(usize),
    Sandwich(SandwichCheckpoint),
}

pub struct CacheCheckpoint {
    layers: Vec<LayerCheckpoint>,
}

pub struct ApuSandwichCache {
    layers: Vec<LayerCache>,
    backend: Box<dyn AttentionBackend>,
    scratch: PrefillScratch,
}

impl ApuSandwichCache {
    pub fn new(
        n_layers: usize,
        h_q: usize,
        h_kv: usize,
        sink: usize,
        local: usize,
        apu_offload: bool,
        backend: Box<dyn AttentionBackend>,
    ) -> Self {
        Self::new_with_head_dim(n_layers, h_q, h_kv, D, sink, local, apu_offload, backend)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_head_dim(
        n_layers: usize,
        h_q: usize,
        h_kv: usize,
        head_dim: usize,
        sink: usize,
        local: usize,
        apu_offload: bool,
        backend: Box<dyn AttentionBackend>,
    ) -> Self {
        let mut offload = apu_offload && n_layers >= 3;
        if offload && head_dim != D {
            eprintln!(
                "[APU Cache] head_dim={head_dim} != {D}: using FullGpu KV-Cache (INT4 offload requires D={D})"
            );
            offload = false;
        }
        let mut layers = Vec::with_capacity(n_layers);
        for idx in 0..n_layers {
            let is_edge = idx == 0 || idx + 1 == n_layers;
            if offload && !is_edge {
                layers.push(LayerCache::Sandwich(SandwichLayerCache::new(
                    h_q, h_kv, sink, local, 1024,
                )));
            } else {
                layers.push(LayerCache::FullGpu(FullGpuLayerCache::new_with_head_dim(
                    h_kv, head_dim,
                )));
            }
        }
        Self {
            layers,
            backend,
            scratch: PrefillScratch::new(),
        }
    }

    pub fn clear(&mut self) {
        for layer in &mut self.layers {
            match layer {
                LayerCache::FullGpu(c) => c.clear(),
                LayerCache::Sandwich(c) => c.clear(),
            }
        }
        self.scratch.clear();
    }

    /// Reclaims temporary prefill scratch buffers so Decode retains maximum VRAM/RAM headroom.
    pub fn release_prefill_scratch(&mut self) {
        self.scratch.clear();
    }

    pub fn begin_layer_prefill(
        &mut self,
        layer_idx: usize,
        expected_add_tokens: usize,
        device: &Device,
    ) -> Result<()> {
        #[cfg(feature = "cuda")]
        if expected_add_tokens >= 512 && device.is_cuda() {
            if let LayerCache::Sandwich(c) = &self.layers[layer_idx] {
                let layer_tag = (c as *const SandwichLayerCache) as usize;
                let max_total_mid = c.mid_len + expected_add_tokens;
                let _ = self.scratch.cuda_mid.begin_deferred_layer(
                    layer_tag,
                    c.generation,
                    c.h_kv,
                    c.mid_len,
                    c.mid_cap,
                    max_total_mid,
                    &c.k_packed,
                    &c.k_scale,
                    &c.v_packed,
                    &c.v_scale,
                    device,
                )?;
            }
        }
        #[cfg(not(feature = "cuda"))]
        let _ = (layer_idx, expected_add_tokens, device);
        Ok(())
    }

    pub fn flush_layer_prefill(&mut self, layer_idx: usize, device: &Device) -> Result<()> {
        #[cfg(feature = "cuda")]
        if let LayerCache::Sandwich(c) = &mut self.layers[layer_idx] {
            let layer_tag = (c as *const SandwichLayerCache) as usize;
            if let Some(new_mid_len) = self
                .scratch
                .cuda_mid
                .deferred_new_mid_len(layer_tag, c.generation)
            {
                c.ensure_mid_capacity(new_mid_len);
                if let Some((base, new_len)) = self.scratch.cuda_mid.flush_deferred_layer(
                    layer_tag,
                    c.generation,
                    &mut c.k_packed,
                    &mut c.k_scale,
                    &mut c.v_packed,
                    &mut c.v_scale,
                    c.mid_cap,
                    device,
                )? {
                    c.mid_len = new_len;
                    let added = new_len.saturating_sub(base);
                    let keep = added.min(MAX_RECENT_EVICTED);
                    for t in (new_len - keep)..new_len {
                        let mut kt = Vec::with_capacity(c.h_kv * D);
                        let mut vt = Vec::with_capacity(c.h_kv * D);
                        let mut k_tmp = [0.0f32; D];
                        let mut v_tmp = [0.0f32; D];
                        for h in 0..c.h_kv {
                            let idx = h * c.mid_cap + t;
                            dequant_int4_split_half_one(
                                &c.k_packed[idx * PACKED..(idx + 1) * PACKED],
                                c.k_scale[idx],
                                &mut k_tmp,
                            );
                            dequant_int4_split_half_one(
                                &c.v_packed[idx * PACKED..(idx + 1) * PACKED],
                                c.v_scale[idx],
                                &mut v_tmp,
                            );
                            kt.extend_from_slice(&k_tmp);
                            vt.extend_from_slice(&v_tmp);
                        }
                        c.record_evicted_token(kt, vt);
                    }
                }
            }
        }
        #[cfg(not(feature = "cuda"))]
        let _ = (layer_idx, device);
        Ok(())
    }

    pub fn truncate_tail(&mut self, n_discard: usize) -> Result<()> {
        if n_discard == 0 {
            return Ok(());
        }
        for layer in &mut self.layers {
            match layer {
                LayerCache::FullGpu(c) => c.truncate_tail(n_discard),
                LayerCache::Sandwich(c) => c.truncate_tail(n_discard)?,
            }
        }
        Ok(())
    }

    pub fn would_cross_gpu_cap(&self, cur_pos: usize, add_len: usize) -> bool {
        self.layers.iter().any(|layer| match layer {
            LayerCache::FullGpu(_) => false,
            LayerCache::Sandwich(c) => c.would_cross_gpu_cap(cur_pos, add_len),
        })
    }

    pub fn snapshot(&self) -> Result<CacheCheckpoint> {
        let mut layers = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            match layer {
                LayerCache::FullGpu(c) => layers.push(LayerCheckpoint::FullGpu(c.len)),
                LayerCache::Sandwich(c) => layers.push(LayerCheckpoint::Sandwich(c.snapshot()?)),
            }
        }
        Ok(CacheCheckpoint { layers })
    }

    pub fn restore(&mut self, ckpt: &CacheCheckpoint) -> Result<()> {
        if ckpt.layers.len() != self.layers.len() {
            candle_core::bail!(
                "checkpoint layer count mismatch: {} != {}",
                ckpt.layers.len(),
                self.layers.len()
            );
        }
        for (layer, saved) in self.layers.iter_mut().zip(ckpt.layers.iter()) {
            match (layer, saved) {
                (LayerCache::FullGpu(c), LayerCheckpoint::FullGpu(saved_len)) => {
                    if *saved_len > c.cap {
                        candle_core::bail!(
                            "cannot restore FullGpu layer len={} > cap={}",
                            saved_len,
                            c.cap
                        );
                    }
                    c.len = *saved_len;
                }
                (LayerCache::Sandwich(c), LayerCheckpoint::Sandwich(sc)) => c.restore(sc)?,
                _ => candle_core::bail!("checkpoint layer variant mismatch"),
            }
        }
        Ok(())
    }

    pub fn forward_layer(
        &mut self,
        layer_idx: usize,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        attn_scale: f32,
    ) -> Result<Tensor> {
        match &mut self.layers[layer_idx] {
            LayerCache::FullGpu(c) => c.forward_attn(q, k, v, attn_scale),
            LayerCache::Sandwich(c) => c.forward_attn_inner(
                q,
                k,
                v,
                attn_scale,
                self.backend.as_ref(),
                Some(&mut self.scratch),
            ),
        }
    }

    pub fn stats(&self) -> CacheStats {
        let mut total_len = 0usize;
        let mut mid_len = 0usize;
        let mut offloaded_layers = 0usize;
        let mut gpu_b = 0usize;
        let mut cpu_b = 0usize;

        for layer in &self.layers {
            match layer {
                LayerCache::FullGpu(c) => {
                    total_len = total_len.max(c.len);
                    gpu_b += c.gpu_kv_bytes();
                }
                LayerCache::Sandwich(c) => {
                    offloaded_layers += 1;
                    total_len = total_len.max(c.total_len);
                    mid_len = mid_len.max(c.mid_len);
                    gpu_b += c.gpu_kv_bytes();
                    cpu_b += c.cpu_int4_bytes();
                }
            }
        }
        CacheStats {
            total_len,
            mid_len,
            offloaded_layers,
            gpu_kv_mb: gpu_b as f64 / (1024.0 * 1024.0),
            cpu_int4_mb: cpu_b as f64 / (1024.0 * 1024.0),
        }
    }
}

// ---------------------------------------------------------------------------
// Stage 1 Unit Tests (max_abs_err < 1e-4)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::CpuAvx2Backend;

    fn pseudo_rand_vec(len: usize, seed: &mut u64, scale: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            *seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((*seed >> 33) as f32 / 2147483648.0) - 1.0;
            out.push(u * scale);
        }
        out
    }

    fn run_sequence_check(
        device: &Device,
        prefill_chunks: &[usize],
        n_decode: usize,
        init_mid_cap: usize,
    ) -> Result<()> {
        let h_q = 16usize;
        let h_kv = 2usize;
        let sink = 16usize;
        let local = 128usize;
        let attn_scale = 1.0f32 / (D as f32).sqrt();
        let total: usize = prefill_chunks.iter().sum::<usize>() + n_decode;

        let mut seed = 20261208u64;
        let q_all = Tensor::from_vec(
            pseudo_rand_vec(h_q * total * D, &mut seed, 0.5),
            (1, h_q, total, D),
            device,
        )?;
        let k_all = Tensor::from_vec(
            pseudo_rand_vec(h_kv * total * D, &mut seed, 1.0),
            (1, h_kv, total, D),
            device,
        )?;
        let v_all = Tensor::from_vec(
            pseudo_rand_vec(h_kv * total * D, &mut seed, 1.0),
            (1, h_kv, total, D),
            device,
        )?;

        let backend = CpuAvx2Backend::new();
        let mut cache = SandwichLayerCache::new(h_q, h_kv, sink, local, init_mid_cap);

        let mut pos = 0usize;
        for &clen in prefill_chunks {
            let _ = cache.forward_attn(
                &q_all.narrow(2, pos, clen)?,
                &k_all.narrow(2, pos, clen)?,
                &v_all.narrow(2, pos, clen)?,
                attn_scale,
                &backend,
            )?;
            pos += clen;
        }

        let mut max_abs_err = 0.0f32;
        for _step in 0..n_decode {
            let q_step = q_all.narrow(2, pos, 1)?;
            let out = cache.forward_attn(
                &q_step,
                &k_all.narrow(2, pos, 1)?,
                &v_all.narrow(2, pos, 1)?,
                attn_scale,
                &backend,
            )?;

            let (k_eff, v_eff) = cache.dequant_full_effective_kv(device)?;
            let ref_out = grouped_causal_attn(&q_step, &k_eff, &v_eff, pos, attn_scale)?;

            let a = out.flatten_all()?.to_vec1::<f32>()?;
            let b = ref_out.flatten_all()?.to_vec1::<f32>()?;
            for (va, vb) in a.iter().zip(b.iter()) {
                let err = (va - vb).abs();
                if err > max_abs_err {
                    max_abs_err = err;
                }
            }
            pos += 1;
        }

        assert_eq!(cache.total_len, total);
        assert_eq!(cache.mid_len, total.saturating_sub(sink + local));
        assert!(
            max_abs_err < 1e-4,
            "max_abs_err {max_abs_err:.3e} >= 1e-4 (device={device:?})"
        );
        println!(
            "  [Stage1] device={device:?} chunks={prefill_chunks:?} decode={n_decode} -> max_abs_err = {max_abs_err:.3e}"
        );
        Ok(())
    }

    #[test]
    fn sandwich_prefill512_decode256_accuracy() -> Result<()> {
        // Test on CPU (always available) with small init_mid_cap=128 to also verify capacity doubling
        run_sequence_check(&Device::Cpu, &[512], 256, 128)?;
        #[cfg(feature = "cuda")]
        if let Ok(cuda) = Device::new_cuda(0) {
            run_sequence_check(&cuda, &[512], 256, 128)?;
        }
        Ok(())
    }

    #[test]
    fn sandwich_chunked_and_dynamic_mean_lock_accuracy() -> Result<()> {
        run_sequence_check(&Device::Cpu, &[256, 256], 64, 128)?;
        run_sequence_check(&Device::Cpu, &[64], 120, 128)?;
        Ok(())
    }

    fn run_checkpoint_check(device: &Device) -> Result<()> {
        let h_q = 16usize;
        let h_kv = 2usize;
        let prefill = 512usize;
        let extra = 64usize;
        let total = prefill + extra;
        let attn_scale = 1.0f32 / (D as f32).sqrt();

        let mut seed = 99887766u64;
        let q_all = Tensor::from_vec(
            pseudo_rand_vec(h_q * total * D, &mut seed, 0.5),
            (1, h_q, total, D),
            device,
        )?;
        let k_all = Tensor::from_vec(
            pseudo_rand_vec(h_kv * total * D, &mut seed, 1.0),
            (1, h_kv, total, D),
            device,
        )?;
        let v_all = Tensor::from_vec(
            pseudo_rand_vec(h_kv * total * D, &mut seed, 1.0),
            (1, h_kv, total, D),
            device,
        )?;

        let backend = CpuAvx2Backend::new();
        let mut cache = ApuSandwichCache::new(4, h_q, h_kv, 16, 128, true, Box::new(backend));
        for layer_idx in 0..4 {
            let _ = cache.forward_layer(
                layer_idx,
                &q_all.narrow(2, 0, prefill)?,
                &k_all.narrow(2, 0, prefill)?,
                &v_all.narrow(2, 0, prefill)?,
                attn_scale,
            )?;
        }
        let ckpt = cache.snapshot()?;

        let mut out_a = Vec::new();
        for pos in prefill..total {
            for layer_idx in 0..4 {
                let y = cache.forward_layer(
                    layer_idx,
                    &q_all.narrow(2, pos, 1)?,
                    &k_all.narrow(2, pos, 1)?,
                    &v_all.narrow(2, pos, 1)?,
                    attn_scale,
                )?;
                out_a.extend_from_slice(&y.flatten_all()?.to_vec1::<f32>()?);
            }
        }

        cache.restore(&ckpt)?;
        let mut out_b = Vec::new();
        for pos in prefill..total {
            for layer_idx in 0..4 {
                let y = cache.forward_layer(
                    layer_idx,
                    &q_all.narrow(2, pos, 1)?,
                    &k_all.narrow(2, pos, 1)?,
                    &v_all.narrow(2, pos, 1)?,
                    attn_scale,
                )?;
                out_b.extend_from_slice(&y.flatten_all()?.to_vec1::<f32>()?);
            }
        }

        let max_diff = out_a
            .iter()
            .zip(out_b.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("  [Checkpoint] device={device:?} -> max_diff = {max_diff:.3e}");
        assert!(max_diff < 1e-6, "checkpoint restore max_diff={max_diff}");
        Ok(())
    }

    #[test]
    fn sandwich_checkpoint_restore_accuracy() -> Result<()> {
        run_checkpoint_check(&Device::Cpu)?;
        #[cfg(feature = "cuda")]
        if let Ok(cuda) = Device::new_cuda(0) {
            run_checkpoint_check(&cuda)?;
        }
        Ok(())
    }

    fn run_truncate_tail_check(device: &Device) -> Result<()> {
        let h_q = 8usize;
        let h_kv = 2usize;
        let sink = 16usize;
        let local = 64usize;
        let attn_scale = 1.0f32 / (D as f32).sqrt();

        // Scenario A: short context (< gpu_cap = 80), verify 5 -> keep 2 (discard 3) -> decode 2
        {
            let mut seed = 11223344u64;
            let prefill = 24usize;
            let verify_len = 5usize;
            let keep_len = 2usize;
            let extra_dec = 2usize;
            let q_pre = Tensor::from_vec(pseudo_rand_vec(h_q * prefill * D, &mut seed, 0.5), (1, h_q, prefill, D), device)?;
            let k_pre = Tensor::from_vec(pseudo_rand_vec(h_kv * prefill * D, &mut seed, 1.0), (1, h_kv, prefill, D), device)?;
            let v_pre = Tensor::from_vec(pseudo_rand_vec(h_kv * prefill * D, &mut seed, 1.0), (1, h_kv, prefill, D), device)?;

            let q_ver = Tensor::from_vec(pseudo_rand_vec(h_q * verify_len * D, &mut seed, 0.5), (1, h_q, verify_len, D), device)?;
            let k_ver = Tensor::from_vec(pseudo_rand_vec(h_kv * verify_len * D, &mut seed, 1.0), (1, h_kv, verify_len, D), device)?;
            let v_ver = Tensor::from_vec(pseudo_rand_vec(h_kv * verify_len * D, &mut seed, 1.0), (1, h_kv, verify_len, D), device)?;

            let q_ext = Tensor::from_vec(pseudo_rand_vec(h_q * extra_dec * D, &mut seed, 0.5), (1, h_q, extra_dec, D), device)?;
            let k_ext = Tensor::from_vec(pseudo_rand_vec(h_kv * extra_dec * D, &mut seed, 1.0), (1, h_kv, extra_dec, D), device)?;
            let v_ext = Tensor::from_vec(pseudo_rand_vec(h_kv * extra_dec * D, &mut seed, 1.0), (1, h_kv, extra_dec, D), device)?;

            let mut c_spec = SandwichLayerCache::new(h_q, h_kv, sink, local, 128);
            let mut c_ref = SandwichLayerCache::new(h_q, h_kv, sink, local, 128);
            let backend = CpuAvx2Backend::new();

            let _ = c_spec.forward_attn(&q_pre, &k_pre, &v_pre, attn_scale, &backend)?;
            let _ = c_ref.forward_attn(&q_pre, &k_pre, &v_pre, attn_scale, &backend)?;

            let _ = c_spec.forward_attn(&q_ver, &k_ver, &v_ver, attn_scale, &backend)?;
            c_spec.truncate_tail(verify_len - keep_len)?;

            let _ = c_ref.forward_attn(
                &q_ver.narrow(2, 0, keep_len)?,
                &k_ver.narrow(2, 0, keep_len)?,
                &v_ver.narrow(2, 0, keep_len)?,
                attn_scale,
                &backend,
            )?;

            let mut max_err = 0.0f32;
            for i in 0..extra_dec {
                let y_s = c_spec.forward_attn(&q_ext.narrow(2, i, 1)?, &k_ext.narrow(2, i, 1)?, &v_ext.narrow(2, i, 1)?, attn_scale, &backend)?;
                let y_r = c_ref.forward_attn(&q_ext.narrow(2, i, 1)?, &k_ext.narrow(2, i, 1)?, &v_ext.narrow(2, i, 1)?, attn_scale, &backend)?;
                for (a, b) in y_s.flatten_all()?.to_vec1::<f32>()?.iter().zip(y_r.flatten_all()?.to_vec1::<f32>()?.iter()) {
                    max_err = max_err.max((a - b).abs());
                }
            }
            assert_eq!(c_spec.total_len, prefill + keep_len + extra_dec);
            assert!(max_err < 1e-5, "Scenario A max_err={max_err:.3e}");
        }

        // Scenario B: long offloaded context (> gpu_cap = 80), verify 5 -> keep 2 (Case 3 rollback) + 1-by-1 4 -> keep 2 (Case 2 rollback) -> decode 2
        {
            let mut seed = 55667788u64;
            let prefill = 180usize;
            let ver_len = 5usize;
            let keep1 = 2usize;
            let dec_len = 4usize;
            let keep2 = 2usize;
            let extra_dec = 2usize;

            let q_pre = Tensor::from_vec(pseudo_rand_vec(h_q * prefill * D, &mut seed, 0.5), (1, h_q, prefill, D), device)?;
            let k_pre = Tensor::from_vec(pseudo_rand_vec(h_kv * prefill * D, &mut seed, 1.0), (1, h_kv, prefill, D), device)?;
            let v_pre = Tensor::from_vec(pseudo_rand_vec(h_kv * prefill * D, &mut seed, 1.0), (1, h_kv, prefill, D), device)?;

            let q_v1 = Tensor::from_vec(pseudo_rand_vec(h_q * ver_len * D, &mut seed, 0.5), (1, h_q, ver_len, D), device)?;
            let k_v1 = Tensor::from_vec(pseudo_rand_vec(h_kv * ver_len * D, &mut seed, 1.0), (1, h_kv, ver_len, D), device)?;
            let v_v1 = Tensor::from_vec(pseudo_rand_vec(h_kv * ver_len * D, &mut seed, 1.0), (1, h_kv, ver_len, D), device)?;

            let q_v2 = Tensor::from_vec(pseudo_rand_vec(h_q * dec_len * D, &mut seed, 0.5), (1, h_q, dec_len, D), device)?;
            let k_v2 = Tensor::from_vec(pseudo_rand_vec(h_kv * dec_len * D, &mut seed, 1.0), (1, h_kv, dec_len, D), device)?;
            let v_v2 = Tensor::from_vec(pseudo_rand_vec(h_kv * dec_len * D, &mut seed, 1.0), (1, h_kv, dec_len, D), device)?;

            let q_ext = Tensor::from_vec(pseudo_rand_vec(h_q * extra_dec * D, &mut seed, 0.5), (1, h_q, extra_dec, D), device)?;
            let k_ext = Tensor::from_vec(pseudo_rand_vec(h_kv * extra_dec * D, &mut seed, 1.0), (1, h_kv, extra_dec, D), device)?;
            let v_ext = Tensor::from_vec(pseudo_rand_vec(h_kv * extra_dec * D, &mut seed, 1.0), (1, h_kv, extra_dec, D), device)?;

            let mut c_spec = SandwichLayerCache::new(h_q, h_kv, sink, local, 128);
            let mut c_ref = SandwichLayerCache::new(h_q, h_kv, sink, local, 128);
            let backend = CpuAvx2Backend::new();

            let _ = c_spec.forward_attn(&q_pre, &k_pre, &v_pre, attn_scale, &backend)?;
            let _ = c_ref.forward_attn(&q_pre, &k_pre, &v_pre, attn_scale, &backend)?;

            let _ = c_spec.forward_attn(&q_v1, &k_v1, &v_v1, attn_scale, &backend)?;
            c_spec.truncate_tail(ver_len - keep1)?;
            let _ = c_ref.forward_attn(
                &q_v1.narrow(2, 0, keep1)?,
                &k_v1.narrow(2, 0, keep1)?,
                &v_v1.narrow(2, 0, keep1)?,
                attn_scale,
                &backend,
            )?;

            for i in 0..dec_len {
                let _ = c_spec.forward_attn(&q_v2.narrow(2, i, 1)?, &k_v2.narrow(2, i, 1)?, &v_v2.narrow(2, i, 1)?, attn_scale, &backend)?;
            }
            c_spec.truncate_tail(dec_len - keep2)?;
            for i in 0..keep2 {
                let _ = c_ref.forward_attn(&q_v2.narrow(2, i, 1)?, &k_v2.narrow(2, i, 1)?, &v_v2.narrow(2, i, 1)?, attn_scale, &backend)?;
            }

            let mut max_err = 0.0f32;
            for i in 0..extra_dec {
                let y_s = c_spec.forward_attn(&q_ext.narrow(2, i, 1)?, &k_ext.narrow(2, i, 1)?, &v_ext.narrow(2, i, 1)?, attn_scale, &backend)?;
                let y_r = c_ref.forward_attn(&q_ext.narrow(2, i, 1)?, &k_ext.narrow(2, i, 1)?, &v_ext.narrow(2, i, 1)?, attn_scale, &backend)?;
                for (a, b) in y_s.flatten_all()?.to_vec1::<f32>()?.iter().zip(y_r.flatten_all()?.to_vec1::<f32>()?.iter()) {
                    max_err = max_err.max((a - b).abs());
                }
            }
            assert_eq!(c_spec.total_len, prefill + keep1 + keep2 + extra_dec);
            assert_eq!(c_spec.mid_len, c_ref.mid_len);
            assert!(max_err < 1e-5, "Scenario B max_err={max_err:.3e}");
            println!("  [TruncateTail] device={device:?} -> Scenario A+B max_err = {max_err:.3e}");
        }
        Ok(())
    }

    #[test]
    fn sandwich_speculative_truncate_tail_accuracy() -> Result<()> {
        run_truncate_tail_check(&Device::Cpu)?;
        #[cfg(feature = "cuda")]
        if let Ok(cuda) = Device::new_cuda(0) {
            run_truncate_tail_check(&cuda)?;
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn sandwich_f16_cuda_accuracy() -> Result<()> {
        let Ok(cuda) = Device::new_cuda(0) else {
            return Ok(());
        };
        let h_q = 8usize;
        let h_kv = 2usize;
        let sink = 16usize;
        let local = 64usize;
        let attn_scale = 1.0f32 / (D as f32).sqrt();
        let prefill = 256usize;
        let dec = 64usize;
        let total = prefill + dec + 2;

        let mut seed = 77665544u64;
        let q_f32 = Tensor::from_vec(pseudo_rand_vec(h_q * total * D, &mut seed, 0.4), (1, h_q, total, D), &cuda)?;
        let k_f32 = Tensor::from_vec(pseudo_rand_vec(h_kv * total * D, &mut seed, 0.8), (1, h_kv, total, D), &cuda)?;
        let v_f32 = Tensor::from_vec(pseudo_rand_vec(h_kv * total * D, &mut seed, 0.8), (1, h_kv, total, D), &cuda)?;

        let q_f16 = q_f32.to_dtype(DType::F16)?;
        let k_f16 = k_f32.to_dtype(DType::F16)?;
        let v_f16 = v_f32.to_dtype(DType::F16)?;

        let mut c32 = SandwichLayerCache::new(h_q, h_kv, sink, local, 128);
        let mut c16 = SandwichLayerCache::new(h_q, h_kv, sink, local, 128);
        let backend = CpuAvx2Backend::new();

        let _ = c32.forward_attn(&q_f32.narrow(2, 0, prefill)?, &k_f32.narrow(2, 0, prefill)?, &v_f32.narrow(2, 0, prefill)?, attn_scale, &backend)?;
        let _ = c16.forward_attn(&q_f16.narrow(2, 0, prefill)?, &k_f16.narrow(2, 0, prefill)?, &v_f16.narrow(2, 0, prefill)?, attn_scale, &backend)?;
        assert_eq!(c16.gpu_kv_bytes() * 2, c32.gpu_kv_bytes());

        let mut max_err = 0.0f32;
        for step in 0..dec {
            let p = prefill + step;
            let o32 = c32.forward_attn(&q_f32.narrow(2, p, 1)?, &k_f32.narrow(2, p, 1)?, &v_f32.narrow(2, p, 1)?, attn_scale, &backend)?;
            let o16 = c16.forward_attn(&q_f16.narrow(2, p, 1)?, &k_f16.narrow(2, p, 1)?, &v_f16.narrow(2, p, 1)?, attn_scale, &backend)?;
            let a = o32.flatten_all()?.to_vec1::<f32>()?;
            let b = o16.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            for (va, vb) in a.iter().zip(b.iter()) {
                max_err = max_err.max((va - vb).abs());
            }
        }
        // Also verify truncate_tail on F16
        let p2 = prefill + dec;
        let _ = c16.forward_attn(&q_f16.narrow(2, p2, 2)?, &k_f16.narrow(2, p2, 2)?, &v_f16.narrow(2, p2, 2)?, attn_scale, &backend)?;
        c16.truncate_tail(2)?;
        assert_eq!(c16.total_len, prefill + dec);
        assert!(max_err < 3e-3, "F16 vs F32 max_err={max_err:.3e}");

        // Verify BF16 path on CUDA as well (used on Ampere+ sm_80+)
        let q_bf16 = q_f32.to_dtype(DType::BF16)?;
        let k_bf16 = k_f32.to_dtype(DType::BF16)?;
        let v_bf16 = v_f32.to_dtype(DType::BF16)?;
        let mut cbf16 = SandwichLayerCache::new(h_q, h_kv, sink, local, 128);
        let _ = cbf16.forward_attn(&q_bf16.narrow(2, 0, prefill)?, &k_bf16.narrow(2, 0, prefill)?, &v_bf16.narrow(2, 0, prefill)?, attn_scale, &backend)?;
        assert_eq!(cbf16.gpu_kv_bytes() * 2, c32.gpu_kv_bytes());
        let mut max_bf16_err = 0.0f32;
        let mut bf16_ref_norm = 0.0f32;
        let mut bf16_diff_norm = 0.0f32;
        for step in 0..dec {
            let p = prefill + step;
            let o32 = c32.forward_attn(&q_f32.narrow(2, p, 1)?, &k_f32.narrow(2, p, 1)?, &v_f32.narrow(2, p, 1)?, attn_scale, &backend)?;
            let obf = cbf16.forward_attn(&q_bf16.narrow(2, p, 1)?, &k_bf16.narrow(2, p, 1)?, &v_bf16.narrow(2, p, 1)?, attn_scale, &backend)?;
            let a = o32.flatten_all()?.to_vec1::<f32>()?;
            let b = obf.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            for (va, vb) in a.iter().zip(b.iter()) {
                let d = (va - vb).abs();
                max_bf16_err = max_bf16_err.max(d);
                bf16_diff_norm += d * d;
                bf16_ref_norm += va * va;
            }
        }
        let bf16_rel_err = (bf16_diff_norm / bf16_ref_norm.max(1e-12)).sqrt();
        let _ = cbf16.forward_attn(&q_bf16.narrow(2, p2, 2)?, &k_bf16.narrow(2, p2, 2)?, &v_bf16.narrow(2, p2, 2)?, attn_scale, &backend)?;
        cbf16.truncate_tail(2)?;
        assert_eq!(cbf16.total_len, prefill + dec);
        assert!(max_bf16_err < 3.0e-2, "BF16 vs F32 max_err={max_bf16_err:.3e}");
        assert!(bf16_rel_err < 1.5e-2, "BF16 vs F32 rel_err={bf16_rel_err:.3e}");
        println!("  [F16+BF16 CUDA] chunks=[{prefill}] decode={dec} -> F16_err={max_err:.3e}, BF16_max={max_bf16_err:.3e}, BF16_rel={bf16_rel_err:.3e}, KV_VRAM_halved=true");
        Ok(())
    }

    #[test]
    fn avx2_pack_split_half_roundtrip() {
        let mut seed = 10203040u64;
        for mag in [0.0f32, 0.3, 2.5] {
            let v = pseudo_rand_vec(D, &mut seed, mag);
            let (pk_fast, sk_fast) = pack_int4_split_half_one(&v);
            let (pk_ref, sk_ref) = pack_int4_split_half_one_scalar(&v);
            assert_eq!(pk_fast, pk_ref);
            assert_eq!(sk_fast.to_bits(), sk_ref.to_bits());

            let v_bf16: Vec<bf16> = v.iter().map(|&x| bf16::from_f32(x)).collect();
            let (pb_fast, sb_fast) = pack_int4_split_half_bf16(&v_bf16);
            let (pb_ref, sb_ref) = pack_int4_split_half_bf16_scalar(&v_bf16);
            assert_eq!(pb_fast, pb_ref);
            assert_eq!(sb_fast.to_bits(), sb_ref.to_bits());
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_prefill_middle_int4_matches_reference() -> Result<()> {
        let Ok(cuda) = Device::new_cuda(0) else {
            return Ok(());
        };
        let h_q = 32usize;
        let h_kv = 4usize;
        let group = h_q / h_kv;
        let q_len = 37usize;
        let mid_len = 517usize;
        let mid_cap = 1024usize;
        let attn_scale = 1.0f32 / (D as f32).sqrt();

        let mut seed = 55443322u64;
        let q_vec = pseudo_rand_vec(h_q * q_len * D, &mut seed, 0.5);
        let q_t = Tensor::from_vec(q_vec.clone(), (h_q, q_len, D), &cuda)?;

        let mut k_packed = vec![0u8; h_kv * mid_cap * PACKED];
        let mut v_packed = vec![0u8; h_kv * mid_cap * PACKED];
        let mut k_scale = vec![0.0f32; h_kv * mid_cap];
        let mut v_scale = vec![0.0f32; h_kv * mid_cap];
        let mut k_deq = vec![0.0f32; h_kv * mid_len * D];
        let mut v_deq = vec![0.0f32; h_kv * mid_len * D];

        for kv_h in 0..h_kv {
            for t in 0..mid_len {
                let kr = pseudo_rand_vec(D, &mut seed, 1.5);
                let vr = pseudo_rand_vec(D, &mut seed, 1.2);
                let (pk, sk) = pack_int4_split_half_one(&kr);
                let (pv, sv) = pack_int4_split_half_one(&vr);
                let idx = kv_h * mid_cap + t;
                k_packed[idx * PACKED..(idx + 1) * PACKED].copy_from_slice(&pk);
                v_packed[idx * PACKED..(idx + 1) * PACKED].copy_from_slice(&pv);
                k_scale[idx] = sk;
                v_scale[idx] = sv;

                let d_off = (kv_h * mid_len + t) * D;
                dequant_int4_split_half_one(&pk, sk, &mut k_deq[d_off..d_off + D]);
                dequant_int4_split_half_one(&pv, sv, &mut v_deq[d_off..d_off + D]);
            }
        }

        let mut staging = crate::cuda_sandwich::CudaMiddleStaging::default();
        assert!(crate::cuda_sandwich::try_prefill_middle_int4_cuda(
            &q_t,
            &k_packed,
            &k_scale,
            &v_packed,
            &v_scale,
            h_q,
            h_kv,
            q_len,
            256,
            mid_cap,
            0x1234,
            1,
            attn_scale,
            &mut staging,
        )?
        .is_some());
        let Some((o_dev, m_dev, l_dev)) = crate::cuda_sandwich::try_prefill_middle_int4_cuda(
            &q_t,
            &k_packed,
            &k_scale,
            &v_packed,
            &v_scale,
            h_q,
            h_kv,
            q_len,
            mid_len,
            mid_cap,
            0x1234,
            1,
            attn_scale,
            &mut staging,
        )?
        else {
            return Ok(());
        };

        let o_got = o_dev.flatten_all()?.to_vec1::<f32>()?;
        let m_got = m_dev.flatten_all()?.to_vec1::<f32>()?;
        let l_got = l_dev.flatten_all()?.to_vec1::<f32>()?;

        let mut max_o_err = 0.0f32;
        let mut max_m_err = 0.0f32;
        let mut max_l_rel = 0.0f32;
        for qh in 0..h_q {
            let kv_h = qh / group;
            for r in 0..q_len {
                let qp = &q_vec[(qh * q_len + r) * D..(qh * q_len + r + 1) * D];
                let mut scores = vec![0.0f32; mid_len];
                let mut m_ref = f32::NEG_INFINITY;
                for t in 0..mid_len {
                    let kp = &k_deq[(kv_h * mid_len + t) * D..(kv_h * mid_len + t + 1) * D];
                    let mut dot = 0.0f32;
                    for d in 0..D {
                        dot += qp[d] * kp[d];
                    }
                    let sc = dot * attn_scale;
                    if sc > m_ref {
                        m_ref = sc;
                    }
                    scores[t] = sc;
                }
                let mut l_ref = 0.0f32;
                let mut acc = [0.0f32; D];
                for t in 0..mid_len {
                    let p = (scores[t] - m_ref).exp();
                    l_ref += p;
                    let vp = &v_deq[(kv_h * mid_len + t) * D..(kv_h * mid_len + t + 1) * D];
                    for d in 0..D {
                        acc[d] += p * vp[d];
                    }
                }
                let st = qh * q_len + r;
                max_m_err = max_m_err.max((m_got[st] - m_ref).abs());
                max_l_rel = max_l_rel.max((l_got[st] - l_ref).abs() / l_ref.max(1e-6));
                let inv = 1.0 / l_ref;
                for d in 0..D {
                    max_o_err = max_o_err.max((o_got[st * D + d] - acc[d] * inv).abs());
                }
            }
        }
        assert!(max_o_err < 1e-2, "CUDA MMA prefill max_o_err={max_o_err:.3e}");
        assert!(max_m_err < 2e-2, "CUDA MMA prefill max_m_err={max_m_err:.3e}");
        println!(
            "  [CUDA MMA Middle Prefill] h_q={h_q} q_len={q_len} mid_len={mid_len} -> max_o_err={max_o_err:.3e}, max_m_err={max_m_err:.3e}, max_l_rel={max_l_rel:.3e}"
        );
        Ok(())
    }

    #[test]
    fn grouped_causal_attn_tiled_matches_untiled() -> Result<()> {
        let h_q = 8usize;
        let h_kv = 2usize;
        let group = h_q / h_kv;
        let index_pos = 4500usize;
        let q_len = 256usize;
        let kv_len = index_pos + q_len;
        let attn_scale = 1.0f32 / (D as f32).sqrt();

        let mut seed = 20261209u64;
        let q_host = pseudo_rand_vec(h_q * q_len * D, &mut seed, 0.5);
        let k_host = pseudo_rand_vec(h_kv * kv_len * D, &mut seed, 1.0);
        let v_host = pseudo_rand_vec(h_kv * kv_len * D, &mut seed, 1.0);

        let mut devices = vec![(Device::Cpu, DType::F32, 1e-4f32)];
        #[cfg(feature = "cuda")]
        if let Ok(cuda) = Device::new_cuda(0) {
            devices.push((cuda.clone(), DType::F32, 1e-4f32));
            devices.push((cuda, DType::BF16, 2e-2f32));
        }

        for (dev, dtype, tol) in devices {
            let q_f32 = Tensor::from_slice(&q_host, (1, h_q, q_len, D), &dev)?;
            let k_f32 = Tensor::from_slice(&k_host, (1, h_kv, kv_len, D), &dev)?;
            let v_f32 = Tensor::from_slice(&v_host, (1, h_kv, kv_len, D), &dev)?;
            let q = q_f32.to_dtype(dtype)?;
            let k = k_f32.to_dtype(dtype)?;
            let v = v_f32.to_dtype(dtype)?;

            let got = grouped_causal_attn(&q, &k, &v, index_pos, attn_scale)?;

            // Direct untiled reference
            let q_3d = q.reshape((h_kv, group * q_len, D))?;
            let k_3d = k.reshape((h_kv, kv_len, D))?;
            let v_3d = v.reshape((h_kv, kv_len, D))?;
            let mut sc = q_3d.matmul(&k_3d.t()?)?;
            if dtype != DType::F32 {
                sc = sc.to_dtype(DType::F32)?;
            }
            let mask = candle_transformers::utils::build_additive_causal_mask(
                q_len,
                index_pos,
                None,
                &dev,
                DType::F32,
            )?;
            let att = candle_nn::ops::softmax_last_dim(
                &(sc * (attn_scale as f64))?
                    .reshape((1, h_q, q_len, kv_len))?
                    .broadcast_add(&mask)?,
            )?;
            let att_v = if dtype != DType::F32 {
                att.to_dtype(dtype)?
            } else {
                att
            };
            let expect = att_v
                .reshape((h_kv, group * q_len, kv_len))?
                .matmul(&v_3d)?
                .reshape((1, h_q, q_len, D))?;

            let diff = (&got.to_dtype(DType::F32)? - &expect.to_dtype(DType::F32)?)?
                .abs()?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let max_err = diff.into_iter().fold(0.0f32, f32::max);
            assert!(
                max_err < tol,
                "tiled grouped_causal_attn mismatch max_err={max_err:.3e} >= {tol:.3e} (dev={dev:?}, dtype={dtype:?})"
            );
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn sandwich_deferred_gpu_prefill_matches_eager() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        if !crate::cuda_sandwich::supports_direct_int4_cuda(&dev) {
            return Ok(());
        }
        let h_q = 16usize;
        let h_kv = 2usize;
        let chunks = [512usize, 512, 512];
        let n_dec = 8usize;
        let total = chunks.iter().sum::<usize>() + n_dec;
        let attn_scale = 1.0f32 / (D as f32).sqrt();

        let mut seed = 31415926u64;
        let q_all = Tensor::from_vec(
            pseudo_rand_vec(h_q * total * D, &mut seed, 0.5),
            (1, h_q, total, D),
            &dev,
        )?
        .to_dtype(DType::BF16)?;
        let k_all = Tensor::from_vec(
            pseudo_rand_vec(h_kv * total * D, &mut seed, 1.0),
            (1, h_kv, total, D),
            &dev,
        )?
        .to_dtype(DType::BF16)?;
        let v_all = Tensor::from_vec(
            pseudo_rand_vec(h_kv * total * D, &mut seed, 1.0),
            (1, h_kv, total, D),
            &dev,
        )?
        .to_dtype(DType::BF16)?;

        let mut eager = ApuSandwichCache::new(
            3,
            h_q,
            h_kv,
            16,
            128,
            true,
            Box::new(CpuAvx2Backend::new()),
        );
        let mut deferred = ApuSandwichCache::new(
            3,
            h_q,
            h_kv,
            16,
            128,
            true,
            Box::new(CpuAvx2Backend::new()),
        );

        let mut pos = 0usize;
        let mut eager_last = None;
        for &c in &chunks {
            eager_last = Some(eager.forward_layer(
                1,
                &q_all.narrow(2, pos, c)?,
                &k_all.narrow(2, pos, c)?,
                &v_all.narrow(2, pos, c)?,
                attn_scale,
            )?);
            pos += c;
        }

        let mut def_last = None;
        deferred.begin_layer_prefill(1, 1536, &dev)?;
        pos = 0;
        for &c in &chunks {
            def_last = Some(deferred.forward_layer(
                1,
                &q_all.narrow(2, pos, c)?,
                &k_all.narrow(2, pos, c)?,
                &v_all.narrow(2, pos, c)?,
                attn_scale,
            )?);
            pos += c;
        }
        deferred.flush_layer_prefill(1, &dev)?;

        assert_eq!(eager.stats().mid_len, deferred.stats().mid_len);
        let diff_pre = (&def_last.unwrap().to_dtype(DType::F32)?
            - &eager_last.unwrap().to_dtype(DType::F32)?)?
            .abs()?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let max_pre = diff_pre.into_iter().fold(0.0f32, f32::max);
        assert!(max_pre < 2e-2, "deferred prefill max_err={max_pre:.3e}");

        for step in 0..n_dec {
            let p = 1536 + step;
            let o_e = eager.forward_layer(
                1,
                &q_all.narrow(2, p, 1)?,
                &k_all.narrow(2, p, 1)?,
                &v_all.narrow(2, p, 1)?,
                attn_scale,
            )?;
            let o_d = deferred.forward_layer(
                1,
                &q_all.narrow(2, p, 1)?,
                &k_all.narrow(2, p, 1)?,
                &v_all.narrow(2, p, 1)?,
                attn_scale,
            )?;
            let d = (&o_d.to_dtype(DType::F32)? - &o_e.to_dtype(DType::F32)?)?
                .abs()?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let max_d = d.into_iter().fold(0.0f32, f32::max);
            assert!(max_d < 2e-2, "post-deferred decode step={step} max_err={max_d:.3e}");
        }

        deferred.truncate_tail(4)?;
        eager.truncate_tail(4)?;
        assert_eq!(eager.stats().total_len, deferred.stats().total_len);
        assert_eq!(eager.stats().mid_len, deferred.stats().mid_len);
        Ok(())
    }

    #[test]
    fn full_gpu_non_128_head_dim_works() -> Result<()> {
        let dev = Device::Cpu;
        let head_dim = 64usize;
        let h_q = 8usize;
        let h_kv = 2usize;
        let mut cache = ApuSandwichCache::new_with_head_dim(
            4,
            h_q,
            h_kv,
            head_dim,
            16,
            64,
            true,
            Box::new(crate::backend::CpuAvx2Backend::new()),
        );
        assert_eq!(cache.stats().offloaded_layers, 0);
        let q = Tensor::randn(0.0f32, 0.5, (1, h_q, 12, head_dim), &dev)?;
        let k = Tensor::randn(0.0f32, 0.5, (1, h_kv, 12, head_dim), &dev)?;
        let v = Tensor::randn(0.0f32, 0.5, (1, h_kv, 12, head_dim), &dev)?;
        let out = cache.forward_layer(1, &q, &k, &v, 1.0 / (head_dim as f32).sqrt())?;
        assert_eq!(out.dims4()?, (1, h_q, 12, head_dim));
        Ok(())
    }
}
