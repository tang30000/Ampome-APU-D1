//! Ampome APU — CPU/RAM INT4 attention offload kernel (software prototype).
//!
//! Memory layout (head-major, for sequential streaming over the Middle pool):
//!   k_data[kv_h * S + t] -> 64 bytes, one INT4 Split-Half packed D=128 vector
//!   k_scale[kv_h * S + t] -> f32
//!   v_data / v_scale ditto
//!
//! Packing: byte j low nibble = x[j]+7, high nibble = x[j+64]+7, so the two
//! halves expand with two independent `cvtepu8_epi32` chains (no cross-lane
//! shuffle).
//!
//! Parallel scheme (GQA-aware):
//!   work item = (kv_h, BLOCK-token chunk). Each item streams its K/V slice
//!   ONCE, unpacking each K/V vector a single time and reusing the unpacked
//!   values for all `group = h_q / h_kv` query heads that share that kv_h.
//!   Each item keeps O(D) Online-Softmax state per head; the per-chunk
//!   (acc, m, l) triples are merged with the standard Online Softmax formula
//!   at the end. No O(S) score matrix is ever allocated.
//!
//! Hot path is allocation-free: scores/m/exps are stack arrays, the partial
//! buffer is a reused thread_local, and all exp() calls in the token loop are
//! a single AVX2 8-lane `exp256` (no libm, no scalar Horner chain per head).
//!
//! The kernel emits NORMALISED (out_o, out_m, out_l) for PyTorch to merge with
//! the GPU (Sink + Local) branch.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::c_int;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use rayon::prelude::*;
use rayon::ThreadPool;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

const D: usize = 128;
const PACKED: usize = 64;
const BLOCK: usize = 1024;
const MIN_BLOCK: usize = 32;
const MAX_BLOCK: usize = 65536;
const MIN_AUTO_BLOCK: usize = 256;
const MAX_THREADS: usize = 256;
const EMPTY_M: f32 = -1e30;
/// Stack-array bound for the per-token score/m/exp scratch. GQA groups in
/// practice are small (Qwen2.5-7B: 7); 32 covers everything realistic.
const MAX_GROUP: usize = 32;
const MBLK: usize = 32;
const MPAIRS: usize = MBLK / 2;

#[repr(align(32))]
struct AlignedQ([[f32; D]; MAX_GROUP]);

#[repr(align(32))]
struct AlignedVec([f32; MAX_GROUP]);

#[repr(align(32))]
struct AlignedScores([[f32; MAX_GROUP]; MBLK]);

#[repr(align(32))]
struct AlignedWPairs([[i32; MAX_GROUP]; MPAIRS]);

const LOG2E: f32 = 1.4426950408889634;
const LN2: f32 = 0.6931471805599453;

// ---------------------------------------------------------------------------
// Fast exp(x) for x <= 0 (the only case Online Softmax needs).
//
// exp(x) = 2^n * exp(f*ln2), n = round(x*log2(e)), f in [-0.5, 0.5].
// 2^n is built by writing the exponent bits directly; exp(f*ln2) uses a
// degree-6 Taylor polynomial (|f*ln2| <= 0.347, relative error ~1e-7).
// The AVX2 variant computes EIGHT exps in one instruction stream.
// ---------------------------------------------------------------------------

#[inline(always)]
fn fast_exp(x: f32) -> f32 {
    if x <= -80.0 {
        return 0.0; // exp(-80) ~ 1.8e-35, numerically zero in f32 attention
    }
    let z = x * LOG2E;
    // n = round(z) = floor(z + 0.5), without libm floor/round. Integer casts
    // truncate toward zero on x86; correct them for negative zp.
    let zp = z + 0.5;
    let mut ni = zp as i32;
    if (ni as f32) > zp {
        ni -= 1;
    }
    let f = z - (ni as f32);
    let y = f * LN2;
    // Horner: sum_{k=0..6} y^k / k!
    let mut p: f32 = 1.0 / 720.0;
    p = 1.0 / 120.0 + y * p;
    p = 1.0 / 24.0 + y * p;
    p = 1.0 / 6.0 + y * p;
    p = 0.5 + y * p;
    p = 1.0 + y * p;
    p = 1.0 + y * p;
    p * f32::from_bits(((ni + 127) as u32) << 23)
}

/// AVX2: eight exp(x_i) at once, x_i <= 0. Same algorithm as `fast_exp`,
/// vectorised. One call replaces `group` (up to 8) scalar libm calls per token.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn exp256(x: __m256) -> __m256 {
    let x = _mm256_max_ps(x, _mm256_set1_ps(-80.0)); // clamp underflow
    let z = _mm256_mul_ps(x, _mm256_set1_ps(LOG2E));
    let n = _mm256_floor_ps(_mm256_add_ps(z, _mm256_set1_ps(0.5))); // round(z)
    let y = _mm256_mul_ps(_mm256_sub_ps(z, n), _mm256_set1_ps(LN2));

    let mut p = _mm256_set1_ps(1.0 / 720.0);
    p = _mm256_fmadd_ps(p, y, _mm256_set1_ps(1.0 / 120.0));
    p = _mm256_fmadd_ps(p, y, _mm256_set1_ps(1.0 / 24.0));
    p = _mm256_fmadd_ps(p, y, _mm256_set1_ps(1.0 / 6.0));
    p = _mm256_fmadd_ps(p, y, _mm256_set1_ps(0.5));
    p = _mm256_fmadd_ps(p, y, _mm256_set1_ps(1.0));
    p = _mm256_fmadd_ps(p, y, _mm256_set1_ps(1.0));

    let ni = _mm256_cvtps_epi32(n);
    let bits = _mm256_slli_epi32::<23>(_mm256_add_epi32(ni, _mm256_set1_epi32(127)));
    _mm256_mul_ps(p, _mm256_castsi256_ps(bits))
}

// ---------------------------------------------------------------------------
// Per-head Online Softmax state (un-normalised accumulator)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct HeadState {
    m: f32,
    l: f32,
    acc: [f32; D],
}

impl HeadState {
    #[inline]
    fn empty() -> Self {
        Self {
            m: EMPTY_M,
            l: 0.0,
            acc: [0.0; D],
        }
    }
}

/// Plain-old-data context: only integers/bool/f32, so it is Send+Sync without
/// any unsafe impl (all raw pointers are carried as addresses).
#[derive(Clone, Copy)]
struct Ctx {
    q: usize,
    kd: usize,
    ks: usize,
    vd: usize,
    vs: usize,
    oo: usize,
    om: usize,
    ol: usize,
    h_kv: usize,
    group: usize,
    s: usize,
    nchunks: usize,
    attn_scale: f32,
    avx2: bool,
    threads: usize,
}

// ---------------------------------------------------------------------------
// AVX2 + FMA primitives: plain `#[inline(always)]` helpers WITHOUT
// `#[target_feature]`, inlined 100% into `compute_block_avx2`.
// ---------------------------------------------------------------------------

#[allow(dead_code)]
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn unpack8(p: *const u8) -> (__m256, __m256) {
    let b = _mm_loadl_epi64(p as *const __m128i);
    let i = _mm256_cvtepu8_epi32(b);
    let mask = _mm256_set1_epi32(15);
    let seven = _mm256_set1_epi32(7);
    let lo = _mm256_sub_epi32(_mm256_and_si256(i, mask), seven);
    let hi = _mm256_sub_epi32(_mm256_and_si256(_mm256_srli_epi32::<4>(i), mask), seven);
    (_mm256_cvtepi32_ps(lo), _mm256_cvtepi32_ps(hi))
}

/// Pure-SIMD horizontal sum (no scalar store/reload loop).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn hsum256(x: __m256) -> f32 {
    let lo = _mm256_castps256_ps128(x);
    let hi = _mm256_extractf128_ps::<1>(x);
    let s = _mm_add_ps(lo, hi);
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_add_ss(s, _mm_shuffle_ps::<0x55>(s, s));
    _mm_cvtss_f32(s)
}

#[allow(dead_code)]
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn dot_fp32_int4_d128(
    q: *const f32,
    kl: &[__m256; 8],
    kh: &[__m256; 8],
    kscale: f32,
) -> f32 {
    let mut alo = _mm256_setzero_ps();
    let mut ahi = _mm256_setzero_ps();
    for j in 0..8 {
        alo = _mm256_fmadd_ps(_mm256_loadu_ps(q.add(j * 8)), kl[j], alo);
        ahi = _mm256_fmadd_ps(_mm256_loadu_ps(q.add(PACKED + j * 8)), kh[j], ahi);
    }
    (hsum256(alo) + hsum256(ahi)) * kscale
}

#[allow(dead_code)]
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn axpy_int4_d128(acc: *mut f32, pv: f32, vl: &[__m256; 8], vh: &[__m256; 8]) {
    let vp = _mm256_set1_ps(pv);
    for j in 0..8 {
        let al = _mm256_loadu_ps(acc.add(j * 8));
        let ah = _mm256_loadu_ps(acc.add(PACKED + j * 8));
        _mm256_storeu_ps(acc.add(j * 8), _mm256_fmadd_ps(vp, vl[j], al));
        _mm256_storeu_ps(
            acc.add(PACKED + j * 8),
            _mm256_fmadd_ps(vp, vh[j], ah),
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn scale_acc_d128(acc: *mut f32, alpha: f32) {
    let va = _mm256_set1_ps(alpha);
    for j in 0..16 {
        let a = _mm256_loadu_ps(acc.add(j * 8));
        _mm256_storeu_ps(acc.add(j * 8), _mm256_mul_ps(a, va));
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn hsum8_ps(
    s0: __m256,
    s1: __m256,
    s2: __m256,
    s3: __m256,
    s4: __m256,
    s5: __m256,
    s6: __m256,
    s7: __m256,
) -> __m256 {
    let t01 = _mm256_hadd_ps(s0, s1);
    let t23 = _mm256_hadd_ps(s2, s3);
    let t45 = _mm256_hadd_ps(s4, s5);
    let t67 = _mm256_hadd_ps(s6, s7);
    let u0123 = _mm256_hadd_ps(t01, t23);
    let u4567 = _mm256_hadd_ps(t45, t67);
    let lo = _mm256_permute2f128_ps::<0x20>(u0123, u4567);
    let hi = _mm256_permute2f128_ps::<0x31>(u0123, u4567);
    _mm256_add_ps(lo, hi)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn unpack_u4x32_to_f32x32(u: __m256i) -> (__m256, __m256, __m256, __m256) {
    let lo128 = _mm256_castsi256_si128(u);
    let hi128 = _mm256_extracti128_si256::<1>(u);
    let f0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo128));
    let f1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(lo128)));
    let f2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi128));
    let f3 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(hi128)));
    (f0, f1, f2, f3)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn scores_8heads_avx2(
    q_blk_ptr: *const f32,
    raw0: __m256i,
    raw1: __m256i,
    bias7_v: __m256,
    ksc_v: __m256,
    active_heads: usize,
) -> __m256 {
    macro_rules! mul_head8 {
        ($qp:expr, $k0:expr, $k1:expr, $k2:expr, $k3:expr, $k4:expr, $k5:expr, $k6:expr, $k7:expr) => {{
            let qp = $qp;
            let mut s = _mm256_mul_ps($k0, _mm256_load_ps(qp));
            s = _mm256_fmadd_ps($k1, _mm256_load_ps(qp.add(8)), s);
            s = _mm256_fmadd_ps($k2, _mm256_load_ps(qp.add(16)), s);
            s = _mm256_fmadd_ps($k3, _mm256_load_ps(qp.add(24)), s);
            s = _mm256_fmadd_ps($k4, _mm256_load_ps(qp.add(32)), s);
            s = _mm256_fmadd_ps($k5, _mm256_load_ps(qp.add(40)), s);
            s = _mm256_fmadd_ps($k6, _mm256_load_ps(qp.add(48)), s);
            _mm256_fmadd_ps($k7, _mm256_load_ps(qp.add(56)), s)
        }};
    }
    macro_rules! fma_head8 {
        ($s:expr, $qp:expr, $k0:expr, $k1:expr, $k2:expr, $k3:expr, $k4:expr, $k5:expr, $k6:expr, $k7:expr) => {{
            let qp = $qp;
            $s = _mm256_fmadd_ps($k0, _mm256_load_ps(qp), $s);
            $s = _mm256_fmadd_ps($k1, _mm256_load_ps(qp.add(8)), $s);
            $s = _mm256_fmadd_ps($k2, _mm256_load_ps(qp.add(16)), $s);
            $s = _mm256_fmadd_ps($k3, _mm256_load_ps(qp.add(24)), $s);
            $s = _mm256_fmadd_ps($k4, _mm256_load_ps(qp.add(32)), $s);
            $s = _mm256_fmadd_ps($k5, _mm256_load_ps(qp.add(40)), $s);
            $s = _mm256_fmadd_ps($k6, _mm256_load_ps(qp.add(48)), $s);
            $s = _mm256_fmadd_ps($k7, _mm256_load_ps(qp.add(56)), $s);
        }};
    }

    let mask0f = _mm256_set1_epi8(0x0f);
    let (k0, k1, k2, k3) = unpack_u4x32_to_f32x32(_mm256_and_si256(raw0, mask0f));
    let (k4, k5, k6, k7) = unpack_u4x32_to_f32x32(_mm256_and_si256(raw1, mask0f));

    let mut s0 = mul_head8!(q_blk_ptr, k0, k1, k2, k3, k4, k5, k6, k7);
    let mut s1 = mul_head8!(q_blk_ptr.add(D), k0, k1, k2, k3, k4, k5, k6, k7);
    let mut s2 = mul_head8!(q_blk_ptr.add(2 * D), k0, k1, k2, k3, k4, k5, k6, k7);
    let mut s3 = mul_head8!(q_blk_ptr.add(3 * D), k0, k1, k2, k3, k4, k5, k6, k7);
    let mut s4 = mul_head8!(q_blk_ptr.add(4 * D), k0, k1, k2, k3, k4, k5, k6, k7);
    let mut s5 = mul_head8!(q_blk_ptr.add(5 * D), k0, k1, k2, k3, k4, k5, k6, k7);
    let mut s6 = mul_head8!(q_blk_ptr.add(6 * D), k0, k1, k2, k3, k4, k5, k6, k7);
    let mut s7 = if active_heads == 8 {
        mul_head8!(q_blk_ptr.add(7 * D), k0, k1, k2, k3, k4, k5, k6, k7)
    } else {
        _mm256_setzero_ps()
    };

    let (h0, h1, h2, h3) =
        unpack_u4x32_to_f32x32(_mm256_and_si256(_mm256_srli_epi16::<4>(raw0), mask0f));
    let (h4, h5, h6, h7) =
        unpack_u4x32_to_f32x32(_mm256_and_si256(_mm256_srli_epi16::<4>(raw1), mask0f));

    fma_head8!(s0, q_blk_ptr.add(PACKED), h0, h1, h2, h3, h4, h5, h6, h7);
    fma_head8!(s1, q_blk_ptr.add(D + PACKED), h0, h1, h2, h3, h4, h5, h6, h7);
    fma_head8!(s2, q_blk_ptr.add(2 * D + PACKED), h0, h1, h2, h3, h4, h5, h6, h7);
    fma_head8!(s3, q_blk_ptr.add(3 * D + PACKED), h0, h1, h2, h3, h4, h5, h6, h7);
    fma_head8!(s4, q_blk_ptr.add(4 * D + PACKED), h0, h1, h2, h3, h4, h5, h6, h7);
    fma_head8!(s5, q_blk_ptr.add(5 * D + PACKED), h0, h1, h2, h3, h4, h5, h6, h7);
    fma_head8!(s6, q_blk_ptr.add(6 * D + PACKED), h0, h1, h2, h3, h4, h5, h6, h7);
    if active_heads == 8 {
        fma_head8!(s7, q_blk_ptr.add(7 * D + PACKED), h0, h1, h2, h3, h4, h5, h6, h7);
    }

    _mm256_mul_ps(_mm256_sub_ps(hsum8_ps(s0, s1, s2, s3, s4, s5, s6, s7), bias7_v), ksc_v)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn unpack_v_pair_half(
    r0: __m256i,
    r1: __m256i,
    out_lo: &mut [__m256i; 4],
    out_hi: &mut [__m256i; 4],
) {
    let mask0f = _mm256_set1_epi8(0x0f);
    let seven8 = _mm256_set1_epi8(7);

    let a_lo = _mm256_sub_epi8(_mm256_and_si256(r0, mask0f), seven8);
    let b_lo = _mm256_sub_epi8(_mm256_and_si256(r1, mask0f), seven8);
    let ulo = _mm256_unpacklo_epi8(a_lo, b_lo);
    let uhi = _mm256_unpackhi_epi8(a_lo, b_lo);
    out_lo[0] = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(ulo));
    out_lo[1] = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(uhi));
    out_lo[2] = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(ulo));
    out_lo[3] = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(uhi));

    let a_hi = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16::<4>(r0), mask0f), seven8);
    let b_hi = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16::<4>(r1), mask0f), seven8);
    let hlo = _mm256_unpacklo_epi8(a_hi, b_hi);
    let hhi = _mm256_unpackhi_epi8(a_hi, b_hi);
    out_hi[0] = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(hlo));
    out_hi[1] = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(hhi));
    out_hi[2] = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(hlo));
    out_hi[3] = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(hhi));
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn accum_qtr_2heads(
    vpairs: &[[__m256i; 4]; MPAIRS],
    npairs: usize,
    wp_base: *const i32,
    g0: usize,
    g1: usize,
    ws0: f32,
    ws1: f32,
    acc0: *mut f32,
    acc1: *mut f32,
) {
    if ws0 == 0.0 && ws1 == 0.0 {
        return;
    }
    let mut a0 = _mm256_setzero_si256();
    let mut a1 = _mm256_setzero_si256();
    let mut a2 = _mm256_setzero_si256();
    let mut a3 = _mm256_setzero_si256();
    let mut b0 = _mm256_setzero_si256();
    let mut b1 = _mm256_setzero_si256();
    let mut b2 = _mm256_setzero_si256();
    let mut b3 = _mm256_setzero_si256();

    for p in 0..npairs {
        let vp0 = vpairs[p][0];
        let vp1 = vpairs[p][1];
        let vp2 = vpairs[p][2];
        let vp3 = vpairs[p][3];
        let vw0 = _mm256_set1_epi32(*wp_base.add(p * MAX_GROUP + g0));
        let vw1 = _mm256_set1_epi32(*wp_base.add(p * MAX_GROUP + g1));
        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(vp0, vw0));
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(vp1, vw0));
        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(vp2, vw0));
        a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(vp3, vw0));
        b0 = _mm256_add_epi32(b0, _mm256_madd_epi16(vp0, vw1));
        b1 = _mm256_add_epi32(b1, _mm256_madd_epi16(vp1, vw1));
        b2 = _mm256_add_epi32(b2, _mm256_madd_epi16(vp2, vw1));
        b3 = _mm256_add_epi32(b3, _mm256_madd_epi16(vp3, vw1));
    }

    if ws0 > 0.0 {
        let vws0 = _mm256_set1_ps(ws0);
        _mm256_storeu_ps(
            acc0,
            _mm256_fmadd_ps(_mm256_cvtepi32_ps(a0), vws0, _mm256_loadu_ps(acc0)),
        );
        _mm256_storeu_ps(
            acc0.add(8),
            _mm256_fmadd_ps(_mm256_cvtepi32_ps(a1), vws0, _mm256_loadu_ps(acc0.add(8))),
        );
        _mm256_storeu_ps(
            acc0.add(16),
            _mm256_fmadd_ps(_mm256_cvtepi32_ps(a2), vws0, _mm256_loadu_ps(acc0.add(16))),
        );
        _mm256_storeu_ps(
            acc0.add(24),
            _mm256_fmadd_ps(_mm256_cvtepi32_ps(a3), vws0, _mm256_loadu_ps(acc0.add(24))),
        );
    }
    if ws1 > 0.0 {
        let vws1 = _mm256_set1_ps(ws1);
        _mm256_storeu_ps(
            acc1,
            _mm256_fmadd_ps(_mm256_cvtepi32_ps(b0), vws1, _mm256_loadu_ps(acc1)),
        );
        _mm256_storeu_ps(
            acc1.add(8),
            _mm256_fmadd_ps(_mm256_cvtepi32_ps(b1), vws1, _mm256_loadu_ps(acc1.add(8))),
        );
        _mm256_storeu_ps(
            acc1.add(16),
            _mm256_fmadd_ps(_mm256_cvtepi32_ps(b2), vws1, _mm256_loadu_ps(acc1.add(16))),
        );
        _mm256_storeu_ps(
            acc1.add(24),
            _mm256_fmadd_ps(_mm256_cvtepi32_ps(b3), vws1, _mm256_loadu_ps(acc1.add(24))),
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn accum_qtr_1head(
    vpairs: &[[__m256i; 4]; MPAIRS],
    npairs: usize,
    wp_base: *const i32,
    g0: usize,
    ws0: f32,
    acc0: *mut f32,
) {
    if ws0 == 0.0 {
        return;
    }
    let mut a0 = _mm256_setzero_si256();
    let mut a1 = _mm256_setzero_si256();
    let mut a2 = _mm256_setzero_si256();
    let mut a3 = _mm256_setzero_si256();

    for p in 0..npairs {
        let vw0 = _mm256_set1_epi32(*wp_base.add(p * MAX_GROUP + g0));
        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(vpairs[p][0], vw0));
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(vpairs[p][1], vw0));
        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(vpairs[p][2], vw0));
        a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(vpairs[p][3], vw0));
    }

    let vws0 = _mm256_set1_ps(ws0);
    _mm256_storeu_ps(
        acc0,
        _mm256_fmadd_ps(_mm256_cvtepi32_ps(a0), vws0, _mm256_loadu_ps(acc0)),
    );
    _mm256_storeu_ps(
        acc0.add(8),
        _mm256_fmadd_ps(_mm256_cvtepi32_ps(a1), vws0, _mm256_loadu_ps(acc0.add(8))),
    );
    _mm256_storeu_ps(
        acc0.add(16),
        _mm256_fmadd_ps(_mm256_cvtepi32_ps(a2), vws0, _mm256_loadu_ps(acc0.add(16))),
    );
    _mm256_storeu_ps(
        acc0.add(24),
        _mm256_fmadd_ps(_mm256_cvtepi32_ps(a3), vws0, _mm256_loadu_ps(acc0.add(24))),
    );
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn accum_qtr_all_heads(
    vpairs: &[[__m256i; 4]; MPAIRS],
    npairs: usize,
    wp_base: *const i32,
    w_scale: &[f32; MAX_GROUP],
    states: &mut [HeadState],
    group: usize,
    dim_offset: usize,
) {
    let sp = states.as_mut_ptr();
    let mut g = 0usize;
    while g + 1 < group {
        let acc0 = (*sp.add(g)).acc.as_mut_ptr().add(dim_offset);
        let acc1 = (*sp.add(g + 1)).acc.as_mut_ptr().add(dim_offset);
        accum_qtr_2heads(
            vpairs,
            npairs,
            wp_base,
            g,
            g + 1,
            w_scale[g],
            w_scale[g + 1],
            acc0,
            acc1,
        );
        g += 2;
    }
    if g < group {
        let acc0 = (*sp.add(g)).acc.as_mut_ptr().add(dim_offset);
        accum_qtr_1head(vpairs, npairs, wp_base, g, w_scale[g], acc0);
    }
}

// ---------------------------------------------------------------------------
// Scalar primitives (portable fallback)
// ---------------------------------------------------------------------------

#[inline(always)]
unsafe fn unpack_int4_d128_scalar(p: *const u8) -> [f32; D] {
    let mut x = [0.0f32; D];
    for j in 0..PACKED {
        let b = *p.add(j);
        x[j] = ((b & 0x0f) as i32 - 7) as f32;
        x[j + PACKED] = ((b >> 4) as i32 - 7) as f32;
    }
    x
}

#[inline(always)]
unsafe fn dot_fp32_int4_d128_scalar(q: *const f32, k: &[f32; D], kscale: f32) -> f32 {
    let mut s = 0.0f32;
    for j in 0..D {
        s += *q.add(j) * k[j];
    }
    s * kscale
}

#[inline(always)]
fn axpy_int4_d128_scalar(acc: &mut [f32; D], pv: f32, v: &[f32; D]) {
    for j in 0..D {
        acc[j] += pv * v[j];
    }
}

#[inline(always)]
fn scale_acc_d128_scalar(acc: &mut [f32; D], alpha: f32) {
    for v in acc.iter_mut() {
        *v *= alpha;
    }
}

// ---------------------------------------------------------------------------
// The two COMPLETE loop functions. Dispatch happens once per API call.
//
// Per-token exp trick: with d = score - m, the required exponent is
//   new max -> exp(m - score) ; otherwise -> exp(score - m)
// Both equal exp(-|d|). So a single `exp256` over 8 lanes gives alpha-or-p
// for every head, and the (rarely taken) scalar branch decides its role.
// ---------------------------------------------------------------------------

#[allow(dead_code)]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn compute_block_avx2(c: &Ctx, wi: usize, states: &mut [HeadState]) {
    compute_block_avx2_strided(c, wi, c.s, states);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn compute_block_avx2_strided(
    c: &Ctx,
    wi: usize,
    kv_stride: usize,
    states: &mut [HeadState],
) {
    // Each work item owns its slice exclusively -> reset here (in parallel),
    // so the shared partials buffer needs no per-call malloc/clear.
    for st in states.iter_mut() {
        *st = HeadState::empty();
    }

    if c.nchunks == 0 || c.s == 0 {
        return;
    }
    let kv_h = wi / c.nchunks;
    let chunk = wi % c.nchunks;
    let blk = (c.s + c.nchunks - 1) / c.nchunks;
    let t0 = (chunk * blk).min(c.s);
    let t1 = ((chunk + 1) * blk).min(c.s);
    if t0 >= t1 {
        return;
    }

    let base = kv_h * kv_stride;
    let q_base = (c.q as *const f32).add(kv_h * c.group * D);
    let kd = c.kd as *const u8;
    let ks = c.ks as *const f32;
    let vd = c.vd as *const u8;
    let vs = c.vs as *const f32;
    let group = c.group;
    let n_blk8 = (group + 7) / 8;

    let mut q_scaled = AlignedQ([[0.0f32; D]; MAX_GROUP]);
    let mut q_bias7 = AlignedVec([0.0f32; MAX_GROUP]);
    for g in 0..group {
        let qg = q_base.add(g * D);
        let mut sum_q = 0.0f32;
        for j in 0..D {
            let v = *qg.add(j) * c.attn_scale;
            q_scaled.0[g][j] = v;
            sum_q += v;
        }
        q_bias7.0[g] = 7.0 * sum_q;
    }

    let mut st_m = AlignedVec([EMPTY_M; MAX_GROUP]);
    let mut st_l = AlignedVec([0.0f32; MAX_GROUP]);
    let mut w_scale = AlignedVec([0.0f32; MAX_GROUP]);
    let mut alpha_arr = AlignedVec([0.0f32; MAX_GROUP]);
    let mut scores_blk = AlignedScores([[0.0f32; MAX_GROUP]; MBLK]);
    let mut w_f32 = AlignedScores([[0.0f32; MAX_GROUP]; MBLK]);
    let mut w_pairs = AlignedWPairs([[0i32; MAX_GROUP]; MPAIRS]);
    let mut vsc_blk = [0.0f32; MBLK];
    let mut v_qtr_lo = [[_mm256_setzero_si256(); 4]; MPAIRS];
    let mut v_qtr_hi = [[_mm256_setzero_si256(); 4]; MPAIRS];

    let cap = _mm256_set1_epi32(32767);
    let zero_f = _mm256_setzero_ps();
    let inv32767_f = _mm256_set1_ps(1.0 / 32767.0);
    let f32767 = _mm256_set1_ps(32767.0);
    let tiny_f = _mm256_set1_ps(1e-38);

    let mut tb = t0;
    while tb < t1 {
        let len = (t1 - tb).min(MBLK);
        let npairs = (len + 1) / 2;

        // --- Step A: Q · K (2-pass register-resident FP32 with -7 hoisted) ---
        let mut m_new_v = [_mm256_set1_ps(EMPTY_M); 4];
        for blk8 in 0..n_blk8 {
            m_new_v[blk8] = _mm256_load_ps(st_m.0.as_ptr().add(blk8 * 8));
        }

        for i in 0..len {
            let idx = base + tb + i;
            _mm_prefetch(kd.add((idx + 8) * PACKED) as *const i8, _MM_HINT_T0);
            let ksc_v = _mm256_set1_ps(*ks.add(idx));
            vsc_blk[i] = *vs.add(idx);
            let kp = kd.add(idx * PACKED);
            let raw0 = _mm256_loadu_si256(kp as *const __m256i);
            let raw1 = _mm256_loadu_si256(kp.add(32) as *const __m256i);
            for blk8 in 0..n_blk8 {
                let active = (group - blk8 * 8).min(8);
                let bias7_v = _mm256_load_ps(q_bias7.0.as_ptr().add(blk8 * 8));
                let sv = scores_8heads_avx2(
                    q_scaled.0[blk8 * 8].as_ptr(),
                    raw0,
                    raw1,
                    bias7_v,
                    ksc_v,
                    active,
                );
                _mm256_store_ps(scores_blk.0[i].as_mut_ptr().add(blk8 * 8), sv);
                m_new_v[blk8] = _mm256_max_ps(m_new_v[blk8], sv);
            }
        }

        // --- Step B: Online Softmax rescale + exp256 weights + i16 pair pack ---
        let mut any_active = false;
        for blk8 in 0..n_blk8 {
            let active = (group - blk8 * 8).min(8);
            let valid_mask = (1i32 << active) - 1;
            let m_old = _mm256_load_ps(st_m.0.as_ptr().add(blk8 * 8));
            let m_new = m_new_v[blk8];
            let mut l_v = _mm256_load_ps(st_l.0.as_ptr().add(blk8 * 8));

            let gt_mask =
                _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(m_new, m_old)) & valid_mask;
            if gt_mask != 0 {
                let alpha_v = exp256(_mm256_sub_ps(m_old, m_new));
                l_v = _mm256_mul_ps(l_v, alpha_v);
                _mm256_store_ps(st_m.0.as_mut_ptr().add(blk8 * 8), m_new);
                _mm256_store_ps(alpha_arr.0.as_mut_ptr().add(blk8 * 8), alpha_v);
                for b in 0..active {
                    let g = blk8 * 8 + b;
                    if (gt_mask & (1 << b)) != 0 && st_l.0[g] > 0.0 {
                        scale_acc_d128(states[g].acc.as_mut_ptr(), alpha_arr.0[g]);
                    }
                }
            }

            let mut w_max_v = zero_f;
            for i in 0..len {
                let sv = _mm256_load_ps(scores_blk.0[i].as_ptr().add(blk8 * 8));
                let pv = exp256(_mm256_sub_ps(sv, m_new));
                l_v = _mm256_add_ps(l_v, pv);
                let wv = _mm256_mul_ps(pv, _mm256_set1_ps(vsc_blk[i]));
                w_max_v = _mm256_max_ps(w_max_v, wv);
                _mm256_store_ps(w_f32.0[i].as_mut_ptr().add(blk8 * 8), wv);
            }
            _mm256_store_ps(st_l.0.as_mut_ptr().add(blk8 * 8), l_v);

            let wsc_v = _mm256_mul_ps(w_max_v, inv32767_f);
            _mm256_store_ps(w_scale.0.as_mut_ptr().add(blk8 * 8), wsc_v);

            let pos_cmp = _mm256_cmp_ps::<_CMP_GT_OQ>(w_max_v, zero_f);
            let active_bits = _mm256_movemask_ps(pos_cmp) & valid_mask;
            if active_bits != 0 {
                any_active = true;
                let inv_w = _mm256_and_ps(
                    pos_cmp,
                    _mm256_div_ps(f32767, _mm256_max_ps(w_max_v, tiny_f)),
                );
                for p in 0..npairs {
                    let w0 = _mm256_min_epi32(
                        _mm256_cvtps_epi32(_mm256_mul_ps(
                            _mm256_load_ps(w_f32.0[2 * p].as_ptr().add(blk8 * 8)),
                            inv_w,
                        )),
                        cap,
                    );
                    let w1 = if 2 * p + 1 < len {
                        _mm256_min_epi32(
                            _mm256_cvtps_epi32(_mm256_mul_ps(
                                _mm256_load_ps(w_f32.0[2 * p + 1].as_ptr().add(blk8 * 8)),
                                inv_w,
                            )),
                            cap,
                        )
                    } else {
                        _mm256_setzero_si256()
                    };
                    let wp = _mm256_or_si256(w0, _mm256_slli_epi32::<16>(w1));
                    _mm256_store_si256(
                        w_pairs.0[p].as_mut_ptr().add(blk8 * 8) as *mut __m256i,
                        wp,
                    );
                }
            }
        }

        // --- Step C: p · V (2-token interleaved INT16 vpmaddwd, -7 offset) ---
        if any_active {
            _mm_prefetch(
                vd.add((base + tb + MBLK) * PACKED) as *const i8,
                _MM_HINT_T0,
            );
            // Half 0: bytes 0..32 -> dims 0..32 (lo) and 64..96 (hi)
            for p in 0..npairs {
                let idx0 = base + tb + 2 * p;
                let idx1 = if 2 * p + 1 < len { idx0 + 1 } else { idx0 };
                let r0 = _mm256_loadu_si256(vd.add(idx0 * PACKED) as *const __m256i);
                let r1 = _mm256_loadu_si256(vd.add(idx1 * PACKED) as *const __m256i);
                unpack_v_pair_half(r0, r1, &mut v_qtr_lo[p], &mut v_qtr_hi[p]);
            }
            accum_qtr_all_heads(
                &v_qtr_lo,
                npairs,
                w_pairs.0.as_ptr() as *const i32,
                &w_scale.0,
                states,
                group,
                0,
            );
            accum_qtr_all_heads(
                &v_qtr_hi,
                npairs,
                w_pairs.0.as_ptr() as *const i32,
                &w_scale.0,
                states,
                group,
                64,
            );

            // Half 1: bytes 32..64 -> dims 32..64 (lo) and 96..128 (hi)
            for p in 0..npairs {
                let idx0 = base + tb + 2 * p;
                let idx1 = if 2 * p + 1 < len { idx0 + 1 } else { idx0 };
                let r0 = _mm256_loadu_si256(vd.add(idx0 * PACKED + 32) as *const __m256i);
                let r1 = _mm256_loadu_si256(vd.add(idx1 * PACKED + 32) as *const __m256i);
                unpack_v_pair_half(r0, r1, &mut v_qtr_lo[p], &mut v_qtr_hi[p]);
            }
            accum_qtr_all_heads(
                &v_qtr_lo,
                npairs,
                w_pairs.0.as_ptr() as *const i32,
                &w_scale.0,
                states,
                group,
                32,
            );
            accum_qtr_all_heads(
                &v_qtr_hi,
                npairs,
                w_pairs.0.as_ptr() as *const i32,
                &w_scale.0,
                states,
                group,
                96,
            );
        }

        tb += len;
    }

    for g in 0..group {
        states[g].m = st_m.0[g];
        states[g].l = st_l.0[g];
    }
}

#[allow(dead_code)]
unsafe fn compute_block_scalar(c: &Ctx, wi: usize, states: &mut [HeadState]) {
    compute_block_scalar_strided(c, wi, c.s, states);
}

unsafe fn compute_block_scalar_strided(
    c: &Ctx,
    wi: usize,
    kv_stride: usize,
    states: &mut [HeadState],
) {
    for st in states.iter_mut() {
        *st = HeadState::empty();
    }

    if c.nchunks == 0 || c.s == 0 {
        return;
    }
    let kv_h = wi / c.nchunks;
    let chunk = wi % c.nchunks;
    let blk = (c.s + c.nchunks - 1) / c.nchunks;
    let t0 = (chunk * blk).min(c.s);
    let t1 = ((chunk + 1) * blk).min(c.s);
    if t0 >= t1 {
        return;
    }
    let base = kv_h * kv_stride;
    let q_base = (c.q as *const f32).add(kv_h * c.group * D);
    let kd = c.kd as *const u8;
    let ks = c.ks as *const f32;
    let vd = c.vd as *const u8;
    let vs = c.vs as *const f32;
    let group = c.group;
    let mut scores = [0.0f32; MAX_GROUP];
    let mut exps = [0.0f32; MAX_GROUP];

    for t in t0..t1 {
        let idx = base + t;
        let ksc = *ks.add(idx);
        let vsc = *vs.add(idx);
        let k = unpack_int4_d128_scalar(kd.add(idx * PACKED));
        for g in 0..group {
            scores[g] =
                dot_fp32_int4_d128_scalar(q_base.add(g * D), &k, ksc) * c.attn_scale;
            let d = scores[g] - states[g].m;
            exps[g] = fast_exp(-d.abs());
        }
        let v = unpack_int4_d128_scalar(vd.add(idx * PACKED));
        for g in 0..group {
            let score = scores[g];
            let r = exps[g];
            let st = &mut states[g];
            if score > st.m {
                scale_acc_d128_scalar(&mut st.acc, r);
                axpy_int4_d128_scalar(&mut st.acc, vsc, &v);
                st.l = st.l * r + 1.0;
                st.m = score;
            } else {
                st.l += r;
                if r != 0.0 {
                    axpy_int4_d128_scalar(&mut st.acc, r * vsc, &v);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Runtime dispatch + persistent rayon pool
// ---------------------------------------------------------------------------

fn avx2_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// 0 = defer to env / auto; >0 = explicit thread count override.
static OVERRIDE_THREADS: AtomicI32 = AtomicI32::new(0);
/// 0 = defer to APU_BLOCK_SIZE / auto; >0 = explicit fixed block size; <0 = force auto (no env lookup).
static OVERRIDE_BLOCK: AtomicI32 = AtomicI32::new(0);

#[cfg(target_arch = "x86_64")]
unsafe fn l2_from_deterministic_leaf(leaf: u32) -> usize {
    for sub in 0..16u32 {
        let r = __cpuid_count(leaf, sub);
        let ctype = r.eax & 0x1f;
        if ctype == 0 {
            break;
        }
        let level = (r.eax >> 5) & 0x7;
        if level == 2 && (ctype == 1 || ctype == 3) {
            let ways = ((r.ebx >> 22) & 0x3ff) as usize + 1;
            let parts = ((r.ebx >> 12) & 0x3ff) as usize + 1;
            let line = (r.ebx & 0xfff) as usize + 1;
            let sets = r.ecx as usize + 1;
            let total_kb = (ways * parts * line * sets) / 1024;
            let max_threads_sharing = (((r.eax >> 14) & 0xfff) as usize + 1).max(1);
            return if max_threads_sharing <= 2 {
                total_kb
            } else {
                (total_kb / max_threads_sharing).max(256)
            };
        }
    }
    0
}

#[cfg(target_arch = "x86_64")]
fn detect_l2_cache_kb_x86() -> usize {
    unsafe {
        if __cpuid(0).eax >= 4 {
            let kb = l2_from_deterministic_leaf(4);
            if kb > 0 {
                return kb;
            }
        }
        let max_ext = __cpuid(0x8000_0000).eax;
        if max_ext >= 0x8000_001d {
            let kb = l2_from_deterministic_leaf(0x8000_001d);
            if kb > 0 {
                return kb;
            }
        }
        if max_ext >= 0x8000_0006 {
            return ((__cpuid(0x8000_0006).ecx >> 16) & 0xffff) as usize;
        }
        0
    }
}

fn l2_cache_kb() -> usize {
    static L2_KB: OnceLock<usize> = OnceLock::new();
    *L2_KB.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            detect_l2_cache_kb_x86()
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            0
        }
    })
}

fn l2_target_block() -> usize {
    let kb = l2_cache_kb();
    if kb == 0 {
        BLOCK
    } else if kb <= 384 {
        1024
    } else if kb <= 1024 {
        2048
    } else {
        4096
    }
}

fn resolve_threads() -> usize {
    let ov = OVERRIDE_THREADS.load(Ordering::Relaxed);
    if ov > 0 {
        return (ov as usize).clamp(1, MAX_THREADS);
    }
    let n = (|| {
        for key in ["APU_NUM_THREADS", "RAYON_NUM_THREADS"] {
            if let Ok(v) = std::env::var(key) {
                if let Ok(n) = v.parse::<usize>() {
                    if n > 0 {
                        return n;
                    }
                }
            }
        }
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    })();
    n.clamp(1, MAX_THREADS)
}

fn configured_fixed_block() -> Option<usize> {
    let ov = OVERRIDE_BLOCK.load(Ordering::Relaxed);
    if ov > 0 {
        return Some((ov as usize).clamp(MIN_BLOCK, MAX_BLOCK));
    }
    if ov < 0 {
        return None;
    }
    if let Ok(v) = std::env::var("APU_BLOCK_SIZE") {
        let t = v.trim();
        if t.is_empty() || t.eq_ignore_ascii_case("auto") || t == "0" {
            return None;
        }
        if let Ok(n) = t.parse::<usize>() {
            if n > 0 {
                return Some(n.clamp(MIN_BLOCK, MAX_BLOCK));
            }
        }
    }
    None
}

fn resolve_block_size(s: usize, h_kv: usize, threads: usize) -> usize {
    if let Some(fixed) = configured_fixed_block() {
        return fixed;
    }
    let base = l2_target_block();
    if s == 0 || h_kv == 0 || threads <= 1 {
        return base;
    }
    let min_chunks_per_kv = (2 * threads + h_kv - 1) / h_kv;
    if min_chunks_per_kv <= 1 {
        return base;
    }
    let aligned = ((s / min_chunks_per_kv) / MBLK) * MBLK;
    aligned.clamp(MIN_AUTO_BLOCK, base)
}

/// Long-lived rayon pools, keyed by thread count (no per-call thread spawn).
fn thread_pool(n: usize) -> Arc<ThreadPool> {
    static POOLS: OnceLock<Mutex<HashMap<usize, Arc<ThreadPool>>>> = OnceLock::new();
    let mut map = POOLS
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    map.entry(n)
        .or_insert_with(|| {
            Arc::new(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(n)
                    .build()
                    .expect("rayon ThreadPoolBuilder::build failed"),
            )
        })
        .clone()
}

thread_local! {
    /// Reused across layers/calls: no malloc and no serial zero-fill per decode.
    /// Each work item resets its own `group` states inside compute_block_*.
    static PARTIALS: RefCell<Vec<HeadState>> = RefCell::new(Vec::new());
}

#[allow(dead_code)]
#[cfg(target_arch = "x86_64")]
unsafe fn run_blocks(c: &Ctx, pool: &ThreadPool, partials: &mut [HeadState]) {
    run_blocks_strided(c, c.s, pool, partials);
}

#[cfg(target_arch = "x86_64")]
unsafe fn run_blocks_strided(
    c: &Ctx,
    kv_stride: usize,
    pool: &ThreadPool,
    partials: &mut [HeadState],
) {
    let group = c.group;
    if c.avx2 {
        pool.install(|| {
            partials
                .par_chunks_mut(group)
                .enumerate()
                .for_each(|(wi, st)| compute_block_avx2_strided(c, wi, kv_stride, st));
        });
    } else {
        pool.install(|| {
            partials
                .par_chunks_mut(group)
                .enumerate()
                .for_each(|(wi, st)| compute_block_scalar_strided(c, wi, kv_stride, st));
        });
    }
}

#[allow(dead_code)]
#[cfg(not(target_arch = "x86_64"))]
fn run_blocks(c: &Ctx, pool: &ThreadPool, partials: &mut [HeadState]) {
    run_blocks_strided(c, c.s, pool, partials);
}

#[cfg(not(target_arch = "x86_64"))]
fn run_blocks_strided(
    c: &Ctx,
    kv_stride: usize,
    pool: &ThreadPool,
    partials: &mut [HeadState],
) {
    let group = c.group;
    pool.install(|| {
        partials
            .par_chunks_mut(group)
            .enumerate()
            .for_each(|(wi, st)| unsafe { compute_block_scalar_strided(c, wi, kv_stride, st) });
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn merge_partials_avx2(c: &Ctx, partials: &[HeadState]) {
    let out_o = c.oo as *mut f32;
    let out_m = c.om as *mut f32;
    let out_l = c.ol as *mut f32;
    for kv_h in 0..c.h_kv {
        for g in 0..c.group {
            let h = kv_h * c.group + g;
            let mut m = EMPTY_M;
            let mut l = 0.0f32;
            let mut acc = [0.0f32; D];
            for ch in 0..c.nchunks {
                let p = &partials[(kv_h * c.nchunks + ch) * c.group + g];
                if p.l == 0.0 {
                    continue;
                }
                let m_new = if p.m > m { p.m } else { m };
                let e0 = (m - m_new).exp();
                let e1 = (p.m - m_new).exp();
                let ve0 = _mm256_set1_ps(e0);
                let ve1 = _mm256_set1_ps(e1);
                let ap = acc.as_mut_ptr();
                let pp = p.acc.as_ptr();
                for j in 0..16 {
                    let a = _mm256_loadu_ps(ap.add(j * 8));
                    let b = _mm256_loadu_ps(pp.add(j * 8));
                    _mm256_storeu_ps(
                        ap.add(j * 8),
                        _mm256_fmadd_ps(b, ve1, _mm256_mul_ps(a, ve0)),
                    );
                }
                l = l * e0 + p.l * e1;
                m = m_new;
            }
            let base = h * D;
            if l > 0.0 {
                let vinv = _mm256_set1_ps(1.0 / l);
                let ap = acc.as_ptr();
                let op = out_o.add(base);
                for j in 0..16 {
                    let a = _mm256_loadu_ps(ap.add(j * 8));
                    _mm256_storeu_ps(op.add(j * 8), _mm256_mul_ps(a, vinv));
                }
                *out_m.add(h) = m;
                *out_l.add(h) = l;
            } else {
                let vz = _mm256_setzero_ps();
                let op = out_o.add(base);
                for j in 0..16 {
                    _mm256_storeu_ps(op.add(j * 8), vz);
                }
                *out_m.add(h) = EMPTY_M;
                *out_l.add(h) = 0.0;
            }
        }
    }
}

/// Merge all (kv_h, chunk) partial states per query head, then normalise.
/// This loop is O(h_q * nchunks), not the token hot path, so exact exp() is
/// fine here.
fn merge_partials(c: &Ctx, partials: &[HeadState]) {
    #[cfg(target_arch = "x86_64")]
    if c.avx2 {
        unsafe { merge_partials_avx2(c, partials) };
        return;
    }
    let out_o = c.oo as *mut f32;
    let out_m = c.om as *mut f32;
    let out_l = c.ol as *mut f32;
    for kv_h in 0..c.h_kv {
        for g in 0..c.group {
            let h = kv_h * c.group + g;
            let mut m = EMPTY_M;
            let mut l = 0.0f32;
            let mut acc = [0.0f32; D];
            for ch in 0..c.nchunks {
                let p = &partials[(kv_h * c.nchunks + ch) * c.group + g];
                if p.l == 0.0 {
                    continue;
                }
                let m_new = if p.m > m { p.m } else { m };
                let e0 = (m - m_new).exp();
                let e1 = (p.m - m_new).exp();
                for j in 0..D {
                    acc[j] = acc[j] * e0 + p.acc[j] * e1;
                }
                l = l * e0 + p.l * e1;
                m = m_new;
            }
            let base = h * D;
            if l > 0.0 {
                let inv = 1.0 / l;
                for j in 0..D {
                    unsafe { *out_o.add(base + j) = acc[j] * inv };
                }
                unsafe {
                    *out_m.add(h) = m;
                    *out_l.add(h) = l;
                }
            } else {
                for j in 0..D {
                    unsafe { *out_o.add(base + j) = 0.0 };
                }
                unsafe {
                    *out_m.add(h) = EMPTY_M;
                    *out_l.add(h) = 0.0;
                }
            }
        }
    }
}

unsafe fn compute_all(c: &Ctx) {
    compute_all_strided(c, c.s);
}

unsafe fn compute_all_strided(c: &Ctx, kv_stride: usize) {
    let total = match c.nchunks.checked_mul(c.h_kv * c.group) {
        Some(v) => v,
        None => return,
    };
    let pool = thread_pool(c.threads);
    PARTIALS.with(|cell| {
        let mut buf = cell.borrow_mut();
        if buf.len() < total {
            buf.resize(total, HeadState::empty());
        }
        let partials = &mut buf[..total];
        run_blocks_strided(c, kv_stride, &pool, partials);
        merge_partials(c, partials);
    });
}

// ---------------------------------------------------------------------------
// FFI entry point
// ---------------------------------------------------------------------------

/// # Safety
/// All pointers must reference valid, contiguous buffers of the documented
/// shapes; `h_q` must be a positive multiple of `h_kv` with
/// `h_q / h_kv <= MAX_GROUP`; `s_middle >= 0`.
///
/// out_o is the *normalised* attention output, out_m / out_l are the Online
/// Softmax statistics. PyTorch merges branches with:
///   m = max(m1, m2); e_i = exp(m_i - m)
///   l = l1*e1 + l2*e2
///   o = (o1*l1*e1 + o2*l2*e2) / l
#[no_mangle]
pub unsafe extern "C" fn apu_int4_attn_decode_d128(
    q: *const f32,       // [h_q, 128]
    k_data: *const u8,   // [h_kv, s_middle, 64] head-major
    k_scale: *const f32, // [h_kv, s_middle]
    v_data: *const u8,   // [h_kv, s_middle, 64]
    v_scale: *const f32, // [h_kv, s_middle]
    h_q: c_int,
    h_kv: c_int,
    s_middle: c_int,
    attn_scale: f32,     // e.g. 1 / sqrt(128)
    out_o: *mut f32,     // [h_q, 128]
    out_m: *mut f32,     // [h_q]
    out_l: *mut f32,     // [h_q]
) {
    // Validate BEFORE any `as usize`: a negative c_int would otherwise wrap
    // into a huge usize and drive out-of-bounds pointer arithmetic.
    if h_q <= 0 || h_kv <= 0 || s_middle < 0 {
        return;
    }
    if q.is_null() || out_o.is_null() || out_m.is_null() || out_l.is_null() {
        return;
    }
    let h_q = h_q as usize;
    let h_kv = h_kv as usize;
    let s = s_middle as usize;
    if h_q % h_kv != 0 {
        return;
    }
    let group = h_q / h_kv;
    if group > MAX_GROUP {
        return;
    }
    if s > 0
        && (k_data.is_null() || k_scale.is_null() || v_data.is_null() || v_scale.is_null())
    {
        return;
    }

    let threads = resolve_threads();
    let block = resolve_block_size(s, h_kv, threads);
    let nchunks = if s == 0 { 0 } else { (s + block - 1) / block };
    let c = Ctx {
        q: q as usize,
        kd: k_data as usize,
        ks: k_scale as usize,
        vd: v_data as usize,
        vs: v_scale as usize,
        oo: out_o as usize,
        om: out_m as usize,
        ol: out_l as usize,
        h_kv,
        group,
        s,
        nchunks,
        attn_scale,
        avx2: avx2_available(),
        threads,
    };
    compute_all(&c);
}

/// Strided variant of `apu_int4_attn_decode_d128` for pre-allocated capacity
/// pools: `k_data`/`v_data` have layout `[h_kv, kv_stride, 64]` and
/// `k_scale`/`v_scale` have layout `[h_kv, kv_stride]`, with valid tokens in
/// `0..s_middle` (`kv_stride >= s_middle`).
#[no_mangle]
pub unsafe extern "C" fn apu_int4_attn_decode_d128_strided(
    q: *const f32,
    k_data: *const u8,
    k_scale: *const f32,
    v_data: *const u8,
    v_scale: *const f32,
    h_q: c_int,
    h_kv: c_int,
    s_middle: c_int,
    kv_stride: c_int,
    attn_scale: f32,
    out_o: *mut f32,
    out_m: *mut f32,
    out_l: *mut f32,
) {
    if h_q <= 0 || h_kv <= 0 || s_middle < 0 || kv_stride < s_middle {
        return;
    }
    if q.is_null() || out_o.is_null() || out_m.is_null() || out_l.is_null() {
        return;
    }
    let h_q = h_q as usize;
    let h_kv = h_kv as usize;
    let s = s_middle as usize;
    let stride = kv_stride as usize;
    if h_q % h_kv != 0 {
        return;
    }
    let group = h_q / h_kv;
    if group > MAX_GROUP {
        return;
    }
    if s > 0
        && (k_data.is_null() || k_scale.is_null() || v_data.is_null() || v_scale.is_null())
    {
        return;
    }

    let threads = resolve_threads();
    let block = resolve_block_size(s, h_kv, threads);
    let nchunks = if s == 0 { 0 } else { (s + block - 1) / block };
    let c = Ctx {
        q: q as usize,
        kd: k_data as usize,
        ks: k_scale as usize,
        vd: v_data as usize,
        vs: v_scale as usize,
        oo: out_o as usize,
        om: out_m as usize,
        ol: out_l as usize,
        h_kv,
        group,
        s,
        nchunks,
        attn_scale,
        avx2: avx2_available(),
        threads,
    };
    compute_all_strided(&c, stride);
}

/// bit0 = AVX2+FMA active, bit1 = AVX-512F present (reported only).
#[no_mangle]
pub extern "C" fn apu_dispatch_info() -> c_int {
    let mut r = 0;
    #[cfg(target_arch = "x86_64")]
    {
        if avx2_available() {
            r |= 1;
        }
        if is_x86_feature_detected!("avx512f") {
            r |= 2;
        }
    }
    r
}

#[no_mangle]
pub extern "C" fn apu_num_threads() -> c_int {
    resolve_threads().min(i32::MAX as usize) as c_int
}

/// Detected per-core L2 cache capacity in KB (0 if unavailable).
#[no_mangle]
pub extern "C" fn apu_l2_cache_kb() -> c_int {
    l2_cache_kb().min(i32::MAX as usize) as c_int
}

/// Override thread count from code (0 restores env / hardware parallelism).
#[no_mangle]
pub extern "C" fn apu_set_num_threads(n: c_int) {
    OVERRIDE_THREADS.store(if n > 0 { n } else { 0 }, Ordering::Relaxed);
}

/// Override block size from code (>0 = fixed, -1 = force auto, 0 = restore env/auto).
#[no_mangle]
pub extern "C" fn apu_set_block_size(block: c_int) {
    let val = if block > 0 {
        block
    } else if block < 0 {
        -1
    } else {
        0
    };
    OVERRIDE_BLOCK.store(val, Ordering::Relaxed);
}

/// Configured fixed block size, or the L2-derived base block size in auto mode.
#[no_mangle]
pub extern "C" fn apu_block_size() -> c_int {
    configured_fixed_block()
        .unwrap_or_else(l2_target_block)
        .min(i32::MAX as usize) as c_int
}

/// Effective block size for `(s_middle, h_kv, threads)` (`threads <= 0` uses `apu_num_threads()`).
#[no_mangle]
pub extern "C" fn apu_effective_block_size(s_middle: c_int, h_kv: c_int, threads: c_int) -> c_int {
    let s = if s_middle > 0 { s_middle as usize } else { 0 };
    let hk = if h_kv > 0 { h_kv as usize } else { 1 };
    let th = if threads > 0 {
        (threads as usize).clamp(1, MAX_THREADS)
    } else {
        resolve_threads()
    };
    resolve_block_size(s, hk, th).min(i32::MAX as usize) as c_int
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn quantize(x: &[f32; D]) -> ([u8; PACKED], f32) {
        let max = x.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let s = max / 7.0;
        let mut nib = [0i32; D];
        for j in 0..D {
            nib[j] = if s > 0.0 {
                (x[j] / s).round().clamp(-7.0, 7.0) as i32
            } else {
                0
            };
        }
        let mut p = [0u8; PACKED];
        for j in 0..PACKED {
            p[j] = ((nib[j] + 7) as u8) | (((nib[j + PACKED] + 7) as u8) << 4);
        }
        (p, s)
    }

    fn rng(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 33) as f32 / 2147483648.0) - 1.0
    }

    #[test]
    fn fast_exp_accuracy() {
        let mut seed = 7u64;
        for _ in 0..20000 {
            let x = -(rng(&mut seed).abs() * 60.0); // [-60, 0]
            let a = fast_exp(x);
            let b = x.exp();
            if b > 1e-30 {
                let rel = (a - b).abs() / b;
                assert!(rel < 1e-5, "fast_exp({x}): {a} vs {b}, rel={rel}");
            } else {
                assert!(a.abs() < 1e-30);
            }
        }
        assert_eq!(fast_exp(0.0), 1.0);
        assert!((fast_exp(-1.0) - (-1.0f32).exp()).abs() < 1e-6);
        assert!((fast_exp(-5.0) - (-5.0f32).exp()).abs() < 1e-6);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn exp256_accuracy_and_hsum() {
        if !avx2_available() {
            return;
        }
        let mut seed = 11u64;
        for _ in 0..2000 {
            let mut x = [0.0f32; 8];
            for v in x.iter_mut() {
                *v = -(rng(&mut seed).abs() * 60.0);
            }
            let mut out = [0.0f32; 8];
            unsafe {
                _mm256_storeu_ps(out.as_mut_ptr(), exp256(_mm256_loadu_ps(x.as_ptr())));
            }
            for i in 0..8 {
                let b = x[i].exp();
                if b > 1e-30 {
                    let rel = (out[i] - b).abs() / b;
                    assert!(rel < 1e-5, "exp256 lane {i}: {} vs {b}, rel={rel}", out[i]);
                }
            }
        }
        // hsum256 is a pure SIMD reduction
        let mut seed2 = 5u64;
        for _ in 0..1000 {
            let mut a = [0.0f32; 8];
            for v in a.iter_mut() {
                *v = rng(&mut seed2);
            }
            let got = unsafe { hsum256(_mm256_loadu_ps(a.as_ptr())) };
            let want: f32 = a.iter().sum();
            assert!((got - want).abs() < 1e-4, "hsum {got} vs {want}");
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_block_matches_scalar_block() {
        if !avx2_available() {
            eprintln!("skip: no AVX2+FMA on this CPU");
            return;
        }
        let h_kv = 2usize;
        let group = 3usize;
        let h_q = h_kv * group;
        let s = 2300usize; // > 2 * BLOCK -> exercises the merge path
        let nchunks = (s + BLOCK - 1) / BLOCK;
        let mut seed = 0xABCDEFu64;
        let mut q = vec![0.0f32; h_q * D];
        let mut kd = vec![0u8; h_kv * s * PACKED];
        let mut ks = vec![0.0f32; h_kv * s];
        let mut vd = vec![0u8; h_kv * s * PACKED];
        let mut vs = vec![0.0f32; h_kv * s];
        for v in q.iter_mut() {
            *v = rng(&mut seed) * 0.5;
        }
        for kv_h in 0..h_kv {
            for t in 0..s {
                let idx = kv_h * s + t;
                let mut k = [0.0f32; D];
                let mut v = [0.0f32; D];
                for j in 0..D {
                    k[j] = rng(&mut seed);
                    v[j] = rng(&mut seed);
                }
                let (pk, sk) = quantize(&k);
                let (pv, sv) = quantize(&v);
                kd[idx * PACKED..idx * PACKED + PACKED].copy_from_slice(&pk);
                vd[idx * PACKED..idx * PACKED + PACKED].copy_from_slice(&pv);
                ks[idx] = sk;
                vs[idx] = sv;
            }
        }
        let c = Ctx {
            q: q.as_ptr() as usize,
            kd: kd.as_ptr() as usize,
            ks: ks.as_ptr() as usize,
            vd: vd.as_ptr() as usize,
            vs: vs.as_ptr() as usize,
            oo: 0,
            om: 0,
            ol: 0,
            h_kv,
            group,
            s,
            nchunks,
            attn_scale: 1.0 / (D as f32).sqrt(),
            avx2: true,
            threads: 1,
        };
        let nw = h_kv * nchunks;
        let mut a: Vec<HeadState> = (0..nw * group).map(|_| HeadState::empty()).collect();
        let mut b: Vec<HeadState> = (0..nw * group).map(|_| HeadState::empty()).collect();
        unsafe {
            for wi in 0..nw {
                compute_block_avx2(&c, wi, &mut a[wi * group..(wi + 1) * group]);
                compute_block_scalar(&c, wi, &mut b[wi * group..(wi + 1) * group]);
            }
        }
        for i in 0..a.len() {
            assert!((a[i].m - b[i].m).abs() < 1e-4, "m at {i}");
            assert!((a[i].l - b[i].l).abs() < 1e-3, "l at {i}");
            for j in 0..D {
                assert!(
                    (a[i].acc[j] - b[i].acc[j]).abs() < 2e-3,
                    "acc at {i}/{j}: {} vs {}",
                    a[i].acc[j],
                    b[i].acc[j]
                );
            }
        }
    }

    #[test]
    fn online_softmax_matches_naive_with_chunk_merge() {
        let h_q = 6usize;
        let h_kv = 2usize;
        let s = 2300usize; // > 2 * BLOCK -> exercises the merge path
        let group = h_q / h_kv;
        let mut seed = 99u64;
        let mut q = vec![0.0f32; h_q * D];
        let mut kd = vec![0u8; h_kv * s * PACKED];
        let mut ks = vec![0.0f32; h_kv * s];
        let mut vd = vec![0u8; h_kv * s * PACKED];
        let mut vs = vec![0.0f32; h_kv * s];
        for v in q.iter_mut() {
            *v = rng(&mut seed) * 0.5;
        }
        let mut k_deq = vec![0.0f32; h_kv * s * D];
        let mut v_deq = vec![0.0f32; h_kv * s * D];
        for kv_h in 0..h_kv {
            for t in 0..s {
                let idx = kv_h * s + t;
                let mut k = [0.0f32; D];
                let mut v = [0.0f32; D];
                for j in 0..D {
                    k[j] = rng(&mut seed) * 2.0;
                    v[j] = rng(&mut seed);
                }
                let (pk, sk) = quantize(&k);
                let (pv, sv) = quantize(&v);
                kd[idx * PACKED..idx * PACKED + PACKED].copy_from_slice(&pk);
                vd[idx * PACKED..idx * PACKED + PACKED].copy_from_slice(&pv);
                ks[idx] = sk;
                vs[idx] = sv;
                for j in 0..PACKED {
                    k_deq[idx * D + j] = ((pk[j] & 15) as i32 - 7) as f32 * sk;
                    k_deq[idx * D + PACKED + j] = ((pk[j] >> 4) as i32 - 7) as f32 * sk;
                    v_deq[idx * D + j] = ((pv[j] & 15) as i32 - 7) as f32 * sv;
                    v_deq[idx * D + PACKED + j] = ((pv[j] >> 4) as i32 - 7) as f32 * sv;
                }
            }
        }
        let mut out_o = vec![0.0f32; h_q * D];
        let mut out_m = vec![0.0f32; h_q];
        let mut out_l = vec![0.0f32; h_q];
        unsafe {
            apu_int4_attn_decode_d128(
                q.as_ptr(),
                kd.as_ptr(),
                ks.as_ptr(),
                vd.as_ptr(),
                vs.as_ptr(),
                h_q as c_int,
                h_kv as c_int,
                s as c_int,
                1.0 / (D as f32).sqrt(),
                out_o.as_mut_ptr(),
                out_m.as_mut_ptr(),
                out_l.as_mut_ptr(),
            );
        }
        for h in 0..h_q {
            let kv_h = h / group;
            let mut scores = vec![0.0f32; s];
            for t in 0..s {
                let mut dot = 0.0f32;
                for j in 0..D {
                    dot += q[h * D + j] * k_deq[(kv_h * s + t) * D + j];
                }
                scores[t] = dot / (D as f32).sqrt();
            }
            let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            let mut exps = vec![0.0f32; s];
            for t in 0..s {
                exps[t] = (scores[t] - mx).exp();
                sum += exps[t];
            }
            for j in 0..D {
                let mut acc = 0.0f32;
                for t in 0..s {
                    acc += exps[t] * v_deq[(kv_h * s + t) * D + j];
                }
                let expected = acc / sum;
                assert!(
                    (out_o[h * D + j] - expected).abs() < 2e-4,
                    "head {h} dim {j}: {} vs {}",
                    out_o[h * D + j],
                    expected
                );
            }
            assert!((out_m[h] - mx).abs() < 1e-4);
            // l is O(S) ~ 1e3 here; the fast-exp approximation contributes a
            // ~1e-6 relative bias, so use a relative tolerance.
            assert!(
                (out_l[h] - sum).abs() / sum < 1e-5,
                "out_l {} vs sum {}",
                out_l[h],
                sum
            );
        }
    }

    #[test]
    fn repeated_calls_reuse_partials_buffer() {
        // Same input must give the same result before/after a longer call that
        // grows the thread_local buffer (detects stale state / missing reset).
        let h_q = 4usize;
        let h_kv = 2usize;
        let mut seed = 7u64;

        fn make_data(h_q: usize, h_kv: usize, s: usize, seed: &mut u64)
            -> (Vec<f32>, Vec<u8>, Vec<f32>, Vec<u8>, Vec<f32>) {
            let mut q = vec![0.0f32; h_q * D];
            for v in q.iter_mut() {
                *v = rng(seed) * 0.5;
            }
            let mut kd = vec![0u8; h_kv * s * PACKED];
            let mut ks = vec![0.0f32; h_kv * s];
            let mut vd = vec![0u8; h_kv * s * PACKED];
            let mut vs = vec![0.0f32; h_kv * s];
            for i in 0..kd.len() {
                kd[i] = (rng(seed).abs() * 15.0) as u8;
                vd[i] = (rng(seed).abs() * 15.0) as u8;
            }
            for v in ks.iter_mut().chain(vs.iter_mut()) {
                *v = rng(seed).abs() * 0.1 + 0.01;
            }
            (q, kd, ks, vd, vs)
        }

        fn decode(h_q: usize, h_kv: usize, s: usize,
                  d: &(Vec<f32>, Vec<u8>, Vec<f32>, Vec<u8>, Vec<f32>)) -> Vec<f32> {
            let (q, kd, ks, vd, vs) = d;
            let mut o = vec![0.0f32; h_q * D];
            let mut om = vec![0.0f32; h_q];
            let mut ol = vec![0.0f32; h_q];
            unsafe {
                apu_int4_attn_decode_d128(
                    q.as_ptr(), kd.as_ptr(), ks.as_ptr(), vd.as_ptr(), vs.as_ptr(),
                    h_q as c_int, h_kv as c_int, s as c_int, 1.0 / (D as f32).sqrt(),
                    o.as_mut_ptr(), om.as_mut_ptr(), ol.as_mut_ptr(),
                );
            }
            assert!(o.iter().all(|v| v.is_finite()), "non-finite output");
            assert!(ol.iter().all(|v| *v > 0.0), "empty l");
            o
        }

        let s1 = BLOCK + 10;
        let s2 = 2 * BLOCK + 10;
        let d1 = make_data(h_q, h_kv, s1, &mut seed);
        let d2 = make_data(h_q, h_kv, s2, &mut seed);
        let first = decode(h_q, h_kv, s1, &d1);
        let _ = decode(h_q, h_kv, s2, &d2); // grows + writes a bigger buffer
        let again = decode(h_q, h_kv, s1, &d1);
        for i in 0..first.len() {
            assert!(
                (first[i] - again[i]).abs() < 1e-6,
                "stale partials leaked at {i}: {} vs {}",
                first[i],
                again[i]
            );
        }
    }

    #[test]
    fn rejects_invalid_dimensions() {
        let q = [0.0f32; D];
        let kd = [0u8; PACKED];
        let sc = [0.0f32; 1];
        let mut o = [0.0f32; D];
        let mut om = [0.0f32; 1];
        let mut ol = [0.0f32; 1];
        unsafe {
            apu_int4_attn_decode_d128(
                q.as_ptr(), kd.as_ptr(), sc.as_ptr(), kd.as_ptr(), sc.as_ptr(),
                -1, 1, 8, 0.1, o.as_mut_ptr(), om.as_mut_ptr(), ol.as_mut_ptr(),
            );
            apu_int4_attn_decode_d128(
                q.as_ptr(), kd.as_ptr(), sc.as_ptr(), kd.as_ptr(), sc.as_ptr(),
                1, 0, 8, 0.1, o.as_mut_ptr(), om.as_mut_ptr(), ol.as_mut_ptr(),
            );
            apu_int4_attn_decode_d128(
                q.as_ptr(), kd.as_ptr(), sc.as_ptr(), kd.as_ptr(), sc.as_ptr(),
                1, 1, -8, 0.1, o.as_mut_ptr(), om.as_mut_ptr(), ol.as_mut_ptr(),
            );
            apu_int4_attn_decode_d128(
                q.as_ptr(), kd.as_ptr(), sc.as_ptr(), kd.as_ptr(), sc.as_ptr(),
                33, 1, 0, 0.1, o.as_mut_ptr(), om.as_mut_ptr(), ol.as_mut_ptr(),
            ); // group > MAX_GROUP
            apu_int4_attn_decode_d128(
                q.as_ptr(), kd.as_ptr(), sc.as_ptr(), kd.as_ptr(), sc.as_ptr(),
                1, 1, 0, 0.1, o.as_mut_ptr(), om.as_mut_ptr(), ol.as_mut_ptr(),
            );
        }
        assert_eq!(om[0], EMPTY_M);
        assert_eq!(ol[0], 0.0);
        assert!(o.iter().all(|v| *v == 0.0));
    }

    static CONFIG_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn block_size_overrides_and_auto_scaling() {
        let _guard = CONFIG_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        apu_set_block_size(0);
        apu_set_num_threads(0);
        std::env::remove_var("APU_BLOCK_SIZE");

        #[cfg(target_arch = "x86_64")]
        assert!(apu_l2_cache_kb() > 0, "expected positive L2 cache KB on x86_64");
        #[cfg(not(target_arch = "x86_64"))]
        assert!(apu_l2_cache_kb() >= 0);

        std::env::set_var("APU_BLOCK_SIZE", "2048");
        assert_eq!(apu_block_size(), 2048);
        assert_eq!(apu_effective_block_size(4096, 4, 32), 2048);

        apu_set_block_size(512);
        assert_eq!(apu_block_size(), 512);
        assert_eq!(apu_effective_block_size(4096, 4, 32), 512);

        apu_set_block_size(0);
        assert_eq!(apu_block_size(), 2048);

        std::env::set_var("APU_BLOCK_SIZE", "auto");
        assert_eq!(apu_effective_block_size(4096, 4, 32), 256);
        assert_eq!(
            apu_effective_block_size(131072, 4, 8) as usize,
            l2_target_block()
        );

        apu_set_block_size(0);
        apu_set_num_threads(0);
        std::env::remove_var("APU_BLOCK_SIZE");
    }

    #[test]
    fn block_sizes_produce_consistent_outputs() {
        let _guard = CONFIG_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        apu_set_block_size(0);
        apu_set_num_threads(0);
        std::env::remove_var("APU_BLOCK_SIZE");

        let h_q = 8usize;
        let h_kv = 2usize;
        let s = 5000usize;
        let mut seed = 0x123456u64;
        let mut q = vec![0.0f32; h_q * D];
        let mut kd = vec![0u8; h_kv * s * PACKED];
        let mut ks = vec![0.0f32; h_kv * s];
        let mut vd = vec![0u8; h_kv * s * PACKED];
        let mut vs = vec![0.0f32; h_kv * s];
        for v in q.iter_mut() {
            *v = rng(&mut seed) * 0.5;
        }
        for i in 0..kd.len() {
            kd[i] = ((rng(&mut seed).abs() * 14.0) as u8).min(14)
                | ((((rng(&mut seed).abs() * 14.0) as u8).min(14)) << 4);
            vd[i] = ((rng(&mut seed).abs() * 14.0) as u8).min(14)
                | ((((rng(&mut seed).abs() * 14.0) as u8).min(14)) << 4);
        }
        for v in ks.iter_mut().chain(vs.iter_mut()) {
            *v = rng(&mut seed).abs() * 0.1 + 0.01;
        }

        let run = |blk: c_int| -> (Vec<f32>, Vec<f32>, Vec<f32>) {
            apu_set_block_size(blk);
            let mut o = vec![0.0f32; h_q * D];
            let mut m = vec![0.0f32; h_q];
            let mut l = vec![0.0f32; h_q];
            unsafe {
                apu_int4_attn_decode_d128(
                    q.as_ptr(),
                    kd.as_ptr(),
                    ks.as_ptr(),
                    vd.as_ptr(),
                    vs.as_ptr(),
                    h_q as c_int,
                    h_kv as c_int,
                    s as c_int,
                    1.0 / (D as f32).sqrt(),
                    o.as_mut_ptr(),
                    m.as_mut_ptr(),
                    l.as_mut_ptr(),
                );
            }
            (o, m, l)
        };

        let (ref_o, ref_m, ref_l) = run(-1);
        for blk in [128, 512, 1024, 2048, 4096] {
            let (o, m, l) = run(blk);
            for i in 0..ref_o.len() {
                assert!(
                    (o[i] - ref_o[i]).abs() < 5e-5,
                    "block={blk} out_o[{i}]: {} vs {}",
                    o[i],
                    ref_o[i]
                );
            }
            for h in 0..h_q {
                assert!((m[h] - ref_m[h]).abs() < 1e-5, "block={blk} out_m[{h}]");
                assert!(
                    (l[h] - ref_l[h]).abs() / ref_l[h] < 1e-5,
                    "block={blk} out_l[{h}]"
                );
            }
        }

        apu_set_block_size(0);
    }

    #[test]
    fn strided_decode_matches_packed_decode() {
        let _guard = CONFIG_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        apu_set_block_size(0);
        apu_set_num_threads(0);
        std::env::remove_var("APU_BLOCK_SIZE");

        let h_q = 16usize;
        let h_kv = 2usize;
        let s = 1900usize;
        let cap = 4096usize;
        let mut seed = 0xCAFEBABEu64;
        let mut q = vec![0.0f32; h_q * D];
        for v in q.iter_mut() {
            *v = rng(&mut seed) * 0.5;
        }
        let mut kd_tight = vec![0u8; h_kv * s * PACKED];
        let mut ks_tight = vec![0.0f32; h_kv * s];
        let mut vd_tight = vec![0u8; h_kv * s * PACKED];
        let mut vs_tight = vec![0.0f32; h_kv * s];

        let mut kd_strided = vec![0xEEu8; h_kv * cap * PACKED];
        let mut ks_strided = vec![99.0f32; h_kv * cap];
        let mut vd_strided = vec![0xDDu8; h_kv * cap * PACKED];
        let mut vs_strided = vec![88.0f32; h_kv * cap];

        for kv_h in 0..h_kv {
            for t in 0..s {
                let mut k = [0.0f32; D];
                let mut v = [0.0f32; D];
                for j in 0..D {
                    k[j] = rng(&mut seed);
                    v[j] = rng(&mut seed);
                }
                let (pk, sk) = quantize(&k);
                let (pv, sv) = quantize(&v);
                let idx_t = kv_h * s + t;
                let idx_s = kv_h * cap + t;
                kd_tight[idx_t * PACKED..idx_t * PACKED + PACKED].copy_from_slice(&pk);
                vd_tight[idx_t * PACKED..idx_t * PACKED + PACKED].copy_from_slice(&pv);
                ks_tight[idx_t] = sk;
                vs_tight[idx_t] = sv;

                kd_strided[idx_s * PACKED..idx_s * PACKED + PACKED].copy_from_slice(&pk);
                vd_strided[idx_s * PACKED..idx_s * PACKED + PACKED].copy_from_slice(&pv);
                ks_strided[idx_s] = sk;
                vs_strided[idx_s] = sv;
            }
        }

        let mut o1 = vec![0.0f32; h_q * D];
        let mut m1 = vec![0.0f32; h_q];
        let mut l1 = vec![0.0f32; h_q];
        let mut o2 = vec![0.0f32; h_q * D];
        let mut m2 = vec![0.0f32; h_q];
        let mut l2 = vec![0.0f32; h_q];

        unsafe {
            apu_int4_attn_decode_d128(
                q.as_ptr(),
                kd_tight.as_ptr(),
                ks_tight.as_ptr(),
                vd_tight.as_ptr(),
                vs_tight.as_ptr(),
                h_q as c_int,
                h_kv as c_int,
                s as c_int,
                1.0 / (D as f32).sqrt(),
                o1.as_mut_ptr(),
                m1.as_mut_ptr(),
                l1.as_mut_ptr(),
            );
            apu_int4_attn_decode_d128_strided(
                q.as_ptr(),
                kd_strided.as_ptr(),
                ks_strided.as_ptr(),
                vd_strided.as_ptr(),
                vs_strided.as_ptr(),
                h_q as c_int,
                h_kv as c_int,
                s as c_int,
                cap as c_int,
                1.0 / (D as f32).sqrt(),
                o2.as_mut_ptr(),
                m2.as_mut_ptr(),
                l2.as_mut_ptr(),
            );
        }

        for i in 0..o1.len() {
            assert!((o1[i] - o2[i]).abs() < 1e-7, "o mismatch at {i}: {} vs {}", o1[i], o2[i]);
        }
        for h in 0..h_q {
            assert!((m1[h] - m2[h]).abs() < 1e-7, "m mismatch at {h}");
            assert!((l1[h] - l2[h]).abs() < 1e-7, "l mismatch at {h}");
        }
    }
}
