//! Direct-INT4 Middle Prefill & Pack/Merge CUDA kernels via `cudarc::nvrtc`.
//!
//! Tiered kernel dispatch:
//! - SM80+ (Ampere/Ada/Hopper/Blackwell), `group <= 16`, F32/BF16 Q: Tensor-Core MMA kernel.
//! - SM70+ (Volta/Turing and any GPU when `group > 16` or F16/F32/BF16): universal warp-parallel kernel.
//! - Universal SM70+ GPU INT4 Split-Half KV packing & fused online-softmax merge for BF16/F16/F32.
//! - Automatically returns `Ok(None)` when GPU `< SM70` or `nvrtc` is unavailable.

use crate::backend::{D, PACKED};
use candle_core::cuda_backend::cudarc::driver::{
    result::device::get_attribute, sys, CudaSlice, LaunchConfig, PushKernelArg,
};
use candle_core::cuda_backend::cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use candle_core::cuda_backend::WrapErr;
use candle_core::{DType, Device, Result, Storage, Tensor};
use half::{bf16, f16};
use std::sync::OnceLock;

const MODULE_NAME: &str = "apu_sandwich_prefill_middle";
const KERNEL_NAME: &str = "sandwich_prefill_middle_mma";
const KERNEL_NAME_BF16: &str = "sandwich_prefill_middle_mma_bf16";
const MODULE_NAME_GENERIC: &str = "apu_sandwich_generic";
const KERNEL_NAME_GENERIC: &str = "sandwich_prefill_middle_generic";
const PACK_INT4_BF16_KERNEL_NAME: &str = "pack_int4_split_half_kv_bf16";
const PACK_INT4_F16_KERNEL_NAME: &str = "pack_int4_split_half_kv_f16";
const PACK_INT4_F32_KERNEL_NAME: &str = "pack_int4_split_half_kv_f32";
const MERGE_BF16_KERNEL_NAME: &str = "online_softmax_merge_bf16";
const MERGE_F16_KERNEL_NAME: &str = "online_softmax_merge_f16";
const MERGE_F32_KERNEL_NAME: &str = "online_softmax_merge_f32";
const SHARED_MEM_BYTES: u32 = 16384;

const PREFILL_MIDDLE_CUDA_SRC: &str = r#"
__device__ __forceinline__ unsigned int pack_bf16x2(float lo, float hi) {
    unsigned int r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}

__device__ __forceinline__ unsigned int shared_addr(const void* shared) {
    unsigned long long address;
    asm("cvta.to.shared.u64 %0, %1;" : "=l"(address) : "l"(shared));
    return (unsigned int)address;
}

__device__ __forceinline__ void ldmatrix_x4(unsigned int (&frag)[4], const void* shared) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(frag[0]), "=r"(frag[1]), "=r"(frag[2]), "=r"(frag[3])
                 : "r"(shared_addr(shared)));
}

__device__ __forceinline__ void ldmatrix_x4_trans(unsigned int (&frag)[4], const void* shared) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(frag[0]), "=r"(frag[1]), "=r"(frag[2]), "=r"(frag[3])
                 : "r"(shared_addr(shared)));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float (&acc)[4], const unsigned int (&a)[4], const unsigned int (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ float ex2_approx(float x) {
    float r;
    asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ unsigned int swizzled16(int row, int chunk) {
    return (unsigned int)(row * 16 + (chunk ^ (row & 7))) * 16u;
}

__device__ __forceinline__ void unpack_int4_pair_to_swizzled_bf16(
    unsigned char* tile,
    int kr,
    int c,
    unsigned int w0,
    unsigned int w1,
    float scale_val) {
    auto nib = [&](unsigned int word, unsigned int shift) -> float {
        return static_cast<float>(static_cast<int>((word >> shift) & 0x0Fu) - 7) * scale_val;
    };
    const uint4 lo_packed = make_uint4(
        pack_bf16x2(nib(w0, 0u), nib(w0, 8u)),
        pack_bf16x2(nib(w0, 16u), nib(w0, 24u)),
        pack_bf16x2(nib(w1, 0u), nib(w1, 8u)),
        pack_bf16x2(nib(w1, 16u), nib(w1, 24u)));
    const uint4 hi_packed = make_uint4(
        pack_bf16x2(nib(w0, 4u), nib(w0, 12u)),
        pack_bf16x2(nib(w0, 20u), nib(w0, 28u)),
        pack_bf16x2(nib(w1, 4u), nib(w1, 12u)),
        pack_bf16x2(nib(w1, 20u), nib(w1, 28u)));
    *reinterpret_cast<uint4*>(tile + swizzled16(kr, c)) = lo_packed;
    *reinterpret_cast<uint4*>(tile + swizzled16(kr, c + 8)) = hi_packed;
}

extern "C" __global__ void __launch_bounds__(128)
sandwich_prefill_middle_mma_core(
    const void* __restrict__ q_ptr,
    bool q_is_bf16,
    const unsigned char* __restrict__ k_data_bytes,
    const unsigned char* __restrict__ v_data_bytes,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    float* __restrict__ out_o,
    float* __restrict__ out_m,
    float* __restrict__ out_l,
    unsigned int q_len,
    unsigned int mid_len,
    unsigned int kv_stride,
    unsigned int group,
    float attn_scale) {
    constexpr int WARPS = 4;
    constexpr int THREADS = 128;
    constexpr int BM = 64;
    constexpr int KEYS = 32;
    constexpr int CHUNKS = 16;
    constexpr int OUT = 16;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2 = 0.6931471805599453f;
    constexpr float EMPTY_M = -1e30f;

    const int kv = static_cast<int>(blockIdx.x);
    const unsigned long long q_base_idx = static_cast<unsigned long long>(blockIdx.y) * BM;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid / 32;
    const int lane = tid % 32;

    const unsigned long long total_queries =
        static_cast<unsigned long long>(q_len) * static_cast<unsigned long long>(group);
    if (q_base_idx >= total_queries) return;

    if (mid_len == 0u) {
        const int col = lane * 4;
        for (int r = warp; r < BM; r += WARPS) {
            const unsigned long long q_idx = q_base_idx + static_cast<unsigned long long>(r);
            if (q_idx >= total_queries) continue;
            const unsigned long long row = q_idx / static_cast<unsigned long long>(group);
            const int qh = kv * static_cast<int>(group) + static_cast<int>(q_idx % static_cast<unsigned long long>(group));
            const unsigned long long out_base =
                (static_cast<unsigned long long>(qh) * q_len + row) * 128ull + static_cast<unsigned long long>(col);
            out_o[out_base + 0] = 0.0f;
            out_o[out_base + 1] = 0.0f;
            out_o[out_base + 2] = 0.0f;
            out_o[out_base + 3] = 0.0f;
            if (lane == 0) {
                const unsigned long long st = static_cast<unsigned long long>(qh) * q_len + row;
                out_m[st] = EMPTY_M;
                out_l[st] = 0.0f;
            }
        }
        return;
    }

    extern __shared__ uint4 sh_mem_vec[];
    unsigned char* q_tile = reinterpret_cast<unsigned char*>(sh_mem_vec);

    const float* q_f32 = reinterpret_cast<const float*>(q_ptr);
    const unsigned short* q_bf16 = reinterpret_cast<const unsigned short*>(q_ptr);
    for (int idx = tid; idx < BM * CHUNKS; idx += THREADS) {
        const int m_row = idx >> 4;
        const int chunk = idx & 15;
        const unsigned long long q_idx = q_base_idx + static_cast<unsigned long long>(m_row);
        uint4 packed = make_uint4(0u, 0u, 0u, 0u);
        if (q_idx < total_queries) {
            const unsigned long long row = q_idx / static_cast<unsigned long long>(group);
            const int qh = kv * static_cast<int>(group) + static_cast<int>(q_idx % static_cast<unsigned long long>(group));
            const unsigned long long base =
                (static_cast<unsigned long long>(qh) * q_len + row) * 128ull + static_cast<unsigned long long>(chunk * 8);
            if (q_is_bf16) {
                packed = *reinterpret_cast<const uint4*>(q_bf16 + base);
            } else {
                const float4 a = *reinterpret_cast<const float4*>(q_f32 + base);
                const float4 b = *reinterpret_cast<const float4*>(q_f32 + base + 4);
                packed = make_uint4(
                    pack_bf16x2(a.x, a.y),
                    pack_bf16x2(a.z, a.w),
                    pack_bf16x2(b.x, b.y),
                    pack_bf16x2(b.z, b.w));
            }
        }
        *reinterpret_cast<uint4*>(q_tile + swizzled16(m_row, chunk)) = packed;
    }
    __syncthreads();

    unsigned int qa[8][4];
#pragma unroll
    for (int step = 0; step < 8; ++step) {
        const int r = warp * 16 + (lane % 8) + 8 * ((lane / 8) % 2);
        ldmatrix_x4(qa[step], q_tile + swizzled16(r, 2 * step + lane / 16));
    }
    __syncthreads();

    unsigned char* k_tile = q_tile;
    unsigned char* v_tile = q_tile + KEYS * CHUNKS * 16;

    const unsigned long long kv_head_tok_off =
        static_cast<unsigned long long>(kv) * static_cast<unsigned long long>(kv_stride);
    const unsigned int* mid_k_data =
        reinterpret_cast<const unsigned int*>(k_data_bytes) + kv_head_tok_off * 16ull;
    const unsigned int* mid_v_data =
        reinterpret_cast<const unsigned int*>(v_data_bytes) + kv_head_tok_off * 16ull;
    const float* mid_k_scale = k_scale + kv_head_tok_off;
    const float* mid_v_scale = v_scale + kv_head_tok_off;

    const int g_lane = lane / 4;
    const int t_lane = lane % 4;
    const float query_scale = attn_scale * LOG2E;
    const float NEG_INF = -__int_as_float(0x7f800000);

    float o[OUT][4];
#pragma unroll
    for (int n = 0; n < OUT; ++n) {
        o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
    }
    float maximum[2] = {NEG_INF, NEG_INF};
    float denominator[2] = {0.0f, 0.0f};

    for (unsigned int t_base = 0u; t_base < mid_len; t_base += static_cast<unsigned int>(KEYS)) {
#pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            const int item = tid + iter * THREADS;
            const int kr = item >> 3;
            const int c = item & 7;
            const unsigned int t = t_base + static_cast<unsigned int>(kr);
            if (t < mid_len) {
                const unsigned long long woff = static_cast<unsigned long long>(t) * 16ull + static_cast<unsigned long long>(2 * c);
                unpack_int4_pair_to_swizzled_bf16(
                    k_tile, kr, c, mid_k_data[woff], mid_k_data[woff + 1], mid_k_scale[t]);
                unpack_int4_pair_to_swizzled_bf16(
                    v_tile, kr, c, mid_v_data[woff], mid_v_data[woff + 1], mid_v_scale[t]);
            } else {
                const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(k_tile + swizzled16(kr, c)) = zero;
                *reinterpret_cast<uint4*>(k_tile + swizzled16(kr, c + 8)) = zero;
                *reinterpret_cast<uint4*>(v_tile + swizzled16(kr, c)) = zero;
                *reinterpret_cast<uint4*>(v_tile + swizzled16(kr, c + 8)) = zero;
            }
        }
        __syncthreads();

        float s[KEYS / 8][4];
#pragma unroll
        for (int n = 0; n < KEYS / 8; ++n) {
            s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
        }
#pragma unroll
        for (int step = 0; step < 8; ++step) {
#pragma unroll
            for (int n = 0; n < KEYS / 8; n += 2) {
                unsigned int b4[4];
                const int kr = 8 * (n + lane / 16) + (lane % 8);
                const int kc = 2 * step + (lane / 8) % 2;
                ldmatrix_x4(b4, k_tile + swizzled16(kr, kc));
                const unsigned int b0[2] = {b4[0], b4[1]};
                const unsigned int b1[2] = {b4[2], b4[3]};
                mma_m16n8k16_bf16(s[n], qa[step], b0);
                mma_m16n8k16_bf16(s[n + 1], qa[step], b1);
            }
        }

        const bool full = (t_base + static_cast<unsigned int>(KEYS) <= mid_len);
#pragma unroll
        for (int n = 0; n < KEYS / 8; ++n) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                s[n][e] *= query_scale;
                if (!full) {
                    const unsigned int key_t = t_base + static_cast<unsigned int>(8 * n + 2 * t_lane + (e & 1));
                    if (key_t >= mid_len) {
                        s[n][e] = NEG_INF;
                    }
                }
            }
        }

        float carry[2];
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            float row_max = maximum[half];
#pragma unroll
            for (int n = 0; n < KEYS / 8; ++n) {
                row_max = fmaxf(row_max, fmaxf(s[n][2 * half], s[n][2 * half + 1]));
            }
            row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffffu, row_max, 1));
            row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffffu, row_max, 2));
            const float base = (row_max == NEG_INF) ? 0.0f : row_max;
            carry[half] = (maximum[half] == NEG_INF) ? 0.0f : ex2_approx(maximum[half] - base);
            maximum[half] = row_max;
            float sum = 0.0f;
#pragma unroll
            for (int n = 0; n < KEYS / 8; ++n) {
                s[n][2 * half] = (s[n][2 * half] == NEG_INF) ? 0.0f : ex2_approx(s[n][2 * half] - base);
                s[n][2 * half + 1] = (s[n][2 * half + 1] == NEG_INF) ? 0.0f : ex2_approx(s[n][2 * half + 1] - base);
                sum += s[n][2 * half] + s[n][2 * half + 1];
            }
            denominator[half] = __fmaf_rn(denominator[half], carry[half], sum);
        }

#pragma unroll
        for (int n = 0; n < OUT; ++n) {
            o[n][0] *= carry[0];
            o[n][1] *= carry[0];
            o[n][2] *= carry[1];
            o[n][3] *= carry[1];
        }

#pragma unroll
        for (int step = 0; step < KEYS / 16; ++step) {
            const unsigned int p[4] = {
                pack_bf16x2(s[2 * step][0], s[2 * step][1]),
                pack_bf16x2(s[2 * step][2], s[2 * step][3]),
                pack_bf16x2(s[2 * step + 1][0], s[2 * step + 1][1]),
                pack_bf16x2(s[2 * step + 1][2], s[2 * step + 1][3]),
            };
#pragma unroll
            for (int n = 0; n < OUT; n += 2) {
                unsigned int b4[4];
                const int vr = 16 * step + (lane % 8) + 8 * ((lane / 8) % 2);
                const int vc = n + lane / 16;
                ldmatrix_x4_trans(b4, v_tile + swizzled16(vr, vc));
                const unsigned int b0[2] = {b4[0], b4[1]};
                const unsigned int b1[2] = {b4[2], b4[3]};
                mma_m16n8k16_bf16(o[n], p, b0);
                mma_m16n8k16_bf16(o[n + 1], p, b1);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int half = 0; half < 2; ++half) {
        float l = denominator[half];
        l += __shfl_xor_sync(0xffffffffu, l, 1);
        l += __shfl_xor_sync(0xffffffffu, l, 2);
        denominator[half] = l;
    }

#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const unsigned long long q_idx = q_base_idx + static_cast<unsigned long long>(warp * 16 + g_lane + 8 * half);
        if (q_idx >= total_queries) continue;
        const unsigned long long row = q_idx / static_cast<unsigned long long>(group);
        const int qh = kv * static_cast<int>(group) + static_cast<int>(q_idx % static_cast<unsigned long long>(group));
        const unsigned long long out_row_base = (static_cast<unsigned long long>(qh) * q_len + row) * 128ull;
        const float inv_l = (denominator[half] > 0.0f) ? (1.0f / denominator[half]) : 0.0f;
#pragma unroll
        for (int n = 0; n < OUT; ++n) {
            const int col0 = 8 * n + 2 * t_lane;
            out_o[out_row_base + static_cast<unsigned long long>(col0 + 0)] = o[n][2 * half + 0] * inv_l;
            out_o[out_row_base + static_cast<unsigned long long>(col0 + 1)] = o[n][2 * half + 1] * inv_l;
        }
        if (t_lane == 0) {
            const unsigned long long st = static_cast<unsigned long long>(qh) * q_len + row;
            out_m[st] = (denominator[half] > 0.0f) ? (maximum[half] * LN2) : EMPTY_M;
            out_l[st] = denominator[half];
        }
    }
}

extern "C" __global__ void __launch_bounds__(128)
sandwich_prefill_middle_mma(
    const float* __restrict__ q_f32,
    const unsigned char* __restrict__ k_data_bytes,
    const unsigned char* __restrict__ v_data_bytes,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    float* __restrict__ out_o,
    float* __restrict__ out_m,
    float* __restrict__ out_l,
    unsigned int q_len,
    unsigned int mid_len,
    unsigned int kv_stride,
    unsigned int group,
    float attn_scale) {
    sandwich_prefill_middle_mma_core(
        q_f32, false, k_data_bytes, v_data_bytes, k_scale, v_scale,
        out_o, out_m, out_l, q_len, mid_len, kv_stride, group, attn_scale);
}

extern "C" __global__ void __launch_bounds__(128)
sandwich_prefill_middle_mma_bf16(
    const unsigned short* __restrict__ q_bf16,
    const unsigned char* __restrict__ k_data_bytes,
    const unsigned char* __restrict__ v_data_bytes,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    float* __restrict__ out_o,
    float* __restrict__ out_m,
    float* __restrict__ out_l,
    unsigned int q_len,
    unsigned int mid_len,
    unsigned int kv_stride,
    unsigned int group,
    float attn_scale) {
    sandwich_prefill_middle_mma_core(
        q_bf16, true, k_data_bytes, v_data_bytes, k_scale, v_scale,
        out_o, out_m, out_l, q_len, mid_len, kv_stride, group, attn_scale);
}
"#;

const GENERIC_MIDDLE_CUDA_SRC: &str = r#"
__device__ __forceinline__ float gen_bf16_to_f32(unsigned short b) {
    return __uint_as_float(static_cast<unsigned int>(b) << 16);
}

__device__ __forceinline__ unsigned short gen_f32_to_bf16_rn(float f) {
    unsigned int u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<unsigned short>((u >> 16) | 0x0040u);
    }
    unsigned int bias = 0x00007FFFu + ((u >> 16) & 1u);
    return static_cast<unsigned short>((u + bias) >> 16);
}

__device__ __forceinline__ float gen_f16_to_f32(unsigned short h) {
    float r;
    asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h));
    return r;
}

__device__ __forceinline__ unsigned short gen_f32_to_f16_rn(float f) {
    unsigned short r;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(r) : "f"(f));
    return r;
}

__device__ __forceinline__ void pack_int4_pair_common(
    float v0,
    float v1,
    bool bad,
    unsigned char* __restrict__ dst_pack,
    float* __restrict__ dst_scale,
    unsigned int kv,
    unsigned int t,
    unsigned int dst_offset,
    unsigned int dst_stride,
    int j) {
    float m = bad ? 0.0f : fmaxf(fabsf(v0), fabsf(v1));
    const unsigned int bad_mask = __ballot_sync(0xffffffffu, bad);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
    }

    __shared__ float smax[2];
    __shared__ unsigned int sbad[2];
    const int warp = j >> 5;
    const int lane = j & 31;
    if (lane == 0) {
        smax[warp] = m;
        sbad[warp] = bad_mask;
    }
    __syncthreads();

    const bool any_bad = ((sbad[0] | sbad[1]) != 0u);
    const float maxv = any_bad ? 0.0f : fmaxf(smax[0], smax[1]);
    const float scale = maxv / 7.0f;
    const unsigned long long dst_idx =
        static_cast<unsigned long long>(kv) * dst_stride + (dst_offset + t);

    if (maxv > 0.0f) {
        const float inv = 1.0f / scale;
        const int q0 = __float2int_rn(fminf(fmaxf(v0 * inv, -7.0f), 7.0f)) + 7;
        const int q1 = __float2int_rn(fminf(fmaxf(v1 * inv, -7.0f), 7.0f)) + 7;
        dst_pack[dst_idx * 64ull + static_cast<unsigned int>(j)] =
            static_cast<unsigned char>((q0 & 0x0f) | ((q1 & 0x0f) << 4));
    } else {
        dst_pack[dst_idx * 64ull + static_cast<unsigned int>(j)] = 0x77u;
    }
    if (j == 0) {
        dst_scale[dst_idx] = (maxv > 0.0f) ? scale : 0.0f;
    }
}

extern "C" __global__ void __launch_bounds__(64)
pack_int4_split_half_kv_bf16(
    const unsigned short* __restrict__ k_bf16,
    const unsigned short* __restrict__ v_bf16,
    unsigned char* __restrict__ k_pack,
    unsigned char* __restrict__ v_pack,
    float* __restrict__ k_scale,
    float* __restrict__ v_scale,
    unsigned int n_mid,
    unsigned int dst_offset,
    unsigned int dst_stride) {
    const unsigned int t = blockIdx.x;
    const unsigned int kv = blockIdx.y;
    const unsigned int z = blockIdx.z;
    const int j = static_cast<int>(threadIdx.x);

    const unsigned short* src = (z == 0u) ? k_bf16 : v_bf16;
    unsigned char* dst_pack = (z == 0u) ? k_pack : v_pack;
    float* dst_scale = (z == 0u) ? k_scale : v_scale;

    const unsigned long long row =
        (static_cast<unsigned long long>(kv) * n_mid + t) * 128ull;
    const unsigned short b0 = src[row + static_cast<unsigned int>(j)];
    const unsigned short b1 = src[row + static_cast<unsigned int>(j + 64)];
    const bool bad = ((b0 & 0x7F80u) == 0x7F80u) || ((b1 & 0x7F80u) == 0x7F80u);
    pack_int4_pair_common(
        gen_bf16_to_f32(b0),
        gen_bf16_to_f32(b1),
        bad,
        dst_pack,
        dst_scale,
        kv,
        t,
        dst_offset,
        dst_stride,
        j);
}

extern "C" __global__ void __launch_bounds__(64)
pack_int4_split_half_kv_f16(
    const unsigned short* __restrict__ k_f16,
    const unsigned short* __restrict__ v_f16,
    unsigned char* __restrict__ k_pack,
    unsigned char* __restrict__ v_pack,
    float* __restrict__ k_scale,
    float* __restrict__ v_scale,
    unsigned int n_mid,
    unsigned int dst_offset,
    unsigned int dst_stride) {
    const unsigned int t = blockIdx.x;
    const unsigned int kv = blockIdx.y;
    const unsigned int z = blockIdx.z;
    const int j = static_cast<int>(threadIdx.x);

    const unsigned short* src = (z == 0u) ? k_f16 : v_f16;
    unsigned char* dst_pack = (z == 0u) ? k_pack : v_pack;
    float* dst_scale = (z == 0u) ? k_scale : v_scale;

    const unsigned long long row =
        (static_cast<unsigned long long>(kv) * n_mid + t) * 128ull;
    const unsigned short h0 = src[row + static_cast<unsigned int>(j)];
    const unsigned short h1 = src[row + static_cast<unsigned int>(j + 64)];
    const bool bad = ((h0 & 0x7C00u) == 0x7C00u) || ((h1 & 0x7C00u) == 0x7C00u);
    pack_int4_pair_common(
        gen_f16_to_f32(h0),
        gen_f16_to_f32(h1),
        bad,
        dst_pack,
        dst_scale,
        kv,
        t,
        dst_offset,
        dst_stride,
        j);
}

extern "C" __global__ void __launch_bounds__(64)
pack_int4_split_half_kv_f32(
    const float* __restrict__ k_f32,
    const float* __restrict__ v_f32,
    unsigned char* __restrict__ k_pack,
    unsigned char* __restrict__ v_pack,
    float* __restrict__ k_scale,
    float* __restrict__ v_scale,
    unsigned int n_mid,
    unsigned int dst_offset,
    unsigned int dst_stride) {
    const unsigned int t = blockIdx.x;
    const unsigned int kv = blockIdx.y;
    const unsigned int z = blockIdx.z;
    const int j = static_cast<int>(threadIdx.x);

    const float* src = (z == 0u) ? k_f32 : v_f32;
    unsigned char* dst_pack = (z == 0u) ? k_pack : v_pack;
    float* dst_scale = (z == 0u) ? k_scale : v_scale;

    const unsigned long long row =
        (static_cast<unsigned long long>(kv) * n_mid + t) * 128ull;
    const float v0 = src[row + static_cast<unsigned int>(j)];
    const float v1 = src[row + static_cast<unsigned int>(j + 64)];
    const bool bad =
        ((__float_as_uint(v0) & 0x7F800000u) == 0x7F800000u) ||
        ((__float_as_uint(v1) & 0x7F800000u) == 0x7F800000u);
    pack_int4_pair_common(
        v0,
        v1,
        bad,
        dst_pack,
        dst_scale,
        kv,
        t,
        dst_offset,
        dst_stride,
        j);
}

extern "C" __global__ void __launch_bounds__(64)
online_softmax_merge_bf16(
    const float* __restrict__ o1,
    const float* __restrict__ m1,
    const float* __restrict__ l1,
    const float* __restrict__ o2,
    const float* __restrict__ m2,
    const float* __restrict__ l2,
    unsigned short* __restrict__ out_bf16,
    unsigned int n_rows) {
    const unsigned int row = blockIdx.x;
    if (row >= n_rows) return;
    const int j = static_cast<int>(threadIdx.x);

    const float a_m = m1[row];
    const float b_m = m2[row];
    const float m = fmaxf(a_m, b_m);
    const float w1 = l1[row] * expf(a_m - m);
    const float w2 = l2[row] * expf(b_m - m);
    const float l = w1 + w2;
    const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;

    const unsigned long long base =
        static_cast<unsigned long long>(row) * 128ull + static_cast<unsigned long long>(2 * j);
    const float v0 = (o1[base] * w1 + o2[base] * w2) * inv;
    const float v1 = (o1[base + 1] * w1 + o2[base + 1] * w2) * inv;
    out_bf16[base] = gen_f32_to_bf16_rn(v0);
    out_bf16[base + 1] = gen_f32_to_bf16_rn(v1);
}

extern "C" __global__ void __launch_bounds__(64)
online_softmax_merge_f16(
    const float* __restrict__ o1,
    const float* __restrict__ m1,
    const float* __restrict__ l1,
    const float* __restrict__ o2,
    const float* __restrict__ m2,
    const float* __restrict__ l2,
    unsigned short* __restrict__ out_f16,
    unsigned int n_rows) {
    const unsigned int row = blockIdx.x;
    if (row >= n_rows) return;
    const int j = static_cast<int>(threadIdx.x);

    const float a_m = m1[row];
    const float b_m = m2[row];
    const float m = fmaxf(a_m, b_m);
    const float w1 = l1[row] * expf(a_m - m);
    const float w2 = l2[row] * expf(b_m - m);
    const float l = w1 + w2;
    const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;

    const unsigned long long base =
        static_cast<unsigned long long>(row) * 128ull + static_cast<unsigned long long>(2 * j);
    const float v0 = (o1[base] * w1 + o2[base] * w2) * inv;
    const float v1 = (o1[base + 1] * w1 + o2[base + 1] * w2) * inv;
    out_f16[base] = gen_f32_to_f16_rn(v0);
    out_f16[base + 1] = gen_f32_to_f16_rn(v1);
}

extern "C" __global__ void __launch_bounds__(64)
online_softmax_merge_f32(
    const float* __restrict__ o1,
    const float* __restrict__ m1,
    const float* __restrict__ l1,
    const float* __restrict__ o2,
    const float* __restrict__ m2,
    const float* __restrict__ l2,
    float* __restrict__ out_f32,
    unsigned int n_rows) {
    const unsigned int row = blockIdx.x;
    if (row >= n_rows) return;
    const int j = static_cast<int>(threadIdx.x);

    const float a_m = m1[row];
    const float b_m = m2[row];
    const float m = fmaxf(a_m, b_m);
    const float w1 = l1[row] * expf(a_m - m);
    const float w2 = l2[row] * expf(b_m - m);
    const float l = w1 + w2;
    const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;

    const unsigned long long base =
        static_cast<unsigned long long>(row) * 128ull + static_cast<unsigned long long>(2 * j);
    out_f32[base] = (o1[base] * w1 + o2[base] * w2) * inv;
    out_f32[base + 1] = (o1[base + 1] * w1 + o2[base + 1] * w2) * inv;
}

extern "C" __global__ void __launch_bounds__(256)
sandwich_prefill_middle_generic(
    const void* __restrict__ q_ptr,
    unsigned int q_dtype_code,
    const unsigned char* __restrict__ k_data_bytes,
    const unsigned char* __restrict__ v_data_bytes,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    float* __restrict__ out_o,
    float* __restrict__ out_m,
    float* __restrict__ out_l,
    unsigned int q_len,
    unsigned int mid_len,
    unsigned int kv_stride,
    unsigned int group,
    float attn_scale) {
    constexpr int THREADS = 256;
    constexpr int TILE_K = 32;
    constexpr float EMPTY_M = -1e30f;
    const float NEG_INF = -__int_as_float(0x7f800000);

    const int kv = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const unsigned long long total_queries =
        static_cast<unsigned long long>(q_len) * static_cast<unsigned long long>(group);
    const unsigned long long q_idx =
        static_cast<unsigned long long>(blockIdx.y) * 8ull + static_cast<unsigned long long>(warp);
    const bool valid_q = (q_idx < total_queries);
    const unsigned long long row = valid_q ? (q_idx / static_cast<unsigned long long>(group)) : 0ull;
    const int qh = valid_q
        ? (kv * static_cast<int>(group) + static_cast<int>(q_idx % static_cast<unsigned long long>(group)))
        : 0;
    const unsigned long long out_row_base =
        (static_cast<unsigned long long>(qh) * q_len + row) * 128ull;

    if (mid_len == 0u) {
        if (valid_q) {
            out_o[out_row_base + static_cast<unsigned int>(lane)] = 0.0f;
            out_o[out_row_base + static_cast<unsigned int>(lane + 32)] = 0.0f;
            out_o[out_row_base + static_cast<unsigned int>(lane + 64)] = 0.0f;
            out_o[out_row_base + static_cast<unsigned int>(lane + 96)] = 0.0f;
            if (lane == 0) {
                const unsigned long long st = static_cast<unsigned long long>(qh) * q_len + row;
                out_m[st] = EMPTY_M;
                out_l[st] = 0.0f;
            }
        }
        return;
    }

    float q_lo0 = 0.0f, q_lo1 = 0.0f, q_hi0 = 0.0f, q_hi1 = 0.0f;
    if (valid_q) {
        if (q_dtype_code == 2u) {
            const unsigned short* qb = reinterpret_cast<const unsigned short*>(q_ptr) + out_row_base;
            q_lo0 = gen_bf16_to_f32(qb[lane]);
            q_lo1 = gen_bf16_to_f32(qb[lane + 32]);
            q_hi0 = gen_bf16_to_f32(qb[lane + 64]);
            q_hi1 = gen_bf16_to_f32(qb[lane + 96]);
        } else if (q_dtype_code == 1u) {
            const unsigned short* qh16 = reinterpret_cast<const unsigned short*>(q_ptr) + out_row_base;
            q_lo0 = gen_f16_to_f32(qh16[lane]);
            q_lo1 = gen_f16_to_f32(qh16[lane + 32]);
            q_hi0 = gen_f16_to_f32(qh16[lane + 64]);
            q_hi1 = gen_f16_to_f32(qh16[lane + 96]);
        } else {
            const float* qf = reinterpret_cast<const float*>(q_ptr) + out_row_base;
            q_lo0 = qf[lane];
            q_lo1 = qf[lane + 32];
            q_hi0 = qf[lane + 64];
            q_hi1 = qf[lane + 96];
        }
    }

    __shared__ unsigned int sh_k_u32[TILE_K * 16];
    __shared__ unsigned int sh_v_u32[TILE_K * 16];
    __shared__ float sh_k_scale[TILE_K];
    __shared__ float sh_v_scale[TILE_K];
    const unsigned char* sh_k_pack = reinterpret_cast<const unsigned char*>(sh_k_u32);
    const unsigned char* sh_v_pack = reinterpret_cast<const unsigned char*>(sh_v_u32);

    const unsigned long long kv_head_tok_off =
        static_cast<unsigned long long>(kv) * static_cast<unsigned long long>(kv_stride);
    const unsigned int* mid_k_u32 =
        reinterpret_cast<const unsigned int*>(k_data_bytes) + kv_head_tok_off * 16ull;
    const unsigned int* mid_v_u32 =
        reinterpret_cast<const unsigned int*>(v_data_bytes) + kv_head_tok_off * 16ull;
    const float* mid_k_scale = k_scale + kv_head_tok_off;
    const float* mid_v_scale = v_scale + kv_head_tok_off;

    float o_lo0 = 0.0f, o_lo1 = 0.0f, o_hi0 = 0.0f, o_hi1 = 0.0f;
    float m = NEG_INF;
    float l = 0.0f;

    for (unsigned int t_base = 0u; t_base < mid_len; t_base += static_cast<unsigned int>(TILE_K)) {
        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            const int w = tid + iter * THREADS;
            const int kr = w >> 4;
            const int wc = w & 15;
            const unsigned int t = t_base + static_cast<unsigned int>(kr);
            if (t < mid_len) {
                const unsigned long long uoff = static_cast<unsigned long long>(t) * 16ull + wc;
                sh_k_u32[w] = mid_k_u32[uoff];
                sh_v_u32[w] = mid_v_u32[uoff];
            } else {
                sh_k_u32[w] = 0u;
                sh_v_u32[w] = 0u;
            }
        }
        if (tid < TILE_K) {
            const unsigned int t = t_base + static_cast<unsigned int>(tid);
            sh_k_scale[tid] = (t < mid_len) ? mid_k_scale[t] : 0.0f;
            sh_v_scale[tid] = (t < mid_len) ? mid_v_scale[t] : 0.0f;
        }
        __syncthreads();

        const unsigned int rem = mid_len - t_base;
        const unsigned int tile_len = (rem < static_cast<unsigned int>(TILE_K))
            ? rem
            : static_cast<unsigned int>(TILE_K);
        if (valid_q) {
            for (unsigned int kt = 0u; kt < tile_len; ++kt) {
                const unsigned int p_off = kt * 64u + static_cast<unsigned int>(lane);
                const unsigned char kb0 = sh_k_pack[p_off];
                const unsigned char kb1 = sh_k_pack[p_off + 32u];
                const float k_lo0 = static_cast<float>(static_cast<int>(kb0 & 0x0Fu) - 7);
                const float k_hi0 = static_cast<float>(static_cast<int>(kb0 >> 4) - 7);
                const float k_lo1 = static_cast<float>(static_cast<int>(kb1 & 0x0Fu) - 7);
                const float k_hi1 = static_cast<float>(static_cast<int>(kb1 >> 4) - 7);

                float dot = q_lo0 * k_lo0 + q_hi0 * k_hi0 + q_lo1 * k_lo1 + q_hi1 * k_hi1;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_xor_sync(0xffffffffu, dot, off);
                }

                const float score = dot * sh_k_scale[kt] * attn_scale;
                const float new_m = fmaxf(m, score);
                const float alpha = (m <= EMPTY_M || l == 0.0f) ? 0.0f : expf(m - new_m);
                const float p = expf(score - new_m);
                const float pv = p * sh_v_scale[kt];

                const unsigned char vb0 = sh_v_pack[p_off];
                const unsigned char vb1 = sh_v_pack[p_off + 32u];
                const float v_lo0 = static_cast<float>(static_cast<int>(vb0 & 0x0Fu) - 7);
                const float v_hi0 = static_cast<float>(static_cast<int>(vb0 >> 4) - 7);
                const float v_lo1 = static_cast<float>(static_cast<int>(vb1 & 0x0Fu) - 7);
                const float v_hi1 = static_cast<float>(static_cast<int>(vb1 >> 4) - 7);

                o_lo0 = o_lo0 * alpha + pv * v_lo0;
                o_lo1 = o_lo1 * alpha + pv * v_lo1;
                o_hi0 = o_hi0 * alpha + pv * v_hi0;
                o_hi1 = o_hi1 * alpha + pv * v_hi1;
                l = l * alpha + p;
                m = new_m;
            }
        }
        __syncthreads();
    }

    if (valid_q) {
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        out_o[out_row_base + static_cast<unsigned int>(lane)] = o_lo0 * inv_l;
        out_o[out_row_base + static_cast<unsigned int>(lane + 32)] = o_lo1 * inv_l;
        out_o[out_row_base + static_cast<unsigned int>(lane + 64)] = o_hi0 * inv_l;
        out_o[out_row_base + static_cast<unsigned int>(lane + 96)] = o_hi1 * inv_l;
        if (lane == 0) {
            const unsigned long long st = static_cast<unsigned long long>(qh) * q_len + row;
            out_m[st] = (l > 0.0f) ? m : EMPTY_M;
            out_l[st] = l;
        }
    }
}
"#;

#[derive(Default)]
pub struct CudaMiddleStaging {
    cached_key: Option<(usize, u64)>,
    dev_stride: usize,
    uploaded_len: usize,
    deferred_active: bool,
    deferred_base_len: usize,
    deferred_h_kv: usize,
    k_pack_dev: Option<CudaSlice<u8>>,
    v_pack_dev: Option<CudaSlice<u8>>,
    k_scale_dev: Option<CudaSlice<f32>>,
    v_scale_dev: Option<CudaSlice<f32>>,
}

impl CudaMiddleStaging {
    /// Drops device staging buffers after prefill completes so Decode keeps maximum MoE VRAM.
    pub fn clear(&mut self) {
        self.cached_key = None;
        self.dev_stride = 0;
        self.uploaded_len = 0;
        self.deferred_active = false;
        self.deferred_base_len = 0;
        self.deferred_h_kv = 0;
        self.k_pack_dev = None;
        self.v_pack_dev = None;
        self.k_scale_dev = None;
        self.v_scale_dev = None;
    }

    pub fn is_deferred_for(&self, layer_tag: usize, generation: u64) -> bool {
        self.deferred_active && self.cached_key == Some((layer_tag, generation))
    }

    pub fn active_mid_len(&self, layer_tag: usize, generation: u64, cpu_mid_len: usize) -> usize {
        if self.is_deferred_for(layer_tag, generation) {
            self.uploaded_len
        } else {
            cpu_mid_len
        }
    }

    pub fn deferred_new_mid_len(&self, layer_tag: usize, generation: u64) -> Option<usize> {
        if self.is_deferred_for(layer_tag, generation) {
            Some(self.uploaded_len)
        } else {
            None
        }
    }

    pub fn cancel_deferred_if(&mut self, layer_tag: usize, generation: u64) {
        if self.is_deferred_for(layer_tag, generation) {
            self.deferred_active = false;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn begin_deferred_layer(
        &mut self,
        layer_tag: usize,
        generation: u64,
        h_kv: usize,
        existing_mid_len: usize,
        existing_mid_cap: usize,
        max_total_mid: usize,
        k_packed: &[u8],
        k_scale: &[f32],
        v_packed: &[u8],
        v_scale: &[f32],
        dev: &Device,
    ) -> Result<bool> {
        if !supports_direct_int4_cuda(dev) || h_kv == 0 {
            return Ok(false);
        }
        let Device::Cuda(cuda_dev) = dev else {
            return Ok(false);
        };
        let new_stride = max_total_mid
            .max(existing_mid_len)
            .max(256)
            .next_multiple_of(256);
        ensure_cap_u8(cuda_dev, &mut self.k_pack_dev, h_kv * new_stride * PACKED)?;
        ensure_cap_u8(cuda_dev, &mut self.v_pack_dev, h_kv * new_stride * PACKED)?;
        ensure_cap_f32(cuda_dev, &mut self.k_scale_dev, h_kv * new_stride)?;
        ensure_cap_f32(cuda_dev, &mut self.v_scale_dev, h_kv * new_stride)?;

        if existing_mid_len > 0 {
            let k_dev = self.k_pack_dev.as_mut().expect("k_pack_dev");
            let v_dev = self.v_pack_dev.as_mut().expect("v_pack_dev");
            let ks_dev = self.k_scale_dev.as_mut().expect("k_scale_dev");
            let vs_dev = self.v_scale_dev.as_mut().expect("v_scale_dev");
            for kv_h in 0..h_kv {
                let src_p = kv_h * existing_mid_cap * PACKED;
                let dst_p = kv_h * new_stride * PACKED;
                let len_p = existing_mid_len * PACKED;
                let src_s = kv_h * existing_mid_cap;
                let dst_s = kv_h * new_stride;
                cuda_dev.memcpy_htod(
                    &k_packed[src_p..src_p + len_p],
                    &mut k_dev.slice_mut(dst_p..dst_p + len_p),
                )?;
                cuda_dev.memcpy_htod(
                    &v_packed[src_p..src_p + len_p],
                    &mut v_dev.slice_mut(dst_p..dst_p + len_p),
                )?;
                cuda_dev.memcpy_htod(
                    &k_scale[src_s..src_s + existing_mid_len],
                    &mut ks_dev.slice_mut(dst_s..dst_s + existing_mid_len),
                )?;
                cuda_dev.memcpy_htod(
                    &v_scale[src_s..src_s + existing_mid_len],
                    &mut vs_dev.slice_mut(dst_s..dst_s + existing_mid_len),
                )?;
            }
        }

        self.cached_key = Some((layer_tag, generation));
        self.dev_stride = new_stride;
        self.uploaded_len = existing_mid_len;
        self.deferred_base_len = existing_mid_len;
        self.deferred_h_kv = h_kv;
        self.deferred_active = true;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn flush_deferred_layer(
        &mut self,
        layer_tag: usize,
        generation: u64,
        k_packed: &mut [u8],
        k_scale: &mut [f32],
        v_packed: &mut [u8],
        v_scale: &mut [f32],
        dst_mid_cap: usize,
        dev: &Device,
    ) -> Result<Option<(usize, usize)>> {
        if !self.is_deferred_for(layer_tag, generation) {
            self.deferred_active = false;
            return Ok(None);
        }
        let Device::Cuda(cuda_dev) = dev else {
            self.deferred_active = false;
            return Ok(None);
        };
        let base = self.deferred_base_len;
        let new_len = self.uploaded_len;
        let delta = new_len.saturating_sub(base);
        let h_kv = self.deferred_h_kv;
        let stride = self.dev_stride;
        if delta > 0 {
            let k_dev = self.k_pack_dev.as_ref().expect("k_pack_dev");
            let v_dev = self.v_pack_dev.as_ref().expect("v_pack_dev");
            let ks_dev = self.k_scale_dev.as_ref().expect("k_scale_dev");
            let vs_dev = self.v_scale_dev.as_ref().expect("v_scale_dev");
            let stream = cuda_dev.cuda_stream();
            for kv_h in 0..h_kv {
                let src_p = (kv_h * stride + base) * PACKED;
                let dst_p = (kv_h * dst_mid_cap + base) * PACKED;
                let len_p = delta * PACKED;
                let src_s = kv_h * stride + base;
                let dst_s = kv_h * dst_mid_cap + base;
                stream
                    .memcpy_dtoh(
                        &k_dev.slice(src_p..src_p + len_p),
                        &mut k_packed[dst_p..dst_p + len_p],
                    )
                    .w()?;
                stream
                    .memcpy_dtoh(
                        &v_dev.slice(src_p..src_p + len_p),
                        &mut v_packed[dst_p..dst_p + len_p],
                    )
                    .w()?;
                stream
                    .memcpy_dtoh(&ks_dev.slice(src_s..src_s + delta), &mut k_scale[dst_s..dst_s + delta])
                    .w()?;
                stream
                    .memcpy_dtoh(&vs_dev.slice(src_s..src_s + delta), &mut v_scale[dst_s..dst_s + delta])
                    .w()?;
            }
            stream.synchronize().w()?;
        }
        self.deferred_active = false;
        Ok(Some((base, new_len)))
    }
}

fn query_sm_major(cuda_dev: &candle_core::CudaDevice) -> i32 {
    unsafe {
        get_attribute(
            cuda_dev.cuda_stream().context().cu_device(),
            sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
        )
    }
    .unwrap_or(0)
}

pub fn supports_direct_int4_cuda(dev: &Device) -> bool {
    let Device::Cuda(cuda_dev) = dev else {
        return false;
    };
    let major = query_sm_major(cuda_dev);
    major >= 7 && (compiled_generic_ptx().is_some() || (major >= 8 && compiled_ptx().is_some()))
}

static COMPILED_PTX: OnceLock<std::result::Result<String, String>> = OnceLock::new();
static COMPILED_GENERIC_PTX: OnceLock<std::result::Result<String, String>> = OnceLock::new();
static FALLBACK_WARNED: OnceLock<()> = OnceLock::new();
static GENERIC_WARNED: OnceLock<()> = OnceLock::new();

fn compiled_ptx() -> Option<&'static str> {
    let res = COMPILED_PTX.get_or_init(|| {
        let opts = CompileOptions {
            arch: Some("sm_80"),
            ..Default::default()
        };
        compile_ptx_with_opts(PREFILL_MIDDLE_CUDA_SRC, opts)
            .map(|ptx| ptx.to_src())
            .map_err(|e| format!("{e:?}"))
    });
    match res {
        Ok(src) => Some(src.as_str()),
        Err(err) => {
            FALLBACK_WARNED.get_or_init(|| {
                eprintln!(
                    "[Sandwich CUDA] SM80 MMA NVRTC compile unavailable ({err}), using generic/F16 path"
                );
            });
            None
        }
    }
}

fn compiled_generic_ptx() -> Option<&'static str> {
    let res = COMPILED_GENERIC_PTX.get_or_init(|| {
        let opts = CompileOptions {
            arch: Some("sm_70"),
            ..Default::default()
        };
        compile_ptx_with_opts(GENERIC_MIDDLE_CUDA_SRC, opts)
            .map(|ptx| ptx.to_src())
            .map_err(|e| format!("{e:?}"))
    });
    match res {
        Ok(src) => Some(src.as_str()),
        Err(err) => {
            GENERIC_WARNED.get_or_init(|| {
                eprintln!(
                    "[Sandwich CUDA] SM70 generic NVRTC compile unavailable ({err}), falling back to F16 tiled path"
                );
            });
            None
        }
    }
}

fn ensure_cap_u8(dev: &candle_core::CudaDevice, slot: &mut Option<CudaSlice<u8>>, need: usize) -> Result<()> {
    let need = need.max(4);
    let recreate = match slot.as_ref() {
        Some(existing) => existing.len() < need,
        None => true,
    };
    if recreate {
        *slot = Some(unsafe { dev.alloc::<u8>(need)? });
    }
    Ok(())
}

fn ensure_cap_f32(dev: &candle_core::CudaDevice, slot: &mut Option<CudaSlice<f32>>, need: usize) -> Result<()> {
    let need = need.max(1);
    let recreate = match slot.as_ref() {
        Some(existing) => existing.len() < need,
        None => true,
    };
    if recreate {
        *slot = Some(unsafe { dev.alloc::<f32>(need)? });
    }
    Ok(())
}

/// Packs BF16/F16/F32 `[1, h_kv, n_mid, 128]` K/V tensors directly on GPU (SM70+) into deferred Split-Half INT4 staging buffers.
#[allow(clippy::too_many_arguments)]
pub fn try_pack_middle_kv_cuda(
    k_mid: &Tensor,
    v_mid: &Tensor,
    h_kv: usize,
    n_mid: usize,
    layer_tag: usize,
    generation: u64,
    staging: &mut CudaMiddleStaging,
) -> Result<bool> {
    if n_mid == 0 {
        return Ok(staging.is_deferred_for(layer_tag, generation));
    }
    if !staging.is_deferred_for(layer_tag, generation)
        || h_kv == 0
        || k_mid.dtype() != v_mid.dtype()
        || staging.uploaded_len + n_mid > staging.dev_stride
    {
        return Ok(false);
    }
    let dtype = k_mid.dtype();
    let kname = match dtype {
        DType::BF16 => PACK_INT4_BF16_KERNEL_NAME,
        DType::F16 => PACK_INT4_F16_KERNEL_NAME,
        DType::F32 => PACK_INT4_F32_KERNEL_NAME,
        _ => return Ok(false),
    };
    let Device::Cuda(cuda_dev) = k_mid.device() else {
        return Ok(false);
    };
    if !v_mid.device().same_device(k_mid.device()) || query_sm_major(cuda_dev) < 7 {
        return Ok(false);
    }
    let Some(ptx_src) = compiled_generic_ptx() else {
        return Ok(false);
    };
    let Ok(func) = cuda_dev.get_or_load_custom_func(kname, MODULE_NAME_GENERIC, ptx_src) else {
        return Ok(false);
    };
    let k_c = k_mid.contiguous()?;
    let v_c = v_mid.contiguous()?;
    if k_c.elem_count() != h_kv * n_mid * D || v_c.elem_count() != h_kv * n_mid * D {
        return Ok(false);
    }
    {
        let (k_st, k_lo) = k_c.storage_and_layout();
        let (v_st, v_lo) = v_c.storage_and_layout();
        let (Storage::Cuda(k_cs), Storage::Cuda(v_cs)) = (&*k_st, &*v_st) else {
            return Ok(false);
        };
        let k_dev = staging.k_pack_dev.as_ref().expect("k_pack_dev");
        let v_dev = staging.v_pack_dev.as_ref().expect("v_pack_dev");
        let ks_dev = staging.k_scale_dev.as_ref().expect("k_scale_dev");
        let vs_dev = staging.v_scale_dev.as_ref().expect("v_scale_dev");

        let cfg = LaunchConfig {
            grid_dim: (n_mid as u32, h_kv as u32, 2),
            block_dim: (64, 1, 1),
            shared_mem_bytes: 0,
        };
        let n_mid_u32 = n_mid as u32;
        let dst_off_u32 = staging.uploaded_len as u32;
        let dst_stride_u32 = staging.dev_stride as u32;
        match dtype {
            DType::BF16 => {
                let k_slice = k_cs.as_cuda_slice::<bf16>()?.slice(k_lo.start_offset()..);
                let v_slice = v_cs.as_cuda_slice::<bf16>()?.slice(v_lo.start_offset()..);
                let mut builder = func.builder();
                builder.arg(&k_slice);
                builder.arg(&v_slice);
                builder.arg(k_dev);
                builder.arg(v_dev);
                builder.arg(ks_dev);
                builder.arg(vs_dev);
                builder.arg(&n_mid_u32);
                builder.arg(&dst_off_u32);
                builder.arg(&dst_stride_u32);
                unsafe { builder.launch(cfg).w() }?;
            }
            DType::F16 => {
                let k_slice = k_cs.as_cuda_slice::<f16>()?.slice(k_lo.start_offset()..);
                let v_slice = v_cs.as_cuda_slice::<f16>()?.slice(v_lo.start_offset()..);
                let mut builder = func.builder();
                builder.arg(&k_slice);
                builder.arg(&v_slice);
                builder.arg(k_dev);
                builder.arg(v_dev);
                builder.arg(ks_dev);
                builder.arg(vs_dev);
                builder.arg(&n_mid_u32);
                builder.arg(&dst_off_u32);
                builder.arg(&dst_stride_u32);
                unsafe { builder.launch(cfg).w() }?;
            }
            DType::F32 => {
                let k_slice = k_cs.as_cuda_slice::<f32>()?.slice(k_lo.start_offset()..);
                let v_slice = v_cs.as_cuda_slice::<f32>()?.slice(v_lo.start_offset()..);
                let mut builder = func.builder();
                builder.arg(&k_slice);
                builder.arg(&v_slice);
                builder.arg(k_dev);
                builder.arg(v_dev);
                builder.arg(ks_dev);
                builder.arg(vs_dev);
                builder.arg(&n_mid_u32);
                builder.arg(&dst_off_u32);
                builder.arg(&dst_stride_u32);
                unsafe { builder.launch(cfg).w() }?;
            }
            _ => return Ok(false),
        }
    }
    staging.uploaded_len += n_mid;
    Ok(true)
}

/// Packs BF16 `[1, h_kv, n_mid, 128]` K/V tensors directly on GPU into deferred Split-Half INT4 staging buffers.
#[allow(clippy::too_many_arguments)]
pub fn try_pack_middle_kv_bf16_cuda(
    k_mid_bf16: &Tensor,
    v_mid_bf16: &Tensor,
    h_kv: usize,
    n_mid: usize,
    layer_tag: usize,
    generation: u64,
    staging: &mut CudaMiddleStaging,
) -> Result<bool> {
    if k_mid_bf16.dtype() != DType::BF16 || v_mid_bf16.dtype() != DType::BF16 {
        return Ok(false);
    }
    try_pack_middle_kv_cuda(k_mid_bf16, v_mid_bf16, h_kv, n_mid, layer_tag, generation, staging)
}

/// Merges two F32 online-softmax accumulators `(o1, m1, l1)` and `(o2, m2, l2)` directly into `out_dtype` (`BF16`/`F16`/`F32`) `[h_q, q_len, 128]`.
pub fn try_online_softmax_merge_cuda(
    o1: &Tensor,
    m1: &Tensor,
    l1: &Tensor,
    o2: &Tensor,
    m2: &Tensor,
    l2: &Tensor,
    out_dtype: DType,
) -> Result<Option<Tensor>> {
    let dev = o1.device();
    let Device::Cuda(cuda_dev) = dev else {
        return Ok(None);
    };
    if query_sm_major(cuda_dev) < 7 {
        return Ok(None);
    }
    let kname = match out_dtype {
        DType::BF16 => MERGE_BF16_KERNEL_NAME,
        DType::F16 => MERGE_F16_KERNEL_NAME,
        DType::F32 => MERGE_F32_KERNEL_NAME,
        _ => return Ok(None),
    };
    for t in [o1, m1, l1, o2, m2, l2] {
        if !t.device().same_device(dev) || t.dtype() != DType::F32 || !t.is_contiguous() {
            return Ok(None);
        }
    }
    let (h_q, q_len, d) = o1.dims3()?;
    if d != D || o2.dims3()? != (h_q, q_len, D) {
        return Ok(None);
    }
    if m1.dims2()? != (h_q, q_len)
        || l1.dims2()? != (h_q, q_len)
        || m2.dims2()? != (h_q, q_len)
        || l2.dims2()? != (h_q, q_len)
    {
        return Ok(None);
    }
    let n_rows = h_q * q_len;
    if n_rows == 0 {
        return Ok(None);
    }
    let Some(ptx_src) = compiled_generic_ptx() else {
        return Ok(None);
    };
    let Ok(func) = cuda_dev.get_or_load_custom_func(kname, MODULE_NAME_GENERIC, ptx_src) else {
        return Ok(None);
    };

    let out = Tensor::zeros((h_q, q_len, D), out_dtype, dev)?;
    {
        let (o1_st, o1_lo) = o1.storage_and_layout();
        let (m1_st, m1_lo) = m1.storage_and_layout();
        let (l1_st, l1_lo) = l1.storage_and_layout();
        let (o2_st, o2_lo) = o2.storage_and_layout();
        let (m2_st, m2_lo) = m2.storage_and_layout();
        let (l2_st, l2_lo) = l2.storage_and_layout();
        let (out_st, out_lo) = out.storage_and_layout();

        let (
            Storage::Cuda(o1_cs),
            Storage::Cuda(m1_cs),
            Storage::Cuda(l1_cs),
            Storage::Cuda(o2_cs),
            Storage::Cuda(m2_cs),
            Storage::Cuda(l2_cs),
            Storage::Cuda(out_cs),
        ) = (
            &*o1_st, &*m1_st, &*l1_st, &*o2_st, &*m2_st, &*l2_st, &*out_st,
        )
        else {
            return Ok(None);
        };

        let o1_s = o1_cs.as_cuda_slice::<f32>()?.slice(o1_lo.start_offset()..);
        let m1_s = m1_cs.as_cuda_slice::<f32>()?.slice(m1_lo.start_offset()..);
        let l1_s = l1_cs.as_cuda_slice::<f32>()?.slice(l1_lo.start_offset()..);
        let o2_s = o2_cs.as_cuda_slice::<f32>()?.slice(o2_lo.start_offset()..);
        let m2_s = m2_cs.as_cuda_slice::<f32>()?.slice(m2_lo.start_offset()..);
        let l2_s = l2_cs.as_cuda_slice::<f32>()?.slice(l2_lo.start_offset()..);

        let cfg = LaunchConfig {
            grid_dim: (n_rows as u32, 1, 1),
            block_dim: (64, 1, 1),
            shared_mem_bytes: 0,
        };
        let n_rows_u32 = n_rows as u32;
        match out_dtype {
            DType::BF16 => {
                let out_s = out_cs.as_cuda_slice::<bf16>()?.slice(out_lo.start_offset()..);
                let mut builder = func.builder();
                builder.arg(&o1_s);
                builder.arg(&m1_s);
                builder.arg(&l1_s);
                builder.arg(&o2_s);
                builder.arg(&m2_s);
                builder.arg(&l2_s);
                builder.arg(&out_s);
                builder.arg(&n_rows_u32);
                unsafe { builder.launch(cfg).w() }?;
            }
            DType::F16 => {
                let out_s = out_cs.as_cuda_slice::<f16>()?.slice(out_lo.start_offset()..);
                let mut builder = func.builder();
                builder.arg(&o1_s);
                builder.arg(&m1_s);
                builder.arg(&l1_s);
                builder.arg(&o2_s);
                builder.arg(&m2_s);
                builder.arg(&l2_s);
                builder.arg(&out_s);
                builder.arg(&n_rows_u32);
                unsafe { builder.launch(cfg).w() }?;
            }
            DType::F32 => {
                let out_s = out_cs.as_cuda_slice::<f32>()?.slice(out_lo.start_offset()..);
                let mut builder = func.builder();
                builder.arg(&o1_s);
                builder.arg(&m1_s);
                builder.arg(&l1_s);
                builder.arg(&o2_s);
                builder.arg(&m2_s);
                builder.arg(&l2_s);
                builder.arg(&out_s);
                builder.arg(&n_rows_u32);
                unsafe { builder.launch(cfg).w() }?;
            }
            _ => return Ok(None),
        }
    }
    Ok(Some(out))
}

/// Merges two F32 online-softmax accumulators `(o1, m1, l1)` and `(o2, m2, l2)` directly into BF16 `[h_q, q_len, 128]`.
pub fn try_online_softmax_merge_bf16_cuda(
    o1: &Tensor,
    m1: &Tensor,
    l1: &Tensor,
    o2: &Tensor,
    m2: &Tensor,
    l2: &Tensor,
) -> Result<Option<Tensor>> {
    try_online_softmax_merge_cuda(o1, m1, l1, o2, m2, l2, DType::BF16)
}

#[allow(clippy::too_many_arguments)]
fn ensure_middle_uploaded(
    cuda_dev: &candle_core::CudaDevice,
    k_packed: &[u8],
    k_scale: &[f32],
    v_packed: &[u8],
    v_scale: &[f32],
    h_kv: usize,
    mid_len: usize,
    mid_cap: usize,
    layer_tag: usize,
    generation: u64,
    staging: &mut CudaMiddleStaging,
) -> Result<()> {
    let deferred_ready =
        staging.is_deferred_for(layer_tag, generation) && staging.uploaded_len == mid_len;
    if deferred_ready {
        return Ok(());
    }
    let can_append = staging.cached_key == Some((layer_tag, generation))
        && mid_len >= staging.uploaded_len
        && mid_len <= staging.dev_stride
        && staging.k_pack_dev.as_ref().is_some_and(|s| s.len() >= h_kv * staging.dev_stride * PACKED)
        && staging.v_pack_dev.as_ref().is_some_and(|s| s.len() >= h_kv * staging.dev_stride * PACKED)
        && staging.k_scale_dev.as_ref().is_some_and(|s| s.len() >= h_kv * staging.dev_stride)
        && staging.v_scale_dev.as_ref().is_some_and(|s| s.len() >= h_kv * staging.dev_stride);

    if !can_append {
        let new_stride = mid_cap.max(mid_len).max(1);
        ensure_cap_u8(cuda_dev, &mut staging.k_pack_dev, h_kv * new_stride * PACKED)?;
        ensure_cap_u8(cuda_dev, &mut staging.v_pack_dev, h_kv * new_stride * PACKED)?;
        ensure_cap_f32(cuda_dev, &mut staging.k_scale_dev, h_kv * new_stride)?;
        ensure_cap_f32(cuda_dev, &mut staging.v_scale_dev, h_kv * new_stride)?;

        let k_dev = staging.k_pack_dev.as_mut().expect("k_pack_dev");
        let v_dev = staging.v_pack_dev.as_mut().expect("v_pack_dev");
        let ks_dev = staging.k_scale_dev.as_mut().expect("k_scale_dev");
        let vs_dev = staging.v_scale_dev.as_mut().expect("v_scale_dev");

        for kv_h in 0..h_kv {
            let src_p = kv_h * mid_cap * PACKED;
            let dst_p = kv_h * new_stride * PACKED;
            let len_p = mid_len * PACKED;
            let src_s = kv_h * mid_cap;
            let dst_s = kv_h * new_stride;
            cuda_dev.memcpy_htod(
                &k_packed[src_p..src_p + len_p],
                &mut k_dev.slice_mut(dst_p..dst_p + len_p),
            )?;
            cuda_dev.memcpy_htod(
                &v_packed[src_p..src_p + len_p],
                &mut v_dev.slice_mut(dst_p..dst_p + len_p),
            )?;
            cuda_dev.memcpy_htod(
                &k_scale[src_s..src_s + mid_len],
                &mut ks_dev.slice_mut(dst_s..dst_s + mid_len),
            )?;
            cuda_dev.memcpy_htod(
                &v_scale[src_s..src_s + mid_len],
                &mut vs_dev.slice_mut(dst_s..dst_s + mid_len),
            )?;
        }
        staging.cached_key = Some((layer_tag, generation));
        staging.dev_stride = new_stride;
        staging.uploaded_len = mid_len;
    } else if mid_len > staging.uploaded_len {
        let prev = staging.uploaded_len;
        let delta = mid_len - prev;
        let stride = staging.dev_stride;
        let k_dev = staging.k_pack_dev.as_mut().expect("k_pack_dev");
        let v_dev = staging.v_pack_dev.as_mut().expect("v_pack_dev");
        let ks_dev = staging.k_scale_dev.as_mut().expect("k_scale_dev");
        let vs_dev = staging.v_scale_dev.as_mut().expect("v_scale_dev");

        for kv_h in 0..h_kv {
            let src_p = (kv_h * mid_cap + prev) * PACKED;
            let dst_p = (kv_h * stride + prev) * PACKED;
            let len_p = delta * PACKED;
            let src_s = kv_h * mid_cap + prev;
            let dst_s = kv_h * stride + prev;
            cuda_dev.memcpy_htod(
                &k_packed[src_p..src_p + len_p],
                &mut k_dev.slice_mut(dst_p..dst_p + len_p),
            )?;
            cuda_dev.memcpy_htod(
                &v_packed[src_p..src_p + len_p],
                &mut v_dev.slice_mut(dst_p..dst_p + len_p),
            )?;
            cuda_dev.memcpy_htod(
                &k_scale[src_s..src_s + delta],
                &mut ks_dev.slice_mut(dst_s..dst_s + delta),
            )?;
            cuda_dev.memcpy_htod(
                &v_scale[src_s..src_s + delta],
                &mut vs_dev.slice_mut(dst_s..dst_s + delta),
            )?;
        }
        staging.uploaded_len = mid_len;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn try_prefill_middle_int4_cuda_mma(
    q_head_major: &Tensor,
    q_is_bf16: bool,
    k_packed: &[u8],
    k_scale: &[f32],
    v_packed: &[u8],
    v_scale: &[f32],
    h_q: usize,
    h_kv: usize,
    q_len: usize,
    mid_len: usize,
    mid_cap: usize,
    layer_tag: usize,
    generation: u64,
    attn_scale: f32,
    staging: &mut CudaMiddleStaging,
) -> Result<Option<(Tensor, Tensor, Tensor)>> {
    if mid_len == 0 || q_len == 0 || h_kv == 0 || !h_q.is_multiple_of(h_kv) {
        return Ok(None);
    }
    let group = h_q / h_kv;
    if !(1..=16).contains(&group) {
        return Ok(None);
    }
    let Device::Cuda(cuda_dev) = q_head_major.device() else {
        return Ok(None);
    };
    if query_sm_major(cuda_dev) < 8 {
        return Ok(None);
    }
    let Some(ptx_src) = compiled_ptx() else {
        return Ok(None);
    };
    let kname = if q_is_bf16 {
        KERNEL_NAME_BF16
    } else {
        KERNEL_NAME
    };
    let Ok(func) = cuda_dev.get_or_load_custom_func(kname, MODULE_NAME, ptx_src) else {
        return Ok(None);
    };

    let q_buf;
    let target_dt = if q_is_bf16 { DType::BF16 } else { DType::F32 };
    let q_ref = if q_head_major.dtype() == target_dt && q_head_major.is_contiguous() {
        q_head_major
    } else {
        q_buf = q_head_major.to_dtype(target_dt)?.contiguous()?;
        &q_buf
    };

    ensure_middle_uploaded(
        cuda_dev,
        k_packed,
        k_scale,
        v_packed,
        v_scale,
        h_kv,
        mid_len,
        mid_cap,
        layer_tag,
        generation,
        staging,
    )?;

    let dev = q_ref.device();
    let out_o = Tensor::zeros((h_q, q_len, D), DType::F32, dev)?;
    let out_m = Tensor::zeros((h_q, q_len), DType::F32, dev)?;
    let out_l = Tensor::zeros((h_q, q_len), DType::F32, dev)?;

    {
        let (q_st, q_lo) = q_ref.storage_and_layout();
        let (o_st, _) = out_o.storage_and_layout();
        let (m_st, _) = out_m.storage_and_layout();
        let (l_st, _) = out_l.storage_and_layout();

        let (Storage::Cuda(q_cs), Storage::Cuda(o_cs), Storage::Cuda(m_cs), Storage::Cuda(l_cs)) =
            (&*q_st, &*o_st, &*m_st, &*l_st)
        else {
            candle_core::bail!("try_prefill_middle_int4_cuda_mma expected CUDA storages");
        };

        let o_slice = o_cs.as_cuda_slice::<f32>()?;
        let m_slice = m_cs.as_cuda_slice::<f32>()?;
        let l_slice = l_cs.as_cuda_slice::<f32>()?;

        let k_dev = staging.k_pack_dev.as_ref().expect("k_pack_dev uploaded");
        let v_dev = staging.v_pack_dev.as_ref().expect("v_pack_dev uploaded");
        let ks_dev = staging.k_scale_dev.as_ref().expect("k_scale_dev uploaded");
        let vs_dev = staging.v_scale_dev.as_ref().expect("v_scale_dev uploaded");

        let q_blocks = (q_len * group).div_ceil(64) as u32;
        let cfg = LaunchConfig {
            grid_dim: (h_kv as u32, q_blocks, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: SHARED_MEM_BYTES,
        };
        let q_len_u32 = q_len as u32;
        let mid_len_u32 = mid_len as u32;
        let kv_stride_u32 = staging.dev_stride as u32;
        let group_u32 = group as u32;

        if q_is_bf16 {
            let q_slice = q_cs.as_cuda_slice::<bf16>()?.slice(q_lo.start_offset()..);
            let mut builder = func.builder();
            builder.arg(&q_slice);
            builder.arg(k_dev);
            builder.arg(v_dev);
            builder.arg(ks_dev);
            builder.arg(vs_dev);
            builder.arg(o_slice);
            builder.arg(m_slice);
            builder.arg(l_slice);
            builder.arg(&q_len_u32);
            builder.arg(&mid_len_u32);
            builder.arg(&kv_stride_u32);
            builder.arg(&group_u32);
            builder.arg(&attn_scale);
            unsafe { builder.launch(cfg).w() }?;
        } else {
            let q_slice = q_cs.as_cuda_slice::<f32>()?.slice(q_lo.start_offset()..);
            let mut builder = func.builder();
            builder.arg(&q_slice);
            builder.arg(k_dev);
            builder.arg(v_dev);
            builder.arg(ks_dev);
            builder.arg(vs_dev);
            builder.arg(o_slice);
            builder.arg(m_slice);
            builder.arg(l_slice);
            builder.arg(&q_len_u32);
            builder.arg(&mid_len_u32);
            builder.arg(&kv_stride_u32);
            builder.arg(&group_u32);
            builder.arg(&attn_scale);
            unsafe { builder.launch(cfg).w() }?;
        }
    }

    Ok(Some((out_o, out_m, out_l)))
}

#[allow(clippy::too_many_arguments)]
fn try_prefill_middle_int4_cuda_generic(
    q_head_major: &Tensor,
    k_packed: &[u8],
    k_scale: &[f32],
    v_packed: &[u8],
    v_scale: &[f32],
    h_q: usize,
    h_kv: usize,
    q_len: usize,
    mid_len: usize,
    mid_cap: usize,
    layer_tag: usize,
    generation: u64,
    attn_scale: f32,
    staging: &mut CudaMiddleStaging,
) -> Result<Option<(Tensor, Tensor, Tensor)>> {
    if mid_len == 0 || q_len == 0 || h_kv == 0 || !h_q.is_multiple_of(h_kv) {
        return Ok(None);
    }
    let group = h_q / h_kv;
    let Device::Cuda(cuda_dev) = q_head_major.device() else {
        return Ok(None);
    };
    if query_sm_major(cuda_dev) < 7 {
        return Ok(None);
    }
    let q_dtype_code: u32 = match q_head_major.dtype() {
        DType::F32 => 0,
        DType::F16 => 1,
        DType::BF16 => 2,
        _ => return Ok(None),
    };
    let Some(ptx_src) = compiled_generic_ptx() else {
        return Ok(None);
    };
    let Ok(func) =
        cuda_dev.get_or_load_custom_func(KERNEL_NAME_GENERIC, MODULE_NAME_GENERIC, ptx_src)
    else {
        return Ok(None);
    };

    let q_buf;
    let q_ref = if q_head_major.is_contiguous() {
        q_head_major
    } else {
        q_buf = q_head_major.contiguous()?;
        &q_buf
    };

    ensure_middle_uploaded(
        cuda_dev,
        k_packed,
        k_scale,
        v_packed,
        v_scale,
        h_kv,
        mid_len,
        mid_cap,
        layer_tag,
        generation,
        staging,
    )?;

    let dev = q_ref.device();
    let out_o = Tensor::zeros((h_q, q_len, D), DType::F32, dev)?;
    let out_m = Tensor::zeros((h_q, q_len), DType::F32, dev)?;
    let out_l = Tensor::zeros((h_q, q_len), DType::F32, dev)?;

    {
        let (q_st, q_lo) = q_ref.storage_and_layout();
        let (o_st, _) = out_o.storage_and_layout();
        let (m_st, _) = out_m.storage_and_layout();
        let (l_st, _) = out_l.storage_and_layout();

        let (Storage::Cuda(q_cs), Storage::Cuda(o_cs), Storage::Cuda(m_cs), Storage::Cuda(l_cs)) =
            (&*q_st, &*o_st, &*m_st, &*l_st)
        else {
            candle_core::bail!("try_prefill_middle_int4_cuda_generic expected CUDA storages");
        };

        let o_slice = o_cs.as_cuda_slice::<f32>()?;
        let m_slice = m_cs.as_cuda_slice::<f32>()?;
        let l_slice = l_cs.as_cuda_slice::<f32>()?;

        let k_dev = staging.k_pack_dev.as_ref().expect("k_pack_dev uploaded");
        let v_dev = staging.v_pack_dev.as_ref().expect("v_pack_dev uploaded");
        let ks_dev = staging.k_scale_dev.as_ref().expect("k_scale_dev uploaded");
        let vs_dev = staging.v_scale_dev.as_ref().expect("v_scale_dev uploaded");

        let q_blocks = (q_len * group).div_ceil(8) as u32;
        let cfg = LaunchConfig {
            grid_dim: (h_kv as u32, q_blocks, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let q_len_u32 = q_len as u32;
        let mid_len_u32 = mid_len as u32;
        let kv_stride_u32 = staging.dev_stride as u32;
        let group_u32 = group as u32;

        match q_ref.dtype() {
            DType::BF16 => {
                let q_slice = q_cs.as_cuda_slice::<bf16>()?.slice(q_lo.start_offset()..);
                let mut builder = func.builder();
                builder.arg(&q_slice);
                builder.arg(&q_dtype_code);
                builder.arg(k_dev);
                builder.arg(v_dev);
                builder.arg(ks_dev);
                builder.arg(vs_dev);
                builder.arg(o_slice);
                builder.arg(m_slice);
                builder.arg(l_slice);
                builder.arg(&q_len_u32);
                builder.arg(&mid_len_u32);
                builder.arg(&kv_stride_u32);
                builder.arg(&group_u32);
                builder.arg(&attn_scale);
                unsafe { builder.launch(cfg).w() }?;
            }
            DType::F16 => {
                let q_slice = q_cs.as_cuda_slice::<f16>()?.slice(q_lo.start_offset()..);
                let mut builder = func.builder();
                builder.arg(&q_slice);
                builder.arg(&q_dtype_code);
                builder.arg(k_dev);
                builder.arg(v_dev);
                builder.arg(ks_dev);
                builder.arg(vs_dev);
                builder.arg(o_slice);
                builder.arg(m_slice);
                builder.arg(l_slice);
                builder.arg(&q_len_u32);
                builder.arg(&mid_len_u32);
                builder.arg(&kv_stride_u32);
                builder.arg(&group_u32);
                builder.arg(&attn_scale);
                unsafe { builder.launch(cfg).w() }?;
            }
            DType::F32 => {
                let q_slice = q_cs.as_cuda_slice::<f32>()?.slice(q_lo.start_offset()..);
                let mut builder = func.builder();
                builder.arg(&q_slice);
                builder.arg(&q_dtype_code);
                builder.arg(k_dev);
                builder.arg(v_dev);
                builder.arg(ks_dev);
                builder.arg(vs_dev);
                builder.arg(o_slice);
                builder.arg(m_slice);
                builder.arg(l_slice);
                builder.arg(&q_len_u32);
                builder.arg(&mid_len_u32);
                builder.arg(&kv_stride_u32);
                builder.arg(&group_u32);
                builder.arg(&attn_scale);
                unsafe { builder.launch(cfg).w() }?;
            }
            _ => return Ok(None),
        }
    }

    Ok(Some((out_o, out_m, out_l)))
}

/// Attempts direct GPU attention over Split-Half INT4 middle KV for any dtype (`BF16`/`F16`/`F32`),
/// selecting SM80+ Tensor-Core MMA when `group <= 16` (`BF16`/`F32`) and SM70+ generic kernel otherwise.
#[allow(clippy::too_many_arguments)]
pub fn try_prefill_middle_int4_cuda_any(
    q_head_major: &Tensor,
    k_packed: &[u8],
    k_scale: &[f32],
    v_packed: &[u8],
    v_scale: &[f32],
    h_q: usize,
    h_kv: usize,
    q_len: usize,
    mid_len: usize,
    mid_cap: usize,
    layer_tag: usize,
    generation: u64,
    attn_scale: f32,
    staging: &mut CudaMiddleStaging,
) -> Result<Option<(Tensor, Tensor, Tensor)>> {
    if h_kv == 0 || !h_q.is_multiple_of(h_kv) {
        return Ok(None);
    }
    let group = h_q / h_kv;
    let Device::Cuda(cuda_dev) = q_head_major.device() else {
        return Ok(None);
    };
    let major = query_sm_major(cuda_dev);
    if major >= 8 && (1..=16).contains(&group) {
        match q_head_major.dtype() {
            DType::BF16 => {
                if let Some(res) = try_prefill_middle_int4_cuda_mma(
                    q_head_major,
                    true,
                    k_packed,
                    k_scale,
                    v_packed,
                    v_scale,
                    h_q,
                    h_kv,
                    q_len,
                    mid_len,
                    mid_cap,
                    layer_tag,
                    generation,
                    attn_scale,
                    staging,
                )? {
                    return Ok(Some(res));
                }
            }
            DType::F32 => {
                if let Some(res) = try_prefill_middle_int4_cuda_mma(
                    q_head_major,
                    false,
                    k_packed,
                    k_scale,
                    v_packed,
                    v_scale,
                    h_q,
                    h_kv,
                    q_len,
                    mid_len,
                    mid_cap,
                    layer_tag,
                    generation,
                    attn_scale,
                    staging,
                )? {
                    return Ok(Some(res));
                }
            }
            _ => {}
        }
    }
    try_prefill_middle_int4_cuda_generic(
        q_head_major,
        k_packed,
        k_scale,
        v_packed,
        v_scale,
        h_q,
        h_kv,
        q_len,
        mid_len,
        mid_cap,
        layer_tag,
        generation,
        attn_scale,
        staging,
    )
}

/// Attempts direct GPU attention over Split-Half INT4 middle KV (F32 Q; SM80+ MMA or SM70+ generic).
#[allow(clippy::too_many_arguments)]
pub fn try_prefill_middle_int4_cuda(
    q_head_major_f32: &Tensor,
    k_packed: &[u8],
    k_scale: &[f32],
    v_packed: &[u8],
    v_scale: &[f32],
    h_q: usize,
    h_kv: usize,
    q_len: usize,
    mid_len: usize,
    mid_cap: usize,
    layer_tag: usize,
    generation: u64,
    attn_scale: f32,
    staging: &mut CudaMiddleStaging,
) -> Result<Option<(Tensor, Tensor, Tensor)>> {
    try_prefill_middle_int4_cuda_any(
        q_head_major_f32,
        k_packed,
        k_scale,
        v_packed,
        v_scale,
        h_q,
        h_kv,
        q_len,
        mid_len,
        mid_cap,
        layer_tag,
        generation,
        attn_scale,
        staging,
    )
}

/// Attempts direct GPU attention over Split-Half INT4 middle KV (native BF16 Q; SM80+ MMA or SM70+ generic).
#[allow(clippy::too_many_arguments)]
pub fn try_prefill_middle_int4_cuda_bf16(
    q_head_major_bf16: &Tensor,
    k_packed: &[u8],
    k_scale: &[f32],
    v_packed: &[u8],
    v_scale: &[f32],
    h_q: usize,
    h_kv: usize,
    q_len: usize,
    mid_len: usize,
    mid_cap: usize,
    layer_tag: usize,
    generation: u64,
    attn_scale: f32,
    staging: &mut CudaMiddleStaging,
) -> Result<Option<(Tensor, Tensor, Tensor)>> {
    try_prefill_middle_int4_cuda_any(
        q_head_major_bf16,
        k_packed,
        k_scale,
        v_packed,
        v_scale,
        h_q,
        h_kv,
        q_len,
        mid_len,
        mid_cap,
        layer_tag,
        generation,
        attn_scale,
        staging,
    )
}

// ---------------------------------------------------------------------------
// Fused In-Place Weighted Index-Add for MoE Prefill GPU Accumulation
// ---------------------------------------------------------------------------

const MOE_SCATTER_MODULE_NAME: &str = "apu_moe_weighted_scatter";

const MOE_SCATTER_CUDA_SRC: &str = r#"
__device__ __forceinline__ float bf16_to_f32(unsigned short b) {
    return __uint_as_float(static_cast<unsigned int>(b) << 16);
}

__device__ __forceinline__ unsigned short f32_to_bf16_rn(float f) {
    unsigned int u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<unsigned short>((u >> 16) | 0x0040u);
    }
    unsigned int bias = 0x00007FFFu + ((u >> 16) & 1u);
    return static_cast<unsigned short>((u + bias) >> 16);
}

__device__ __forceinline__ float f16_to_f32(unsigned short h) {
    float r;
    asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h));
    return r;
}

__device__ __forceinline__ unsigned short f32_to_f16_rn(float f) {
    unsigned short r;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(r) : "f"(f));
    return r;
}

extern "C" __global__ void weighted_index_add_bf16(
    unsigned short* __restrict__ acc,
    const unsigned short* __restrict__ src,
    const unsigned int* __restrict__ idx,
    const float* __restrict__ weights,
    unsigned int m,
    unsigned int hidden_dim) {
    const unsigned int col = blockIdx.x * 256u + threadIdx.x;
    const unsigned int row = blockIdx.y;
    if (row >= m || col >= hidden_dim) return;
    const unsigned int dst_row = idx[row];
    const float w = weights[row];
    const unsigned long long s_off = static_cast<unsigned long long>(row) * hidden_dim + col;
    const unsigned long long d_off = static_cast<unsigned long long>(dst_row) * hidden_dim + col;
    const float val = bf16_to_f32(acc[d_off]) + bf16_to_f32(src[s_off]) * w;
    acc[d_off] = f32_to_bf16_rn(val);
}

extern "C" __global__ void weighted_index_add_f16(
    unsigned short* __restrict__ acc,
    const unsigned short* __restrict__ src,
    const unsigned int* __restrict__ idx,
    const float* __restrict__ weights,
    unsigned int m,
    unsigned int hidden_dim) {
    const unsigned int col = blockIdx.x * 256u + threadIdx.x;
    const unsigned int row = blockIdx.y;
    if (row >= m || col >= hidden_dim) return;
    const unsigned int dst_row = idx[row];
    const float w = weights[row];
    const unsigned long long s_off = static_cast<unsigned long long>(row) * hidden_dim + col;
    const unsigned long long d_off = static_cast<unsigned long long>(dst_row) * hidden_dim + col;
    const float val = f16_to_f32(acc[d_off]) + f16_to_f32(src[s_off]) * w;
    acc[d_off] = f32_to_f16_rn(val);
}

extern "C" __global__ void weighted_index_add_f32(
    float* __restrict__ acc,
    const float* __restrict__ src,
    const unsigned int* __restrict__ idx,
    const float* __restrict__ weights,
    unsigned int m,
    unsigned int hidden_dim) {
    const unsigned int col = blockIdx.x * 256u + threadIdx.x;
    const unsigned int row = blockIdx.y;
    if (row >= m || col >= hidden_dim) return;
    const unsigned int dst_row = idx[row];
    const float w = weights[row];
    const unsigned long long s_off = static_cast<unsigned long long>(row) * hidden_dim + col;
    const unsigned long long d_off = static_cast<unsigned long long>(dst_row) * hidden_dim + col;
    acc[d_off] += src[s_off] * w;
}
"#;

static MOE_SCATTER_PTX: OnceLock<std::result::Result<String, String>> = OnceLock::new();
static MOE_SCATTER_WARNED: OnceLock<()> = OnceLock::new();

fn moe_scatter_ptx() -> Option<&'static str> {
    let res = MOE_SCATTER_PTX.get_or_init(|| {
        let opts = CompileOptions {
            arch: Some("sm_70"),
            ..Default::default()
        };
        compile_ptx_with_opts(MOE_SCATTER_CUDA_SRC, opts)
            .map(|ptx| ptx.to_src())
            .map_err(|e| format!("{e:?}"))
    });
    match res {
        Ok(src) => Some(src.as_str()),
        Err(err) => {
            MOE_SCATTER_WARNED.get_or_init(|| {
                eprintln!(
                    "[MoE CUDA] NVRTC scatter compile unavailable ({err}), falling back to index_add"
                );
            });
            None
        }
    }
}

/// Performs in-place `acc[idx[row]] += src[row] * weights[row]` on CUDA for unique token rows.
///
/// `acc` must be contiguous `[n_tok, hidden_dim]` (`BF16`/`F16`/`F32`), `src` `[m, hidden_dim]`
/// of matching dtype, `idx` contiguous `U32 [m]`, and `weights` contiguous `F32 [m]`.
/// Returns `Ok(true)` if the fused kernel executed, or `Ok(false)` to let caller fall back.
pub fn try_weighted_index_add_inplace(
    acc: &mut Tensor,
    idx: &Tensor,
    src: &Tensor,
    weights: &Tensor,
) -> Result<bool> {
    let Device::Cuda(cuda_dev) = acc.device() else {
        return Ok(false);
    };
    if !src.device().same_device(acc.device())
        || !idx.device().same_device(acc.device())
        || !weights.device().same_device(acc.device())
    {
        return Ok(false);
    }
    if acc.id() == src.id() {
        candle_core::bail!("try_weighted_index_add_inplace: acc and src cannot alias");
    }
    if acc.dtype() != src.dtype()
        || idx.dtype() != DType::U32
        || weights.dtype() != DType::F32
        || !acc.is_contiguous()
        || !src.is_contiguous()
        || !idx.is_contiguous()
        || !weights.is_contiguous()
    {
        return Ok(false);
    }
    let (_n_tok, hidden_dim) = acc.dims2()?;
    let (m, src_h) = src.dims2()?;
    let m_idx = idx.dim(0)?;
    let m_w = weights.dim(0)?;
    if src_h != hidden_dim || m != m_idx || m != m_w {
        candle_core::bail!(
            "weighted_index_add shape mismatch: acc=[_, {hidden_dim}] src=[{m}, {src_h}] idx=[{m_idx}] w=[{m_w}]"
        );
    }
    if m == 0 || hidden_dim == 0 {
        return Ok(true);
    }
    let dtype = acc.dtype();
    let kernel_name = match dtype {
        DType::BF16 => "weighted_index_add_bf16",
        DType::F16 => "weighted_index_add_f16",
        DType::F32 => "weighted_index_add_f32",
        _ => return Ok(false),
    };
    let Some(ptx_src) = moe_scatter_ptx() else {
        return Ok(false);
    };
    let Ok(func) = cuda_dev.get_or_load_custom_func(kernel_name, MOE_SCATTER_MODULE_NAME, ptx_src)
    else {
        return Ok(false);
    };

    let (acc_st, acc_lo) = acc.storage_and_layout();
    let (src_st, src_lo) = src.storage_and_layout();
    if std::ptr::eq(&*acc_st as *const _, &*src_st as *const _) {
        candle_core::bail!("try_weighted_index_add_inplace: acc and src cannot share storage");
    }
    let (idx_st, idx_lo) = idx.storage_and_layout();
    let (w_st, w_lo) = weights.storage_and_layout();
    if acc_lo.start_offset() != 0
        || src_lo.start_offset() != 0
        || idx_lo.start_offset() != 0
        || w_lo.start_offset() != 0
    {
        return Ok(false);
    }
    let (
        Storage::Cuda(acc_cs),
        Storage::Cuda(src_cs),
        Storage::Cuda(idx_cs),
        Storage::Cuda(w_cs),
    ) = (&*acc_st, &*src_st, &*idx_st, &*w_st)
    else {
        return Ok(false);
    };

    let idx_slice = idx_cs.as_cuda_slice::<u32>()?;
    let w_slice = w_cs.as_cuda_slice::<f32>()?;
    let m_u32 = m as u32;
    let h_u32 = hidden_dim as u32;
    let cfg = LaunchConfig {
        grid_dim: (hidden_dim.div_ceil(256) as u32, m as u32, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };

    match dtype {
        DType::BF16 => {
            let acc_slice = acc_cs.as_cuda_slice::<bf16>()?;
            let src_slice = src_cs.as_cuda_slice::<bf16>()?;
            let mut builder = func.builder();
            builder.arg(acc_slice);
            builder.arg(src_slice);
            builder.arg(idx_slice);
            builder.arg(w_slice);
            builder.arg(&m_u32);
            builder.arg(&h_u32);
            unsafe { builder.launch(cfg).w() }?;
        }
        DType::F16 => {
            let acc_slice = acc_cs.as_cuda_slice::<f16>()?;
            let src_slice = src_cs.as_cuda_slice::<f16>()?;
            let mut builder = func.builder();
            builder.arg(acc_slice);
            builder.arg(src_slice);
            builder.arg(idx_slice);
            builder.arg(w_slice);
            builder.arg(&m_u32);
            builder.arg(&h_u32);
            unsafe { builder.launch(cfg).w() }?;
        }
        DType::F32 => {
            let acc_slice = acc_cs.as_cuda_slice::<f32>()?;
            let src_slice = src_cs.as_cuda_slice::<f32>()?;
            let mut builder = func.builder();
            builder.arg(acc_slice);
            builder.arg(src_slice);
            builder.arg(idx_slice);
            builder.arg(w_slice);
            builder.arg(&m_u32);
            builder.arg(&h_u32);
            unsafe { builder.launch(cfg).w() }?;
        }
        _ => return Ok(false),
    }

    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda_weighted_index_add_matches_reference() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        let n_tok = 9usize;
        let m = 5usize;
        let hidden_dim = 300usize;
        let idx_host = vec![7u32, 1, 4, 0, 8];
        let w_host = vec![0.35f32, 0.80, -0.25, 1.15, 0.50];

        let mut acc_host = vec![0.0f32; n_tok * hidden_dim];
        let mut src_host = vec![0.0f32; m * hidden_dim];
        for (i, v) in acc_host.iter_mut().enumerate() {
            *v = ((i * 17 % 97) as f32 - 48.0) * 0.03125;
        }
        for (i, v) in src_host.iter_mut().enumerate() {
            *v = ((i * 29 % 89) as f32 - 44.0) * 0.0625;
        }

        let mut ref_host = acc_host.clone();
        for (row, (&dst_row, &w)) in idx_host.iter().zip(w_host.iter()).enumerate() {
            let s = &src_host[row * hidden_dim..(row + 1) * hidden_dim];
            let d = &mut ref_host[dst_row as usize * hidden_dim..(dst_row as usize + 1) * hidden_dim];
            for c in 0..hidden_dim {
                d[c] += s[c] * w;
            }
        }

        let idx_dev = Tensor::from_slice(&idx_host, m, &dev)?;
        let w_dev = Tensor::from_slice(&w_host, m, &dev)?;

        for (dtype, tol) in [(DType::BF16, 1.5e-2f32), (DType::F16, 5e-3), (DType::F32, 1e-5)] {
            let mut acc_dev = Tensor::from_slice(&acc_host, (n_tok, hidden_dim), &dev)?
                .to_dtype(dtype)?;
            let src_dev = Tensor::from_slice(&src_host, (m, hidden_dim), &dev)?
                .to_dtype(dtype)?;
            let used = try_weighted_index_add_inplace(&mut acc_dev, &idx_dev, &src_dev, &w_dev)?;
            assert!(used, "expected CUDA weighted_index_add kernel for {dtype:?}");
            let got = acc_dev.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let max_err = got
                .iter()
                .zip(ref_host.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            println!("  [CUDA Weighted Index-Add] dtype={dtype:?} max_err={max_err:.3e}");
            assert!(max_err < tol, "dtype={dtype:?} max_err={max_err} >= {tol}");
        }
        Ok(())
    }

    #[test]
    fn cuda_pack_int4_bf16_matches_cpu() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        if !supports_direct_int4_cuda(&dev) {
            return Ok(());
        }
        let h_kv = 4usize;
        let n_mid = 19usize;
        let cap = 256usize;
        let mut seed = 777123u64;
        let mut rand_bf16 = |len: usize| -> Vec<bf16> {
            (0..len)
                .map(|i| {
                    if i / D == 7 {
                        return bf16::ZERO;
                    }
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let f = (((seed >> 33) as f32 / 2147483648.0) - 1.0) * 3.0;
                    bf16::from_f32(f)
                })
                .collect()
        };
        let k_host = rand_bf16(h_kv * n_mid * D);
        let v_host = rand_bf16(h_kv * n_mid * D);
        let k_dev = Tensor::from_slice(&k_host, (1, h_kv, n_mid, D), &dev)?;
        let v_dev = Tensor::from_slice(&v_host, (1, h_kv, n_mid, D), &dev)?;

        let mut staging = CudaMiddleStaging::default();
        let layer_tag = 0xCAFEusize;
        assert!(staging.begin_deferred_layer(
            layer_tag,
            1,
            h_kv,
            0,
            cap,
            n_mid,
            &[],
            &[],
            &[],
            &[],
            &dev,
        )?);
        assert!(try_pack_middle_kv_bf16_cuda(
            &k_dev,
            &v_dev,
            h_kv,
            n_mid,
            layer_tag,
            1,
            &mut staging
        )?);

        let mut got_kp = vec![0u8; h_kv * cap * PACKED];
        let mut got_vp = vec![0u8; h_kv * cap * PACKED];
        let mut got_ks = vec![0.0f32; h_kv * cap];
        let mut got_vs = vec![0.0f32; h_kv * cap];
        let flushed = staging.flush_deferred_layer(
            layer_tag,
            1,
            &mut got_kp,
            &mut got_ks,
            &mut got_vp,
            &mut got_vs,
            cap,
            &dev,
        )?;
        assert_eq!(flushed, Some((0, n_mid)));

        let mut max_sc_err = 0.0f32;
        let mut max_deq_err = 0.0f32;
        let mut got_d = [0.0f32; D];
        let mut cpu_d = [0.0f32; D];
        for h in 0..h_kv {
            for t in 0..n_mid {
                let soff = (h * n_mid + t) * D;
                let (cpk, csk) = crate::cache::pack_int4_split_half_bf16(&k_host[soff..soff + D]);
                let (cpv, csv) = crate::cache::pack_int4_split_half_bf16(&v_host[soff..soff + D]);
                let idx = h * cap + t;
                max_sc_err = max_sc_err
                    .max((got_ks[idx] - csk).abs())
                    .max((got_vs[idx] - csv).abs());
                if csk == 0.0 {
                    assert!(got_kp[idx * PACKED..(idx + 1) * PACKED].iter().all(|&b| b == 0x77));
                }
                crate::cache::dequant_int4_split_half_one(
                    &got_kp[idx * PACKED..(idx + 1) * PACKED],
                    got_ks[idx],
                    &mut got_d,
                );
                crate::cache::dequant_int4_split_half_one(&cpk, csk, &mut cpu_d);
                for j in 0..D {
                    max_deq_err = max_deq_err.max((got_d[j] - cpu_d[j]).abs());
                }
                crate::cache::dequant_int4_split_half_one(
                    &got_vp[idx * PACKED..(idx + 1) * PACKED],
                    got_vs[idx],
                    &mut got_d,
                );
                crate::cache::dequant_int4_split_half_one(&cpv, csv, &mut cpu_d);
                for j in 0..D {
                    max_deq_err = max_deq_err.max((got_d[j] - cpu_d[j]).abs());
                }
            }
        }
        assert!(max_sc_err < 1e-6, "scale mismatch {max_sc_err:.3e}");
        assert!(max_deq_err < 1e-4, "deq mismatch {max_deq_err:.3e}");
        Ok(())
    }

    #[test]
    fn cuda_online_softmax_merge_bf16_matches_reference() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        if !supports_direct_int4_cuda(&dev) {
            return Ok(());
        }
        let h_q = 16usize;
        let q_len = 37usize;
        let mut seed = 555666u64;
        let mut rvec = |len: usize, scale: f32, off: f32| -> Vec<f32> {
            (0..len)
                .map(|_| {
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (((seed >> 33) as f32 / 2147483648.0) - 1.0) * scale + off
                })
                .collect()
        };
        let o1 = Tensor::from_slice(&rvec(h_q * q_len * D, 1.5, 0.0), (h_q, q_len, D), &dev)?;
        let o2 = Tensor::from_slice(&rvec(h_q * q_len * D, 1.5, 0.0), (h_q, q_len, D), &dev)?;
        let m1 = Tensor::from_slice(&rvec(h_q * q_len, 4.0, -1.0), (h_q, q_len), &dev)?;
        let m2 = Tensor::from_slice(&rvec(h_q * q_len, 4.0, -1.0), (h_q, q_len), &dev)?;
        let l1 = Tensor::from_slice(&rvec(h_q * q_len, 5.0, 6.0), (h_q, q_len), &dev)?;
        let l2 = Tensor::from_slice(&rvec(h_q * q_len, 5.0, 6.0), (h_q, q_len), &dev)?;

        let got = try_online_softmax_merge_bf16_cuda(&o1, &m1, &l1, &o2, &m2, &l2)?
            .expect("SM80 online_softmax_merge_bf16 expected");
        let (exp_o, _, _) = crate::cache::online_softmax_merge_tensor(&o1, &m1, &l1, &o2, &m2, &l2)?;
        let exp_bf16 = exp_o.to_dtype(DType::BF16)?;

        let diff = (&got.to_dtype(DType::F32)? - &exp_bf16.to_dtype(DType::F32)?)?
            .abs()?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let max_err = diff.into_iter().fold(0.0f32, f32::max);
        assert!(max_err < 1e-2, "online_softmax_merge_bf16 max_err={max_err:.3e}");
        Ok(())
    }

    #[test]
    fn cuda_prefill_middle_bf16_q_matches_f32() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        if !supports_direct_int4_cuda(&dev) {
            return Ok(());
        }
        let h_q = 16usize;
        let h_kv = 2usize;
        let q_len = 41usize;
        let mid_len = 130usize;
        let mid_cap = 256usize;
        let attn_scale = 1.0f32 / (D as f32).sqrt();
        let mut seed = 987654u64;
        let mut rvec = |len: usize, scale: f32| -> Vec<f32> {
            (0..len)
                .map(|_| {
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (((seed >> 33) as f32 / 2147483648.0) - 1.0) * scale
                })
                .collect()
        };
        let q_bf16: Vec<bf16> = rvec(h_q * q_len * D, 0.5)
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let q_t_bf16 = Tensor::from_slice(&q_bf16, (h_q, q_len, D), &dev)?;
        let q_t_f32 = q_t_bf16.to_dtype(DType::F32)?;

        let mut kp = vec![0u8; h_kv * mid_cap * PACKED];
        let mut vp = vec![0u8; h_kv * mid_cap * PACKED];
        let mut ks = vec![0.0f32; h_kv * mid_cap];
        let mut vs = vec![0.0f32; h_kv * mid_cap];
        let kv_raw = rvec(h_kv * mid_len * D * 2, 1.0);
        for h in 0..h_kv {
            for t in 0..mid_len {
                let idx = h * mid_cap + t;
                let off_k = (h * mid_len + t) * D;
                let off_v = h_kv * mid_len * D + off_k;
                let (pk, sk) = crate::cache::pack_int4_split_half_one(&kv_raw[off_k..off_k + D]);
                let (pv, sv) = crate::cache::pack_int4_split_half_one(&kv_raw[off_v..off_v + D]);
                kp[idx * PACKED..(idx + 1) * PACKED].copy_from_slice(&pk);
                vp[idx * PACKED..(idx + 1) * PACKED].copy_from_slice(&pv);
                ks[idx] = sk;
                vs[idx] = sv;
            }
        }

        let mut st_f32 = CudaMiddleStaging::default();
        let (o_f32, m_f32, l_f32) = try_prefill_middle_int4_cuda(
            &q_t_f32, &kp, &ks, &vp, &vs, h_q, h_kv, q_len, mid_len, mid_cap, 0x11, 1, attn_scale,
            &mut st_f32,
        )?
        .expect("f32 kernel");

        let mut st_bf16 = CudaMiddleStaging::default();
        let (o_b, m_b, l_b) = try_prefill_middle_int4_cuda_bf16(
            &q_t_bf16, &kp, &ks, &vp, &vs, h_q, h_kv, q_len, mid_len, mid_cap, 0x22, 1, attn_scale,
            &mut st_bf16,
        )?
        .expect("bf16 kernel");

        let max_o = (&o_b - &o_f32)?.abs()?.flatten_all()?.to_vec1::<f32>()?.into_iter().fold(0.0f32, f32::max);
        let max_m = (&m_b - &m_f32)?.abs()?.flatten_all()?.to_vec1::<f32>()?.into_iter().fold(0.0f32, f32::max);
        let max_l = (&l_b - &l_f32)?.abs()?.flatten_all()?.to_vec1::<f32>()?.into_iter().fold(0.0f32, f32::max);
        assert!(max_o < 2e-2, "max_o={max_o:.3e}");
        assert!(max_m < 2e-2, "max_m={max_m:.3e}");
        assert!(max_l < 1e-1, "max_l={max_l:.3e}");
        Ok(())
    }

    #[test]
    fn cuda_pack_int4_f16_and_f32_matches_cpu() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        if !supports_direct_int4_cuda(&dev) {
            return Ok(());
        }
        let h_kv = 3usize;
        let n_mid = 15usize;
        let cap = 256usize;
        let mut seed = 112233u64;
        let mut rand_f32 = |len: usize| -> Vec<f32> {
            (0..len)
                .map(|i| {
                    if i / D == 5 {
                        return 0.0;
                    }
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (((seed >> 33) as f32 / 2147483648.0) - 1.0) * 2.5
                })
                .collect()
        };
        let k_f32 = rand_f32(h_kv * n_mid * D);
        let v_f32 = rand_f32(h_kv * n_mid * D);

        for dtype in [DType::F16, DType::F32] {
            let k_dev = Tensor::from_slice(&k_f32, (1, h_kv, n_mid, D), &dev)?.to_dtype(dtype)?;
            let v_dev = Tensor::from_slice(&v_f32, (1, h_kv, n_mid, D), &dev)?.to_dtype(dtype)?;
            let mut staging = CudaMiddleStaging::default();
            let layer_tag = 0xBEEFusize;
            assert!(staging.begin_deferred_layer(
                layer_tag, 1, h_kv, 0, cap, n_mid, &[], &[], &[], &[], &dev
            )?);
            assert!(try_pack_middle_kv_cuda(
                &k_dev, &v_dev, h_kv, n_mid, layer_tag, 1, &mut staging
            )?);

            let mut got_kp = vec![0u8; h_kv * cap * PACKED];
            let mut got_vp = vec![0u8; h_kv * cap * PACKED];
            let mut got_ks = vec![0.0f32; h_kv * cap];
            let mut got_vs = vec![0.0f32; h_kv * cap];
            let flushed = staging.flush_deferred_layer(
                layer_tag, 1, &mut got_kp, &mut got_ks, &mut got_vp, &mut got_vs, cap, &dev
            )?;
            assert_eq!(flushed, Some((0, n_mid)));

            let k_cpu_ref = k_dev.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let v_cpu_ref = v_dev.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let mut got_d = [0.0f32; D];
            let mut cpu_d = [0.0f32; D];
            for h in 0..h_kv {
                for t in 0..n_mid {
                    let soff = (h * n_mid + t) * D;
                    let (cpk, csk) = crate::cache::pack_int4_split_half_one(&k_cpu_ref[soff..soff + D]);
                    let (cpv, csv) = crate::cache::pack_int4_split_half_one(&v_cpu_ref[soff..soff + D]);
                    let idx = h * cap + t;
                    assert!((got_ks[idx] - csk).abs() < 1e-5);
                    assert!((got_vs[idx] - csv).abs() < 1e-5);
                    crate::cache::dequant_int4_split_half_one(&got_kp[idx * PACKED..(idx + 1) * PACKED], got_ks[idx], &mut got_d);
                    crate::cache::dequant_int4_split_half_one(&cpk, csk, &mut cpu_d);
                    for j in 0..D {
                        assert!((got_d[j] - cpu_d[j]).abs() < 1e-4);
                    }
                    crate::cache::dequant_int4_split_half_one(&got_vp[idx * PACKED..(idx + 1) * PACKED], got_vs[idx], &mut got_d);
                    crate::cache::dequant_int4_split_half_one(&cpv, csv, &mut cpu_d);
                    for j in 0..D {
                        assert!((got_d[j] - cpu_d[j]).abs() < 1e-4);
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn cuda_online_softmax_merge_f16_and_f32_matches_reference() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        if !supports_direct_int4_cuda(&dev) {
            return Ok(());
        }
        let h_q = 12usize;
        let q_len = 29usize;
        let mut seed = 445566u64;
        let mut rvec = |len: usize, scale: f32, off: f32| -> Vec<f32> {
            (0..len)
                .map(|_| {
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (((seed >> 33) as f32 / 2147483648.0) - 1.0) * scale + off
                })
                .collect()
        };
        let o1 = Tensor::from_slice(&rvec(h_q * q_len * D, 1.5, 0.0), (h_q, q_len, D), &dev)?;
        let o2 = Tensor::from_slice(&rvec(h_q * q_len * D, 1.5, 0.0), (h_q, q_len, D), &dev)?;
        let m1 = Tensor::from_slice(&rvec(h_q * q_len, 4.0, -1.0), (h_q, q_len), &dev)?;
        let m2 = Tensor::from_slice(&rvec(h_q * q_len, 4.0, -1.0), (h_q, q_len), &dev)?;
        let l1 = Tensor::from_slice(&rvec(h_q * q_len, 5.0, 6.0), (h_q, q_len), &dev)?;
        let l2 = Tensor::from_slice(&rvec(h_q * q_len, 5.0, 6.0), (h_q, q_len), &dev)?;
        let (exp_o, _, _) = crate::cache::online_softmax_merge_tensor(&o1, &m1, &l1, &o2, &m2, &l2)?;

        for (dt, tol) in [(DType::F16, 5e-3f32), (DType::F32, 1e-5)] {
            let got = try_online_softmax_merge_cuda(&o1, &m1, &l1, &o2, &m2, &l2, dt)?
                .expect("universal merge expected");
            assert_eq!(got.dtype(), dt);
            let diff = (&got.to_dtype(DType::F32)? - &exp_o.to_dtype(dt)?.to_dtype(DType::F32)?)?
                .abs()?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let max_err = diff.into_iter().fold(0.0f32, f32::max);
            assert!(max_err < tol, "dt={dt:?} max_err={max_err:.3e}");
        }
        Ok(())
    }

    #[test]
    fn cuda_prefill_middle_generic_f16_and_group24_matches_reference() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        if !supports_direct_int4_cuda(&dev) {
            return Ok(());
        }
        let h_kv = 2usize;
        let group = 24usize; // > 16 to verify arbitrary GQA group via generic path
        let h_q = h_kv * group;
        let q_len = 13usize; // non-multiple of 8 warps
        let mid_len = 75usize; // non-multiple of 32 TILE_K
        let mid_cap = 256usize;
        let attn_scale = 1.0f32 / (D as f32).sqrt();
        let mut seed = 314159u64;
        let mut rvec = |len: usize, scale: f32| -> Vec<f32> {
            (0..len)
                .map(|_| {
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (((seed >> 33) as f32 / 2147483648.0) - 1.0) * scale
                })
                .collect()
        };

        let q_host = rvec(h_q * q_len * D, 0.5);
        let q_f16 = Tensor::from_slice(&q_host, (h_q, q_len, D), &dev)?.to_dtype(DType::F16)?;
        let q_f32_from_f16 = q_f16.to_dtype(DType::F32)?;

        let mut kp = vec![0u8; h_kv * mid_cap * PACKED];
        let mut vp = vec![0u8; h_kv * mid_cap * PACKED];
        let mut ks = vec![0.0f32; h_kv * mid_cap];
        let mut vs = vec![0.0f32; h_kv * mid_cap];
        let mut kd = vec![0.0f32; h_kv * mid_len * D];
        let mut vd = vec![0.0f32; h_kv * mid_len * D];
        let kv_raw = rvec(h_kv * mid_len * D * 2, 1.0);
        for h in 0..h_kv {
            for t in 0..mid_len {
                let idx = h * mid_cap + t;
                let off_k = (h * mid_len + t) * D;
                let off_v = h_kv * mid_len * D + off_k;
                let (pk, sk) = crate::cache::pack_int4_split_half_one(&kv_raw[off_k..off_k + D]);
                let (pv, sv) = crate::cache::pack_int4_split_half_one(&kv_raw[off_v..off_v + D]);
                kp[idx * PACKED..(idx + 1) * PACKED].copy_from_slice(&pk);
                vp[idx * PACKED..(idx + 1) * PACKED].copy_from_slice(&pv);
                ks[idx] = sk;
                vs[idx] = sv;
                crate::cache::dequant_int4_split_half_one(&pk, sk, &mut kd[off_k..off_k + D]);
                crate::cache::dequant_int4_split_half_one(&pv, sv, &mut vd[off_k..off_k + D]);
            }
        }

        // Reference via Tensor matmul on dequantized K/V
        let q_3d = q_f32_from_f16.reshape((h_kv, group * q_len, D))?;
        let k_t = Tensor::from_slice(&kd, (h_kv, mid_len, D), &dev)?;
        let v_t = Tensor::from_slice(&vd, (h_kv, mid_len, D), &dev)?;
        let sc = (q_3d.matmul(&k_t.t()?)? * (attn_scale as f64))?.reshape((h_q, q_len, mid_len))?;
        let ref_m = sc.max(2)?;
        let p = sc.broadcast_sub(&ref_m.unsqueeze(2)?)?.exp()?;
        let ref_l = p.sum(2)?;
        let ref_o = p
            .reshape((h_kv, group * q_len, mid_len))?
            .matmul(&v_t)?
            .reshape((h_q, q_len, D))?
            .broadcast_div(&ref_l.unsqueeze(2)?)?;

        let mut st = CudaMiddleStaging::default();
        let (got_o, got_m, got_l) = try_prefill_middle_int4_cuda_any(
            &q_f16, &kp, &ks, &vp, &vs, h_q, h_kv, q_len, mid_len, mid_cap, 0x77, 1, attn_scale, &mut st
        )?
        .expect("generic F16/group=24 kernel expected");

        let max_o = (&got_o - &ref_o)?.abs()?.flatten_all()?.to_vec1::<f32>()?.into_iter().fold(0.0f32, f32::max);
        let max_m = (&got_m - &ref_m)?.abs()?.flatten_all()?.to_vec1::<f32>()?.into_iter().fold(0.0f32, f32::max);
        let max_l = (&got_l - &ref_l)?.abs()?.flatten_all()?.to_vec1::<f32>()?.into_iter().fold(0.0f32, f32::max);
        assert!(max_o < 2e-3, "max_o={max_o:.3e}");
        assert!(max_m < 2e-3, "max_m={max_m:.3e}");
        assert!(max_l < 1e-2, "max_l={max_l:.3e}");
        Ok(())
    }
}
