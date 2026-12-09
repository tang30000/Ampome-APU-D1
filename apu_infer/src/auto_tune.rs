//! Hardware-probed and model-geometry-driven adaptive resource planner for `apu_infer`.
//!
//! Replaces fixed GPU/model constants with formula-based sizing across GPUs, OSes
//! (Windows WDDM vs Linux), host RAM sizes, and transformer/MoE architectures.

use candle_core::Device;

#[derive(Debug, Clone)]
pub struct HardwareProfile {
    pub gpu_free_mb: Option<usize>,
    pub gpu_total_mb: Option<usize>,
    pub gpu_sm_major: Option<i32>,
    pub gpu_sm_minor: Option<i32>,
    pub gpu_sm_count: Option<i32>,
    pub is_windows: bool,
    pub host_avail_mb: Option<usize>,
    pub host_total_mb: Option<usize>,
    pub logical_cpus: usize,
}

#[derive(Debug, Clone)]
pub struct ModelGeometry {
    pub n_layers: usize,
    pub n_head: usize,
    pub n_kv_head: usize,
    pub head_dim: usize,
    pub hidden_dim: usize,
    pub act_dtype_bytes: usize,
    pub has_moe: bool,
    pub num_experts_per_tok: usize,
    pub expert_bytes: usize,
    pub apu_offload: bool,
    pub has_draft: bool,
    pub target_ctx_hint: usize,
}

pub fn gpu_free_total_mb(device: &Device) -> Option<(usize, usize)> {
    #[cfg(feature = "cuda")]
    if let Device::Cuda(cuda_dev) = device {
        let _ = cuda_dev.cuda_stream().context().bind_to_thread();
        if let Ok((free, total)) = candle_core::cuda_backend::cudarc::driver::result::mem_get_info()
        {
            return Some((free / (1024 * 1024), total / (1024 * 1024)));
        }
    }
    let _ = device;
    None
}

pub fn gpu_sm_info(device: &Device) -> Option<(i32, i32, i32)> {
    #[cfg(feature = "cuda")]
    if let Device::Cuda(cuda_dev) = device {
        use candle_core::cuda_backend::cudarc::driver::{result::device::get_attribute, sys};
        let cu_dev = cuda_dev.cuda_stream().context().cu_device();
        let major = unsafe {
            get_attribute(
                cu_dev,
                sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
            )
        }
        .ok()?;
        let minor = unsafe {
            get_attribute(
                cu_dev,
                sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
            )
        }
        .ok()?;
        let sm_count = unsafe {
            get_attribute(
                cu_dev,
                sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
            )
        }
        .unwrap_or(1);
        return Some((major, minor, sm_count));
    }
    let _ = device;
    None
}

#[cfg(windows)]
pub fn host_avail_total_mb() -> Option<(usize, usize)> {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    }
    let mut ms = std::mem::MaybeUninit::<MemoryStatusEx>::zeroed();
    unsafe {
        (*ms.as_mut_ptr()).dw_length = std::mem::size_of::<MemoryStatusEx>() as u32;
        if GlobalMemoryStatusEx(ms.as_mut_ptr()) != 0 {
            let ms = ms.assume_init();
            return Some((
                (ms.ull_avail_phys / (1024 * 1024)) as usize,
                (ms.ull_total_phys / (1024 * 1024)) as usize,
            ));
        }
    }
    None
}

#[cfg(unix)]
pub fn host_avail_total_mb() -> Option<(usize, usize)> {
    let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
    let mut avail_kb = None;
    let mut total_kb = None;
    for line in meminfo.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kb = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<usize>().ok());
        } else if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kb = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<usize>().ok());
        }
    }
    match (avail_kb, total_kb) {
        (Some(a), Some(t)) => Some((a / 1024, t / 1024)),
        _ => None,
    }
}

#[cfg(not(any(windows, unix)))]
pub fn host_avail_total_mb() -> Option<(usize, usize)> {
    None
}

impl HardwareProfile {
    pub fn probe(device: &Device) -> Self {
        let (gpu_free_mb, gpu_total_mb) = match gpu_free_total_mb(device) {
            Some((f, t)) => (Some(f), Some(t)),
            None => (None, None),
        };
        let (gpu_sm_major, gpu_sm_minor, gpu_sm_count) = match gpu_sm_info(device) {
            Some((maj, min, sm)) => (Some(maj), Some(min), Some(sm)),
            None => (None, None, None),
        };
        let (host_avail_mb, host_total_mb) = match host_avail_total_mb() {
            Some((a, t)) => (Some(a), Some(t)),
            None => (None, None),
        };
        let logical_cpus = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        Self {
            gpu_free_mb,
            gpu_total_mb,
            gpu_sm_major,
            gpu_sm_minor,
            gpu_sm_count,
            is_windows: cfg!(windows),
            host_avail_mb,
            host_total_mb,
            logical_cpus,
        }
    }
}

pub fn compute_prefill_h_budget_bytes(hw: &HardwareProfile) -> usize {
    if let Some(total_mb) = hw.gpu_total_mb {
        let mut mb = (total_mb * 12 / 1000).clamp(32, 256);
        if let Some(free_mb) = hw.gpu_free_mb {
            if free_mb > 0 {
                mb = mb.min((free_mb / 10).max(24));
            }
        }
        mb * 1024 * 1024
    } else {
        let mb = hw
            .host_avail_mb
            .map(|a| (a / 64).clamp(32, 256))
            .unwrap_or(32);
        mb * 1024 * 1024
    }
}

pub fn compute_prefill_qkv_window(
    hw: &HardwareProfile,
    model: &ModelGeometry,
    chunk_sz: usize,
) -> usize {
    let chunk_sz = chunk_sz.max(1);
    let Some(total_mb) = hw.gpu_total_mb else {
        return chunk_sz;
    };
    let win_budget_bytes = ((total_mb * 8 / 1000).clamp(24, 128)) * 1024 * 1024;
    let elems_per_tok = model.hidden_dim
        + 2 * model.n_head * model.head_dim
        + 2 * model.n_kv_head * model.head_dim;
    let bytes_per_tok = elems_per_tok.saturating_mul(model.act_dtype_bytes.max(2)).max(1);
    let raw = win_budget_bytes / bytes_per_tok;
    let aligned = (raw / chunk_sz).max(1) * chunk_sz;
    aligned.clamp(chunk_sz, 4096usize.max(chunk_sz))
}

pub fn compute_attn_score_budget_bytes(hw: &HardwareProfile) -> usize {
    if let Some(total_mb) = hw.gpu_total_mb {
        ((total_mb * 11 / 1000).clamp(32, 128)) * 1024 * 1024
    } else {
        64 * 1024 * 1024
    }
}

pub fn compute_attn_tile_k(h_q: usize, q_len: usize, score_budget_bytes: usize) -> usize {
    let denom = h_q.max(1).saturating_mul(q_len.max(1));
    let max_elems = (score_budget_bytes / 4).max(256);
    let raw = (max_elems / denom).clamp(256, 4096);
    (raw / 256).max(1) * 256
}

pub fn compute_middle_fallback_tile(
    h_q: usize,
    h_kv: usize,
    q_len: usize,
    head_dim: usize,
    kv_elem_bytes: usize,
    score_budget_bytes: usize,
) -> usize {
    let tile_scores = compute_attn_tile_k(h_q, q_len, score_budget_bytes);
    let kv_budget_bytes = (score_budget_bytes * 3 / 8).clamp(16 * 1024 * 1024, 48 * 1024 * 1024);
    let per_tok_kv = (2 * h_kv.max(1) * head_dim.max(1) * kv_elem_bytes.max(2)).max(1);
    let raw_kv = (kv_budget_bytes / per_tok_kv).clamp(256, 4096);
    let tile_kv = (raw_kv / 256).max(1) * 256;
    tile_scores.min(tile_kv).clamp(256, 4096)
}

pub fn compute_startup_vram_reserve_mb(hw: &HardwareProfile, model: &ModelGeometry) -> usize {
    let total_mb = hw.gpu_total_mb.unwrap_or(8192);
    let free_mb = hw.gpu_free_mb.unwrap_or(total_mb);

    let os_margin_mb = if hw.is_windows {
        (total_mb * 65 / 1000).clamp(256, 640)
    } else {
        (total_mb * 30 / 1000).clamp(128, 384)
    };

    let ctx_est = model.target_ctx_hint.clamp(4096, 32768);
    let edge_layers = if model.apu_offload && model.n_layers >= 3 {
        2
    } else {
        model.n_layers.max(1)
    };
    let sandwich_layers = model.n_layers.saturating_sub(edge_layers);
    let dt = model.act_dtype_bytes.max(2);
    let edge_kv_bytes = edge_layers
        .saturating_mul(2)
        .saturating_mul(model.n_kv_head)
        .saturating_mul(model.head_dim)
        .saturating_mul(dt)
        .saturating_mul(ctx_est);
    let sandwich_kv_bytes = sandwich_layers
        .saturating_mul(2)
        .saturating_mul(model.n_kv_head)
        .saturating_mul(model.head_dim)
        .saturating_mul(dt)
        .saturating_mul(160);
    let draft_mb = if model.has_draft {
        (total_mb / 64).clamp(64, 256)
    } else {
        0
    };
    let raw_kv_mb = (edge_kv_bytes + sandwich_kv_bytes).div_ceil(1024 * 1024) + draft_mb;
    let kv_cap_pct = if model.apu_offload { 25 } else { 35 };
    let kv_reserve_mb = raw_kv_mb.min((free_mb * kv_cap_pct) / 100);

    let h_budget_mb = compute_prefill_h_budget_bytes(hw) / (1024 * 1024);
    let qkv_win_mb = (total_mb * 6 / 1000).clamp(16, 96);
    let attn_tile_mb = compute_attn_score_budget_bytes(hw) / (1024 * 1024);
    let cublas_graph_mb = (total_mb * 25 / 1000).clamp(96, 320);

    let transient_moe_mb = if model.has_moe && model.expert_bytes > 0 {
        let slots = model.num_experts_per_tok.clamp(2, 16) * 2;
        slots.saturating_mul(model.expert_bytes).div_ceil(1024 * 1024)
    } else {
        0
    };

    let deferred_int4_mb = if model.apu_offload {
        let row_bytes = (model.head_dim / 2) + 4;
        (2 * model.n_kv_head * ctx_est * row_bytes).div_ceil(1024 * 1024)
    } else {
        0
    };

    let frag_slack_mb = (total_mb * 30 / 1000).clamp(96, 384);

    os_margin_mb
        + kv_reserve_mb
        + 2 * h_budget_mb
        + qkv_win_mb
        + attn_tile_mb
        + cublas_graph_mb
        + transient_moe_mb
        + deferred_int4_mb
        + frag_slack_mb
}

pub fn compute_post_prefill_vram_reserve_mb(
    hw: &HardwareProfile,
    model: &ModelGeometry,
    multi_turn: bool,
) -> usize {
    if multi_turn {
        return compute_startup_vram_reserve_mb(hw, model);
    }
    let total_mb = hw.gpu_total_mb.unwrap_or(8192);
    let os_margin_mb = if hw.is_windows {
        (total_mb * 35 / 1000).clamp(160, 384)
    } else {
        (total_mb * 15 / 1000).clamp(96, 256)
    };
    let decode_ws_mb = (total_mb * 20 / 1000).clamp(96, 256);
    let transient_moe_mb = if model.has_moe && model.expert_bytes > 0 {
        model
            .num_experts_per_tok
            .clamp(2, 16)
            .saturating_mul(model.expert_bytes)
            .div_ceil(1024 * 1024)
    } else {
        0
    };
    let edge_layers = if model.apu_offload && model.n_layers >= 3 {
        2
    } else {
        model.n_layers.max(1)
    };
    let dt = model.act_dtype_bytes.max(2);
    let decode_kv_growth_mb = (edge_layers
        .saturating_mul(2)
        .saturating_mul(model.n_kv_head)
        .saturating_mul(model.head_dim)
        .saturating_mul(dt)
        .saturating_mul(1024))
    .div_ceil(1024 * 1024)
    .min(128);
    let frag_slack_mb = (total_mb * 15 / 1000).clamp(64, 192);

    os_margin_mb + decode_ws_mb + transient_moe_mb + decode_kv_growth_mb + frag_slack_mb
}

pub fn compute_auto_moe_budgets(
    hw: &HardwareProfile,
    model: &ModelGeometry,
    explicit_gpu: Option<usize>,
    explicit_ram: Option<usize>,
) -> (usize, usize) {
    let gpu_mb = if let Some(v) = explicit_gpu {
        v
    } else if let Some(free_mb) = hw.gpu_free_mb {
        let reserve_mb = compute_startup_vram_reserve_mb(hw, model);
        free_mb.saturating_sub(reserve_mb)
    } else {
        0
    };

    let ram_mb = if let Some(v) = explicit_ram {
        v
    } else if let (Some(avail_mb), Some(total_mb)) = (hw.host_avail_mb, hw.host_total_mb) {
        let os_reserve = (total_mb / 8).clamp(1024, 4096);
        let usable = avail_mb.saturating_sub(os_reserve);
        let budget = (usable * 85) / 100;
        if budget >= 512 {
            budget
        } else {
            (avail_mb / 2).min(1024)
        }
    } else {
        2048
    };

    (gpu_mb, ram_mb)
}

pub fn compute_prefetch_workers(logical_cpus: usize) -> usize {
    (logical_cpus / 4).clamp(2, 4)
}

pub fn compute_prefetch_topk(num_experts_per_tok: usize) -> usize {
    (num_experts_per_tok / 2).clamp(1, num_experts_per_tok.max(1))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_hw(total_mb: usize, free_mb: usize, is_windows: bool, cpus: usize) -> HardwareProfile {
        HardwareProfile {
            gpu_free_mb: Some(free_mb),
            gpu_total_mb: Some(total_mb),
            gpu_sm_major: Some(8),
            gpu_sm_minor: Some(6),
            gpu_sm_count: Some(30),
            is_windows,
            host_avail_mb: Some(12000),
            host_total_mb: Some(16384),
            logical_cpus: cpus,
        }
    }

    fn qwen30b_geom(apu_offload: bool, ctx_hint: usize) -> ModelGeometry {
        ModelGeometry {
            n_layers: 48,
            n_head: 32,
            n_kv_head: 4,
            head_dim: 128,
            hidden_dim: 2048,
            act_dtype_bytes: 2,
            has_moe: true,
            num_experts_per_tok: 8,
            expert_bytes: 2_120_000,
            apu_offload,
            has_draft: false,
            target_ctx_hint: ctx_hint,
        }
    }

    #[test]
    fn adaptive_reserves_scale_with_vram_os_and_model() {
        let rtx3060_win = mk_hw(6144, 4800, true, 16);
        let rtx3060_lin = mk_hw(6144, 4800, false, 16);
        let gtx4gb_win = mk_hw(4096, 3100, true, 8);
        let rtx4090_lin = mk_hw(24576, 22000, false, 32);

        let g30b = qwen30b_geom(true, 16928);
        let r_3060_win = compute_startup_vram_reserve_mb(&rtx3060_win, &g30b);
        let r_3060_lin = compute_startup_vram_reserve_mb(&rtx3060_lin, &g30b);
        let r_4gb_win = compute_startup_vram_reserve_mb(&gtx4gb_win, &g30b);
        let r_4090_lin = compute_startup_vram_reserve_mb(&rtx4090_lin, &g30b);

        assert!(
            (950..=1250).contains(&r_3060_win),
            "r_3060_win={r_3060_win}"
        );
        assert!(r_3060_lin < r_3060_win, "Linux should need less OS slack than Windows");
        assert!(r_4gb_win < r_3060_win, "4GB GPU reserve should scale down");
        assert!(r_4090_lin > r_3060_lin, "24GB GPU gives bigger scratch/workspace budget");

        let post_single = compute_post_prefill_vram_reserve_mb(&rtx3060_win, &g30b, false);
        let post_multi = compute_post_prefill_vram_reserve_mb(&rtx3060_win, &g30b, true);
        assert!((380..=520).contains(&post_single), "post_single={post_single}");
        assert_eq!(post_multi, r_3060_win);
    }

    #[test]
    fn adaptive_window_and_tiles_bound_head_and_width_models() {
        let hw6 = mk_hw(6144, 4800, true, 16);
        let hw24 = mk_hw(24576, 22000, false, 32);

        let g30b = qwen30b_geom(true, 8192);
        let win_30b = compute_prefill_qkv_window(&hw6, &g30b, 256);
        assert_eq!(win_30b, 2048);

        let llama70b = ModelGeometry {
            n_layers: 80,
            n_head: 64,
            n_kv_head: 8,
            head_dim: 128,
            hidden_dim: 8192,
            act_dtype_bytes: 2,
            has_moe: false,
            num_experts_per_tok: 0,
            expert_bytes: 0,
            apu_offload: true,
            has_draft: false,
            target_ctx_hint: 8192,
        };
        let win_70b = compute_prefill_qkv_window(&hw6, &llama70b, 256);
        assert!(win_70b < win_30b && win_70b >= 256 && win_70b % 256 == 0);
        let win_70b_24 = compute_prefill_qkv_window(&hw24, &llama70b, 256);
        assert!(win_70b_24 > win_70b);

        let budget6 = compute_attn_score_budget_bytes(&hw6);
        let t_32_256 = compute_attn_tile_k(32, 256, budget6);
        let t_32_512 = compute_attn_tile_k(32, 512, budget6);
        let t_96_256 = compute_attn_tile_k(96, 256, budget6);
        assert_eq!(t_32_256, 2048);
        assert_eq!(t_32_512, 1024);
        assert!(t_96_256 <= 512);
        assert!(t_96_256 % 256 == 0);

        let fb_small = compute_middle_fallback_tile(32, 2, 256, 128, 2, budget6);
        let fb_large = compute_middle_fallback_tile(64, 8, 256, 128, 2, budget6);
        assert!(fb_small >= fb_large);
    }

    #[test]
    fn adaptive_prefetch_and_host_budgets() {
        assert_eq!(compute_prefetch_workers(4), 2);
        assert_eq!(compute_prefetch_workers(8), 2);
        assert_eq!(compute_prefetch_workers(16), 4);
        assert_eq!(compute_prefetch_workers(32), 4);

        assert_eq!(compute_prefetch_topk(2), 1);
        assert_eq!(compute_prefetch_topk(6), 3);
        assert_eq!(compute_prefetch_topk(8), 4);

        let cpu_hw = HardwareProfile {
            gpu_free_mb: None,
            gpu_total_mb: None,
            gpu_sm_major: None,
            gpu_sm_minor: None,
            gpu_sm_count: None,
            is_windows: false,
            host_avail_mb: Some(16384),
            host_total_mb: Some(32768),
            logical_cpus: 16,
        };
        let g = qwen30b_geom(false, 8192);
        let (gpu_b, ram_b) = compute_auto_moe_budgets(&cpu_hw, &g, None, None);
        assert_eq!(gpu_b, 0);
        assert!(ram_b > 8000);
        assert_eq!(compute_auto_moe_budgets(&cpu_hw, &g, Some(1500), Some(4000)), (1500, 4000));
    }
}
