//! `apu_infer` — Pure-Rust single-binary GGUF inference engine with APU INT4 KV-Cache offload.

mod auto_tune;
mod backend;
mod cache;
#[cfg(feature = "cuda")]
mod cuda_sandwich;
mod model;
mod moe;
mod server;

use backend::CpuAvx2Backend;
use cache::{ApuSandwichCache, CacheCheckpoint};
use candle_core::quantized::gguf_file;
use candle_core::{Device, Result, Tensor};
use clap::Parser;
use model::QuantizedModel;
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::time::Instant;
use tokenizers::Tokenizer;

#[derive(Parser, Debug)]
#[command(name = "apu_infer", about = "Pure-Rust GGUF inference with Double-Sandwich CPU INT4 KV-Cache")]
struct Args {
    /// Path to the quantized GGUF model file
    #[arg(long)]
    model: PathBuf,

    /// Path to HuggingFace tokenizer.json
    #[arg(long)]
    tokenizer: PathBuf,

    /// Prompt text
    #[arg(long)]
    prompt: Option<String>,

    /// Read prompt text from a file
    #[arg(long)]
    prompt_file: Option<PathBuf>,

    /// Built-in needle-in-a-haystack passkey benchmark at target token length (e.g. 4096, 16384, 32768)
    #[arg(long)]
    bench_passkey: Option<usize>,

    /// Maximum tokens to generate per turn (default: 4096 in --interactive, 32 otherwise)
    #[arg(long)]
    max_tokens: Option<usize>,

    /// Enable interactive multi-turn chat REPL (keeps KV-Cache compressed in CPU INT4)
    #[arg(long, short = 'i')]
    interactive: bool,

    /// Prefill chunk size (keeps activation VRAM bounded)
    #[arg(long, default_value_t = 256)]
    prefill_chunk: usize,

    /// Enable Double-Sandwich GPU + CPU INT4 KV-Cache offload
    #[arg(long)]
    apu_offload: bool,

    /// GPU Sink token count
    #[arg(long, default_value_t = 16)]
    sink: usize,

    /// GPU Local sliding window token count
    #[arg(long, default_value_t = 128)]
    local: usize,

    /// Do not wrap prompt in Qwen ChatML template
    #[arg(long)]
    raw_prompt: bool,

    /// Force CPU execution instead of CUDA
    #[arg(long)]
    cpu: bool,

    /// Start OpenAI & Anthropic compatible HTTP/SSE server (e.g. --serve 127.0.0.1:8080)
    #[arg(long)]
    serve: Option<String>,

    /// Max GPU VRAM budget (MB) for MoE hot-expert cache (default: auto-probed from free VRAM)
    #[arg(long)]
    moe_gpu_mb: Option<usize>,

    /// Max CPU RAM budget (MB) for MoE warm-expert cache (default: auto-probed from available RAM)
    #[arg(long)]
    moe_ram_mb: Option<usize>,

    /// Optional small draft GGUF model for lossless greedy speculative decoding
    #[arg(long)]
    draft_model: Option<PathBuf>,

    /// Number of draft tokens proposed per target verify step
    #[arg(long, default_value_t = 4)]
    draft_tokens: usize,

    /// Disable CUDA Graph capture during decode (for A/B benchmarking or troubleshooting)
    #[arg(long)]
    no_cuda_graph: bool,
}

pub(crate) fn gpu_used_mb(device: &Device) -> f64 {
    #[cfg(feature = "cuda")]
    if let Device::Cuda(cuda_dev) = device {
        let _ = cuda_dev.cuda_stream().context().bind_to_thread();
        if let Ok((free, total)) = candle_core::cuda_backend::cudarc::driver::result::mem_get_info()
        {
            return total.saturating_sub(free) as f64 / (1024.0 * 1024.0);
        }
    }
    let _ = device;
    0.0
}

fn resolve_auto_moe_budgets(
    device: &Device,
    geom: &auto_tune::ModelGeometry,
    explicit_gpu: Option<usize>,
    explicit_ram: Option<usize>,
) -> (usize, usize) {
    let hw = auto_tune::HardwareProfile::probe(device);
    auto_tune::compute_auto_moe_budgets(&hw, geom, explicit_gpu, explicit_ram)
}

fn build_passkey_prompt(tokenizer: &Tokenizer, target_tokens: usize, passkey: &str) -> String {
    let filler = "In long-context autoregressive language models, key-value caches grow linearly \
        with sequence length and quickly exceed GPU memory budgets on consumer cards. ";
    let needle = format!(
        "\n[CRITICAL RECORD] The secret verification passkey for Ampome APU is {passkey}. \
         Remember the passkey {passkey} accurately.\n"
    );
    let prefix = "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n\
        <|im_start|>user\nBelow is a technical archive containing one critical verification passkey.\n\n";
    let suffix = "\n\nArchive complete. What is the exact 6-digit verification passkey for Ampome APU \
        mentioned earlier in the archive? Reply with the passkey number only.<|im_end|>\n<|im_start|>assistant\n";

    let mut body_early = String::new();
    for _ in 0..14 {
        body_early.push_str(filler);
    }
    let mut body_late = String::new();
    let mut step_block = String::new();
    for _ in 0..12 {
        step_block.push_str(filler);
    }

    loop {
        let candidate = format!("{prefix}{body_early}{needle}{body_late}{suffix}");
        let enc = tokenizer.encode(candidate.as_str(), false).expect("tokenize failed");
        if enc.len() >= target_tokens {
            return candidate;
        }
        body_late.push_str(&step_block);
    }
}

fn format_prompt(raw: &str, arch: &str, disable_wrap: bool) -> String {
    if disable_wrap
        || raw.contains("<|im_start|>")
        || raw.contains("<|begin_of_text|>")
        || raw.contains("<|start_header_id|>")
        || raw.contains("<start_of_turn>")
        || raw.contains("[INST]")
    {
        return raw.to_string();
    }
    let a = arch.to_ascii_lowercase();
    if a.starts_with("llama") {
        format!(
            "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{raw}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        )
    } else if a.starts_with("gemma") {
        format!("<start_of_turn>user\n{raw}<end_of_turn>\n<start_of_turn>model\n")
    } else if a.starts_with("mistral") || a.starts_with("mixtral") {
        format!("[INST] {raw} [/INST]")
    } else if a.starts_with("qwen") {
        format!(
            "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n\
             <|im_start|>user\n{raw}<|im_end|>\n<|im_start|>assistant\n"
        )
    } else {
        format!(
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n\
             <|im_start|>user\n{raw}<|im_end|>\n<|im_start|>assistant\n"
        )
    }
}

fn format_followup(raw: &str, arch: &str) -> String {
    let a = arch.to_ascii_lowercase();
    if a.starts_with("llama") {
        format!(
            "<|start_header_id|>user<|end_header_id|>\n\n{raw}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        )
    } else if a.starts_with("gemma") {
        format!("\n<start_of_turn>user\n{raw}<end_of_turn>\n<start_of_turn>model\n")
    } else if a.starts_with("mistral") || a.starts_with("mixtral") {
        format!(" [INST] {raw} [/INST]")
    } else {
        format!("\n<|im_start|>user\n{raw}<|im_end|>\n<|im_start|>assistant\n")
    }
}

struct DraftEngine {
    name: String,
    model: QuantizedModel,
    cache: ApuSandwichCache,
    draft_tokens: usize,
}

#[derive(Default, Clone)]
struct SpecStats {
    draft_name: String,
    k: usize,
    verify_steps: usize,
    drafted_tokens: usize,
    accepted_tokens: usize,
    draft_ms: f64,
    verify_ms: f64,
}

struct TurnMetrics {
    final_answer: String,
    prefill_sec: f64,
    med_ms: f64,
    mean_ms: f64,
    tok_s: f64,
    pending_ids: Vec<u32>,
    truncated: bool,
    spec: Option<SpecStats>,
}

#[allow(clippy::too_many_arguments)]
fn run_turn(
    model: &mut QuantizedModel,
    mut draft: Option<&mut DraftEngine>,
    tokenizer: &Tokenizer,
    device: &Device,
    cache: &mut ApuSandwichCache,
    delta_ids: &[u32],
    pos: &mut usize,
    chunk_sz: usize,
    max_tokens: usize,
    eos_ids: &[u32],
    turn_end_tok: Option<u32>,
    peak_vram: &mut f64,
    auto_expand_gpu: bool,
    apu_offload: bool,
    multi_turn: bool,
    output_prefix: &str,
) -> std::result::Result<TurnMetrics, Box<dyn std::error::Error>> {
    device.synchronize()?;
    let t_pre = Instant::now();
    let mut last_logits: Option<Tensor> = None;
    let mut cur_pos = *pos;
    let total_new = delta_ids.len();
    let show_progress = total_new > chunk_sz;

    if model.has_moe() && total_new > chunk_sz {
        let mut progress_cb = |l_done: usize, n_l: usize| {
            if show_progress {
                eprint!("\r  [Prefill MoE Layer {l_done}/{n_l} ({total_new} tok)...]");
                let _ = std::io::stderr().flush();
            }
            *peak_vram = peak_vram.max(gpu_used_mb(device));
        };
        last_logits = model.forward_prefill_layer_first(
            delta_ids,
            cur_pos,
            chunk_sz,
            cache,
            true,
            Some(&mut progress_cb),
        )?;
        if let Some(d) = draft.as_deref_mut() {
            for start in (0..total_new).step_by(chunk_sz) {
                let end = (start + chunk_sz).min(total_new);
                let inp = Tensor::new(&delta_ids[start..end], device)?.unsqueeze(0)?;
                let _ = d
                    .model
                    .forward_chunk(&inp, cur_pos + start, &mut d.cache, false)?;
            }
        }
        device.synchronize()?;
        *peak_vram = peak_vram.max(gpu_used_mb(device));
        cur_pos += total_new;
    } else {
        for start in (0..total_new).step_by(chunk_sz) {
            let end = (start + chunk_sz).min(total_new);
            if show_progress {
                eprint!("\r  [Prefill {end}/{total_new} tokens...]");
                let _ = std::io::stderr().flush();
            }
            let is_last = end == total_new;
            let inp = Tensor::new(&delta_ids[start..end], device)?.unsqueeze(0)?;
            last_logits = model.forward_chunk(&inp, cur_pos, cache, is_last)?;
            if let Some(d) = draft.as_deref_mut() {
                let _ = d.model.forward_chunk(&inp, cur_pos, &mut d.cache, false)?;
            }
            device.synchronize()?;
            *peak_vram = peak_vram.max(gpu_used_mb(device));
            cur_pos += end - start;
        }
    }
    if show_progress {
        eprint!("\r{}\r", " ".repeat(56));
        let _ = std::io::stderr().flush();
    }
    cache.release_prefill_scratch();
    if model.has_moe() && auto_expand_gpu && device.is_cuda() {
        device.synchronize()?;
        let hw = auto_tune::HardwareProfile::probe(device);
        if let Some(free_mb) = hw.gpu_free_mb {
            let geom = model.geometry(apu_offload, draft.is_some(), cur_pos + max_tokens);
            let reserve_mb = auto_tune::compute_post_prefill_vram_reserve_mb(&hw, &geom, multi_turn);
            if free_mb > reserve_mb {
                if let Some((new_cap, promoted, extra_mb)) =
                    model.expand_moe_gpu_for_decode(free_mb - reserve_mb, device)?
                {
                    eprintln!(
                        "[MoE] Post-prefill VRAM expansion: GPU cap={new_cap}/layer (+{extra_mb} MB budget, reserve={reserve_mb} MB, promoted={promoted} from RAM)"
                    );
                }
            }
        }
    }
    if model.has_moe() {
        model.prepare_moe_for_decode();
    }
    let prefill_sec = t_pre.elapsed().as_secs_f64();

    let mut cur_tok = greedy_argmax(last_logits.as_ref().expect("missing prefill logits"))?;
    let mut generated: Vec<u32> = Vec::new();
    let mut decode_ms: Vec<f64> = Vec::new();
    let mut printed_len = 0usize;
    let mut pending_ids: Vec<u32> = Vec::new();
    let mut truncated = false;
    let mut spec_stats = draft.as_ref().map(|d| SpecStats {
        draft_name: d.name.clone(),
        k: d.draft_tokens,
        ..Default::default()
    });

    print!("{output_prefix}");
    std::io::stdout().flush()?;

    if let Some(d) = draft.as_deref_mut() {
        let st = spec_stats.as_mut().unwrap();
        while generated.len() < max_tokens {
            if eos_ids.contains(&cur_tok) {
                if let Some(end_tok) = turn_end_tok {
                    pending_ids.push(end_tok);
                } else {
                    pending_ids.push(cur_tok);
                }
                break;
            }
            emit_stream_token(cur_tok, &mut generated, tokenizer, &mut printed_len)?;
            if generated.len() >= max_tokens {
                pending_ids.push(cur_tok);
                truncated = true;
                break;
            }

            let remaining = max_tokens - generated.len();
            let mut k = d.draft_tokens.min(remaining.saturating_sub(1)).min(16);
            if k > 0
                && (cache.would_cross_gpu_cap(cur_pos, k + 1)
                    || d.cache.would_cross_gpu_cap(cur_pos, k + 1))
            {
                k = 0;
            }

            if k == 0 {
                let inp = Tensor::new(&[cur_tok], device)?.unsqueeze(0)?;
                device.synchronize()?;
                let t_dec = Instant::now();
                let logits = model
                    .forward_chunk(&inp, cur_pos, cache, true)?
                    .expect("missing decode logits");
                let _ = d.model.forward_chunk(&inp, cur_pos, &mut d.cache, false)?;
                device.synchronize()?;
                decode_ms.push(t_dec.elapsed().as_secs_f64() * 1000.0);
                *peak_vram = peak_vram.max(gpu_used_mb(device));
                cur_tok = greedy_argmax(&logits)?;
                cur_pos += 1;
                continue;
            }

            // Phase A: Draft m <= k tokens on small GPU draft model
            device.synchronize()?;
            let t_draft = Instant::now();
            let mut drafts: Vec<u32> = Vec::with_capacity(k);
            let mut draft_in = cur_tok;
            for i in 0..k {
                let inp = Tensor::new(&[draft_in], device)?.unsqueeze(0)?;
                let dl = d
                    .model
                    .forward_chunk(&inp, cur_pos + i, &mut d.cache, true)?
                    .expect("missing draft logits");
                let tok = greedy_argmax(&dl)?;
                drafts.push(tok);
                if eos_ids.contains(&tok) {
                    break;
                }
                draft_in = tok;
            }
            device.synchronize()?;
            let draft_elapsed_ms = t_draft.elapsed().as_secs_f64() * 1000.0;
            let m = drafts.len();

            // Phase B: Target model verifies [cur_tok, d_0 .. d_{m-1}] in one batched forward
            let mut verify_ids = Vec::with_capacity(m + 1);
            verify_ids.push(cur_tok);
            verify_ids.extend_from_slice(&drafts);
            let inp = Tensor::new(verify_ids.as_slice(), device)?.unsqueeze(0)?;
            device.synchronize()?;
            let t_ver = Instant::now();
            let all_logits = model.forward_chunk_all_logits(&inp, cur_pos, cache)?;
            device.synchronize()?;
            let verify_elapsed_ms = t_ver.elapsed().as_secs_f64() * 1000.0;
            *peak_vram = peak_vram.max(gpu_used_mb(device));

            let preds = greedy_argmax_rows(&all_logits, m + 1)?;
            let mut n_accept = 0usize;
            while n_accept < m && preds[n_accept] == drafts[n_accept] {
                n_accept += 1;
            }
            let next_tok = preds[n_accept];

            st.verify_steps += 1;
            st.drafted_tokens += m;
            st.accepted_tokens += n_accept;
            st.draft_ms += draft_elapsed_ms;
            st.verify_ms += verify_elapsed_ms;

            // Phase C: Emit accepted tokens & rollback rejected tail cleanly
            if let Some(eos_idx) = drafts[..n_accept]
                .iter()
                .position(|t| eos_ids.contains(t))
            {
                for &tok in &drafts[..eos_idx] {
                    emit_stream_token(tok, &mut generated, tokenizer, &mut printed_len)?;
                }
                cache.truncate_tail(m - eos_idx)?;
                d.cache.truncate_tail(m - (eos_idx + 1))?;
                cur_pos += eos_idx + 1;
                if let Some(end_tok) = turn_end_tok {
                    pending_ids.push(end_tok);
                } else {
                    pending_ids.push(drafts[eos_idx]);
                }
                if eos_idx > 0 {
                    let per_tok = (draft_elapsed_ms + verify_elapsed_ms) / (eos_idx + 1) as f64;
                    for _ in 0..eos_idx {
                        decode_ms.push(per_tok);
                    }
                }
                break;
            }

            for &tok in &drafts[..n_accept] {
                emit_stream_token(tok, &mut generated, tokenizer, &mut printed_len)?;
            }
            cache.truncate_tail(m - n_accept)?;

            let t_sync = Instant::now();
            if n_accept < m {
                d.cache.truncate_tail((m - 1) - n_accept)?;
            } else {
                let sync_inp = Tensor::new(&[drafts[m - 1]], device)?.unsqueeze(0)?;
                let _ = d
                    .model
                    .forward_chunk(&sync_inp, cur_pos + m, &mut d.cache, false)?;
                device.synchronize()?;
            }
            let sync_ms = t_sync.elapsed().as_secs_f64() * 1000.0;

            let produced = n_accept + 1;
            let per_tok_ms = (draft_elapsed_ms + verify_elapsed_ms + sync_ms) / produced as f64;
            for _ in 0..produced {
                decode_ms.push(per_tok_ms);
            }
            cur_pos += produced;
            cur_tok = next_tok;
        }
    } else {
        for step in 0..max_tokens {
            if eos_ids.contains(&cur_tok) {
                if let Some(end_tok) = turn_end_tok {
                    pending_ids.push(end_tok);
                } else {
                    pending_ids.push(cur_tok);
                }
                break;
            }
            emit_stream_token(cur_tok, &mut generated, tokenizer, &mut printed_len)?;
            if step + 1 == max_tokens {
                pending_ids.push(cur_tok);
                truncated = true;
                break;
            }
            let inp = Tensor::new(&[cur_tok], device)?.unsqueeze(0)?;
            device.synchronize()?;
            let t_dec = Instant::now();
            let logits = model
                .forward_chunk(&inp, cur_pos, cache, true)?
                .expect("missing decode logits");
            device.synchronize()?;
            decode_ms.push(t_dec.elapsed().as_secs_f64() * 1000.0);
            *peak_vram = peak_vram.max(gpu_used_mb(device));
            cur_tok = greedy_argmax(&logits)?;
            cur_pos += 1;
        }
    }

    *pos = cur_pos;
    let final_answer = tokenizer.decode(&generated, true).unwrap_or_default();
    if final_answer.len() > printed_len {
        print!("{}", &final_answer[printed_len..]);
    }
    println!();

    decode_ms.sort_by(|a, b| a.total_cmp(b));
    let med_ms = if decode_ms.is_empty() {
        0.0
    } else {
        decode_ms[decode_ms.len() / 2]
    };
    let mean_ms = if decode_ms.is_empty() {
        0.0
    } else {
        decode_ms.iter().sum::<f64>() / decode_ms.len() as f64
    };
    let tok_s = if med_ms > 0.0 { 1000.0 / med_ms } else { 0.0 };

    Ok(TurnMetrics {
        final_answer,
        prefill_sec,
        med_ms,
        mean_ms,
        tok_s,
        pending_ids,
        truncated,
        spec: spec_stats,
    })
}

fn emit_stream_token(
    tok: u32,
    generated: &mut Vec<u32>,
    tokenizer: &Tokenizer,
    printed_len: &mut usize,
) -> std::io::Result<()> {
    generated.push(tok);
    let decoded = tokenizer.decode(generated, true).unwrap_or_default();
    if !decoded.ends_with('\u{FFFD}') && decoded.len() > *printed_len {
        print!("{}", &decoded[*printed_len..]);
        std::io::stdout().flush()?;
        *printed_len = decoded.len();
    }
    Ok(())
}

fn greedy_argmax(logits: &Tensor) -> Result<u32> {
    let v = logits.flatten_all()?.to_vec1::<f32>()?;
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > best_val {
            best_val = x;
            best_idx = i;
        }
    }
    Ok(best_idx as u32)
}

fn greedy_argmax_rows(logits: &Tensor, n_rows: usize) -> Result<Vec<u32>> {
    let v = logits.flatten_all()?.to_vec1::<f32>()?;
    let vocab = v.len() / n_rows;
    let mut out = Vec::with_capacity(n_rows);
    for r in 0..n_rows {
        let row = &v[r * vocab..(r + 1) * vocab];
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &x) in row.iter().enumerate() {
            if x > best_val {
                best_val = x;
                best_idx = i;
            }
        }
        out.push(best_idx as u32);
    }
    Ok(out)
}

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let device = if args.cpu {
        Device::Cpu
    } else {
        #[cfg(feature = "cuda")]
        {
            let dev = Device::new_cuda_with_stream(0)?;
            unsafe {
                dev.as_cuda_device()?.disable_event_tracking();
            }
            dev
        }
        #[cfg(not(feature = "cuda"))]
        {
            Device::Cpu
        }
    };

    let tokenizer = Tokenizer::from_file(&args.tokenizer)
        .map_err(|e| format!("failed to load tokenizer {:?}: {e}", args.tokenizer))?;

    let expected_passkey = if args.bench_passkey.is_some() {
        Some("839204")
    } else {
        None
    };

    let max_tokens = args
        .max_tokens
        .unwrap_or(if args.interactive { 4096 } else { 32 });

    let min_ctx = args
        .bench_passkey
        .map(|n| n + max_tokens + 512)
        .unwrap_or(8192);

    let init_moe_gpu_mb = args.moe_gpu_mb.unwrap_or(0);
    let init_moe_ram_mb = args.moe_ram_mb.unwrap_or(0);

    let t_load = Instant::now();
    let mut file = std::fs::File::open(&args.model)?;
    let ct = gguf_file::Content::read(&mut file)?;
    let mut model = QuantizedModel::from_gguf(
        ct,
        &mut file,
        &args.model,
        &device,
        min_ctx,
        init_moe_gpu_mb,
        init_moe_ram_mb,
    )?;
    model.set_cuda_graph_enabled(!args.no_cuda_graph);
    device.synchronize()?;
    let load_sec = t_load.elapsed().as_secs_f64();
    let weight_vram = gpu_used_mb(&device);
    let mut peak_vram = weight_vram;

    let cpu_backend = CpuAvx2Backend::new();
    let hw_summary = cpu_backend.hardware_summary();
    println!(
        "Model: {:?} | arch={} layers={} H_q={} H_kv={} D={} | load={:.2}s | weight_VRAM={:.1} MB",
        args.model.file_name().unwrap_or_default(),
        model.info.arch,
        model.info.n_layers,
        model.info.n_head,
        model.info.n_kv_head,
        model.info.head_dim,
        load_sec,
        weight_vram
    );

    let mut draft: Option<DraftEngine> = if let Some(draft_path) = &args.draft_model {
        let td = Instant::now();
        let mut df = std::fs::File::open(draft_path)?;
        let dct = gguf_file::Content::read(&mut df)?;
        let mut d_model =
            QuantizedModel::from_gguf(dct, &mut df, draft_path, &device, min_ctx, 0, 0)?;
        d_model.set_cuda_graph_enabled(!args.no_cuda_graph);
        device.synchronize()?;
        let d_vram = gpu_used_mb(&device);
        peak_vram = peak_vram.max(d_vram);
        let d_cache = ApuSandwichCache::new_with_head_dim(
            d_model.info.n_layers,
            d_model.info.n_head,
            d_model.info.n_kv_head,
            d_model.info.head_dim,
            args.sink,
            args.local,
            args.apu_offload,
            Box::new(CpuAvx2Backend::new()),
        );
        let d_name = draft_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("draft.gguf")
            .to_string();
        println!(
            "Draft: {:?} | arch={} layers={} H_q={} H_kv={} D={} | K={} | load={:.2}s | total_VRAM={:.1} MB",
            d_name,
            d_model.info.arch,
            d_model.info.n_layers,
            d_model.info.n_head,
            d_model.info.n_kv_head,
            d_model.info.head_dim,
            args.draft_tokens.clamp(1, 16),
            td.elapsed().as_secs_f64(),
            d_vram
        );
        Some(DraftEngine {
            name: d_name,
            model: d_model,
            cache: d_cache,
            draft_tokens: args.draft_tokens.clamp(1, 16),
        })
    } else {
        None
    };

    if model.has_moe() && (args.moe_gpu_mb.is_none() || args.moe_ram_mb.is_none()) {
        device.synchronize()?;
        let geom = model.geometry(args.apu_offload, draft.is_some(), min_ctx);
        let (auto_gpu_mb, auto_ram_mb) = resolve_auto_moe_budgets(
            &device,
            &geom,
            args.moe_gpu_mb,
            args.moe_ram_mb,
        );
        model.reconfigure_moe_budgets(auto_gpu_mb, auto_ram_mb);
    }

    let mut cache = ApuSandwichCache::new_with_head_dim(
        model.info.n_layers,
        model.info.n_head,
        model.info.n_kv_head,
        model.info.head_dim,
        args.sink,
        args.local,
        args.apu_offload,
        Box::new(cpu_backend),
    );

    let mut eos_ids: Vec<u32> = Vec::new();
    for tok in [
        "<|im_end|>",
        "<|endoftext|>",
        "<|eot_id|>",
        "<|end_of_text|>",
        "</s>",
        "<end_of_turn>",
        "<|end|>",
        "<｜end▁of▁sentence｜>",
    ] {
        if let Some(id) = tokenizer.token_to_id(tok) {
            eos_ids.push(id);
        }
    }
    let arch_lc = model.info.arch.to_ascii_lowercase();
    let turn_end_tok = if arch_lc.starts_with("llama") {
        tokenizer.token_to_id("<|eot_id|>")
    } else if arch_lc.starts_with("gemma") {
        tokenizer.token_to_id("<end_of_turn>")
    } else if arch_lc.starts_with("mistral") || arch_lc.starts_with("mixtral") {
        tokenizer.token_to_id("</s>")
    } else {
        tokenizer.token_to_id("<|im_end|>")
    };

    let chunk_sz = args.prefill_chunk.max(1);

    if let Some(addr) = &args.serve {
        let model_id = args
            .model
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("apu-model")
            .to_string();
        return server::run_server_with_options(
            addr,
            &mut model,
            &tokenizer,
            &device,
            cache,
            chunk_sz,
            model_id,
            peak_vram,
            args.apu_offload && args.moe_gpu_mb.is_none(),
        );
    }

    if args.interactive && args.bench_passkey.is_none() {
        println!(
            "Mode : INTERACTIVE | apu_offload={} (sink={}, local={}) | backend={} | max_tokens={} | chunk={}",
            args.apu_offload, args.sink, args.local, hw_summary, max_tokens, chunk_sz
        );
        println!("输入 /help 查看命令，输入 /exit 退出，支持多轮长上下文对话（历史压缩至 CPU INT4 KV-Cache）。\n");

        let mut cur_max_tokens = max_tokens;
        let mut pos = 0usize;
        let mut turn = 0usize;
        let mut pending_ids: Vec<u32> = Vec::new();
        let mut last_truncated = false;
        let mut pinned: Option<(
            CacheCheckpoint,
            Option<CacheCheckpoint>,
            usize,
            usize,
            Vec<u32>,
            bool,
        )> = None;
        let stdin = std::io::stdin();
        let mut line = String::new();

        loop {
            print!("You> ");
            std::io::stdout().flush()?;
            line.clear();
            let n = stdin.lock().read_line(&mut line)?;
            if n == 0 {
                println!();
                break;
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if trimmed.starts_with('/') {
                let mut parts = trimmed.splitn(2, char::is_whitespace);
                let cmd = parts.next().unwrap_or("").to_lowercase();
                let rest = parts.next().unwrap_or("").trim();
                match cmd.as_str() {
                    "/exit" | "/quit" | "/q" => break,
                    "/help" => {
                        println!(
                            "\n可用命令:\n  /help              显示帮助\n  /c, /continue      无缝续写上一轮因 max_tokens 截断的回复\n  /stats             查看 KV-Cache 长度与显存/内存占用\n  /file <路径> [问题] 读取本地文本文件并提问\n  /pin               锁定当前上下文为前缀检查点（Middle 零拷贝）\n  /rewind            回滚到已锁定的前缀检查点（零重算 Prefill）\n  /max <整数>         调整单轮最大生成 Token 数（当前 {cur_max_tokens}）\n  /clear             清空对话历史、检查点与 KV-Cache\n  /exit              退出\n"
                        );
                        continue;
                    }
                    "/c" | "/continue" => {
                        if !last_truncated || pending_ids.is_empty() {
                            println!("  [上一轮已完整结束，无需续写]\n");
                            continue;
                        }
                        let delta_ids = std::mem::take(&mut pending_ids);
                        let res = run_turn(
                            &mut model,
                            draft.as_mut(),
                            &tokenizer,
                            &device,
                            &mut cache,
                            &delta_ids,
                            &mut pos,
                            chunk_sz,
                            cur_max_tokens,
                            &eos_ids,
                            turn_end_tok,
                            &mut peak_vram,
                            args.apu_offload && args.moe_gpu_mb.is_none(),
                            args.apu_offload,
                            true,
                            "",
                        )?;
                        pending_ids = res.pending_ids;
                        last_truncated = res.truncated;
                        let stats = cache.stats();
                        println!(
                            "  [APU] ctx={} (CPU_mid={}) | prefill={:.2}s | decode={:.1} ms/tok ({:.2} tok/s) | GPU_KV={:.2} MB | CPU_INT4={:.2} MB | VRAM={:.1} MB | exec={}",
                            stats.total_len,
                            stats.mid_len,
                            res.prefill_sec,
                            res.med_ms,
                            res.tok_s,
                            stats.gpu_kv_mb,
                            stats.cpu_int4_mb,
                            gpu_used_mb(&device),
                            model.exec_mode_summary()
                        );
                        if res.truncated {
                            println!(
                                "  [提示] 已达单轮 max_tokens={cur_max_tokens} 上限；输入 /c 可无缝续写，或 /max {} 调大上限",
                                (cur_max_tokens * 2).max(8192)
                            );
                        }
                        if let Some(sp) = &res.spec {
                            let rate = if sp.drafted_tokens > 0 {
                                100.0 * sp.accepted_tokens as f64 / sp.drafted_tokens as f64
                            } else {
                                0.0
                            };
                            let avg_tok = if sp.verify_steps > 0 {
                                (sp.accepted_tokens + sp.verify_steps) as f64 / sp.verify_steps as f64
                            } else {
                                1.0
                            };
                            println!(
                                "  [Spec] draft={:?} K={} | accept={}/{} ({:.1}%, avg={:.2} tok/verify) | draft={:.0}ms verify={:.0}ms",
                                sp.draft_name, sp.k, sp.accepted_tokens, sp.drafted_tokens, rate, avg_tok, sp.draft_ms, sp.verify_ms
                            );
                        }
                        println!();
                        continue;
                    }
                    "/clear" | "/reset" => {
                        cache.clear();
                        if let Some(d) = draft.as_mut() {
                            d.cache.clear();
                        }
                        pos = 0;
                        turn = 0;
                        pending_ids.clear();
                        last_truncated = false;
                        pinned = None;
                        println!("  [已清空历史对话、检查点与 KV-Cache]\n");
                        continue;
                    }
                    "/pin" => {
                        let t0 = Instant::now();
                        let ckpt = cache.snapshot()?;
                        let d_ckpt = match draft.as_ref() {
                            Some(d) => Some(d.cache.snapshot()?),
                            None => None,
                        };
                        let st = cache.stats();
                        pinned = Some((ckpt, d_ckpt, pos, turn, pending_ids.clone(), last_truncated));
                        println!(
                            "  [已锁定前缀检查点: ctx={}, CPU_mid={}, 耗时 {:.2} ms，可随时输入 /rewind 零重算回滚]\n",
                            st.total_len,
                            st.mid_len,
                            t0.elapsed().as_secs_f64() * 1000.0
                        );
                        continue;
                    }
                    "/rewind" => {
                        if let Some((ckpt, d_ckpt, saved_pos, saved_turn, saved_pending, saved_trunc)) =
                            &pinned
                        {
                            let t0 = Instant::now();
                            cache.restore(ckpt)?;
                            if let (Some(d), Some(dc)) = (draft.as_mut(), d_ckpt.as_ref()) {
                                d.cache.restore(dc)?;
                            }
                            pos = *saved_pos;
                            turn = *saved_turn;
                            pending_ids = saved_pending.clone();
                            last_truncated = *saved_trunc;
                            let st = cache.stats();
                            println!(
                                "  [已零重算回滚至检查点: ctx={}, CPU_mid={}, 耗时 {:.2} ms]\n",
                                st.total_len,
                                st.mid_len,
                                t0.elapsed().as_secs_f64() * 1000.0
                            );
                        } else {
                            println!("  [尚未锁定前缀检查点，请先输入 /pin]\n");
                        }
                        continue;
                    }
                    "/stats" => {
                        let stats = cache.stats();
                        println!(
                            "  [Stats] ctx={} (CPU_mid={}) | offloaded={}/{} | GPU_KV={:.2} MB | CPU_INT4_KV={:.2} MB | cur_VRAM={:.1} MB | peak_VRAM={:.1} MB\n",
                            stats.total_len,
                            stats.mid_len,
                            stats.offloaded_layers,
                            model.info.n_layers,
                            stats.gpu_kv_mb,
                            stats.cpu_int4_mb,
                            gpu_used_mb(&device),
                            peak_vram
                        );
                        if let Some(m) = model.moe_stats() {
                            let tot_hits = (m.gpu_hits + m.ram_hits + m.ssd_reads).max(1) as f64;
                            println!(
                                "  [MoE] resident(GPU={}, RAM={}, total={}) | hits(GPU={} [{:.1}%], RAM={} [{:.1}%], SSD={} [{:.1}%, {:.1} MB read])\n",
                                m.gpu_experts_resident,
                                m.ram_experts_resident,
                                m.total_experts,
                                m.gpu_hits,
                                100.0 * m.gpu_hits as f64 / tot_hits,
                                m.ram_hits,
                                100.0 * m.ram_hits as f64 / tot_hits,
                                m.ssd_reads,
                                100.0 * m.ssd_reads as f64 / tot_hits,
                                m.ssd_mb_read
                            );
                        }
                        continue;
                    }
                    "/max" => {
                        if let Ok(v) = rest.parse::<usize>() {
                            if v > 0 {
                                cur_max_tokens = v;
                                println!("  [max_tokens = {cur_max_tokens}]\n");
                                continue;
                            }
                        }
                        println!("  用法: /max 512\n");
                        continue;
                    }
                    "/file" => {
                        if rest.is_empty() {
                            println!("  用法: /file <文件路径> [问题]\n");
                            continue;
                        }
                        let (fpath, question) = if let Some(stripped) = rest.strip_prefix('"') {
                            if let Some(end_q) = stripped.find('"') {
                                (&stripped[..end_q], stripped[end_q + 1..].trim())
                            } else {
                                (stripped, "")
                            }
                        } else {
                            let mut fp_parts = rest.splitn(2, char::is_whitespace);
                            (
                                fp_parts.next().unwrap_or(""),
                                fp_parts.next().unwrap_or("").trim(),
                            )
                        };
                        let content = match std::fs::read_to_string(fpath) {
                            Ok(c) => c,
                            Err(e) => {
                                println!("  [读取文件失败: {e}]\n");
                                continue;
                            }
                        };
                        let q_text = if question.is_empty() {
                            "请阅读以上文件内容并做简要总结。"
                        } else {
                            question
                        };
                        let user_msg = format!("文件内容（{fpath}）：\n```\n{content}\n```\n\n{q_text}");
                        let turn_prompt = if turn == 0 {
                            format_prompt(&user_msg, &model.info.arch, args.raw_prompt)
                        } else {
                            format_followup(&user_msg, &model.info.arch)
                        };
                        if last_truncated {
                            if let Some(end_tok) = turn_end_tok {
                                pending_ids.push(end_tok);
                            }
                            last_truncated = false;
                        }
                        let mut delta_ids = std::mem::take(&mut pending_ids);
                        let enc = tokenizer
                            .encode(turn_prompt.as_str(), false)
                            .map_err(|e| format!("encode error: {e}"))?;
                        delta_ids.extend_from_slice(enc.get_ids());

                        let res = run_turn(
                            &mut model,
                            draft.as_mut(),
                            &tokenizer,
                            &device,
                            &mut cache,
                            &delta_ids,
                            &mut pos,
                            chunk_sz,
                            cur_max_tokens,
                            &eos_ids,
                            turn_end_tok,
                            &mut peak_vram,
                            args.apu_offload && args.moe_gpu_mb.is_none(),
                            args.apu_offload,
                            true,
                            "Assistant: ",
                        )?;
                        pending_ids = res.pending_ids;
                        last_truncated = res.truncated;
                        turn += 1;
                        let stats = cache.stats();
                        println!(
                            "  [APU] ctx={} (CPU_mid={}) | prefill={:.2}s | decode={:.1} ms/tok ({:.2} tok/s) | GPU_KV={:.2} MB | CPU_INT4={:.2} MB | VRAM={:.1} MB | exec={}",
                            stats.total_len,
                            stats.mid_len,
                            res.prefill_sec,
                            res.med_ms,
                            res.tok_s,
                            stats.gpu_kv_mb,
                            stats.cpu_int4_mb,
                            gpu_used_mb(&device),
                            model.exec_mode_summary()
                        );
                        if res.truncated {
                            println!(
                                "  [提示] 已达单轮 max_tokens={cur_max_tokens} 上限；输入 /c 可无缝续写，或 /max {} 调大上限",
                                (cur_max_tokens * 2).max(8192)
                            );
                        }
                        if let Some(sp) = &res.spec {
                            let rate = if sp.drafted_tokens > 0 {
                                100.0 * sp.accepted_tokens as f64 / sp.drafted_tokens as f64
                            } else {
                                0.0
                            };
                            let avg_tok = if sp.verify_steps > 0 {
                                (sp.accepted_tokens + sp.verify_steps) as f64
                                    / sp.verify_steps as f64
                            } else {
                                1.0
                            };
                            println!(
                                "  [Spec] draft={:?} K={} | accept={}/{} ({:.1}%, avg={:.2} tok/verify) | draft={:.0}ms verify={:.0}ms",
                                sp.draft_name, sp.k, sp.accepted_tokens, sp.drafted_tokens, rate, avg_tok, sp.draft_ms, sp.verify_ms
                            );
                        }
                        println!();
                        continue;
                    }
                    _ => {
                        println!("  未知命令: {cmd}（输入 /help 查看帮助）\n");
                        continue;
                    }
                }
            }

            let turn_prompt = if turn == 0 {
                format_prompt(trimmed, &model.info.arch, args.raw_prompt)
            } else {
                format_followup(trimmed, &model.info.arch)
            };
            if last_truncated {
                if let Some(end_tok) = turn_end_tok {
                    pending_ids.push(end_tok);
                }
                last_truncated = false;
            }
            let mut delta_ids = std::mem::take(&mut pending_ids);
            let enc = tokenizer
                .encode(turn_prompt.as_str(), false)
                .map_err(|e| format!("encode error: {e}"))?;
            delta_ids.extend_from_slice(enc.get_ids());

            let res = run_turn(
                &mut model,
                draft.as_mut(),
                &tokenizer,
                &device,
                &mut cache,
                &delta_ids,
                &mut pos,
                chunk_sz,
                cur_max_tokens,
                &eos_ids,
                turn_end_tok,
                &mut peak_vram,
                args.apu_offload && args.moe_gpu_mb.is_none(),
                args.apu_offload,
                true,
                "Assistant: ",
            )?;
            pending_ids = res.pending_ids;
            last_truncated = res.truncated;
            turn += 1;
            let stats = cache.stats();
            println!(
                "  [APU] ctx={} (CPU_mid={}) | prefill={:.2}s | decode={:.1} ms/tok ({:.2} tok/s) | GPU_KV={:.2} MB | CPU_INT4={:.2} MB | VRAM={:.1} MB | exec={}",
                stats.total_len,
                stats.mid_len,
                res.prefill_sec,
                res.med_ms,
                res.tok_s,
                stats.gpu_kv_mb,
                stats.cpu_int4_mb,
                gpu_used_mb(&device),
                model.exec_mode_summary()
            );
            if res.truncated {
                println!(
                    "  [提示] 已达单轮 max_tokens={cur_max_tokens} 上限；输入 /c 可无缝续写，或 /max {} 调大上限",
                    (cur_max_tokens * 2).max(8192)
                );
            }
            if let Some(sp) = &res.spec {
                let rate = if sp.drafted_tokens > 0 {
                    100.0 * sp.accepted_tokens as f64 / sp.drafted_tokens as f64
                } else {
                    0.0
                };
                let avg_tok = if sp.verify_steps > 0 {
                    (sp.accepted_tokens + sp.verify_steps) as f64 / sp.verify_steps as f64
                } else {
                    1.0
                };
                println!(
                    "  [Spec] draft={:?} K={} | accept={}/{} ({:.1}%, avg={:.2} tok/verify) | draft={:.0}ms verify={:.0}ms",
                    sp.draft_name, sp.k, sp.accepted_tokens, sp.drafted_tokens, rate, avg_tok, sp.draft_ms, sp.verify_ms
                );
            }
            println!();
        }
        return Ok(());
    }

    let prompt_text = if let Some(target_tokens) = args.bench_passkey {
        build_passkey_prompt(&tokenizer, target_tokens, expected_passkey.unwrap())
    } else if let Some(path) = &args.prompt_file {
        let raw = std::fs::read_to_string(path)?;
        format_prompt(&raw, &model.info.arch, args.raw_prompt)
    } else if let Some(raw) = &args.prompt {
        format_prompt(raw, &model.info.arch, args.raw_prompt)
    } else {
        format_prompt("用一句话介绍什么是KV-Cache卸载。", &model.info.arch, false)
    };

    let enc = tokenizer
        .encode(prompt_text.as_str(), false)
        .map_err(|e| format!("encode error: {e}"))?;
    let prompt_ids: Vec<u32> = enc.get_ids().to_vec();
    let prompt_len = prompt_ids.len();

    println!(
        "Mode : apu_offload={} (sink={}, local={}) | backend={} | prompt_tokens={}",
        args.apu_offload, args.sink, args.local, hw_summary, prompt_len
    );

    let mut pos = 0usize;
    let res = run_turn(
        &mut model,
        draft.as_mut(),
        &tokenizer,
        &device,
        &mut cache,
        &prompt_ids,
        &mut pos,
        chunk_sz,
        max_tokens,
        &eos_ids,
        turn_end_tok,
        &mut peak_vram,
        args.apu_offload && args.moe_gpu_mb.is_none(),
        args.apu_offload,
        false,
        "Output: ",
    )?;

    let stats = cache.stats();
    println!(
        "Stats: ctx={} (CPU_mid={}) | offloaded={}/{} | prefill={:.2}s | decode_med={:.2} ms/tok ({:.2} tok/s, mean={:.2} ms/tok) | peak_VRAM={:.1} MB | GPU_KV={:.2} MB | CPU_INT4_KV={:.2} MB | exec={}",
        stats.total_len,
        stats.mid_len,
        stats.offloaded_layers,
        model.info.n_layers,
        res.prefill_sec,
        res.med_ms,
        res.tok_s,
        res.mean_ms,
        peak_vram,
        stats.gpu_kv_mb,
        stats.cpu_int4_mb,
        model.exec_mode_summary()
    );
    if let Some(sp) = &res.spec {
        let rate = if sp.drafted_tokens > 0 {
            100.0 * sp.accepted_tokens as f64 / sp.drafted_tokens as f64
        } else {
            0.0
        };
        let avg_tok = if sp.verify_steps > 0 {
            (sp.accepted_tokens + sp.verify_steps) as f64 / sp.verify_steps as f64
        } else {
            1.0
        };
        println!(
            "Spec : draft={:?} K={} | accept={}/{} ({:.1}%, avg={:.2} tok/verify) | draft={:.0}ms verify={:.0}ms",
            sp.draft_name, sp.k, sp.accepted_tokens, sp.drafted_tokens, rate, avg_tok, sp.draft_ms, sp.verify_ms
        );
    }
    if let Some(m) = model.moe_stats() {
        let tot_hits = (m.gpu_hits + m.ram_hits + m.ssd_reads).max(1) as f64;
        println!(
            "MoE  : resident(GPU={}, RAM={}, total={}) | GPU_hit={} ({:.1}%) | RAM_hit={} ({:.1}%) | SSD_read={} ({:.1}%, {:.2} MB)",
            m.gpu_experts_resident,
            m.ram_experts_resident,
            m.total_experts,
            m.gpu_hits,
            100.0 * m.gpu_hits as f64 / tot_hits,
            m.ram_hits,
            100.0 * m.ram_hits as f64 / tot_hits,
            m.ssd_reads,
            100.0 * m.ssd_reads as f64 / tot_hits,
            m.ssd_mb_read
        );
        if std::env::var_os("APU_PROFILE").is_some() {
            let pf_pct = if m.prefetch_issued > 0 {
                100.0 * m.prefetch_hits as f64 / m.prefetch_issued as f64
            } else {
                0.0
            };
            println!(
                "[Profile] MoE phases: router={:.1}ms | ssd={:.1}ms | gpu={:.1}ms | cpu={:.1}ms | prefetch={}/{} ({:.1}%)",
                m.router_ms, m.ssd_ms, m.gpu_ms, m.cpu_ms, m.prefetch_hits, m.prefetch_issued, pf_pct
            );
        }
    }

    if let Some(needle) = expected_passkey {
        let hit = res.final_answer.contains(needle);
        println!(
            "[{}] Passkey check: expected='{needle}', got={:?}",
            if hit { "PASS" } else { "FAIL" },
            res.final_answer
        );
        if !hit {
            std::process::exit(1);
        }
    }

    Ok(())
}
