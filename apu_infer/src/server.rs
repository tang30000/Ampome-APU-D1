//! Local OpenAI & Anthropic compatible HTTP/1.1 + SSE inference server with automatic Prefix Cache.

use crate::cache::{ApuSandwichCache, CacheCheckpoint};
use crate::gpu_used_mb;
use crate::model::QuantizedModel;
use crate::moe::MoeStatsSnapshot;
use candle_core::{Device, Result, Tensor};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tokenizers::Tokenizer;

const MAX_BODY_BYTES: usize = 32 * 1024 * 1024;
const DEFAULT_SYSTEM_PROMPT: &str = "You are a helpful assistant.";
const DEFAULT_QWEN_SYSTEM_PROMPT: &str =
    "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";

// ---------------------------------------------------------------------------
// Request / Response Schemas
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(untagged)]
enum StopSpec {
    Single(String),
    Multi(Vec<String>),
}

impl StopSpec {
    fn into_vec(self) -> Vec<String> {
        match self {
            StopSpec::Single(s) => {
                if s.is_empty() {
                    Vec::new()
                } else {
                    vec![s]
                }
            }
            StopSpec::Multi(v) => v.into_iter().filter(|s| !s.is_empty()).collect(),
        }
    }
}

#[derive(Deserialize)]
struct ApiMessage {
    role: String,
    #[serde(default)]
    content: Value,
}

#[derive(Deserialize)]
struct OpenAiChatRequest {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ApiMessage>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    stop: Option<StopSpec>,
}

#[derive(Deserialize)]
struct AnthropicMessagesRequest {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    system: Option<Value>,
    messages: Vec<ApiMessage>,
    max_tokens: usize,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    stop_sequences: Option<Vec<String>>,
}

#[derive(Serialize)]
struct StatsSnapshot {
    model: String,
    arch: String,
    ctx: usize,
    cpu_mid: usize,
    offloaded_layers: usize,
    n_layers: usize,
    gpu_kv_mb: f64,
    cpu_int4_kv_mb: f64,
    cur_vram_mb: f64,
    peak_vram_mb: f64,
    total_requests: u64,
    prefix_cache_hits: u64,
    prefix_tokens_reused: u64,
    moe: Option<MoeStatsSnapshot>,
}

// ---------------------------------------------------------------------------
// Prompt Rendering
// ---------------------------------------------------------------------------

fn extract_text_content(val: &Value) -> String {
    match val {
        Value::String(s) => s.clone(),
        Value::Array(items) => {
            let mut out = String::new();
            for item in items {
                if let Some(txt) = item.get("text").and_then(|v| v.as_str()) {
                    if !out.is_empty() {
                        out.push('\n');
                    }
                    out.push_str(txt);
                } else if let Some(s) = item.as_str() {
                    if !out.is_empty() {
                        out.push('\n');
                    }
                    out.push_str(s);
                }
            }
            out
        }
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

fn render_chat_prompt(
    arch: &str,
    explicit_system: Option<&str>,
    messages: &[ApiMessage],
) -> (String, String) {
    let arch_lc = arch.to_ascii_lowercase();
    let is_llama = arch_lc.starts_with("llama");
    let is_gemma = arch_lc.starts_with("gemma");
    let is_mistral = arch_lc.starts_with("mistral") || arch_lc.starts_with("mixtral");
    let mut sys_parts: Vec<String> = Vec::new();
    if let Some(s) = explicit_system {
        if !s.trim().is_empty() {
            sys_parts.push(s.to_string());
        }
    }
    let mut start_idx = 0usize;
    while start_idx < messages.len() && messages[start_idx].role == "system" {
        let txt = extract_text_content(&messages[start_idx].content);
        if !txt.trim().is_empty() {
            sys_parts.push(txt);
        }
        start_idx += 1;
    }
    let sys_text = if sys_parts.is_empty() {
        if arch_lc.starts_with("qwen") {
            DEFAULT_QWEN_SYSTEM_PROMPT.to_string()
        } else {
            DEFAULT_SYSTEM_PROMPT.to_string()
        }
    } else {
        sys_parts.join("\n\n")
    };

    let sys_prefix = if is_llama {
        format!("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{sys_text}<|eot_id|>")
    } else if is_gemma {
        format!("<start_of_turn>user\n[System Instructions]\n{sys_text}<end_of_turn>\n")
    } else if is_mistral {
        format!("[INST] {sys_text}\n\n")
    } else {
        format!("<|im_start|>system\n{sys_text}<|im_end|>\n")
    };

    let mut full = sys_prefix.clone();
    let tail_msgs = &messages[start_idx..];
    let mut ends_with_assistant_prefill = false;
    for (idx, msg) in tail_msgs.iter().enumerate() {
        let is_last = idx + 1 == tail_msgs.len();
        let content = extract_text_content(&msg.content);
        let role = msg.role.as_str();
        if is_last && role == "assistant" {
            ends_with_assistant_prefill = true;
            if is_llama {
                full.push_str(&format!(
                    "<|start_header_id|>assistant<|end_header_id|>\n\n{content}"
                ));
            } else if is_gemma {
                full.push_str(&format!("<start_of_turn>model\n{content}"));
            } else if is_mistral {
                full.push_str(&content);
            } else {
                full.push_str(&format!("<|im_start|>assistant\n{content}"));
            }
            continue;
        }
        if is_llama {
            match role {
                "assistant" => full.push_str(&format!(
                    "<|start_header_id|>assistant<|end_header_id|>\n\n{content}<|eot_id|>"
                )),
                "tool" => full.push_str(&format!(
                    "<|start_header_id|>user<|end_header_id|>\n\n[Tool Result]\n{content}<|eot_id|>"
                )),
                _ => full.push_str(&format!(
                    "<|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>"
                )),
            }
        } else if is_gemma {
            match role {
                "assistant" => full.push_str(&format!("<start_of_turn>model\n{content}<end_of_turn>\n")),
                "tool" => full.push_str(&format!(
                    "<start_of_turn>user\n[Tool Result]\n{content}<end_of_turn>\n"
                )),
                _ => full.push_str(&format!("<start_of_turn>user\n{content}<end_of_turn>\n")),
            }
        } else if is_mistral {
            match role {
                "assistant" => full.push_str(&format!("{content}</s>")),
                "tool" => full.push_str(&format!("[INST] [Tool Result]\n{content} [/INST]")),
                _ => {
                    if idx == 0 {
                        full.push_str(&format!("{content} [/INST]"));
                    } else {
                        full.push_str(&format!("[INST] {content} [/INST]"));
                    }
                }
            }
        } else {
            match role {
                "assistant" => full.push_str(&format!(
                    "<|im_start|>assistant\n{content}<|im_end|>\n"
                )),
                "tool" => full.push_str(&format!(
                    "<|im_start|>user\n[Tool Result]\n{content}<|im_end|>\n"
                )),
                "system" => full.push_str(&format!(
                    "<|im_start|>user\n[System Note]\n{content}<|im_end|>\n"
                )),
                _ => full.push_str(&format!(
                    "<|im_start|>{role}\n{content}<|im_end|>\n"
                )),
            }
        }
    }

    if !ends_with_assistant_prefill {
        if is_llama {
            full.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
        } else if is_gemma {
            full.push_str("<start_of_turn>model\n");
        } else if is_mistral {
            // Mistral prompt ends right after [/INST]
        } else {
            full.push_str("<|im_start|>assistant\n");
        }
    }
    (sys_prefix, full)
}

// ---------------------------------------------------------------------------
// Sampling & Token Stopping
// ---------------------------------------------------------------------------

fn next_rand_f32(state: &mut u64) -> f32 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    ((*state >> 40) as f32) / 16777216.0
}

fn sample_token(logits: &Tensor, temperature: f32, top_p: f32, rng: &mut u64) -> Result<u32> {
    let v = logits.flatten_all()?.to_vec1::<f32>()?;
    if temperature <= 1e-5 {
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &x) in v.iter().enumerate() {
            if x > best_val {
                best_val = x;
                best_idx = i;
            }
        }
        return Ok(best_idx as u32);
    }

    let inv_t = 1.0 / temperature;
    let mut max_val = f32::NEG_INFINITY;
    for &x in &v {
        let sx = x * inv_t;
        if sx > max_val {
            max_val = sx;
        }
    }

    let mut pairs: Vec<(usize, f32)> = Vec::with_capacity(v.len().min(256));
    let mut sum = 0.0f32;
    for (i, &x) in v.iter().enumerate() {
        let p = ((x * inv_t) - max_val).exp();
        sum += p;
        if p > 1e-6 {
            pairs.push((i, p));
        }
    }
    if sum <= 0.0 || pairs.is_empty() {
        return Ok(0);
    }

    if top_p > 0.0 && top_p < 1.0 && pairs.len() > 1 {
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for &(_, p) in &pairs {
            cum += p / sum;
            keep += 1;
            if cum >= top_p {
                break;
            }
        }
        pairs.truncate(keep.max(1));
        sum = pairs.iter().map(|x| x.1).sum();
    }

    let mut target = next_rand_f32(rng) * sum;
    for &(idx, p) in &pairs {
        target -= p;
        if target <= 0.0 {
            return Ok(idx as u32);
        }
    }
    Ok(pairs[0].0 as u32)
}

// ---------------------------------------------------------------------------
// Inference Engine with Automatic Prefix Cache
// ---------------------------------------------------------------------------

struct PrefixEngine<'a> {
    model: &'a mut QuantizedModel,
    tokenizer: &'a Tokenizer,
    device: &'a Device,
    cache: ApuSandwichCache,
    chunk_sz: usize,
    model_id: String,
    eos_ids: Vec<u32>,
    auto_expand_gpu: bool,

    fed_tokens: Vec<u32>,
    /// Strictly ascending prefix checkpoints: index 0 = optional system checkpoint, index 1 = prompt checkpoint.
    checkpoints: Vec<(Vec<u32>, CacheCheckpoint)>,

    peak_vram_mb: f64,
    total_requests: u64,
    prefix_cache_hits: u64,
    prefix_tokens_reused: u64,
    rng_state: u64,
}

struct GenOutcome {
    text: String,
    prompt_tokens: usize,
    completion_tokens: usize,
    reused_tokens: usize,
    stop_reason: &'static str,
    prefill_sec: f64,
    decode_tok_s: f64,
}

impl<'a> PrefixEngine<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        model: &'a mut QuantizedModel,
        tokenizer: &'a Tokenizer,
        device: &'a Device,
        cache: ApuSandwichCache,
        chunk_sz: usize,
        model_id: String,
        initial_vram_mb: f64,
        auto_expand_gpu: bool,
    ) -> Self {
        let mut eos_ids = Vec::new();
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
        Self {
            model,
            tokenizer,
            device,
            cache,
            chunk_sz: chunk_sz.max(1),
            model_id,
            eos_ids,
            auto_expand_gpu,
            fed_tokens: Vec::new(),
            checkpoints: Vec::new(),
            peak_vram_mb: initial_vram_mb,
            total_requests: 0,
            prefix_cache_hits: 0,
            prefix_tokens_reused: 0,
            rng_state: 0x9E37_79B9_7F4A_7C15,
        }
    }

    fn prepare_prefix(&mut self, req_tokens: &[u32]) -> std::result::Result<(usize, bool), Box<dyn std::error::Error>> {
        if !self.fed_tokens.is_empty()
            && req_tokens.len() > self.fed_tokens.len()
            && req_tokens.starts_with(&self.fed_tokens)
        {
            return Ok((self.fed_tokens.len(), true));
        }

        for idx in (0..self.checkpoints.len()).rev() {
            let ckpt_len = self.checkpoints[idx].0.len();
            if req_tokens.len() > ckpt_len && req_tokens.starts_with(&self.checkpoints[idx].0) {
                self.cache.restore(&self.checkpoints[idx].1)?;
                self.fed_tokens = self.checkpoints[idx].0.clone();
                self.checkpoints.truncate(idx + 1);
                return Ok((ckpt_len, true));
            }
        }

        self.cache.clear();
        self.fed_tokens.clear();
        self.checkpoints.clear();
        Ok((0, false))
    }

    fn prefill_range(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        need_final_logits: bool,
    ) -> std::result::Result<Option<Tensor>, Box<dyn std::error::Error>> {
        let last_logits = if self.model.has_moe() && tokens.len() > self.chunk_sz {
            let lg = self.model.forward_prefill_layer_first(
                tokens,
                start_pos,
                self.chunk_sz,
                &mut self.cache,
                need_final_logits,
                None,
            )?;
            self.device.synchronize()?;
            self.peak_vram_mb = self.peak_vram_mb.max(gpu_used_mb(self.device));
            lg
        } else {
            let mut last_logits = None;
            let mut cur_pos = start_pos;
            for start in (0..tokens.len()).step_by(self.chunk_sz) {
                let end = (start + self.chunk_sz).min(tokens.len());
                let is_last = need_final_logits && end == tokens.len();
                let inp = Tensor::new(&tokens[start..end], self.device)?.unsqueeze(0)?;
                last_logits = self
                    .model
                    .forward_chunk(&inp, cur_pos, &mut self.cache, is_last)?;
                self.device.synchronize()?;
                self.peak_vram_mb = self.peak_vram_mb.max(gpu_used_mb(self.device));
                cur_pos += end - start;
            }
            last_logits
        };
        self.fed_tokens.extend_from_slice(tokens);
        Ok(last_logits)
    }

    #[allow(clippy::too_many_arguments)]
    fn generate<F>(
        &mut self,
        sys_prefix: &str,
        full_prompt: &str,
        max_tokens: usize,
        temperature: f32,
        top_p: f32,
        stop_seqs: &[String],
        mut on_delta: F,
    ) -> std::result::Result<GenOutcome, Box<dyn std::error::Error>>
    where
        F: FnMut(&str) -> std::io::Result<()>,
    {
        self.total_requests += 1;
        let enc_full = self
            .tokenizer
            .encode(full_prompt, false)
            .map_err(|e| format!("tokenize error: {e}"))?;
        let req_tokens = enc_full.get_ids();
        let prompt_tokens = req_tokens.len();
        if prompt_tokens == 0 {
            return Err("empty prompt".into());
        }

        let sys_enc = self
            .tokenizer
            .encode(sys_prefix, false)
            .map_err(|e| format!("tokenize error: {e}"))?;
        let sys_len = sys_enc.len();

        let (reused, hit) = self.prepare_prefix(req_tokens)?;
        if hit {
            self.prefix_cache_hits += 1;
            self.prefix_tokens_reused += reused as u64;
        }

        self.device.synchronize()?;
        let t_pre = Instant::now();

        let last_logits = if reused == 0
            && sys_len >= 16
            && sys_len < prompt_tokens
            && req_tokens.starts_with(sys_enc.get_ids())
        {
            let _ = self.prefill_range(&req_tokens[..sys_len], 0, false)?;
            let sys_ckpt = self.cache.snapshot()?;
            self.checkpoints.push((req_tokens[..sys_len].to_vec(), sys_ckpt));
            self.prefill_range(&req_tokens[sys_len..], sys_len, true)?
        } else {
            self.prefill_range(&req_tokens[reused..], reused, true)?
        };
        self.cache.release_prefill_scratch();
        if self.auto_expand_gpu && self.model.has_moe() && self.device.is_cuda() {
            self.device.synchronize()?;
            let hw = crate::auto_tune::HardwareProfile::probe(self.device);
            if let Some(free_mb) = hw.gpu_free_mb {
                let offloaded = self.cache.stats().offloaded_layers > 0;
                let geom = self
                    .model
                    .geometry(offloaded, false, prompt_tokens + max_tokens);
                let reserve_mb =
                    crate::auto_tune::compute_post_prefill_vram_reserve_mb(&hw, &geom, true);
                if free_mb > reserve_mb {
                    if let Some((new_cap, promoted, extra_mb)) = self
                        .model
                        .expand_moe_gpu_for_decode(free_mb - reserve_mb, self.device)?
                    {
                        eprintln!(
                            "[MoE Server] Post-prefill VRAM expansion: GPU cap={new_cap}/layer (+{extra_mb} MB budget, reserve={reserve_mb} MB, promoted={promoted} from RAM)"
                        );
                    }
                }
            }
        }
        if self.model.has_moe() {
            self.model.prepare_moe_for_decode();
        }

        if prompt_tokens >= 64 {
            let prompt_ckpt = self.cache.snapshot()?;
            let ckpt_len = self.checkpoints.len();
            let same_last = self
                .checkpoints
                .last()
                .map(|c| c.0.len() == prompt_tokens)
                .unwrap_or(false);
            if same_last || ckpt_len >= 2 {
                *self.checkpoints.last_mut().unwrap() = (req_tokens.to_vec(), prompt_ckpt);
            } else {
                self.checkpoints.push((req_tokens.to_vec(), prompt_ckpt));
            }
        }

        let prefill_sec = t_pre.elapsed().as_secs_f64();

        let mut next_tok = sample_token(
            last_logits.as_ref().expect("missing prefill logits"),
            temperature,
            top_p,
            &mut self.rng_state,
        )?;

        let mut generated: Vec<u32> = Vec::new();
        let mut decode_ms: Vec<f64> = Vec::new();
        let mut emitted_bytes = 0usize;
        let max_stop_bytes = stop_seqs.iter().map(|s| s.len()).max().unwrap_or(0);
        let mut stop_reason = "length";
        let mut final_text = String::new();

        for step in 0..max_tokens.max(1) {
            if self.eos_ids.contains(&next_tok) {
                stop_reason = "stop";
                break;
            }
            generated.push(next_tok);
            let decoded = self.tokenizer.decode(&generated, true).unwrap_or_default();

            if let Some(cut) = find_first_stop(&decoded, stop_seqs) {
                final_text = decoded[..cut].to_string();
                if final_text.len() > emitted_bytes {
                    let _ = on_delta(&final_text[emitted_bytes..]);
                    emitted_bytes = final_text.len();
                }
                stop_reason = "stop";
                break;
            }

            let safe_end = if decoded.ends_with('\u{FFFD}') {
                decoded.len().saturating_sub(3)
            } else {
                decoded.len()
            };
            let hold_end = if max_stop_bytes > 0 {
                floor_char_boundary(&decoded, safe_end.saturating_sub(max_stop_bytes))
            } else {
                safe_end
            };
            if hold_end > emitted_bytes {
                if on_delta(&decoded[emitted_bytes..hold_end]).is_err() {
                    final_text = decoded;
                    stop_reason = "stop";
                    break;
                }
                emitted_bytes = hold_end;
            }
            final_text = decoded;

            if step + 1 == max_tokens {
                stop_reason = "length";
                break;
            }

            let pos = self.fed_tokens.len();
            let inp = Tensor::new(&[next_tok], self.device)?.unsqueeze(0)?;
            self.device.synchronize()?;
            let t_dec = Instant::now();
            let logits = self
                .model
                .forward_chunk(&inp, pos, &mut self.cache, true)?
                .expect("missing decode logits");
            self.device.synchronize()?;
            decode_ms.push(t_dec.elapsed().as_secs_f64() * 1000.0);
            self.fed_tokens.push(next_tok);
            self.peak_vram_mb = self.peak_vram_mb.max(gpu_used_mb(self.device));
            next_tok = sample_token(&logits, temperature, top_p, &mut self.rng_state)?;
        }

        if final_text.len() > emitted_bytes {
            let _ = on_delta(&final_text[emitted_bytes..]);
        }

        let decode_tok_s = if decode_ms.is_empty() {
            0.0
        } else {
            decode_ms.sort_by(|a, b| a.total_cmp(b));
            let med = decode_ms[decode_ms.len() / 2];
            if med > 0.0 {
                1000.0 / med
            } else {
                0.0
            }
        };

        Ok(GenOutcome {
            text: final_text,
            prompt_tokens,
            completion_tokens: generated.len(),
            reused_tokens: reused,
            stop_reason,
            prefill_sec,
            decode_tok_s,
        })
    }

    fn stats_snapshot(&self) -> StatsSnapshot {
        let st = self.cache.stats();
        StatsSnapshot {
            model: self.model_id.clone(),
            arch: self.model.info.arch.clone(),
            ctx: st.total_len,
            cpu_mid: st.mid_len,
            offloaded_layers: st.offloaded_layers,
            n_layers: self.model.info.n_layers,
            gpu_kv_mb: st.gpu_kv_mb,
            cpu_int4_kv_mb: st.cpu_int4_mb,
            cur_vram_mb: gpu_used_mb(self.device),
            peak_vram_mb: self.peak_vram_mb,
            total_requests: self.total_requests,
            prefix_cache_hits: self.prefix_cache_hits,
            prefix_tokens_reused: self.prefix_tokens_reused,
            moe: self.model.moe_stats(),
        }
    }
}

fn find_first_stop(text: &str, stops: &[String]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for s in stops {
        if let Some(pos) = text.find(s.as_str()) {
            best = Some(best.map_or(pos, |b| b.min(pos)));
        }
    }
    best
}

fn floor_char_boundary(s: &str, idx: usize) -> usize {
    let mut i = idx.min(s.len());
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

// ---------------------------------------------------------------------------
// Minimal HTTP/1.1 + SSE Transport
// ---------------------------------------------------------------------------

struct HttpRequest {
    method: String,
    path: String,
    body: Vec<u8>,
}

fn read_chunked_body<R: BufRead>(reader: &mut R) -> std::io::Result<Vec<u8>> {
    let mut body = Vec::new();
    let mut line = String::new();
    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        let hex = line.trim().split(';').next().unwrap_or("0");
        let sz = usize::from_str_radix(hex, 16)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        if sz == 0 {
            loop {
                line.clear();
                let n = reader.read_line(&mut line)?;
                if n == 0 || line == "\r\n" || line == "\n" {
                    break;
                }
            }
            break;
        }
        if body.len() + sz > MAX_BODY_BYTES {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "chunked body exceeds 32MB limit",
            ));
        }
        let old = body.len();
        body.resize(old + sz, 0);
        reader.read_exact(&mut body[old..])?;
        let mut crlf = [0u8; 2];
        reader.read_exact(&mut crlf)?;
    }
    Ok(body)
}

fn read_http_request<R: Read>(stream: R) -> std::io::Result<Option<HttpRequest>> {
    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    let n = reader.read_line(&mut line)?;
    if n == 0 {
        return Ok(None);
    }
    let mut parts = line.trim_end().split_whitespace();
    let method = parts.next().unwrap_or("").to_uppercase();
    let raw_target = parts.next().unwrap_or("/");
    let path = raw_target.split('?').next().unwrap_or("/").to_string();

    let mut headers = HashMap::new();
    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    let is_chunked = headers
        .get("transfer-encoding")
        .map(|v| v.to_ascii_lowercase().contains("chunked"))
        .unwrap_or(false);

    let body = if is_chunked {
        read_chunked_body(&mut reader)?
    } else if let Some(len_str) = headers.get("content-length") {
        let len: usize = len_str.parse().unwrap_or(0);
        if len > MAX_BODY_BYTES {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "content-length exceeds 32MB limit",
            ));
        }
        let mut buf = vec![0u8; len];
        reader.read_exact(&mut buf)?;
        buf
    } else {
        Vec::new()
    };

    Ok(Some(HttpRequest { method, path, body }))
}

fn write_json_response(stream: &mut TcpStream, status: &str, val: &Value) -> std::io::Result<()> {
    let payload = serde_json::to_vec(val).unwrap_or_else(|_| b"{}".to_vec());
    let hdr = format!(
        "HTTP/1.1 {status}\r\n\
         Content-Type: application/json; charset=utf-8\r\n\
         Content-Length: {}\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Headers: *\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Connection: close\r\n\r\n",
        payload.len()
    );
    stream.write_all(hdr.as_bytes())?;
    stream.write_all(&payload)?;
    stream.flush()
}

fn write_sse_headers(stream: &mut TcpStream) -> std::io::Result<()> {
    let hdr = "HTTP/1.1 200 OK\r\n\
               Content-Type: text/event-stream; charset=utf-8\r\n\
               Cache-Control: no-cache\r\n\
               Access-Control-Allow-Origin: *\r\n\
               Access-Control-Allow-Headers: *\r\n\
               Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
               Connection: close\r\n\r\n";
    stream.write_all(hdr.as_bytes())?;
    stream.flush()
}

fn send_sse_data(stream: &mut TcpStream, data: &str) -> std::io::Result<()> {
    stream.write_all(b"data: ")?;
    stream.write_all(data.as_bytes())?;
    stream.write_all(b"\n\n")?;
    stream.flush()
}

fn send_sse_event(stream: &mut TcpStream, event: &str, data: &str) -> std::io::Result<()> {
    stream.write_all(b"event: ")?;
    stream.write_all(event.as_bytes())?;
    stream.write_all(b"\ndata: ")?;
    stream.write_all(data.as_bytes())?;
    stream.write_all(b"\n\n")?;
    stream.flush()
}

fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// HTTP Request Handlers
// ---------------------------------------------------------------------------

fn handle_openai_chat(
    req: &HttpRequest,
    stream: &mut TcpStream,
    engine: &mut PrefixEngine<'_>,
) -> std::io::Result<()> {
    let parsed: OpenAiChatRequest = match serde_json::from_slice(&req.body) {
        Ok(v) => v,
        Err(e) => {
            return write_json_response(
                stream,
                "400 Bad Request",
                &json!({"error": {"message": format!("invalid JSON: {e}"), "type": "invalid_request_error"}}),
            );
        }
    };

    let model_name = parsed
        .model
        .filter(|m| !m.is_empty())
        .unwrap_or_else(|| engine.model_id.clone());
    let max_tokens = parsed
        .max_tokens
        .or(parsed.max_completion_tokens)
        .unwrap_or(4096);
    let temperature = parsed.temperature.unwrap_or(0.0);
    let top_p = parsed.top_p.unwrap_or(0.9);
    let is_stream = parsed.stream.unwrap_or(false);
    let stop_seqs = parsed.stop.map(|s| s.into_vec()).unwrap_or_default();

    let (sys_prefix, full_prompt) = render_chat_prompt(&engine.model.info.arch, None, &parsed.messages);
    let req_id = format!("chatcmpl-apu-{}", engine.total_requests + 1);
    let created = unix_secs();

    if is_stream {
        write_sse_headers(stream)?;
        let role_chunk = json!({
            "id": req_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_name,
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": Value::Null}]
        });
        let _ = send_sse_data(stream, &role_chunk.to_string());

        let outcome = engine.generate(
            &sys_prefix,
            &full_prompt,
            max_tokens,
            temperature,
            top_p,
            &stop_seqs,
            |delta| {
                let chunk = json!({
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": Value::Null}]
                });
                send_sse_data(stream, &chunk.to_string())
            },
        );

        match outcome {
            Ok(out) => {
                eprintln!(
                    "[HTTP OpenAI SSE] prompt={} reused={} gen={} prefill={:.2}s decode={:.2} tok/s",
                    out.prompt_tokens, out.reused_tokens, out.completion_tokens, out.prefill_sec, out.decode_tok_s
                );
                let end_chunk = json!({
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": out.stop_reason}],
                    "usage": {
                        "prompt_tokens": out.prompt_tokens,
                        "completion_tokens": out.completion_tokens,
                        "total_tokens": out.prompt_tokens + out.completion_tokens,
                        "prompt_tokens_details": {"cached_tokens": out.reused_tokens}
                    }
                });
                let _ = send_sse_data(stream, &end_chunk.to_string());
                let _ = send_sse_data(stream, "[DONE]");
            }
            Err(e) => {
                let err_chunk = json!({"error": {"message": e.to_string()}});
                let _ = send_sse_data(stream, &err_chunk.to_string());
                let _ = send_sse_data(stream, "[DONE]");
            }
        }
        return Ok(());
    }

    match engine.generate(
        &sys_prefix,
        &full_prompt,
        max_tokens,
        temperature,
        top_p,
        &stop_seqs,
        |_| Ok(()),
    ) {
        Ok(out) => {
            eprintln!(
                "[HTTP OpenAI] prompt={} reused={} gen={} prefill={:.2}s decode={:.2} tok/s",
                out.prompt_tokens, out.reused_tokens, out.completion_tokens, out.prefill_sec, out.decode_tok_s
            );
            let body = json!({
                "id": req_id,
                "object": "chat.completion",
                "created": created,
                "model": model_name,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": out.text},
                    "finish_reason": out.stop_reason
                }],
                "usage": {
                    "prompt_tokens": out.prompt_tokens,
                    "completion_tokens": out.completion_tokens,
                    "total_tokens": out.prompt_tokens + out.completion_tokens,
                    "prompt_tokens_details": {"cached_tokens": out.reused_tokens}
                }
            });
            write_json_response(stream, "200 OK", &body)
        }
        Err(e) => write_json_response(
            stream,
            "500 Internal Server Error",
            &json!({"error": {"message": e.to_string(), "type": "server_error"}}),
        ),
    }
}

fn handle_anthropic_messages(
    req: &HttpRequest,
    stream: &mut TcpStream,
    engine: &mut PrefixEngine<'_>,
) -> std::io::Result<()> {
    let parsed: AnthropicMessagesRequest = match serde_json::from_slice(&req.body) {
        Ok(v) => v,
        Err(e) => {
            return write_json_response(
                stream,
                "400 Bad Request",
                &json!({"type": "error", "error": {"type": "invalid_request_error", "message": format!("{e}")}}),
            );
        }
    };

    let model_name = parsed
        .model
        .filter(|m| !m.is_empty())
        .unwrap_or_else(|| engine.model_id.clone());
    let sys_opt = parsed.system.as_ref().map(extract_text_content);
    let temperature = parsed.temperature.unwrap_or(0.0);
    let top_p = parsed.top_p.unwrap_or(0.9);
    let is_stream = parsed.stream.unwrap_or(false);
    let stop_seqs = parsed.stop_sequences.unwrap_or_default();

    let (sys_prefix, full_prompt) = render_chat_prompt(
        &engine.model.info.arch,
        sys_opt.as_deref(),
        &parsed.messages,
    );
    let msg_id = format!("msg_apu_{}", engine.total_requests + 1);

    if is_stream {
        write_sse_headers(stream)?;
        let msg_start = json!({
            "type": "message_start",
            "message": {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": model_name,
                "stop_reason": Value::Null,
                "stop_sequence": Value::Null,
                "usage": {"input_tokens": 0, "output_tokens": 0}
            }
        });
        let _ = send_sse_event(stream, "message_start", &msg_start.to_string());
        let blk_start = json!({
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""}
        });
        let _ = send_sse_event(stream, "content_block_start", &blk_start.to_string());

        let outcome = engine.generate(
            &sys_prefix,
            &full_prompt,
            parsed.max_tokens,
            temperature,
            top_p,
            &stop_seqs,
            |delta| {
                let ev = json!({
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": delta}
                });
                send_sse_event(stream, "content_block_delta", &ev.to_string())
            },
        );

        match outcome {
            Ok(out) => {
                eprintln!(
                    "[HTTP Anthropic SSE] prompt={} reused={} gen={} prefill={:.2}s decode={:.2} tok/s",
                    out.prompt_tokens, out.reused_tokens, out.completion_tokens, out.prefill_sec, out.decode_tok_s
                );
                let anth_stop = if out.stop_reason == "length" {
                    "max_tokens"
                } else {
                    "end_turn"
                };
                let _ = send_sse_event(
                    stream,
                    "content_block_stop",
                    &json!({"type": "content_block_stop", "index": 0}).to_string(),
                );
                let msg_delta = json!({
                    "type": "message_delta",
                    "delta": {"stop_reason": anth_stop, "stop_sequence": Value::Null},
                    "usage": {
                        "input_tokens": out.prompt_tokens,
                        "output_tokens": out.completion_tokens,
                        "cache_read_input_tokens": out.reused_tokens
                    }
                });
                let _ = send_sse_event(stream, "message_delta", &msg_delta.to_string());
                let _ = send_sse_event(
                    stream,
                    "message_stop",
                    &json!({"type": "message_stop"}).to_string(),
                );
            }
            Err(e) => {
                let ev = json!({"type": "error", "error": {"type": "api_error", "message": e.to_string()}});
                let _ = send_sse_event(stream, "error", &ev.to_string());
            }
        }
        return Ok(());
    }

    match engine.generate(
        &sys_prefix,
        &full_prompt,
        parsed.max_tokens,
        temperature,
        top_p,
        &stop_seqs,
        |_| Ok(()),
    ) {
        Ok(out) => {
            eprintln!(
                "[HTTP Anthropic] prompt={} reused={} gen={} prefill={:.2}s decode={:.2} tok/s",
                out.prompt_tokens, out.reused_tokens, out.completion_tokens, out.prefill_sec, out.decode_tok_s
            );
            let anth_stop = if out.stop_reason == "length" {
                "max_tokens"
            } else {
                "end_turn"
            };
            let body = json!({
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "model": model_name,
                "content": [{"type": "text", "text": out.text}],
                "stop_reason": anth_stop,
                "stop_sequence": Value::Null,
                "usage": {
                    "input_tokens": out.prompt_tokens,
                    "output_tokens": out.completion_tokens,
                    "cache_read_input_tokens": out.reused_tokens
                }
            });
            write_json_response(stream, "200 OK", &body)
        }
        Err(e) => write_json_response(
            stream,
            "500 Internal Server Error",
            &json!({"type": "error", "error": {"type": "api_error", "message": e.to_string()}}),
        ),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn run_server(
    addr: &str,
    model: &mut QuantizedModel,
    tokenizer: &Tokenizer,
    device: &Device,
    cache: ApuSandwichCache,
    chunk_sz: usize,
    model_id: String,
    initial_vram_mb: f64,
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    run_server_with_options(
        addr,
        model,
        tokenizer,
        device,
        cache,
        chunk_sz,
        model_id,
        initial_vram_mb,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_server_with_options(
    addr: &str,
    model: &mut QuantizedModel,
    tokenizer: &Tokenizer,
    device: &Device,
    cache: ApuSandwichCache,
    chunk_sz: usize,
    model_id: String,
    initial_vram_mb: f64,
    auto_expand_gpu: bool,
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let listener = TcpListener::bind(addr)?;
    let mut engine = PrefixEngine::new(
        model,
        tokenizer,
        device,
        cache,
        chunk_sz,
        model_id.clone(),
        initial_vram_mb,
        auto_expand_gpu,
    );

    println!("============================================================");
    println!("APU Infer HTTP/SSE Server listening on http://{addr}");
    println!("  OpenAI    Base URL : http://{addr}/v1");
    println!("  Anthropic Base URL : http://{addr}");
    println!("  APU Stats URL      : http://{addr}/v1/apu/stats");
    println!("  Loaded Model ID    : {model_id}");
    println!("============================================================");

    for incoming in listener.incoming() {
        let mut stream = match incoming {
            Ok(s) => s,
            Err(e) => {
                eprintln!("[HTTP accept error] {e}");
                continue;
            }
        };
        let req = match read_http_request(&stream) {
            Ok(Some(r)) => r,
            Ok(None) => continue,
            Err(e) => {
                let _ = write_json_response(
                    &mut stream,
                    "400 Bad Request",
                    &json!({"error": format!("malformed request: {e}")}),
                );
                continue;
            }
        };

        if req.method == "OPTIONS" {
            let hdr = "HTTP/1.1 204 No Content\r\n\
                       Access-Control-Allow-Origin: *\r\n\
                       Access-Control-Allow-Headers: *\r\n\
                       Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
                       Content-Length: 0\r\n\
                       Connection: close\r\n\r\n";
            let _ = stream.write_all(hdr.as_bytes());
            let _ = stream.flush();
            continue;
        }

        let res = match (req.method.as_str(), req.path.as_str()) {
            ("GET", "/health") => write_json_response(
                &mut stream,
                "200 OK",
                &json!({"status": "ok", "model": engine.model_id}),
            ),
            ("GET", "/v1/models") => write_json_response(
                &mut stream,
                "200 OK",
                &json!({
                    "object": "list",
                    "data": [{
                        "id": engine.model_id,
                        "object": "model",
                        "created": unix_secs(),
                        "owned_by": "apu_infer"
                    }]
                }),
            ),
            ("GET", "/v1/apu/stats") => {
                let snap = serde_json::to_value(engine.stats_snapshot()).unwrap_or(json!({}));
                write_json_response(&mut stream, "200 OK", &snap)
            }
            ("POST", "/v1/chat/completions") => handle_openai_chat(&req, &mut stream, &mut engine),
            ("POST", "/v1/messages") => handle_anthropic_messages(&req, &mut stream, &mut engine),
            _ => write_json_response(
                &mut stream,
                "404 Not Found",
                &json!({"error": format!("unknown endpoint: {} {}", req.method, req.path)}),
            ),
        };
        if let Err(e) = res {
            eprintln!("[HTTP write error] {e}");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn renders_chatml_string_and_content_blocks() {
        let msgs = vec![
            ApiMessage {
                role: "user".to_string(),
                content: json!([{"type": "text", "text": "Part A"}, {"type": "text", "text": "Part B"}]),
            },
            ApiMessage {
                role: "assistant".to_string(),
                content: json!("Noted."),
            },
            ApiMessage {
                role: "user".to_string(),
                content: json!("Next?"),
            },
        ];
        let (sys, full) = render_chat_prompt("qwen2", Some("CustomSys"), &msgs);
        assert_eq!(sys, "<|im_start|>system\nCustomSys<|im_end|>\n");
        assert!(full.starts_with(&sys));
        assert!(full.contains("Part A\nPart B<|im_end|>\n"));
        assert!(full.ends_with("<|im_start|>assistant\n"));
    }

    #[test]
    fn renders_assistant_prefill_without_closing_turn() {
        let msgs = vec![
            ApiMessage {
                role: "user".to_string(),
                content: json!("Write tank game"),
            },
            ApiMessage {
                role: "assistant".to_string(),
                content: json!("def move(self, keys):"),
            },
        ];

        let (_, chatml) = render_chat_prompt("qwen3moe", None, &msgs);
        assert!(chatml.ends_with("<|im_start|>assistant\ndef move(self, keys):"));
        assert!(!chatml.ends_with("<|im_end|>\n"));

        let (_, llama) = render_chat_prompt("llama", None, &msgs);
        assert!(llama.ends_with("<|start_header_id|>assistant<|end_header_id|>\n\ndef move(self, keys):"));

        let (_, gemma) = render_chat_prompt("gemma2", None, &msgs);
        assert!(gemma.ends_with("<start_of_turn>model\ndef move(self, keys):"));

        let (_, mistral) = render_chat_prompt("mistral", None, &msgs);
        assert!(mistral.ends_with("[/INST]def move(self, keys):"));
    }

    #[test]
    fn parses_content_length_and_chunked_http_requests() {
        let raw_len = b"POST /v1/chat/completions?foo=1 HTTP/1.1\r\nHost: localhost\r\nContent-Length: 11\r\n\r\n{\"a\":\"bcd\"}";
        let req1 = read_http_request(Cursor::new(raw_len.as_slice()))
            .unwrap()
            .unwrap();
        assert_eq!(req1.method, "POST");
        assert_eq!(req1.path, "/v1/chat/completions");
        assert_eq!(req1.body, br#"{"a":"bcd"}"#);

        let raw_chunked = b"POST /v1/messages HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n";
        let req2 = read_http_request(Cursor::new(raw_chunked.as_slice()))
            .unwrap()
            .unwrap();
        assert_eq!(req2.path, "/v1/messages");
        assert_eq!(req2.body, b"hello world");
    }
}
