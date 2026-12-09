//! Universal quantized GGUF model (Qwen2 / Qwen3 / Qwen3-MoE / Llama-3) with `ApuSandwichCache`
//! and 3-tier (`VRAM -> RAM -> NVMe SSD`) sparse MoE expert offloading.

use crate::backend::{CpuAvx2Backend, MoeExpertBackend};
use crate::cache::ApuSandwichCache;
use crate::moe::{
    CudaExpertStaging, DenseMlp, LayerExpertDisk, MoePrefetcher, MoeStatsAtomic, MoeStatsSnapshot,
    TensorSliceSpec, TieredMoeLayer,
};
use candle_core::quantized::{gguf_file, GgmlDType, QMatMul, QTensor};
use candle_core::{DType, Device, IndexOp, Result, Tensor};
use candle_nn::{Linear, Module};
use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::Arc;

#[cfg(feature = "cuda")]
use candle_core::cuda_backend::cudarc::driver::{sys, CudaGraph};

struct FastRmsNorm {
    weight: Tensor,
    eps: f32,
}

impl FastRmsNorm {
    fn from_qtensor(qt: QTensor, eps: f64, dtype: DType) -> Result<Self> {
        let w = qt.dequantize(&qt.device())?;
        let weight = if w.dtype() != dtype {
            w.to_dtype(dtype)?
        } else {
            w
        };
        Ok(Self {
            weight,
            eps: eps as f32,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        candle_nn::ops::rms_norm(x, &self.weight, self.eps)
    }
}

struct DenseEmb {
    weight: Tensor,
    hidden_size: usize,
}

impl DenseEmb {
    fn forward(&self, indexes: &Tensor) -> Result<Tensor> {
        let mut final_dims = indexes.dims().to_vec();
        final_dims.push(self.hidden_size);
        let indexes = indexes.flatten_all()?;
        self.weight.index_select(&indexes, 0)?.reshape(final_dims)
    }
}

enum LayerFfn {
    Dense(DenseMlp),
    TieredMoe(TieredMoeLayer),
}

struct LayerWeights {
    attn_q: QMatMul,
    attn_k: QMatMul,
    attn_v: QMatMul,
    attn_bq: Option<Tensor>,
    attn_bk: Option<Tensor>,
    attn_bv: Option<Tensor>,
    q_norm: Option<FastRmsNorm>,
    k_norm: Option<FastRmsNorm>,
    attn_o: QMatMul,
    attn_norm: FastRmsNorm,
    ffn: LayerFfn,
    ffn_norm: FastRmsNorm,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    rope_is_neox: bool,
    cos: Tensor,
    sin: Tensor,
}

impl LayerWeights {
    fn apply_rotary_emb_rows(&self, x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let x_buf;
        let x_ref = if x.is_contiguous() {
            x
        } else {
            x_buf = x.contiguous()?;
            &x_buf
        };
        if self.rope_is_neox {
            candle_nn::rotary_emb::rope(x_ref, cos, sin)
        } else {
            candle_nn::rotary_emb::rope_i(x_ref, cos, sin)
        }
    }

    fn apply_rotary_emb(&self, x: &Tensor, index_pos: usize) -> Result<Tensor> {
        let (_b, _h, seq_len, _d) = x.dims4()?;
        let cos = self.cos.narrow(0, index_pos, seq_len)?;
        let sin = self.sin.narrow(0, index_pos, seq_len)?;
        self.apply_rotary_emb_rows(x, &cos, &sin)
    }

    fn forward_pre_attn_1(
        &self,
        h: &Tensor,
        cos_row: &Tensor,
        sin_row: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let normed = self.attn_norm.forward(h)?;
        let mut q = self.attn_q.forward(&normed)?;
        let mut k = self.attn_k.forward(&normed)?;
        let mut v = self.attn_v.forward(&normed)?;

        if let Some(bq) = &self.attn_bq {
            q = q.broadcast_add(bq)?;
        }
        if let Some(bk) = &self.attn_bk {
            k = k.broadcast_add(bk)?;
        }
        if let Some(bv) = &self.attn_bv {
            v = v.broadcast_add(bv)?;
        }

        let q = q.reshape((1, self.n_head, 1, self.head_dim))?;
        let k = k.reshape((1, self.n_kv_head, 1, self.head_dim))?;
        let v = v.reshape((1, self.n_kv_head, 1, self.head_dim))?;

        let q = if let Some(qn) = &self.q_norm {
            qn.forward(&q.flatten(0, 2)?)?
                .reshape((1, self.n_head, 1, self.head_dim))?
        } else {
            q
        };
        let k = if let Some(kn) = &self.k_norm {
            kn.forward(&k.flatten(0, 2)?)?
                .reshape((1, self.n_kv_head, 1, self.head_dim))?
        } else {
            k
        };

        let q = self.apply_rotary_emb_rows(&q, cos_row, sin_row)?;
        let k = self.apply_rotary_emb_rows(&k, cos_row, sin_row)?;
        Ok((q, k, v))
    }

    fn forward_post_attn_dense_1(&self, y_3d: &Tensor, residual: &Tensor) -> Result<Tensor> {
        let attn_out = self.attn_o.forward(y_3d)?;
        let post_attn = (attn_out + residual)?;
        let ffn_in = self.ffn_norm.forward(&post_attn)?;
        let ffn_out = match &self.ffn {
            LayerFfn::Dense(mlp) => mlp.forward(&ffn_in)?,
            LayerFfn::TieredMoe(_) => {
                candle_core::bail!("forward_post_attn_dense_1 called on MoE layer")
            }
        };
        ffn_out + post_attn
    }

    fn forward_post_attn_moe_prep_1(
        &self,
        y_3d: &Tensor,
        residual: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        let attn_out = self.attn_o.forward(y_3d)?;
        let post_attn = (attn_out + residual)?;
        let ffn_in = self.ffn_norm.forward(&post_attn)?;
        Ok((post_attn, ffn_in))
    }

    fn forward_attn(
        &self,
        layer_idx: usize,
        x: &Tensor,
        index_pos: usize,
        cache: &mut ApuSandwichCache,
    ) -> Result<Tensor> {
        let (b_sz, seq_len, _n_embd) = x.dims3()?;
        let mut q = self.attn_q.forward(x)?;
        let mut k = self.attn_k.forward(x)?;
        let mut v = self.attn_v.forward(x)?;

        if let Some(bq) = &self.attn_bq {
            q = q.broadcast_add(bq)?;
        }
        if let Some(bk) = &self.attn_bk {
            k = k.broadcast_add(bk)?;
        }
        if let Some(bv) = &self.attn_bv {
            v = v.broadcast_add(bv)?;
        }

        let (q, k, v) = if seq_len == 1 {
            (
                q.reshape((b_sz, self.n_head, 1, self.head_dim))?,
                k.reshape((b_sz, self.n_kv_head, 1, self.head_dim))?,
                v.reshape((b_sz, self.n_kv_head, 1, self.head_dim))?,
            )
        } else {
            (
                q.reshape((b_sz, seq_len, self.n_head, self.head_dim))?
                    .transpose(1, 2)?
                    .contiguous()?,
                k.reshape((b_sz, seq_len, self.n_kv_head, self.head_dim))?
                    .transpose(1, 2)?
                    .contiguous()?,
                v.reshape((b_sz, seq_len, self.n_kv_head, self.head_dim))?
                    .transpose(1, 2)?
                    .contiguous()?,
            )
        };

        let q = if let Some(qn) = &self.q_norm {
            qn.forward(&q.flatten(0, 2)?)?
                .reshape((b_sz, self.n_head, seq_len, self.head_dim))?
        } else {
            q
        };
        let k = if let Some(kn) = &self.k_norm {
            kn.forward(&k.flatten(0, 2)?)?
                .reshape((b_sz, self.n_kv_head, seq_len, self.head_dim))?
        } else {
            k
        };

        let q = self.apply_rotary_emb(&q, index_pos)?;
        let k = self.apply_rotary_emb(&k, index_pos)?;

        let attn_scale = 1.0f32 / (self.head_dim as f32).sqrt();
        let y = cache.forward_layer(layer_idx, &q, &k, &v, attn_scale)?;
        let y = if seq_len == 1 && y.is_contiguous() {
            y.reshape((b_sz, 1, self.n_head * self.head_dim))?
        } else {
            y.transpose(1, 2)?
                .reshape(&[b_sz, seq_len, self.n_head * self.head_dim])?
        };
        self.attn_o.forward(&y)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_attn_prefill_window(
        &self,
        layer_idx: usize,
        h_win: &Tensor,
        win_pos: usize,
        chunk_sz: usize,
        cache: &mut ApuSandwichCache,
        prof: bool,
        proj_ns: &mut u64,
        cache_ns: &mut u64,
    ) -> Result<Tensor> {
        let (b_sz, win_len, _n_embd) = h_win.dims3()?;
        let t_p0 = prof.then(std::time::Instant::now);
        let (q, k, v) = {
            let normed = self.attn_norm.forward(h_win)?;
            let mut q = self.attn_q.forward(&normed)?;
            let mut k = self.attn_k.forward(&normed)?;
            let mut v = self.attn_v.forward(&normed)?;
            drop(normed);

            if let Some(bq) = &self.attn_bq {
                q = q.broadcast_add(bq)?;
            }
            if let Some(bk) = &self.attn_bk {
                k = k.broadcast_add(bk)?;
            }
            if let Some(bv) = &self.attn_bv {
                v = v.broadcast_add(bv)?;
            }

            let q = q
                .reshape((b_sz, win_len, self.n_head, self.head_dim))?
                .transpose(1, 2)?
                .contiguous()?;
            let k = k
                .reshape((b_sz, win_len, self.n_kv_head, self.head_dim))?
                .transpose(1, 2)?
                .contiguous()?;
            let v = v
                .reshape((b_sz, win_len, self.n_kv_head, self.head_dim))?
                .transpose(1, 2)?
                .contiguous()?;

            let q = if let Some(qn) = &self.q_norm {
                qn.forward(&q.flatten(0, 2)?)?
                    .reshape((b_sz, self.n_head, win_len, self.head_dim))?
            } else {
                q
            };
            let k = if let Some(kn) = &self.k_norm {
                kn.forward(&k.flatten(0, 2)?)?
                    .reshape((b_sz, self.n_kv_head, win_len, self.head_dim))?
            } else {
                k
            };

            let q = self.apply_rotary_emb(&q, win_pos)?;
            let k = self.apply_rotary_emb(&k, win_pos)?;
            (q, k, v)
        };
        if let Some(t0) = t_p0 {
            *proj_ns += t0.elapsed().as_nanos() as u64;
        }

        let y_win = Tensor::zeros(
            (b_sz, win_len, self.n_head * self.head_dim),
            h_win.dtype(),
            h_win.device(),
        )?;
        let attn_scale = 1.0f32 / (self.head_dim as f32).sqrt();
        let t_c0 = prof.then(std::time::Instant::now);
        for c0 in (0..win_len).step_by(chunk_sz) {
            let c_len = (c0 + chunk_sz).min(win_len) - c0;
            let qc = q.narrow(2, c0, c_len)?;
            let kc = k.narrow(2, c0, c_len)?;
            let vc = v.narrow(2, c0, c_len)?;
            let yc = cache.forward_layer(layer_idx, &qc, &kc, &vc, attn_scale)?;
            let yc_3d = yc
                .transpose(1, 2)?
                .contiguous()?
                .reshape((b_sz, c_len, self.n_head * self.head_dim))?;
            y_win.slice_set(&yc_3d, 1, c0)?;
        }
        drop(q);
        drop(k);
        drop(v);
        if let Some(t0) = t_c0 {
            *cache_ns += t0.elapsed().as_nanos() as u64;
        }

        let t_o0 = prof.then(std::time::Instant::now);
        let attn_out = self.attn_o.forward(&y_win)?;
        let post_attn = (attn_out + h_win)?.contiguous()?;
        if let Some(t0) = t_o0 {
            *proj_ns += t0.elapsed().as_nanos() as u64;
        }
        Ok(post_attn)
    }
}

pub struct ModelConfigInfo {
    pub arch: String,
    pub n_layers: usize,
    pub n_head: usize,
    pub n_kv_head: usize,
    pub head_dim: usize,
    pub context_length: usize,
}

enum TokEmbedding {
    Quantized(std::sync::Arc<QTensor>),
    Dense(DenseEmb),
}

impl TokEmbedding {
    fn forward(&self, x: &Tensor, act_dtype: DType) -> Result<Tensor> {
        match self {
            Self::Quantized(qt) => {
                let t = qt.embedding(x)?;
                if t.dtype() != act_dtype {
                    t.to_dtype(act_dtype)
                } else {
                    Ok(t)
                }
            }
            Self::Dense(emb) => {
                let t = emb.forward(x)?;
                if t.dtype() != act_dtype {
                    t.to_dtype(act_dtype)
                } else {
                    Ok(t)
                }
            }
        }
    }
}

#[cfg(feature = "cuda")]
enum GraphPipeline {
    Dense {
        pre0: CudaGraph,
        inter: Vec<CudaGraph>,
        final_post: CudaGraph,
    },
    MoE {
        pre_layers: Vec<CudaGraph>,
        post_layers: Vec<CudaGraph>,
        final_norm_out: CudaGraph,
    },
}

#[cfg(feature = "cuda")]
struct DecodeGraphs {
    h_buf: Tensor,
    cos_buf: Tensor,
    sin_buf: Tensor,
    q_buf: Tensor,
    k_buf: Tensor,
    v_buf: Tensor,
    y_buf: Tensor,
    post_attn_buf: Tensor,
    ffn_in_buf: Tensor,
    logits_buf: Tensor,
    pipeline: GraphPipeline,
}

#[cfg(feature = "cuda")]
enum DecodeGraphState {
    Disabled,
    Cold,
    ReadyToCapture { vocab_size: usize },
    Captured(DecodeGraphs),
}

#[cfg(feature = "cuda")]
fn capture_cuda_graph<F>(cuda_dev: &candle_core::CudaDevice, f: F) -> Result<CudaGraph>
where
    F: FnOnce() -> Result<()>,
{
    let stream = cuda_dev.cuda_stream();
    stream
        .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
        .map_err(|e| candle_core::Error::Msg(format!("begin_capture: {e:?}")))?;
    let body_res = { f() };
    let end_res = stream.end_capture(sys::CUgraphInstantiate_flags(0));
    body_res?;
    let graph_opt =
        end_res.map_err(|e| candle_core::Error::Msg(format!("end_capture: {e:?}")))?;
    let graph = graph_opt
        .ok_or_else(|| candle_core::Error::Msg("end_capture returned empty graph".to_string()))?;
    graph
        .upload()
        .map_err(|e| candle_core::Error::Msg(format!("graph upload: {e:?}")))?;
    Ok(graph)
}

pub struct QuantizedModel {
    pub info: ModelConfigInfo,
    tok_embeddings: TokEmbedding,
    layers: Vec<LayerWeights>,
    norm: FastRmsNorm,
    output: QMatMul,
    moe_backend: Box<dyn MoeExpertBackend>,
    moe_stats: Option<Arc<MoeStatsAtomic>>,
    moe_prefetcher: Option<MoePrefetcher>,
    moe_staging: Option<CudaExpertStaging>,
    act_dtype: DType,
    hidden_dim: usize,
    #[cfg(feature = "cuda")]
    graph_state: DecodeGraphState,
}

fn precompute_freqs(
    rope_dim: usize,
    freq_base: f32,
    context_length: usize,
    device: &Device,
    act_dtype: DType,
) -> Result<(Tensor, Tensor)> {
    let theta: Vec<f32> = (0..rope_dim)
        .step_by(2)
        .map(|i| 1.0f32 / freq_base.powf(i as f32 / rope_dim as f32))
        .collect();
    let theta = Tensor::new(theta.as_slice(), device)?;
    let idx = Tensor::arange(0u32, context_length as u32, device)?
        .to_dtype(DType::F32)?
        .reshape((context_length, 1))?;
    let freqs = idx.matmul(&theta.reshape((1, theta.elem_count()))?)?;
    let cos = freqs.cos()?;
    let sin = freqs.sin()?;
    if act_dtype != DType::F32 {
        Ok((cos.to_dtype(act_dtype)?, sin.to_dtype(act_dtype)?))
    } else {
        Ok((cos, sin))
    }
}

pub(crate) fn arch_uses_neox_rope(arch: &str) -> bool {
    let a = arch.to_ascii_lowercase();
    a.starts_with("qwen")
        || a.starts_with("phi")
        || a.starts_with("gemma")
        || a.starts_with("falcon")
        || a.starts_with("stablelm")
        || a.starts_with("olmo")
        || a.starts_with("command")
        || a.starts_with("gptneox")
        || a.starts_with("starcoder2")
        || a.starts_with("granite")
        || a.starts_with("glm")
        || a.starts_with("chatglm")
}

fn layer_has_moe(ct: &gguf_file::Content, idx: usize) -> bool {
    ct.tensor_infos
        .contains_key(&format!("blk.{idx}.ffn_gate_exps.weight"))
        || ct
            .tensor_infos
            .contains_key(&format!("blk.{idx}.ffn_gate.0.weight"))
}

impl QuantizedModel {
    pub fn from_gguf<R: std::io::Seek + std::io::Read>(
        ct: gguf_file::Content,
        reader: &mut R,
        model_path: &Path,
        device: &Device,
        min_context_len: usize,
        moe_gpu_mb: usize,
        moe_ram_mb: usize,
    ) -> Result<Self> {
        let arch = ct
            .metadata
            .get("general.architecture")
            .and_then(|v| v.to_string().ok())
            .cloned()
            .unwrap_or_else(|| "qwen2".to_string());

        let md_get = |suffix: &str| -> Result<&gguf_file::Value> {
            let key = format!("{arch}.{suffix}");
            match ct.metadata.get(&key) {
                Some(v) => Ok(v),
                None => candle_core::bail!("missing GGUF metadata key: {key}"),
            }
        };

        let head_count = md_get("attention.head_count")?.to_u32()? as usize;
        let head_count_kv = md_get("attention.head_count_kv")?.to_u32()? as usize;
        let embedding_length = md_get("embedding_length")?.to_u32()? as usize;
        let block_count = md_get("block_count")?.to_u32()? as usize;
        let meta_ctx = md_get("context_length")?.to_u32()? as usize;
        let rms_eps = md_get("attention.layer_norm_rms_epsilon")?.to_f32()? as f64;
        let head_dim = ct
            .metadata
            .get(&format!("{arch}.attention.key_length"))
            .and_then(|v| v.to_u32().ok())
            .map(|v| v as usize)
            .unwrap_or(embedding_length / head_count);
        if head_dim == 0 || !head_dim.is_multiple_of(2) {
            candle_core::bail!(
                "invalid attention head_dim={head_dim}; expected positive even head dimension"
            );
        }
        let rope_dim = ct
            .metadata
            .get(&format!("{arch}.rope.dimension_count"))
            .and_then(|v| v.to_u32().ok())
            .map(|v| v as usize)
            .unwrap_or(head_dim);
        let rope_freq_base = ct
            .metadata
            .get(&format!("{arch}.rope.freq_base"))
            .and_then(|v| v.to_f32().ok())
            .unwrap_or(10000.0f32);

        let context_length = meta_ctx.min(32768).max(min_context_len);
        let rope_is_neox = arch_uses_neox_rope(&arch);

        let act_dtype = match device {
            #[cfg(feature = "cuda")]
            Device::Cuda(cuda_dev) => {
                let major = unsafe {
                    candle_core::cuda_backend::cudarc::driver::result::device::get_attribute(
                        cuda_dev.cuda_stream().context().cu_device(),
                        sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                    )
                }
                .unwrap_or(8);
                if major >= 8 {
                    DType::BF16
                } else {
                    DType::F16
                }
            }
            _ => DType::F32,
        };

        let emb_qt = std::sync::Arc::new(ct.tensor(reader, "token_embd.weight", device)?);
        let qemb_ok = embedding_length % emb_qt.dtype().block_size() == 0
            && matches!(
                emb_qt.dtype(),
                GgmlDType::F32
                    | GgmlDType::F16
                    | GgmlDType::BF16
                    | GgmlDType::Q4_0
                    | GgmlDType::Q4_1
                    | GgmlDType::Q5_0
                    | GgmlDType::Q5_1
                    | GgmlDType::Q8_0
                    | GgmlDType::Q2K
                    | GgmlDType::Q3K
                    | GgmlDType::Q4K
                    | GgmlDType::Q5K
                    | GgmlDType::Q6K
            );
        let tok_embeddings = if qemb_ok {
            TokEmbedding::Quantized(emb_qt.clone())
        } else {
            let dense = if act_dtype == DType::BF16 {
                emb_qt.dequantize_f16(device)?.to_dtype(DType::BF16)?
            } else if act_dtype == DType::F16 {
                emb_qt.dequantize_f16(device)?
            } else {
                emb_qt.dequantize(device)?
            };
            TokEmbedding::Dense(DenseEmb {
                weight: dense,
                hidden_size: embedding_length,
            })
        };
        let norm = FastRmsNorm::from_qtensor(
            ct.tensor(reader, "output_norm.weight", device)?,
            rms_eps,
            act_dtype,
        )?;
        let output = match ct.tensor(reader, "output.weight", device) {
            Ok(qt) => {
                drop(emb_qt);
                QMatMul::from_qtensor(qt)?
            }
            Err(_) => QMatMul::from_arc(emb_qt)?,
        };

        let moe_layer_indices: Vec<usize> = (0..block_count)
            .filter(|&i| layer_has_moe(&ct, i))
            .collect();
        let moe_meta = if let Some(&first_moe_idx) = moe_layer_indices.first() {
            let num_experts = md_get("expert_count")?.to_u32()? as usize;
            let num_experts_per_tok = md_get("expert_used_count")?.to_u32()? as usize;
            let first_p = format!("blk.{first_moe_idx}");
            let has_shared = ct
                .metadata
                .get(&format!("{arch}.expert_shared_feed_forward_length"))
                .and_then(|v| v.to_u32().ok())
                .map(|v| v > 0)
                .unwrap_or(false)
                || ct
                    .tensor_infos
                    .contains_key(&format!("{first_p}.ffn_gate_shexp.weight"));
            let norm_topk_prob = ct
                .metadata
                .get(&format!("{arch}.norm_topk_prob"))
                .and_then(|v| v.to_bool().ok())
                .unwrap_or(!has_shared);

            let (_, g0) =
                TensorSliceSpec::from_gguf_layer_role(&ct, &first_p, "gate", num_experts)?;
            let (_, u0) =
                TensorSliceSpec::from_gguf_layer_role(&ct, &first_p, "up", num_experts)?;
            let (_, d0) =
                TensorSliceSpec::from_gguf_layer_role(&ct, &first_p, "down", num_experts)?;
            let per_exp_bytes = (g0.expert_bytes + u0.expert_bytes + d0.expert_bytes).max(1);
            let n_moe_layers = moe_layer_indices.len().max(1);
            let max_gpu_experts = ((moe_gpu_mb * 1024 * 1024) / (n_moe_layers * per_exp_bytes))
                .min(num_experts);
            let max_ram_experts = ((moe_ram_mb * 1024 * 1024) / (n_moe_layers * per_exp_bytes))
                .min(num_experts);
            let file_arc = Arc::new(std::fs::File::open(model_path)?);
            let stats_arc = Arc::new(MoeStatsAtomic::default());
            eprintln!(
                "[MoE] 3-Tier Offload enabled: experts={num_experts} top_k={num_experts_per_tok} ({:.2} MB/expert, {n_moe_layers}/{block_count} MoE layers) | GPU cap={max_gpu_experts}/layer (~{moe_gpu_mb} MB) | RAM cap={max_ram_experts}/layer (~{moe_ram_mb} MB) | SSD cold streaming",
                per_exp_bytes as f64 / (1024.0 * 1024.0)
            );
            Some((
                num_experts,
                num_experts_per_tok,
                norm_topk_prob,
                max_gpu_experts,
                max_ram_experts,
                file_arc,
                stats_arc,
            ))
        } else {
            None
        };

        let (cos, sin) = precompute_freqs(
            rope_dim,
            rope_freq_base,
            context_length,
            device,
            act_dtype,
        )?;
        let mut layers = Vec::with_capacity(block_count);

        for idx in 0..block_count {
            let p = format!("blk.{idx}");
            let attn_q = QMatMul::from_qtensor(ct.tensor(reader, &format!("{p}.attn_q.weight"), device)?)?;
            let attn_k = QMatMul::from_qtensor(ct.tensor(reader, &format!("{p}.attn_k.weight"), device)?)?;
            let attn_v = QMatMul::from_qtensor(ct.tensor(reader, &format!("{p}.attn_v.weight"), device)?)?;
            let attn_o = QMatMul::from_qtensor(ct.tensor(reader, &format!("{p}.attn_output.weight"), device)?)?;

            let attn_bq = ct
                .tensor(reader, &format!("{p}.attn_q.bias"), device)
                .ok()
                .map(|t| -> Result<Tensor> {
                    let w = t.dequantize(device)?;
                    if w.dtype() != act_dtype { w.to_dtype(act_dtype) } else { Ok(w) }
                })
                .transpose()?;
            let attn_bk = ct
                .tensor(reader, &format!("{p}.attn_k.bias"), device)
                .ok()
                .map(|t| -> Result<Tensor> {
                    let w = t.dequantize(device)?;
                    if w.dtype() != act_dtype { w.to_dtype(act_dtype) } else { Ok(w) }
                })
                .transpose()?;
            let attn_bv = ct
                .tensor(reader, &format!("{p}.attn_v.bias"), device)
                .ok()
                .map(|t| -> Result<Tensor> {
                    let w = t.dequantize(device)?;
                    if w.dtype() != act_dtype { w.to_dtype(act_dtype) } else { Ok(w) }
                })
                .transpose()?;

            let q_norm = ct
                .tensor(reader, &format!("{p}.attn_q_norm.weight"), device)
                .ok()
                .map(|t| FastRmsNorm::from_qtensor(t, rms_eps, act_dtype))
                .transpose()?;
            let k_norm = ct
                .tensor(reader, &format!("{p}.attn_k_norm.weight"), device)
                .ok()
                .map(|t| FastRmsNorm::from_qtensor(t, rms_eps, act_dtype))
                .transpose()?;

            let ffn = if let Some((
                num_experts,
                num_experts_per_tok,
                norm_topk_prob,
                max_gpu_experts,
                max_ram_experts,
                ref file_arc,
                ref stats_arc,
            )) = moe_meta
            {
                if layer_has_moe(&ct, idx) {
                    let gate_ws = ct
                        .tensor(reader, &format!("{p}.ffn_gate_inp.weight"), device)?
                        .dequantize(device)?
                        .to_dtype(act_dtype)?;
                    let gate = Linear::new(gate_ws, None);

                    let shared_expert = if ct.tensor_infos.contains_key(&format!("{p}.ffn_gate_shexp.weight")) {
                        Some(DenseMlp {
                            gate: QMatMul::from_qtensor(ct.tensor(reader, &format!("{p}.ffn_gate_shexp.weight"), device)?)?,
                            up: QMatMul::from_qtensor(ct.tensor(reader, &format!("{p}.ffn_up_shexp.weight"), device)?)?,
                            down: QMatMul::from_qtensor(ct.tensor(reader, &format!("{p}.ffn_down_shexp.weight"), device)?)?,
                        })
                    } else {
                        None
                    };
                    let shared_gate = ct
                        .tensor(reader, &format!("{p}.ffn_gate_inp_shexp.weight"), device)
                        .ok()
                        .map(|t| t.dequantize(device)?.to_dtype(act_dtype))
                        .transpose()?
                        .map(|w| Linear::new(w, None));

                    let (_, g_spec) =
                        TensorSliceSpec::from_gguf_layer_role(&ct, &p, "gate", num_experts)?;
                    let (_, u_spec) =
                        TensorSliceSpec::from_gguf_layer_role(&ct, &p, "up", num_experts)?;
                    let (_, d_spec) =
                        TensorSliceSpec::from_gguf_layer_role(&ct, &p, "down", num_experts)?;

                    LayerFfn::TieredMoe(TieredMoeLayer::new(
                        gate,
                        shared_expert,
                        shared_gate,
                        num_experts,
                        num_experts_per_tok,
                        norm_topk_prob,
                        LayerExpertDisk {
                            file: file_arc.clone(),
                            gate: g_spec,
                            up: u_spec,
                            down: d_spec,
                        },
                        max_gpu_experts,
                        max_ram_experts,
                        stats_arc.clone(),
                    ))
                } else {
                    LayerFfn::Dense(DenseMlp {
                        gate: QMatMul::from_qtensor(ct.tensor(reader, &format!("{p}.ffn_gate.weight"), device)?)?,
                        down: QMatMul::from_qtensor(ct.tensor(reader, &format!("{p}.ffn_down.weight"), device)?)?,
                        up: QMatMul::from_qtensor(ct.tensor(reader, &format!("{p}.ffn_up.weight"), device)?)?,
                    })
                }
            } else {
                LayerFfn::Dense(DenseMlp {
                    gate: QMatMul::from_qtensor(ct.tensor(reader, &format!("{p}.ffn_gate.weight"), device)?)?,
                    down: QMatMul::from_qtensor(ct.tensor(reader, &format!("{p}.ffn_down.weight"), device)?)?,
                    up: QMatMul::from_qtensor(ct.tensor(reader, &format!("{p}.ffn_up.weight"), device)?)?,
                })
            };
            let attn_norm = FastRmsNorm::from_qtensor(
                ct.tensor(reader, &format!("{p}.attn_norm.weight"), device)?,
                rms_eps,
                act_dtype,
            )?;
            let ffn_norm = FastRmsNorm::from_qtensor(
                ct.tensor(reader, &format!("{p}.ffn_norm.weight"), device)?,
                rms_eps,
                act_dtype,
            )?;

            layers.push(LayerWeights {
                attn_q,
                attn_k,
                attn_v,
                attn_bq,
                attn_bk,
                attn_bv,
                q_norm,
                k_norm,
                attn_o,
                attn_norm,
                ffn,
                ffn_norm,
                n_head: head_count,
                n_kv_head: head_count_kv,
                head_dim,
                rope_is_neox,
                cos: cos.clone(),
                sin: sin.clone(),
            });
        }

        #[cfg(feature = "cuda")]
        let graph_state = if device.is_cuda() {
            DecodeGraphState::Cold
        } else {
            DecodeGraphState::Disabled
        };

        let moe_stats = moe_meta.map(|(_, _, _, _, _, _, s)| s);
        let moe_prefetcher = if moe_stats.is_some()
            && device.is_cuda()
            && std::env::var_os("APU_NO_PREFETCH").is_none()
        {
            let hw = crate::auto_tune::HardwareProfile::probe(device);
            Some(MoePrefetcher::new(crate::auto_tune::compute_prefetch_workers(
                hw.logical_cpus,
            )))
        } else {
            None
        };
        let moe_staging = if moe_stats.is_some() && device.is_cuda() {
            Some(CudaExpertStaging::new())
        } else {
            None
        };

        Ok(Self {
            info: ModelConfigInfo {
                arch,
                n_layers: block_count,
                n_head: head_count,
                n_kv_head: head_count_kv,
                head_dim,
                context_length,
            },
            tok_embeddings,
            layers,
            norm,
            output,
            moe_backend: Box::new(CpuAvx2Backend::new()),
            moe_stats,
            moe_prefetcher,
            moe_staging,
            act_dtype,
            hidden_dim: embedding_length,
            #[cfg(feature = "cuda")]
            graph_state,
        })
    }

    pub fn set_cuda_graph_enabled(&mut self, enabled: bool) {
        #[cfg(feature = "cuda")]
        {
            if !enabled {
                self.graph_state = DecodeGraphState::Disabled;
            } else if matches!(self.graph_state, DecodeGraphState::Disabled) {
                self.graph_state = DecodeGraphState::Cold;
            }
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = enabled;
        }
    }

    pub fn exec_mode_summary(&self) -> String {
        let dt = match self.act_dtype {
            DType::BF16 => "BF16",
            DType::F16 => "F16",
            _ => "F32",
        };
        #[cfg(feature = "cuda")]
        {
            match &self.graph_state {
                DecodeGraphState::Captured(g) => {
                    let n = match &g.pipeline {
                        GraphPipeline::Dense { inter, .. } => 2 + inter.len(),
                        GraphPipeline::MoE {
                            pre_layers,
                            post_layers,
                            ..
                        } => pre_layers.len() + post_layers.len() + 1,
                    };
                    return format!("graph={n}({dt})");
                }
                DecodeGraphState::Disabled => {
                    return if matches!(self.act_dtype, DType::F16 | DType::BF16) {
                        format!("eager({dt})")
                    } else {
                        format!("cpu({dt})")
                    };
                }
                DecodeGraphState::Cold | DecodeGraphState::ReadyToCapture { .. } => {
                    return format!("warmup({dt})");
                }
            }
        }
        #[cfg(not(feature = "cuda"))]
        {
            format!("cpu({dt})")
        }
    }

    pub fn has_moe(&self) -> bool {
        self.moe_stats.is_some()
    }

    pub fn geometry(
        &self,
        apu_offload: bool,
        has_draft: bool,
        target_ctx_hint: usize,
    ) -> crate::auto_tune::ModelGeometry {
        let mut moe_layers = 0usize;
        let mut num_experts_per_tok = 0usize;
        let mut expert_bytes = 0usize;
        for layer in &self.layers {
            if let LayerFfn::TieredMoe(m) = &layer.ffn {
                if moe_layers == 0 {
                    num_experts_per_tok = m.num_experts_per_tok();
                    expert_bytes = m.expert_bytes();
                }
                moe_layers += 1;
            }
        }
        crate::auto_tune::ModelGeometry {
            n_layers: self.info.n_layers,
            n_head: self.info.n_head,
            n_kv_head: self.info.n_kv_head,
            head_dim: self.info.head_dim,
            hidden_dim: self.hidden_dim,
            act_dtype_bytes: self.act_dtype.size_in_bytes().max(2),
            has_moe: moe_layers > 0,
            num_experts_per_tok,
            expert_bytes,
            apu_offload,
            has_draft,
            target_ctx_hint,
        }
    }

    pub fn reconfigure_moe_budgets(
        &mut self,
        moe_gpu_mb: usize,
        moe_ram_mb: usize,
    ) -> Option<(usize, usize)> {
        let mut n_moe_layers = 0usize;
        let mut num_experts = 0usize;
        let mut per_exp_bytes = 0usize;
        for layer in &self.layers {
            if let LayerFfn::TieredMoe(m) = &layer.ffn {
                if n_moe_layers == 0 {
                    num_experts = m.num_experts();
                    per_exp_bytes = m.expert_bytes();
                }
                n_moe_layers += 1;
            }
        }
        if n_moe_layers == 0 || per_exp_bytes == 0 || num_experts == 0 {
            return None;
        }
        let denom = (n_moe_layers as u64).saturating_mul(per_exp_bytes as u64).max(1);
        let max_gpu = (((moe_gpu_mb as u64) * 1024 * 1024) / denom) as usize;
        let max_ram = (((moe_ram_mb as u64) * 1024 * 1024) / denom) as usize;
        let max_gpu = max_gpu.min(num_experts);
        let max_ram = max_ram.min(num_experts);
        for layer in &mut self.layers {
            if let LayerFfn::TieredMoe(m) = &mut layer.ffn {
                m.set_cache_limits(max_gpu, max_ram);
            }
        }
        eprintln!(
            "[MoE] Auto-sized cache budgets: GPU cap={max_gpu}/layer (~{moe_gpu_mb} MB) | RAM cap={max_ram}/layer (~{moe_ram_mb} MB) | {n_moe_layers} MoE layers ({:.2} MB/expert)",
            per_exp_bytes as f64 / (1024.0 * 1024.0)
        );
        Some((max_gpu, max_ram))
    }

    /// Expands each MoE layer's VRAM capacity using spare post-prefill VRAM and promotes hot RAM experts.
    pub fn expand_moe_gpu_for_decode(
        &mut self,
        extra_gpu_mb: usize,
        dev: &Device,
    ) -> Result<Option<(usize, usize, usize)>> {
        if !dev.is_cuda() || extra_gpu_mb == 0 {
            return Ok(None);
        }
        let mut n_moe_layers = 0usize;
        let mut per_exp_bytes = 0usize;
        let mut cur_cap = 0usize;
        for layer in &self.layers {
            if let LayerFfn::TieredMoe(m) = &layer.ffn {
                if n_moe_layers == 0 {
                    per_exp_bytes = m.expert_bytes();
                    cur_cap = m.max_gpu_experts();
                }
                n_moe_layers += 1;
            }
        }
        if n_moe_layers == 0 || per_exp_bytes == 0 {
            return Ok(None);
        }
        let denom = (n_moe_layers as u64)
            .saturating_mul(per_exp_bytes as u64)
            .max(1);
        let add_per_layer = (((extra_gpu_mb as u64) * 1024 * 1024) / denom) as usize;
        if add_per_layer == 0 {
            return Ok(None);
        }
        let target_cap = cur_cap + add_per_layer;
        let mut total_promoted = 0usize;
        let mut new_cap = cur_cap;
        for layer in &mut self.layers {
            if let LayerFfn::TieredMoe(m) = &mut layer.ffn {
                total_promoted += m.expand_gpu_budget_and_promote(target_cap, dev)?;
                new_cap = m.max_gpu_experts();
            }
        }
        if new_cap <= cur_cap && total_promoted == 0 {
            return Ok(None);
        }
        Ok(Some((new_cap, total_promoted, extra_gpu_mb)))
    }

    /// Compresses prefill-skewed MoE hit frequencies across all MoE layers before Decode starts.
    pub fn prepare_moe_for_decode(&mut self) {
        for layer in &mut self.layers {
            if let LayerFfn::TieredMoe(m) = &mut layer.ffn {
                m.normalize_freq_for_decode();
            }
        }
    }

    pub fn moe_stats(&self) -> Option<MoeStatsSnapshot> {
        let st = self.moe_stats.as_ref()?;
        let mut gpu_res = 0usize;
        let mut ram_res = 0usize;
        let mut total_exp = 0usize;
        for layer in &self.layers {
            if let LayerFfn::TieredMoe(m) = &layer.ffn {
                let (g, r, tot) = m.resident_counts();
                gpu_res += g;
                ram_res += r;
                total_exp += tot;
            }
        }
        Some(MoeStatsSnapshot {
            gpu_hits: st.gpu_hits.load(Ordering::Relaxed),
            ram_hits: st.ram_hits.load(Ordering::Relaxed),
            ssd_reads: st.ssd_reads.load(Ordering::Relaxed),
            ssd_mb_read: st.ssd_bytes_read.load(Ordering::Relaxed) as f64 / (1024.0 * 1024.0),
            gpu_experts_resident: gpu_res,
            ram_experts_resident: ram_res,
            total_experts: total_exp,
            router_ms: st.router_ns.load(Ordering::Relaxed) as f64 / 1e6,
            ssd_ms: st.ssd_ns.load(Ordering::Relaxed) as f64 / 1e6,
            gpu_ms: st.gpu_ns.load(Ordering::Relaxed) as f64 / 1e6,
            cpu_ms: st.cpu_ns.load(Ordering::Relaxed) as f64 / 1e6,
            prefetch_issued: st.prefetch_issued.load(Ordering::Relaxed),
            prefetch_hits: st.prefetch_hits.load(Ordering::Relaxed),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_moe_decode_layer(
        layers: &mut [LayerWeights],
        hidden_dim: usize,
        backend: &dyn MoeExpertBackend,
        prefetcher: Option<&MoePrefetcher>,
        mut staging: Option<&mut CudaExpertStaging>,
        stats_opt: Option<&MoeStatsAtomic>,
        layer_idx: usize,
        ffn_in: &Tensor,
        post_attn: &Tensor,
    ) -> Result<Tensor> {
        let n_layers = layers.len();

        let out = if let (Some(pf), Some(st)) = (prefetcher, stats_opt) {
            if layer_idx + 1 < n_layers
                && matches!(layers[layer_idx].ffn, LayerFfn::TieredMoe(_))
                && matches!(layers[layer_idx + 1].ffn, LayerFfn::TieredMoe(_))
            {
                let (left, right) = layers.split_at_mut(layer_idx + 1);
                let cur_layer = &mut left[layer_idx];
                let nxt_layer = &right[0];
                let LayerFfn::TieredMoe(cur_moe) = &mut cur_layer.ffn else {
                    unreachable!()
                };
                let LayerFfn::TieredMoe(nxt_moe) = &nxt_layer.ffn else {
                    unreachable!()
                };

                let cur_in_2d = ffn_in.reshape((1, hidden_dim))?;
                let cur_logits = cur_moe.gate_logits(&cur_in_2d)?;
                let nxt_in = nxt_layer.ffn_norm.forward(post_attn)?.reshape((1, hidden_dim))?;
                let nxt_logits = nxt_moe.gate_logits(&nxt_in)?;

                let both = Tensor::cat(&[&cur_logits, &nxt_logits], 0)?
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                let e = cur_moe.num_experts();
                if both.len() >= e + nxt_moe.num_experts() {
                    let pf_k =
                        crate::auto_tune::compute_prefetch_topk(nxt_moe.num_experts_per_tok());
                    let next_cold = nxt_moe.predict_cold_topk(&both[e..], pf_k);
                    if !next_cold.is_empty() {
                        pf.submit(layer_idx + 1, &next_cold, nxt_moe.disk_clone(), st);
                    }
                }
                let y = cur_moe.forward_decode_with_prefetch_staged(
                    ffn_in,
                    Some(&both[..e]),
                    layer_idx,
                    Some(pf),
                    staging.as_deref_mut(),
                    backend,
                )?;
                pf.discard_before(layer_idx + 1);
                return Ok(y);
            }
            let LayerFfn::TieredMoe(cur_moe) = &mut layers[layer_idx].ffn else {
                candle_core::bail!("run_moe_decode_layer called on non-MoE layer {layer_idx}");
            };
            let y = cur_moe.forward_decode_with_prefetch_staged(
                ffn_in,
                None,
                layer_idx,
                Some(pf),
                staging.as_deref_mut(),
                backend,
            )?;
            pf.discard_before(layer_idx + 1);
            y
        } else {
            let LayerFfn::TieredMoe(cur_moe) = &mut layers[layer_idx].ffn else {
                candle_core::bail!("run_moe_decode_layer called on non-MoE layer {layer_idx}");
            };
            cur_moe.forward_decode_with_prefetch_staged(
                ffn_in,
                None,
                layer_idx,
                None,
                staging,
                backend,
            )?
        };
        Ok(out)
    }

    fn forward_hidden(
        &mut self,
        x: &Tensor,
        index_pos: usize,
        cache: &mut ApuSandwichCache,
    ) -> Result<Tensor> {
        let mut h = self.tok_embeddings.forward(x, self.act_dtype)?;
        let is_single_cuda_decode = x.dim(0)? == 1 && x.dim(1)? == 1 && h.device().is_cuda();
        let n_layers = self.layers.len();
        for layer_idx in 0..n_layers {
            let (post_attn, ffn_in, is_moe) = {
                let layer = &self.layers[layer_idx];
                let normed = layer.attn_norm.forward(&h)?;
                let attn = layer.forward_attn(layer_idx, &normed, index_pos, cache)?;
                let post_attn = (attn + &h)?;
                let ffn_in = layer.ffn_norm.forward(&post_attn)?;
                let is_moe = matches!(layer.ffn, LayerFfn::TieredMoe(_));
                (post_attn, ffn_in, is_moe)
            };
            let ffn_out = if is_moe && is_single_cuda_decode {
                Self::run_moe_decode_layer(
                    &mut self.layers,
                    self.hidden_dim,
                    self.moe_backend.as_ref(),
                    self.moe_prefetcher.as_ref(),
                    self.moe_staging.as_mut(),
                    self.moe_stats.as_deref(),
                    layer_idx,
                    &ffn_in,
                    &post_attn,
                )?
            } else {
                let backend = self.moe_backend.as_ref();
                match &mut self.layers[layer_idx].ffn {
                    LayerFfn::Dense(mlp) => mlp.forward(&ffn_in)?,
                    LayerFfn::TieredMoe(moe) => moe.forward(&ffn_in, backend)?,
                }
            };
            h = (ffn_out + post_attn)?;
        }
        Ok(h)
    }

    #[cfg(feature = "cuda")]
    fn capture_and_run_decode(
        &mut self,
        emb: &Tensor,
        index_pos: usize,
        vocab_size: usize,
        cache: &mut ApuSandwichCache,
    ) -> Result<Tensor> {
        let dev = emb.device().clone();
        let cuda_dev = dev.as_cuda_device()?;
        if !cuda_dev.cuda_stream().context().has_async_alloc() {
            candle_core::bail!("CUDA context does not support cuMemAllocAsync");
        }
        let n_layers = self.layers.len();
        let h_q = self.info.n_head;
        let h_kv = self.info.n_kv_head;
        let d = self.info.head_dim;
        let rope_half = self.layers[0].cos.dim(1)?;
        let act_dtype = self.act_dtype;
        let hidden_dim = self.hidden_dim;
        let has_moe = self
            .layers
            .iter()
            .any(|l| matches!(l.ffn, LayerFfn::TieredMoe(_)));

        let h_buf = Tensor::zeros((1, 1, hidden_dim), act_dtype, &dev)?;
        let cos_buf = Tensor::zeros((1, rope_half), act_dtype, &dev)?;
        let sin_buf = Tensor::zeros((1, rope_half), act_dtype, &dev)?;
        let q_buf = Tensor::zeros((1, h_q, 1, d), act_dtype, &dev)?;
        let k_buf = Tensor::zeros((1, h_kv, 1, d), act_dtype, &dev)?;
        let v_buf = Tensor::zeros((1, h_kv, 1, d), act_dtype, &dev)?;
        let y_buf = Tensor::zeros((1, 1, h_q * d), act_dtype, &dev)?;
        let post_attn_buf = Tensor::zeros((1, 1, hidden_dim), act_dtype, &dev)?;
        let ffn_in_buf = Tensor::zeros((1, 1, hidden_dim), act_dtype, &dev)?;
        let logits_buf = Tensor::zeros((1, vocab_size), DType::F32, &dev)?;

        h_buf.slice_set(emb, 0, 0)?;
        cos_buf.slice_set(&self.layers[0].cos.narrow(0, index_pos, 1)?, 0, 0)?;
        sin_buf.slice_set(&self.layers[0].sin.narrow(0, index_pos, 1)?, 0, 0)?;
        dev.synchronize()?;
        let _htod_guard = cuda_dev.enable_cuda_graph_htod_cache();

        let pipeline = if !has_moe {
            let l0 = &self.layers[0];
            let pre0 = capture_cuda_graph(cuda_dev, || {
                let (q, k, v) = l0.forward_pre_attn_1(&h_buf, &cos_buf, &sin_buf)?;
                q_buf.slice_set(&q.contiguous()?, 0, 0)?;
                k_buf.slice_set(&k.contiguous()?, 0, 0)?;
                v_buf.slice_set(&v.contiguous()?, 0, 0)?;
                Ok(())
            })?;
            pre0.launch()
                .map_err(|e| candle_core::Error::Msg(format!("pre0 launch: {e:?}")))?;

            let mut inter = Vec::with_capacity(n_layers.saturating_sub(1));
            for i in 0..n_layers {
                let attn_scale = 1.0f32 / (self.layers[i].head_dim as f32).sqrt();
                let y = cache.forward_layer(i, &q_buf, &k_buf, &v_buf, attn_scale)?;
                let y_3d = if y.is_contiguous() {
                    y.reshape((1, 1, h_q * d))?
                } else {
                    y.transpose(1, 2)?.reshape((1, 1, h_q * d))?
                };
                y_buf.slice_set(&y_3d, 0, 0)?;

                if i + 1 < n_layers {
                    let cur = &self.layers[i];
                    let nxt = &self.layers[i + 1];
                    let g = capture_cuda_graph(cuda_dev, || {
                        let next_h = cur.forward_post_attn_dense_1(&y_buf, &h_buf)?;
                        h_buf.slice_set(&next_h.contiguous()?, 0, 0)?;
                        let (q, k, v) = nxt.forward_pre_attn_1(&h_buf, &cos_buf, &sin_buf)?;
                        q_buf.slice_set(&q.contiguous()?, 0, 0)?;
                        k_buf.slice_set(&k.contiguous()?, 0, 0)?;
                        v_buf.slice_set(&v.contiguous()?, 0, 0)?;
                        Ok(())
                    })?;
                    g.launch()
                        .map_err(|e| candle_core::Error::Msg(format!("inter[{i}] launch: {e:?}")))?;
                    inter.push(g);
                }
            }

            let last_l = &self.layers[n_layers - 1];
            let norm_ref = &self.norm;
            let out_ref = &self.output;
            let final_post = capture_cuda_graph(cuda_dev, || {
                let next_h = last_l.forward_post_attn_dense_1(&y_buf, &h_buf)?;
                h_buf.slice_set(&next_h.contiguous()?, 0, 0)?;
                let h_2d = norm_ref.forward(&h_buf)?.reshape((1, hidden_dim))?;
                let mut lg = out_ref.forward(&h_2d)?;
                if lg.dtype() != DType::F32 {
                    lg = lg.to_dtype(DType::F32)?;
                }
                logits_buf.slice_set(&lg.contiguous()?, 0, 0)?;
                Ok(())
            })?;
            final_post
                .launch()
                .map_err(|e| candle_core::Error::Msg(format!("final_post launch: {e:?}")))?;
            GraphPipeline::Dense {
                pre0,
                inter,
                final_post,
            }
        } else {
            let mut pre_layers = Vec::with_capacity(n_layers);
            let mut post_layers = Vec::with_capacity(n_layers);

            for i in 0..n_layers {
                let pre_g = {
                    let l = &self.layers[i];
                    capture_cuda_graph(cuda_dev, || {
                        let (q, k, v) = l.forward_pre_attn_1(&h_buf, &cos_buf, &sin_buf)?;
                        q_buf.slice_set(&q.contiguous()?, 0, 0)?;
                        k_buf.slice_set(&k.contiguous()?, 0, 0)?;
                        v_buf.slice_set(&v.contiguous()?, 0, 0)?;
                        Ok(())
                    })?
                };
                pre_g
                    .launch()
                    .map_err(|e| candle_core::Error::Msg(format!("pre[{i}] launch: {e:?}")))?;
                pre_layers.push(pre_g);

                let attn_scale = 1.0f32 / (self.layers[i].head_dim as f32).sqrt();
                let y = cache.forward_layer(i, &q_buf, &k_buf, &v_buf, attn_scale)?;
                let y_3d = if y.is_contiguous() {
                    y.reshape((1, 1, h_q * d))?
                } else {
                    y.transpose(1, 2)?.reshape((1, 1, h_q * d))?
                };
                y_buf.slice_set(&y_3d, 0, 0)?;

                let is_moe = matches!(self.layers[i].ffn, LayerFfn::TieredMoe(_));
                let post_g = {
                    let l = &self.layers[i];
                    capture_cuda_graph(cuda_dev, || {
                        if is_moe {
                            let (pa, fi) = l.forward_post_attn_moe_prep_1(&y_buf, &h_buf)?;
                            post_attn_buf.slice_set(&pa.contiguous()?, 0, 0)?;
                            ffn_in_buf.slice_set(&fi.contiguous()?, 0, 0)?;
                        } else {
                            let next_h = l.forward_post_attn_dense_1(&y_buf, &h_buf)?;
                            h_buf.slice_set(&next_h.contiguous()?, 0, 0)?;
                        }
                        Ok(())
                    })?
                };
                post_g
                    .launch()
                    .map_err(|e| candle_core::Error::Msg(format!("post[{i}] launch: {e:?}")))?;
                post_layers.push(post_g);

                if matches!(self.layers[i].ffn, LayerFfn::TieredMoe(_)) {
                    let ffn_out = Self::run_moe_decode_layer(
                        &mut self.layers,
                        hidden_dim,
                        self.moe_backend.as_ref(),
                        self.moe_prefetcher.as_ref(),
                        self.moe_staging.as_mut(),
                        self.moe_stats.as_deref(),
                        i,
                        &ffn_in_buf,
                        &post_attn_buf,
                    )?;
                    let next_h = (ffn_out + &post_attn_buf)?.contiguous()?;
                    h_buf.slice_set(&next_h, 0, 0)?;
                }
            }

            let norm_ref = &self.norm;
            let out_ref = &self.output;
            let final_norm_out = capture_cuda_graph(cuda_dev, || {
                let h_2d = norm_ref.forward(&h_buf)?.reshape((1, hidden_dim))?;
                let mut lg = out_ref.forward(&h_2d)?;
                if lg.dtype() != DType::F32 {
                    lg = lg.to_dtype(DType::F32)?;
                }
                logits_buf.slice_set(&lg.contiguous()?, 0, 0)?;
                Ok(())
            })?;
            final_norm_out
                .launch()
                .map_err(|e| candle_core::Error::Msg(format!("final_norm launch: {e:?}")))?;
            GraphPipeline::MoE {
                pre_layers,
                post_layers,
                final_norm_out,
            }
        };

        let out = logits_buf.clone();
        self.graph_state = DecodeGraphState::Captured(DecodeGraphs {
            h_buf,
            cos_buf,
            sin_buf,
            q_buf,
            k_buf,
            v_buf,
            y_buf,
            post_attn_buf,
            ffn_in_buf,
            logits_buf,
            pipeline,
        });
        Ok(out)
    }

    #[cfg(feature = "cuda")]
    fn replay_decode(
        &mut self,
        emb: &Tensor,
        index_pos: usize,
        cache: &mut ApuSandwichCache,
    ) -> Result<Tensor> {
        let DecodeGraphState::Captured(ref graphs) = self.graph_state else {
            unreachable!()
        };
        graphs.h_buf.slice_set(emb, 0, 0)?;
        graphs
            .cos_buf
            .slice_set(&self.layers[0].cos.narrow(0, index_pos, 1)?, 0, 0)?;
        graphs
            .sin_buf
            .slice_set(&self.layers[0].sin.narrow(0, index_pos, 1)?, 0, 0)?;

        let n_layers = self.layers.len();
        let h_q = self.info.n_head;
        let d = self.info.head_dim;

        match &graphs.pipeline {
            GraphPipeline::Dense {
                pre0,
                inter,
                final_post,
            } => {
                pre0.launch()
                    .map_err(|e| candle_core::Error::Msg(format!("pre0 launch: {e:?}")))?;
                for i in 0..n_layers {
                    let attn_scale = 1.0f32 / (self.layers[i].head_dim as f32).sqrt();
                    let y = cache.forward_layer(
                        i,
                        &graphs.q_buf,
                        &graphs.k_buf,
                        &graphs.v_buf,
                        attn_scale,
                    )?;
                    let y_3d = if y.is_contiguous() {
                        y.reshape((1, 1, h_q * d))?
                    } else {
                        y.transpose(1, 2)?.reshape((1, 1, h_q * d))?
                    };
                    graphs.y_buf.slice_set(&y_3d, 0, 0)?;
                    if i + 1 < n_layers {
                        inter[i].launch().map_err(|e| {
                            candle_core::Error::Msg(format!("inter[{i}] launch: {e:?}"))
                        })?;
                    } else {
                        final_post.launch().map_err(|e| {
                            candle_core::Error::Msg(format!("final_post launch: {e:?}"))
                        })?;
                    }
                }
            }
            GraphPipeline::MoE {
                pre_layers,
                post_layers,
                final_norm_out,
            } => {
                for i in 0..n_layers {
                    pre_layers[i].launch().map_err(|e| {
                        candle_core::Error::Msg(format!("pre[{i}] launch: {e:?}"))
                    })?;
                    let attn_scale = 1.0f32 / (self.layers[i].head_dim as f32).sqrt();
                    let y = cache.forward_layer(
                        i,
                        &graphs.q_buf,
                        &graphs.k_buf,
                        &graphs.v_buf,
                        attn_scale,
                    )?;
                    let y_3d = if y.is_contiguous() {
                        y.reshape((1, 1, h_q * d))?
                    } else {
                        y.transpose(1, 2)?.reshape((1, 1, h_q * d))?
                    };
                    graphs.y_buf.slice_set(&y_3d, 0, 0)?;
                    post_layers[i].launch().map_err(|e| {
                        candle_core::Error::Msg(format!("post[{i}] launch: {e:?}"))
                    })?;
                    if matches!(self.layers[i].ffn, LayerFfn::TieredMoe(_)) {
                        let ffn_out = Self::run_moe_decode_layer(
                            &mut self.layers,
                            self.hidden_dim,
                            self.moe_backend.as_ref(),
                            self.moe_prefetcher.as_ref(),
                            self.moe_staging.as_mut(),
                            self.moe_stats.as_deref(),
                            i,
                            &graphs.ffn_in_buf,
                            &graphs.post_attn_buf,
                        )?;
                        let next_h = (ffn_out + &graphs.post_attn_buf)?.contiguous()?;
                        graphs.h_buf.slice_set(&next_h, 0, 0)?;
                    }
                }
                final_norm_out.launch().map_err(|e| {
                    candle_core::Error::Msg(format!("final_norm launch: {e:?}"))
                })?;
            }
        }
        Ok(graphs.logits_buf.clone())
    }

    pub fn forward_chunk(
        &mut self,
        x: &Tensor,
        index_pos: usize,
        cache: &mut ApuSandwichCache,
        compute_logits: bool,
    ) -> Result<Option<Tensor>> {
        let (b, seq_len) = x.dims2()?;

        #[cfg(feature = "cuda")]
        if seq_len == 1
            && b == 1
            && compute_logits
            && x.device().is_cuda()
            && !matches!(self.graph_state, DecodeGraphState::Disabled)
        {
            match &self.graph_state {
                DecodeGraphState::Captured(_) => {
                    let emb = self
                        .tok_embeddings
                        .forward(x, self.act_dtype)?
                        .contiguous()?;
                    return Ok(Some(self.replay_decode(&emb, index_pos, cache)?));
                }
                DecodeGraphState::ReadyToCapture { vocab_size } => {
                    let vocab = *vocab_size;
                    let emb = self
                        .tok_embeddings
                        .forward(x, self.act_dtype)?
                        .contiguous()?;
                    match self.capture_and_run_decode(&emb, index_pos, vocab, cache) {
                        Ok(lg) => return Ok(Some(lg)),
                        Err(e) => {
                            eprintln!(
                                "[CUDA Graph] capture failed ({e}), falling back to eager {:?}",
                                self.act_dtype
                            );
                            self.graph_state = DecodeGraphState::Disabled;
                        }
                    }
                }
                DecodeGraphState::Cold => {
                    let _htod_guard = x.device().as_cuda_device()?.enable_cuda_graph_htod_cache();
                    let h = self.forward_hidden(x, index_pos, cache)?;
                    let h_last = self.norm.forward(&h)?.i((.., seq_len - 1, ..))?;
                    let mut logits = self.output.forward(&h_last)?;
                    if logits.dtype() != DType::F32 {
                        logits = logits.to_dtype(DType::F32)?;
                    }
                    let vocab_size = logits.dim(1)?;
                    self.graph_state = DecodeGraphState::ReadyToCapture { vocab_size };
                    return Ok(Some(logits));
                }
                DecodeGraphState::Disabled => {}
            }
        }

        let h = self.forward_hidden(x, index_pos, cache)?;
        if !compute_logits {
            return Ok(None);
        }
        let h_last = self.norm.forward(&h)?.i((.., seq_len - 1, ..))?;
        let mut logits = self.output.forward(&h_last)?;
        if logits.dtype() != DType::F32 {
            logits = logits.to_dtype(DType::F32)?;
        }
        Ok(Some(logits))
    }

    /// Layer-first super-batch prefill for MoE models.
    ///
    /// Runs attention in `chunk_sz` sub-chunks per layer so KV/activation scratch stays bounded,
    /// then evaluates each layer's MoE FFN once across the full super-batch so each routed SSD
    /// expert is loaded at most once per super-batch instead of once per small chunk.
    pub fn forward_prefill_layer_first(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        chunk_sz: usize,
        cache: &mut ApuSandwichCache,
        compute_logits: bool,
        mut on_layer: Option<&mut dyn FnMut(usize, usize)>,
    ) -> Result<Option<Tensor>> {
        if tokens.is_empty() {
            return Ok(None);
        }
        let chunk_sz = chunk_sz.max(1);
        let device = match &self.tok_embeddings {
            TokEmbedding::Quantized(qt) => qt.device(),
            TokEmbedding::Dense(d) => d.weight.device().clone(),
        };
        let elem_bytes = self.act_dtype.size_in_bytes().max(2);
        let hw = crate::auto_tune::HardwareProfile::probe(&device);
        let geom = self.geometry(true, false, start_pos + tokens.len());
        let h_budget_bytes = crate::auto_tune::compute_prefill_h_budget_bytes(&hw);
        let max_sb = (h_budget_bytes / (self.hidden_dim * elem_bytes).max(1)).max(chunk_sz);
        let n_sb = tokens.len().div_ceil(max_sb).max(1);
        let sb_step = tokens.len().div_ceil(n_sb);
        let win_sz = crate::auto_tune::compute_prefill_qkv_window(&hw, &geom, chunk_sz);

        let n_layers = self.layers.len();
        let mut last_logits: Option<Tensor> = None;
        let prof = std::env::var_os("APU_PROFILE").is_some();
        let mut prefill_attn_ns = 0u64;
        let mut prefill_proj_ns = 0u64;
        let mut prefill_cache_ns = 0u64;
        let mut prefill_moe_ns = 0u64;

        for sb_start in (0..tokens.len()).step_by(sb_step) {
            let sb_end = (sb_start + sb_step).min(tokens.len());
            let sb_len = sb_end - sb_start;
            let sb_pos = start_pos + sb_start;

            let inp = Tensor::new(&tokens[sb_start..sb_end], &device)?.unsqueeze(0)?;
            let mut h = self.tok_embeddings.forward(&inp, self.act_dtype)?.contiguous()?;
            let backend = self.moe_backend.as_ref();

            for (layer_idx, layer) in self.layers.iter_mut().enumerate() {
                let t_attn0 = prof.then(std::time::Instant::now);
                cache.begin_layer_prefill(layer_idx, sb_len, &device)?;
                let mut attn_res: Result<()> = Ok(());
                for w0 in (0..sb_len).step_by(win_sz) {
                    let w_len = (w0 + win_sz).min(sb_len) - w0;
                    let step_r = (|| -> Result<()> {
                        let post_attn = {
                            let h_win = h.narrow(1, w0, w_len)?;
                            layer.forward_attn_prefill_window(
                                layer_idx,
                                &h_win,
                                sb_pos + w0,
                                chunk_sz,
                                cache,
                                prof,
                                &mut prefill_proj_ns,
                                &mut prefill_cache_ns,
                            )?
                        };
                        h.slice_set(&post_attn, 1, w0)?;
                        Ok(())
                    })();
                    if let Err(e) = step_r {
                        attn_res = Err(e);
                        break;
                    }
                }
                let flush_res = cache.flush_layer_prefill(layer_idx, &device);
                attn_res?;
                flush_res?;
                if let Some(t0) = t_attn0 {
                    if prof {
                        let _ = device.synchronize();
                    }
                    prefill_attn_ns += t0.elapsed().as_nanos() as u64;
                }

                let t_moe0 = prof.then(std::time::Instant::now);
                match &mut layer.ffn {
                    LayerFfn::TieredMoe(moe) => {
                        let ffn_in = layer.ffn_norm.forward(&h)?;
                        h = moe.forward_into_residual_staged(
                            &ffn_in,
                            h,
                            self.moe_staging.as_mut(),
                            backend,
                        )?;
                    }
                    LayerFfn::Dense(mlp) => {
                        for c0 in (0..sb_len).step_by(chunk_sz) {
                            let c_len = (c0 + chunk_sz).min(sb_len) - c0;
                            let next_chunk = {
                                let h_chunk = h.narrow(1, c0, c_len)?;
                                let ffn_in = layer.ffn_norm.forward(&h_chunk)?;
                                let ffn_out = mlp.forward(&ffn_in)?;
                                (ffn_out + &h_chunk)?.contiguous()?
                            };
                            h.slice_set(&next_chunk, 1, c0)?;
                        }
                    }
                }
                device.synchronize()?;
                if let Some(t0) = t_moe0 {
                    prefill_moe_ns += t0.elapsed().as_nanos() as u64;
                }

                if let Some(cb) = on_layer.as_deref_mut() {
                    cb(layer_idx + 1, n_layers);
                }
            }

            if compute_logits && sb_end == tokens.len() {
                let h_last_3d = h.narrow(1, sb_len - 1, 1)?;
                let h_last = self.norm.forward(&h_last_3d)?.reshape((1, self.hidden_dim))?;
                let mut logits = self.output.forward(&h_last)?;
                if logits.dtype() != DType::F32 {
                    logits = logits.to_dtype(DType::F32)?;
                }
                last_logits = Some(logits);
            }
        }

        if prof {
            eprintln!(
                "[Profile] Prefill split: attn={:.1}ms (proj={:.1}ms, cache={:.1}ms) | moe={:.1}ms",
                prefill_attn_ns as f64 / 1e6,
                prefill_proj_ns as f64 / 1e6,
                prefill_cache_ns as f64 / 1e6,
                prefill_moe_ns as f64 / 1e6
            );
        }

        Ok(last_logits)
    }

    pub fn forward_chunk_all_logits(
        &mut self,
        x: &Tensor,
        index_pos: usize,
        cache: &mut ApuSandwichCache,
    ) -> Result<Tensor> {
        let h = self.forward_hidden(x, index_pos, cache)?;
        let h_norm = self.norm.forward(&h)?;
        let logits = self.output.forward(&h_norm)?;
        if logits.dtype() != DType::F32 {
            logits.to_dtype(DType::F32)
        } else {
            Ok(logits)
        }
    }
}
