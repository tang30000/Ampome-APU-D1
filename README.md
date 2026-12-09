# Ampome-APU-D1

Pure-Rust single-binary GGUF LLM inference engine featuring Ampome's proprietary **Double-Sandwich INT4 KV-Cache Offload**, **3-Tier (`VRAM -> RAM -> NVMe SSD`) Sparse MoE Streaming**, and **Tiered Cross-Generation CUDA Kernels** — designed to run 30B-class MoE and long-context Dense models smoothly on consumer GPUs (e.g. **6 GB VRAM + 16 GB RAM**).

纯 Rust 单二进制 GGUF 大模型推理引擎：集成Ampome特有 **双三明治 INT4 KV-Cache 卸载**、**`VRAM -> RAM -> NVMe SSD` 三级稀疏 MoE 分级流式调度** 与 **跨代通用 CUDA Kernel**，可在 6 GB 显存 + 16 GB 内存的消费级笔记本/台式机上流畅运行 30B 级 MoE 与长上下文稠密模型。

---

## Key Features / 核心特性

1. **Double-Sandwich KV-Cache Offload (`ApuSandwichCache`)**
   - **Layer-depth sandwich**: Edge layers (layer `0` and `N-1`) stay in native GPU KV-Cache; interior layers use Double-Sandwich offloading.
   - **Sequence sandwich**: Keeps `sink` (attention sinks) + `local` sliding window on GPU in native `BF16`/`F16`, while evicting older history into a CPU **Split-Half INT4** pool (`-7..+7`, `+7` nibble offset + `f32` per-token scale) with **K-Smoothing** baseline alignment.
   - **AVX2 + FMA CPU Decode Kernel (`apu_cpu_kernel`)**: Static-linked Rust/SIMD attention kernel with strided decode and online-softmax merge against GPU Sink+Local.

2. **3-Tier Sparse MoE Offloading (`VRAM -> RAM -> NVMe SSD`)**
   - Supports both stacked (`blk.*.ffn_*_exps.weight`) and split per-expert (`blk.*.ffn_*.{e}.weight`) GGUF MoE layouts, as well as hybrid Dense+MoE models.
   - Lock-free parallel `seek_read` / `read_at` cold-expert streaming with background lookahead prefetching (`MoePrefetcher`) and frequency-decay LRU/LFU promotion.
   - Post-prefill frequency normalization and OOM-safe dynamic VRAM expert expansion before Decode starts (in both CLI and HTTP Server).

3. **Tiered Cross-Generation CUDA Acceleration (`cudarc::nvrtc`)**
   - **SM80+ Tensor-Core MMA** direct-INT4 middle-KV attention (`BF16`/`F32` Q, `group <= 16`) with 4× less PCIe traffic vs F16 dequantization.
   - **SM70+ Universal Warp-Parallel Direct-INT4** attention + GPU INT4 Split-Half KV packing (`BF16`/`F16`/`F32`) + fused online-softmax merge for Volta/Turing and arbitrary GQA ratios (`group > 16`).
   - **CUDA Graph Decode Capture**: Eliminates per-step kernel launch overhead for Dense and MoE decode steps.

4. **Hardware & Model Auto-Tuning (`auto_tune.rs`)**
   - Dynamically probes GPU total/free VRAM, compute capability, OS driver model (Windows WDDM vs Linux), host RAM, and logical CPU count.
   - Formula-based startup/post-prefill VRAM reserves, super-batch activation budgets, macro-batched QKV/O prefill windows, attention `tile_k` sizing, and prefetch concurrency.

5. **Multi-Mode Runtime (CLI, Speculative Decoding & HTTP/SSE Server)**
   - **Interactive CLI (`-i`)**: Multi-turn REPL with compressed CPU INT4 history (`max_tokens=4096` default), `/c` seamless truncation continuation, `/file <path>` ingestion, zero-copy `/pin` & `/rewind` prefix checkpoints, `/max`, and `/stats`.
   - **Lossless Speculative Decoding (`--draft-model`)**: Greedy verification with `truncate_tail` KV rollback across both `FullGpu` and `Sandwich` layers.
   - **OpenAI & Anthropic Compatible Server (`--serve 127.0.0.1:8080`)**: Supports `/v1/chat/completions`, `/v1/messages`, SSE streaming, `/v1/apu/stats`, automatic multi-turn Prefix Cache, and Assistant Prefill continuation across Llama-3 / Gemma / Mistral-Mixtral / Qwen ChatML templates.

---

## Verified Benchmarks / 实机实测

Tested on **NVIDIA GeForce RTX 3060 Laptop (6 GB VRAM, Windows WDDM)** + **16 GB RAM** + **8-thread AVX2+FMA CPU**, greedy decoding (`temp=0`), no drafter:

| Benchmark Case | Startup / Prefill | Decode Speed (Median) | Accuracy / Notes | Peak VRAM |
|---|---|---|---|---|
| **Qwen3-30B-A3B-Q4_K_M** (Short 41->64 tok) | load `3.16s` / prefill `14.07s` | **`6.39 tok/s`** (`156.60 ms/tok`) | `GPU_hit=62.2%`, GPU resident `26/layer (1248)` (**3.36× faster** than Magnitude-APU `1.90 tok/s`) | `5643.5 MB` |
| **Qwen3-30B-A3B-Q4_K_M** (17.4K Prompt, 64 tok) | prefill `44.07s` | **`2.59 tok/s`** (`386.58 ms/tok`) | **`839204` PASS**, `GPU_hit=40.1%`, `22.2 GB` SSD read (-40% vs `36.8 GB`), (**1.65× faster** than Magnitude-APU `1.57 tok/s`) | `5677.5 MB` |
| **Qwen3-30B-A3B-Q4_K_M** (16.6K `--bench-passkey`, 6 tok) | load `2.80s` / prefill `41.12s` | `2.06 tok/s` (6 cold steps) | **`839204` PASS**, auto-sized `GPU cap=21/layer`, `RAM cap=33/layer` | `5645.5 MB` |
| **Qwen2.5-7B-Instruct-Q4_K_M** (4K Dense Passkey) | load `6.68s` / prefill `6.46s` | **`22.77 tok/s`** (`43.93 ms/tok`) | **`839204` PASS**, `exec=graph=29(BF16)` | `5661.5 MB` |

---

## Build & Test / 构建与测试

### Prerequisites
- Rust toolchain (`stable`)
- CUDA Toolkit (12.x recommended, `nvcc` / `nvrtc` in `PATH`)
- Windows: Visual Studio Build Tools 2019/2022 (`vcvars64.bat`)

### Build Release & Run Unit Tests
```powershell
# Windows PowerShell (from x64 Native Tools / vcvars64 environment with CUDA in PATH)
cargo test --release -- --nocapture
cargo build --release -p apu_infer
```
All **41 unit tests** pass (`apu_cpu_kernel`: 9/9, `apu_infer`: 32/32).

---

## Quick Start / 快速开始

### Windows Batch Launchers
- **[run_cli.bat](run_cli.bat)**: Interactive menu launcher (Mode `1`: Qwen3-30B-A3B chat, `2`: Speculative chat with Qwen3-0.6B draft, `3`: 16K Passkey benchmark, `4`: Qwen2.5-7B chat, `5`: HTTP/SSE Server) or pass CLI flags directly (`run_cli.bat --help`).
- **[chat.bat](chat.bat)** / **[serve.bat](serve.bat)**: Auto-discovers `.gguf` files inside `models\`.

### CLI Examples
```powershell
# Interactive multi-turn chat (Qwen3-30B-A3B with Double-Sandwich + 3-Tier MoE offload)
.\target\release\apu_infer.exe `
  --model .\models\Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf `
  --tokenizer .\models\Qwen3-30B-A3B-Instruct-2507-Q4_K_M.tokenizer.json `
  --apu-offload -i

# Speculative decoding with a small draft model
.\target\release\apu_infer.exe `
  --model .\models\Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf `
  --tokenizer .\models\Qwen3-30B-A3B-Instruct-2507-Q4_K_M.tokenizer.json `
  --draft-model .\models\drafts\Qwen3-0.6B-Q4_K_M.gguf `
  --draft-tokens 4 --apu-offload -i

# 16K Needle-in-a-Haystack Passkey benchmark
.\target\release\apu_infer.exe `
  --model .\models\Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf `
  --tokenizer .\models\Qwen3-30B-A3B-Instruct-2507-Q4_K_M.tokenizer.json `
  --apu-offload --bench-passkey 16384 --max-tokens 64

# OpenAI & Anthropic compatible HTTP/SSE API server
.\target\release\apu_infer.exe `
  --model .\models\Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf `
  --tokenizer .\models\Qwen3-30B-A3B-Instruct-2507-Q4_K_M.tokenizer.json `
  --apu-offload --serve 127.0.0.1:8080
```

### Interactive Commands (`-i`)
- `/c` or `/continue`: Seamlessly continue generation when hitting per-turn `max_tokens` without closing the turn
- `/max <N>`: Adjust max output tokens per turn (default `4096`)
- `/file <path> [question]`: Read a local text/code file and ask about it
- `/pin` / `/rewind`: Snapshot and zero-recompute restore KV-Cache prefix checkpoints
- `/stats`: Inspect context length, GPU/CPU INT4 KV memory, VRAM usage, and MoE tier hit rates
- `/clear` / `/exit`: Reset history / quit

---

## Project Structure / 目录结构

```text
Ampome-APU-D1/
├── apu_cpu_kernel/       # Static/shared AVX2+FMA Split-Half INT4 CPU attention kernel
├── apu_infer/src/
│   ├── main.rs           # CLI runner, interactive REPL & speculative decoding loop
│   ├── server.rs         # OpenAI & Anthropic HTTP/1.1 + SSE server with Prefix Cache
│   ├── model.rs          # Universal GGUF model loader, super-batch prefill & CUDA Graph decode
│   ├── cache.rs          # ApuSandwichCache (FullGpu + Sandwich INT4 layers, checkpoints)
│   ├── moe.rs            # 3-Tier (VRAM/RAM/NVMe SSD) Sparse MoE engine & lookahead prefetcher
│   ├── cuda_sandwich.rs  # NVRTC SM80+ MMA & SM70+ generic INT4 kernels + MoE weighted scatter
│   ├── auto_tune.rs      # Runtime hardware probing & formula-based resource planner
│   └── backend.rs        # AttentionBackend & MoeExpertBackend hardware abstraction traits
├── vendor/candle-core/   # Patched candle-core runtime support
├── assets/               # Hardware concept renders
├── run_cli.bat           # Preset launcher & CLI flag passthrough
├── chat.bat              # Interactive model auto-discovery launcher
└── serve.bat             # HTTP API server auto-discovery launcher
```

---

## Hardware Roadmap: `D1` (Digital) → `A1` (Analog M.2)

`Ampome-APU-D1` is the **Digital** software/GPU+CPU co-execution baseline (`AttentionBackend` + `MoeExpertBackend`). The upcoming **Analog** silicon revision — **Ampome APU A1** — targets an M.2 2280 form-factor accelerator card with an analog crossbar compute core for ultra-low-energy INT4 KV-Cache & MoE co-processing:

![Ampome APU A1 M.2 Concept Render](assets/ampome_apu_a1_m2.jpg)
