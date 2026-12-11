# GGUF & Ollama Compatibility Audit Report

**Target Adapter:** [adapters.safetensors](file:///Users/shivanshpandey/Downloads/custom_software/models/adapters/qwen2.5-coder-1.5b-lora-v1/adapters.safetensors) ([adapter_config.json](file:///Users/shivanshpandey/Downloads/custom_software/models/adapters/qwen2.5-coder-1.5b-lora-v1/adapter_config.json))  
**MLX Base Model (4-bit):** [qwen2.5-coder-1.5b-instruct-4bit](file:///Users/shivanshpandey/Downloads/custom_software/models/base/qwen2.5-coder-1.5b-instruct-4bit/config.json)  
**Target Hardware:** Apple A18 Pro, `8.0 GB` Unified Memory (`arm64`, macOS `26.7.1`)  
**Audit Mode:** **READ-ONLY AUDIT — NO TRAINING, CONVERSION, PACKAGE INSTALL, OR WEIGHT MODIFICATION EXECUTED**

---

## Executive Verdict

- **Direct MLX $\rightarrow$ GGUF export (`mlx_lm fuse --export-gguf`) is NOT supported** for `Qwen2.5-Coder-1.5B-Instruct` in installed `mlx-lm 0.32.2`.
- **Reliable Route Available:** Fuse + dequantize with `mlx_lm fuse --dequantize` $\rightarrow$ convert Hugging Face `BF16` Safetensors to `F16` GGUF via upstream `llama.cpp/convert_hf_to_gguf.py` $\rightarrow$ quantize `F16` GGUF to `Q4_K_M` via `llama-quantize` $\rightarrow$ import into Ollama via `Modelfile` with explicit ChatML template and `num_ctx 4096`.
- **Current Prerequisites Blockers (Not Installed Yet):** `ollama`, `llama.cpp` (`convert_hf_to_gguf.py` / `llama-quantize`), `torch`, and `gguf` Python package are **not installed** in the environment and require explicit approval before setup.
- **Tied Embeddings (`tie_word_embeddings=true`):** Confirmed compatible with the `llama.cpp` conversion route, with specific tensor and config checks documented in Section 4.

---

## 1. Base Model Architecture, Weights & Adapter Inspection

### 1.1 Model & Tokenizer Configuration
Inspected from [config.json](file:///Users/shivanshpandey/Downloads/custom_software/models/base/qwen2.5-coder-1.5b-instruct-4bit/config.json), [generation_config.json](file:///Users/shivanshpandey/Downloads/custom_software/models/base/qwen2.5-coder-1.5b-instruct-4bit/generation_config.json), [tokenizer_config.json](file:///Users/shivanshpandey/Downloads/custom_software/models/base/qwen2.5-coder-1.5b-instruct-4bit/tokenizer_config.json), [chat_template.jinja](file:///Users/shivanshpandey/Downloads/custom_software/models/base/qwen2.5-coder-1.5b-instruct-4bit/chat_template.jinja), and the cached original Hugging Face snapshot under `~/.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-1.5B-Instruct/snapshots/2e1fd397ee46e1388853d2af2c993145b0f1098a/`:

| Property | Observed Value | Conversion Impact |
| --- | --- | --- |
| Architecture / `model_type` | `Qwen2ForCausalLM` / `"qwen2"` | Unsupported by `mlx_lm.fuse --export-gguf`; supported natively by upstream `llama.cpp` |
| Parameters (`total_parameters`) | `1,543,714,304` (`~1.54B`) | Compact size suitable for `Q4_K_M` on `8 GB` Mac |
| Layers / Hidden / Intermediate | `28` layers / `1536` / `8960` (`silu` SwiGLU) | Both `1536` (`6 × 256`) and `8960` (`35 × 256`) align cleanly with `QK_K=256` K-quant super-blocks |
| Attention Heads (Q / KV) | `12` Q heads / `2` KV heads (`head_dim=128`, GQA `6:1`) | Q/K/V projections have `bias=True` (`84` bias vectors); `o_proj` & MLPs have `bias=False` |
| Vocabulary Size | `151,936` (`Qwen2Tokenizer`, GPT-2 byte-level BPE) | Uses `vocab.json` + `merges.txt` + `tokenizer.json` (`<\|endoftext\|>=151643`, `<\|im_start\|>=151644`, `<\|im_end\|>=151645`) |
| Context & RoPE | `max_position_embeddings=32768`, `rope_theta=1000000.0`, `rms_norm_eps=1e-06` | Requires limiting `num_ctx` (e.g. `4096`) in Ollama on `8 GB` RAM to control KV-cache footprint |
| `tie_word_embeddings` | `true` | `lm_head.weight` is omitted in both HF `BF16` and MLX `4-bit` weights (see Section 4) |
| MLX Quantization | `bits=4`, `group_size=64`, `mode="affine"` (`197` quantized modules) | Stored as `732` tensors (`535 BF16`, `197 U32`), `868,629,082` bytes (`~828.4 MiB`) |
| Original Cached HF Base | Already cached (`338` `BF16` tensors) | `3,087,467,144` bytes (`2.88 GiB` / `3.09 GB`); provides clean baseline source without re-downloading |
| Config `eos_token_id` Note | MLX `config.json`: `[151645, 151643]` vs HF `config.json`: `151645` | MLX `save_config()` merged `generation_config.json`; verify `151645` (`<\|im_end\|>`) + stop strings in `Modelfile` |

### 1.2 Trained LoRA Adapter Scope
Inspected from [adapter_config.json](file:///Users/shivanshpandey/Downloads/custom_software/models/adapters/qwen2.5-coder-1.5b-lora-v1/adapter_config.json) and `adapters.safetensors`:
- `64` tensors (`float32`, `2,497,233` bytes), `rank=8`, `scale=20.0`, applied strictly to `self_attn.{q_proj,k_proj,v_proj,o_proj}` across the top `8` blocks (`model.layers.20` through `model.layers.27`).
- Neither `model.embed_tokens`, MLPs, norms, nor lower transformer blocks (`layers.0..19`) contain LoRA weights.

---

## 2. MLX-LM Fusion & Export Capabilities (`mlx-lm 0.32.2`)

Verified directly in [fuse.py](file:///Users/shivanshpandey/Downloads/custom_software/.venv/lib/python3.12/site-packages/mlx_lm/fuse.py), [lora.py](file:///Users/shivanshpandey/Downloads/custom_software/.venv/lib/python3.12/site-packages/mlx_lm/tuner/lora.py#L34-L65), and [utils.py](file:///Users/shivanshpandey/Downloads/custom_software/.venv/lib/python3.12/site-packages/mlx_lm/utils.py#L939-L1202):

1. **Adapter Fusion + Dequantization Works for `qwen2`:**
   - `python -m mlx_lm fuse --dequantize` loads the 4-bit base model + LoRA adapters.
   - `LoRALinear.fuse(dequantize=True)` (`lora.py:34-65`) calls `mx.dequantize(...)` on each adapted layer (`layers.20..27.self_attn.{q,k,v,o}_proj`), adds `((self.scale * self.lora_b.T) @ self.lora_a.T).astype(weight.dtype)` in `bfloat16`, and preserves attention biases (`linear.bias`).
   - `dequantize_model(model)` (`utils.py:1093-1136`) converts all remaining `165` quantized `QuantizedLinear` / `QuantizedEmbedding` modules (verified via live `mx.dequantize()` check -> outputs `mlx.core.bfloat16`).
   - `fuse.py:90-91` strips `"quantization"` and `"quantization_config"` from `config.json`.
   - `save()` (`utils.py:1170-1202`) uses `MAX_FILE_SIZE_GB = 5` (`utils.py:67`), writing a single `model.safetensors` (`~2.88 GiB` / `3.09 GB`), `model.safetensors.index.json`, sorted `config.json`, `tokenizer.json`, `tokenizer_config.json`, `generation_config.json`, and `chat_template.jinja`.
2. **Important Behavioral Notes Observed in `fuse.py`:**
   - `fuse.py:100` passes **`donate_model=False`** to `save()`, keeping model weights referenced while creating the flattened export dictionary and writing `model.safetensors` (raising peak unified memory during fusion; see Section 7).
   - `save_model()` (`utils.py:981`) stamps safetensors metadata with `{"format": "mlx"}` instead of `{"format": "pt"}`; `llama.cpp/convert_hf_to_gguf.py` reads the `BF16` tensor buffers regardless, whereas verifying tokenizer artifacts (`vocab.json`, `merges.txt`) after saving is recommended.

---

## 3. Direct GGUF Export Support Check

**Result: UNSUPPORTED (Blocked in `mlx-lm 0.32.2` source code).**

Direct export via `python -m mlx_lm fuse ... --export-gguf` fails on three independent counts in [fuse.py](file:///Users/shivanshpandey/Downloads/custom_software/.venv/lib/python3.12/site-packages/mlx_lm/fuse.py#L103-L110) and [gguf.py](file:///Users/shivanshpandey/Downloads/custom_software/.venv/lib/python3.12/site-packages/mlx_lm/gguf.py#L105-L276):

1. **Explicit Allowlist Rejection (`fuse.py:104-108`):**
   ```python
   model_type = config["model_type"]
   if model_type not in ["llama", "mixtral", "mistral"]:
       raise ValueError(
           f"Model type {model_type} not supported for GGUF conversion."
       )
   ```
   With `"model_type": "qwen2"`, `--export-gguf` raises `ValueError` immediately.
2. **Quantized Model Rejection (`gguf.py:272-276`):** Without `--dequantize`, `convert_to_gguf()` raises `NotImplementedError("Conversion of quantized models is not yet supported.")`.
3. **Architecture & Tokenizer Hardcoding (`gguf.py:105-260`):** `prepare_metadata()` hardcodes `"general.architecture": "llama"` (`line 230`) and `"tokenizer.ggml.model": "llama"` (`line 234`), and does not support Qwen2 attention QKV bias metadata or Qwen2 GPT-2 BPE tokenizer tables (`vocab.json`/`merges.txt`).

---

## 4. Tied Embeddings (`tie_word_embeddings=true`) & Output Tensor Compatibility

Inspected in [qwen2.py](file:///Users/shivanshpandey/Downloads/custom_software/.venv/lib/python3.12/site-packages/mlx_lm/models/qwen2.py#L176-L204) and tensor tables of both checkpoints:

1. **Current Weight Layout (`lm_head.weight` Intentionally Omitted):**
   - Cached HF `BF16` checkpoint (`338` tensors): contains `model.embed_tokens.weight` (`[151936, 1536]`, `BF16`); **`lm_head.weight` is absent**.
   - Local MLX `4-bit` checkpoint (`732` tensors): `model.embed_tokens` is quantized (`weight [151936, 192] U32`, `scales [151936, 24] BF16`, `biases [151936, 24] BF16`); **`lm_head` is absent**.
   - In `mlx_lm/models/qwen2.py`, `Model` skips instantiating `self.lm_head` when `args.tie_word_embeddings` is `True`, runs `self.model.embed_tokens.as_linear(out)` during logits computation, and strips `"lm_head.weight"` in `sanitize()`.
   - Consequently, `mlx_lm fuse --dequantize` will emit `model.embed_tokens.weight` (`[151936, 1536]`, `bfloat16`) and **no** `lm_head.weight`.
2. **Compatibility & Precision Findings for GGUF / Ollama:**
   - **Upstream `llama.cpp` `convert_hf_to_gguf.py` Compatibility:** Modern upstream `llama.cpp` recognizes `Qwen2ForCausalLM` + `"tie_word_embeddings": true`, maps `model.embed_tokens.weight` $\rightarrow$ `token_embd.weight`, and handles tied output logits cleanly without failing on missing `lm_head.weight`.
   - **Why Explicit `llama.cpp` GGUF Conversion Is Safer Than Raw Ollama Safetensors Import:** Direct `ollama create --quantize q4_K_M` on an exported MLX safetensors folder risks failing or duplicating/mishandling tied `token_embd.weight`/`output.weight`, safetensors `{"format": "mlx"}` headers, or split `eos_token_id` configs depending on the Ollama binary version. Converting explicitly via `convert_hf_to_gguf.py` + `llama-quantize` produces a standard `.gguf` whose `token_embd.weight` / `output.weight` and metadata can be verified before Ollama import.
   - **Tied Embedding Re-Quantization Effect:** In MLX `4-bit` base, `model.embed_tokens` (`233.4M` params, `15.12%` of total weights) was quantized to `4-bit` (`group_size=64`), whereas LoRA left embeddings frozen (`self_attn` only on layers `20..27`). Fusing with `--dequantize` preserves exact parity with the 4-bit weights the LoRA deltas adapted to, though unadapted layers + `embed_tokens` undergo a `4-bit MLX -> BF16 -> Q4_K_M GGUF` round-trip. For the companion baseline tag (`qwen2.5-coder-1.5b-base`), converting directly from the already-cached unquantized HF `BF16` snapshot avoids any `4-bit MLX` round-trip.

---

## 5. Conversion Tooling Status (Read-Only Inventory)

Verified on the local system via CLI checks, `inspect_env.py`, and `.venv` package inspection (**nothing installed or modified**):

| Tool / Package | Status | Observed Version / Path | Needed For |
| --- | --- | --- | --- |
| `mlx` / `mlx-lm` | **Installed** | `0.32.5` / `0.32.2` in `.venv` | Stage 1: `mlx_lm fuse --dequantize` |
| `transformers` / `safetensors` / `numpy` / `sentencepiece` | **Installed** | `5.24.1` / `0.8.0` / `2.5.5` / `0.2.3` in `.venv` | Tokenizers & safetensors handling |
| `cmake` / `clang++` / `git` / `brew` | **Installed** | `cmake 4.4.0`, `Apple clang 21.0.0`, `git 2.50.1`, `Homebrew 7.0.12` | Building `llama.cpp` (`llama-quantize`, `llama-cli`) natively on `arm64` |
| `ollama` | **MISSING** | Not found in `PATH` or `/Applications/` | Stage 4: Local GGUF model registry & inference server (`brew install ollama`) |
| `llama.cpp` (`convert_hf_to_gguf.py`, `llama-quantize`) | **MISSING** | Not found on disk | Stage 2 & 3: HF $\rightarrow$ `F16` GGUF and `F16` $\rightarrow$ `Q4_K_M` quantization |
| `torch` | **NOT INSTALLED** | Absent from `.venv` (`requirements.txt` intentionally excludes PyTorch) | Required by `llama.cpp/convert_hf_to_gguf.py` (recommend isolated conversion venv to keep project `.venv` lean) |
| `gguf` (PyPI package) | **NOT INSTALLED** | Absent from `.venv` | Required by `llama.cpp/convert_hf_to_gguf.py` & pre-import GGUF inspection |

---

## 6. Recommended 4-Stage Conversion Route (Exact Commands for Future Execution)

> **Do NOT execute yet** — awaiting explicit approval for tool installation (`ollama`, `llama.cpp`, `torch`, `gguf`) and conversion.

### Pre-Conversion Setup (Once Approved)
Install `ollama`, clone/build `llama.cpp` tools (`llama-quantize`, `llama-cli`), and install `torch` + `gguf` in an isolated conversion environment (`.venv-gguf`) so project `.venv` stays conflict-free:
```bash
# 1. Install Ollama (if not installing the macOS .app cask)
brew install ollama

# 2. Clone and build minimal llama.cpp quantization & CLI binaries (arm64 Metal)
git clone --depth 1 https://github.com/ggml-org/llama.cpp.git tools/llama.cpp
cmake -S tools/llama.cpp -B tools/llama.cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build tools/llama.cpp/build --target llama-quantize llama-cli -j6

# 3. Create isolated conversion venv matching llama.cpp Python requirements
/opt/homebrew/bin/python3.12 -m venv .venv-gguf
.venv-gguf/bin/pip install --upgrade pip
.venv-gguf/bin/pip install -r tools/llama.cpp/requirements/requirements-convert_hf_to_gguf.txt
```

### Stage 1 — Fuse & Dequantize Adapter into Standalone HF Directory (Fine-Tuned Model)
Preserves `models/base/qwen2.5-coder-1.5b-instruct-4bit/` and `models/adapters/qwen2.5-coder-1.5b-lora-v1/` untouched:
```bash
.venv/bin/python -m mlx_lm fuse \
  --model models/base/qwen2.5-coder-1.5b-instruct-4bit \
  --adapter-path models/adapters/qwen2.5-coder-1.5b-lora-v1 \
  --save-path models/fused/qwen2.5-coder-1.5b-ft-hf \
  --dequantize
```
Verify fused directory before Stage 2 (`config.json` has no `quantization` key, `"tie_word_embeddings": true`, single `model.safetensors`, and `tokenizer.json` / `tokenizer_config.json` present; if `vocab.json` or `merges.txt` are missing from `save_pretrained()`, copy them read-only from the cached HF base snapshot).

### Stage 2 — Convert HF `BF16` Safetensors $\rightarrow$ `F16` GGUF (`--outtype f16`)
```bash
# Fine-tuned model
.venv-gguf/bin/python tools/llama.cpp/convert_hf_to_gguf.py \
  models/fused/qwen2.5-coder-1.5b-ft-hf \
  --outfile models/fused/qwen2.5-coder-1.5b-ft-f16.gguf \
  --outtype f16

# Paired untouched Base model (directly from already-cached BF16 HF snapshot for clean A/B parity)
.venv-gguf/bin/python tools/llama.cpp/convert_hf_to_gguf.py \
  "$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-1.5B-Instruct/snapshots/2e1fd397ee46e1388853d2af2c993145b0f1098a" \
  --outfile models/fused/qwen2.5-coder-1.5b-base-f16.gguf \
  --outtype f16
```
Inspect generated GGUF metadata before quantization (`general.architecture == qwen2`, `token_embd.weight` present, valid `tokenizer.ggml.tokens` count = `151936`, `eos_token_id = 151645`).

### Stage 3 — Quantize `F16` GGUF $\rightarrow$ `Q4_K_M`
```bash
./tools/llama.cpp/build/bin/llama-quantize \
  models/fused/qwen2.5-coder-1.5b-ft-f16.gguf \
  models/fused/qwen2.5-coder-1.5b-ft-Q4_K_M.gguf \
  Q4_K_M

./tools/llama.cpp/build/bin/llama-quantize \
  models/fused/qwen2.5-coder-1.5b-base-f16.gguf \
  models/fused/qwen2.5-coder-1.5b-base-Q4_K_M.gguf \
  Q4_K_M
```

### Stage 4 — Register in Ollama (`Modelfile.base` and `Modelfile.ft`)
Create `ollama/Modelfile.ft` (and `ollama/Modelfile.base` pointing `FROM` to `models/fused/qwen2.5-coder-1.5b-base-Q4_K_M.gguf`) matching Qwen2.5 ChatML formatting from [chat_template.jinja](file:///Users/shivanshpandey/Downloads/custom_software/models/base/qwen2.5-coder-1.5b-instruct-4bit/chat_template.jinja):
```modelfile
FROM ../models/fused/qwen2.5-coder-1.5b-ft-Q4_K_M.gguf

TEMPLATE """{{- if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}{{- range .Messages }}<|im_start|>{{ .Role }}
{{ .Content }}<|im_end|>
{{ end }}<|im_start|>assistant
"""

SYSTEM """You are a precise, helpful AI software engineer. Write clean, correct code and clear technical explanations."""

PARAMETER num_ctx 4096
PARAMETER stop "<|im_start|>"
PARAMETER stop "<|im_end|>"
PARAMETER stop "<|endoftext|>"
```
Register tags:
```bash
ollama serve &
ollama create qwen2.5-coder-1.5b-ft -f ollama/Modelfile.ft
ollama create qwen2.5-coder-1.5b-base -f ollama/Modelfile.base
```
Once `Q4_K_M` GGUFs and Ollama tags pass validation, the intermediate `models/fused/*-hf/` and `*-f16.gguf` artifacts can optionally be removed to recover `~6–9 GB` of disk space while leaving `models/base/` and `models/adapters/` intact.

---

## 7. Disk Space & Memory Estimates (`44.17 GiB` Free Disk / `8.0 GB` Unified RAM)

Measured current state: `228.23 GiB` total disk (`44.17 GiB` free), `models/` uses `863 MB` (`839 MB` base, `24 MB` adapters), `~/.cache/huggingface/hub/blobs` uses `3.2 GB`. Memory baseline (`memory_pressure` & `vm.swapusage`): `2.04 GiB` wired, `1.46 GiB` active, `2.54 GiB` compressed, `~60 MiB` free, **`2.75 GB` (`2754.69 MB`) swap already active**.

| Stage | Artifact / Tool | Estimated Disk Size | Estimated Peak Unified Memory | Notes |
| --- | --- | ---: | ---: | --- |
| Toolchain Setup | `llama.cpp` + `.venv-gguf` (`torch`/`gguf`) + `ollama` | `~1.0–2.0 GB` | `~0.5–1.5 GB` (`cmake` build) | Use `-j4` or `-j6` safely |
| 1. `mlx_lm fuse --dequantize` | `models/fused/qwen2.5-coder-1.5b-ft-hf/` | `~3.10 GB` (`2.88 GiB` weights) | **`~3.3–4.2 GiB`** | Higher peak due to `donate_model=False` + `embed_tokens` dequantization |
| 2. `convert_hf_to_gguf.py` (`f16`) | `*-ft-f16.gguf` (+ optional `*-base-f16.gguf`) | `~3.10 GB` (`~6.20 GB` if both kept) | `~1.5–3.2 GiB` | Run sequentially one model at a time |
| 3. `llama-quantize` (`Q4_K_M`) | `*-Q4_K_M.gguf` (per model) | `~1.0–1.2 GB` (`~2.1–2.4 GB` pair) | `~1.2–2.0 GiB` | Uses file-backed streaming / mmap |
| 4. Ollama Store (`~/.ollama/models`) | `base` + `ft` model blobs imported | `~2.1–2.4 GB` total | `~1.3–1.5 GiB` runtime (`num_ctx=4096`) | KV cache adds `~112 MiB` (`28 KB/tok × 4096`) |

- **Peak Temporary Disk Footprint (toolchain + intermediates + both `Q4_K_M` + Ollama blobs):** `~11–14 GB` -> comfortably within `44.17 GiB` free (`~30+ GB` margin).
- **Steady-State After Deleting Fused HF & `F16` Intermediates:** `~4.5–5.5 GB` net added (preserving `models/base/` and `models/adapters/`).

---

## 8. Apple Silicon & 8 GB Unified Memory Risks & Mitigations

1. **Already-Pressured Swap State (`2.75 GB` Swap Active / `2.04 GiB` Wired):**
   - *Risk:* Running `mlx_lm fuse --dequantize` (`~3.3–4.2 GiB` peak because `fuse.py` keeps `donate_model=False`) while browsers, IDEs, OrbStack/Docker, or background tasks hold memory can trigger heavy SSD swapping or Metal allocation slowdown.
   - *Mitigation:* Close heavy GUI apps before fusing; never run MLX, `convert_hf_to_gguf.py`, and `ollama serve` concurrently.
2. **4-bit $\rightarrow$ BF16 $\rightarrow$ `Q4_K_M` Double Quantization & `embed_tokens` Degradation:**
   - *Risk:* Because MLX quantized `model.embed_tokens` to 4-bit, dequantizing then re-quantizing to `Q4_K_M` introduces slight double-quantization noise vs. native BF16 weights (`embed_tokens` is `15.12%` of total weights and acts as the tied output head).
   - *Mitigation:* Compare `Q4_K_M` GGUF sanity checks against the MLX fine-tuned outputs from [eval_20261206_080211.json](file:///Users/shivanshpandey/Downloads/custom_software/logs/eval/eval_20261206_080211.json); `Q4_K_M` typically handles this well, with `Q5_K_M` (`~1.25 GB`) or `Q8_0` (`~1.65 GB`) available as easy single-command fallbacks if needed.
3. **Unintended `eos_token_id` / Stop Token Runaway in ChatML:**
   - *Risk:* MLX `config.json` lists `"eos_token_id": [151645, 151643]` while cached HF uses `151645`. Wrong template or missing `<|im_end|>` stop triggers infinite loops until `num_predict` limit.
   - *Mitigation:* Inspect GGUF `tokenizer.ggml.eos_token_id` after Stage 2 and enforce `PARAMETER stop "<|im_end|>"` and `"<|endoftext|>"` in both `Modelfile`s.
4. **32K Default Context (`max_position_embeddings=32768`) KV-Cache Explosion:**
   - *Risk:* Setting `num_ctx=32768` adds `~896 MiB` KV cache alone (`~2.2–2.4 GiB` total), risking OOM when Phase 10/11 FastAPI + Qdrant + FastEmbed + Next.js run together.
   - *Mitigation:* Cap `PARAMETER num_ctx 4096` (or `8192` max) in Ollama `Modelfile`s (`~112–224 MiB` KV cache).
5. **Parallel Dual-Model Loading During `/api/compare`:**
   - *Risk:* Loading both `qwen2.5-coder-1.5b-base` and `qwen2.5-coder-1.5b-ft` in RAM simultaneously consumes `~2.6–3.0 GiB` + dual KV caches on an `8 GB` host.
   - *Mitigation:* Configure `OLLAMA_MAX_LOADED_MODELS=1` (or execute `/api/compare` sequentially) on `8 GB` machines.
6. **PyTorch Dependency Isolation in `.venv`:**
   - *Risk:* Installing `torch` into `.venv` bloats the production MLX/FastEmbed environment and adds unused runtime weight.
   - *Mitigation:* Install `torch` + `gguf` only inside `.venv-gguf`, used strictly during offline GGUF conversion.

---

## 9. Minimal Ollama Smoke-Test Plan (Post-Conversion)

Execute only after conversion and `ollama create` are approved and completed:

1. **Pre-Import GGUF Sanity Check (`llama-cli` & Metadata Inspection):**
   - Inspect GGUF header keys via `.venv-gguf/bin/python` (`gguf.GGUFReader`) to verify `general.architecture == "qwen2"`, `token_embd.weight` present, `general.file_type` matches `Q4_K_M`, and `tokenizer.ggml.eos_token_id == 151645`.
   - Run 1 deterministic `llama-cli` prompt (`--temp 0 -n 128`) directly on `models/fused/qwen2.5-coder-1.5b-ft-Q4_K_M.gguf` to verify coherent output and clean EOS stop before involving Ollama.
2. **Ollama Registry Verification:**
   - `ollama list` confirms both `qwen2.5-coder-1.5b-ft` and `qwen2.5-coder-1.5b-base` exist (`~1.0–1.2 GB` each).
   - `ollama show qwen2.5-coder-1.5b-ft` confirms expected `TEMPLATE`, `stop` parameters, `num_ctx 4096`, and `qwen2` `Q4_K_M` parameters.
3. **Minimal Inference & API Functional Smoke Tests:**
   - Run 2 deterministic `curl` calls against `http://127.0.0.1:11434/api/chat` (`stream: false`, `options: {"temperature": 0.0, "num_ctx": 4096, "num_predict": 256}`):
     - *Prompt 1 (Code Generation):* Python LRU cache or sliding-window function -> assert valid Python syntax (`ast.parse`), non-empty code block, `done_reason == "stop"` (clean `<|im_end|>` termination), and normal `eval_count / eval_duration` tokens/sec.
     - *Prompt 2 (Debugging):* Short buggy Python snippet -> assert root cause identified + corrected code block returned.
   - Inspect `ollama ps` immediately after inference to confirm single-model memory stays near `~1.3–1.5 GiB`.
   - Run the same prompt sequentially against `qwen2.5-coder-1.5b-base` to verify paired `/api/chat` parity prior to Phase 10 backend wiring.
4. **Source Preservation Check:**
   - Verify checksums/timestamps on `models/base/qwen2.5-coder-1.5b-instruct-4bit` and `models/adapters/qwen2.5-coder-1.5b-lora-v1` remain completely unchanged.
