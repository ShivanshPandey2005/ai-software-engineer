# Conversion & Ollama Integration Report (`qwen2.5-coder-1.5b-ft`)

**Source Adapter:** [adapters.safetensors](file:///Users/shivanshpandey/Downloads/custom_software/models/adapters/qwen2.5-coder-1.5b-lora-v1/adapters.safetensors) ([adapter_config.json](file:///Users/shivanshpandey/Downloads/custom_software/models/adapters/qwen2.5-coder-1.5b-lora-v1/adapter_config.json))  
**Source MLX Base (Preserved Untouched):** [model.safetensors](file:///Users/shivanshpandey/Downloads/custom_software/models/base/qwen2.5-coder-1.5b-instruct-4bit/model.safetensors) ([config.json](file:///Users/shivanshpandey/Downloads/custom_software/models/base/qwen2.5-coder-1.5b-instruct-4bit/config.json))  
**Quantized Final GGUF:** [qwen2.5-coder-1.5b-ft-Q4_K_M.gguf](file:///Users/shivanshpandey/Downloads/custom_software/models/quantized/qwen2.5-coder-1.5b-ft-Q4_K_M.gguf) (`986,048,384` bytes / `940.37 MiB`)  
**Ollama Tag & Modelfile:** `qwen2.5-coder-1.5b-ft:latest` ([Modelfile.ft](file:///Users/shivanshpandey/Downloads/custom_software/ollama/Modelfile.ft))  
**Target Hardware:** Apple A18 Pro (`arm64`, `8.0 GB` unified memory, macOS `26.7.1`)  
**Status:** **PHASES 1–4 COMPLETE — ORIGINAL BASE WEIGHTS, ADAPTER CHECKPOINTS & MAIN `.venv` UNMODIFIED**

---

## 1. Phase 1 — Tool Installation & Environment Verification

### Exact Commands Executed
```bash
# 1. Install Ollama via Homebrew and clone llama.cpp
brew install ollama
mkdir -p tools
git clone --depth 1 https://github.com/ggml-org/llama.cpp.git tools/llama.cpp

# 2. Build llama-quantize natively for Apple Silicon (Metal + Accelerate, capped at -j4)
cmake -S tools/llama.cpp -B tools/llama.cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build tools/llama.cpp/build --target llama-quantize -j4

# 3. Create isolated conversion environment (.venv-gguf) without touching .venv
/opt/homebrew/bin/python3.12 -m venv .venv-gguf
.venv-gguf/bin/pip install --upgrade pip
.venv-gguf/bin/pip install -r tools/llama.cpp/requirements/requirements-convert_hf_to_gguf.txt
```

### Verified Versions & Isolation Check
| Component | Status | Verified Path / Version | Notes |
| --- | --- | --- | --- |
| `ollama` CLI | **Installed** | `/opt/homebrew/bin/ollama` (`0.40.21`) | Kept stopped during Phases 2–3 |
| `llama.cpp` converter | **Installed** | [convert_hf_to_gguf.py](file:///Users/shivanshpandey/Downloads/custom_software/tools/llama.cpp/convert_hf_to_gguf.py) (`llama.cpp 1.1.1-dev`) | Supports `Qwen2ForCausalLM` natively |
| `llama-quantize` binary | **Built (`Release`)** | `tools/llama.cpp/build/bin/llama-quantize` | AppleClang `21.0.0`, Metal + NEON dotprod/i8mm/SME |
| `.venv-gguf` packages | **Isolated (`714 MB`)** | `torch 2.11.0`, `gguf 0.19.0`, `transformers 4.57.6`, `numpy 2.2.6`, `safetensors 0.8.0`, `sentencepiece 0.2.3` | Dedicated strictly to offline GGUF conversion |
| Main project `.venv` | **Untouched (`905 MB`)** | `mlx 0.32.5`, `mlx-lm 0.32.2`, `transformers 5.24.1` (`torch`: NOT INSTALLED, `gguf`: NOT INSTALLED) | Zero modifications to training/eval environment |

---

## 2. Phase 2 — Adapter Fusion & Dequantization (`models/fused/qwen2.5-coder-1.5b-ft-hf`)

### Exact Command & Telemetry
```bash
test ! -e models/fused/qwen2.5-coder-1.5b-ft-hf && /usr/bin/time -l .venv/bin/python -m mlx_lm fuse \
  --model models/base/qwen2.5-coder-1.5b-instruct-4bit \
  --adapter-path models/adapters/qwen2.5-coder-1.5b-lora-v1 \
  --save-path models/fused/qwen2.5-coder-1.5b-ft-hf \
  --dequantize
```
- **Execution Telemetry:** `40.84 s` wall clock, **`0` swaps**, peak memory footprint **`4,291,413,720` bytes (`4.00 GiB`)**, max CPU RSS `419,627,008` bytes (`400.2 MiB`).

### Tensor Integrity & Config Verification
Verified via PyTorch + `safetensors` on `models/fused/qwen2.5-coder-1.5b-ft-hf/model.safetensors`:
- **Tensors:** `338 / 338` tensors (`torch.bfloat16`), exact total `1,543,714,304` elements (`~2.9G` shard).
- **Numerical Health:** `0` NaN tensors, `0` Inf tensors; adapted `model.layers.20.self_attn.q_proj.weight` verified (`shape=(1536, 1536)`, `norm=33.5957`).
- **Tied Embeddings:** `model.embed_tokens.weight` present with shape `(151936, 1536)`; `lm_head.weight` intentionally omitted (`has lm_head.weight: False`).
- **Config ([config.json](file:///Users/shivanshpandey/Downloads/custom_software/models/fused/qwen2.5-coder-1.5b-ft-hf/config.json)):** `architectures=["Qwen2ForCausalLM"]`, `model_type="qwen2"`, `tie_word_embeddings=true`, `quantization` and `quantization_config` cleanly removed.

### Tokenizer Serialization Compatibility Catch & Explicit Resolution
During `convert_hf_to_gguf.py --dry-run`, `transformers 4.57.6` in `.venv-gguf` failed in `get_vocab_base()` with:
`AttributeError: 'list' object has no attribute 'keys'` (`tokenization_utils_base.py:1210`) because `.venv` (`transformers 5.24.1`) wrote `"extra_special_tokens"` as a JSON list into `tokenizer_config.json` and omitted `vocab.json` / `merges.txt`.

Before touching anything, semantic equality between the fused tokenizer and the cached official `Qwen/Qwen2.5-Coder-1.5B-Instruct` snapshot (`~/.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-1.5B-Instruct/snapshots/2e1fd397ee46e1388853d2af2c993145b0f1098a`) was verified (`get_vocab` exact match `151,665` tokens, `22` added tokens match, `chat_template` exact string match, sample `34`-token encode exact match). The original HF tokenizer serialization bundle was then copied read-only into `models/fused/qwen2.5-coder-1.5b-ft-hf/`:
```bash
HF_SNAP=$(echo ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-1.5B-Instruct/snapshots/*)
cp -L "$HF_SNAP/tokenizer_config.json" "$HF_SNAP/tokenizer.json" "$HF_SNAP/vocab.json" "$HF_SNAP/merges.txt" \
  models/fused/qwen2.5-coder-1.5b-ft-hf/
```
Re-running `--dry-run` immediately succeeded (`n_tensors = 338, total_size = 3.1G`).

---

## 3. Phase 3 — F16 GGUF Export & Q4_K_M Quantization (`models/quantized/`)

### Stage 3A — Convert HF `BF16` $\rightarrow$ `F16` GGUF
```bash
mkdir -p models/quantized
.venv-gguf/bin/python tools/llama.cpp/convert_hf_to_gguf.py \
  models/fused/qwen2.5-coder-1.5b-ft-hf \
  --outfile models/quantized/qwen2.5-coder-1.5b-ft-f16.gguf \
  --outtype f16
```
- **Execution Telemetry:** `20.21 s` wall (`6.79 s` user, `5.23 s` sys), **`0` swaps**, peak memory footprint **`1,864,796,176` bytes (`1.74 GiB`)**.
- **Output Artifact:** [qwen2.5-coder-1.5b-ft-f16.gguf](file:///Users/shivanshpandey/Downloads/custom_software/models/quantized/qwen2.5-coder-1.5b-ft-f16.gguf) (`3,093,669,248` bytes / `2.8812 GiB`, SHA-256 `b8e598f8fec1d0dad3b103126741ba139620e201af3311c417bb72294fa49491`).
- **`GGUFReader` Verification (`F16`):**
  - `general.architecture`: `qwen2`, `general.file_type`: `1` (`F16`), `general.quantization_version`: `2`
  - `qwen2.block_count`: `28`, `embedding_length`: `1536`, `feed_forward_length`: `8960`, `attention.head_count`: `12`, `attention.head_count_kv`: `2`, `context_length`: `32768`, `rope.freq_base`: `1000000.0`
  - `tokenizer.ggml.model`: `gpt2`, `tokenizer.ggml.pre`: `qwen2`, `tokens`: `151,936`, `bos_token_id`: `151643`, `eos_token_id`: `151645` (`<|im_end|>`)
  - Tensors (`338`): `{'F16': 197, 'F32': 141}`; `token_embd.weight` present (`{1536, 151936}`, `F16`), `output.weight` absent (`tie_word_embeddings=true`).

### Stage 3B — Quantize `F16` GGUF $\rightarrow$ `Q4_K_M`
```bash
./tools/llama.cpp/build/bin/llama-quantize \
  models/quantized/qwen2.5-coder-1.5b-ft-f16.gguf \
  models/quantized/qwen2.5-coder-1.5b-ft-Q4_K_M.gguf \
  Q4_K_M 4
```
- **Execution Telemetry:** `40.50 s` wall (`28,144.67 ms` quantize + Metal shader compilation), **`0` swaps**, peak memory footprint **`1,699,710,752` bytes (`1.58 GiB`)**.
- **Output Artifact:** [qwen2.5-coder-1.5b-ft-Q4_K_M.gguf](file:///Users/shivanshpandey/Downloads/custom_software/models/quantized/qwen2.5-coder-1.5b-ft-Q4_K_M.gguf) (`986,048,384` bytes / `940.37 MiB`, `934.69 MiB` payload = `5.0792 BPW`, SHA-256 `6de61bb7c8c596756f9c3860928f6f9163c5a8e87059421f66c13665f1a04b56`).
- **`GGUFReader` Verification (`Q4_K_M`):**
  - `general.architecture`: `qwen2`, `general.file_type`: `15` (`Q4_K_M`)
  - Tensors (`338`): `{'F32': 141, 'Q6_K': 29, 'Q4_K': 168}` (`token_embd.weight` automatically upgraded to `Q6_K` at `182.57 MiB`; all `attn_v` / `ffn_down` selected matrices `Q6_K`; norms/QKV biases `F32`; remaining linear weights `Q4_K`).

---

## 4. Phase 4 — Ollama Registration & Smoke Test Results

### Model Registration ([Modelfile.ft](file:///Users/shivanshpandey/Downloads/custom_software/ollama/Modelfile.ft))
Configured with exact Qwen2.5 ChatML template (`<|im_start|>`/`<|im_end|>`), training system prompt, `PARAMETER num_ctx 4096`, and stop tokens (`<|im_start|>`, `<|im_end|>`, `<|endoftext|>`):
```bash
OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_NUM_PARALLEL=1 OLLAMA_HOST=127.0.0.1:11434 ollama serve &
ollama create qwen2.5-coder-1.5b-ft -f ollama/Modelfile.ft
ollama list
ollama show qwen2.5-coder-1.5b-ft
```
- **Verified Registry (`ollama list` / `ollama ps`):**
  - `qwen2.5-coder-1.5b-ft:latest` (`ID 7b2cbec0496a`, disk `986 MB`, `architecture=qwen2`, `quantization=Q4_K_M`)
  - Ollama blob SHA-256 matches `qwen2.5-coder-1.5b-ft-Q4_K_M.gguf` (`6de61bb7c8c596756f9c3860928f6f9163c5a8e87059421f66c13665f1a04b56`).
  - During inference (`ollama ps` / `/api/ps`): **only `1` model loaded**, **`100% GPU`** (`llamacpp` Metal), `size = 1,169,371,954` bytes (`1.2 GB` / `1.09 GiB` VRAM), `context_length = 4096`. System swap expanded temporarily from `2,675.50 MB` to `3,969.56 MB` while loaded alongside desktop apps, then the temporary `ollama serve` daemon was cleanly stopped (`ollama stop` + `kill`) after testing.

### Smoke Test Telemetry (`http://127.0.0.1:11434/api/chat`, `temperature=0.0`, `num_ctx=4096`, `num_predict=384`)
| Category | Wall (ms) | Load (ms) | Prompt / Gen Tokens | Speed (tok/s) | Stop Reason | Python AST | Observed Output Quality (Honest Assessment) |
| --- | ---: | ---: | --- | ---: | --- | --- | --- |
| `code_generation` (`chunk_list`) | `6,839.8` | `1,783.9` (cold) | `88` / `176` | `38.25` | `stop` | `True` | Clean typed Python & docstring, clean `<\|im_end\|>` stop. Edge-case bug: checks `if not items: return []` *before* `if size <= 0: raise ValueError(...)`. |
| `debugging` (`remove_evens`) | `2,636.5` | `0.4` | `87` / `81` | `34.45` | `stop` | `True` | Valid syntax, clean stop, **incorrect fix**: proposed `for i in range(len(nums)): if nums[i] % 2 == 0: del nums[i]`, which still mutates during forward indexing (`IndexError`), consistent with Run 1 debugging limits noted in the post-training audit. |
| `dsa` (`is_valid_parentheses`) | `12,852.0` | `0.9` | `81` / `384` | `30.44` | `length` | `True` | Correct `O(n)` stack solution + `8` accurate unit assertions; prose explanation truncated at `num_predict=384` cap before final complexity sentence. |
| `code_explanation` (`retry` decorator) | `13,294.8` | `2.3` | `158` / `384` | `30.15` | `length` | `N/A` | Accurate step-by-step explanation (`functools.wraps`, retry loop, exponential backoff); hit `num_predict=384` cap during step 4 before finishing edge cases. |

- **Protocol & Runtime Errors:** **Zero** Ollama runtime errors, Metal faults, EOS runaways, or crashes across all requests.

---

## 5. Artifact Footprint & Source Preservation Check

Verified after daemon shutdown (`No active ollama or mlx_lm processes`, `34 GiB` free of `228 GiB`):

| Directory / File | Disk Usage / Size | Timestamp / Integrity |
| --- | ---: | --- |
| `models/base/qwen2.5-coder-1.5b-instruct-4bit/` | `839 MB` (`model.safetensors = 868,629,082 B`) | `Dec 6 06:40` (**Untouched**) |
| `models/adapters/qwen2.5-coder-1.5b-lora-v1/` | `24 MB` (`adapters.safetensors = 2,497,233 B`) | `Dec 6 10:03` (**Untouched**) |
| `models/fused/qwen2.5-coder-1.5b-ft-hf/` | `2.9 GB` | Fused `BF16` HF checkpoint + compatible tokenizer bundle |
| `models/quantized/qwen2.5-coder-1.5b-ft-f16.gguf` | `3.09 GB` (`3,093,669,248 B`) | Verified `F16` GGUF |
| `models/quantized/qwen2.5-coder-1.5b-ft-Q4_K_M.gguf` | `986 MB` (`986,048,384 B`) | Verified `Q4_K_M` GGUF (matches Ollama blob SHA-256) |
| `.venv/` / `.venv-gguf/` / `tools/llama.cpp/` | `905 MB` / `714 MB` / `331 MB` | Main `.venv` untouched; converter deps isolated |
| `~/.ollama/models/` | `952 MB` | Registered `qwen2.5-coder-1.5b-ft:latest` (`7b2cbec0496a`) |

### Starting Ollama Manually for Local Inference (8 GB Safe Flags)
```bash
OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_NUM_PARALLEL=1 OLLAMA_HOST=127.0.0.1:11434 ollama serve
# In another shell:
ollama run qwen2.5-coder-1.5b-ft
```
*(Remember to stop `ollama serve` before running any MLX training or MLX evaluation scripts on this `8 GB` Mac.)*
