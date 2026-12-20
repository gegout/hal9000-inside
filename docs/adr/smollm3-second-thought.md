# ADR-0001: Local SmolLM3 Supervised Inference & Parallel Remote Second-Thought Architecture

- **Status**: Superseded in part by [ADR-0002](./0002-model-agnostic-two-mode-streaming.md) (v0.8.5)
- **Date**: 2026-10-24 (updated 2026-12-20)
- **Context**: `hal9000-inside` v0.5.0 architecture rewrite

> **Supersession Note (v0.8.5):** The local-first + parallel asynchronous second-thought + bounded `<local_context>` / `<remote_context>` architecture introduced here remains in effect, but model selection, prompt ordering, operating modes, and streaming segmentation are now governed by [ADR-0002](./0002-model-agnostic-two-mode-streaming.md). In particular, HAL 9000 is now **model-agnostic** over OpenAI-compatible endpoints (not tied to `SmolLM3-3B` or OpenRouter), uses KV-cache-friendly static-prefix-first prompt ordering (`build_conversation_messages`), separates Vocal Mode and Silent Chat prompts, and removes Push-to-Talk.

---

## 1. Context & Problem Statement

Previously (`v0.4.x`), `hal9000-inside` supported a dual-mode routing design (`--combine` and `runlocal`) that relied on:
1. An external inference snap (`smollm2`) or word-count routing ($\le 20$ words local / $> 20$ words remote), where local `SmolLM2-135M` only generated 5–8 word filler bridges while the user waited for a remote response, or where two independent answers had to be stitched together mid-stream.
2. External runtime dependencies outside HAL's own distribution.

This caused several architectural limitations:
- `SmolLM2-135M` could not provide substantive first-turn answers on its own; when used for bridge openings, reconciling two separate answers in real time risked repetition or awkward transitions.
- Relying on an external snap violated self-contained packaging and supervision requirements.
- Unthrottled per-turn remote calls or blocking remote tool loops delayed foreground voice responsiveness.

We are rewriting `hal9000-inside`'s inference and dialogue architecture around **bundled, supervised local `SmolLM3-3B` (`SmolLM3-3B-Q4_K_M.gguf`) in verified non-reasoning mode** paired with **asynchronous parallel remote reflection ("second thought")** via OpenRouter.

---

## 2. Reference Implementation Inspection (`/home/cgegout/projects/smollm3`)

Inspection of `/home/cgegout/projects/smollm3` and its built components revealed:
- **Model Weights**: `HuggingFaceTB/SmolLM3-3B-GGUF` (`SmolLM3-3B-Q4_K_M.gguf`, `1,915,305,312` bytes, SHA-256 `4de907d2d388a5508fb7cb443a06effe14cce3518b0a78d3bdd9e74d9edce989`), Apache-2.0 license.
- **Inference Server**: `llama.cpp` `llama-server` build `b11669` (`b11669-620d2225c`).
- **Backends & Build Flags**:
  1. `llamacpp` (CPU): `GGML_CPU_ALL_VARIANTS=ON`, `GGML_BACKEND_DL=ON`, `GGML_NATIVE=OFF`, `LLAMA_BUILD_SERVER=ON`. Uses `libggml-cpu-*.so` and `libgomp.so.1`. Launched with `-ngl 0`.
  2. `llamacpp-vulkan` (Intel GPU via Mesa Vulkan ICD): `GGML_VULKAN=ON`, `GGML_CPU_ALL_VARIANTS=ON`, `GGML_BACKEND_DL=ON`. Bundles `libggml-vulkan.so`, `libvulkan.so.1`, and Mesa Intel ICD manifests (`intel_icd.json`, `intel_hasvk_icd.json`). Launched with `-ngl 99`.
  3. `llamacpp-cuda` (NVIDIA GPU via CUDA 12.9): `GGML_CUDA=ON`, `CMAKE_CUDA_ARCHITECTURES="80;86;89;120"`, `GGML_CPU_ALL_VARIANTS=ON`, `GGML_BACKEND_DL=ON`. Bundles `libggml-cuda.so`, `libcudart.so.12`, `libcublas.so.12`, `libcublasLt.so.12`. Launched with `-ngl 99`.
- **Exposed HAL Engines**:
  - `intel-cpu`: Uses `llamacpp` runtime (`-ngl 0`), sets `CUDA_VISIBLE_DEVICES=""` and `GGML_VK_VISIBLE_DEVICES=""`.
  - `intel-gpu`: Uses `llamacpp-vulkan` runtime (`-ngl 99`), restricts `VK_ICD_FILENAMES` exclusively to the bundled Intel Mesa ICDs (`intel_icd.json:intel_hasvk_icd.json`) and sets `CUDA_VISIBLE_DEVICES=""` so NVIDIA hardware is **never** activated when `intel-gpu` is selected.
  - `nvidia-gpu`: Uses `llamacpp-cuda` runtime (`-ngl 99`).
  - `auto`: Probes hardware in order (`nvidia-gpu` if NVIDIA GPU + driver ready $\rightarrow$ `intel-gpu` if Intel GPU + `/dev/dri/renderD*` ready $\rightarrow$ `intel-cpu` fallback). If the selected GPU backend fails readiness during startup, `LocalServerManager` logs a clear diagnostic and automatically falls back to `intel-cpu`.

---

## 3. Exact Mechanism for Disabling SmolLM3 Reasoning

Inspection of the embedded GGUF Jinja chat template via `GET /props` on `llama-server` (`SmolLM3-3B-Q4_K_M.gguf`) established the exact dual mechanism:
1. **Template Variable (`enable_thinking`)**:
   ```jinja2
   {% if enable_thinking is not defined %}{% set enable_thinking = true %}{% endif %}
   {% if enable_thinking %}{% set reasoning_mode = "/think" %}{% else %}{% set reasoning_mode = "/no_think" %}{% endif %}
   ```
2. **System Prompt Tag (`/no_think`)**:
   ```jinja2
   {% if "/no_think" in system_message %}{% set reasoning_mode = "/no_think" %}{% endif %}
   ```
   When `reasoning_mode == "/no_think"`, the template injects `Reasoning Mode: /no_think` into the system metadata block and pre-fills the assistant generation prompt with an already-closed empty thought block:
   ```text
   <|im_start|>assistant
   <think>

   </think>
   ```
   Consequently, the model immediately generates spoken response tokens without spending any token budget on internal chain-of-thought.
3. **Defense-in-Depth Server & Request Flags**:
   - Server launch arguments: `--reasoning off --reasoning-budget 0 --reasoning-format deepseek`
   - Per-request JSON payload fields:
     - `"chat_template_kwargs": {"enable_thinking": False}`
     - `"reasoning_format": "deepseek"`
     - System prompt prefixed with `/no_think\n`
   - Post-response sanitization: `SmolLM3` in `/no_think` mode emits a single leading `\n` after `</think>\n`, so `.lstrip()` is always applied, and bare `"\n"` is never passed in `stop`. Any unexpected `reasoning_content` or `<think>...</think>` blocks are stripped before TTS/UI and logged as a diagnostic.

---

## 4. Target Dialogue Architecture

### 4.1 Local SmolLM3 Always Answers First
- Every accepted user turn is answered directly and substantively by local `SmolLM3-3B` in non-reasoning mode.
- Local prompt contract follows a strict 3-part system message order:
  1. `<remote_context>...</remote_context>` ($\le 64$ tokens, validated via `POST /tokenize` on `llama-server`)
  2. `<local_context>...</local_context>` ($\le 64$ tokens, validated via `POST /tokenize` on `llama-server`)
  3. HAL persona and behavioural instructions (prefixed with `/no_think`).
- Authoritative retrieved memories (with source IDs and provenance) are passed in a separate system/context message, followed by recent chronological turns and the current user question in its own `{"role": "user", "content": ...}` message.
- Separate length policies:
  - Pure social acknowledgements / disclosures: $\le 20$ spoken words.
  - Substantive local answers: complete, concise spoken answers (1–3 sentences, typically 15–65 words) with sentence-boundary cleanup so sentences are never silently cut off mid-thought.

### 4.2 Parallel Remote "Second Thought" & Single-Flight 30s Cadence
- For every accepted user turn (when online and configured), `SecondThoughtController` schedules a parallel remote assessment with OpenRouter (`meta-llama/llama-3.3-70b-instruct` or configured model) and research tools (`KnowledgeClient`, `WikipediaClient`, MCP tools).
- **Rate & Concurrency Policy**:
  - At most **one** remote call in flight at any time (`asyncio.Lock` single-flight).
  - Minimum **30.0 seconds** between remote call starts (`min_interval_seconds=30.0`), shared across active turn assessments and `SleepManager` background calls. No monetary cap.
  - **Latest-Turn Slot Replacement**: If a new user turn arrives before the next 30-second slot opens, the newest turn claims the pending slot and any older unstarted or superseded assessment is cancelled (unless it already produced a stored result).
- **Structured Remote Decision**:
  - `NO_RESPONSE_NEEDED`: Local SmolLM3 answer was accurate and sufficient; still updates `remote_context` and cognitive digest/memory.
  - `USEFUL_ADDITION`: Local answer was good, and remote found a high-value concise addition or newly retrieved evidence; spoken after local speech completes if the user has not moved on.
  - `NECESSARY_CORRECTION`: Local answer contained a factual error or missed a critical constraint; spoken explicitly as `"I need to correct something..."` without rewriting historical transcript records.
  - `CLARIFICATION_REQUIRED`: Ambiguity detected; proposes a concise clarification.
  - `RESEARCH_NEEDED`: Invokes multi-source research tools (`knowledge_search`, `knowledge_fetch`, `web_search_wikipedia`), records concrete tool evidence and failure classifications in `TaskLedger`, synthesizes findings, and delivers them cleanly.
- **Cognitive Integration**:
  - Every completed second-thought assessment feeds into `remote_context` ($\le 64$ tokens) and enqueues updates through the existing `CognitiveScheduler`, `TurnDigestAnalyzer`, `CuriosityEngine`, and `MemoryStore`.
