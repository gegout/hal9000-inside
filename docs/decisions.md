# Architectural & Implementation Decisions Log (`docs/decisions.md`)

This document records implementation decisions resolved autonomously during the `SmolLM3` + Parallel Remote Second-Thought architecture rewrite (`v0.5.0`).

---

## Decision 1: Bundled Runtimes and Model Storage Path Resolution
- **Context**: Stage 2 requires bundling `llama-server` (`b11669`) and `SmolLM3-3B-Q4_K_M.gguf` inside HAL's distribution without depending on an external inference snap (`smollm2` or `smollm3`).
- **Resolution**:
  - Runtimes are bundled under `runtimes/<component>/` (`llamacpp` for `intel-cpu`, `llamacpp-vulkan` for `intel-gpu`, `llamacpp-cuda` for `nvidia-gpu`) and model weights under `models/smollm3-3b/SmolLM3-3B-Q4_K_M.gguf`.
  - Path resolution checks in order:
    1. Explicit path in `config.toml` / CLI (`engine.local_llm.model_path` / `runtime_dir`)
    2. `$SNAP/runtimes/` and `$SNAP/models/smollm3-3b/` when running inside a Snap
    3. Repository/distribution relative path `<repo_root>/snap_root/runtimes/` and `<repo_root>/models/smollm3-3b/`
    4. Reference fallback `/home/cgegout/projects/smollm3` or `/snap/smollm3/current` during development if local staging is symlinked/hardlinked.

## Decision 2: Default Managed Port for Bundled `llama-server`
- **Context**: Previously `smollm2` used port `8344` and external `smollm3` used `8366`.
- **Resolution**:
  - HAL's supervised `LocalServerManager` defaults to `127.0.0.1:8368` (configurable via `engine.local_llm.port`), with automatic port-conflict detection and PID lockfile ownership in `data_dir/llama_server.pid` so HAL never collides with any external service and never spawns duplicate workers.

## Decision 3: Strict Backend Isolation (`intel-cpu` and `intel-gpu` Never Activate NVIDIA)
- **Context**: Stage 2 requires that selecting `intel-cpu` or `intel-gpu` must never activate NVIDIA even on dual-GPU machines (like this Raptor Lake-P + RTX 5050 host).
- **Resolution**:
  - Each engine uses its dedicated `llama-server` binary and backend library directory (`llamacpp` has only `libggml-cpu-*.so`; `llamacpp-vulkan` has only `libggml-vulkan.so` + `libggml-cpu-*.so`; `llamacpp-cuda` has `libggml-cuda.so`).
  - Furthermore, when `engine` is `intel-cpu` or `intel-gpu`, `LocalServerManager` explicitly sets `CUDA_VISIBLE_DEVICES=""`, `NVIDIA_VISIBLE_DEVICES="void"`, and (for `intel-gpu`) sets `VK_ICD_FILENAMES` exclusively to the bundled Intel Mesa ICD files (`intel_icd.json:intel_hasvk_icd.json`).

## Decision 4: Token Counting for `remote_context` and `local_context` ($\le 64$ Tokens)
- **Context**: Stage 4 requires both `remote_context` and `local_context` summaries to be $\le 64$ tokens according to the SmolLM3 tokenizer.
- **Resolution**:
  - `ContextSummaryManager` queries `POST /tokenize` on the active `llama-server` (`{"content": text}`) to get the exact SmolLM3 token array and count (`len(tokens)`).
  - If a candidate summary exceeds 64 tokens, it is deterministically compressed to complete sentences/clauses and re-tokenized via `/tokenize` before activation; if validation fails or produces malformed text, the previous valid snapshot in SQLite is preserved.
  - For unit tests where `llama-server` is mocked out, a conservative BPE-calibrated fallback estimator (`ceil(word_count * 1.45 + punct_count * 0.5)`) is used, while integration tests verify against the real `/tokenize` endpoint.

## Decision 5: Deprecated CLI Flags and Config Migration
- **Context**: Stage 9 requires removing SmolLM2/Gemma4 paths, word-count routing ($\le 20$ words local / $> 20$ words remote), and two-independent-answer `--combine` behaviour while migrating deprecated CLI settings with clear messages.
- **Resolution**:
  - Passing `--combine` on `hal9000-inside run` logs and prints a clear deprecation notice: `"[DEPRECATED] '--combine' is now the default SmolLM3 + Parallel Second-Thought architecture and no longer needs to be specified."` and proceeds normally using the new architecture.
  - `hal9000-inside runlocal` remains supported for strictly offline/local-only SmolLM3 execution (disabling remote second-thought calls) and migrates any old `smollm2-135m` or `:8344` references to `smollm3-3b` with a clear notice.
  - Old config keys (`combine_mode`, `local_word_limit`, `smollm2` model/endpoint) are transparently migrated in `load_config()` with a logged migration notice.

## Decision 6: Foreground Audio Priority Under Local Inference Load
- **Context**: Stage 2 requires foreground audio priority under inference load so TTS playback and STT capture never stutter during CPU or GPU inference.
- **Resolution**:
  - `LocalServerManager` launches `llama-server` with `os.nice(5)` (lower CPU scheduling priority than the main HAL audio loop) and bounds CPU threads (`--threads` defaulting to `max(2, min(6, cpu_count // 2))`) and `--parallel 1` so audio synthesis/playback threads always have uncontested CPU cores.
