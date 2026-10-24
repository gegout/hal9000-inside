# Run A Report — Stages 1–2 (SmolLM3 Reference Inspection & Bundled Supervised Local Inference)

## 1. Summary

Run A (Stages 1 and 2) is complete and verified against the live hardware on this System76 host (`x86_64` Intel Raptor Lake-P + Intel Iris Xe GPU + NVIDIA GeForce RTX 5050 Max-Q / Mobile GPU).

- **ADR Recorded**: [`docs/adr/smollm3-second-thought.md`](file:///home/cgegout/projects/hal9000-inside/docs/adr/smollm3-second-thought.md)
- **Decisions Recorded**: [`docs/decisions.md`](file:///home/cgegout/projects/hal9000-inside/docs/decisions.md)
- **Supervisor Implemented**: [`hal9000_inside/llm/local_server.py`](file:///home/cgegout/projects/hal9000-inside/hal9000_inside/llm/local_server.py) (`LocalServerManager`, `LocalServerConfig`, `discover_engine`, `build_engine_environment`, `verify_model_file`)
- **Regression Fixtures Captured**: [`tests/fixtures/smollm3_non_reasoning_fixtures.json`](file:///home/cgegout/projects/hal9000-inside/tests/fixtures/smollm3_non_reasoning_fixtures.json)
- **Unit & Fixture Tests**: [`tests/test_local_server_smollm3.py`](file:///home/cgegout/projects/hal9000-inside/tests/test_local_server_smollm3.py) (`4 passed`)

---

## 2. Verified Non-Reasoning Mechanism

Inspected `/home/cgegout/projects/smollm3` and the embedded Jinja `tokenizer.chat_template` inside `SmolLM3-3B-Q4_K_M.gguf` (`1,915,306,528` bytes, SHA-256 `4de907d2d388a5508fb7cb443a06effe14cce3518b0a78d3bdd9e74d9edce989`):

1. **Server Launch Flags**:
   - `--reasoning off --reasoning-budget 0 --reasoning-format deepseek`
2. **Request Payload Contract**:
   - `"chat_template_kwargs": {"enable_thinking": False}`
   - `"reasoning_format": "deepseek"`
   - `/no_think` line in the `system` prompt after `<remote_context>` and `<local_context>`
3. **Response Handling**:
   - In `/no_think` mode, the GGUF template pre-fills `<|im_start|>assistant\n<think>\n\n</think>\n` and `SmolLM3-3B` emits a leading `\n` before the answer tokens.
   - `message.content.lstrip()` yields clean text with `reasoning_content` empty/absent and zero `<think>` tags.

---

## 3. Live Verification Across All Selected Backends

All four engine options (`intel-cpu`, `intel-gpu`, `nvidia-gpu`, `auto`) were started via `LocalServerManager` using the bundled `llama-server` (`b11669`) binaries in `runtimes/{llamacpp,llamacpp-vulkan,llamacpp-cuda}` and verified with live `/health`, `/props`, `/v1/models`, `/tokenize`, and `/v1/chat/completions` requests:

| Requested Engine | Active Engine | Startup Time | Inference Time (96 max_tokens) | `/tokenize` Verified | NVIDIA Isolated? | Non-Reasoning Verified? | Sample Output |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `intel-cpu` | `intel-cpu` | `2.134 s` | `7.314 s` | Yes (`9` tokens) | Yes (`CUDA_VISIBLE_DEVICES=""`, `NVIDIA_VISIBLE_DEVICES="void"`) | Yes (0 `<think>`, empty `reasoning_content`) | `"The capital of France is Paris. It is notable as a cultural, historical, and economic hub, home to iconic landmarks like the Eiffel Tower and the Louvre."` |
| `intel-gpu` | `intel-gpu` | `2.531 s` | `2.563 s` | Yes (`9` tokens) | Yes (`VK_ICD_FILENAMES` restricted to Intel ICDs, `CUDA_VISIBLE_DEVICES=""`) | Yes (0 `<think>`, empty `reasoning_content`) | `"The capital of France is Paris. It is notable for being a center of art, fashion, and culture, as well as a hub for international diplomacy and business."` |
| `nvidia-gpu` | `nvidia-gpu` | `1.763 s` | `5.644 s` | Yes (`9` tokens) | N/A (CUDA enabled) | Yes (0 `<think>`, empty `reasoning_content`) | `"The capital of France is Paris. It is notable for being a major cultural, historical, and economic hub, as well as the birthplace of many influential artists and thinkers."` |
| `auto` | `intel-gpu` | `2.031 s` | `2.052 s` | Yes (`9` tokens) | Yes (`intel-gpu` selected) | Yes (0 `<think>`, empty `reasoning_content`) | `"The capital of France is Paris, notable for its rich history, art, fashion, and as the birthplace of the Enlightenment and the French Revolution."` |
