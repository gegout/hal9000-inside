# v0.9.0 Run D — Packaging Alignment and Acceptance Build

- **Date:** 2026-12-20
- **Baseline reference:** `v0.8.6` (`cf92d1b0fbe94931220ed06fb4a57a36b4718005`)
- **Preceding run:** Run C (`86e8bc6`)

## Scope Delivered

1. **Version Bump to `0.9.0`**
   - Updated version consistently across `pyproject.toml`, `setup.py`, `snapcraft.yaml`, `hal9000_inside/__init__.py`, `README.md`, and `docs/GNOME_TOP_BAR_INTEGRATION.md`.
2. **Strict-Confinement `snapcraft.yaml` Alignment**
   - Preserved `base: core24` and `confinement: strict`.
   - Removed stale missing `snap_root/runtimes/` and `models/smollm3-3b` dump references and updated the description to document the separately provisioned local OpenAI-compatible Gemma 4 E4B endpoint (`http://localhost:8336/v1`).
3. **Python Packaging (`uv build`)**
   - Built wheel and sdist cleanly:
     - `dist/hal9000_inside-0.9.0-py3-none-any.whl` (130 files, verified `hal9000_inside/turn_pipeline.py` & `defaults.py` included)
       - SHA256: `4c44666b9c418634494820d185965d3379719b52dbbe3de8bc129f4d781fe682`
     - `dist/hal9000_inside-0.9.0.tar.gz`
       - SHA256: `e45e46ebdab67e4e5e9f53747f5739c279aa36d7e7c4c937b7bdf43d6f3a5dd9`
4. **Snap Build & Confinement Smoke**
   - **Status: `BLOCKED`** — `snapcraft` is not installed on this host (`which snapcraft` empty).
   - **Recovery command:**
     ```bash
     sudo snap install snapcraft --classic
     snapcraft pack
     sudo snap install --dangerous hal9000-inside_0.9.0_amd64.snap
     HAL_TEST_ALLOW_SNAP=1 .venv/bin/pytest tests/test_snap_confinement_smoke.py
     ```

## Verification Results

- **Automated regression suite (`./scripts/check.sh`):** **303 passed, 0 failed, 15 skipped** in 31.74s (`hal9000-inside 0.9.0: core imports OK`).
- **Clean 20-Turn Real-Model Benchmark (`docs/reports/v090-run-D-bench.json` vs `docs/reports/v090-baseline.json`):**

| Metric | `v0.8.6` Baseline p50 / p95 | `v0.9.0` Run D p50 / p95 | Delta (p50 / p95) |
| --- | ---: | ---: | ---: |
| `voice_first_token_ms` | 141.81 / 432.67 ms | **97.23 / 148.00 ms** | **-44.58 / -284.67 ms** |
| `voice_first_sentence_ms` | 231.43 / 549.23 ms | **190.33 / 254.54 ms** | **-41.10 / -294.69 ms** |
| `voice_device_write_ms` | 326.98 / 699.69 ms | **298.16 / 413.40 ms** | **-28.82 / -286.29 ms** |
| `voice_last_audio_ms` | 733.53 / 1204.21 ms | **675.39 / 986.63 ms** | **-58.14 / -217.58 ms** |
| `silent_chat_first_visible_token_ms` | 54.82 / 98.53 ms | **48.27 / 54.99 ms** | **-6.55 / -43.54 ms** |
| `stop_to_silence_control_ms` | 0.00 / 0.01 ms | **0.00 / 0.00 ms** | 0.00 / -0.01 ms |
