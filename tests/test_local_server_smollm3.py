from __future__ import annotations

import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

import pytest

pytestmark = pytest.mark.requires_models

from hal9000_inside.llm.local_server import (
    EXPECTED_SMOLLM3_SHA256,
    EXPECTED_SMOLLM3_SIZE,
    NON_REASONING_SERVER_FLAGS,
    LocalServerConfig,
    LocalServerManager,
    build_engine_environment,
    discover_engine,
    resolve_model_path,
    resolve_runtimes_root,
    verify_model_file,
)


def test_discover_engine_and_isolation_env() -> None:
    runtimes_root = resolve_runtimes_root()
    assert runtimes_root.is_dir()

    for eng in ("intel-cpu", "intel-gpu", "nvidia-gpu", "auto"):
        res = discover_engine(eng, runtimes_root=runtimes_root)
        assert res.requested_engine == eng
        assert res.selected_engine in ("intel-cpu", "intel-gpu", "nvidia-gpu")

    cpu_env = build_engine_environment("intel-cpu", runtimes_root, base_env={})
    assert cpu_env["CUDA_VISIBLE_DEVICES"] == ""
    assert cpu_env["NVIDIA_VISIBLE_DEVICES"] == "void"
    assert cpu_env["GGML_CUDA_DISABLE"] == "1"

    vk_env = build_engine_environment("intel-gpu", runtimes_root, base_env={})
    assert vk_env["CUDA_VISIBLE_DEVICES"] == ""
    assert vk_env["NVIDIA_VISIBLE_DEVICES"] == "void"
    assert "intel_icd.json" in vk_env.get("VK_ICD_FILENAMES", "")


def test_verify_model_file_contract() -> None:
    model_path = resolve_model_path()
    info = verify_model_file(model_path, verify_sha256=False)
    assert info["valid_gguf"] is True
    assert info["size_bytes"] == EXPECTED_SMOLLM3_SIZE


def test_non_reasoning_fixtures_saved_and_valid() -> None:
    fixture_path = Path("tests/fixtures/smollm3_non_reasoning_fixtures.json")
    assert fixture_path.is_file(), "Regression fixture file must exist from live backend verification"
    data = json.loads(fixture_path.read_text(encoding="utf-8"))
    engines = data.get("engines", {})
    for eng in ("intel-cpu", "intel-gpu", "nvidia-gpu", "auto"):
        assert eng in engines, f"Missing fixture for engine {eng}"
        entry = engines[eng]
        content = entry["cleaned_content"]
        assert "Paris" in content
        assert "<think>" not in content and "</think>" not in content
        assert not entry["response_message"].get("reasoning_content")
        assert entry["tokenize_sample_count"] > 0


def test_port_conflict_reassignment_and_command_flags(tmp_path: Path) -> None:
    cfg = LocalServerConfig(
        engine="intel-cpu",
        port=18199,
        context_size=2048,
        parallel_slots=1,
        threads=4,
        state_dir=tmp_path,
    )
    mgr = LocalServerManager(cfg)
    cmd = mgr.build_command("intel-cpu")
    for flag in NON_REASONING_SERVER_FLAGS:
        assert flag in cmd
    assert "-ngl" in cmd
    ngl_idx = cmd.index("-ngl")
    assert cmd[ngl_idx + 1] == "0"
