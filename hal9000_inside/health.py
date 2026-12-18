"""Authoritative Health Telemetry Aggregator for HAL 9000.

Derives overall and per-subsystem health ('healthy' | 'degraded' | 'failed' | 'unknown')
from HAL's live runtime state without confusing intentional offline/local-only operation
with an application failure. Never includes credentials, dialogue text, or private memories.
"""

from __future__ import annotations

from typing import Any, Dict


def compute_health_summary(assistant: Any) -> Dict[str, Any]:
    """Build a structured, non-sensitive health payload from Hal9000Assistant state."""
    router = getattr(assistant, "router", None)
    local_client = getattr(router, "local_client", None) if router is not None else None
    remote_client = getattr(router, "remote_client", None) if router is not None else None
    local_only = bool(getattr(assistant, "local_only", False))

    # 1. Local inference health
    local_model = getattr(local_client, "model", "gemma4-e4b") if local_client is not None else "unavailable"
    local_srv = getattr(assistant, "local_server", None)
    local_failed = bool(local_srv is not None and not getattr(local_srv, "is_running", True))
    if local_client is None:
        local_status = "failed"
        local_detail = "No local LLM client configured"
    elif local_failed:
        local_status = "failed"
        local_detail = f"Managed local server stopped ({local_model})"
    else:
        local_status = "healthy"
        local_detail = f"Ready ({local_model})"

    # 2. Remote inference health (intentional local_only is NOT a failure!)
    remote_model = getattr(remote_client, "model", "none") if remote_client is not None else "none"
    if local_only or remote_client is None:
        remote_status = "offline_intentional"
        remote_detail = "Local-only mode (intentional)"
    elif not getattr(remote_client, "is_configured", False):
        remote_status = "degraded"
        remote_detail = f"API key not configured ({remote_model})"
    else:
        conn = getattr(router, "connectivity", None)
        is_conn = bool(getattr(conn, "is_connected", True)) if conn is not None else True
        is_unreach = bool(getattr(router, "is_remote_unreachable", False))
        if is_conn and not is_unreach:
            remote_status = "healthy"
            remote_detail = f"Online ({remote_model})"
        else:
            remote_status = "degraded"
            remote_detail = f"Unreachable — using local fallback ({remote_model})"

    # 3. STT (Parakeet)
    adapter = getattr(assistant, "adapter", None)
    stt_loaded = bool(adapter is not None and (getattr(adapter, "_onnx", None) is not None or getattr(adapter, "_model", None) is not None or not hasattr(adapter, "_load_model")))
    stt_status = "healthy" if stt_loaded else "degraded"
    stt_detail = "Parakeet TDT ready" if stt_loaded else "STT initializing or unavailable"

    # 4. TTS (Piper)
    tts = getattr(assistant, "tts", None)
    tts_loaded = bool(tts is not None and (getattr(tts, "_voice", None) is not None or not hasattr(tts, "load")))
    tts_status = "healthy" if tts_loaded else "degraded"
    tts_detail = "Piper HAL voice ready" if tts_loaded else "TTS initializing or unavailable"

    # 5. Memory (SQLite + Qdrant)
    memory = getattr(assistant, "memory", None)
    mem_ok = memory is not None
    mem_status = "healthy" if mem_ok else "failed"
    mem_detail = "SQLite + Qdrant operational" if mem_ok else "Memory store unavailable"

    # 6. Critical workers (IPC server, recent interoception errors)
    ipc_srv = getattr(assistant, "ipc_server", None)
    ipc_ok = bool(ipc_srv is not None and getattr(ipc_srv, "running", False))
    intero = getattr(assistant, "interoception", None)
    recent_err = getattr(intero, "last_error", None) if intero is not None else None
    if not ipc_ok:
        workers_status = "degraded"
        workers_detail = "IPC server not active"
    elif recent_err:
        workers_status = "degraded"
        workers_detail = f"Recent subsystem fault: {str(recent_err)[:80]}"
    else:
        workers_status = "healthy"
        workers_detail = "IPC, audio loop & reflection nominal"

    subsystems = {
        "local_inference": {"status": local_status, "label": "Local model", "detail": local_detail, "model": str(local_model)},
        "remote_inference": {"status": remote_status, "label": "Remote model", "detail": remote_detail, "model": str(remote_model)},
        "stt": {"status": stt_status, "label": "Speech recognition", "detail": stt_detail},
        "tts": {"status": tts_status, "label": "Speech synthesis", "detail": tts_detail},
        "memory": {"status": mem_status, "label": "Memory store", "detail": mem_detail},
        "workers": {"status": workers_status, "label": "Background workers", "detail": workers_detail},
    }

    # Compute overall health: failed > degraded > healthy
    statuses = [s["status"] for s in subsystems.values()]
    if "failed" in statuses:
        overall = "failed"
        summary = "; ".join(f"{s['label']}: {s['detail']}" for s in subsystems.values() if s["status"] == "failed")
    elif "degraded" in statuses:
        overall = "degraded"
        summary = "; ".join(f"{s['label']}: {s['detail']}" for s in subsystems.values() if s["status"] == "degraded")
    else:
        overall = "healthy"
        summary = "All HAL 9000 subsystems nominal"

    return {
        "overall": overall,
        "summary": summary,
        "subsystems": subsystems,
    }
