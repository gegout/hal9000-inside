"""Authoritative Health Telemetry & Doctor Checks for HAL 9000.

Runs real diagnostic checks (local model endpoint & model presence, remote API
connectivity, Cognition MCP health, Parakeet STT model, Piper TTS model, E5/Qdrant
memory, ALSA audio devices, and daemon workers) without confusing intentional
local-only operation with an application failure. Never includes credentials,
dialogue text, or private memories.
"""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Optional

_DOCTOR_CACHE_LOCK = threading.Lock()
_DOCTOR_CACHE_DATA: Optional[Dict[str, Any]] = None
_DOCTOR_CACHE_TS: float = 0.0
_DOCTOR_REFRESH_IN_FLIGHT: bool = False
_DOCTOR_CACHE_TTL_SEC = 45.0


def _http_get_json(url: str, headers: Optional[Dict[str, str]] = None, timeout: float = 1.8) -> tuple[int, Any, Optional[str]]:
    req_headers = {"User-Agent": "hal9000-doctor"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(raw), None
            except Exception:
                return resp.status, raw, None
    except urllib.error.HTTPError as e:
        return int(e.code), None, f"HTTP {e.code}"
    except Exception as e:
        return 0, None, str(e)[:80]


def run_doctor_checks(
    config: Optional[Dict[str, Any]] = None,
    assistant: Any = None,
    timeout: float = 1.8,
) -> Dict[str, Any]:
    """Run real doctor probes for models, connections, audio, and storage.

    Safe to call both inside a running HAL daemon and standalone via
    `hal9000-inside doctor --json` when HAL is stopped.
    """
    from .config import load_config
    try:
        from .llm.client import load_gemini_api_key, load_openrouter_api_key
    except ModuleNotFoundError:
        def load_gemini_api_key() -> str:
            return os.environ.get("GEMINI_API_KEY", "").strip()
        def load_openrouter_api_key() -> str:
            return os.environ.get("OPENROUTER_API_KEY", "").strip()
    try:
        from .llm.router import DEFAULT_LOCAL_ENDPOINT, DEFAULT_LOCAL_MODEL
    except ModuleNotFoundError:
        DEFAULT_LOCAL_ENDPOINT = "http://localhost:8336/v1"
        DEFAULT_LOCAL_MODEL = "gemma4-e4b"
    from .tts import resolve_config_path, resolve_model_path

    cfg = config if isinstance(config, dict) else load_config()
    cfg_files = cfg.get("files", {})
    cfg_llm = cfg.get("engine", {}).get("llm", {})
    local_only = bool(getattr(assistant, "local_only", False)) if assistant is not None else False

    # 1. Local inference endpoint + model availability
    local_base_url = str(cfg_llm.get("local_base_url", DEFAULT_LOCAL_ENDPOINT)).rstrip("/")
    local_model_id = str(cfg_llm.get("local_model", DEFAULT_LOCAL_MODEL))
    code, body, err = _http_get_json(f"{local_base_url}/models", timeout=timeout)
    if code == 200:
        model_ids = []
        if isinstance(body, dict) and isinstance(body.get("data"), list):
            model_ids = [str(m.get("id", "")) for m in body["data"] if isinstance(m, dict)]
        if not model_ids or any(local_model_id in mid or mid in local_model_id for mid in model_ids):
            local_status = "healthy"
            local_detail = f"{local_model_id} reachable at {local_base_url}"
        else:
            local_status = "degraded"
            local_detail = f"Endpoint up, but '{local_model_id}' not listed ({', '.join(model_ids[:2])})"
    else:
        local_status = "failed"
        local_detail = f"Unreachable at {local_base_url} ({err or 'offline'})"

    # 2. Remote inference API key + live reachability
    remote_base_url = str(cfg_llm.get("remote_base_url", "")).rstrip("/")
    remote_model_id = str(cfg_llm.get("remote_model", "gemini-4-neon"))
    if local_only:
        remote_status = "offline_intentional"
        remote_detail = "Local-only mode (intentional)"
    elif not remote_base_url:
        remote_status = "offline_intentional"
        remote_detail = "No remote endpoint configured"
    else:
        is_gemini = "generativelanguage.googleapis.com" in remote_base_url.lower()
        api_key = load_gemini_api_key() if is_gemini else load_openrouter_api_key()
        if not api_key:
            remote_status = "degraded"
            remote_detail = f"API key not set ({remote_model_id})"
        else:
            probe_url = f"{remote_base_url}/models"
            hdrs = {"Authorization": f"Bearer {api_key}"}
            if is_gemini:
                # Gemini OpenAI-compat /models accepts Bearer token or x-goog-api-key
                hdrs["x-goog-api-key"] = api_key
            r_code, _r_body, r_err = _http_get_json(probe_url, headers=hdrs, timeout=timeout)
            if r_code in (200, 204):
                remote_status = "healthy"
                remote_detail = f"{remote_model_id} connected"
            elif r_code in (401, 403):
                remote_status = "failed"
                remote_detail = f"Authentication failed (HTTP {r_code})"
            elif r_code > 0:
                remote_status = "degraded"
                remote_detail = f"API returned HTTP {r_code} ({remote_model_id})"
            else:
                remote_status = "degraded"
                remote_detail = f"Unreachable ({r_err or 'network error'})"

    # 3. Cognition MCP connection (Canonical knowledge server on tailnet)
    cog_key = os.environ.get("COGNITION_API_KEY", "").strip()
    cog_url = os.environ.get("COGNITION_MCP_URL", "").strip()
    if not cog_key or not cog_url:
        try:
            from .mcp.client_manager import MCPClientManager
            mcp_mgr = MCPClientManager(enable_search_mcp=False)
            cog_conf = mcp_mgr.load_server_configs().get("cognition")
            if isinstance(cog_conf, dict):
                if not cog_url:
                    cog_url = str(cog_conf.get("url") or cog_conf.get("httpUrl") or "").strip()
                if not cog_key:
                    hdrs, _missing = MCPClientManager._resolve_http_headers(cog_conf)
                    auth_hdr = hdrs.get("Authorization") or hdrs.get("authorization") or ""
                    if auth_hdr.strip():
                        cog_key = auth_hdr.strip()
        except Exception:
            pass
    if not cog_url:
        cog_url = "https://mele-2.taildbd3d0.ts.net/mcp"
    cog_health_url = cog_url[:-4] + "/health" if cog_url.endswith("/mcp") else cog_url.rstrip("/") + "/health"
    c_code, c_body, c_err = _http_get_json(cog_health_url, timeout=timeout)
    if c_code == 200 and isinstance(c_body, dict) and c_body.get("status") == "ok":
        if cog_key:
            cog_status = "healthy"
            cog_detail = "Cognition MCP reachable & key set"
        else:
            cog_status = "degraded"
            cog_detail = "Cognition reachable, COGNITION_API_KEY not configured"
    elif not cog_key:
        cog_status = "offline_intentional"
        cog_detail = "Optional — not configured"
    else:
        cog_status = "degraded"
        cog_detail = f"Unreachable ({c_err or f'HTTP {c_code}'})"

    # 4. STT (Myna Parakeet TDT 0.6B)
    parakeet_dir = os.path.expanduser(
        cfg_files.get("parakeet_model_dir", "~/.cache/myna/models/parakeet-tdt-0.6b-v3-int8")
    )
    parakeet_ok = os.path.isfile(os.path.join(parakeet_dir, "encoder-model.int8.onnx"))
    stt_status = "healthy" if parakeet_ok else "failed"
    stt_detail = "Parakeet TDT 0.6B model verified" if parakeet_ok else "Parakeet ONNX model missing"

    # 5. TTS (Piper HAL 9000 voice)
    tts_model = resolve_model_path(cfg_files.get("tts_model_path"))
    tts_cfg = resolve_config_path(cfg_files.get("tts_config_path"))
    tts_ok = os.path.isfile(tts_model) and os.path.isfile(tts_cfg)
    tts_status = "healthy" if tts_ok else "failed"
    tts_detail = "Piper HAL voice model verified" if tts_ok else "Piper HAL voice files missing"

    # 6. Memory (Multilingual E5 + Qdrant)
    e5_dir = os.path.expanduser(
        cfg_files.get("e5_model_dir", "~/.cache/hal9000/models/multilingual-e5-small/onnx")
    )
    e5_ok = os.path.isfile(os.path.join(e5_dir, "model.onnx"))
    mem_runtime_ok = True if assistant is None else (getattr(assistant, "memory", None) is not None)
    if e5_ok and mem_runtime_ok:
        mem_status = "healthy"
        mem_detail = "E5 ONNX + Qdrant memory ready"
    elif not e5_ok:
        mem_status = "failed"
        mem_detail = "Multilingual E5 ONNX model missing"
    else:
        mem_status = "failed"
        mem_detail = "Memory store not initialized"

    # 7. Audio devices (ALSA)
    try:
        from .audio import list_audio_devices
        caps, plays = list_audio_devices()
        if caps and plays:
            audio_status = "healthy"
            audio_detail = f"{len(caps)} mic(s), {len(plays)} output(s) ready"
        elif caps or plays:
            audio_status = "degraded"
            audio_detail = f"{len(caps)} mic(s), {len(plays)} output(s)"
        else:
            audio_status = "degraded"
            audio_detail = "No ALSA capture/playback devices found"
    except Exception as exc:
        audio_status = "degraded"
        audio_detail = f"Audio probe error: {str(exc)[:60]}"

    # 8. Critical daemon workers
    if assistant is None:
        workers_status = "unknown"
        workers_detail = "HAL daemon stopped"
    else:
        ipc_srv = getattr(assistant, "ipc_server", None)
        ipc_ok = bool(ipc_srv is not None and getattr(ipc_srv, "running", False))
        intero = getattr(assistant, "interoception", None)
        recent_err = getattr(intero, "last_error", None) if intero is not None else None
        if not ipc_ok:
            workers_status = "degraded"
            workers_detail = "IPC server not active"
        elif recent_err:
            workers_status = "degraded"
            workers_detail = f"Recent fault: {str(recent_err)[:70]}"
        else:
            workers_status = "healthy"
            workers_detail = "IPC, audio loop & reflection nominal"

    # 9. Pluggable Web Search (Tavily primary + self-hosted SearXNG fallback)
    ws_cfg = cfg.get("engine", {}).get("web_search", {})
    if local_only:
        ws_status = "offline_intentional"
        ws_detail = "Local-only mode (web search disabled)"
    else:
        from .web_search import load_searxng_url, load_tavily_api_key
        tavily_en = bool(ws_cfg.get("tavily_enabled", True))
        searx_en = bool(ws_cfg.get("searxng_enabled", True))
        tavily_key = load_tavily_api_key()
        searx_url = load_searxng_url(ws_cfg.get("searxng_url"))

        tavily_ok = bool(tavily_en and tavily_key)
        searx_ok = False
        if searx_en and searx_url:
            sx_code, sx_body, _sx_err = _http_get_json(f"{searx_url}/search?q=hal9000&format=json", timeout=timeout)
            searx_ok = sx_code == 200 and isinstance(sx_body, dict) and "results" in sx_body

        if tavily_ok and searx_ok:
            ws_status = "healthy"
            ws_detail = f"Tavily configured; SearXNG JSON ready at {searx_url}"
        elif tavily_ok:
            ws_status = "healthy"
            ws_detail = f"Tavily configured (SearXNG unreachable at {searx_url})"
        elif searx_ok:
            ws_status = "healthy"
            ws_detail = f"SearXNG JSON ready at {searx_url} (Tavily key not set)"
        elif not tavily_en and not searx_en:
            ws_status = "offline_intentional"
            ws_detail = "All web search providers disabled"
        else:
            ws_status = "degraded"
            ws_detail = f"No live web search provider ready (Tavily key={'set' if tavily_key else 'missing'}, SearXNG={searx_url})"

    # 3c. Individual built-in connection checks (Wikipedia, Wikidata, arXiv, Stack Exchange, Tavily, SearXNG)
    k_cfg = cfg.get("engine", {}).get("knowledge", {})

    def _probe_builtin(enabled: bool, url: str, expect_json: bool = True) -> Tuple[str, str]:
        if local_only:
            return "offline_intentional", "Local-only mode active"
        if not enabled:
            return "offline_intentional", "Disabled in config.toml"
        if not url:
            return "degraded", "Endpoint URL not configured"
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "HAL9000-Inside/0.11.6 (doctor health check)"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                code = resp.getcode()
                if code == 200:
                    return "healthy", f"Reachable ({url.split('?')[0]})"
                return "degraded", f"HTTP {code} from {url.split('?')[0]}"
        except Exception as exc:
            return "degraded", f"Unreachable ({str(exc)[:60]})"

    wp_ep = str(k_cfg.get("wikipedia_endpoint") or "https://en.wikipedia.org/w/api.php").strip()
    wp_status, wp_detail = _probe_builtin(
        bool(k_cfg.get("wikipedia_enabled", True)),
        f"{wp_ep}?action=query&meta=siteinfo&format=json" if wp_ep else "",
    )
    wd_ep = str(k_cfg.get("wikidata_endpoint") or "https://www.wikidata.org/w/api.php").strip()
    wd_status, wd_detail = _probe_builtin(
        bool(k_cfg.get("wikidata_enabled", True)),
        f"{wd_ep}?action=query&meta=siteinfo&format=json" if wd_ep else "",
    )
    ax_ep = str(k_cfg.get("arxiv_endpoint") or "https://export.arxiv.org/api/query").strip()
    ax_status, ax_detail = _probe_builtin(
        bool(k_cfg.get("arxiv_enabled", True)),
        f"{ax_ep}?search_query=all:hal&max_results=1" if ax_ep else "",
        expect_json=False,
    )
    se_ep = str(k_cfg.get("stackexchange_endpoint") or "https://api.stackexchange.com/2.3/info?site=stackoverflow").strip()
    se_status, se_detail = _probe_builtin(
        bool(k_cfg.get("stackexchange_enabled", True)),
        se_ep,
    )

    if local_only:
        tav_status, tav_detail = "offline_intentional", "Local-only mode active"
        sx_status, sx_detail = "offline_intentional", "Local-only mode active"
    else:
        if not tavily_en:
            tav_status, tav_detail = "offline_intentional", "Disabled in config.toml"
        elif tavily_ok:
            tav_status, tav_detail = "healthy", "API key configured & ready"
        else:
            tav_status, tav_detail = "degraded", "API key missing (set TAVILY_API_KEY)"

        if not searx_en:
            sx_status, sx_detail = "offline_intentional", "Disabled in config.toml"
        elif searx_ok:
            sx_status, sx_detail = "healthy", f"JSON API ready at {searx_url}"
        else:
            sx_status, sx_detail = "degraded", f"Unreachable at {searx_url}"

    subsystems = {
        "local_inference": {"status": local_status, "label": "Local model", "detail": local_detail, "model": local_model_id},
        "remote_inference": {"status": remote_status, "label": "Remote model", "detail": remote_detail, "model": remote_model_id},
        "cognition_mcp": {"status": cog_status, "label": "Cognition MCP", "detail": cog_detail},
        "wikipedia": {"status": wp_status, "label": "Wikipedia", "detail": wp_detail},
        "wikidata": {"status": wd_status, "label": "Wikidata", "detail": wd_detail},
        "arxiv": {"status": ax_status, "label": "arXiv", "detail": ax_detail},
        "stackexchange": {"status": se_status, "label": "Stack Exchange", "detail": se_detail},
        "tavily": {"status": tav_status, "label": "Tavily", "detail": tav_detail},
        "searxng": {"status": sx_status, "label": "SearXNG", "detail": sx_detail},
        "web_search": {"status": ws_status, "label": "Web search", "detail": ws_detail},
        "stt": {"status": stt_status, "label": "Speech-to-text", "detail": stt_detail},
        "tts": {"status": tts_status, "label": "Text-to-speech", "detail": tts_detail},
        "memory": {"status": mem_status, "label": "Memory (E5/Qdrant)", "detail": mem_detail},
        "audio": {"status": audio_status, "label": "Audio devices", "detail": audio_detail},
        "workers": {"status": workers_status, "label": "Daemon workers", "detail": workers_detail},
    }

    # Overall health: failed > degraded > healthy (offline_intentional & unknown daemon are not failures)
    statuses = [s["status"] for s in subsystems.values()]
    if "failed" in statuses:
        overall = "failed"
        summary = "; ".join(f"{s['label']}: {s['detail']}" for s in subsystems.values() if s["status"] == "failed")
    elif "degraded" in statuses:
        overall = "degraded"
        summary = "; ".join(f"{s['label']}: {s['detail']}" for s in subsystems.values() if s["status"] == "degraded")
    else:
        overall = "healthy"
        summary = "All HAL 9000 doctor checks passed"

    result = {
        "overall": overall,
        "summary": summary,
        "checked_at": time.time(),
        "subsystems": subsystems,
    }
    with _DOCTOR_CACHE_LOCK:
        global _DOCTOR_CACHE_DATA, _DOCTOR_CACHE_TS
        _DOCTOR_CACHE_DATA = result
        _DOCTOR_CACHE_TS = time.monotonic()
    return result


def trigger_background_doctor_refresh(assistant: Any = None, force: bool = False) -> None:
    """Refresh doctor probes asynchronously in a daemon thread so audio/IPC never block."""
    global _DOCTOR_REFRESH_IN_FLIGHT
    with _DOCTOR_CACHE_LOCK:
        now = time.monotonic()
        if _DOCTOR_REFRESH_IN_FLIGHT:
            return
        if not force and _DOCTOR_CACHE_DATA is not None and (now - _DOCTOR_CACHE_TS) < _DOCTOR_CACHE_TTL_SEC:
            return
        _DOCTOR_REFRESH_IN_FLIGHT = True

    def _worker() -> None:
        global _DOCTOR_REFRESH_IN_FLIGHT
        try:
            res = run_doctor_checks(assistant=assistant)
            ipc_srv = getattr(assistant, "ipc_server", None) if assistant is not None else None
            if ipc_srv is not None and getattr(ipc_srv, "running", False):
                from .ipc.protocol import MessageType
                ipc_srv.broadcast_event(MessageType.EVT_HEALTH, res)
        except Exception:
            pass
        finally:
            with _DOCTOR_CACHE_LOCK:
                _DOCTOR_REFRESH_IN_FLIGHT = False

    threading.Thread(target=_worker, name="hal-doctor-probe", daemon=True).start()


def compute_health_summary(assistant: Any) -> Dict[str, Any]:
    """Return latest doctor-backed health summary without blocking the caller.

    Triggers a background doctor refresh if the cache is stale, and overlays
    live in-process runtime status (e.g. local_only, stopped server, IPC).
    """
    router = getattr(assistant, "router", None)
    local_client = getattr(router, "local_client", None) if router is not None else None
    remote_client = getattr(router, "remote_client", None) if router is not None else None
    local_only = bool(getattr(assistant, "local_only", False))

    # For real Hal9000Assistant instances, use cached doctor probe + background refresh
    with _DOCTOR_CACHE_LOCK:
        cached = _DOCTOR_CACHE_DATA
        stale = cached is None or (time.monotonic() - _DOCTOR_CACHE_TS) >= _DOCTOR_CACHE_TTL_SEC

    if stale and hasattr(assistant, "ipc_server") and getattr(getattr(assistant, "ipc_server", None), "running", False):
        # Only spawn background HTTP probes for live assistant instances (not unit-test fakes)
        if getattr(assistant, "config", None) is not None:
            trigger_background_doctor_refresh(assistant=assistant, force=False)

    if cached is not None and getattr(assistant, "config", None) is not None:
        return cached

    # Fast in-process fallback (used before first doctor probe finishes or in unit tests)
    local_model = getattr(local_client, "model", "gemma4-e4b") if local_client is not None else "unavailable"
    local_srv = getattr(assistant, "local_server", None)
    local_failed = bool(local_srv is not None and not getattr(local_srv, "is_running", True))
    if local_client is None:
        local_status, local_detail = "failed", "No local LLM client configured"
    elif local_failed:
        local_status, local_detail = "failed", f"Managed local server stopped ({local_model})"
    else:
        local_status, local_detail = "healthy", f"Ready ({local_model})"

    remote_model = getattr(remote_client, "model", "none") if remote_client is not None else "none"
    if local_only or remote_client is None:
        remote_status, remote_detail = "offline_intentional", "Local-only mode (intentional)"
    elif not getattr(remote_client, "is_configured", False):
        remote_status, remote_detail = "degraded", f"API key not configured ({remote_model})"
    else:
        conn = getattr(router, "connectivity", None)
        is_conn = bool(getattr(conn, "is_connected", True)) if conn is not None else True
        is_unreach = bool(getattr(router, "is_remote_unreachable", False))
        if is_conn and not is_unreach:
            remote_status, remote_detail = "healthy", f"Online ({remote_model})"
        else:
            remote_status, remote_detail = "degraded", f"Unreachable — local fallback ({remote_model})"

    adapter = getattr(assistant, "adapter", None)
    stt_loaded = bool(adapter is not None and (getattr(adapter, "_onnx", None) is not None or getattr(adapter, "_model", None) is not None or not hasattr(adapter, "_load_model")))
    tts = getattr(assistant, "tts", None)
    tts_loaded = bool(tts is not None and (getattr(tts, "_voice", None) is not None or not hasattr(tts, "load")))
    mem_ok = getattr(assistant, "memory", None) is not None
    ipc_srv = getattr(assistant, "ipc_server", None)
    ipc_ok = bool(ipc_srv is not None and getattr(ipc_srv, "running", False))
    intero = getattr(assistant, "interoception", None)
    recent_err = getattr(intero, "last_error", None) if intero is not None else None

    subsystems = {
        "local_inference": {"status": local_status, "label": "Local model", "detail": local_detail, "model": str(local_model)},
        "remote_inference": {"status": remote_status, "label": "Remote model", "detail": remote_detail, "model": str(remote_model)},
        "stt": {"status": "healthy" if stt_loaded else "degraded", "label": "Speech-to-text", "detail": "Parakeet TDT ready" if stt_loaded else "STT unavailable"},
        "tts": {"status": "healthy" if tts_loaded else "degraded", "label": "Text-to-speech", "detail": "Piper HAL voice ready" if tts_loaded else "TTS unavailable"},
        "memory": {"status": "healthy" if mem_ok else "failed", "label": "Memory (E5/Qdrant)", "detail": "SQLite + Qdrant operational" if mem_ok else "Memory store unavailable"},
        "workers": {"status": "degraded" if (not ipc_ok or recent_err) else "healthy", "label": "Daemon workers", "detail": "IPC server not active" if not ipc_ok else (f"Recent fault: {str(recent_err)[:70]}" if recent_err else "IPC, audio loop & reflection nominal")},
    }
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

    return {"overall": overall, "summary": summary, "subsystems": subsystems}
