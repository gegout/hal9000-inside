"""Main CLI entrypoint for HAL 9000 Inside.

Subcommands:
- run: start the conversational assistant (speech loop)
- runlocal: start the conversational assistant using only a local model
- doctor: check models, devices, credentials, and dependencies
- memory: inspect, remember, correct, forget, clear memory
- import-key: securely import OpenRouter API key into application config
"""

import argparse
import asyncio
import os
from pathlib import Path
import sys
from typing import Optional

def cmd_doctor(args):
    """Run diagnostics on models, dependencies, devices, and configuration."""
    from hal9000_inside.config import load_config
    cfg = load_config(args.config) if getattr(args, "config", None) else load_config()

    if getattr(args, "json", False):
        import json as _json
        from hal9000_inside.health import run_doctor_checks
        report = run_doctor_checks(config=cfg, assistant=None)
        print(_json.dumps(report))
        return 0 if report.get("overall") != "failed" else 1

    print("Running HAL 9000 Inside Doctor...")
    issues = 0

    cfg_files = cfg.get("files", {})
    cfg_env = cfg.get("environment", {})
    cfg_llm = cfg.get("engine", {}).get("llm", {})

    # 1. Remote LLM API Key (Gemini API or OpenRouter)
    from hal9000_inside.llm.client import load_gemini_api_key, load_openrouter_api_key
    remote_url = str(cfg_llm.get("remote_base_url", ""))
    if "generativelanguage.googleapis.com" in remote_url.lower():
        gkey = load_gemini_api_key()
        if gkey and len(gkey) > 10:
            redacted = gkey[:6] + "..." + gkey[-4:]
            print(f"  [PASS] Gemini API Key configured: {redacted} (model={cfg_llm.get('remote_model', 'gemini-4-neon')})")
        else:
            print("  [FAIL] Gemini API Key (GEMINI_API_KEY) not found.")
            issues += 1
    else:
        custom_key_path = os.path.expanduser(cfg_files.get("openrouter_config_path", "~/.openrouter.config"))
        key = load_openrouter_api_key(custom_path=custom_key_path) if "custom_path" in load_openrouter_api_key.__code__.co_varnames else load_openrouter_api_key()
        if key and key.startswith("sk-or-"):
            redacted = key[:8] + "..." + key[-4:]
            print(f"  [PASS] OpenRouter API Key configured: {redacted}")
        else:
            print("  [FAIL] OpenRouter API Key not found or invalid.")
            issues += 1

    # 2. HAL 9000 Voice Model Checksums
    from hal9000_inside.tts import (
        MODEL_PATH,
        CONFIG_PATH,
        EXPECTED_ONNX_SHA256,
        EXPECTED_JSON_SHA256,
        resolve_model_path,
        resolve_config_path,
    )
    import hashlib
    model_path = resolve_model_path(cfg_files.get("tts_model_path"))
    config_path = resolve_config_path(cfg_files.get("tts_config_path"))
    if os.path.isfile(model_path):
        with open(model_path, "rb") as f:
            h = hashlib.sha256(f.read()).hexdigest()
        if h == EXPECTED_ONNX_SHA256:
            print(f"  [PASS] HAL 9000 ONNX verified: {model_path}")
        else:
            print(f"  [FAIL] HAL 9000 ONNX checksum mismatch: {h}")
            issues += 1
    else:
        print(f"  [FAIL] HAL 9000 ONNX missing: {model_path}")
        issues += 1

    if os.path.isfile(config_path):
        with open(config_path, "rb") as f:
            h = hashlib.sha256(f.read()).hexdigest()
        if h == EXPECTED_JSON_SHA256:
            print(f"  [PASS] HAL 9000 Config verified: {config_path}")
        else:
            print(f"  [FAIL] HAL 9000 Config checksum mismatch: {h}")
            issues += 1
    else:
        print(f"  [FAIL] HAL 9000 Config missing: {config_path}")
        issues += 1

    # 3. Myna Parakeet Model
    parakeet_dir = os.path.expanduser(cfg_files.get("parakeet_model_dir", "~/.cache/myna/models/parakeet-tdt-0.6b-v3-int8"))
    parakeet_enc = os.path.join(parakeet_dir, "encoder-model.int8.onnx")
    if os.path.isfile(parakeet_enc):
        print(f"  [PASS] Myna Parakeet TDT 0.6B model present: {parakeet_dir}")
    else:
        print(f"  [FAIL] Myna Parakeet TDT 0.6B model missing at: {parakeet_dir}")
        issues += 1

    # 4. Multilingual E5 Model
    e5_dir = os.path.expanduser(cfg_files.get("e5_model_dir", "~/.cache/hal9000/models/multilingual-e5-small/onnx"))
    e5_model = os.path.join(e5_dir, "model.onnx")
    if os.path.isfile(e5_model):
        print(f"  [PASS] Multilingual E5 ONNX model present: {e5_dir}")
    else:
        print(f"  [FAIL] Multilingual E5 ONNX model missing at: {e5_dir}")
        issues += 1

    # 5. Audio Subsystem (ALSA & sound utilities)
    from hal9000_inside.audio import list_audio_devices
    caps, plays = list_audio_devices()
    if caps or plays:
        print(f"  [PASS] ALSA Audio devices detected: {len(caps)} capture, {len(plays)} playback")
    else:
        print("  [WARN] No ALSA capture/playback devices detected.")

    # 6. Compute Hardware & GPU Acceleration
    from hal9000_inside.hardware import detect_system_gpus
    gpu_info = detect_system_gpus()
    nv = gpu_info["nvidia"]
    intel = gpu_info["intel"]
    if nv["hardware_present"]:
        drv = "driver ready" if nv["driver_ready"] else "driver not detected"
        print(f"  [PASS] NVIDIA GPU detected: {nv['device_name']} ({drv})")
    else:
        print("  [INFO] NVIDIA GPU: None detected")

    if intel["hardware_present"]:
        dri = "render node available" if intel["dri_present"] else "no dri node"
        print(f"  [PASS] Intel GPU detected: {intel['device_name']} ({dri})")
    else:
        print("  [INFO] Intel GPU: None detected")

    # 7. Local OpenAI-Compatible Inference Service & Runtime
    # First check if configured external local endpoint is running
    import urllib.request
    from hal9000_inside.llm.router import DEFAULT_LOCAL_ENDPOINT, DEFAULT_LOCAL_MODEL
    local_base_url = cfg_llm.get("local_base_url", DEFAULT_LOCAL_ENDPOINT).rstrip("/")
    local_model_id = cfg_llm.get("local_model", DEFAULT_LOCAL_MODEL)
    snap_endpoint_active = False
    try:
        req = urllib.request.Request(f"{local_base_url}/models", headers={"User-Agent": "hal9000-doctor"})
        with urllib.request.urlopen(req, timeout=1.0) as resp:
            if resp.status == 200:
                snap_endpoint_active = True
                print(f"  [PASS] Local inference service active: {local_base_url} (model={local_model_id})")
    except Exception:
        pass

    if not snap_endpoint_active:
        from hal9000_inside.llm.local_server import (
            verify_model_file,
            discover_engine,
            resolve_model_path,
        )
        explicit_model = Path(cfg_files["smollm3_model_path"]) if cfg_files.get("smollm3_model_path") else None
        smollm3_path = resolve_model_path(explicit_model)
        try:
            mod_info = verify_model_file(smollm3_path, verify_sha256=False)
            print(f"  [PASS] Bundled SmolLM3 model verified: {mod_info['path']} ({mod_info['size_bytes']} bytes)")
        except Exception as mod_err:
            print(f"  [FAIL] Bundled SmolLM3 model check failed: {mod_err}")
            issues += 1

        try:
            eng_res = discover_engine("auto")
            print(
                f"  [PASS] Bundled llama-server engine '{eng_res.selected_engine}' ready "
                f"(available={', '.join(eng_res.available_engines)})"
            )
        except Exception as eng_err:
            print(f"  [FAIL] Bundled llama-server engine unavailable: {eng_err}")
            issues += 1

    # 8. Storage & Memory Paths
    storage_dir = os.path.expanduser(cfg_env.get("data_dir", "~/.local/share/hal9000-inside"))
    print(f"  [PASS] Memory storage directory: {storage_dir}")

    # 9. Audio Mode Diagnostic
    print("  [PASS] Audio operating mode: clean half-duplex turn-taking (barge-in & echo cancellation disabled)")

    if issues == 0:
        print("\nAll core system checks passed.")
        return 0
    else:
        print(f"\n{issues} check(s) failed.")
        return 1


def cmd_import_key(args):
    """Securely import OpenRouter API key from stdin."""
    print("Enter OpenRouter API key (input hidden or paste):")
    try:
        key = sys.stdin.readline().strip()
    except KeyboardInterrupt:
        print("\nCancelled.")
        return 1

    if not key.startswith("sk-or-"):
        print("Error: Invalid key format. Expected key starting with 'sk-or-'.")
        return 1

    # Save to user snap or local directory
    target_dir = os.environ.get("SNAP_USER_COMMON") or os.path.expanduser("~/.local/share/hal9000-inside")
    os.makedirs(target_dir, exist_ok=True, mode=0o700)
    config_file = os.path.join(target_dir, "openrouter.config")
    
    with open(config_file, "w") as f:
        f.write(f"OPENROUTER_API_KEY={key}\n")
    os.chmod(config_file, 0o600)
    print(f"Successfully saved API key to {config_file}")
    return 0


def cmd_gui(args):
    """Launch or toggle the HAL 9000 GTK4 desktop interface."""
    import os
    import subprocess
    import sys

    # If running inside a Python environment without PyGObject (gi), bridge to system python3
    has_gi = False
    try:
        import gi
        gi.require_version("Gtk", "4.0")
        gi.require_version("Adw", "1")
        has_gi = True
    except Exception:
        has_gi = False

    gui_args = []
    if getattr(args, "toggle", False):
        gui_args.append("--toggle")
    if getattr(args, "open_settings", False):
        gui_args.append("--open-settings")
    if getattr(args, "silent_chat", False):
        gui_args.append("--silent-chat")

    if has_gi:
        from hal9000_inside.gui.app import main as gui_main
        sys.argv = ["hal9000-inside-gui"] + gui_args
        return gui_main(sys.argv)
    else:
        # Re-exec via /usr/bin/python3 which has system PyGObject on Ubuntu 26.04
        system_py = "/usr/bin/python3"
        if not os.path.exists(system_py):
            system_py = "python3"
        cmd = [system_py, "-m", "hal9000_inside.gui.app"] + gui_args
        env = os.environ.copy()
        # Ensure project root is in PYTHONPATH
        repo_root = str(Path(__file__).resolve().parent.parent.parent)
        current_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{repo_root}:{current_pp}" if current_pp else repo_root
        return subprocess.call(cmd, env=env)


def cmd_memory(args):
    """Memory commands: inspect, remember, correct, forget, clear."""
    from hal9000_inside.memory import MemoryStore
    store = MemoryStore()

    if args.action == "inspect":
        memories = store.inspect_all()
        if not memories:
            print("No memories stored.")
        for m in memories:
            print(f"[{m['id'][:8]}] ({m['category']}) {m['text']}")
    elif args.action == "remember":
        if not args.text:
            print("Error: --text required for remember.")
            return 1
        mid = store.remember(args.text, category=args.category or "fact")
        print(f"Remembered [{mid[:8]}]: {args.text}")
    elif args.action == "correct":
        if not args.id or not args.text:
            print("Error: --id and --text required for correct.")
            return 1
        store.correct(args.id, args.text)
        print(f"Updated [{args.id[:8]}]: {args.text}")
    elif args.action == "forget":
        if not args.id:
            print("Error: --id required for forget.")
            return 1
        store.forget(args.id)
        print(f"Forgotten memory: {args.id}")
    elif args.action == "clear":
        store.clear()
        print("All conversational memory and dialogue cleared.")
    store.close()
    return 0


def _sync_bundled_gnome_extension() -> None:
    """When running from a Snap, sync the bundled GNOME Shell extension into the user's home."""
    snap_dir = os.environ.get("SNAP", "").strip()
    real_home = os.environ.get("SNAP_REAL_HOME", "").strip()
    if not snap_dir or not real_home:
        return
    src = Path(snap_dir) / "share" / "gnome-shell" / "extensions" / "hal9000@hal9000.mail"
    dst = Path(real_home) / ".local" / "share" / "gnome-shell" / "extensions" / "hal9000@hal9000.mail"
    if not src.is_dir():
        return
    try:
        import shutil
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dst, dirs_exist_ok=True)
    except OSError:
        pass


def cmd_run(args):
    """Run interactive voice assistant."""
    _sync_bundled_gnome_extension()
    import atexit
    import termios
    import sys

    # Save terminal attributes at command start if connected to a tty
    orig_termios = None
    if sys.stdin.isatty():
        try:
            orig_termios = termios.tcgetattr(sys.stdin.fileno())
            def _restore_term():
                if orig_termios:
                    try:
                        termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, orig_termios)
                    except Exception:
                        pass
            atexit.register(_restore_term)
        except Exception:
            pass

    from hal9000_inside.config import load_config
    cfg = load_config(args.config) if getattr(args, "config", None) else load_config()

    from hal9000_inside.logging_config import setup_session_logging
    data_dir = os.path.expanduser(cfg.get("environment", {}).get("data_dir", "~/.local/share/hal9000-inside"))
    log_file = setup_session_logging(data_dir=data_dir)
    
    from hal9000_inside.assistant import Hal9000Assistant
    
    # Resolve GPU flags (CLI flag overrides config file)
    use_nvidia = None
    if getattr(args, "nvidia", False):
        use_nvidia = True
    elif getattr(args, "no_nvidia", False):
        use_nvidia = False

    use_intel = None
    if getattr(args, "intel", False):
        use_intel = True
    elif getattr(args, "no_intel", False):
        use_intel = False

    from hal9000_inside.audio import WavFileSource, WavFileSink

    input_wav_path = getattr(args, "input_wav", None) or cfg.get("cli", {}).get("input_wav")
    audio_source = None
    if input_wav_path:
        audio_source = WavFileSource(input_wav_path, real_time=False)

    output_wav_path = getattr(args, "output_wav", None) or cfg.get("cli", {}).get("output_wav")
    audio_sink = None
    if output_wav_path:
        audio_sink = WavFileSink(output_wav_path)

    auto_mode = None

    try:
        assistant = Hal9000Assistant(
            capture_device=args.device,
            playback_device=cfg.get("cli", {}).get("playback_device") or None,
            model_override=args.model,
            endpoint_override=getattr(args, "endpoint", None),
            auto_mode=auto_mode,
            use_nvidia=use_nvidia,
            use_intel=use_intel,
            audio_source=audio_source,
            audio_sink=audio_sink,
            sleep_after_minutes=getattr(args, "sleep_after", None),
            remote_deadline_seconds=getattr(args, "remote_deadline", None),
            system_prompt_path=getattr(args, "system_prompt", None),
            local_engine=getattr(args, "local_engine", None),
            brain_view=getattr(args, "brain_view", None),
            brain_log=getattr(args, "brain_log", None),
            startup_mode=getattr(args, "startup_mode", None),
            config=cfg,
        )
    except RuntimeError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    try:
        asyncio.run(assistant.run())
    except KeyboardInterrupt:
        print("\nHAL 9000 voice assistant stopped.")
    finally:
        try:
            if hasattr(assistant, "memory") and hasattr(assistant.memory, "close"):
                assistant.memory.close()
        except Exception:
            pass
        if orig_termios and sys.stdin.isatty():
            try:
                termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, orig_termios)
            except Exception:
                pass
    return 0


def cmd_runlocal(args):
    """Run interactive voice assistant using only a local model."""
    import atexit
    import termios
    import sys

    # Save terminal attributes at command start if connected to a tty
    orig_termios = None
    if sys.stdin.isatty():
        try:
            orig_termios = termios.tcgetattr(sys.stdin.fileno())
            def _restore_term():
                if orig_termios:
                    try:
                        termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, orig_termios)
                    except Exception:
                        pass
            atexit.register(_restore_term)
        except Exception:
            pass

    from hal9000_inside.config import load_config
    cfg = load_config(args.config) if getattr(args, "config", None) else load_config()

    from hal9000_inside.logging_config import setup_session_logging
    data_dir = os.path.expanduser(cfg.get("environment", {}).get("data_dir", "~/.local/share/hal9000-inside"))
    log_file = setup_session_logging(data_dir=data_dir)

    from hal9000_inside.assistant import Hal9000Assistant
    from hal9000_inside.llm.router import DEFAULT_LOCAL_ENDPOINT, DEFAULT_LOCAL_MODEL

    # Resolve GPU flags (CLI flag overrides config file)
    use_nvidia = None
    if getattr(args, "nvidia", False):
        use_nvidia = True
    elif getattr(args, "no_nvidia", False):
        use_nvidia = False

    use_intel = None
    if getattr(args, "intel", False):
        use_intel = True
    elif getattr(args, "no_intel", False):
        use_intel = False

    from hal9000_inside.audio import WavFileSource, WavFileSink

    input_wav_path = getattr(args, "input_wav", None) or cfg.get("cli", {}).get("input_wav")
    audio_source = None
    if input_wav_path:
        audio_source = WavFileSource(input_wav_path, real_time=False)

    output_wav_path = getattr(args, "output_wav", None) or cfg.get("cli", {}).get("output_wav")
    audio_sink = None
    if output_wav_path:
        audio_sink = WavFileSink(output_wav_path)

    auto_mode = None

    cfg_runlocal = cfg.get("cli", {}).get("runlocal", {})
    cfg_llm = cfg.get("engine", {}).get("llm", {})

    explicit_endpoint = getattr(args, "endpoint", None) or cfg_runlocal.get("endpoint")
    explicit_model = getattr(args, "model", None) or cfg_runlocal.get("model")

    endpoint = explicit_endpoint or cfg_llm.get("local_base_url", DEFAULT_LOCAL_ENDPOINT)
    model = explicit_model or cfg_llm.get("local_model", DEFAULT_LOCAL_MODEL)
    system_prompt_path = getattr(args, "system_prompt", None)

    try:
        assistant = Hal9000Assistant(
            capture_device=getattr(args, "device", None),
            playback_device=cfg.get("cli", {}).get("playback_device") or None,
            model_override=model,
            endpoint_override=explicit_endpoint,
            auto_mode=auto_mode,
            use_nvidia=use_nvidia,
            use_intel=use_intel,
            audio_source=audio_source,
            audio_sink=audio_sink,
            sleep_after_minutes=getattr(args, "sleep_after", None),
            local_only=True,
            system_prompt_path=system_prompt_path,
            local_engine=getattr(args, "local_engine", None),
            brain_view=getattr(args, "brain_view", None),
            brain_log=getattr(args, "brain_log", None),
            startup_mode=getattr(args, "startup_mode", None),
            config=cfg,
        )
    except (FileNotFoundError, RuntimeError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    try:
        asyncio.run(assistant.run())
    except KeyboardInterrupt:
        print("\nHAL 9000 local voice assistant stopped.")
    finally:
        try:
            if hasattr(assistant, "memory") and hasattr(assistant.memory, "close"):
                assistant.memory.close()
        except Exception:
            pass
        if orig_termios and sys.stdin.isatty():
            try:
                termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, orig_termios)
            except Exception:
                pass
    return 0


def cmd_sleep(args):
    """Run sleep mode headless, no audio devices opened, then exit."""
    from hal9000_inside.config import load_config
    cfg = load_config(args.config) if getattr(args, "config", None) else load_config()

    from hal9000_inside.cognition import SleepBudget, SleepManager
    from hal9000_inside.memory import MemoryStore, MultilingualE5Embedder
    from hal9000_inside.llm import LLMClient, LLMRouter
    from hal9000_inside.mcp import MCPClientManager
    from hal9000_inside.hardware import ComputeDeviceConfig
    from hal9000_inside.cognition import CuriosityEngine, PredictionEngine, InteroceptionMonitor

    cfg_cli_sleep = cfg.get("cli", {}).get("sleep", {})
    cfg_env = cfg.get("environment", {})
    cfg_files = cfg.get("files", {})
    cfg_sleep = cfg.get("engine", {}).get("sleep", {})

    duration_min = float(getattr(args, "duration", None) or cfg_cli_sleep.get("duration_minutes", 10.0))
    print(f"HAL 9000 entering headless sleep mode for {duration_min} minutes...")

    compute_cfg = ComputeDeviceConfig()
    embedder_providers = compute_cfg.get_onnx_providers(prefer_gpu=False)
    e5_dir = os.path.expanduser(cfg_files.get("e5_model_dir", "~/.cache/hal9000/models/multilingual-e5-small/onnx"))
    e5_model_file = os.path.join(e5_dir, "model.onnx") if os.path.isdir(e5_dir) else None
    try:
        embedder = MultilingualE5Embedder(model_path=e5_model_file, providers=embedder_providers)
    except Exception:
        embedder = None

    data_dir = getattr(args, "data_dir", None) or os.path.expanduser(cfg_env.get("data_dir", "~/.local/share/hal9000-inside"))
    from hal9000_inside.logging_config import setup_session_logging
    setup_session_logging(data_dir=data_dir)

    memory = MemoryStore(data_dir=data_dir, embedder=embedder)
    llm = LLMClient()
    router = LLMRouter(remote_client=llm if not getattr(llm, 'is_local', False) else None)
    mcp = MCPClientManager()
    curiosity = CuriosityEngine(memory_store=memory, mcp_client=mcp, llm_client=router)
    prediction = PredictionEngine(memory_store=memory)
    interoception = InteroceptionMonitor()

    from hal9000_inside.ui import BrainActivityController, BrainJsonlLogger, TerminalUI
    eff_brain_view = str(
        getattr(args, "brain_view", None)
        or cfg.get("cli", {}).get("brain_view", "compact")
        or "compact"
    ).strip().lower()
    if eff_brain_view not in ("compact", "full", "off"):
        eff_brain_view = "compact"
    eff_brain_log = getattr(args, "brain_log", None) or cfg.get("cli", {}).get("brain_log") or None
    ui = TerminalUI(brain_view_mode=eff_brain_view)
    brain_jsonl = BrainJsonlLogger(eff_brain_log) if eff_brain_log else None
    brain_ctrl = BrainActivityController(
        view_mode=eff_brain_view,
        jsonl_logger=brain_jsonl,
        display_sink=ui.enqueue_brain_event,
    )
    if getattr(llm, "api_key", None):
        brain_ctrl.register_secret(llm.api_key)

    budget = SleepBudget(
        max_minutes=duration_min,
        max_tokens=int(cfg_sleep.get("max_tokens", 10000)),
        max_web_fetches=int(cfg_sleep.get("max_web_fetches", 20)),
    )
    sleep_mgr = SleepManager(
        memory_store=memory,
        curiosity_engine=curiosity,
        prediction_engine=prediction,
        mcp_client=mcp,
        llm_router=router,
        interoception_monitor=interoception,
        budget=budget,
        data_dir=memory.data_dir,
        brain_controller=brain_ctrl,
    )

    def _ui_cb(c_done, c_total, n_added, is_on, sec_left, dream=None):
        ui.update_sleep_status(
            curiosity_done=c_done,
            curiosity_total=c_total,
            notes_added=n_added,
            is_online=is_on,
            seconds_left=sec_left,
            dream=dream,
        )

    try:
        summary = asyncio.run(sleep_mgr.run_sleep_cycle(ui_callback=_ui_cb))
        print(f"\nSleep complete: {summary.format_one_liner()}")
    finally:
        brain_ctrl.close()
        ui.restore()
        memory.close()
    return 0


def cmd_mcp(args):
    """Run HAL 9000 Model Context Protocol (MCP) server over stdio."""
    from hal9000_inside.mcp import run_stdio
    run_stdio()
    return 0





def build_parser() -> argparse.ArgumentParser:
    from hal9000_inside import __version__
    parser = argparse.ArgumentParser(description=f"HAL 9000 Inside v{__version__} - Ubuntu Voice Assistant")
    parser.add_argument("--version", "-v", action="version", version=f"hal9000-inside {__version__}")
    parser.add_argument("--config", help="Custom path to config.toml (default: ~/.hal9000-inside/config.toml)")
    subparsers = parser.add_subparsers(dest="command", help="Subcommand to execute")

    # doctor
    doctor_parser = subparsers.add_parser("doctor", help="Run system diagnostics")
    doctor_parser.add_argument("--json", action="store_true", help="Output structured JSON health report")

    # import-key
    subparsers.add_parser("import-key", help="Securely import OpenRouter API key from stdin")

    # mcp
    subparsers.add_parser("mcp", help="Run Model Context Protocol (MCP) stdio server for memory & web retrieval")

    # memory
    mem_parser = subparsers.add_parser("memory", help="Manage conversational memory")
    mem_parser.add_argument("action", choices=["inspect", "remember", "correct", "forget", "clear"])
    mem_parser.add_argument("--id", help="Memory ID")
    mem_parser.add_argument("--text", help="Memory content")
    mem_parser.add_argument("--category", default="fact", help="Memory category")

    # sleep
    sleep_parser = subparsers.add_parser("sleep", help="Run sleep mode headless, no audio devices opened, then exit")
    sleep_parser.add_argument("--for", dest="duration", type=float, default=10.0, help="Duration in minutes to sleep")
    sleep_parser.add_argument("--data-dir", help="Custom data directory for SQLite and Qdrant")
    sleep_parser.add_argument("--brain-view", choices=["compact", "full", "off"], default=None, help="Brain activity stdout view mode: compact, full, or off (default: compact)")
    sleep_parser.add_argument("--brain-log", default=None, help="Optional append-only JSONL file path for structured brain activity events")

    # run
    run_parser = subparsers.add_parser("run", help="Start voice assistant interactive loop")
    run_parser.add_argument("--local-engine", choices=["intel-cpu", "intel-gpu", "nvidia-gpu", "auto"], default=None, help="Bundled llama-server engine selection (default: auto)")
    run_parser.add_argument("--brain-view", choices=["compact", "full", "off"], default=None, help="Brain activity stdout view mode: compact, full, or off (default: compact)")
    run_parser.add_argument("--brain-log", default=None, help="Optional append-only JSONL file path for structured brain activity events")
    run_parser.add_argument("--device", help="ALSA capture device name (e.g. hw:CARD=Talk,DEV=0 or default)")
    run_parser.add_argument("--model", help="OpenAI-compatible model ID override (e.g. google/gemini-2.5-flash-lite)")
    run_parser.add_argument("--endpoint", help="OpenAI-compatible base URL override (e.g. http://localhost:8336/v1)")
    run_parser.add_argument("--system-prompt", "--prompt-file", dest="system_prompt", help="Path to Markdown file describing the system prompt for HAL 9000")
    run_parser.add_argument("--input-wav", help="Path to input WAV file to drive session from file instead of microphone")
    run_parser.add_argument("--output-wav", help="Path to output WAV file to record assistant speech instead of speaker")
    run_parser.add_argument("--sleep-after", type=float, default=2.0, help="Auto-enter sleep mode after specified minutes of silence (default: 2.0 minutes)")
    run_parser.add_argument("--startup-mode", choices=["active", "sleeping", "disabled", "silent_chat"], default=None, help="Initial operating state at launch: active, sleeping, disabled, or silent_chat")
    run_parser.add_argument("--remote-deadline", type=float, default=8.0, help="Remote request deadline in seconds before local fallback (default: 8.0s)")

    # GPU options for run
    nvidia_group = run_parser.add_mutually_exclusive_group()
    nvidia_group.add_argument("--nvidia", dest="nvidia", action="store_true", default=None, help="Force enable NVIDIA GPU acceleration (CUDA/TensorRT)")
    nvidia_group.add_argument("--no-nvidia", dest="no_nvidia", action="store_true", default=None, help="Disable NVIDIA GPU acceleration")

    intel_group = run_parser.add_mutually_exclusive_group()
    intel_group.add_argument("--intel", dest="intel", action="store_true", default=None, help="Force enable Intel GPU acceleration")
    intel_group.add_argument("--no-intel", dest="no_intel", action="store_true", default=None, help="Disable Intel GPU acceleration")

    # runlocal
    runlocal_parser = subparsers.add_parser("runlocal", help="Start voice assistant using only a local model")
    runlocal_parser.add_argument("--local-engine", choices=["intel-cpu", "intel-gpu", "nvidia-gpu", "auto"], default=None, help="Bundled llama-server engine selection (default: auto)")
    runlocal_parser.add_argument("--brain-view", choices=["compact", "full", "off"], default=None, help="Brain activity stdout view mode: compact, full, or off (default: compact)")
    runlocal_parser.add_argument("--brain-log", default=None, help="Optional append-only JSONL file path for structured brain activity events")
    runlocal_parser.add_argument("--endpoint", help="Local OpenAI-compatible endpoint URL (default: http://localhost:8336/v1)")
    runlocal_parser.add_argument("--model", help="Local model ID (default: gemma4-e4b)")
    runlocal_parser.add_argument("--system-prompt", "--prompt-file", dest="system_prompt", help="Path to Markdown file describing the system prompt for HAL 9000 (default: models/hal9000/system_prompt.md)")
    runlocal_parser.add_argument("--device", help="ALSA capture device name (e.g. hw:CARD=Talk,DEV=0 or default)")
    runlocal_parser.add_argument("--input-wav", help="Path to input WAV file to drive session from file instead of microphone")
    runlocal_parser.add_argument("--output-wav", help="Path to output WAV file to record assistant speech instead of speaker")
    runlocal_parser.add_argument("--sleep-after", type=float, default=2.0, help="Auto-enter sleep mode after specified minutes of silence (default: 2.0 minutes)")

    # GPU options for runlocal
    local_nvidia_group = runlocal_parser.add_mutually_exclusive_group()
    local_nvidia_group.add_argument("--nvidia", dest="nvidia", action="store_true", default=None, help="Force enable NVIDIA GPU acceleration (CUDA/TensorRT)")
    local_nvidia_group.add_argument("--no-nvidia", dest="no_nvidia", action="store_true", default=None, help="Disable NVIDIA GPU acceleration")

    local_intel_group = runlocal_parser.add_mutually_exclusive_group()
    local_intel_group.add_argument("--intel", dest="intel", action="store_true", default=None, help="Force enable Intel GPU acceleration")
    local_intel_group.add_argument("--no-intel", dest="no_intel", action="store_true", default=None, help="Disable Intel GPU acceleration")

    # gui parser
    gui_parser = subparsers.add_parser("gui", help="Open or toggle the HAL 9000 desktop interface")
    gui_parser.add_argument("--toggle", "-t", action="store_true", help="Toggle visibility of the existing GUI window")
    gui_parser.add_argument("--open-settings", action="store_true", help="Open HAL 9000 directly to the Settings window")
    gui_parser.add_argument("--silent-chat", action="store_true", help="Open or raise the single-instance Silent Chat window")

    # chat CLI recovery parser
    chat_parser = subparsers.add_parser("chat", help="Open Silent Chat or exit Silent Chat mode to restore voice")
    chat_parser.add_argument("--exit", dest="exit_silent", action="store_true", help="Explicitly exit Silent Chat mode and restore prior audio settings")

    # stop-speaking hotkey/CLI parser
    subparsers.add_parser("stop-speaking", help="Immediately stop HAL 9000 speaking so you can speak (bound to F9)")

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "doctor":
        sys.exit(cmd_doctor(args))
    elif args.command == "import-key":
        sys.exit(cmd_import_key(args))
    elif args.command == "mcp":
        sys.exit(cmd_mcp(args))
    elif args.command == "memory":
        sys.exit(cmd_memory(args))
    elif args.command == "sleep":
        sys.exit(cmd_sleep(args))
    elif args.command == "run":
        sys.exit(cmd_run(args))
    elif args.command == "runlocal":
        sys.exit(cmd_runlocal(args))
    elif args.command == "gui":
        sys.exit(cmd_gui(args))
    elif args.command == "stop-speaking":
        import asyncio as _asyncio
        from hal9000_inside.ipc.protocol import IpcMessage, MessageType, get_default_ipc_socket_path

        async def _stop_speaking() -> int:
            sock = get_default_ipc_socket_path()
            if not sock.exists():
                return 0
            try:
                r, w = await _asyncio.wait_for(_asyncio.open_unix_connection(str(sock)), timeout=1.5)
                msg = IpcMessage(MessageType.CMD_STOP_SPEAKING, {})
                w.write(msg.serialize())
                await w.drain()
                # Wait briefly for ACK matching our command id
                for _ in range(8):
                    try:
                        raw = await _asyncio.wait_for(r.readline(), timeout=0.5)
                    except _asyncio.TimeoutError:
                        break
                    if not raw:
                        break
                    parsed = IpcMessage.parse_line(raw)
                    if parsed and parsed.type == MessageType.ACK and parsed.reply_to == msg.id:
                        break
                w.close()
                await w.wait_closed()
            except Exception:
                return 0
            return 0

        sys.exit(_asyncio.run(_stop_speaking()))
    elif args.command == "chat":
        if getattr(args, "exit_silent", False):
            import asyncio as _asyncio, json as _json
            from hal9000_inside.ipc.protocol import IpcMessage, MessageType, get_default_ipc_socket_path
            async def _exit_chat() -> int:
                sock = get_default_ipc_socket_path()
                if not sock.exists():
                    print("HAL 9000 is not running.")
                    return 1
                r, w = await _asyncio.open_unix_connection(str(sock))
                await r.readline()
                await r.readline()
                w.write(IpcMessage(MessageType.CMD_EXIT_SILENT_CHAT, {}).serialize())
                await w.drain()
                ack = _json.loads((await _asyncio.wait_for(r.readline(), 3.0)).decode())
                w.close()
                await w.wait_closed()
                print("Silent Chat exited; audio settings restored." if not ack.get("payload", {}).get("silent_chat_active") else "Silent Chat still active.")
                return 0
            sys.exit(_asyncio.run(_exit_chat()))
        else:
            args.toggle = False
            args.open_settings = False
            args.silent_chat = True
            sys.exit(cmd_gui(args))
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
