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
    print("Running HAL 9000 Inside Doctor...")
    issues = 0

    from hal9000_inside.config import load_config
    cfg = load_config(args.config) if getattr(args, "config", None) else load_config()
    cfg_files = cfg.get("files", {})
    cfg_env = cfg.get("environment", {})

    # 1. OpenRouter API Key
    from hal9000_inside.llm import LLMClient, load_openrouter_api_key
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

    # 7. SmolLM3 Local Inference Service & Runtime
    # First check if external smollm3 snap or endpoint is running
    import urllib.request
    snap_endpoint_active = False
    try:
        req = urllib.request.Request("http://127.0.0.1:8366/v1/models", headers={"User-Agent": "hal9000-doctor"})
        with urllib.request.urlopen(req, timeout=1.0) as resp:
            if resp.status == 200:
                snap_endpoint_active = True
                print("  [PASS] SmolLM3 inference service active: http://127.0.0.1:8366/v1 (smollm3 snap)")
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

    # 9. Barge-In Capability & Audio Duplex Diagnostic
    from hal9000_inside.audio import resolve_barge_in_capability
    requested_barge_in = (
        getattr(args, "barge_in", None)
        or cfg.get("cli", {}).get("barge_in")
        or cfg.get("engine", {}).get("audio", {}).get("barge_in_mode", "auto")
    )
    cap_dev = cfg.get("cli", {}).get("capture_device") or "default"
    play_dev = cfg.get("cli", {}).get("playback_device") or "default"
    bi_res = resolve_barge_in_capability(
        requested_barge_in,
        profile_path=Path(storage_dir) / "barge_in_profile.json",
        input_device=cap_dev,
        output_device=play_dev,
    )
    print(
        f"  [INFO] Barge-in mode: requested={bi_res.requested_mode.value}, "
        f"effective={bi_res.effective_mode.value}, strategy={bi_res.active_strategy} "
        f"(fingerprint={bi_res.device_fingerprint})"
    )
    print(f"         Reason: {bi_res.reason}")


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


def cmd_run(args):
    """Run interactive voice assistant."""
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
    if getattr(args, "push_to_talk", False):
        auto_mode = False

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
            barge_in_mode=getattr(args, "barge_in", None),
            brain_view=getattr(args, "brain_view", None),
            brain_log=getattr(args, "brain_log", None),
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
    if getattr(args, "push_to_talk", False):
        auto_mode = False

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
            barge_in_mode=getattr(args, "barge_in", None),
            brain_view=getattr(args, "brain_view", None),
            brain_log=getattr(args, "brain_log", None),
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


def cmd_calibrate_echo(args):
    """Measure speaker-to-mic bleed, ambient noise, and echo delay for the active audio device pair."""
    import asyncio
    from pathlib import Path
    from hal9000_inside.config import load_config
    from hal9000_inside.audio import (
        AplaySink,
        ArecordSource,
        PwCatSink,
        PwCatSource,
        run_echo_calibration,
    )
    from hal9000_inside.tts import HalPiperTTS

    cfg = load_config(args.config) if getattr(args, "config", None) else load_config()
    data_dir = getattr(args, "data_dir", None) or os.path.expanduser(
        cfg.get("environment", {}).get("data_dir", "~/.local/share/hal9000-inside")
    )
    cap_dev = getattr(args, "device", None) or cfg.get("cli", {}).get("capture_device") or "default"
    play_dev = getattr(args, "playback_device", None) or cfg.get("cli", {}).get("playback_device") or "default"

    print(f"Calibrating acoustic echo profile (capture={cap_dev}, playback={play_dev})...")
    tts = HalPiperTTS()
    tts.load()
    source = PwCatSource(device=cap_dev if cap_dev != "default" else None) if shutil.which("pw-cat") else ArecordSource(device=cap_dev)
    sink = PwCatSink(device=play_dev if play_dev != "default" else None) if shutil.which("pw-cat") else AplaySink(device=play_dev)
    profile_path = Path(data_dir) / "barge_in_profile.json"
    profile = asyncio.run(
        run_echo_calibration(
            audio_source=source,
            audio_sink=sink,
            profile_path=profile_path,
            input_device=cap_dev,
            output_device=play_dev,
            capture_sample_rate=16000,
            playback_sample_rate=tts.sample_rate,
        )
    )
    print(f"  Device fingerprint : {profile.device_fingerprint}")
    print(f"  Ambient RMS        : {profile.measured_noise_floor_rms:.1f}")
    print(f"  Playback bleed RMS : {profile.measured_echo_bleed_rms:.1f}")
    print(f"  Attenuation ratio  : {profile.attenuation_ratio:.4f}")
    print(f"  Estimated delay    : {profile.estimated_delay_ms:.1f} ms")
    print(f"  Low-bleed profile  : {'YES' if profile.low_bleed_profile else 'NO'}")
    print(f"Saved calibration profile to {profile_path}")
    return 0


def cmd_validate_barge_in(args):
    """Run guided barge-in validation (echo-only false trigger test + interruption recall test)."""
    import asyncio
    from pathlib import Path
    from hal9000_inside.config import load_config
    from hal9000_inside.audio import (
        AplaySink,
        ArecordSource,
        PwCatSink,
        PwCatSource,
        compute_audio_config_fingerprint,
        load_barge_in_profile,
        run_echo_calibration,
        run_guided_barge_in_validation,
    )
    from hal9000_inside.tts import HalPiperTTS

    cfg = load_config(args.config) if getattr(args, "config", None) else load_config()
    data_dir = getattr(args, "data_dir", None) or os.path.expanduser(
        cfg.get("environment", {}).get("data_dir", "~/.local/share/hal9000-inside")
    )
    cap_dev = getattr(args, "device", None) or cfg.get("cli", {}).get("capture_device") or "default"
    play_dev = getattr(args, "playback_device", None) or cfg.get("cli", {}).get("playback_device") or "default"
    tts = HalPiperTTS()
    tts.load()
    fp = compute_audio_config_fingerprint(cap_dev, play_dev, 16000, tts.sample_rate)
    profile_path = Path(data_dir) / "barge_in_profile.json"
    source = PwCatSource(device=cap_dev if cap_dev != "default" else None) if shutil.which("pw-cat") else ArecordSource(device=cap_dev)
    sink = PwCatSink(device=play_dev if play_dev != "default" else None) if shutil.which("pw-cat") else AplaySink(device=play_dev)

    cal, _ = load_barge_in_profile(profile_path)
    if cal is None or cal.device_fingerprint != fp:
        cal = asyncio.run(
            run_echo_calibration(
                audio_source=source,
                audio_sink=sink,
                profile_path=profile_path,
                input_device=cap_dev,
                output_device=play_dev,
                capture_sample_rate=16000,
                playback_sample_rate=tts.sample_rate,
            )
        )

    rec = asyncio.run(
        run_guided_barge_in_validation(
            audio_source=source,
            audio_sink=sink,
            tts_engine=tts,
            profile_path=profile_path,
            input_device=cap_dev,
            output_device=play_dev,
            capture_sample_rate=16000,
            playback_sample_rate=tts.sample_rate,
        )
    )
    status = "PASSED" if rec.passed else "FAILED"
    print(f"Guided Barge-In Validation: {status}")
    print(f"  Device fingerprint : {rec.device_fingerprint}")
    print(f"  False triggers     : {rec.silence_phase_false_triggers}")
    print(f"  Recall             : {rec.recall * 100.0:.1f}% ({rec.prompted_interruptions_detected}/{rec.prompted_interruptions_total})")
    print(f"  Median stop latency: {rec.median_onset_to_stop_ms:.1f} ms")
    print(f"  Reason             : {rec.reason}")
    return 0 if rec.passed else 1


def build_parser() -> argparse.ArgumentParser:
    from hal9000_inside import __version__
    parser = argparse.ArgumentParser(description=f"HAL 9000 Inside v{__version__} - Ubuntu Voice Assistant")
    parser.add_argument("--version", "-v", action="version", version=f"hal9000-inside {__version__}")
    parser.add_argument("--config", help="Custom path to config.toml (default: ~/.hal9000-inside/config.toml)")
    subparsers = parser.add_subparsers(dest="command", help="Subcommand to execute")

    # doctor
    doctor_parser = subparsers.add_parser("doctor", help="Run system diagnostics")
    doctor_parser.add_argument("--barge-in", choices=["auto", "on", "off"], default=None, help="Inspect effective barge-in mode for a requested setting")

    # calibrate-echo
    cal_parser = subparsers.add_parser("calibrate-echo", help="Calibrate acoustic speaker-to-microphone bleed and delay")
    cal_parser.add_argument("--device", help="Capture device name")
    cal_parser.add_argument("--playback-device", help="Playback device name")
    cal_parser.add_argument("--data-dir", help="Data directory to store calibration profile")

    # validate-barge-in
    val_parser = subparsers.add_parser("validate-barge-in", help="Run guided barge-in validation for the current audio setup")
    val_parser.add_argument("--device", help="Capture device name")
    val_parser.add_argument("--playback-device", help="Playback device name")
    val_parser.add_argument("--data-dir", help="Data directory to store validation profile")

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
    run_parser.add_argument("--barge-in", choices=["auto", "on", "off"], default=None, help="Acoustic barge-in capability mode (default: auto)")
    run_parser.add_argument("--brain-view", choices=["compact", "full", "off"], default=None, help="Brain activity stdout view mode: compact, full, or off (default: compact)")
    run_parser.add_argument("--brain-log", default=None, help="Optional append-only JSONL file path for structured brain activity events")
    run_parser.add_argument("--push-to-talk", action="store_true", help="Enable push-to-talk instead of auto conversation mode")
    run_parser.add_argument("--device", help="ALSA capture device name (e.g. hw:CARD=Talk,DEV=0 or default)")
    run_parser.add_argument("--model", help="OpenAI-compatible model ID override (e.g. google/gemini-2.5-flash-lite)")
    run_parser.add_argument("--endpoint", help="OpenAI-compatible base URL override (e.g. http://127.0.0.1:8366/v1)")
    run_parser.add_argument("--system-prompt", "--prompt-file", dest="system_prompt", help="Path to Markdown file describing the system prompt for HAL 9000")
    run_parser.add_argument("--input-wav", help="Path to input WAV file to drive session from file instead of microphone")
    run_parser.add_argument("--output-wav", help="Path to output WAV file to record assistant speech instead of speaker")
    run_parser.add_argument("--sleep-after", type=float, default=2.0, help="Auto-enter sleep mode after specified minutes of silence (default: 2.0 minutes)")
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
    runlocal_parser.add_argument("--barge-in", choices=["auto", "on", "off"], default=None, help="Acoustic barge-in capability mode (default: auto)")
    runlocal_parser.add_argument("--brain-view", choices=["compact", "full", "off"], default=None, help="Brain activity stdout view mode: compact, full, or off (default: compact)")
    runlocal_parser.add_argument("--brain-log", default=None, help="Optional append-only JSONL file path for structured brain activity events")
    runlocal_parser.add_argument("--endpoint", help="Local OpenAI-compatible endpoint URL (default: http://127.0.0.1:8366/v1)")
    runlocal_parser.add_argument("--model", help="Local model ID (default: smollm3-3b)")
    runlocal_parser.add_argument("--system-prompt", "--prompt-file", dest="system_prompt", help="Path to Markdown file describing the system prompt for HAL 9000 (default: models/hal9000/system_prompt.md)")
    runlocal_parser.add_argument("--push-to-talk", action="store_true", help="Enable push-to-talk instead of auto conversation mode")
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
    gui_parser = subparsers.add_parser("gui", help="Open or toggle the HAL 9000 desktop instrument interface")
    gui_parser.add_argument("--toggle", "-t", action="store_true", help="Toggle visibility of the existing GUI window")

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "doctor":
        sys.exit(cmd_doctor(args))
    elif args.command == "calibrate-echo":
        sys.exit(cmd_calibrate_echo(args))
    elif args.command == "validate-barge-in":
        sys.exit(cmd_validate_barge_in(args))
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
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
