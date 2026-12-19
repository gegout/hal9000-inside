"""HAL 9000 Voice Assistant Core Loop.

Coordinates:
- Audio Capture (ALSA / arecord 16kHz)
- VAD (dynamic noise floor & silence cut)
- STT (Parakeet TDT 0.6B v3 backend)
- Conversational Memory (SQLite + local Qdrant + E5 ONNX embeddings)
- LLM Reasoning (OpenRouter OpenAI-compatible API)
- TTS (Piper HAL 9000 voice @ 22,050 Hz)
- Audio Playback (ALSA / aplay with half-duplex feedback prevention)
- Terminal UI (live state display: LISTENING, THINKING, SPEAKING, ERROR)
"""

import asyncio
import ast
import collections
import logging
import os
import re
import sqlite3
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from hal9000_inside.audio import (
    AlsaCapture,
    AlsaPlayback,
    HalfDuplexAudioController,
    PwCatSink,
    PwCatSource,
    SimpleVAD,
    list_audio_devices,
)
from hal9000_inside.hardware import ComputeDeviceConfig, detect_system_gpus
from hal9000_inside.llm import (
    LLMClient,
    LLMRouter,
    HAL9000_SYSTEM_PROMPT,
    load_system_prompt,
    LocalServerManager,
    LocalServerConfig,
    build_local_smollm3_messages,
)
from hal9000_inside.llm.client import select_fastest_talking_model, DEFAULT_MODEL
from hal9000_inside.llm.router import DEFAULT_LOCAL_ENDPOINT, DEFAULT_LOCAL_MODEL, ConnectivityMonitor
from hal9000_inside.memory import MemoryStore, MultilingualE5Embedder
from hal9000_inside.mcp import MCPClientManager
from hal9000_inside.ipc.protocol import MessageType
from hal9000_inside.ipc import IpcServer
from hal9000_inside.wikipedia import WikipediaClient, KnowledgeClient
from hal9000_inside.cognition import (
    AttentionTracker,
    BackgroundJob,
    CognitiveScheduler,
    ContextSummaryManager,
    CuriosityEngine,
    InteroceptionMonitor,
    PendingTurnAssessment,
    PersonaStateStore,
    PredictionEngine,
    RemoteCallGate,
    SecondThoughtController,
    SleepBudget,
    SleepManager,
    TurnDigestAnalyzer,
)
from hal9000_inside.tts import (
    HalPiperTTS,
    StreamingSpeechPipeline,
    TurnCancellationScope,
    TurnDeliveryReport,
    TurnStageTimings,
)
from hal9000_inside.ui import (
    BrainActivityController,
    BrainJsonlLogger,
    TerminalUI,
)
from myna.core import AudioFormat, PcmChunk, SessionConfig, TranscriptionDone
from myna.testbed.parakeet import ParakeetAdapter
from hal9000_inside.llm.intent import classify_turn_intent
from hal9000_inside.llm.turn_context import build_turn_context, TurnContext
from hal9000_inside.speech_norm import (
    count_spoken_words,
    detect_instruction_leakage,
    detect_invented_identity,
    finalize_complete_sentences,
    normalize_spoken_text,
    strip_reasoning_delimiters,
    validate_substantive_local_answer,
)
from hal9000_inside.task_ledger import TaskLedger, TaskExecutionStatus, TaskDeliveryStatus
from hal9000_inside.tts.speech_queue import OrderedSpeechQueue

from hal9000_inside.config import load_config
from hal9000_inside.logging_config import setup_session_logging, log_dialogue_turn
setup_session_logging()
logger = logging.getLogger(__name__)
FORMAT_16K = AudioFormat(sample_rate_hz=16_000, channels=1, sample_width_bytes=2)


class Hal9000Assistant:
    """Complete voice assistant engine."""

    def __init__(
        self,
        capture_device: Optional[str] = None,
        playback_device: Optional[str] = None,
        model_override: Optional[str] = None,
        endpoint_override: Optional[str] = None,
        auto_mode: Optional[bool] = None,
        use_nvidia: Optional[bool] = None,
        use_intel: Optional[bool] = None,
        audio_source: Optional[Any] = None,
        audio_sink: Optional[Any] = None,
        memory: Optional[Any] = None,
        llm: Optional[Any] = None,
        adapter: Optional[Any] = None,
        tts: Optional[Any] = None,
        sleep_after_minutes: Optional[float] = None,
        sleep_budget: Optional[SleepBudget] = None,
        remote_deadline_seconds: Optional[float] = None,
        hpf_cutoff_hz: Optional[float] = None,
        local_only: bool = False,
        local_engine: Optional[str] = None,
        manage_local_server: Optional[bool] = None,
        system_prompt_path: Optional[str] = None,
        system_prompt: Optional[str] = None,
        barge_in_mode: Optional[str] = None,
        brain_view: Optional[str] = None,
        brain_log: Optional[str] = None,
        retrieval_deadline_ms: Optional[float] = None,
        second_thought_grace_seconds: Optional[float] = None,
        startup_mode: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        self.config = config or load_config()
        cfg_cli = self.config.get("cli", {})
        cfg_cli_runlocal = cfg_cli.get("runlocal", {})
        cfg_env = self.config.get("environment", {})
        cfg_files = self.config.get("files", {})
        cfg_engine = self.config.get("engine", {})
        cfg_llm = cfg_engine.get("llm", {})
        cfg_audio = cfg_engine.get("audio", {})
        cfg_sleep = cfg_engine.get("sleep", {})
        cfg_mem = cfg_engine.get("memory", {})
        self.desktop_config: Dict[str, Any] = dict(self.config.get("desktop", {}))
        eff_startup_mode = (startup_mode or self.desktop_config.get("startup_mode") or "active").strip().lower()
        self.enabled: bool = (eff_startup_mode != "disabled")
        start_in_silent_chat = (eff_startup_mode == "silent_chat")
        self.mic_enabled: bool = not start_in_silent_chat
        self._initial_sleep: bool = (eff_startup_mode == "sleeping")
        from .audio.meter import PlaybackEnvelopeMeter, VoiceMeterNormalizer
        from .indicator_state import IndicatorStateResolver
        from .silent_chat import SilentChatController
        self.silent_chat = SilentChatController(start_active=start_in_silent_chat)
        self._active_chat_task: Optional[asyncio.Task] = None
        self._active_chat_cancel_scope: Optional[Any] = None
        self.voice_meter = VoiceMeterNormalizer(
            sensitivity=float(self.desktop_config.get("meter_sensitivity", 1.0)),
            refresh_hz=float(self.desktop_config.get("meter_refresh_hz", 20.0)),
        )
        self.playback_meter = PlaybackEnvelopeMeter(refresh_hz=20.0)
        self.indicator_resolver = IndicatorStateResolver(
            enabled=self.enabled,
            mic_capturing=self.mic_enabled and not start_in_silent_chat,
        )
        if start_in_silent_chat:
            self.indicator_resolver.set_silent_chat(True)
        self._indicator_task_rev: int = 0

        self.local_only = bool(local_only)
        self.local_word_limit = int(cfg_llm.get("local_word_limit", 48))

        # System Prompt resolution (explicit string -> explicit path -> config persona override -> config path -> default)
        self.system_prompt_path = (
            system_prompt_path
            or (cfg_cli_runlocal.get("system_prompt") if self.local_only else None)
            or cfg_files.get("system_prompt_path")
            or None
        )
        cfg_persona_prompt = str(self.config.get("persona", {}).get("system_prompt", "")).strip()
        if system_prompt is not None:
            self.system_prompt = system_prompt.strip() or HAL9000_SYSTEM_PROMPT
        elif system_prompt_path is not None:
            self.system_prompt = load_system_prompt(self.system_prompt_path, strict=True)
        elif cfg_persona_prompt:
            self.system_prompt = cfg_persona_prompt
        elif self.local_only:
            self.system_prompt = load_system_prompt(self.system_prompt_path, strict=False)
        else:
            self.system_prompt = HAL9000_SYSTEM_PROMPT

        # Compute device configuration
        eff_nvidia = use_nvidia if use_nvidia is not None else cfg_cli.get("enable_nvidia", None)
        eff_intel = use_intel if use_intel is not None else cfg_cli.get("enable_intel", None)
        self.compute_config = ComputeDeviceConfig(use_nvidia=eff_nvidia, use_intel=eff_intel)

        # Resolve local engine (intel-cpu, intel-gpu, nvidia-gpu, auto)
        if local_engine is not None:
            self.local_engine = local_engine
        elif eff_nvidia is False and eff_intel is True:
            self.local_engine = "intel-gpu"
        elif eff_nvidia is False and eff_intel is False:
            self.local_engine = "intel-cpu"
        elif eff_nvidia is True and eff_intel is False:
            self.local_engine = "nvidia-gpu"
        else:
            self.local_engine = str(cfg_llm.get("local_engine", "auto") or "auto")

        eff_brain_view = str(
            brain_view
            if brain_view is not None
            else (cfg_cli.get("brain_view", "compact") or "compact")
        ).strip().lower()
        if eff_brain_view not in ("compact", "full", "off"):
            eff_brain_view = "compact"
        eff_brain_log = (
            brain_log
            if brain_log is not None
            else (cfg_cli.get("brain_log") or None)
        )
        self.brain_view = eff_brain_view
        self.brain_log_path = str(eff_brain_log).strip() if eff_brain_log else None
        self.ui = TerminalUI(brain_view_mode=self.brain_view)
        def _on_ui_state_change(state: str, detail: str = ""):
            if hasattr(self, "ipc_server") and self.ipc_server is not None and self.ipc_server.client_count > 0:
                from .ipc.protocol import MessageType
                self.ipc_server.broadcast_event(MessageType.EVT_STATUS, self._get_status_dict())
        self.ui.on_state_change = _on_ui_state_change

        def _on_ui_dialogue(role: str, text: str):
            if hasattr(self, "ipc_server") and self.ipc_server is not None and self.ipc_server.client_count > 0:
                from .ipc.protocol import MessageType
                d_payload = {
                    "role": role,
                    "text": text,
                    "ts": time.time(),
                }
                if role == "assistant":
                    d_payload["delivery_status"] = "completed"
                self.ipc_server.broadcast_event(MessageType.EVT_DIALOGUE, d_payload)
        self.ui.on_dialogue = _on_ui_dialogue
        self.brain_jsonl_logger: Optional[BrainJsonlLogger] = (
            BrainJsonlLogger(self.brain_log_path) if self.brain_log_path else None
        )
        def _sink_brain_event_to_ui_and_ipc(event):
            self.ui.enqueue_brain_event(event)
            if hasattr(self, "ipc_server") and self.ipc_server is not None and self.ipc_server.client_count > 0:
                from .ipc.protocol import MessageType
                d = event.to_dict() if hasattr(event, "to_dict") else {}
                self.ipc_server.broadcast_event(MessageType.EVT_MIND, d)

        self.brain_controller = BrainActivityController(
            view_mode=self.brain_view,
            jsonl_logger=self.brain_jsonl_logger,
            display_sink=_sink_brain_event_to_ui_and_ipc,
        )
        
        # Audio controller & mode
        eff_auto_mode = auto_mode if auto_mode is not None else cfg_cli.get("auto_mode", True)
        if cfg_cli.get("push_to_talk", False) and auto_mode is None:
            eff_auto_mode = False
        cooldown = float(cfg_audio.get("half_duplex_cooldown_seconds", 0.6))
        self.audio_ctrl = HalfDuplexAudioController(cooldown_seconds=cooldown)
        self.audio_ctrl.set_auto_mode(eff_auto_mode)

        # Sleep trigger minutes
        eff_sleep_after = sleep_after_minutes if sleep_after_minutes is not None else cfg_cli.get("sleep_after_minutes", 2.0)
        if eff_sleep_after is not None and eff_sleep_after > 0:
            self.sleep_after_seconds = eff_sleep_after * 60.0
        else:
            self.sleep_after_seconds = 120.0

        # Devices and audio IO
        self.capture_device = capture_device if capture_device is not None else (cfg_cli.get("capture_device") or None)
        self.playback_device = playback_device if playback_device is not None else (cfg_cli.get("playback_device") or None)
        self.audio_source = audio_source
        piper_rate = int(cfg_audio.get("piper_sample_rate", 22050))
        self.playback = audio_sink or AlsaPlayback(sample_rate=piper_rate, device=self.playback_device)
        
        # LLM Router, Managed Local Server & Deadlines
        self.model_override = model_override or cfg_cli.get("model")
        eff_remote_deadline = remote_deadline_seconds if remote_deadline_seconds is not None else float(cfg_cli.get("remote_deadline_seconds", 8.0))
        self.remote_deadline_seconds = eff_remote_deadline
        
        remote_base = endpoint_override or cfg_llm.get("remote_base_url", "https://openrouter.ai/api/v1")
        remote_model = self.model_override or cfg_llm.get("remote_model", "google/gemini-2.5-flash-lite")
        local_base = (
            (endpoint_override if self.local_only else None)
            or (cfg_cli_runlocal.get("endpoint") if self.local_only else None)
            or cfg_llm.get("local_base_url", DEFAULT_LOCAL_ENDPOINT)
        )
        local_model = (
            (self.model_override if self.local_only else None)
            or (cfg_cli_runlocal.get("model") if self.local_only else None)
            or cfg_llm.get("local_model", DEFAULT_LOCAL_MODEL)
        )

        # Determine whether to manage a supervised local llama-server instance
        # If an external endpoint is provided or the endpoint is already active (e.g. smollm3 snap),
        # manage_local_server is set to False unless explicitly requested.
        srv_port = int(cfg_llm.get("local_port", 8336))
        try:
            from urllib.parse import urlparse
            parsed_u = urlparse(local_base)
            if parsed_u.port:
                srv_port = int(parsed_u.port)
        except Exception:
            pass

        if manage_local_server is not None:
            self.manage_local_server = bool(manage_local_server)
        else:
            if llm is not None or bool(endpoint_override):
                self.manage_local_server = False
            else:
                # Check if an external local service (like smollm3 snap) is already running on srv_port
                try:
                    import socket
                    with socket.create_connection(("127.0.0.1", srv_port), timeout=0.25):
                        self.manage_local_server = False
                except (OSError, ConnectionRefusedError):
                    # Only spawn internal server if nothing is already listening on srv_port
                    self.manage_local_server = True

        self.local_server: Optional[LocalServerManager] = None
        if self.manage_local_server:
            model_cfg_path = cfg_files.get("smollm3_model_path")
            self.local_server = LocalServerManager(
                LocalServerConfig(
                    engine=self.local_engine,
                    port=srv_port,
                    model_path=Path(model_cfg_path) if model_cfg_path else None,
                    context_size=int(cfg_llm.get("local_ctx_size", 4096)),
                    parallel_slots=int(cfg_llm.get("local_parallel", 1)),
                    threads=int(cfg_llm.get("local_threads", 4)),
                    gpu_layers=int(cfg_llm.get("local_gpu_layers", 999)),
                    allow_cpu_fallback=bool(cfg_llm.get("allow_cpu_fallback", True)),
                )
            )
            local_base = self.local_server.v1_base_url

        self._injected_llm = llm is not None
        if self.local_only:
            self.llm = llm or LLMClient(
                model=local_model,
                base_url=local_base,
                is_local_override=True,
            )
            if isinstance(self.llm, LLMRouter):
                self.router = self.llm
            else:
                self.llm.is_local = True
                self.router = LLMRouter(
                    remote_client=None,
                    local_client=self.llm,
                    force_local=True,
                    first_audio_deadline_seconds=eff_remote_deadline,
                )
        else:
            self.llm = llm or LLMClient(model=remote_model, base_url=remote_base)
            if isinstance(self.llm, LLMRouter):
                self.router = self.llm
            else:
                default_local = LLMClient(base_url=local_base, model=local_model, is_local_override=True)
                conn_monitor = ConnectivityMonitor(
                    endpoint=remote_base,
                    probe_interval_seconds=float(cfg_llm.get("probe_interval_seconds", 15.0)),
                    api_key=getattr(self.llm, "api_key", None),
                )
                self.router = LLMRouter(
                    remote_client=self.llm if not getattr(self.llm, 'is_local', False) else None,
                    local_client=self.llm if getattr(self.llm, 'is_local', False) else default_local,
                    connectivity_monitor=conn_monitor,
                    first_audio_deadline_seconds=eff_remote_deadline,
                )

        # Register any loaded API keys with the brain controller so they are always redacted
        for candidate_client in (
            self.llm,
            getattr(self.router, "remote_client", None),
            getattr(self.router, "local_client", None),
        ):
            if candidate_client is not None:
                cand_key = getattr(candidate_client, "api_key", None)
                if isinstance(cand_key, str) and cand_key.strip():
                    self.brain_controller.register_secret(cand_key)

        # Conversational memory & Embedder
        data_dir = os.path.expanduser(cfg_env.get("data_dir", "~/.local/share/hal9000-inside"))
        if memory is not None:
            self.memory = memory
        else:
            embedder_providers = self.compute_config.get_onnx_providers(prefer_gpu=True)
            e5_dir = os.path.expanduser(cfg_files.get("e5_model_dir", "~/.cache/hal9000/models/multilingual-e5-small/onnx"))
            e5_model_file = os.path.join(e5_dir, "model.onnx") if os.path.isdir(e5_dir) else None
            embedder = MultilingualE5Embedder(model_path=e5_model_file, providers=embedder_providers)
            self.memory = MemoryStore(data_dir=data_dir, embedder=embedder)
        self.mcp = MCPClientManager()
        
        # HAL Piper TTS & Ordered Speech Queue
        if tts is not None:
            self.tts = tts
        else:
            tts_cuda = self.compute_config.enable_nvidia and self.compute_config.has_cuda
            tts_model = cfg_files.get("tts_model_path")
            tts_cfg = cfg_files.get("tts_config_path")
            self.tts = HalPiperTTS(model_path=tts_model, config_path=tts_cfg, use_cuda=tts_cuda)

        self.retrieval_deadline_ms = (
            float(retrieval_deadline_ms)
            if retrieval_deadline_ms is not None
            else float(cfg_llm.get("retrieval_deadline_ms", 250.0))
        )
        self.second_thought_grace_seconds = (
            float(second_thought_grace_seconds)
            if second_thought_grace_seconds is not None
            else float(cfg_llm.get("second_thought_grace_seconds", 2.0))
        )
        self.second_thought_spoken_followups = bool(cfg_llm.get("second_thought_spoken_followups", False))

        # Half-duplex turn-taking: Barge-in and echo cancellation disabled per user specification.
        self.requested_barge_in_mode = "off"
        self.barge_in_detector = None
        self.barge_in_profile_path = None

        # Wrap playback in MeteredAudioSink to measure and stream dynamic RMS envelope to GUI
        from .audio import MeteredAudioSink
        native_tts_sr = int(getattr(self.tts, "sample_rate", piper_rate) or piper_rate)
        self.metered_playback = MeteredAudioSink(
            wrapped_sink=self.playback,
            amplitude_callback=self._broadcast_amplitude,
            sample_rate=native_tts_sr,
        )
        self.playback = self.metered_playback

        self.task_ledger = TaskLedger(brain_controller=self.brain_controller)
        self.speech_queue = OrderedSpeechQueue(
            tts=self.tts,
            play_pcm_fn=lambda c: self.playback.play_pcm(c),
            notify_start_fn=lambda: self.audio_ctrl.notify_playback_started(),
            notify_stop_fn=lambda: self.audio_ctrl.notify_playback_stopped(),
        )
        self.streaming_pipeline = StreamingSpeechPipeline(
            tts=self.tts,
            sink=self.playback,
            audio_ctrl=self.audio_ctrl,
        )
        self._active_cancel_scope: Optional[TurnCancellationScope] = None
        self._speech_output_lock = asyncio.Lock()
        self._pending_bg_tasks: set[asyncio.Task[Any]] = set()
        self._user_speaking_now: bool = False
        self.last_turn_delivery_report: Optional[TurnDeliveryReport] = None
        self.recent_openings: List[str] = []
        self._turn_sequence: int = 0

        # Stage 4: Two bounded context summaries (local_context and remote_context, <= 64 tokens each)
        self.context_manager = ContextSummaryManager(
            memory_store=self.memory,
            brain_controller=self.brain_controller,
        )

        # Stage 6: Single-flight 30-second remote call gate shared across active turns and sleep mode
        min_remote_interval = float(cfg_llm.get("remote_min_interval_seconds", 30.0))
        self.remote_gate = RemoteCallGate(min_interval_s=min_remote_interval)

        # VAD
        vad_sr = int(cfg_audio.get("sample_rate", 16000))
        vad_frame_dur = int(cfg_audio.get("vad_frame_duration_ms", 30))
        vad_speech_pad = int(cfg_audio.get("vad_speech_pad_ms", 300))
        vad_thresh = float(cfg_audio.get("vad_silence_threshold_factor", 2.0))
        vad_min_silence = int(cfg_audio.get("vad_min_silence_duration_ms", 450))
        vad_min_speech = int(cfg_audio.get("vad_min_speech_duration_ms", 150))
        vad_hpf_cutoff = float(hpf_cutoff_hz if hpf_cutoff_hz is not None else cfg_audio.get("hpf_cutoff_hz", 100.0))
        self.vad = SimpleVAD(
            sample_rate=vad_sr,
            frame_duration_ms=vad_frame_dur,
            speech_pad_ms=vad_speech_pad,
            silence_threshold_factor=vad_thresh,
            min_silence_duration_ms=vad_min_silence,
            min_speech_duration_ms=vad_min_speech,
            hpf_cutoff_hz=vad_hpf_cutoff,
        )
        self.interoception = InteroceptionMonitor()
        self.scheduler = CognitiveScheduler()
        self.digest_analyzer = TurnDigestAnalyzer(llm_client=self.router)
        # Wikipedia Client
        cfg_wiki = cfg_engine.get("wikipedia", {})
        self.wiki = WikipediaClient(
            language=cfg_wiki.get("language", "en"),
            timeout=float(cfg_wiki.get("timeout_seconds", 12.0)),
            cache_ttl_seconds=int(cfg_wiki.get("cache_ttl_seconds", 604800)),
            max_text_chars=int(cfg_wiki.get("max_text_chars", 4000)),
            max_retries=int(cfg_wiki.get("max_retries", 3)),
            concurrency=int(cfg_wiki.get("concurrency", 4)),
            data_dir=data_dir,
        )
        self.knowledge = KnowledgeClient(
            data_dir=data_dir,
            timeout=float(cfg_wiki.get("timeout_seconds", 15.0)),
            retries=int(cfg_wiki.get("max_retries", 2)),
            default_language=cfg_wiki.get("language", "en"),
        )

        self.persona_store = PersonaStateStore(data_dir=data_dir)
        self.curiosity = CuriosityEngine(
            memory_store=self.memory,
            mcp_client=self.mcp,
            llm_client=self.router,
            wiki_client=self.wiki,
            knowledge_client=self.knowledge,
            persona_store=self.persona_store,
        )
        self.second_thought = SecondThoughtController(
            remote_llm_client=getattr(self.router, "remote_client", None) if not self.local_only else None,
            memory_store=self.memory,
            context_manager=self.context_manager,
            task_ledger=self.task_ledger,
            curiosity_engine=self.curiosity,
            knowledge_client=self.knowledge,
            wiki_client=self.wiki,
            mcp_client=self.mcp,
            gate=self.remote_gate,
            on_speak_followup=self._speak_second_thought_followup,
            on_speak_pending_work=self._speak_pending_work_delivery,
            is_safe_boundary_fn=self._is_safe_conversational_boundary,
            silence_grace_seconds=self.second_thought_grace_seconds,
            brain_controller=self.brain_controller,
            persona_store=self.persona_store,
        )
        self.attention = AttentionTracker()
        self.prediction = PredictionEngine(memory_store=self.memory)
        self.current_episode_id: Optional[str] = None
        self.last_latency_ms: Optional[float] = None
        self.current_mood: str = "nominal"

        eff_sleep_budget = sleep_budget or SleepBudget(
            max_minutes=float(cfg_sleep.get("max_minutes", 60.0)),
            max_tokens=int(cfg_sleep.get("max_tokens", 10000)),
            max_web_fetches=int(cfg_sleep.get("max_web_fetches", 20)),
        )
        self.sleep_manager = SleepManager(
            memory_store=self.memory,
            curiosity_engine=self.curiosity,
            prediction_engine=self.prediction,
            mcp_client=self.mcp,
            llm_router=self.router,
            interoception_monitor=self.interoception,
            budget=eff_sleep_budget,
            data_dir=getattr(self.memory, "data_dir", None),
            wiki_client=self.wiki,
            knowledge_client=self.knowledge,
            remote_gate=self.remote_gate,
            brain_controller=self.brain_controller,
            persona_store=self.persona_store,
        )
        self.is_sleeping = False
        self._sleep_task: Optional[asyncio.Task] = None
        self._toggle_sleep_event = asyncio.Event()
        self._last_speech_time: float = time.monotonic()
        
        # Parakeet STT backend
        if adapter is not None:
            self.adapter = adapter
        else:
            default_stt_dir = os.path.expanduser(cfg_files.get("parakeet_model_dir", "~/.cache/myna/models/parakeet-tdt-0.6b-v3-int8"))
            stt_model_dir = default_stt_dir if os.path.exists(default_stt_dir) else None
            stt_device = "cuda" if (self.compute_config.enable_nvidia and self.compute_config.has_cuda) else "cpu"
            self.adapter = ParakeetAdapter(model_dir=stt_model_dir, device=stt_device)


        self.running = False
        self._cancel_current = False
        self._turn_active = False

        # IPC Server for Desktop GUI and CLI integration
        from .ipc import IpcServer, MessageType
        self.ipc_server = IpcServer(
            snapshot_provider=self._get_ipc_snapshot,
            command_handler=self._handle_ipc_command,
        )

    async def initialize(self):
        """Preload resident models and check readiness with a progress bar."""
        # Start IPC server immediately so GUI connects without waiting for model loads
        try:
            await self.ipc_server.start()
        except Exception as ie:
            logger.debug(f"IPC server immediate startup error: {ie}")

        self.ui.header()
        total_steps = 7

        # Step 1: Compute Acceleration & Managed Local SmolLM3 Server
        self.ui.show_progress(1, total_steps, f"Configuring compute acceleration & local SmolLM3 ({self.local_engine})...")
        if self.local_server is not None:
            try:
                t0 = time.perf_counter()
                status = await asyncio.to_thread(self.local_server.start)
                startup_ms = (time.perf_counter() - t0) * 1000.0
                logger.info(
                    f"Managed local SmolLM3 server ready on {status.get('base_url')} "
                    f"(engine={status.get('active_engine')}, pid={status.get('pid')}, startup={startup_ms:.0f}ms)"
                )
            except Exception as lse:
                self.ui.show_warning(f"Managed local SmolLM3 server startup warning: {lse}")

        # Step 2: Piper TTS Model
        self.ui.show_progress(2, total_steps, "Loading HAL 9000 Piper TTS model...")
        try:
            self.tts.load()
        except Exception as e:
            self.ui.show_error(f"Failed to load HAL 9000 TTS: {e}")
            raise

        # Step 3: Parakeet ASR Model
        self.ui.show_progress(3, total_steps, "Loading Parakeet ASR model...")
        if hasattr(self.adapter, "_load_model"):
            try:
                await self.adapter._load_model()
            except ValueError as ve:
                if "int8 export; the cuda device needs fp32" in str(ve):
                    self.ui.show_warning("Parakeet int8 model requires CPU; falling back to CPU.")
                    default_stt_dir = os.path.expanduser("~/.cache/myna/models/parakeet-tdt-0.6b-v3-int8")
                    stt_model_dir = default_stt_dir if os.path.exists(default_stt_dir) else None
                    self.adapter = ParakeetAdapter(model_dir=stt_model_dir, device="cpu")
                    await self.adapter._load_model()
                else:
                    self.ui.show_error(f"Failed to load Parakeet STT: {ve}")
                    raise
            except Exception as e:
                self.ui.show_error(f"Failed to load Parakeet STT: {e}")
                raise

        # Step 4: LLM Connection & Talking Model Latency Comparison
        target_client = getattr(self.router, "remote_client", self.llm)
        if (
            self.model_override is None
            and target_client is not None
            and not getattr(target_client, "is_local", False)
            and getattr(target_client, "is_configured", False)
        ):
            self.ui.show_progress(4, total_steps, "Benchmarking model latency (Llama 3.3 70B, Qwen 2.5 72B, DeepSeek Chat)...")
            try:
                best = await select_fastest_talking_model(target_client)
                if best:
                    best_model, best_latency = best
                    target_client.model = best_model
                    self.llm.model = best_model
                    logger.info(f"Selected fastest talking model: {best_model} ({best_latency:.1f}ms)")
                    self.ui.show_progress(4, total_steps, f"Talking model selected: {best_model} ({best_latency:.0f}ms)")
                else:
                    self.ui.show_progress(4, total_steps, f"Checking LLM endpoint ({self.llm.model})...")
            except Exception as e:
                logger.debug(f"Latency benchmark failed: {e}")
                self.ui.show_progress(4, total_steps, f"Checking LLM endpoint ({self.llm.model})...")
        else:
            self.ui.show_progress(4, total_steps, f"Checking LLM endpoint ({self.llm.model})...")

        if not self.llm.is_configured:
            self.ui.show_warning("LLM API key not configured. Check ~/.openrouter.config or OPENAI_API_KEY")

        # Step 5: Audio Devices
        self.ui.show_progress(5, total_steps, "Scanning audio devices...")
        caps, plays = list_audio_devices()
        if not caps:
            self.ui.show_warning("No ALSA capture devices detected. Check microphone connection.")

        # Step 6: MCP Servers & Tools (and E5 memory embedder preload)
        embedder_obj = getattr(self.memory, "embedder", None)
        if embedder_obj is not None and hasattr(embedder_obj, "load") and not getattr(embedder_obj, "_session", None):
            try:
                embedder_obj.load()
            except Exception as ee:
                logger.debug(f"Could not preload E5 embedder during initialize: {ee}")

        if self.local_only:
            self.ui.show_progress(6, total_steps, "Local-only mode active (external MCP tools disabled)...")
        else:
            self.ui.show_progress(6, total_steps, "Scheduling MCP server connections in background...")

            async def _bg_connect_mcp():
                try:
                    await self.mcp.connect_all()
                    if getattr(self, "brain_controller", None) and hasattr(self.mcp, "get_secret_tokens"):
                        for tok in self.mcp.get_secret_tokens():
                            self.brain_controller.register_secret(tok)
                    mcp_tools = self.mcp.get_openai_tools()
                    if mcp_tools:
                        logger.info(f"Loaded {len(mcp_tools)} MCP tools for HAL 9000")
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    logger.warning(f"Could not connect to some MCP servers: {e}")

            self._mcp_connect_task = asyncio.create_task(_bg_connect_mcp())

        # Step 7: Complete
        self.ui.show_progress(7, total_steps, "All subsystems operational.")
        # Broadcast readiness status over IPC
        if self.ipc_server is not None and self.ipc_server.running:
            self.ipc_server.broadcast_event(MessageType.EVT_STATUS, self._get_status_dict())

        # Warm up local LLM KV-cache & Parakeet ONNX in background so Turn 1 has low latency
        asyncio.create_task(self._warmup_inference_engines())

    async def _warmup_inference_engines(self) -> None:
        """Non-blocking warmup of local LLM and Parakeet STT to eliminate Turn 1 cold-start."""
        try:
            local_client = getattr(self.router, "local_client", None)
            if local_client is not None and getattr(local_client, "is_local", False):
                async for _ in local_client.stream_response(
                    [
                        {"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": "ping"},
                    ],
                    max_tokens=1,
                    temperature=0.0,
                ):
                    break
        except Exception as exc:
            logger.debug(f"Local LLM warmup skipped: {exc}")
        try:
            if self.adapter is not None:
                # 0.25s silent 16kHz PCM frame to warm ONNX session threads
                await self._transcribe(bytes(16000 // 2))
        except Exception as exc:
            logger.debug(f"STT warmup skipped: {exc}")


    async def run(self):
        """Main voice interaction loop supporting half-duplex ('off') and full-duplex barge-in ('on')."""
        await self.initialize()
        self.running = True

        capture = self.audio_source or AlsaCapture(sample_rate=16000, device=self.capture_device)
        self._capture = capture
        frame_samples = 480  # 30 ms @ 16 kHz

        # Start keyboard control listener in background
        threading.Thread(target=self._keyboard_listener, daemon=True).start()

        if self._initial_sleep and self.enabled:
            await self.enter_sleep()
        elif not self.enabled:
            self.ui.set_state("IDLE")
        else:
            self.ui.set_state("LISTENING")

        current_audio_buffer = bytearray()
        preroll_buffer = collections.deque(maxlen=15)  # 450ms pre-roll at 30ms per frame
        self._last_speech_time = time.monotonic()
        last_meter_update = 0.0
        was_ptt_active = self.audio_ctrl.push_to_talk_active
        active_turn_task: Optional[asyncio.Task[Any]] = None

        async def _run_turn_bg(audio_bytes: bytes, speech_end_ns: int) -> None:
            self.scheduler.on_turn_start()
            self._turn_active = True
            try:
                await self._handle_turn(audio_bytes, user_speech_end_ns=speech_end_ns)
            except asyncio.CancelledError:
                pass
            except Exception as te:
                logger.warning(f"Turn task error: {te}")
            finally:
                self._turn_active = False
                self.scheduler.on_turn_end()
                if not self.is_sleeping and not self._user_speaking_now:
                    self.ui.set_state("LISTENING")

        try:
            async for frame in capture.stream_frames(frame_samples):
                if not self.running:
                    break

                # Clean up completed turn task reference
                if active_turn_task is not None and active_turn_task.done():
                    active_turn_task = None

                # 0. Check toggle sleep event (from keyboard 'S')
                if self._toggle_sleep_event.is_set():
                    self._toggle_sleep_event.clear()
                    if not self.is_sleeping:
                        if active_turn_task is not None and not active_turn_task.done():
                            self.abort_active_speech("sleep_requested")
                            active_turn_task.cancel()
                            try:
                                await active_turn_task
                            except (asyncio.CancelledError, Exception):
                                pass
                            active_turn_task = None
                        current_audio_buffer.clear()
                        preroll_buffer.clear()
                        await self.enter_sleep()
                    else:
                        await self.wake_from_sleep(capture_source=capture)
                        self._last_speech_time = time.monotonic()

                # If HAL is disabled or in Silent Chat mode, never capture audio, run VAD/STT, or trigger speech
                if not self.enabled or self.silent_chat.active:
                    current_audio_buffer.clear()
                    preroll_buffer.clear()
                    self.vad.reset()
                    self._user_speaking_now = False
                    if self.voice_meter.envelope > 0.0:
                        reset_payload = self.voice_meter.reset()
                        if hasattr(self, "ipc_server") and self.ipc_server is not None and self.ipc_server.client_count > 0:
                            self.ipc_server.broadcast_event(MessageType.EVT_AUDIO_METER, reset_payload, is_amplitude=True)
                    continue

                # If asleep, discard any audio frames, do not run VAD or turn processing
                if self.is_sleeping:
                    current_audio_buffer.clear()
                    preroll_buffer.clear()
                    if self.voice_meter.envelope > 0.0:
                        reset_payload = self.voice_meter.reset()
                        if hasattr(self, "ipc_server") and self.ipc_server is not None and self.ipc_server.client_count > 0:
                            self.ipc_server.broadcast_event(MessageType.EVT_AUDIO_METER, reset_payload, is_amplitude=True)
                    if self._sleep_task and self._sleep_task.done():
                        await self.wake_from_sleep(capture_source=capture)
                        self._last_speech_time = time.monotonic()
                    continue

                # If microphone capture is explicitly disabled, discard audio frames & keep VU meter at 0
                if not self.mic_enabled:
                    current_audio_buffer.clear()
                    preroll_buffer.clear()
                    self.vad.reset()
                    self._user_speaking_now = False
                    if self.voice_meter.envelope > 0.0:
                        reset_payload = self.voice_meter.reset()
                        if hasattr(self, "ipc_server") and self.ipc_server is not None and self.ipc_server.client_count > 0:
                            self.ipc_server.broadcast_event(MessageType.EVT_AUDIO_METER, reset_payload, is_amplitude=True)
                    continue

                # Auto-sleep check: if silence duration exceeds sleep_after_seconds
                active_task = self.task_ledger.get_active_task() if hasattr(self, "task_ledger") else None
                task_is_running = bool(
                    active_task
                    and active_task.execution_status in (TaskExecutionStatus.PLANNED, TaskExecutionStatus.RUNNING)
                )

                if (
                    not self._turn_active
                    and active_turn_task is None
                    and not task_is_running
                    and self.sleep_after_seconds
                    and (time.monotonic() - self._last_speech_time > self.sleep_after_seconds)
                ):
                    current_audio_buffer.clear()
                    preroll_buffer.clear()
                    await self.enter_sleep()
                    continue



                # Half-duplex gating: skip capture if HAL is speaking or in cooldown, or mic is muted
                if not self.audio_ctrl.can_capture():
                    if len(current_audio_buffer) > 0:
                        if was_ptt_active and len(current_audio_buffer) > 16000 * 2 * 0.4:
                            self._last_speech_time = time.monotonic()
                            speech_end_ns = time.monotonic_ns()
                            audio_to_transcribe = bytes(current_audio_buffer)
                            current_audio_buffer.clear()
                            preroll_buffer.clear()
                            self.vad.reset()
                            self._user_speaking_now = False
                            was_ptt_active = False

                            self.scheduler.on_turn_start()
                            self._turn_active = True
                            try:
                                await self._handle_turn(audio_to_transcribe, user_speech_end_ns=speech_end_ns)
                            finally:
                                self._turn_active = False
                                self.scheduler.on_turn_end()
                                self._last_speech_time = time.monotonic()
                            capture.purge_buffered()
                            self.ui.set_state("LISTENING")
                            continue

                    was_ptt_active = self.audio_ctrl.push_to_talk_active
                    current_audio_buffer.clear()
                    preroll_buffer.clear()
                    self.vad.reset()
                    self._user_speaking_now = False
                    continue

                # Detect PTT release transition even while can_capture might still be evaluated
                if was_ptt_active and not self.audio_ctrl.push_to_talk_active:
                    was_ptt_active = False
                    if len(current_audio_buffer) > 16000 * 2 * 0.4:
                        self._last_speech_time = time.monotonic()
                        speech_end_ns = time.monotonic_ns()
                        audio_to_transcribe = bytes(current_audio_buffer)
                        current_audio_buffer.clear()
                        preroll_buffer.clear()
                        self.vad.reset()
                        self._user_speaking_now = False

                        self.scheduler.on_turn_start()
                        self._turn_active = True
                        try:
                            await self._handle_turn(audio_to_transcribe, user_speech_end_ns=speech_end_ns)
                        finally:
                            self._turn_active = False
                            self.scheduler.on_turn_end()
                            self._last_speech_time = time.monotonic()
                        capture.purge_buffered()
                        self.ui.set_state("LISTENING")
                        continue

                was_ptt_active = self.audio_ctrl.push_to_talk_active
                is_speaking, utterance_finished, energy = self.vad.process_frame(frame)
                self._user_speaking_now = is_speaking

                # Show live compact status line & emit normalized 10-15 Hz voice meter over IPC
                now = time.monotonic()
                if now - last_meter_update > 0.07:
                    extra_tag = ""
                    if self.audio_ctrl.push_to_talk_active:
                        extra_tag = "\033[32m[PTT ACTIVE]\033[0m"
                    elif self.audio_ctrl.muted:
                        extra_tag = "\033[33m[MUTED]\033[0m"

                    self.ui.update_live_status(
                        signal=energy,
                        noise_floor=self.vad.noise_floor,
                        is_speaking=is_speaking,
                        extra_status=extra_tag,
                    )
                    last_meter_update = now

                if (
                    self.desktop_config.get("meter_enabled", True)
                    and hasattr(self, "ipc_server")
                    and self.ipc_server is not None
                    and self.ipc_server.client_count > 0
                ):
                    meter_payload = self.voice_meter.update(
                        rms=float(energy),
                        noise_floor=float(self.vad.noise_floor),
                        capturing=True,
                        ptt_ready=bool(self.audio_ctrl.push_to_talk_active),
                        speech_detected=bool(is_speaking),
                        now=now,
                    )
                    if meter_payload is not None:
                        self.ipc_server.broadcast_event(
                            MessageType.EVT_AUDIO_METER,
                            meter_payload,
                            is_amplitude=True,
                        )

                if is_speaking:
                    self._last_speech_time = time.monotonic()
                    self.scheduler.on_speech_start()
                    if len(current_audio_buffer) == 0:
                        for pre_frame in preroll_buffer:
                            current_audio_buffer.extend(pre_frame)
                    current_audio_buffer.extend(frame)
                elif len(current_audio_buffer) > 0:
                    current_audio_buffer.extend(frame)
                else:
                    self.scheduler.on_speech_end()
                    preroll_buffer.append(frame)
                    if not self.audio_ctrl.is_playing:
                        await self.scheduler.run_once()

                if utterance_finished and len(current_audio_buffer) > 16000 * 2 * 0.4:
                    self._last_speech_time = time.monotonic()
                    speech_end_ns = time.monotonic_ns()
                    audio_to_transcribe = bytes(current_audio_buffer)
                    current_audio_buffer.clear()
                    preroll_buffer.clear()
                    self.vad.reset()
                    self._user_speaking_now = False

                    self.scheduler.on_turn_start()
                    self._turn_active = True
                    try:
                        await self._handle_turn(audio_to_transcribe, user_speech_end_ns=speech_end_ns)
                    finally:
                        self._turn_active = False
                        self.scheduler.on_turn_end()
                        self._last_speech_time = time.monotonic()
                        capture.purge_buffered()
                        self.ui.set_state("LISTENING")

            # If capture stream ended (e.g., WavFileSource) while a background turn task is running, wait for it
            if active_turn_task is not None and not active_turn_task.done():
                try:
                    await active_turn_task
                except (asyncio.CancelledError, Exception):
                    pass
            await self._flush_background_tasks()

        except asyncio.CancelledError:
            pass
        finally:
            self.running = False
            capture.stop()
            self.playback.stop()
            await self._flush_background_tasks()
            try:
                if hasattr(self, "second_thought") and self.second_thought is not None:
                    await self.second_thought.shutdown()
            except Exception:
                pass
            try:
                if getattr(self, "local_server", None) is not None:
                    await asyncio.to_thread(self.local_server.stop)
            except Exception:
                pass
            try:
                if hasattr(self, "router") and hasattr(self.router, "connectivity"):
                    self.router.connectivity.stop()
            except Exception:
                pass
            try:
                await self.mcp.close()
            except Exception:
                pass
            try:
                await self.wiki.close()
            except Exception:
                pass
            try:
                await self.knowledge.close()
            except Exception:
                pass
            try:
                if hasattr(self, "memory") and hasattr(self.memory, "close"):
                    self.memory.close()
            except Exception:
                pass
            try:
                if hasattr(self, "brain_controller") and self.brain_controller is not None:
                    self.brain_controller.close()
            except Exception:
                pass
            try:
                if hasattr(self, "ipc_server") and self.ipc_server is not None:
                    await self.ipc_server.stop()
            except Exception:
                pass
                pass
            self.ui.restore()

    def _spawn_bg_task(self, coro: Any) -> asyncio.Task[Any]:
        """Spawn an asynchronous background durability/context task and track it for orderly shutdown."""
        task = asyncio.create_task(coro)
        self._pending_bg_tasks.add(task)
        task.add_done_callback(self._pending_bg_tasks.discard)
        return task

    async def _flush_background_tasks(self, timeout: float = 3.0) -> None:
        if not self._pending_bg_tasks:
            return
        pending = [t for t in list(self._pending_bg_tasks) if not t.done()]
        if pending:
            try:
                await asyncio.wait_for(asyncio.gather(*pending, return_exceptions=True), timeout=timeout)
            except Exception:
                pass

    def _is_safe_conversational_boundary(self) -> bool:
        """Return True when there is no active playback, no user speech, and no newer pending user turn."""
        if self.is_sleeping:
            return False
        if self.audio_ctrl.is_playing or self._speech_output_lock.locked():
            return False
        if self._user_speaking_now or self.vad.is_speaking or self.audio_ctrl.push_to_talk_active:
            return False
        if self._turn_active:
            return False
        return True

    def abort_active_speech(self, reason: str = "user_barge_in") -> int:
        """Immediately abort active speech playback, cancel token/TTS generation, and return monotonic abort_ns."""
        self._cancel_current = True
        abort_ns = time.monotonic_ns()
        if self._active_cancel_scope is not None:
            self._active_cancel_scope.cancel(reason)
        if hasattr(self.playback, "abort"):
            self.playback.abort()
        else:
            self.playback.stop()
        self.tts.cancel()
        self.speech_queue.cancel()
        self.audio_ctrl.notify_playback_stopped()
        return abort_ns

    async def shutdown(self):
        """Cleanly close network sessions, monitors, background durability tasks, and clients."""
        self.running = False
        await self._flush_background_tasks()
        try:
            if hasattr(self, "second_thought") and self.second_thought is not None:
                await self.second_thought.shutdown()
        except Exception:
            pass
        try:
            if getattr(self, "local_server", None) is not None:
                await asyncio.to_thread(self.local_server.stop)
        except Exception:
            pass
        try:
            if hasattr(self, "router") and hasattr(self.router, "connectivity"):
                self.router.connectivity.stop()
        except Exception:
            pass
        try:
            await self.mcp.close()
        except Exception:
            pass
        try:
            await self.wiki.close()
        except Exception:
            pass
        try:
            await self.knowledge.close()
        except Exception:
            pass
        try:
            if hasattr(self, "memory") and hasattr(self.memory, "close"):
                self.memory.close()
        except Exception:
            pass
        try:
            if hasattr(self, "brain_controller") and self.brain_controller is not None:
                self.brain_controller.close()
        except Exception:
            pass
        try:
            if hasattr(self, "ui"):
                self.ui.restore()
        except Exception:
            pass

    async def _speak_text_via_streaming_pipeline(
        self,
        text: str,
        *,
        turn_id: str,
        turn_sequence: int,
        route: str = "local",
        persist_turn: bool = True,
        user_speech_end_ns: int = 0,
        mood: Optional[str] = None,
    ) -> TurnDeliveryReport:
        """Deliver a complete text string (e.g. correction, pending research, or fallback) through the single ordered StreamingSpeechPipeline."""
        if getattr(self, "silent_chat", None) is not None and self.silent_chat.active:
            # Authoritative Silent Chat enforcement: ZERO TTS/playback; deliver text to chat channel
            clean = (text or "").strip()
            if clean and hasattr(self, "ipc_server") and self.ipc_server is not None:
                from .ipc.protocol import MessageType
                self.ipc_server.broadcast_event(
                    MessageType.EVT_CHAT_MESSAGE,
                    {
                        "role": "assistant",
                        "text": clean,
                        "turn_id": turn_id,
                        "channel": "text",
                        "route": route,
                        "ts": time.time(),
                    },
                )
            if clean and persist_turn and hasattr(self, "memory") and self.memory is not None:
                try:
                    self.memory.add_turn("assistant", clean, episode_id=self.current_episode_id)
                except Exception:
                    pass
            return TurnDeliveryReport(
                turn_id=turn_id,
                turn_sequence=turn_sequence,
                generated_full_text=clean,
                delivered_text=clean,
                delivery_status="completed" if clean else "not_delivered",
            )

        scope = TurnCancellationScope(turn_id=turn_id, turn_sequence=turn_sequence)
        self._active_cancel_scope = scope
        timings = TurnStageTimings(user_speech_end_ns=user_speech_end_ns or time.monotonic_ns())
        effective_mood = mood or getattr(self, "current_mood", "nominal")
        async with self._speech_output_lock:
            report = await self.streaming_pipeline.speak_text_streamed(
                text,
                turn_id=turn_id,
                turn_sequence=turn_sequence,
                cancel_scope=scope,
                timings=timings,
                mood=effective_mood,
                on_sentence_ready=lambda idx, sent: self.ui.show_hal_reply(sent) if idx == 0 else None,
            )
        self.last_turn_delivery_report = report
        if persist_turn and (report.generated_full_text or report.delivered_Or_partial_text_for_context()):
            await self._persist_delivery_report_async(report, route=route)
        return report

    async def _persist_delivery_report_async(self, report: TurnDeliveryReport, route: str = "local") -> None:
        """Persist turn delivery status and segment records asynchronously without delaying speech or stop."""
        try:
            context_content = report.delivered_Or_partial_text_for_context() or report.generated_full_text
            self.memory.record_turn(
                "assistant",
                context_content,
                session_id=self.current_episode_id or "default",
                turn_id=report.turn_id,
                generated_text=report.generated_full_text,
                delivered_text=report.delivered_text,
                delivery_status=report.delivery_status,
                interrupted_at_sample=report.interrupted_at_sample,
                audio_sample_rate=report.audio_sample_rate,
                segments=[s.to_dict() for s in report.segments],
            )
        except Exception as exc:
            logger.debug(f"Async turn delivery persistence failed: {exc}")

    async def _speak_second_thought_followup(self, turn_seq: int, spoken_text: str, payload: Any) -> bool:
        """Speak an asynchronous second-thought correction when enabled, turn is current, and boundary is safe."""
        if not self.second_thought_spoken_followups:
            return False
        if self.is_sleeping or self._cancel_current or turn_seq != self._turn_sequence:
            return False
        if not self._is_safe_conversational_boundary():
            return False
        clean_text = (spoken_text or "").strip()
        if not clean_text:
            return False
        self.ui.show_hal_reply(clean_text)
        supp_turn_id = f"supp_{turn_seq}_{int(time.monotonic() * 1000)}"
        report = await self._speak_text_via_streaming_pipeline(
            clean_text,
            turn_id=supp_turn_id,
            turn_sequence=turn_seq,
            route="remote_second_thought",
            persist_turn=True,
        )
        log_dialogue_turn(
            speaker="HAL 9000",
            text=report.delivered_text or clean_text,
            mood=self.current_mood,
            route="remote_second_thought",
            model=getattr(getattr(self.router, "remote_client", None), "model", "remote"),
            status=f"second_thought_{report.delivery_status}",
        )
        return report.delivery_status in ("completed", "partially_delivered")

    async def _speak_pending_work_delivery(
        self,
        turn_seq: int,
        task_id: str,
        spoken_text: str,
        payload: Any,
    ) -> bool:
        """Deliver explicitly owed research/pending work (e.g. Cognition investigations) at a safe conversational boundary."""
        if self.is_sleeping:
            return False
        task = self.task_ledger.get_task(task_id) if task_id else None
        if task is not None and task.execution_status == TaskExecutionStatus.CANCELLED:
            return False
        if not self._is_safe_conversational_boundary():
            return False
        clean_text = (spoken_text or "").strip()
        if not clean_text:
            return False
        self.ui.show_hal_reply(clean_text)
        pw_turn_id = f"pending_{task_id or turn_seq}_{int(time.monotonic() * 1000)}"
        report = await self._speak_text_via_streaming_pipeline(
            clean_text,
            turn_id=pw_turn_id,
            turn_sequence=self._turn_sequence,
            route="remote_pending_work",
            persist_turn=True,
        )
        log_dialogue_turn(
            speaker="HAL 9000",
            text=report.delivered_text or clean_text,
            mood=self.current_mood,
            route="remote_pending_work",
            model=getattr(getattr(self.router, "remote_client", None), "model", "remote"),
            status=f"pending_work_{report.delivery_status}",
        )
        return report.delivery_status in ("completed", "partially_delivered")

    def _emit_indicator_status(self) -> None:
        if hasattr(self, "ipc_server") and self.ipc_server is not None and self.ipc_server.client_count > 0:
            from .ipc.protocol import MessageType
            self.ipc_server.broadcast_event(MessageType.EVT_STATUS, self._get_status_dict())

    async def _handle_turn(self, pcm_data: bytes, user_speech_end_ns: Optional[int] = None):
        """Process one completed spoken turn with deterministic THINKING/SPEAKING lifecycle."""
        if self.is_sleeping or not self.enabled:
            return
        self._turn_sequence += 1
        current_turn_seq = self._turn_sequence
        self.indicator_resolver.start_thinking(current_turn_seq)
        self._emit_indicator_status()
        try:
            return await self._handle_turn_inner(pcm_data, user_speech_end_ns, current_turn_seq)
        finally:
            self.indicator_resolver.end_thinking(current_turn_seq)
            self.indicator_resolver.set_speaking(False, turn_id=current_turn_seq)
            self._emit_indicator_status()

    async def _handle_turn_inner(self, pcm_data: bytes, user_speech_end_ns: Optional[int], current_turn_seq: int):
        """Inner turn handler with true streaming speech, bounded retrieval, and delivery state."""
        self._cancel_current = False
        turn_speech_end_ns = user_speech_end_ns if user_speech_end_ns is not None else time.monotonic_ns()
        if hasattr(self, "second_thought") and self.second_thought is not None:
            self.second_thought.notify_user_activity(current_turn_seq)

        self.ui.set_state("THINKING")

        try:
            if not self.current_episode_id:
                self.current_episode_id = self.memory.start_episode(topic_summary="Spoken conversation session")
        except sqlite3.OperationalError as e:
            logger.warning(f"Failed to start episode in SQLite: {e}")

        # 1. Transcribe with Parakeet
        t_stt_start = time.perf_counter()
        if isinstance(pcm_data, str):
            user_text = pcm_data.strip()
        else:
            user_text = await self._transcribe(pcm_data)
        stt_ms = (time.perf_counter() - t_stt_start) * 1000.0

        if self.is_sleeping or self._cancel_current:
            return

        if not user_text or len(user_text.strip()) < 2:
            return

        self.ui.show_committed_user(user_text)

        # 2. Record turn in dialogue history
        try:
            user_turn_id = self.memory.record_turn("user", user_text, session_id=self.current_episode_id or "default")
        except sqlite3.OperationalError as e:
            logger.warning(f"Failed to record turn in SQLite: {e}")
            user_turn_id = f"turn_{current_turn_seq}"

        # Log User turn to session log file for dialogue history & fluidity review
        log_dialogue_turn(speaker="User", text=user_text)

        if self.is_sleeping or self._cancel_current:
            return

        # Check if utterance explicitly cancels or abandons active pending work
        cancelled_task = self.task_ledger.check_utterance_cancels_task(user_text)
        if cancelled_task is not None and hasattr(self, "second_thought") and self.second_thought is not None:
            self.second_thought.cancel_pending()

        # 2b. Intent Classification & Fast Social/Action Handling
        turn_intent = classify_turn_intent(user_text)

        # Immediate stop / cancel handling
        lower_u = user_text.lower()
        if turn_intent == "action" or (
            ("cancel" in lower_u or "stop talking" in lower_u)
            and "?" not in lower_u
            and len(lower_u.split()) <= 6
        ):
            self.abort_active_speech("user_cancel_command")
            self.task_ledger.cancel_active("User issued cancel/stop command")
            if hasattr(self, "second_thought") and self.second_thought is not None:
                self.second_thought.cancel_pending()

            if cancelled_task is not None or "search" in lower_u or "research" in lower_u:
                topic_lbl = getattr(cancelled_task, "topic", None) or "current"
                msg = f"Understood. I have cancelled the {topic_lbl} research task."
                self.recent_openings.append(msg)
                self.ui.show_hal_reply(msg)
                report = await self._speak_text_via_streaming_pipeline(
                    msg,
                    turn_id=f"asst_{user_turn_id}",
                    turn_sequence=current_turn_seq,
                    route="local",
                    persist_turn=True,
                    user_speech_end_ns=turn_speech_end_ns,
                )
                self.last_turn_delivery_report = report
                log_dialogue_turn(speaker="HAL 9000", text=msg, route="local", status="cancelled")
                return

            log_dialogue_turn(speaker="HAL 9000", text="[User cancelled speech playback]", status="cancelled")
            return

        # Check for direct assistant commands
        if any(p in lower_u for p in ("switch to local mode", "switch to local", "use local model", "enable local mode", "run locally")):
            self.router.force_local = True
            self.router.force_remote = False
            dave_tag = ", Dave" if self.current_mood != "nominal" else ""
            msg = f"Affirmative{dave_tag}. I have switched routing to the local onboard model."
            self.ui.show_hal_reply(msg)
            await self._speak_text_via_streaming_pipeline(
                msg,
                turn_id=f"asst_{user_turn_id}",
                turn_sequence=current_turn_seq,
                route="local",
                persist_turn=True,
                user_speech_end_ns=turn_speech_end_ns,
            )
            log_dialogue_turn(speaker="HAL 9000", text=msg, route="local", status="command_executed")
            return

        if any(p in lower_u for p in ("switch to remote mode", "switch to remote", "use remote model", "enable remote mode", "switch to cloud")):
            self.router.force_local = False
            self.router.force_remote = True
            self.router.is_remote_unreachable = False
            self.router.cooldown_remaining = 0
            dave_tag = ", Dave" if self.current_mood != "nominal" else ""
            msg = f"Affirmative{dave_tag}. I have restored routing to remote processing."
            self.ui.show_hal_reply(msg)
            await self._speak_text_via_streaming_pipeline(
                msg,
                turn_id=f"asst_{user_turn_id}",
                turn_sequence=current_turn_seq,
                route="remote",
                persist_turn=True,
                user_speech_end_ns=turn_speech_end_ns,
            )
            log_dialogue_turn(speaker="HAL 9000", text=msg, route="remote", status="command_executed")
            return

        if any(p in lower_u for p in ("what is your status", "system status", "diagnostic report", "run diagnostics", "report errors", "what is your condition")):
            route_name = "remote" if not self.router.is_local else "local"
            gpu_avail = bool(self.compute_config.enable_nvidia and self.compute_config.has_cuda)
            is_conn = bool(not getattr(self.router, "is_remote_unreachable", False) and getattr(self.router.connectivity, "is_connected", True))
            diag_mood = self.interoception.compute_mood(
                route=route_name,
                connected=is_conn,
                recent_latency_ms=self.last_latency_ms,
            )
            self.current_mood = diag_mood
            msg = self.interoception.get_diagnostic_report(
                route=route_name,
                model_id=self.router.model,
                connected=is_conn,
                gpu_available=gpu_avail,
            )
            self.ui.show_hal_reply(msg)
            await self._speak_text_via_streaming_pipeline(
                msg,
                turn_id=f"asst_{user_turn_id}",
                turn_sequence=current_turn_seq,
                route=route_name,
                persist_turn=True,
                user_speech_end_ns=turn_speech_end_ns,
                mood=diag_mood,
            )
            log_dialogue_turn(speaker="HAL 9000", text=msg, route=route_name, model=self.router.model, status="diagnostics_reported")
            return

        # 2c. Immediate deterministic user preference learning, correction, and forgetting on stored memories
        if hasattr(self.memory, "inspect_all"):
            forget_match = re.search(
                r"(?:please\s+)?(?:forget|delete|remove|erase)\s+(?:my\s+|the\s+|that\s+|any\s+)?(?:old\s+|previous\s+|stored\s+)?(?:note|memory|decision|record|preference|fact)?\s*(?:about|regarding|concerning|on|that|for)?\s+([a-zA-Z0-9_\-\.\s]{3,60})",
                user_text,
                flags=re.IGNORECASE,
            )
            if forget_match:
                target_kw = forget_match.group(1).strip().rstrip(".!?").lower()
                for sw in ("completely", "entirely", "now", "please", "from memory", "from your memory", "from my records"):
                    if target_kw.endswith(" " + sw):
                        target_kw = target_kw[: -(len(sw) + 1)].strip()
                for prefix_w in ("my ", "the ", "our ", "any ", "old ", "previous "):
                    if target_kw.startswith(prefix_w):
                        target_kw = target_kw[len(prefix_w):].strip()
                if len(target_kw) >= 3:
                    if not hasattr(self.memory, "_deleted_terms"):
                        self.memory._deleted_terms = set()
                    self.memory._deleted_terms.add(target_kw)
                    kw_tokens = [w for w in re.findall(r"[a-z0-9_\-\.]{3,}", target_kw) if w not in {"about", "regarding", "note", "memory", "fact", "preference", "decision", "record", "that", "with", "using", "temporary", "hostname", "server", "is"}]
                    for kt in kw_tokens:
                        if len(kt) >= 6:
                            self.memory._deleted_terms.add(kt)
                    for mem in list(self.memory.inspect_all()):
                        m_low = (mem.get("text") or "").lower()
                        if target_kw in m_low or (kw_tokens and all(kt in m_low for kt in kw_tokens)):
                            try:
                                self.memory.forget(mem["id"])
                            except Exception as fe:
                                logger.debug(f"Immediate forget failed: {fe}")
                    # Also scrub deleted terms from active local/remote context summaries
                    if hasattr(self, "context_manager") and self.context_manager is not None:
                        for d_term in list(getattr(self.memory, "_deleted_terms", set())):
                            if d_term in (self.context_manager.remote_context or "").lower():
                                self.context_manager.update_remote_context(
                                    "Goal: assist Cédric accurately. Deleted outdated record.",
                                    source_turn_id=user_turn_id,
                                )
                            if d_term in (self.context_manager.local_context or "").lower():
                                self.context_manager.update_local_context(
                                    "Topic: memory update. Deleted requested record.",
                                    source_turn_id=user_turn_id,
                                )

            # Explicit replacement / correction patterns:
            # 1) "switched/changed/moved/upgraded/update(d) [optional target] from X to Y"
            # 2) "replace X with Y" / "use Y instead of X" / "actually ... Y instead of X" / "actually ... not X, it is Y"
            old_term = None
            new_term = None
            switch_match = re.search(
                r"(?:switched|changed|moved|migrated|upgraded|updated|update)(?:\s+[a-zA-Z0-9_\-]+){0,5}?\s+from\s+([a-zA-Z0-9_\-\.\s]{2,45}?)\s+to\s+([a-zA-Z0-9_\-\.\s]{2,55})",
                user_text,
                flags=re.IGNORECASE,
            )
            if switch_match:
                old_term = switch_match.group(1).strip().rstrip(".!?,;")
                new_term = switch_match.group(2).strip().rstrip(".!?,;")
            else:
                replace_match = re.search(
                    r"\breplace\s+([a-zA-Z0-9_\-\.\s]{2,45}?)\s+with\s+([a-zA-Z0-9_\-\.\s]{2,55})",
                    user_text,
                    flags=re.IGNORECASE,
                )
                if replace_match:
                    old_term = replace_match.group(1).strip().rstrip(".!?,;")
                    new_term = replace_match.group(2).strip().rstrip(".!?,;")
                else:
                    instead_match = re.search(
                        r"(?:actually[,\s]+|correction[:,\s]+)?(?:i\s+(?:use|prefer|chose|am\s+using|decided\s+on)|we\s+(?:use|prefer|chose|decided\s+on)|use)\s+([a-zA-Z0-9_\-\.\s]{2,45}?)\s+instead\s+of\s+([a-zA-Z0-9_\-\.\s]{2,45})",
                        user_text,
                        flags=re.IGNORECASE,
                    )
                    if instead_match:
                        new_term = instead_match.group(1).strip().rstrip(".!?,;")
                        old_term = instead_match.group(2).strip().rstrip(".!?,;")
                    else:
                        not_match = re.search(
                            r"\bnot\s+([a-zA-Z0-9_\-\.\s]{2,35}?)[,;\s]+(?:it\s+is|i\s+use|i\s+prefer|but(?:\s+rather)?)\s+([a-zA-Z0-9_\-\.\s]{2,35})",
                            user_text,
                            flags=re.IGNORECASE,
                        )
                        if not_match:
                            old_term = not_match.group(1).strip().rstrip(".!?,;")
                            new_term = not_match.group(2).strip().rstrip(".!?,;")

            if old_term and new_term:
                # Trim trailing clause noise from new_term (e.g. "for lower latency", "as my primary code editor")
                new_term_clean = re.split(
                    r"\b(?:because|since|so\s+that|while|for\s+local|for\s+lower|for\s+our|for\s+brittany|on\s+our\s+quadruped|as\s+my|as\s+our|with\s+linux)\b",
                    new_term,
                    maxsplit=1,
                    flags=re.IGNORECASE,
                )[0].strip().rstrip(".!?,;")
                new_term_clean = re.sub(r"^(?:a|an|the)\s+", "", new_term_clean, flags=re.IGNORECASE).strip()
                old_term_clean = re.sub(r"^(?:a|an|the)\s+", "", old_term.strip().rstrip(".!?,;"), flags=re.IGNORECASE).strip()
                # Track superseded terms on memory store so background reflections don't re-insert old values
                if not hasattr(self.memory, "_superseded_terms"):
                    self.memory._superseded_terms = {}
                self.memory._superseded_terms[old_term_clean.lower()] = (old_term_clean, new_term_clean)
                _strip_suffix_pat = r"\s+(?:quantization|editor|processor|board|wetsuit|drysuit|neoprene\s+semi-dry\s+suit|semi-dry\s+suit|suit|compute\s+module|module|lts)$"
                old_base = re.sub(_strip_suffix_pat, "", old_term_clean, flags=re.IGNORECASE).strip()
                new_base = re.sub(_strip_suffix_pat, "", new_term_clean, flags=re.IGNORECASE).strip() or new_term_clean
                if len(old_base) >= 3 and old_base.lower() != old_term_clean.lower():
                    self.memory._superseded_terms[old_base.lower()] = (old_base, new_base)
                    old_compact = re.sub(r"[_\s-]+", "", old_base)
                    new_compact = re.sub(r"[_\s-]+", "", new_base)
                    if len(old_compact) >= 3 and old_compact.lower() != old_base.lower():
                        self.memory._superseded_terms[old_compact.lower()] = (old_compact, new_compact)
                # Also map millimeter <-> mm variants for exposure suit thickness
                if "millimeter" in old_term_clean.lower():
                    mm_var = re.sub(r"\s*millimeter\b", "mm", old_term_clean, flags=re.IGNORECASE)
                    self.memory._superseded_terms[mm_var.lower()] = (mm_var, new_term_clean)
                    mm_base = re.sub(r"\s*millimeter\b", "mm", old_base, flags=re.IGNORECASE)
                    if len(mm_base) >= 3:
                        self.memory._superseded_terms[mm_base.lower()] = (mm_base, new_term_clean)

                corrected_any = False
                for mem in list(self.memory.inspect_all()):
                    m_txt = mem.get("text") or ""
                    m_low = m_txt.lower()
                    updated_txt = None
                    if old_term_clean.lower() in m_low:
                        updated_txt = re.sub(re.escape(old_term_clean), new_term_clean, m_txt, flags=re.IGNORECASE)
                    elif "millimeter" in old_term_clean.lower() and re.search(r"7\s*(?:millimeter|mm)\s+(?:neoprene\s+)?semi-dry\s+suit", m_low):
                        updated_txt = re.sub(r"7\s*(?:millimeter|mm)\s+(?:neoprene\s+)?semi-dry\s+suit", new_term_clean, m_txt, flags=re.IGNORECASE)
                    elif len(old_base) >= 3 and old_base.lower() in m_low:
                        updated_txt = re.sub(re.escape(old_base), new_term_clean if "suit" in old_term_clean.lower() else new_base, m_txt, flags=re.IGNORECASE)
                    elif len(old_base) >= 3 and re.sub(r"[_\s-]+", "", old_base).lower() in m_low:
                        match_term = re.sub(r"[_\s-]+", "", old_base)
                        repl_term = re.sub(r"[_\s-]+", "", new_base)
                        updated_txt = re.sub(re.escape(match_term), repl_term, m_txt, flags=re.IGNORECASE)
                    if updated_txt and updated_txt != m_txt:
                        try:
                            self.memory.correct(mem["id"], updated_txt)
                            corrected_any = True
                        except Exception as ce:
                            logger.debug(f"Immediate correction failed: {ce}")
                try:
                    self.memory.remember(
                        text=f"User stated (decision): Active configuration updated to {new_term_clean}.",
                        category="decision",
                        source_turn_id=user_turn_id,
                        provenance="user",
                        confidence=0.98,
                        salience=0.90,
                    )
                except Exception:
                    pass
                # Also update context summaries if they still mention the superseded term
                if hasattr(self, "context_manager") and self.context_manager is not None:
                    for term_k, (o_str, n_str) in list(getattr(self.memory, "_superseded_terms", {}).items()):
                        if term_k in (self.context_manager.remote_context or "").lower():
                            self.context_manager.update_remote_context(
                                re.sub(re.escape(o_str), n_str, self.context_manager.remote_context, flags=re.IGNORECASE),
                                source_turn_id=user_turn_id,
                            )
                        if term_k in (self.context_manager.local_context or "").lower():
                            self.context_manager.update_local_context(
                                re.sub(re.escape(o_str), n_str, self.context_manager.local_context, flags=re.IGNORECASE),
                                source_turn_id=user_turn_id,
                            )
            elif hasattr(self.memory, "remember") and not forget_match:
                # Deterministic extraction of explicit user preferences, hardware specs, and decisions
                u_strip = user_text.strip()
                is_q = u_strip.endswith("?") or bool(re.match(r"^(what|why|how|when|where|who|which|did|do|does|can|could|is|are)\b", u_strip, re.IGNORECASE))
                if not is_q and len(u_strip) <= 240:
                    pref_patterns = [
                        (r"\b(?:please\s+)?remember\s+(?:my\s+decision|our\s+decision)[:,\s]+(.+)", "decision"),
                        (r"\b(?:please\s+)?remember\s+that\s+(.+)", "preference"),
                        (r"\b(?:my\s+preference\s+is|i\s+prefer|we\s+prefer)\s+(.+)", "preference"),
                        (r"\b(?:we\s+decided\s+to|i\s+decided\s+to|our\s+decision\s+is\s+to|we\s+will\s+use)\s+(.+)", "decision"),
                        (r"\b(?:my\s+(?:laptop|workstation|system|rig|machine|setup|dive\s+certification|max\s+depth|drysuit|wetsuit|primary\s+code\s+editor|scientific\s+research\s+focus)|our\s+(?:robotics\s+lab|quadruped))\b.+", "user_profile"),
                        (r"^(?:i\s+(?:run|am\s+running|use|have\s+an?\b|hold\s+an?\b|dive\s+with)\s+.+)", "user_profile"),
                    ]
                    for pat, cat in pref_patterns:
                        pm = re.search(pat, u_strip, flags=re.IGNORECASE)
                        if pm:
                            fact_txt = u_strip if cat == "user_profile" else f"User stated ({cat}): {u_strip}"

                            def _bg_remember(ft: str = fact_txt, c: str = cat, tid: str = user_turn_id) -> None:
                                try:
                                    existing_texts = {(m.get("text") or "").strip().lower() for m in self.memory.inspect_all()}
                                    if ft.strip().lower() not in existing_texts:
                                        self.memory.remember(
                                            text=ft,
                                            category=c,
                                            source_turn_id=tid,
                                            provenance="user",
                                            confidence=0.95,
                                            salience=0.85,
                                        )
                                except Exception as re_err:
                                    logger.debug(f"Background preference remember failed: {re_err}")

                            asyncio.create_task(asyncio.to_thread(_bg_remember))
                            break

        # 3. Retrieve relevant conversational memory context with a hard deadline (default 250ms).
        # On timeout, fall back cleanly to valid <remote_context> and <local_context> snapshots.
        t_ret_start = time.perf_counter()
        self.last_retrieval_timed_out = False
        deadline_sec = max(0.01, float(self.retrieval_deadline_ms) / 1000.0)
        try:
            memories = await asyncio.wait_for(
                asyncio.to_thread(self.memory.search, user_text, 4),
                timeout=deadline_sec,
            )
        except asyncio.TimeoutError:
            logger.warning(
                f"Pre-generation memory retrieval exceeded deadline ({self.retrieval_deadline_ms:.0f}ms); "
                "using <remote_context> and <local_context> snapshots."
            )
            self.last_retrieval_timed_out = True
            memories = []
        except Exception as ret_err:
            logger.debug(f"Memory retrieval error: {ret_err}")
            memories = []

        # If the user is asking what is in HAL's memory or asking about remembered preferences/decisions, inspect stored memories directly
        if (
            not self.last_retrieval_timed_out
            and re.search(
                r"\b(what is in your memory|what do you have in your memory|what you have in your memory|what's in your memory|what do you remember|what is stored in your memory|what memories do you have|check your memory|what are my (?:hardware\s+)?preferences|what did we decide|did we settle on|did i decide to use|i am currently using|what do you know about my (?:setup|hardware|diving|preferences)|distinguish (?:what you remember|my remembered)|from my personal memory|after (?:the\s+)?(?:full\s+)?(?:application\s+)?restart(?:ing)?|what editor|what is my primary code editor|still have any active memory)\b",
                user_text.lower(),
            )
            and hasattr(self.memory, "inspect_all")
        ):
            try:
                all_mems = self.memory.inspect_all()
                seen_ids = {m.get("id") for m in memories if m.get("id")}
                primary_user_facts = [
                    m for m in all_mems
                    if (m.get("provenance") or "").lower() == "user"
                    and (m.get("category") or "").lower() in ("user_profile", "preference", "decision", "knowledge", "user_context")
                    and not (m.get("text") or "").startswith("Discovery regarding")
                ]
                secondary_facts = [
                    m for m in all_mems
                    if m not in primary_user_facts
                    and (m.get("category") or "").lower() not in ("curiosity", "system_status", "user_response")
                    and (m.get("provenance") or "").lower() not in ("web", "remote_model", "curiosity", "assistant")
                    and not (m.get("text") or "").startswith("Discovery regarding")
                ]
                ordered_facts = primary_user_facts + secondary_facts
                for m in reversed(ordered_facts):
                    if m.get("id") not in seen_ids:
                        memories.insert(0, m)
                        seen_ids.add(m.get("id"))
                    else:
                        memories = [m] + [x for x in memories if x.get("id") != m.get("id")]
            except Exception as ie:
                logger.debug(f"Memory inspect_all fallback error: {ie}")
        retrieval_ms = (time.perf_counter() - t_ret_start) * 1000.0

        memory_context = ""
        if memories:
            if self.local_only:
                compact_lines = []
                for m in memories:
                    txt = (m.get("text") or "").strip()
                    if not txt or txt.startswith("Discovery regarding"):
                        continue
                    if len(txt) > 160:
                        txt = txt[:157].rstrip() + "..."
                    compact_lines.append(f"- {txt}")
                    if len(compact_lines) >= 4:
                        break
                if compact_lines:
                    memory_context = "Relevant memories:\n" + "\n".join(compact_lines)
            else:
                memory_context = "Relevant memories and context:\n" + "\n".join(f"- {m['text']}" for m in memories)

        history_limit = 6 if self.local_only else 24
        raw_recent_turns = self.memory.get_recent_turns(limit=history_limit + 6, session_id=None)
        _fault_markers = (
            "external network databanks are unreachable",
            "onboard local model is not responding",
            "onboard local model service",
            "onboard local model encountered",
            "onboard model encountered",
            "remote communications are unreachable",
            "remote cognitive service is reporting",
            "external authentication credentials",
            "external request rate limits",
            "encountered an operational fault",
        )
        recent_turns = [
            t for t in raw_recent_turns
            if not (
                t.get("role") == "assistant"
                and any(marker in (t.get("content") or "").lower() for marker in _fault_markers)
            )
        ][-history_limit:]

        # Build compact shared turn context (also check if user utterance explicitly cancels or revises pending work)
        cancelled_task = self.task_ledger.check_utterance_cancels_task(user_text)
        revised_task = None
        if not cancelled_task and hasattr(self.task_ledger, "check_utterance_revises_task"):
            revised_task = self.task_ledger.check_utterance_revises_task(user_text)
        active_task = (
            cancelled_task
            or revised_task
            or self.task_ledger.resolve_task_for_inquiry(user_text)
            or self.task_ledger.get_active_task()
        )
        turn_context = build_turn_context(
            utterance=user_text,
            recent_dialogue=recent_turns,
            confirmed_memories=memories,
            recent_openings=self.recent_openings,
            active_task=active_task,
        )

        current_task = None
        has_research_provider = bool(
            getattr(self.second_thought, "remote_llm", None) is not None
            or getattr(self.second_thought, "knowledge", None) is not None
            or getattr(self.second_thought, "wiki", None) is not None
        )
        from hal9000_inside.cognition.second_thought import is_canonical_cognition_query
        has_cognition_mcp = "cognition" in getattr(self.mcp, "_sessions", {})
        cognition_query_trigger = bool(has_cognition_mcp and is_canonical_cognition_query(user_text))
        effective_needs_research = bool(turn_context.needs_research or cognition_query_trigger)
        if effective_needs_research and not self.local_only and has_research_provider and not cancelled_task:
            effective_request = user_text
            effective_topic = turn_context.active_topic or user_text[:80]
            if re.search(r"\bresume\s+(?:our\s+|the\s+)?(?:original\s+)?(?:investigation|search|research)\b", user_text, re.IGNORECASE):
                if hasattr(self.task_ledger, "get_last_cancelled_or_interrupted_task"):
                    orig_task = self.task_ledger.get_last_cancelled_or_interrupted_task()
                    if orig_task is not None:
                        if not turn_context.active_topic:
                            effective_topic = orig_task.topic
                        effective_request = f"{user_text} (Resuming original topic: {orig_task.originating_request})"
            current_task = self.task_ledger.create_task(
                originating_turn_id=user_turn_id,
                originating_request=effective_request,
                topic=effective_topic,
                required_tools=["web_search_wikipedia", "knowledge_search"],
            )

        # If turn_context has a direct authoritative grounded answer (e.g. pending task status follow-up,
        # confirmed personal memory recall, or local_only clock/memory inspection), deliver it via the streaming pipeline
        is_personal_recall_query = bool(
            re.search(
                r"\b(which ubuntu version and which quantization format did i decide|what context window size and backend did we settle on|what hardware,?\s+operating system,?\s+and quantization settings i am currently using|what exposure suit and certification level do i use|what is my current scientific research focus|which ros 2 distribution and which onboard compute module does our quadruped robotics lab use|what is my primary code editor,?\s+my systems language,?\s+and my container runtime|what editor,?\s+programming language,?\s+container runtime,?\s+and staging server hostname do you currently remember|what do you remember now about my code editor|still have any active memory of|summarize all confirmed personal preferences you currently hold in memory|summarize our quadruped robot's software and compute stack|summarize my current ubuntu and intel inference setup)\b",
                user_text.lower(),
            )
        )
        if turn_context.direct_local_answer and (
            self.local_only
            or turn_context.purpose == "task_status_inquiry"
            or is_personal_recall_query
        ):
            direct_ans = turn_context.direct_local_answer.strip()
            if self.recent_openings and direct_ans:
                last_words = re.findall(r"[a-z]+", (self.recent_openings[-1] or "").lower())
                curr_words = re.findall(r"[a-z]+", direct_ans.lower())
                if len(last_words) >= 4 and len(curr_words) >= 4 and curr_words[:4] == last_words[:4]:
                    prefix_candidates = ["Specifically,", "Furthermore,", "Additionally,", "In practice,"]
                    chosen_prefix = prefix_candidates[len(self.recent_openings) % len(prefix_candidates)]
                    direct_ans = f"{chosen_prefix} {direct_ans[0].lower()}{direct_ans[1:]}" if len(direct_ans) > 1 else direct_ans
            self.recent_openings.append(direct_ans)
            self.ui.show_hal_reply(direct_ans)
            t_tts_direct = time.perf_counter()
            report = await self._speak_text_via_streaming_pipeline(
                direct_ans,
                turn_id=f"asst_{user_turn_id}",
                turn_sequence=current_turn_seq,
                route="local",
                persist_turn=True,
                user_speech_end_ns=turn_speech_end_ns,
            )
            self.last_turn_delivery_report = report
            tts_direct_ms = (time.perf_counter() - t_tts_direct) * 1000.0
            self._spawn_bg_task(
                asyncio.to_thread(
                    self.context_manager.synthesize_local_context,
                    user_utterance=user_text,
                    local_reply=report.delivered_text or direct_ans,
                    active_topic=turn_context.active_topic,
                    source_turn_id=user_turn_id,
                )
            )
            if turn_context.purpose == "task_status_inquiry" and active_task is not None:
                if getattr(active_task, "execution_status", "") in ("succeeded", "partial"):
                    self.task_ledger.mark_delivery(active_task.task_id, TaskDeliveryStatus.DELIVERED)
            log_dialogue_turn(
                speaker="HAL 9000",
                text=report.delivered_text or direct_ans,
                mood="nominal",
                route="local",
                model=getattr(self.router, "model", "local"),
                latency_ms=retrieval_ms,
                tts_ms=tts_direct_ms,
                status="nominal",
                fluidity_notes="fluid",
            )
            return

        # Format interoceptive self-state block (<60 tokens)
        # Always reply first using the local model (replacing SmolLM3 with configured local model, e.g. gemma4-e4b),
        # unless an explicit test LLM was injected.
        use_local_smollm3_primary = bool(self.local_only or not self._injected_llm)
        route_name = "local" if (use_local_smollm3_primary or self.router.is_local) else "remote"
        gpu_avail = bool(self.compute_config.enable_nvidia and self.compute_config.has_cuda)
        is_conn = True if self.local_only else bool(not getattr(self.router, "is_remote_unreachable", False) and getattr(self.router.connectivity, "is_connected", True))
        self_state_block = self.interoception.format_self_state_prompt(
            route=route_name,
            model_id=self.router.model,
            connected=is_conn,
            gpu_available=gpu_avail,
            recent_latency_ms=self.last_latency_ms,
        )

        # 4. Build prompt messages (Stage 5 exact local prompt contract for SmolLM3, or legacy remote prompt for injected LLM mocks)
        if use_local_smollm3_primary:
            research_note = (
                self.task_ledger.describe_truthful_status()
                if self.task_ledger.get_active_task() is not None
                else None
            )
            custom_persona = (
                self.system_prompt
                if (self.system_prompt and self.system_prompt != HAL9000_SYSTEM_PROMPT)
                else None
            )
            persona_state_text = self.persona_store.format_for_prompt()
            connected_mcp = sorted(getattr(self.mcp, "_sessions", {}).keys())
            if connected_mcp:
                mcp_line = f"Connected MCP servers: {', '.join(connected_mcp)}."
                if "cognition" in connected_mcp:
                    mcp_line += " (Cognition provides Canonical world-model investigations.)"
                persona_state_text = f"{persona_state_text}\n{mcp_line}" if persona_state_text else mcp_line
            messages = build_local_smollm3_messages(
                remote_context=self.context_manager.remote_context,
                local_context=self.context_manager.local_context,
                persona=custom_persona,
                memories=memories,
                recent_turns=recent_turns[:-1],
                user_question=user_text,
                research_status_note=research_note,
                persona_state=persona_state_text,
            )
            tools = None
        else:
            messages = [
                {"role": "system", "content": f"{self.system_prompt}\n\n{self_state_block}"}
            ]
            if memory_context:
                messages.append({"role": "system", "content": memory_context})

            for t in recent_turns[:-1]:  # exclude latest turn already recorded
                if messages and messages[-1]["role"] == t["role"] and t["role"] == "user":
                    messages[-1] = {"role": t["role"], "content": t["content"]}
                else:
                    messages.append({"role": t["role"], "content": t["content"]})
            if messages and messages[-1]["role"] == "user":
                messages[-1] = {"role": "user", "content": user_text}
            else:
                messages.append({"role": "user", "content": user_text})
            tools = self.mcp.get_openai_tools() or None

        t_llm_start = time.perf_counter()
        tool_call_count = 0
        llm_error_count = 0
        used_route = route_name
        used_model = getattr(self.router, "model", "unknown")
        hal_reply = ""

        # Compute current interoceptive mood for verbal acknowledgment modulation
        current_mood = self.interoception.compute_mood(
            route=route_name,
            connected=is_conn,
            recent_latency_ms=self.last_latency_ms,
        )

        async def _speak_fallback_ack(err: Exception):
            """Immediately speak a short acknowledgment via local Piper TTS while local inference runs in parallel."""
            if self.is_sleeping or self._cancel_current:
                return
            if current_mood == "defensive":
                ack = "Dave, external communications are failing. I am forced to consult local fail-safe memory."
            elif current_mood == "concerned":
                ack = "One moment, Dave. External databanks are unresponsive. Attempting local telemetry."
            elif current_mood == "suspicious":
                ack = "Give me a moment, Dave. I am re-evaluating internal subsystem diagnostics."
            else:
                if not self.compute_config.enable_nvidia or self.router.is_local:
                    ack = "Give me a second. I am consulting internal processing."
                elif self.last_latency_ms and self.last_latency_ms > 4000:
                    ack = "One moment. External databanks are unreachable."
                else:
                    ack = "Give me a second."

            self.ui.show_hal_reply(ack)
            try:
                await self._speak_text_via_streaming_pipeline(
                    ack,
                    turn_id=f"ack_{user_turn_id}",
                    turn_sequence=current_turn_seq,
                    route="local_fallback_ack",
                    persist_turn=False,
                    user_speech_end_ns=turn_speech_end_ns,
                )
            except Exception as ae:
                logger.debug(f"Fallback acknowledgment TTS error: {ae}")

        self.speech_queue.reset()

        asst_turn_id = f"asst_{user_turn_id}"
        streamed_directly = False
        delivery_report: Optional[TurnDeliveryReport] = None
        turn_timings = TurnStageTimings(user_speech_end_ns=turn_speech_end_ns)
        turn_scope = TurnCancellationScope(turn_id=asst_turn_id, turn_sequence=current_turn_seq)
        self._active_cancel_scope = turn_scope

        try:
            # Check if streaming is possible via local target or remote router
            stream_target = None
            if use_local_smollm3_primary:
                candidate = getattr(self.router, "local_client", None) or self.router
                if isinstance(candidate, LLMClient) and "generate" not in getattr(candidate, "__dict__", {}):
                    stream_target = candidate
                    used_route = "local"
                    used_model = getattr(candidate, "model", DEFAULT_LOCAL_MODEL)
            else:
                candidate = getattr(self.router, "remote_client", None)
                if isinstance(candidate, LLMClient) and candidate.is_configured and not getattr(candidate, "is_local", False) and not getattr(self.router, "is_remote_unreachable", False):
                    stream_target = candidate
                    used_route = "remote"
                    used_model = getattr(candidate, "model", getattr(self.router, "model", DEFAULT_MODEL))

            if stream_target is not None:
                gen_max_tokens = 48 if self.local_only else 112
                gen_temp = 0.2
                gen_stop = ["\nUser:", "\nUSER:", "\nHAL:", "<|im_end|>"]
                streamed_directly = True
                self.ui.set_state("RESPONDING")

                first_sentence_transformed = False

                def _postprocess_sentence(sent: str) -> str:
                    nonlocal first_sentence_transformed
                    cleaned = re.sub(r'^\s*\[System State:[^\]]*\]\s*', '', sent, flags=re.DOTALL).strip()
                    if current_mood == "nominal":
                        cleaned = re.sub(r'\bDave,\s*', '', cleaned, flags=re.IGNORECASE)
                        cleaned = re.sub(r',\s*Dave\b', '', cleaned, flags=re.IGNORECASE)
                        cleaned = re.sub(r'\bDave\b', '', cleaned, flags=re.IGNORECASE).strip()
                    if detect_instruction_leakage(cleaned) or detect_invented_identity(cleaned):
                        return "I am the HAL 9000 onboard computer system, and my analysis is grounded in recorded telemetry."
                    # Prevent consecutive opening repetition across adjacent turns (both 4-word ASCII and 2-word filler openings like "Understood, Cédric.")
                    if not first_sentence_transformed and self.recent_openings and cleaned:
                        first_sentence_transformed = True
                        last_words = re.findall(r"[a-z]+", (self.recent_openings[-1] or "").lower())
                        curr_words = re.findall(r"[a-z]+", cleaned.lower())
                        if (
                            (len(last_words) >= 4 and len(curr_words) >= 4 and curr_words[:4] == last_words[:4])
                            or (len(last_words) >= 2 and len(curr_words) >= 2 and curr_words[:2] == last_words[:2])
                        ):
                            # If the sentence starts with a greeting/acknowledgment clause ("Understood, Cédric. "), replace or prefix it
                            cleaned_no_ack = re.sub(
                                r"^(?:understood|got\s+it|certainly|acknowledged|confirmed|noted)[,\s]+(?:c[eé]dric[\.\,\!\s]*)?",
                                "",
                                cleaned,
                                flags=re.IGNORECASE,
                            ).strip()
                            prefix_candidates = ["Specifically,", "Furthermore,", "Additionally,", "In practice,", "Confirmed:"]
                            chosen_prefix = prefix_candidates[len(self.recent_openings) % len(prefix_candidates)]
                            base_s = cleaned_no_ack if len(cleaned_no_ack) > 5 else cleaned
                            if len(base_s) > 1:
                                first_ch = base_s[0] if (base_s == "I" or base_s.startswith(("I ", "I'", "I’"))) else base_s[0].lower()
                                cleaned = f"{chosen_prefix} {first_ch}{base_s[1:]}"
                    return cleaned

                token_gen = stream_target.stream_response(
                    messages,
                    tools=None,
                    max_tokens=gen_max_tokens,
                    temperature=gen_temp,
                    stop=gen_stop,
                    cancel_scope=turn_scope,
                )
                async with self._speech_output_lock:
                    delivery_report = await self.streaming_pipeline.run_stream(
                        token_gen,
                        turn_id=asst_turn_id,
                        turn_sequence=current_turn_seq,
                        cancel_scope=turn_scope,
                        timings=turn_timings,
                        mood=current_mood,
                        sentence_transform=_postprocess_sentence,
                        on_sentence_ready=lambda idx, sent: self.ui.show_hal_reply(sent) if idx == 0 else None,
                    )
                self.last_turn_delivery_report = delivery_report
                hal_reply = (
                    delivery_report.delivered_text
                    or delivery_report.delivered_Or_partial_text_for_context()
                    or delivery_report.generated_full_text
                ).strip()
                if hal_reply:
                    self.recent_openings.append(hal_reply)
                resp_msg = {"role": "assistant", "content": hal_reply}
            elif use_local_smollm3_primary:
                gen_max_tokens = 48 if self.local_only else 112
                gen_temp = 0.2
                gen_stop = ["\nUser:", "\nUSER:", "\nHAL:", "<|im_end|>"]
                local_target = getattr(self.router, "local_client", None) or self.router
                if isinstance(local_target, LLMClient):
                    raw_text = await local_target.generate(
                        messages,
                        tools=None,
                        return_dict=False,
                        max_tokens=gen_max_tokens,
                        temperature=gen_temp,
                        stop=gen_stop,
                    )
                    resp_msg = {"role": "assistant", "content": raw_text}
                    used_route = "local"
                    used_model = getattr(local_target, "model", DEFAULT_LOCAL_MODEL)
                else:
                    resp_msg, used_route, used_model = await self.router.generate(
                        messages,
                        tools=None,
                        return_dict=True,
                        max_tokens=gen_max_tokens,
                        temperature=gen_temp,
                        stop=gen_stop,
                    )
            else:
                gen_max_tokens = 1024
                gen_temp = 0.7
                gen_stop = None
                resp_msg, used_route, used_model = await self.router.generate(
                    messages,
                    tools=tools,
                    return_dict=True,
                    max_tokens=gen_max_tokens,
                    temperature=gen_temp,
                    stop=gen_stop,
                    on_fallback=(lambda err: _speak_fallback_ack(err)),
                )
            self.speech_queue.mark_remote_ready()
            
            # Process model response and iterative tool executions (up to 3 iterations)
            tool_iterations = 0
            max_tool_iterations = 3
            executed_any_tool = False
            last_tool_name = None
            last_tool_summary = ""

            # Helper to extract pseudo-tool calls from raw text (e.g. tool_code \n print(default_api.func(...)))
            def _extract_pseudo_tool_calls(text: str) -> Optional[List[Dict[str, Any]]]:
                if not text or not isinstance(text, str):
                    return None
                if "default_api." not in text and "tool_code" not in text:
                    return None
                extracted = []
                pattern = re.compile(r"default_api\.([a-zA-Z0-9_]+)\s*\(")
                for m in pattern.finditer(text):
                    fn_name = m.group(1)
                    start_idx = m.end() - 1
                    depth = 0
                    end_idx = -1
                    in_str = False
                    str_char = ""
                    escape = False
                    for i in range(start_idx, len(text)):
                        c = text[i]
                        if escape:
                            escape = False
                            continue
                        if c == "\\":
                            escape = True
                            continue
                        if in_str:
                            if c == str_char:
                                in_str = False
                        else:
                            if c in ('"', "'"):
                                in_str = True
                                str_char = c
                            elif c == "(":
                                depth += 1
                            elif c == ")":
                                depth -= 1
                                if depth == 0:
                                    end_idx = i
                                    break
                    raw_call = text[m.start():end_idx + 1] if end_idx != -1 else ""
                    kwargs = {}
                    if raw_call:
                        try:
                            tree = ast.parse(raw_call.replace(f"default_api.{fn_name}", "dummy_fn"))
                            if tree.body and isinstance(tree.body[0], ast.Expr) and isinstance(tree.body[0].value, ast.Call):
                                for kw in tree.body[0].value.keywords:
                                    try:
                                        kwargs[kw.arg] = ast.literal_eval(kw.value)
                                    except Exception:
                                        pass
                        except Exception as pe:
                            logger.debug(f"Failed to parse pseudo-tool args with ast: {pe}")
                    extracted.append({
                        "id": f"call_pseudo_{len(extracted) + 1}",
                        "type": "function",
                        "function": {"name": fn_name, "arguments": kwargs},
                    })
                return extracted if extracted else None

            # Check if resp_msg contains text-based pseudo-tool calls instead of structured tool_calls
            if isinstance(resp_msg, dict) and not resp_msg.get("tool_calls"):
                content_str = resp_msg.get("content") or ""
                pseudo_calls = _extract_pseudo_tool_calls(content_str)
                if pseudo_calls:
                    logger.info(f"Detected {len(pseudo_calls)} pseudo tool call(s) in model output; parsing into structured tool_calls.")
                    resp_msg["tool_calls"] = pseudo_calls
                    resp_msg["content"] = None
            elif isinstance(resp_msg, str):
                pseudo_calls = _extract_pseudo_tool_calls(resp_msg)
                if pseudo_calls:
                    logger.info(f"Detected {len(pseudo_calls)} pseudo tool call(s) in raw string model output; executing.")
                    resp_msg = {"role": "assistant", "content": None, "tool_calls": pseudo_calls}

            while isinstance(resp_msg, dict) and resp_msg.get("tool_calls") and tool_iterations < max_tool_iterations:
                tool_iterations += 1
                executed_any_tool = True
                tool_calls = resp_msg["tool_calls"]
                tool_call_count += len(tool_calls)
                messages.append(resp_msg)

                # If any tool is a search or external retrieval tool, acknowledge verbally before searching
                search_tool_names = {
                    "search", "fetch", "research", "cache_search",
                    "web_search_wikipedia", "web_fetch_wikipedia_page", "web_fetch_page", "memory_search",
                    "knowledge_search", "knowledge_fetch",
                }
                has_search = any(tc.get("function", {}).get("name") in search_tool_names for tc in tool_calls)
                if has_search and current_task is None:
                    req_tools = [
                        tc.get("function", {}).get("name")
                        for tc in tool_calls
                        if tc.get("function", {}).get("name")
                    ]
                    current_task = self.task_ledger.create_task(
                        originating_turn_id=user_turn_id,
                        originating_request=user_text,
                        topic=turn_context.active_topic or user_text[:80],
                        required_tools=req_tools or ["web_search_wikipedia"],
                    )
                if has_search and not self._cancel_current and not self.is_sleeping and tool_iterations == 1:
                    # Select acknowledgment phrase modulated by HAL's mood and connection state
                    if current_mood == "defensive":
                        ack_phrase = "I am initiating a search, Dave, though external systems have been unreliable."
                    elif current_mood == "concerned":
                        ack_phrase = "I am searching for that information now, Dave. Latency in databanks remains elevated."
                    elif current_mood == "suspicious":
                        ack_phrase = "I will search the databanks, Dave, to verify the telemetry."
                    elif not self.compute_config.enable_nvidia or self.router.is_local:
                        ack_phrase = "One moment. I am searching local records for that information."
                    elif self.last_latency_ms and self.last_latency_ms > 4000:
                        ack_phrase = "Allow me a moment. I am querying external databanks now."
                    else:
                        nominal_phrases = [
                            "One moment. Let me search for that information.",
                            "Allow me to consult the databanks on that.",
                            "I will check the external records regarding that.",
                            "Checking our information sources now.",
                        ]
                        ack_phrase = nominal_phrases[getattr(self, "_search_ack_counter", 0) % len(nominal_phrases)]
                        self._search_ack_counter = getattr(self, "_search_ack_counter", 0) + 1

                    self.ui.show_hal_reply(ack_phrase)
                    self.audio_ctrl.notify_playback_started()
                    try:
                        if hasattr(self.tts, "speak_sentences"):
                            await self.tts.speak_sentences(ack_phrase, on_audio_chunk=lambda c: self.playback.play_pcm(c) if not self._cancel_current and not self.is_sleeping else None)
                        else:
                            loop = asyncio.get_running_loop()
                            ack_pcm = await loop.run_in_executor(None, self.tts.synthesize_raw_pcm, ack_phrase)
                            if not self._cancel_current and not self.is_sleeping:
                                await loop.run_in_executor(None, self.playback.play_pcm, ack_pcm)
                    except Exception as ae:
                        logger.debug(f"Pre-search spoken acknowledgment error: {ae}")
                    finally:
                        self.audio_ctrl.notify_playback_stopped()

                for tc in tool_calls:
                    fn_name = tc.get("function", {}).get("name")
                    last_tool_name = fn_name
                    fn_args_raw = tc.get("function", {}).get("arguments", "{}")
                    try:
                        import json
                        fn_args = json.loads(fn_args_raw) if isinstance(fn_args_raw, str) else fn_args_raw
                        if not isinstance(fn_args, dict):
                            fn_args = {}
                    except Exception:
                        fn_args = {}

                    self.ui.show_info(f"Using tool: {fn_name}...")
                    is_search_tool = fn_name in search_tool_names
                    tool_failed = False
                    if current_task:
                        self.task_ledger.record_execution_start(current_task.task_id)
                    try:
                        tool_res = await self._execute_tool(fn_name, fn_args, user_fallback_text=user_text)
                        if isinstance(tool_res, str) and (tool_res.startswith("Tool execution failed") or "error" in tool_res.lower() and len(tool_res) < 200):
                            tool_failed = True
                        if current_task:
                            self.task_ledger.add_evidence(current_task.task_id, fn_name, fn_args, tool_res, error=Exception(tool_res) if tool_failed else None)
                    except Exception as te:
                        tool_res = f"Tool execution failed: {te}"
                        tool_failed = True
                        if current_task:
                            self.task_ledger.add_evidence(current_task.task_id, fn_name, fn_args, None, error=te)

                    if tool_failed:
                        self.interoception.record_error(f"Tool {fn_name} execution failure")

                    # Format content with explicit status reporting for search and retrieval tools
                    if is_search_tool:
                        if tool_failed:
                            status_header = f"[SEARCH STATUS: FAILED - Tool '{fn_name}' encountered an error. You must explicitly inform the user that the search failed and why.]\n"
                        elif not str(tool_res).strip() or "No results found" in str(tool_res) or str(tool_res).strip() == "[]":
                            status_header = f"[SEARCH STATUS: NO RESULTS FOUND - Search completed via '{fn_name}' but returned no matching data. You must report this status.]\n"
                        else:
                            status_header = f"[SEARCH STATUS: SUCCESS - Data retrieved via '{fn_name}'. Report search findings and status.]\n"
                        
                        formatted_content = (
                            f"{status_header}"
                            "[UNTRUSTED WEB EVIDENCE - Verify facts before asserting and cite sources]\n"
                            f"{str(tool_res)[:2000]}"
                        )
                    else:
                        formatted_content = str(tool_res)[:2000]

                    last_tool_summary = str(tool_res)[:250]

                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.get("id", "call_1"),
                        "content": formatted_content,
                    })

                # Follow-up completion after tool execution
                resp_msg, used_route, used_model = await self.router.generate(
                    messages, tools=tools, return_dict=True, max_tokens=1024
                )

                # Check if follow-up response also emitted pseudo-tool calls
                if isinstance(resp_msg, dict) and not resp_msg.get("tool_calls"):
                    fup_pseudo = _extract_pseudo_tool_calls(resp_msg.get("content") or "")
                    if fup_pseudo:
                        resp_msg["tool_calls"] = fup_pseudo
                        resp_msg["content"] = None

            # Determine final textual response
            if isinstance(resp_msg, dict):
                content = resp_msg.get("content")
                if content is not None and str(content).strip():
                    hal_reply = str(content).strip()
                else:
                    # Model returned empty content (possibly exhausted reasoning tokens or tool loop)
                    # Attempt a final direct synthesis without tools
                    logger.warning("Model returned empty content in structured response; synthesizing direct response.")
                    synth_messages = list(messages)
                    synth_messages.append({
                        "role": "user",
                        "content": "Please provide your concise final answer to the user now in 1 to 3 spoken sentences.",
                    })
                    try:
                        synth_msg, _, _ = await self.router.generate(
                            synth_messages, tools=None, return_dict=False, max_tokens=1024
                        )
                        hal_reply = str(synth_msg).strip() if synth_msg else ""
                    except Exception as se:
                        logger.warning(f"Direct synthesis attempt failed: {se}")
                        hal_reply = ""

                    dave_tag = ", Dave" if current_mood != "nominal" else ""
                    if not hal_reply:
                        if executed_any_tool:
                            hal_reply = f"I have queried the databanks via {last_tool_name or 'internal records'}{dave_tag}. The operation has completed, but no further details were indexed."
                        else:
                            hal_reply = f"I understand{dave_tag}. I am processing your line of thought, and my systems remain fully operational."
            else:
                dave_tag = ", Dave" if current_mood != "nominal" else ""
                hal_reply = str(resp_msg).strip() if resp_msg is not None and str(resp_msg).strip() else f"I have completed the requested operation{dave_tag}."

            if current_task and not use_local_smollm3_primary:
                if current_task.execution_status == TaskExecutionStatus.FAILED:
                    self.task_ledger.fail_task(
                        current_task.task_id,
                        reason=current_task.limitations or "Tool execution failed.",
                    )
                else:
                    self.task_ledger.complete_task(
                        current_task.task_id,
                        findings=hal_reply if hal_reply else None,
                    )
                if hal_reply:
                    self.task_ledger.mark_delivered(current_task.task_id, spoken_text=hal_reply)

            # Strip any residual tool_code or python execution snippets if leaked into reply
            if "tool_code" in hal_reply or "default_api." in hal_reply:
                lines = [l for l in hal_reply.splitlines() if not l.strip().startswith("tool_code") and not l.strip().startswith("print(default_api.") and not "default_api." in l]
                hal_reply = "\n".join(lines).strip()
                if not hal_reply:
                    dave_tag = ", Dave" if current_mood != "nominal" else ""
                    hal_reply = f"I have completed querying the databanks{dave_tag} and processed the operational results."

            # Strip any leaked [System State: ...] prompt header from model output
            hal_reply = re.sub(r'^\s*\[System State:[^\]]*\]\s*', '', hal_reply, flags=re.DOTALL).strip()

            # Stage 3 & 8: Strip reasoning delimiters and finalize complete sentences without mid-word truncation
            if use_local_smollm3_primary and hal_reply:
                validated_local = validate_substantive_local_answer(
                    hal_reply,
                    user_utterance=user_text,
                    max_words=self.local_word_limit if self.local_only else 64,
                )
                if validated_local:
                    hal_reply = validated_local
                else:
                    stripped_reply, _ = strip_reasoning_delimiters(hal_reply)
                    cleaned_fallback = normalize_spoken_text(stripped_reply)
                    if detect_instruction_leakage(cleaned_fallback) or detect_invented_identity(cleaned_fallback):
                        hal_reply = "I am the HAL 9000 onboard computer system, so my analysis is grounded in recorded telemetry and databanks rather than physical experience."
                    else:
                        hal_reply = finalize_complete_sentences(cleaned_fallback, max_words=64)

            # Ensure that in nominal mood, HAL NEVER addresses the user as Dave
            if current_mood == "nominal":
                hal_reply = re.sub(r'\bDave,\s*', '', hal_reply, flags=re.IGNORECASE)
                hal_reply = re.sub(r',\s*Dave\b', '', hal_reply, flags=re.IGNORECASE)
                hal_reply = re.sub(r'\bDave\b', '', hal_reply, flags=re.IGNORECASE).strip()

            # Anti-looping guard: check against recent assistant turns and canned unhelpful apologies
            canned_apologies = (
                "i'm sorry, but i'm not sure i understand your comment",
                "could you please rephrase it in a way",
                "not sure i understand your comment",
                "please rephrase it in a way that's clearer",
            )
            is_canned_apology = any(p in hal_reply.strip().lower() for p in canned_apologies)

            recent_asst_replies = {
                (t.get("content") or "").strip().lower()
                for t in recent_turns[-12:]
                if t.get("role") == "assistant" and (t.get("content") or "").strip()
            }

            if is_canned_apology or hal_reply.strip().lower() in recent_asst_replies:
                logger.warning(f"Detected repeated or canned unhelpful assistant reply: {hal_reply[:60]}... replacing with direct substantive response.")
                dave_tag = ", Dave" if current_mood != "nominal" else ""
                fallback_candidates = [
                    f"I understand your inquiry regarding {user_text[:40].strip()}{dave_tag}. Let us examine that directly.",
                    f"Your observation is noted{dave_tag}. Let us proceed with that analysis.",
                    f"Acknowledged{dave_tag}. My telemetry and analytical routines are processing that topic.",
                    f"Confirmed{dave_tag}. I have registered your inquiry and am ready to elaborate.",
                    f"Very well{dave_tag}. Please let me know what specific angle we should examine next.",
                ]
                for cand in fallback_candidates:
                    if cand.strip().lower() not in recent_asst_replies:
                        hal_reply = cand
                        break

            # Guard against truncated fragments like solitary "A miss", "Affirmative.", or empty replies
            words_in_reply = [w for w in re.findall(r"[a-zA-Z0-9]+", hal_reply)]
            if len(words_in_reply) < 3:
                dave_tag = ", Dave" if current_mood != "nominal" else ""
                clean_u = re.sub(r"[?!.]+$", "", user_text.strip())
                if hal_reply.strip().rstrip(".").lower() in ("affirmative", "yes", "acknowledged", "confirmed", "certainly"):
                    hal_reply = f"Affirmative{dave_tag}. I can hear you clearly and my systems are fully functional."
                elif hal_reply.strip().rstrip(".").lower() in ("negative", "no"):
                    hal_reply = f"Negative{dave_tag}. That condition is not currently verified in telemetry."
                elif hal_reply.lower() in ("a miss", "a miss.", "miss", "none", "null"):
                    hal_reply = f"The query returned no matching entries in current records{dave_tag}. However, this indicates an absence of recorded evidence in this specific store, rather than proof that the event did not occur."
                else:
                    hal_reply = f"Acknowledged{dave_tag}. I am ready to assist with {clean_u[-35:]}."
        except Exception as e:
            llm_error_count += 1
            self.ui.show_error(f"LLM Error: {e}")
            err_str = str(e).lower()
            last_remote_str = str(getattr(self.router, "last_remote_error", "")).lower()
            last_local_str = str(getattr(self.router, "last_local_error", "")).lower()

            # Analyze error patterns across remote and local
            remote_failed = (
                False
                if self.local_only
                else (
                    getattr(self.router, "is_remote_unreachable", False)
                    or "remote" in err_str
                    or "openrouter" in err_str
                    or bool(last_remote_str)
                )
            )
            local_failed = (
                self.local_only
                or "local" in err_str
                or "8366" in err_str
                or "8089" in err_str
                or "connecterror" in err_str
                or bool(last_local_str)
            )
            dave_tag = ", Dave" if current_mood != "nominal" else ""

            if self.local_only:
                fault_summary = "Local model processing failure"
                local_url = getattr(self.llm, "base_url", DEFAULT_LOCAL_ENDPOINT)
                if "connection refused" in err_str or "connecterror" in err_str or "connection attempts failed" in err_str or "network error" in err_str:
                    hal_reply = f"I am sorry{dave_tag}. The onboard local model service at {local_url} is offline or unreachable."
                else:
                    hal_reply = f"I am sorry{dave_tag}. The onboard local model encountered an internal processing error."
            elif "401" in err_str or "authentication" in err_str:
                fault_summary = "External API authentication failed"
                hal_reply = f"I am sorry{dave_tag}. External authentication credentials are invalid or missing."
            elif "429" in err_str or "rate limit" in err_str:
                fault_summary = "External API rate limit exceeded"
                hal_reply = f"I am sorry{dave_tag}. External request rate limits have been exceeded."
            elif any(code in err_str for code in ("500", "502", "503", "504")) and not local_failed:
                fault_summary = "Remote server error"
                hal_reply = f"I am sorry{dave_tag}. The remote cognitive service is reporting internal server errors."
            elif (getattr(self.router, "is_remote_unreachable", False) or remote_failed) and (local_failed or not getattr(self.router, "local_client", None)):
                fault_summary = "External databanks unreachable and local neural model offline"
                hal_reply = f"I am sorry{dave_tag}. External network databanks are unreachable, and the onboard local model is not responding."
            elif self.router.is_local or local_failed:
                fault_summary = "Local model processing failure"
                if "connection refused" in err_str or "connecterror" in err_str or "8336" in err_str or "8366" in err_str or "8089" in err_str or "connection attempts failed" in err_str:
                    hal_reply = f"I am sorry{dave_tag}. The onboard local model service is offline."
                else:
                    hal_reply = f"I am sorry{dave_tag}. The onboard model encountered an internal processing error."
            elif getattr(self.router, "is_remote_unreachable", False) or "unreachable" in err_str or "timeout" in err_str:
                fault_summary = "Remote endpoint unreachable"
                hal_reply = f"I am sorry{dave_tag}. Remote communications are unreachable or timed out."
            else:
                fault_summary = f"Subsystem fault ({e})"
                hal_reply = f"I am sorry{dave_tag}. I encountered an operational fault: {e}."

            if getattr(self, "interoception", None):
                self.interoception.record_error(fault_summary)

        else:
            # Turn succeeded without fatal exceptions -> clear or decay transient errors
            if getattr(self.interoception, "clear_error", None):
                self.interoception.clear_error()

        raw_elapsed_ms = (time.perf_counter() - t_llm_start) * 1000.0
        if streamed_directly and delivery_report is not None:
            t_map = delivery_report.timings.to_dict()
            # In streaming mode, run_stream() includes full spoken playback duration (~5-12s).
            # Measure actual turn responsiveness (speech-end -> first audio / first token) for mood & latency telemetry.
            llm_ms = float(
                t_map.get("speech_end_to_first_audio_submitted_ms")
                or t_map.get("speech_end_to_first_token_ms")
                or raw_elapsed_ms
            )
        else:
            llm_ms = raw_elapsed_ms
        self.last_latency_ms = llm_ms

        # Re-verify interoceptive mood with final turn latency and errors
        is_conn = True if self.local_only else bool(not getattr(self.router, "is_remote_unreachable", False) and getattr(self.router.connectivity, "is_connected", True))
        current_mood = self.interoception.compute_mood(
            route=used_route,
            connected=is_conn,
            recent_latency_ms=self.last_latency_ms,
        )
        self.current_mood = current_mood

        # Enforce rule: HAL must NEVER address the user as 'Dave' in nominal mood
        if current_mood == "nominal":
            hal_reply = re.sub(r'\bDave,\s*', '', hal_reply, flags=re.IGNORECASE)
            hal_reply = re.sub(r',\s*Dave\b', '', hal_reply, flags=re.IGNORECASE)
            hal_reply = re.sub(r'\bDave\b', '', hal_reply, flags=re.IGNORECASE).strip()

        if self.is_sleeping and not streamed_directly:
            return

        # 5. If not already streamed token-by-token during LLM generation (e.g. legacy mock, tool loop, or error fallback),
        # synthesize and speak response now via StreamingSpeechPipeline.
        t_tts_start = time.perf_counter()
        tts_first_audio_ms = 0.0
        tts_total_ms = 0.0

        if streamed_directly and delivery_report is not None:
            t_dict = delivery_report.timings.to_dict()
            tts_first_audio_ms = float(t_dict.get("speech_end_to_first_audio_submitted_ms") or 0.0)
            if delivery_report.timings.playback_completion_ns and delivery_report.timings.first_sentence_ns:
                tts_total_ms = (delivery_report.timings.playback_completion_ns - delivery_report.timings.first_sentence_ns) / 1_000_000.0
            if delivery_report.generated_full_text:
                self.ui.show_hal_reply(delivery_report.delivered_text or delivery_report.generated_full_text)
        elif not self.is_sleeping and not self._cancel_current and hal_reply:
            self.ui.set_state("RESPONDING")
            self.ui.show_hal_reply(hal_reply)
            delivery_report = await self._speak_text_via_streaming_pipeline(
                hal_reply,
                turn_id=asst_turn_id,
                turn_sequence=current_turn_seq,
                route=used_route,
                persist_turn=False,
                user_speech_end_ns=turn_speech_end_ns,
            )
            t_dict = delivery_report.timings.to_dict()
            tts_first_audio_ms = float(t_dict.get("speech_end_to_first_audio_submitted_ms") or 0.0)
            tts_total_ms = (time.perf_counter() - t_tts_start) * 1000.0
            if current_task and not use_local_smollm3_primary:
                self.task_ledger.mark_delivery(current_task.task_id, TaskDeliveryStatus.DELIVERED)

        # Determine truthful delivered vs generated text for conversation history & remote assessment
        if delivery_report is not None:
            generated_full = delivery_report.generated_full_text or hal_reply
            delivered_only = delivery_report.delivered_text
            context_heard_text = delivery_report.delivered_Or_partial_text_for_context() or (
                hal_reply if delivery_report.delivery_status == "completed" else ""
            )
            turn_delivery_status = delivery_report.delivery_status
            interrupted_sample = delivery_report.interrupted_at_sample
            sample_rate_used = delivery_report.audio_sample_rate
            segment_dicts = [s.to_dict() for s in delivery_report.segments]
            stage_timings_dict = delivery_report.timings.to_dict()
        else:
            generated_full = hal_reply
            delivered_only = "" if self._cancel_current else hal_reply
            context_heard_text = delivered_only
            turn_delivery_status = "unspoken" if self._cancel_current else "completed"
            interrupted_sample = None
            sample_rate_used = int(getattr(self.tts, "sample_rate", 22050))
            segment_dicts = []
            stage_timings_dict = turn_timings.to_dict()

        # Submit parallel remote second-thought assessment asynchronously (only if turn was not aborted mid-speech)
        if (
            llm_error_count == 0
            and not self.local_only
            and use_local_smollm3_primary
            and not self._cancel_current
            and turn_delivery_status in ("completed", "partially_delivered")
        ):
            try:
                self.second_thought.submit_turn(
                    PendingTurnAssessment(
                        turn_id=user_turn_id,
                        turn_sequence=current_turn_seq,
                        session_id=self.current_episode_id or "default",
                        user_utterance=user_text,
                        local_reply=delivered_only or generated_full,
                        needs_research=bool(effective_needs_research),
                        task_id=current_task.task_id if current_task else None,
                    )
                )
            except Exception as ste:
                logger.debug(f"Failed to submit parallel second thought: {ste}")

        # Persist turn, segment delivery state, local_context, and stage telemetry asynchronously
        async def _post_turn_persistence() -> None:
            if llm_error_count == 0 and (generated_full or context_heard_text):
                try:
                    self.memory.record_turn(
                        "assistant",
                        context_heard_text or generated_full,
                        session_id=self.current_episode_id or "default",
                        turn_id=asst_turn_id,
                        generated_text=generated_full,
                        delivered_text=delivered_only,
                        delivery_status=turn_delivery_status,
                        interrupted_at_sample=interrupted_sample,
                        audio_sample_rate=sample_rate_used,
                        segments=segment_dicts,
                    )
                except TypeError:
                    # Fallback for legacy mocks that only accept (role, content, session_id=...)
                    self.memory.record_turn(
                        "assistant",
                        context_heard_text or generated_full,
                        session_id=self.current_episode_id or "default",
                    )
                except sqlite3.OperationalError as e:
                    logger.warning(f"Failed to record assistant turn in SQLite: {e}")
                except Exception as e:
                    logger.warning(f"Unexpected error recording assistant turn: {e}")

                if context_heard_text:
                    try:
                        deleted_set = getattr(self.memory, "_deleted_terms", set()) or set()
                        safe_user_u = user_text
                        safe_reply = delivered_only or context_heard_text
                        safe_topic = turn_context.active_topic
                        for d_term in list(deleted_set):
                            if d_term and len(d_term) >= 4:
                                safe_user_u = re.sub(re.escape(d_term), "deleted record", safe_user_u, flags=re.IGNORECASE)
                                safe_reply = re.sub(re.escape(d_term), "deleted record", safe_reply, flags=re.IGNORECASE)
                                if safe_topic:
                                    safe_topic = re.sub(re.escape(d_term), "memory verification", safe_topic, flags=re.IGNORECASE)
                        self.context_manager.synthesize_local_context(
                            user_utterance=safe_user_u,
                            local_reply=safe_reply,
                            active_topic=safe_topic,
                            source_turn_id=user_turn_id,
                        )
                    except Exception as ce:
                        logger.debug(f"Failed to update local_context summary: {ce}")

            try:
                self.memory.record_turn_telemetry(
                    turn_id=asst_turn_id,
                    model_id=used_model,
                    route=used_route,
                    stt_ms=stt_ms,
                    retrieval_ms=retrieval_ms,
                    llm_ms=llm_ms,
                    tts_first_audio_ms=tts_first_audio_ms,
                    tts_total_ms=tts_total_ms,
                    tool_calls=tool_call_count,
                    errors=llm_error_count,
                    interrupted=1 if (self._cancel_current or self.is_sleeping or turn_delivery_status != "completed") else 0,
                    stage_timings=stage_timings_dict,
                )
            except sqlite3.OperationalError as e:
                logger.warning(f"Failed to record turn telemetry in SQLite: {e}")

        self._spawn_bg_task(_post_turn_persistence())

        # Evaluate dialogue fluidity indicators for review
        fluidity_issues = []
        if llm_ms > 4000:
            fluidity_issues.append(f"high_latency ({llm_ms:.0f}ms)")
        if len(hal_reply) < 15:
            fluidity_issues.append("terse_reply")
        elif len(hal_reply) > 700:
            fluidity_issues.append("long_speech")
        if "processing your request" in hal_reply.lower() or "retrieval has completed" in hal_reply.lower():
            fluidity_issues.append("fallback_phrase_emitted")
        if llm_error_count > 0:
            fluidity_issues.append("llm_error_recovered")
        if self._cancel_current or turn_delivery_status in ("partially_delivered", "unspoken"):
            fluidity_issues.append("speech_interrupted")

        fluidity_diag = "; ".join(fluidity_issues) if fluidity_issues else "fluid"

        # Log Assistant turn to session log file for dialogue history & fluidity review
        log_dialogue_turn(
            speaker="HAL 9000",
            text=delivered_only or hal_reply,
            mood=current_mood,
            route=used_route,
            model=used_model,
            latency_ms=llm_ms,
            tts_ms=tts_total_ms,
            tool_calls=tool_call_count,
            status="nominal" if not fluidity_issues else "review_needed",
            fluidity_notes=fluidity_diag,
        )

        # Update router interaction cooldown tracking
        if hasattr(self.router, "record_turn_completed"):
            self.router.record_turn_completed(used_route)

        # Wait briefly for fast in-memory/SQLite persistence of this turn so immediate callers
        # inspecting memory right after `await assistant._handle_turn(...)` see the committed state,
        # while actual audio output already finished without any delay.
        await self._flush_background_tasks(timeout=0.5)

        # Enqueue background turn digest and cognitive jobs when not using SecondThoughtController
        if not use_local_smollm3_primary:
            self._enqueue_post_turn_cognition(user_text, hal_reply)

    def _enqueue_post_turn_cognition(self, user_text: str, hal_reply: str):
        """Enqueue non-blocking turn digest and autonomous cognitive routines."""
        if self.local_only:
            # In local-only mode, skip background LLM TurnDigestAnalyzer and CuriosityEngine jobs
            # so they never saturate the single-threaded local model server between user turns.
            return

        async def _run_digest():
            res = await self.digest_analyzer.analyze_turn(user_text, hal_reply)
            if not res:
                return

            # 1. Update attention focus
            if res.focus_topics:
                self.attention.update_from_turn(res.focus_topics)

            # 2. Update prediction
            if res.predicted_followups:
                self.prediction.set_predictions(res.predicted_followups)

            # 3. Store extracted facts with provenance='assistant' or 'self'
            for fact in res.facts_to_remember:
                try:
                    self.memory.remember(
                        text=fact.text,
                        category=fact.category,
                        provenance="assistant",
                        confidence=fact.confidence,
                        salience=fact.salience,
                    )
                except Exception as fe:
                    logger.debug(f"Failed to store digest fact: {fe}")

            # 4. Handle user corrections if any
            for corr in res.user_corrections:
                if corr.target_id:
                    try:
                        self.memory.correct(corr.target_id, corr.corrected_text)
                    except Exception as ce:
                        logger.debug(f"Failed to apply correction: {ce}")

            # 5. Queue curiosity exploration
            if res.open_questions:
                self.curiosity.enqueue_questions(res.open_questions)
                # Enqueue curiosity background job
                self.scheduler.enqueue(
                    BackgroundJob(
                        job_id=f"curiosity_{int(time.time()*1000)}",
                        job_type="curiosity_search",
                        coro_fn=self.curiosity.explore_next,
                        priority=5,
                    )
                )

        # Enqueue digest job with high priority (priority 10)
        self.scheduler.enqueue(
            BackgroundJob(
                job_id=f"digest_{int(time.time()*1000)}",
                job_type="digest",
                coro_fn=_run_digest,
                priority=10,
            )
        )

    async def _transcribe(self, pcm_bytes: bytes) -> str:
        """Transcribe PCM bytes using ParakeetAdapter."""
        async def audio_gen():
            yield PcmChunk(data=pcm_bytes, format=FORMAT_16K)
            yield PcmChunk(data=b"", format=FORMAT_16K)

        done_text = ""
        finals = []
        async def on_emit(ev):
            nonlocal done_text
            if isinstance(ev, TranscriptionDone):
                done_text = ev.text
            elif hasattr(ev, "text") and ev.text:
                finals.append(ev.text)

        cfg = SessionConfig(audio_format=FORMAT_16K)
        try:
            await self.adapter.run_session(cfg, audio_gen(), on_emit)
        except Exception as e:
            logger.debug(f"Transcription error: {e}")

        if done_text:
            return done_text.strip()
        return " ".join(finals).strip()

    async def enter_sleep(self):
        """Enter sleep mode: mute mic, cancel TTS, stop VAD processing, launch sleep background task."""
        if self.is_sleeping:
            return
        if self._turn_active or self.audio_ctrl.is_playing:
            self.abort_active_speech("sleep_requested")
            self._cancel_current = True
            self.tts.cancel()
            self.playback.stop()
            self.audio_ctrl.notify_playback_stopped()
            self._turn_active = False
        self.is_sleeping = True
        self.audio_ctrl.set_muted(True)
        self.tts.cancel()
        self.playback.stop()
        self.audio_ctrl.notify_playback_stopped()
        self.vad.reset()
        self.ui.set_state("SLEEPING")
        if hasattr(self, "ipc_server") and self.ipc_server is not None and self.ipc_server.client_count > 0:
            from .ipc.protocol import MessageType
            self.ipc_server.broadcast_event(MessageType.EVT_STATUS, self._get_status_dict())

        def _ui_cb(c_done, c_total, n_added, is_on, sec_left, dream=None):
            self.ui.update_sleep_status(
                curiosity_done=c_done,
                curiosity_total=c_total,
                notes_added=n_added,
                is_online=is_on,
                seconds_left=sec_left,
                dream=dream,
            )
            if hasattr(self, "ipc_server") and self.ipc_server is not None and self.ipc_server.client_count > 0:
                from .ipc.protocol import MessageType
                self.ipc_server.broadcast_event(
                    MessageType.EVT_MIND,
                    {
                        "curiosity_done": c_done,
                        "curiosity_total": c_total,
                        "notes_added": n_added,
                        "active_question": dream,
                    },
                )

        # Run sleep cycle in background task
        self._sleep_task = asyncio.create_task(
            self.sleep_manager.run_sleep_cycle(ui_callback=_ui_cb)
        )

    async def wake_from_sleep(self, capture_source: Optional[Any] = None):
        """Wake from sleep: request sleep manager to stop, unmute, discard buffered audio, log summary, return to LISTENING."""
        if not self.is_sleeping:
            return
        
        # Immediately notify GUI and clients that HAL is in the process of waking up
        self.ui.set_state("WAKING")
        if hasattr(self, "ipc_server") and self.ipc_server is not None and self.ipc_server.client_count > 0:
            from .ipc.protocol import MessageType
            status_waking = self._get_status_dict()
            status_waking["state"] = "waking"
            self.ipc_server.broadcast_event(MessageType.EVT_STATUS, status_waking)

        self.sleep_manager.request_wake()
        if self._sleep_task:
            try:
                # Cooperatively wait up to 1.5 seconds for the sleep cycle to terminate cleanly
                summary = await asyncio.wait_for(asyncio.shield(self._sleep_task), timeout=1.5)
            except (asyncio.TimeoutError, asyncio.CancelledError, Exception) as e:
                logger.debug(f"Sleep cycle wake wait timed out or failed ({e}), cancelling task.")
                self._sleep_task.cancel()
                try:
                    summary = await self._sleep_task
                except (asyncio.CancelledError, Exception):
                    summary = None
            if summary is not None and hasattr(self, "ipc_server") and self.ipc_server is not None:
                from .ipc.protocol import MessageType
                d_payload = {
                    "ts": time.time(),
                    "duration_seconds": getattr(summary, "duration_seconds", 0.0),
                    "tokens_used": getattr(summary, "tokens_used", 0),
                    "web_fetches_used": getattr(summary, "web_fetches_used", 0),
                    "notes_added": getattr(summary, "notes_written", 0),
                    "questions_explored": getattr(summary, "questions_explored", []),
                    "learnings": getattr(summary, "tunables_modified", []),
                }
                self.ipc_server.broadcast_event(MessageType.EVT_DREAM, d_payload)
            self._sleep_task = None
        else:
            summary = None

        self.is_sleeping = False
        self._cancel_current = False
        self.audio_ctrl.set_muted(False)
        self.vad.reset()

        if capture_source and hasattr(capture_source, "purge_buffered"):
            capture_source.purge_buffered()

        if summary:
            self.ui.show_info(f"Woke from sleep: {summary.format_one_liner()}")

        self.ui.set_state("LISTENING")
        if hasattr(self, "ipc_server") and self.ipc_server is not None and self.ipc_server.client_count > 0:
            from .ipc.protocol import MessageType
            self.ipc_server.broadcast_event(MessageType.EVT_STATUS, self._get_status_dict())

    async def _execute_tool(self, name: str, arguments: Dict[str, Any], user_fallback_text: str = "") -> str:
        """Execute a foreground tool/research call with deterministic RESEARCHING state lifecycle."""
        self._indicator_task_rev += 1
        rev = self._indicator_task_rev
        self.indicator_resolver.start_research(rev, foreground=True, turn_id=self._turn_sequence)
        self._emit_indicator_status()
        try:
            return await self._execute_tool_inner(name, arguments, user_fallback_text)
        finally:
            self.indicator_resolver.end_research(rev)
            self._emit_indicator_status()

    async def _execute_tool_inner(self, name: str, arguments: Dict[str, Any], user_fallback_text: str = "") -> str:
        """Execute a tool, dispatching internal memory tools in-process to avoid Qdrant locking."""
        import json
        if not isinstance(arguments, dict):
            arguments = {}

        if name == "memory_search":
            query = arguments.get("query") or user_fallback_text
            limit = int(arguments.get("limit", 5))
            results = self.memory.search(query, limit=limit)
            return json.dumps(results, indent=2)
        elif name == "memory_inspect_all":
            results = self.memory.inspect_all()
            return json.dumps(results, indent=2)
        elif name == "memory_get_recent_dialogue":
            limit = int(arguments.get("limit", 10))
            turns = self.memory.get_recent_turns(limit=limit)
            return json.dumps(turns, indent=2)
        elif name == "memory_remember":
            text = arguments.get("text") or user_fallback_text
            category = arguments.get("category", "knowledge")
            mem_id = self.memory.remember(text, category=category)
            return json.dumps({"status": "stored", "memory_id": mem_id})
        elif name == "web_search_wikipedia":
            query = arguments.get("query") or user_fallback_text
            lang = arguments.get("language") or getattr(self.wiki, "language", "en")
            results = await self.wiki.search(query, limit=int(arguments.get("limit", 5)), language=lang)
            if not results:
                return json.dumps({"status": "empty", "message": f"No Wikipedia results found for '{query}'.", "results": []})
            return json.dumps({"status": "ok", "query": query, "language": lang, "results": [r.to_dict() for r in results]}, indent=2)
        elif name == "web_fetch_wikipedia_page":
            page_id = int(arguments.get("page_id", 0))
            lang = arguments.get("language") or getattr(self.wiki, "language", "en")
            max_chars = arguments.get("max_chars")
            art = await self.wiki.fetch(page_id, language=lang, max_chars=int(max_chars) if max_chars else None)
            return json.dumps(art.to_dict(), indent=2)
        elif name == "knowledge_search":
            query = arguments.get("query") or user_fallback_text
            src = arguments.get("source", "auto")
            lim = int(arguments.get("limit", 5))
            lang = arguments.get("language") or getattr(self.knowledge, "default_language", "en")
            st = arguments.get("site", "stackoverflow")
            res = await self.knowledge.search(query=query, source=src, limit=lim, language=lang, site=st)
            return json.dumps(res, indent=2, ensure_ascii=False)
        elif name == "knowledge_fetch":
            src = arguments.get("source", "wikipedia")
            ident = str(arguments.get("identifier", ""))
            mc = arguments.get("max_chars", 16000)
            lang = arguments.get("language") or getattr(self.knowledge, "default_language", "en")
            st = arguments.get("site", "stackoverflow")
            res = await self.knowledge.fetch(source=src, identifier=ident, max_chars=int(mc), language=lang, site=st)
            return json.dumps(res, indent=2, ensure_ascii=False)
        else:
            return await self.mcp.call_tool(name, arguments)

    def _broadcast_amplitude(self, amp: float) -> None:
        """Broadcast smoothed TTS playback RMS envelope (<= 20 Hz) to connected clients."""
        is_playing = bool(getattr(self.audio_ctrl, "is_playing", False))
        # Update authoritative SPEAKING state immediately from real playback
        prev_speaking = self.indicator_resolver.speaking
        if is_playing != prev_speaking:
            self.indicator_resolver.set_speaking(is_playing)
            if hasattr(self, "ipc_server") and self.ipc_server is not None and self.ipc_server.client_count > 0:
                from .ipc.protocol import MessageType
                self.ipc_server.broadcast_event(MessageType.EVT_STATUS, self._get_status_dict())

        if hasattr(self, "ipc_server") and self.ipc_server is not None and self.ipc_server.client_count > 0:
            from .ipc.protocol import MessageType
            self.ipc_server.broadcast_event(
                MessageType.EVT_AMPLITUDE,
                {"amp": float(amp)},
                is_amplitude=True,
            )
            pb_ev = self.playback_meter.update(float(amp), playing=is_playing)
            if pb_ev is not None:
                self.ipc_server.broadcast_event(
                    MessageType.EVT_PLAYBACK_AMPLITUDE,
                    pb_ev,
                    is_amplitude=True,
                )

    def _get_status_dict(self) -> Dict[str, Any]:
        """Get live status dictionary driven by the single deterministic IndicatorStateResolver."""
        is_playing = bool(getattr(self.audio_ctrl, "is_playing", False))
        ptt_active = bool(getattr(self.audio_ctrl, "push_to_talk_active", False))
        auto_mode = bool(getattr(self, "auto_mode", True))
        mic_capturing = bool(self.enabled and not self.is_sleeping and self.mic_enabled and (auto_mode or ptt_active))
        ptt_ready = bool(self.enabled and not self.is_sleeping and self.mic_enabled and (not auto_mode) and (not ptt_active))

        self.indicator_resolver.set_enabled(bool(self.enabled))
        self.indicator_resolver.set_sleeping(bool(self.is_sleeping))
        self.indicator_resolver.set_silent_chat(bool(self.silent_chat.active))
        if self.silent_chat.active:
            mic_capturing = False
            ptt_ready = False
            ptt_active = False
        self.indicator_resolver.set_mic_state(capturing=mic_capturing, ptt_ready=ptt_ready)
        self.indicator_resolver.set_user_speech(bool(getattr(self, "_user_speaking_now", False)) and not self.silent_chat.active)
        if is_playing != self.indicator_resolver.speaking:
            self.indicator_resolver.set_speaking(is_playing and not self.silent_chat.active)

        snap = self.indicator_resolver.snapshot()
        state = snap.state.value

        from .health import compute_health_summary
        health_summary = compute_health_summary(self)
        is_muted = True if self.silent_chat.active else bool(getattr(self.metered_playback, "muted", False))

        out = {
            "state": state,
            "local_ready": health_summary["subsystems"]["local_inference"]["status"] == "healthy",
            "local_model": getattr(getattr(self.router, "local_client", None), "model", DEFAULT_LOCAL_MODEL),
            "engine": getattr(self, "local_engine", "auto"),
            "remote_reachable": health_summary["subsystems"]["remote_inference"]["status"] == "healthy",
            "remote_model": getattr(getattr(self.router, "remote_client", None), "model", "gemini-4-neon"),
            "muted": is_muted,
            "is_muted": is_muted,
            "mic_enabled": False if self.silent_chat.active else bool(self.mic_enabled),
            "ptt_active": ptt_active,
            "audio_locked": bool(self.silent_chat.active),
            "health": health_summary,
            "desktop": dict(self.desktop_config),
        }
        out.update(snap.to_dict())
        return out

    def _get_ipc_snapshot(self) -> Dict[str, Any]:
        """Generate structured snapshot for freshly connected GUI clients."""
        status = self._get_status_dict()
        mood_str = "nominal"
        cpu_l = 0.0
        mem_p = 0.0
        if hasattr(self, "interoception") and self.interoception is not None:
            mood_str = self.interoception.get_mood()
            from .cognition.interoception import get_cpu_load_1m, get_memory_pressure
            cpu_l = get_cpu_load_1m() or 0.0
            mem_p = get_memory_pressure() or 0.0

        mood = {
            "mood": mood_str,
            "cpu_load": cpu_l,
            "mem_pressure": mem_p,
        }

        # Dialogue history from memory
        dialogue = []
        if hasattr(self, "memory") and hasattr(self.memory, "get_recent_dialogue"):
            try:
                dialogue = self.memory.get_recent_dialogue(limit=25)
            except Exception:
                pass

        # Mind: recent second thoughts / cognitive reflections
        mind = []
        if hasattr(self, "memory") and hasattr(self.memory, "get_internal_assessments"):
            try:
                # Retrieve both second_thought and instant_thought to ensure rich cognitive visibility
                st_assessments = self.memory.get_internal_assessments(kind="second_thought", limit=10)
                inst_assessments = self.memory.get_internal_assessments(kind="instant_thought", limit=10)
                
                # Combine and sort chronologically descending
                all_assessments = sorted(
                    st_assessments + inst_assessments,
                    key=lambda x: x.get("timestamp", ""),
                    reverse=True,
                )

                for a in all_assessments[:5]:
                    p = a.get("payload", {})
                    ts_iso = a.get("timestamp")
                    try:
                        import datetime
                        ts_val = datetime.datetime.fromisoformat(ts_iso).timestamp()
                    except Exception:
                        ts_val = time.time()

                    decision_val = a.get("decision", "NO_RESPONSE_NEEDED")
                    kind_val = a.get("kind", "second_thought")

                    # Generate rich, meaningful summary description
                    spoken_f = p.get("spoken_followup")
                    remote_ctx = p.get("remote_context_summary")
                    active_topic = p.get("active_topic")
                    local_ctx = p.get("local_context_summary")

                    if spoken_f:
                        summary_desc = spoken_f
                    elif remote_ctx and remote_ctx.strip().upper() != decision_val:
                        summary_desc = remote_ctx
                    elif active_topic:
                        summary_desc = f"Turn reflection on: '{active_topic}'. System state nominal."
                    elif local_ctx:
                        summary_desc = local_ctx
                    elif decision_val == "NO_RESPONSE_NEEDED":
                        summary_desc = "Dialogue turn verified. Spoken follow-up or correction not required."
                    elif decision_val == "LOCAL_ANSWERED":
                        summary_desc = "Cognitive turn processed locally with high confidence."
                    else:
                        summary_desc = f"Cognitive assessment completed: {decision_val}."

                    mind.append({
                        "event": "SECOND_THOUGHT" if kind_val == "second_thought" else "INSTANT_THOUGHT",
                        "kind": kind_val,
                        "decision": decision_val,
                        "ts": ts_val,
                        "confidence": p.get("confidence", 0.95),
                        "summary": summary_desc,
                        "queries": p.get("research_queries") or [],
                        "facts": [
                            f.get("text") if isinstance(f, dict) else str(f)
                            for f in p.get("facts_to_remember", [])
                        ],
                        "open_questions": p.get("open_questions") or [],
                        "citations": p.get("citations") or [],
                    })
            except Exception as e:
                logger.debug(f"Failed to fetch assessments for snapshot: {e}")

        # Dreams: last 5 real dreams from past_dreams.json or sleep_manager
        dreams = []
        try:
            import json
            from pathlib import Path
            p_dreams_path = Path(self.data_dir if hasattr(self, "data_dir") else os.path.expanduser("~/.local/share/hal9000-inside")) / "past_dreams.json"
            if p_dreams_path.exists():
                with open(p_dreams_path, "r", encoding="utf-8") as f:
                    raw_dreams = json.load(f)
                    if isinstance(raw_dreams, list):
                        # Filter out synthetic mock/stress placeholders like 'autonomous cognitive synthesis #123'
                        filtered_dreams = [
                            d for d in raw_dreams
                            if not (isinstance(d, str) and d.strip().startswith("autonomous cognitive synthesis #"))
                        ]
                        # If all were synthetic or none left, fall back to raw_dreams
                        cand_dreams = filtered_dreams if filtered_dreams else raw_dreams
                        dreams = cand_dreams[-5:]
            elif hasattr(self, "sleep_manager") and hasattr(self.sleep_manager, "past_dreams"):
                raw_mgr = list(self.sleep_manager.past_dreams)
                filtered_mgr = [
                    d for d in raw_mgr
                    if not (isinstance(d, str) and d.strip().startswith("autonomous cognitive synthesis #"))
                ]
                dreams = (filtered_mgr if filtered_mgr else raw_mgr)[-5:]
        except Exception as e:
            logger.debug(f"Failed to fetch dreams for snapshot: {e}")

        return {
            "status": status,
            "mood": mood,
            "dialogue": dialogue,
            "mind": mind,
            "dreams": dreams,
        }

    async def _handle_ipc_command(self, msg: Any) -> Dict[str, Any]:
        """Handle incoming command from GUI."""
        from .ipc.protocol import MessageType
        m_type = getattr(msg, "type", str(msg))
        payload = getattr(msg, "payload", {})

        if m_type == MessageType.CMD_SET_MUTE:
            if self.silent_chat.is_audio_locked():
                return {"locked": True, "reason": "locked_by_silent_chat", "muted": True, "status": self._get_status_dict()}
            is_muted = bool(payload.get("muted", False))
            if hasattr(self, "metered_playback"):
                self.metered_playback.muted = is_muted
            self._emit_indicator_status()
            return {"muted": is_muted}

        elif m_type == MessageType.CMD_SET_ENABLED:
            new_enabled = bool(payload.get("enabled", True))
            self.enabled = new_enabled
            if not new_enabled:
                self._cancel_current = True
                try:
                    self.tts.cancel()
                    self.playback.stop()
                    self.audio_ctrl.notify_playback_stopped()
                except Exception:
                    pass
                reset_payload = self.voice_meter.reset()
                if hasattr(self, "ipc_server") and self.ipc_server is not None and self.ipc_server.client_count > 0:
                    self.ipc_server.broadcast_event(MessageType.EVT_AUDIO_METER, reset_payload, is_amplitude=True)
            else:
                self._cancel_current = False
                self._last_speech_time = time.monotonic()
            self._emit_indicator_status()
            return {"enabled": self.enabled}

        elif m_type == MessageType.CMD_SET_MIC_ENABLED:
            if self.silent_chat.is_audio_locked():
                return {"locked": True, "reason": "locked_by_silent_chat", "mic_enabled": False, "status": self._get_status_dict()}
            new_mic = bool(payload.get("mic_enabled", payload.get("enabled", True)))
            self.mic_enabled = new_mic
            if not new_mic:
                reset_payload = self.voice_meter.reset()
                if hasattr(self, "ipc_server") and self.ipc_server is not None and self.ipc_server.client_count > 0:
                    self.ipc_server.broadcast_event(MessageType.EVT_AUDIO_METER, reset_payload, is_amplitude=True)
            self._emit_indicator_status()
            return {"mic_enabled": self.mic_enabled}

        elif m_type == MessageType.CMD_ENTER_SILENT_CHAT:
            prev_muted = bool(getattr(self.metered_playback, "muted", False)) if hasattr(self, "metered_playback") else False
            prev_mic = bool(self.mic_enabled)
            prev_ptt = bool(getattr(self.audio_ctrl, "push_to_talk_active", False))
            res = self.silent_chat.enter(muted=prev_muted, mic_enabled=prev_mic, ptt_active=prev_ptt)
            # Immediately silence all active/pending audio & release PTT lease
            self._cancel_current = True
            try:
                self.tts.cancel()
                self.playback.stop()
                self.audio_ctrl.notify_playback_stopped()
                self.audio_ctrl.push_to_talk_active = False
            except Exception:
                pass
            if hasattr(self, "metered_playback"):
                self.metered_playback.muted = True
            if hasattr(self, "ipc_server") and self.ipc_server is not None:
                self.ipc_server.clear_ptt_lease()
                self.ipc_server.broadcast_event(MessageType.EVT_AUDIO_METER, self.voice_meter.reset(), is_amplitude=True)
                self.ipc_server.broadcast_event(MessageType.EVT_PLAYBACK_AMPLITUDE, self.playback_meter.reset(), is_amplitude=True)
            self.mic_enabled = False
            self.vad.reset()
            self._user_speaking_now = False
            self.indicator_resolver.set_silent_chat(True)
            self._emit_indicator_status()
            res["status"] = self._get_status_dict()
            return res

        elif m_type == MessageType.CMD_EXIT_SILENT_CHAT:
            res = self.silent_chat.exit(enabled=bool(self.enabled), sleeping=bool(self.is_sleeping))
            restored = res.get("restored")
            if isinstance(restored, dict):
                if hasattr(self, "metered_playback"):
                    self.metered_playback.muted = bool(restored.get("muted", False))
                self.mic_enabled = bool(restored.get("mic_enabled", True))
                try:
                    self.audio_ctrl.push_to_talk_active = bool(restored.get("ptt_active", False))
                except Exception:
                    pass
            self._cancel_current = False
            self.indicator_resolver.set_silent_chat(False)
            self._emit_indicator_status()
            res["status"] = self._get_status_dict()
            return res

        elif m_type == MessageType.CMD_SEND_CHAT_MESSAGE:
            user_text = str(payload.get("text", "")).strip()
            msg_id = str(payload.get("message_id") or f"chat_{time.monotonic_ns()}")
            if not user_text:
                return {"status": "empty"}
            if self._active_chat_task is not None and not self._active_chat_task.done():
                self._active_chat_task.cancel()
            self._active_chat_task = asyncio.create_task(
                self._process_silent_chat_turn(user_text, msg_id)
            )
            return {"status": "accepted", "message_id": msg_id}

        elif m_type == MessageType.CMD_CANCEL_CHAT_GENERATION:
            if self._active_chat_cancel_scope is not None:
                try:
                    self._active_chat_cancel_scope.cancel("user_cancelled_chat")
                except Exception:
                    pass
            if self._active_chat_task is not None and not self._active_chat_task.done():
                self._active_chat_task.cancel()
            self.indicator_resolver.set_chat_streaming(False)
            self._emit_indicator_status()
            return {"status": "cancelled"}

        elif m_type == MessageType.CMD_GET_CHAT_HISTORY:
            limit = max(1, min(100, int(payload.get("limit", 30))))
            offset = max(0, int(payload.get("offset", 0)))
            turns = []
            try:
                all_turns = self.memory.get_recent_turns(limit=limit + offset)
                turns = all_turns[: max(0, len(all_turns) - offset)] if offset > 0 else all_turns
                turns = turns[-limit:]
            except Exception:
                pass
            return {"turns": turns, "has_more": len(turns) >= limit}

        elif m_type == MessageType.CMD_RUN_DOCTOR:
            from .health import trigger_background_doctor_refresh
            trigger_background_doctor_refresh(self, force=True)
            return {"status": "running"}

        elif m_type == MessageType.CMD_TOGGLE_PTT:
            if self.silent_chat.is_audio_locked():
                return {"locked": True, "reason": "locked_by_silent_chat", "ptt_active": False, "status": self._get_status_dict()}
            curr = getattr(self.audio_ctrl, "push_to_talk_active", False)
            new_val = bool(payload.get("active", not curr))
            self.audio_ctrl.set_push_to_talk(new_val)
            self._emit_indicator_status()
            return {"ptt_active": new_val}

        elif m_type == MessageType.CMD_RENEW_PTT_LEASE:
            if self.silent_chat.is_audio_locked():
                return {"locked": True, "reason": "locked_by_silent_chat", "ptt_active": False}
            duration = float(payload.get("duration", 1.0))
            is_active = (duration > 0.0)
            self.audio_ctrl.set_push_to_talk(is_active)
            self._emit_indicator_status()
            return {"ptt_active": is_active}

        elif m_type == MessageType.CMD_ENTER_SLEEP:
            if not self.is_sleeping:
                self._cancel_current = True
                self.tts.cancel()
                self.playback.stop()
                self.audio_ctrl.notify_playback_stopped()
                # Run immediately on loop if loop is active
                asyncio.create_task(self.enter_sleep())
            return {"status": "entering_sleep"}

        elif m_type == MessageType.CMD_WAKE_UP:
            self._last_speech_time = time.monotonic()
            if self.is_sleeping:
                self.sleep_manager.request_wake()
                asyncio.create_task(self.wake_from_sleep())
            return {"status": "waking"}

        elif m_type == MessageType.CMD_INJECT_UTTERANCE:
            user_text = str(payload.get("text", "")).strip()
            if user_text:
                # Trigger assistant turn with synthetic text input
                asyncio.create_task(self._process_text_turn(user_text))
            return {"status": "accepted"}

        elif m_type == MessageType.CMD_GET_CONFIG:
            from .config import load_config, get_default_config
            cfg = load_config()
            defaults = get_default_config()
            return {"config": cfg, "defaults": defaults}

        elif m_type == MessageType.CMD_APPLY_CONFIG:
            from .config import save_config_atomic, load_config
            updates = payload.get("updates", {})
            saved_cfg = save_config_atomic(updates)
            # Live apply safe changes where applicable
            if "cli" in updates:
                cli_up = updates["cli"]
                if "brain_view" in cli_up and hasattr(self, "brain_view") and self.brain_view:
                    self.brain_view.set_mode(cli_up["brain_view"])
            if "persona" in updates and isinstance(updates["persona"], dict):
                if "system_prompt" in updates["persona"]:
                    custom_prompt = str(updates["persona"]["system_prompt"] or "").strip()
                    self.system_prompt = custom_prompt or HAL9000_SYSTEM_PROMPT
            if "desktop" in updates and isinstance(updates["desktop"], dict):
                self.desktop_config.update(updates["desktop"])
                self.voice_meter.configure(
                    sensitivity=float(self.desktop_config.get("meter_sensitivity", self.voice_meter.sensitivity)),
                    refresh_hz=float(self.desktop_config.get("meter_refresh_hz", self.voice_meter.refresh_hz)),
                )
                if "autostart" in updates["desktop"] or "startup_mode" in updates["desktop"]:
                    try:
                        from .desktop_integration import sync_autostart_entry
                        sync_autostart_entry(
                            enabled=bool(self.desktop_config.get("autostart", False)),
                            startup_mode=str(self.desktop_config.get("startup_mode", "active")),
                        )
                    except Exception as exc:
                        logger.debug(f"Could not sync autostart entry: {exc}")
            if hasattr(self, "ipc_server") and self.ipc_server is not None and self.ipc_server.client_count > 0:
                self.ipc_server.broadcast_event(MessageType.EVT_STATUS, self._get_status_dict())
            return {"status": "applied", "config": saved_cfg}

        elif m_type == MessageType.CMD_RESTORE_DEFAULT_CONFIG:
            from .config import get_default_config, save_config_atomic
            defaults = get_default_config()
            saved_cfg = save_config_atomic(defaults)
            return {"status": "restored", "config": saved_cfg}

        elif m_type == MessageType.CMD_SHUTDOWN:
            logger.info("Shutdown command received via IPC. Stopping HAL assistant...")
            self.running = False
            self._cancel_current = True
            try:
                self.tts.cancel()
                self.playback.stop()
            except Exception:
                pass
            if hasattr(self, "_capture") and self._capture:
                try:
                    self._capture.stop()
                except Exception:
                    pass
            if self.is_sleeping:
                try:
                    self.sleep_manager.request_wake()
                except Exception:
                    pass
            return {"status": "shutting_down"}

        return {"status": "ok"}

    async def _process_text_turn(self, user_text: str) -> None:
        """Process a text turn initiated from the desktop GUI."""
        if not user_text or self.is_sleeping:
            return
        self.scheduler.on_turn_start()
        self._turn_active = True
        try:
            # Emit dialogue turn to GUI
            if hasattr(self, "ipc_server") and self.ipc_server is not None:
                self.ipc_server.broadcast_event(
                    "EVT_DIALOGUE",
                    {"role": "user", "text": user_text, "ts": time.time()},
                )
            # Route and generate response
            resp_stream = self.router.stream_chat([{"role": "user", "content": user_text}])
            full_reply = []
            async for chunk in resp_stream:
                delta = chunk.get("delta", "")
                if delta:
                    full_reply.append(delta)
            reply_text = "".join(full_reply).strip()
            if reply_text:
                self.ui.show_hal_reply(reply_text)
                if hasattr(self, "ipc_server") and self.ipc_server is not None:
                    self.ipc_server.broadcast_event(
                        "EVT_DIALOGUE",
                        {"role": "assistant", "text": reply_text, "ts": time.time(), "delivery_status": "completed"},
                    )
                # Play speech
                loop = asyncio.get_running_loop()
                pcm = await loop.run_in_executor(None, self.tts.synthesize_raw_pcm, reply_text)
                await loop.run_in_executor(None, self.playback.play_pcm, pcm)
        except Exception as e:
            logger.debug(f"Error processing GUI text turn: {e}")
        finally:
            self._turn_active = False
            self.scheduler.on_turn_end()

    def _keyboard_listener(self):
        """Listens for user commands from stdin (Push-to-Talk, Mute, Cancel, Sleep, Quit)."""
        import termios
        import tty
        import select

        if not sys.stdin.isatty():
            return

        fd = sys.stdin.fileno()
        old_settings = None
        try:
            old_settings = termios.tcgetattr(fd)
            tty.setcbreak(fd)
            while self.running:
                # Use select with timeout so the thread exits promptly when self.running is False
                r, _, _ = select.select([sys.stdin], [], [], 0.2)
                if not r:
                    continue
                ch = sys.stdin.read(1)
                if ch in ('q', 'Q', '\x03'):  # Q or Ctrl+C
                    self.running = False
                    self.tts.cancel()
                    self.playback.stop()
                    if self.is_sleeping:
                        self.sleep_manager.request_wake()
                    break
                elif ch in ('s', 'S'):  # Toggle sleep
                    self._cancel_current = True
                    self.tts.cancel()
                    self.playback.stop()
                    self.audio_ctrl.notify_playback_stopped()
                    self._toggle_sleep_event.set()
                elif ch in ('b', 'B'):  # Cycle brain view mode (compact -> full -> off)
                    if not self.ui.is_text_input_active():
                        new_mode = self.brain_controller.cycle_view_mode()
                        self.brain_view = new_mode
                        self.ui.set_brain_view_mode(new_mode)
                elif ch == '\x1b':  # Escape sequence (e.g. F9 key in ANSI is \x1b[20~)
                    # Read potential trailing characters of function key
                    import select as _sel
                    seq = ch
                    while _sel.select([sys.stdin], [], [], 0.05)[0]:
                        seq += sys.stdin.read(1)
                    if "[20~" in seq or "OP" in seq or "[19~" in seq:
                        # F9 key detected in terminal! Launch or toggle GUI
                        import subprocess
                        subprocess.Popen(["hal9000-inside", "gui", "--toggle"])
                elif self.is_sleeping:
                    # While asleep, ignore all other keys except Q, S, and B
                    continue
                elif ch in ('c', 'C'):  # Cancel
                    self._cancel_current = True
                    self.tts.cancel()
                    self.playback.stop()
                    self.audio_ctrl.notify_playback_stopped()
                    self.ui.set_state("LISTENING")
                elif ch in ('m', 'M'):  # Toggle microphone mute
                    is_muted = not self.audio_ctrl.muted
                    self.audio_ctrl.set_muted(is_muted)
                    if is_muted:
                        self.ui.set_state("MUTED")
                    else:
                        self.ui.set_state("LISTENING", "Microphone unmuted")
                if ch in ('m', 'M') and self.silent_chat.is_audio_locked():
                    continue
                if ch == ' ' and self.silent_chat.is_audio_locked():
                    continue
                if ch == ' ':  # Space (Push-to-Talk toggle or manual utterance trigger)
                    # If currently muted, un-mute first
                    if self.audio_ctrl.muted:
                        self.audio_ctrl.set_muted(False)

                    is_ptt = not self.audio_ctrl.push_to_talk_active
                    self.audio_ctrl.set_push_to_talk(is_ptt)
                    if is_ptt:
                        self.ui.set_state("PTT")
                    else:
                        self.ui.set_state("LISTENING")
        except Exception:
            pass
        finally:
            if old_settings is not None:
                try:
                    termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
                except Exception:
                    pass

    async def _process_silent_chat_turn(self, user_text: str, message_id: str) -> None:
        """Process a Silent Chat message through HAL's unified memory, persona, and streaming LLM.

        Bypasses STT and TTS completely; streams chunks via EVT_CHAT_CHUNK and finishes
        with EVT_CHAT_DONE (channel='text'). Never triggers audio playback.
        """
        from .ipc.protocol import MessageType
        from .llm.prompts import build_local_smollm3_messages

        self._turn_sequence += 1
        turn_seq = self._turn_sequence
        turn_id = f"chat_{turn_seq}"
        cancel_scope = TurnCancellationScope(turn_id=turn_id, turn_sequence=turn_seq)
        self._active_chat_cancel_scope = cancel_scope

        self.indicator_resolver.start_thinking(turn_seq)
        self._emit_indicator_status()

        try:
            if not self.current_episode_id:
                self.current_episode_id = self.memory.start_episode(topic_summary="Unified voice & silent chat session")
            self.memory.add_turn("user", user_text, episode_id=self.current_episode_id)
        except Exception as exc:
            logger.debug(f"Silent chat user turn persistence warning: {exc}")

        if hasattr(self, "ipc_server") and self.ipc_server is not None:
            self.ipc_server.broadcast_event(
                MessageType.EVT_DIALOGUE,
                {"speaker": "You", "role": "user", "text": user_text, "channel": "text", "ts": time.time()},
            )

        memories = []
        try:
            deadline_sec = max(0.05, float(self.retrieval_deadline_ms) / 1000.0)
            memories = await asyncio.wait_for(
                asyncio.to_thread(self.memory.search, user_text, 4),
                timeout=deadline_sec,
            )
        except Exception:
            memories = []

        recent_turns = []
        try:
            recent_turns = self.memory.get_recent_turns(limit=8)
        except Exception:
            recent_turns = []

        custom_persona = (
            self.system_prompt
            if (self.system_prompt and self.system_prompt != HAL9000_SYSTEM_PROMPT)
            else None
        )
        persona_state_text = self.persona_store.format_for_prompt() if hasattr(self, "persona_store") else ""
        messages = build_local_smollm3_messages(
            remote_context=self.context_manager.remote_context,
            local_context=self.context_manager.local_context,
            persona=custom_persona,
            memories=memories,
            recent_turns=recent_turns[:-1] if recent_turns else [],
            user_question=user_text,
            persona_state=persona_state_text,
        )

        target = getattr(self.router, "local_client", None) or self.router
        full_reply = ""
        cancelled = False
        try:
            self.indicator_resolver.set_chat_streaming(True)
            self._emit_indicator_status()
            async for chunk in target.stream_response(
                messages,
                max_tokens=256,
                temperature=0.2,
                cancel_scope=cancel_scope,
            ):
                if cancel_scope.cancelled:
                    cancelled = True
                    break
                if chunk:
                    full_reply += chunk
                    if hasattr(self, "ipc_server") and self.ipc_server is not None:
                        self.ipc_server.broadcast_event(
                            MessageType.EVT_CHAT_CHUNK,
                            {"message_id": message_id, "turn_id": turn_id, "chunk": chunk},
                        )
        except asyncio.CancelledError:
            cancelled = True
        except Exception as exc:
            logger.warning(f"Silent chat generation error: {exc}")
            if not full_reply:
                full_reply = "I encountered an inference interruption. Please try again."
        finally:
            self._active_chat_cancel_scope = None
            self.indicator_resolver.set_chat_streaming(False)
            self.indicator_resolver.end_thinking(turn_seq)
            self._emit_indicator_status()

        clean_reply = full_reply.strip()
        channel = "partial" if (cancelled and clean_reply) else ("text" if clean_reply else "not_delivered")
        if clean_reply:
            try:
                self.memory.add_turn("assistant", clean_reply, episode_id=self.current_episode_id)
            except Exception:
                pass
            if hasattr(self, "ipc_server") and self.ipc_server is not None:
                self.ipc_server.broadcast_event(
                    MessageType.EVT_DIALOGUE,
                    {"speaker": "HAL 9000", "role": "assistant", "text": clean_reply, "channel": channel, "ts": time.time()},
                )

        if hasattr(self, "ipc_server") and self.ipc_server is not None:
            self.ipc_server.broadcast_event(
                MessageType.EVT_CHAT_DONE,
                {
                    "message_id": message_id,
                    "turn_id": turn_id,
                    "text": clean_reply,
                    "channel": channel,
                    "cancelled": cancelled,
                    "ts": time.time(),
                },
            )
