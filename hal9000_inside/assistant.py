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
    build_conversation_messages,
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

        from .web_search import build_web_search_router
        self.web_search = build_web_search_router(self.config)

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
            web_search=self.web_search,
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
        """Non-blocking warmup of local LLM, E5 embedder, Piper TTS, and Parakeet STT to eliminate Turn 1 cold-start."""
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
            if self.memory is not None and hasattr(self.memory, "encode_query_cached"):
                await asyncio.to_thread(self.memory.encode_query_cached, "warmup")
        except Exception as exc:
            logger.debug(f"E5 embedder warmup skipped: {exc}")
        try:
            if self.tts is not None and hasattr(self.tts, "synthesize_pcm"):
                await asyncio.to_thread(self.tts.synthesize_pcm, "Ready.")
        except Exception as exc:
            logger.debug(f"Piper TTS warmup skipped: {exc}")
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

        # Interactive controls are owned by the desktop UI panels and GNOME top-bar extension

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
        active_turn_task: Optional[asyncio.Task[Any]] = None

        async def _watch_config_file() -> None:
            """Poll config.toml every 2s and cleanly restart HAL 9000 when modified."""
            from .config import CONFIG_PATH
            try:
                last_mtime = os.path.getmtime(CONFIG_PATH) if os.path.isfile(CONFIG_PATH) else None
            except OSError:
                last_mtime = None
            while self.running:
                await asyncio.sleep(2.0)
                if not self.running:
                    break
                try:
                    cur_mtime = os.path.getmtime(CONFIG_PATH) if os.path.isfile(CONFIG_PATH) else None
                except OSError:
                    continue
                if cur_mtime is not None and last_mtime is not None and cur_mtime != last_mtime:
                    logger.info("Configuration file changed (%s); waiting for idle boundary to restart HAL 9000...", CONFIG_PATH)
                    deadline = time.monotonic() + 10.0
                    while time.monotonic() < deadline and (
                        self._turn_active
                        or self.audio_controller.is_playing
                        or self.vad.is_speaking
                    ):
                        await asyncio.sleep(0.2)
                    logger.info("Restarting HAL 9000 to apply updated configuration...")
                    self.running = False
                    try:
                        capture.stop()
                    except Exception:
                        pass
                    try:
                        if self.ipc_server is not None:
                            self.ipc_server.stop()
                    except Exception:
                        pass
                    os.execv(sys.executable, [sys.executable, *sys.argv])
                last_mtime = cur_mtime

        config_watch_task = asyncio.create_task(_watch_config_file())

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
                    current_audio_buffer.clear()
                    preroll_buffer.clear()
                    self.vad.reset()
                    self._user_speaking_now = False
                    continue

                is_speaking, utterance_finished, energy = self.vad.process_frame(frame)
                self._user_speaking_now = is_speaking

                # Show live compact status line & emit normalized 10-15 Hz voice meter over IPC
                now = time.monotonic()
                if now - last_meter_update > 0.07:
                    extra_tag = ""
                    if self.audio_ctrl.muted:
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
                    # Trim excess trailing VAD silence (keep 90ms tail) so STT doesn't encode dead silence
                    trim_frames = max(0, getattr(self.vad, "min_silence_frames", 0) - 3)
                    trim_bytes = trim_frames * getattr(self.vad, "frame_samples", 480) * 2
                    if trim_bytes > 0 and len(current_audio_buffer) - trim_bytes > 16000 * 2 * 0.35:
                        audio_to_transcribe = bytes(current_audio_buffer[:-trim_bytes])
                    else:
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
            config_watch_task.cancel()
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
        if self._user_speaking_now or self.vad.is_speaking:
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
        show_first_sentence: bool = True,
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
                proposed_text=clean,
                delivered_text=clean,
                delivery_status="completed" if clean else "unspoken",
                interrupted=False,
                segments=[],
                timings=TurnStageTimings(
                    turn_id=turn_id,
                    user_speech_end_ns=user_speech_end_ns or time.monotonic_ns(),
                ),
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
                on_sentence_ready=(
                    (lambda idx, sent: self.ui.show_hal_reply(sent) if idx == 0 else None)
                    if show_first_sentence
                    else None
                ),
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
            clean_note = (spoken_text or "").strip()
            if clean_note:
                self._pending_second_thought_learning = clean_note[:280]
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
            show_first_sentence=False,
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
        """Deliver explicitly owed research/pending work at a safe boundary when spoken follow-ups are enabled.

        When ``second_thought_spoken_followups`` is False, background research (Tavily, Wikipedia,
        Cognition, etc.) never interrupts the user vocally; instead its summary stays in
        ``remote_context`` so HAL can mention what it learned naturally on the next turn.
        """
        if not self.second_thought_spoken_followups:
            clean_note = (spoken_text or "").strip()
            if clean_note:
                self._pending_second_thought_learning = clean_note[:280]
            return False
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
            show_first_sentence=False,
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
        from hal9000_inside.turn_pipeline import handle_turn_inner
        return await handle_turn_inner(self, pcm_data, user_speech_end_ns, current_turn_seq)

    def _enqueue_post_turn_cognition(self, user_text: str, hal_reply: str):
        from hal9000_inside.turn_pipeline import enqueue_post_turn_cognition
        return enqueue_post_turn_cognition(self, user_text, hal_reply)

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

    async def enter_sleep(self, *, force: bool = False):
        """Enter sleep mode: mute mic, cancel TTS, stop VAD processing, launch sleep background task."""
        if self.is_sleeping or self.silent_chat.active:
            return
        if not force and (self._turn_active or self.audio_ctrl.is_playing):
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
        from hal9000_inside.turn_pipeline import execute_tool_inner
        return await execute_tool_inner(self, name, arguments, user_fallback_text)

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
        from hal9000_inside.ipc_handlers import get_status_dict
        return get_status_dict(self)

    def _get_ipc_snapshot(self) -> Dict[str, Any]:
        from hal9000_inside.ipc_handlers import get_ipc_snapshot
        return get_ipc_snapshot(self)

    async def _handle_ipc_command(self, msg: Any) -> Dict[str, Any]:
        from hal9000_inside.ipc_handlers import handle_ipc_command
        return await handle_ipc_command(self, msg)

    async def _process_text_turn(self, user_text: str) -> None:
        from hal9000_inside.ipc_handlers import process_text_turn
        return await process_text_turn(self, user_text)

    def _apply_enabled_state(self, new_enabled: bool) -> None:
        """Enable or disable HAL 9000 cleanly across both Silent Chat and Vocal modes."""
        from .ipc.protocol import MessageType

        self.enabled = bool(new_enabled)
        if not self.enabled:
            if self.silent_chat.active:
                res = self.silent_chat.exit(enabled=False, sleeping=bool(self.is_sleeping))
                restored = res.get("restored")
                if isinstance(restored, dict):
                    if hasattr(self, "metered_playback"):
                        self.metered_playback.muted = bool(restored.get("muted", False))
                    self.mic_enabled = bool(restored.get("mic_enabled", True))
                self.indicator_resolver.set_silent_chat(False)
            if self._active_chat_cancel_scope is not None:
                try:
                    self._active_chat_cancel_scope.cancel("hal_disabled")
                except Exception:
                    pass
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

    async def _process_silent_chat_turn(self, user_text: str, message_id: str) -> None:
        from hal9000_inside.ipc_handlers import process_silent_chat_turn
        return await process_silent_chat_turn(self, user_text, message_id)
