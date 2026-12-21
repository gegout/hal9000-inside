"""Extracted cohesive subsystem module for HAL 9000 Assistant (Run C modularization)."""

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

from hal9000_inside.llm import (
    LLMClient,
    LLMRouter,
    HAL9000_SYSTEM_PROMPT,
    load_system_prompt,
    build_conversation_messages,
)
from hal9000_inside.llm.client import DEFAULT_MODEL
from hal9000_inside.llm.router import DEFAULT_LOCAL_ENDPOINT, DEFAULT_LOCAL_MODEL
from hal9000_inside.ipc.protocol import MessageType
from hal9000_inside.cognition import (
    BackgroundJob,
    PendingTurnAssessment,
)
from hal9000_inside.tts import (
    TurnCancellationScope,
    TurnDeliveryReport,
    TurnStageTimings,
)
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
from hal9000_inside.task_ledger import TaskExecutionStatus, TaskDeliveryStatus
from hal9000_inside.logging_config import log_dialogue_turn

logger = logging.getLogger("hal9000_inside.assistant")

def get_status_dict(self) -> Dict[str, Any]:
    """Get live status dictionary driven by the single deterministic IndicatorStateResolver."""
    is_playing = bool(getattr(self.audio_ctrl, "is_playing", False))
    auto_mode = bool(getattr(self, "auto_mode", True))
    mic_capturing = bool(self.enabled and not self.is_sleeping and self.mic_enabled and auto_mode)

    self.indicator_resolver.set_enabled(bool(self.enabled))
    self.indicator_resolver.set_sleeping(bool(self.is_sleeping))
    self.indicator_resolver.set_silent_chat(bool(self.silent_chat.active))
    if self.silent_chat.active:
        mic_capturing = False
    self.indicator_resolver.set_mic_state(capturing=mic_capturing)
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
        "audio_locked": bool(self.silent_chat.active),
        "health": health_summary,
        "desktop": dict(self.desktop_config),
    }
    out.update(snap.to_dict())
    return out


def get_ipc_snapshot(self) -> Dict[str, Any]:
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


async def handle_ipc_command(self, msg: Any) -> Dict[str, Any]:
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

    elif m_type == MessageType.CMD_STOP_SPEAKING:
        abort_ns = self.abort_active_speech("manual_stop_speaking")
        self._last_speech_time = time.monotonic()
        self.indicator_resolver.set_speaking(False)
        if hasattr(self, "ipc_server") and self.ipc_server is not None:
            self.ipc_server.broadcast_event(
                MessageType.EVT_PLAYBACK_AMPLITUDE,
                self.playback_meter.reset(),
                is_amplitude=True,
            )
        self._emit_indicator_status()
        return {"status": "stopped", "abort_ns": abort_ns}

    elif m_type == MessageType.CMD_SET_ENABLED:
        new_enabled = bool(payload.get("enabled", True))
        self._apply_enabled_state(new_enabled)
        return {"enabled": self.enabled, "status": self._get_status_dict()}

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
        if not self.enabled:
            return {"silent_chat_active": False, "reason": "disabled", "status": self._get_status_dict()}
        # Silent Chat mode requires HAL 9000 to be awake (not sleeping)
        if self.is_sleeping:
            self.is_sleeping = False
            try:
                self.sleep_manager.request_wake()
            except Exception:
                pass
            self.indicator_resolver.set_sleeping(False)
        prev_muted = bool(getattr(self.metered_playback, "muted", False)) if hasattr(self, "metered_playback") else False
        prev_mic = bool(self.mic_enabled)
        res = self.silent_chat.enter(muted=prev_muted, mic_enabled=prev_mic)
        # Immediately silence all active/pending audio
        self._cancel_current = True
        try:
            self.tts.cancel()
            self.playback.stop()
            self.audio_ctrl.notify_playback_stopped()
        except Exception:
            pass
        if hasattr(self, "metered_playback"):
            self.metered_playback.muted = True
        if hasattr(self, "ipc_server") and self.ipc_server is not None:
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
        return {"turns": turns, "has_more": len(turns) >= limit, "offset": offset}

    elif m_type == MessageType.CMD_RUN_DOCTOR:
        from .health import trigger_background_doctor_refresh
        trigger_background_doctor_refresh(self, force=True)
        return {"status": "running"}

    elif m_type == MessageType.CMD_ENTER_SLEEP:
        if self.silent_chat.active:
            return {"locked": True, "reason": "locked_by_silent_chat", "is_sleeping": False, "status": self._get_status_dict()}
        if not self.is_sleeping:
            self._cancel_current = True
            self.tts.cancel()
            self.playback.stop()
            self.audio_ctrl.notify_playback_stopped()
            # Run immediately on loop if loop is active
            asyncio.create_task(self.enter_sleep(force=True))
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
        if "engine.web_search" in updates or ("engine" in updates and isinstance(updates.get("engine"), dict) and "web_search" in updates["engine"]):
            try:
                from .web_search import build_web_search_router
                self.config = saved_cfg
                self.web_search = build_web_search_router(saved_cfg)
                if hasattr(self, "second_thought") and self.second_thought is not None:
                    self.second_thought.web_search = self.web_search
            except Exception as ws_exc:
                logger.debug(f"Web search live reload warning: {ws_exc}")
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


async def process_text_turn(self, user_text: str) -> None:
    """Process a text turn initiated from the desktop GUI."""
    if not user_text:
        return
    if getattr(self, "is_sleeping", False):
        try:
            self.sleep_manager.request_wake()
            await self.wake_from_sleep()
        except Exception as exc:
            logger.debug(f"Could not wake HAL for GUI text turn: {exc}")
    self.scheduler.on_turn_start()
    self._turn_active = True
    try:
        from .llm.prompts import build_conversation_messages

        # Emit dialogue turn to GUI
        if hasattr(self, "ipc_server") and self.ipc_server is not None:
            self.ipc_server.broadcast_event(
                "EVT_DIALOGUE",
                {"role": "user", "text": user_text, "ts": time.time()},
            )

        try:
            if not self.current_episode_id:
                self.current_episode_id = self.memory.start_episode(topic_summary="Unified voice & chat session")
            self.memory.record_turn("user", user_text, session_id=self.current_episode_id or "default")
        except Exception as exc:
            logger.debug(f"GUI text turn user persistence warning: {exc}")

        recent_turns = []
        try:
            recent_turns = await asyncio.to_thread(self.memory.get_recent_turns, 8)
            if recent_turns and recent_turns[-1].get("role") == "user" and recent_turns[-1].get("content", "").strip() == user_text:
                recent_turns = recent_turns[:-1]
        except Exception:
            pass

        messages = build_conversation_messages(
            remote_context=self.context_manager.remote_context,
            local_context=self.context_manager.local_context,
            recent_turns=recent_turns,
            user_question=user_text,
            kv_cache_friendly=True,
            silent_chat=bool(self.silent_chat.active),
        )

        from hal9000_inside.cognition.mcp_routing import handle_mcp_routing_command
        avail_mcp = list(getattr(getattr(self, "mcp", None), "_sessions", {}).keys())
        routing_reply = handle_mcp_routing_command(user_text, self.memory, available_servers=avail_mcp)
        if routing_reply:
            reply_text = routing_reply
        else:
            # Route and generate response via LLMRouter.stream_response (with generate fallback)
            target = (
                self.router
                if hasattr(self.router, "stream_response")
                else (getattr(self.router, "local_client", None) or self.router)
            )
            full_reply: List[str] = []
            async for chunk in target.stream_response(messages, max_tokens=512, temperature=0.2):
                if chunk:
                    full_reply.append(str(chunk))
            reply_text = "".join(full_reply).strip()
            if not reply_text and hasattr(self.router, "generate"):
                res, _, _ = await self.router.generate(messages, max_tokens=512, temperature=0.2)
                reply_text = str(res.get("content", "") if isinstance(res, dict) else (res or "")).strip()
            if not reply_text:
                reply_text = "I encountered an inference interruption. Please try again."

        try:
            self.memory.record_turn("assistant", reply_text, session_id=self.current_episode_id or "default")
        except Exception as exc:
            logger.debug(f"GUI text turn assistant persistence warning: {exc}")

        self.ui.show_hal_reply(reply_text)
        if hasattr(self, "ipc_server") and self.ipc_server is not None:
            self.ipc_server.broadcast_event(
                "EVT_DIALOGUE",
                {"role": "assistant", "text": reply_text, "ts": time.time(), "delivery_status": "completed"},
            )
        # Play speech only in Vocal mode
        if not self.silent_chat.active:
            loop = asyncio.get_running_loop()
            pcm = await loop.run_in_executor(None, self.tts.synthesize_raw_pcm, reply_text)
            await loop.run_in_executor(None, self.playback.play_pcm, pcm)
    except Exception as e:
        logger.warning(f"Error processing GUI text turn: {e}")
        fallback = "I encountered an error while generating a response. Please try again."
        if hasattr(self, "ipc_server") and self.ipc_server is not None:
            self.ipc_server.broadcast_event(
                "EVT_DIALOGUE",
                {"role": "assistant", "text": fallback, "ts": time.time(), "delivery_status": "completed"},
            )
    finally:
        self._turn_active = False
        self.scheduler.on_turn_end()


async def process_silent_chat_turn(self, user_text: str, message_id: str) -> None:
    """Process a Silent Chat message through HAL's unified memory, persona, and streaming LLM.

    Bypasses STT and TTS completely; streams chunks via EVT_CHAT_CHUNK and finishes
    with EVT_CHAT_DONE (channel='text'). Never triggers audio playback.
    """
    from .ipc.protocol import MessageType
    from .llm.prompts import build_conversation_messages

    self._turn_sequence += 1
    turn_seq = self._turn_sequence
    turn_id = f"chat_{turn_seq}"
    cancel_scope = TurnCancellationScope(turn_id=turn_id, turn_sequence=turn_seq)
    self._active_chat_cancel_scope = cancel_scope

    self.indicator_resolver.start_thinking(turn_seq)
    self._emit_indicator_status()

    full_reply = ""
    cancelled = False
    try:
        if getattr(self, "is_sleeping", False):
            try:
                self.sleep_manager.request_wake()
                await self.wake_from_sleep()
            except Exception as exc:
                logger.debug(f"Silent chat wake warning: {exc}")

        try:
            if not self.current_episode_id:
                self.current_episode_id = self.memory.start_episode(topic_summary="Unified voice & silent chat session")
            self.memory.record_turn("user", user_text, session_id=self.current_episode_id or "default")
        except Exception as exc:
            logger.debug(f"Silent chat user turn persistence warning: {exc}")
        log_dialogue_turn("user", user_text, status="silent_chat")

        if hasattr(self, "ipc_server") and self.ipc_server is not None:
            self.ipc_server.broadcast_event(
                MessageType.EVT_DIALOGUE,
                {"speaker": "You", "role": "user", "text": user_text, "channel": "text", "ts": time.time()},
            )

        from hal9000_inside.cognition.mcp_routing import handle_mcp_routing_command
        avail_mcp = list(getattr(getattr(self, "mcp", None), "_sessions", {}).keys())
        routing_reply = handle_mcp_routing_command(user_text, self.memory, available_servers=avail_mcp)
        if routing_reply:
            full_reply = routing_reply
            if hasattr(self, "ipc_server") and self.ipc_server is not None:
                self.ipc_server.broadcast_event(
                    MessageType.EVT_CHAT_CHUNK,
                    {"message_id": message_id, "turn_id": turn_id, "chunk": routing_reply},
                )
        else:
            async def _sc_search():
                try:
                    deadline_sec = max(0.05, float(self.retrieval_deadline_ms) / 1000.0)
                    return await asyncio.wait_for(
                        asyncio.to_thread(self.memory.search, user_text, 4),
                        timeout=deadline_sec,
                    )
                except Exception:
                    return []

            async def _sc_recent():
                try:
                    return await asyncio.to_thread(self.memory.get_recent_turns, 8)
                except Exception:
                    return []

            memories, recent_turns = await asyncio.gather(_sc_search(), _sc_recent())

            history_turns = recent_turns
            if (
                history_turns
                and history_turns[-1].get("role") == "user"
                and history_turns[-1].get("content", "").strip() == user_text
            ):
                history_turns = history_turns[:-1]

            custom_persona = (
                self.system_prompt
                if (
                    self.system_prompt
                    and self.system_prompt != HAL9000_SYSTEM_PROMPT
                    and "spoken sentences" not in self.system_prompt.lower()
                )
                else None
            )
            persona_state_text = self.persona_store.format_for_prompt() if hasattr(self, "persona_store") else ""
            sc_research_note: Optional[str] = None
            sc_evidence: List[Dict[str, Any]] = []
            try:
                from hal9000_inside.llm.turn_context import classify_conversational_purpose, determine_research_need
                from hal9000_inside.turn_pipeline import (
                    _consume_pending_web_search_offer,
                    _run_foreground_knowledge_precheck,
                )
                sc_confirmed_offer = _consume_pending_web_search_offer(self, user_text)
                sc_purpose = classify_conversational_purpose(user_text)
                if (
                    not getattr(self, "local_only", False)
                    and (sc_confirmed_offer or determine_research_need(user_text, sc_purpose))
                    and (getattr(self, "web_search", None) is not None or getattr(self, "knowledge", None) is not None)
                ):
                    eff_sc_query = f"Search the Internet for {sc_confirmed_offer}" if sc_confirmed_offer else user_text
                    sc_research_note, _sc_found = await _run_foreground_knowledge_precheck(
                        self,
                        eff_sc_query,
                        current_task=None,
                        timeout_s=5.0,
                        resolved_query_text=eff_sc_query,
                    )
                    sc_evidence = list(getattr(self, "_last_turn_evidence", []) or [])
            except Exception as sc_search_exc:
                logger.debug(f"Silent chat web/knowledge search warning: {sc_search_exc}")

            messages = build_conversation_messages(
                remote_context=self.context_manager.remote_context,
                local_context=self.context_manager.local_context,
                persona=custom_persona,
                memories=memories,
                recent_turns=history_turns,
                user_question=user_text,
                research_status_note=sc_research_note,
                persona_state=persona_state_text,
                kv_cache_friendly=True,
                silent_chat=True,
            )

            target = (
                self.router
                if hasattr(self.router, "stream_response")
                else (getattr(self.router, "local_client", None) or self.router)
            )
            self.indicator_resolver.set_chat_streaming(True)
            self._emit_indicator_status()
            async for chunk in target.stream_response(
                messages,
                max_tokens=1024,
                temperature=0.2,
                cancel_scope=cancel_scope,
            ):
                if cancel_scope.is_cancelled:
                    cancelled = True
                    break
                if chunk:
                    full_reply += chunk
                    if hasattr(self, "ipc_server") and self.ipc_server is not None:
                        self.ipc_server.broadcast_event(
                            MessageType.EVT_CHAT_CHUNK,
                            {"message_id": message_id, "turn_id": turn_id, "chunk": chunk},
                        )
            if cancel_scope.is_cancelled:
                cancelled = True

            # Non-streaming fallback if stream_response yielded empty without cancellation
            if not full_reply.strip() and not cancelled and hasattr(self.router, "generate"):
                try:
                    res, _, _ = await self.router.generate(messages, max_tokens=1024, temperature=0.2)
                    fallback_text = str(res.get("content", "") if isinstance(res, dict) else (res or "")).strip()
                    if fallback_text:
                        full_reply = fallback_text
                        if hasattr(self, "ipc_server") and self.ipc_server is not None:
                            self.ipc_server.broadcast_event(
                                MessageType.EVT_CHAT_CHUNK,
                                {"message_id": message_id, "turn_id": turn_id, "chunk": fallback_text},
                            )
                except Exception as gen_exc:
                    logger.warning(f"Silent chat non-streaming fallback error: {gen_exc}")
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
    had_model_reply = bool(clean_reply)
    sc_evidence_out = list(locals().get("sc_evidence") or [])
    if clean_reply and not sc_evidence_out and not getattr(self, "local_only", False):
        try:
            from hal9000_inside.turn_pipeline import _reply_expresses_inability, _reply_offers_web_search
            if _reply_offers_web_search(clean_reply) or _reply_expresses_inability(clean_reply):
                self._pending_web_search_offer = {"query": user_text, "ts": time.monotonic()}
        except Exception:
            pass
    channel = "partial" if (cancelled and had_model_reply) else ("text" if had_model_reply else "not_delivered")
    if clean_reply:
        try:
            self.memory.record_turn(
                "assistant",
                clean_reply,
                session_id=self.current_episode_id or "default",
                delivery_status="interrupted" if cancelled else "completed",
                turn_id=turn_id,
            )
        except Exception as exc:
            logger.debug(f"Silent chat assistant turn persistence warning: {exc}")
        log_dialogue_turn("hal 9000", clean_reply, status=f"silent_chat:{channel}")
        if hasattr(self, "ipc_server") and self.ipc_server is not None:
            self.ipc_server.broadcast_event(
                MessageType.EVT_DIALOGUE,
                {
                    "speaker": "HAL 9000",
                    "role": "assistant",
                    "text": clean_reply,
                    "channel": channel,
                    "evidence": sc_evidence_out,
                    "ts": time.time(),
                },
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
                "evidence": sc_evidence_out,
                "ts": time.time(),
            },
        )


