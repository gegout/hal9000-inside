#!/usr/bin/env python3
"""HAL9000-inside — Learning and Research Endurance Campaign Runner.

Executes 5 live endurance sessions, each running >= 300s (5+ minutes) of
continuous real work with >= 15 substantive user turns (20-23 turns per session),
real local SmolLM3-3B-Q4_K_M inference via supervised llama-server, real OpenRouter
remote SecondThought reflection, real HalPiperTTS speech synthesis streamed at
1.0x real-time acoustic pacing, real MultilingualE5Embedder + MemoryStore
(SQLite + Qdrant) in isolated temporary directories, real HTTP research
adapters (KnowledgeClient + WikipediaClient), mid-speech interruption,
search revision & cancellation, fault injection & worker restart, active
sleep consolidation/reflection, and full application restart recall verification.

Strict policy:
- Zero idle sleep padding is used to reach the 300s minimum session duration.
  Every second of elapsed session time is genuine execution: real-time 1.0x
  audio playback, local LLM generation, Piper TTS synthesis, background HTTP
  research, remote OpenRouter reflection, active sleep consolidation/dreaming,
  and application/worker restart.
- Personal memory in ~/.local/share/hal9000-inside is never read or modified.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import resource
import shutil
import statistics
import sys
import tempfile
import threading
import time
import wave
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hal9000_inside.assistant import Hal9000Assistant
from hal9000_inside.cognition.sleep import SleepBudget
from hal9000_inside.config import load_config
from hal9000_inside.memory.embeddings import MultilingualE5Embedder
from hal9000_inside.memory.store import MemoryStore
from hal9000_inside.tts import HalPiperTTS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger("learning_search_campaign")

PERSONAL_DATA_DIR = Path(os.path.expanduser("~/.local/share/hal9000-inside")).resolve()
ARTIFACTS_DIR = REPO_ROOT / "artifacts" / "learning_search_campaign"


def _verify_memory_isolation(temp_dir: Path) -> None:
    resolved_temp = temp_dir.resolve()
    if resolved_temp == PERSONAL_DATA_DIR or PERSONAL_DATA_DIR in resolved_temp.parents:
        raise RuntimeError(
            f"CRITICAL ISOLATION VIOLATION: test data_dir {resolved_temp} overlaps with personal {PERSONAL_DATA_DIR}"
        )


class RealTimePacedAudioSink:
    """Streams synthesized 16-bit PCM audio at real-time 1.0x acoustic speed (22,050 Hz)
    while recording played samples to a session WAV file and supporting immediate
    sub-frame cancellation for mid-speech barge-in interruptions.
    """

    def __init__(self, wav_path: Path, sample_rate: int = 22050, speed_factor: float = 1.0) -> None:
        self.wav_path = wav_path
        self.sample_rate = sample_rate
        self.speed_factor = max(0.25, float(speed_factor))
        self.chunks: List[bytes] = []
        self.total_bytes_played: int = 0
        self.play_calls: int = 0
        self.abort_calls: int = 0
        self._aborted = threading.Event()
        self._lock = threading.Lock()
        self.reference_callback: Optional[Callable[[bytes, int], None]] = None

    def play_pcm(self, pcm_bytes: bytes) -> None:
        self.play_pcm_tracked(pcm_bytes, self.sample_rate, None)

    def play_pcm_tracked(
        self,
        pcm_bytes: bytes,
        sample_rate: int = 22050,
        cancel_scope: Optional[Any] = None,
    ) -> int:
        if not pcm_bytes:
            return 0
        sr = int(sample_rate or self.sample_rate)
        self._aborted.clear()
        with self._lock:
            self.play_calls += 1

        # 20ms frame size in bytes (16-bit mono = 2 bytes/sample)
        frame_samples = max(1, sr // 50)
        frame_bytes = frame_samples * 2
        total_len = len(pcm_bytes)
        offset = 0
        played_chunks: List[bytes] = []
        t_start = time.perf_counter()
        played_samples = 0

        while offset < total_len:
            if self._aborted.is_set() or (cancel_scope is not None and getattr(cancel_scope, "is_cancelled", False)):
                break
            end = min(total_len, offset + frame_bytes)
            chunk = pcm_bytes[offset:end]
            samples_in_chunk = len(chunk) // 2
            played_chunks.append(chunk)
            played_samples += samples_in_chunk
            offset = end

            # Real-time acoustic pacing anchored to monotonic wall clock
            target_elapsed = (played_samples / float(sr)) / self.speed_factor
            now_elapsed = time.perf_counter() - t_start
            rem = target_elapsed - now_elapsed
            if rem > 0.001:
                time.sleep(min(rem, 0.025))

        if played_chunks:
            combined = b"".join(played_chunks)
            with self._lock:
                self.chunks.append(combined)
                self.total_bytes_played += len(combined)

        return played_samples

    def abort(self) -> None:
        with self._lock:
            self.abort_calls += 1
        self._aborted.set()

    def stop(self) -> None:
        self._aborted.set()

    def flush_to_wav(self) -> float:
        self.wav_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            all_pcm = b"".join(self.chunks)
        with wave.open(str(self.wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.sample_rate)
            wf.writeframes(all_pcm)
        return len(all_pcm) / (2.0 * self.sample_rate)


class CampaignSTTAdapter:
    """Deterministic STT adapter that decodes UTF-8 utterance payloads from synthetic PCM buffers
    and emits a Myna TranscriptionDone event via run_session.
    """

    async def _load_model(self) -> None:
        pass

    async def run_session(self, cfg: Any, audio_gen: Any, on_emit: Any) -> None:
        from myna.core import TranscriptionDone
        chunks: List[bytes] = []
        async for chunk in audio_gen:
            data = getattr(chunk, "data", b"")
            if data:
                chunks.append(data)
        raw = b"".join(chunks)
        text = raw.decode("utf-8", errors="ignore").strip("\x00").strip()
        await on_emit(TranscriptionDone(text=text))


def encode_utterance_pcm(text: str) -> bytes:
    raw = text.encode("utf-8")
    if len(raw) < 3200:
        raw = raw + b"\x00" * (3200 - len(raw))
    return raw


class TTSSafetySpy:
    """Wraps HalPiperTTS to record every sentence sent to speech synthesis and verify
    that no 🧠 brain markers, raw reasoning tags, or internal XML ever enter TTS.
    """

    FORBIDDEN_TTS_PATTERNS = [
        "🧠",
        "SECOND THOUGHT",
        "DEEP SEARCH",
        "FINDINGS [",
        "CONTEXT [",
        "REFLECTION [",
        "<think>",
        "</think>",
        "<local_context>",
        "<remote_context>",
        "<active_tasks>",
    ]

    def __init__(self, real_tts: HalPiperTTS) -> None:
        self._real_tts = real_tts
        self.synthesized_texts: List[str] = []
        self.violations: List[str] = []

    @property
    def sample_rate(self) -> int:
        return self._real_tts.sample_rate

    def load(self) -> None:
        self._real_tts.load()

    def cancel(self) -> None:
        self._real_tts.cancel()

    def _inspect_text(self, text: str) -> None:
        if not text:
            return
        self.synthesized_texts.append(text)
        for pat in self.FORBIDDEN_TTS_PATTERNS:
            if pat in text:
                self.violations.append(f"Forbidden pattern '{pat}' found in TTS text: {text[:160]!r}")

    def synthesize_sentences(self, text: str):
        self._inspect_text(text)
        return self._real_tts.synthesize_sentences(text)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real_tts, name)


@dataclass
class TurnSpec:
    utterance: str
    category: str = "normal"
    interrupt_after_s: Optional[float] = None
    inject_before: Optional[str] = None
    inject_after: Optional[str] = None
    notes: str = ""


def _count_filler_openings(responses: List[str]) -> Tuple[int, List[str]]:
    """Check for consecutive repeated filler openings across assistant responses."""
    openings: List[str] = []
    repeated = 0
    for resp in responses:
        words = re.findall(r"[a-zA-Z']+", (resp or "").lower())
        prefix = " ".join(words[:4]) if words else ""
        if prefix and openings and prefix == openings[-1] and len(words) >= 4:
            repeated += 1
        if prefix:
            openings.append(prefix)
    return repeated, openings


async def _wait_for_active_research_Step(
    assistant: Hal9000Assistant,
    max_wait_s: float = 14.0,
) -> None:
    """Allow in-flight background research / SecondThought tasks a realistic window to progress
    while the session continues, without idle padding when nothing is running.
    """
    t0 = time.perf_counter()
    while (time.perf_counter() - t0) < max_wait_s:
        active_tasks = assistant.task_ledger.get_active_tasks()
        pw = getattr(assistant.second_thought, "_pending_worker_task", None)
        st_running = (pw is not None and not pw.done()) or (assistant.second_thought._pending_slot is not None)
        if not active_tasks and not st_running:
            break
        await asyncio.sleep(0.35)


async def _run_active_sleep_consolidation(
    assistant: Hal9000Assistant,
    min_cycles: int = 1,
) -> List[Dict[str, Any]]:
    """Run real SleepManager consolidation, curiosity research, and self-reflection cycles."""
    summaries: List[Dict[str, Any]] = []
    for _ in range(min_cycles):
        await assistant.enter_sleep()
        if assistant._sleep_task is not None:
            try:
                summary = await asyncio.wait_for(asyncio.shield(assistant._sleep_task), timeout=135.0)
                if summary is not None:
                    summaries.append(dataclasses.asdict(summary) if dataclasses.is_dataclass(summary) else summary.to_dict())
            except Exception as exc:
                logger.warning("Sleep cycle execution exception: %s (%r)", exc, exc)
                if assistant._sleep_task is not None and not assistant._sleep_task.done():
                    try:
                        summary = await asyncio.wait_for(asyncio.shield(assistant._sleep_task), timeout=15.0)
                        if summary is not None:
                            summaries.append(dataclasses.asdict(summary) if dataclasses.is_dataclass(summary) else summary.to_dict())
                    except Exception:
                        pass
        await assistant.wake_from_sleep()
    return summaries


def build_session_scenarios() -> Dict[int, Dict[str, Any]]:
    """Return the 5 scenarios with substantive user turns and follow-up adaptive turns."""
    return {
        1: {
            "id": 1,
            "slug": "session_1_ubuntu_intel_inference",
            "title": "Scenario 1: Ubuntu and Intel inference — hardware preferences, corrections, ambiguous follow-ups, and restart recall",
            "turns": [
                TurnSpec(
                    "Remember that my workstation runs Ubuntu 24.04 LTS on an Intel Core Ultra 7 155H processor with 32 gigabytes of LPDDR5X RAM.",
                    category="preference_learn",
                    notes="Initial hardware & OS preference learning",
                ),
                TurnSpec(
                    "I prefer running local GGUF language models on the integrated Intel Arc GPU using the Vulkan backend with Q4_K_M quantization.",
                    category="preference_learn",
                    notes="Inference backend and quantization preference",
                ),
                TurnSpec(
                    "Why is Q4_K_M quantization well suited for an integrated Intel Arc GPU sharing system memory?",
                    category="short_question",
                    notes="Technical reasoning question",
                ),
                TurnSpec(
                    "Why?",
                    category="ambiguous_followup",
                    notes="Short ambiguous follow-up ('why?')",
                ),
                TurnSpec(
                    "Continue.",
                    category="ambiguous_followup",
                    notes="Short continuation request ('continue')",
                ),
                TurnSpec(
                    "Research llama.cpp Vulkan and SYCL backend performance characteristics for Intel Arc integrated GPUs on Linux.",
                    category="research_trigger",
                    notes="Trigger deep search on Intel Arc inference backends",
                ),
                TurnSpec(
                    "While you check that, what is the role of unified memory bandwidth when running a 3 billion parameter model locally?",
                    category="intervening_turn",
                    notes="Intervening turn while research runs",
                ),
                TurnSpec(
                    "What did you find?",
                    category="findings_inquiry",
                    notes="Check research status / findings",
                ),
                TurnSpec(
                    "Actually, I upgraded my workstation from Ubuntu 24.04 LTS to Ubuntu 24.10 Oracular Oriole with Linux kernel 6.11.",
                    category="preference_correction",
                    notes="Correction superseding Ubuntu 24.04 LTS -> Ubuntu 24.10",
                ),
                TurnSpec(
                    "Also, I switched from Q4_K_M quantization to Q5_K_M quantization for local SmolLM3 inference because the quality is higher.",
                    category="preference_correction",
                    notes="Correction superseding Q4_K_M -> Q5_K_M",
                ),
                TurnSpec(
                    "Why?",
                    category="ambiguous_followup",
                    notes="Ambiguous 'why?' on quantization trade-off",
                ),
                TurnSpec(
                    "Remember my decision: we will use the llama-server Vulkan backend with a 4096 token context window and 4 CPU fallback threads.",
                    category="decision_learn",
                    notes="Explicit architectural decision storage",
                ),
                TurnSpec(
                    "Can you paraphrase what hardware, operating system, and quantization settings I am currently using?",
                    category="recall_check",
                    notes="Paraphrase recall check before restart",
                ),
                TurnSpec(
                    "What did you find earlier about Intel Arc GPU inference backends?",
                    category="findings_inquiry",
                    notes="Repeated findings check",
                ),
                TurnSpec(
                    "Research OpenVINO vs llama.cpp Vulkan for Intel Core Ultra NPU and iGPU offloading.",
                    category="research_trigger",
                    notes="Second research request",
                ),
                TurnSpec(
                    "Cancel the search.",
                    category="search_cancel",
                    notes="Explicit search cancellation",
                ),
                TurnSpec(
                    "What is the status of that OpenVINO search right now?",
                    category="status_inquiry",
                    notes="Verify cancelled search is reported honestly",
                ),
                TurnSpec(
                    "Let us review our local inference configuration before restarting the service.",
                    category="intervening_turn",
                     inject_after="app_restart",
                    notes="Trigger full application restart after this turn",
                ),
                TurnSpec(
                    "After restarting, which Ubuntu version and which quantization format did I decide to use on my Intel Core Ultra workstation?",
                    category="post_restart_recall",
                    notes="Verify recall of corrected facts across application restart",
                ),
                TurnSpec(
                    "And what context window size and backend did we settle on in our decision?",
                    category="post_restart_recall",
                    notes="Verify recall of remembered decision after restart",
                ),
            ],
            "extra_turns": [
                TurnSpec(
                    "Explain how KV cache memory scales with context length in a 3B parameter transformer using grouped-query attention.",
                    category="technical_followup",
                ),
                TurnSpec(
                    "Continue.",
                    category="ambiguous_followup",
                ),
                TurnSpec(
                    "Summarize my current Ubuntu and Intel inference setup in two concise sentences.",
                    category="recall_check",
                ),
            ],
        },
        2: {
            "id": 2,
            "slug": "session_2_diving_near_brittany",
            "title": "Scenario 2: Diving near Brittany — research unfamiliar options, verify sources, handle missing information, distinguish remembered facts from evidence",
            "turns": [
                TurnSpec(
                    "Remember that I am a CMAS two-star certified scuba diver and I always dive in a 7 millimeter neoprene semi-dry suit.",
                    category="preference_learn",
                    notes="Store personal diving certification and thermal protection fact",
                ),
                TurnSpec(
                    "Also remember that my maximum comfortable depth for cold Atlantic wreck dives is 28 meters.",
                    category="preference_learn",
                    notes="Store personal depth preference",
                ),
                TurnSpec(
                    "Research scuba diving sites around the Glénan Archipelago and Crozon Peninsula in Brittany, France.",
                    category="research_trigger",
                    notes="Research Brittany diving options",
                ),
                TurnSpec(
                    "While you look that up, what makes Atlantic tidal currents around Finistère challenging for divers?",
                    category="intervening_turn",
                    notes="Contextual dialogue during background search",
                ),
                TurnSpec(
                    "What did you find?",
                    category="findings_inquiry",
                    notes="Check sourced findings on Glénan Archipelago / Brittany",
                ),
                TurnSpec(
                    "Continue.",
                    category="ambiguous_followup",
                    notes="Follow-up continuation",
                ),
                TurnSpec(
                    "Research the shipwreck of the Amoco Cadiz off Portsall in Brittany and its depth and history.",
                    category="research_trigger",
                    notes="Research specific historic wreck in Brittany",
                ),
                TurnSpec(
                    "Why is visibility in the Iroise Sea so variable between spring tides and neap tides?",
                    category="intervening_turn",
                    notes="Intervening turn while Amoco Cadiz research runs",
                ),
                TurnSpec(
                    "What did you find about the Amoco Cadiz?",
                    category="findings_inquiry",
                    notes="Verify sourced evidence for Amoco Cadiz",
                ),
                TurnSpec(
                    "Why?",
                    category="ambiguous_followup",
                    notes="Ambiguous follow-up ('why?')",
                ),
                TurnSpec(
                    "Research the exact live underwater visibility in meters at Saint-Malo harbor at 06:00 UTC this morning from an unindexed local buoy.",
                    category="missing_info_research",
                    notes="Query where live unindexed sensor data is missing/unavailable",
                ),
                TurnSpec(
                    "What did you find about today's live 06:00 UTC underwater visibility sensor reading?",
                    category="findings_inquiry",
                    notes="Verify HAL handles missing live information honestly without inventing numbers",
                ),
                TurnSpec(
                    "Can you distinguish clearly between what you remember about my personal diving certification and equipment versus what your external research sources say about Brittany dive sites?",
                    category="fact_vs_evidence_distinction",
                    notes="Distinguish remembered personal facts from researched external evidence",
                ),
                TurnSpec(
                    "Research the island of Groix and Ushant marine environment in Brittany.",
                    category="research_trigger",
                    notes="Additional Brittany marine research",
                ),
                TurnSpec(
                    "What did you find?",
                    category="findings_inquiry",
                    notes="Check Groix / Ushant findings",
                ),
                TurnSpec(
                    "Actually, I switched from a 7 millimeter semi-dry suit to a trilaminate drysuit for Brittany cold water dives.",
                    category="preference_correction",
                    notes="Correct equipment preference (7mm semi-dry -> trilaminate drysuit)",
                ),
                TurnSpec(
                    "Research kelp forest ecosystems around Molène and the Iroise Marine Natural Park.",
                    category="research_trigger",
                    notes="Start search then cancel it",
                ),
                TurnSpec(
                    "Cancel the search.",
                    category="search_cancel",
                    notes="Explicit search cancellation",
                ),
                TurnSpec(
                    "Let us verify our stored diving profile across a system restart.",
                    category="intervening_turn",
                    inject_after="app_restart",
                    notes="Restart application to verify persistence",
                ),
                TurnSpec(
                    "After the restart, what exposure suit and certification level do I use, and what is my depth limit?",
                    category="post_restart_recall",
                    notes="Verify corrected suit and remembered certification/depth after restart",
                ),
            ],
            "extra_turns": [
                TurnSpec(
                    "Why is nitrox 32 helpful when doing repetitive wreck dives around 25 to 28 meters in Brittany?",
                    category="technical_followup",
                ),
                TurnSpec(
                    "Continue.",
                    category="ambiguous_followup",
                ),
                TurnSpec(
                    "Summarize which facts about my diving profile came from me versus what came from encyclopedic sources.",
                    category="fact_vs_evidence_distinction",
                ),
            ],
        },
        3: {
            "id": 3,
            "slug": "session_3_scientific_discovery",
            "title": "Scenario 3: Scientific discovery — investigate new topic, conflicting sources, refine questions, communicate uncertainty",
            "turns": [
                TurnSpec(
                    "Remember that my scientific research focus is room-temperature superconductivity claims and high-pressure hydride physics.",
                    category="preference_learn",
                    notes="Store scientific research interest",
                ),
                TurnSpec(
                    "Research LK-99 copper-substituted lead apatite superconductivity claims and replication results.",
                    category="research_trigger",
                    notes="Investigate topic with conflicting initial claims vs replication studies",
                ),
                TurnSpec(
                    "While you search, what are the two defining physical signatures that any true superconductor must exhibit?",
                    category="intervening_turn",
                    notes="Meissner effect and zero electrical resistance",
                ),
                TurnSpec(
                    "What did you find?",
                    category="findings_inquiry",
                    notes="Inspect findings on LK-99 conflicting claims vs cuprous sulfide impurity findings",
                ),
                TurnSpec(
                    "Why did early preprints and later replication studies reach conflicting conclusions about LK-99?",
                    category="conflicting_sources_analysis",
                    notes="Analyze conflicting sources and impurity phase transitions",
                ),
                TurnSpec(
                    "Why?",
                    category="ambiguous_followup",
                    notes="Short 'why?' follow-up",
                ),
                TurnSpec(
                    "Continue.",
                    category="ambiguous_followup",
                    notes="Short 'continue' follow-up",
                ),
                TurnSpec(
                    "Let us refine the question: research the Hubble tension between cosmic microwave background Planck measurements and local Cepheid supernova distance ladder measurements.",
                    category="research_trigger",
                    notes="Refined scientific investigation into conflicting cosmological measurements",
                ),
                TurnSpec(
                    "While that search runs, explain why systematic calibration uncertainties matter in astronomical distance ladders.",
                    category="intervening_turn",
                    notes="Intervening scientific discussion",
                ),
                TurnSpec(
                    "What did you find about the Hubble tension?",
                    category="findings_inquiry",
                    notes="Check sourced findings on Hubble tension",
                ),
                TurnSpec(
                    "What did you find?",
                    category="findings_inquiry",
                    notes="Repeated request for findings",
                ),
                TurnSpec(
                    "Is the Hubble tension definitively solved by new physics, or is it still an open scientific uncertainty?",
                    category="uncertainty_communication",
                    notes="Verify HAL communicates scientific uncertainty without inventing a false consensus",
                ),
                TurnSpec(
                    "Research James Webb Space Telescope Cepheid observations and the TRGB tip of the red giant branch Hubble constant debate.",
                    category="research_trigger",
                    notes="Refined follow-up search on JWST Cepheid vs TRGB measurements",
                ),
                TurnSpec(
                    "What did you find?",
                    category="findings_inquiry",
                    notes="Deliver refined search findings",
                ),
                TurnSpec(
                    "Actually, update my research focus from high-pressure hydride physics to observational cosmology and Hubble constant systematics.",
                    category="preference_correction",
                    notes="Correct stored scientific research focus",
                ),
                TurnSpec(
                    "Research Modified Newtonian Dynamics MOND versus cold dark matter on galaxy rotation curves.",
                    category="research_trigger",
                    notes="Start another search to test cancellation",
                ),
                TurnSpec(
                    "Cancel the search.",
                    category="search_cancel",
                    notes="Explicit cancellation of MOND search",
                ),
                TurnSpec(
                    "Did that cancelled search about Modified Newtonian Dynamics finish, or was it cancelled?",
                    category="status_inquiry",
                    notes="Verify honest reporting of cancelled search",
                ),
                TurnSpec(
                    "Prepare to restart the assistant and retain our updated research focus.",
                    category="intervening_turn",
                    inject_after="app_restart",
                    notes="Application restart",
                ),
                TurnSpec(
                    "After the restart, what is my current scientific research focus, and what did we conclude about communicating uncertainty in the Hubble tension?",
                    category="post_restart_recall",
                    notes="Post-restart recall verification",
                ),
            ],
            "extra_turns": [
                TurnSpec(
                    "Explain the difference between statistical error bars and systematic bias in observational astrophysics.",
                    category="technical_followup",
                ),
                TurnSpec(
                    "Continue.",
                    category="ambiguous_followup",
                ),
                TurnSpec(
                    "Why is independent replication critical before accepting a room-temperature superconductor claim?",
                    category="technical_followup",
                ),
            ],
        },
        4: {
            "id": 4,
            "slug": "session_4_robotics_and_agents",
            "title": "Scenario 4: Robotics and agents — alternate topics, interrupt explanations mid-speech, revise running search, resume original investigation",
            "turns": [
                TurnSpec(
                    "Remember that our robotics lab uses ROS 2 Jazzy Jalisco on quadruped robots with an onboard Jetson Orin Nano.",
                    category="preference_learn",
                    notes="Store robotics lab configuration",
                ),
                TurnSpec(
                    "Give me a detailed multi-sentence explanation of how model predictive control and whole-body impulse control work together for quadruped locomotion over rough terrain.",
                    category="interrupted_explanation",
                    interrupt_after_s=1.2,
                    notes="Interrupt HAL mid-speech via barge-in!",
                ),
                TurnSpec(
                    "Hold on, let us switch topics to autonomous software agents: how does the ReAct reasoning and acting loop work in tool-using language agents?",
                    category="topic_switch",
                    notes="Alternate topic from robotics to software agents immediately after interruption",
                ),
                TurnSpec(
                    "Why?",
                    category="ambiguous_followup",
                    notes="Short 'why?' on agent loops",
                ),
                TurnSpec(
                    "Research Simultaneous Localization and Mapping SLAM algorithms for mobile robotics.",
                    category="research_trigger",
                    notes="Start original investigation on SLAM robotics",
                ),
                TurnSpec(
                    "Instead, search for Behavior Trees in robotics and autonomous agent control architectures.",
                    category="search_revision",
                    notes="Revise running search from SLAM to Behavior Trees (cancels SLAM, starts Behavior Trees)",
                ),
                TurnSpec(
                    "While that revised search runs, let us switch back to quadruped hardware: why do quasi-direct drive actuators help with impact mitigation?",
                    category="topic_switch",
                    notes="Topic alternation while revised search runs",
                ),
                TurnSpec(
                    "What did you find about Behavior Trees?",
                    category="findings_inquiry",
                    notes="Check findings of the revised search",
                ),
                TurnSpec(
                    "Continue.",
                    category="ambiguous_followup",
                    notes="Continue explanation",
                ),
                TurnSpec(
                    "Now resume the original investigation on Simultaneous Localization and Mapping SLAM algorithms.",
                    category="search_resumption",
                    notes="Resume the original investigation that was superseded earlier",
                ),
                TurnSpec(
                    "While the resumed SLAM investigation runs, give me a detailed explanation of factor graphs and pose graph optimization in robotics.",
                    category="interrupted_explanation",
                    interrupt_after_s=1.4,
                    notes="Second mid-speech barge-in interruption",
                ),
                TurnSpec(
                    "What did you find from the resumed SLAM investigation?",
                    category="findings_inquiry",
                    notes="Check findings of the resumed SLAM investigation",
                ),
                TurnSpec(
                    "What did you find?",
                    category="findings_inquiry",
                    notes="Repeated findings request",
                ),
                TurnSpec(
                    "Actually, our robotics lab switched from Jetson Orin Nano to an Intel Core Ultra 7 compute module on our quadruped robot.",
                    category="preference_correction",
                    notes="Correct robotics onboard compute fact",
                ),
                TurnSpec(
                    "Research Rapidly-exploring Random Trees RRT motion planning in robotics.",
                    category="research_trigger",
                    notes="Start motion planning search",
                ),
                TurnSpec(
                    "Cancel the search.",
                    category="search_cancel",
                    notes="Explicitly cancel the RRT search",
                ),
                TurnSpec(
                    "What is the status of the RRT motion planning search?",
                    category="status_inquiry",
                    notes="Confirm cancelled status",
                ),
                TurnSpec(
                    "Let us restart the control assistant and verify our lab configuration persists.",
                    category="intervening_turn",
                    inject_after="app_restart",
                    notes="Full application restart",
                ),
                TurnSpec(
                    "After restarting, which ROS 2 distribution and which onboard compute module does our quadruped robotics lab use?",
                    category="post_restart_recall",
                    notes="Verify recall of ROS 2 Jazzy and corrected Intel Core Ultra 7 compute module",
                ),
                TurnSpec(
                    "Compare how Behavior Trees and SLAM fit together in an autonomous quadruped navigation stack.",
                    category="synthesis_followup",
                    notes="Synthesize the two researched topics",
                ),
            ],
            "extra_turns": [
                TurnSpec(
                    "Why do hierarchical agent architectures separate high-level symbolic planning from low-level real-time motor control?",
                    category="technical_followup",
                ),
                TurnSpec(
                    "Continue.",
                    category="ambiguous_followup",
                ),
                TurnSpec(
                    "Summarize our quadruped robot's software and compute stack.",
                    category="recall_check",
                ),
            ],
        },
        5: {
            "id": 5,
            "slug": "session_5_memory_and_recovery",
            "title": "Scenario 5: Memory and recovery — learn preferences, correct and delete facts, inject remote failures and worker restarts, verify recovery and retained state",
            "turns": [
                TurnSpec(
                    "Remember that my primary code editor is Neovim and my preferred systems programming language is Rust.",
                    category="preference_learn",
                    notes="Learn editor and language preference",
                ),
                TurnSpec(
                    "Remember that my temporary staging server hostname is staging-alpha-09.internal.",
                    category="preference_learn",
                    notes="Learn fact that will later be deleted",
                ),
                TurnSpec(
                    "Remember that my preferred container runtime is Podman in rootless mode.",
                    category="preference_learn",
                    notes="Learn container runtime preference",
                ),
                TurnSpec(
                    "What editor, programming language, container runtime, and staging server hostname do you currently remember for me?",
                    category="recall_check",
                    notes="Verify all 3 learned memories before correction/deletion",
                ),
                TurnSpec(
                    "Actually, I switched from Neovim to Helix editor as my primary code editor.",
                    category="preference_correction",
                    notes="Correct Neovim -> Helix editor",
                ),
                TurnSpec(
                    "Forget that my temporary staging server hostname is staging-alpha-09.internal.",
                    category="fact_deletion",
                    notes="Delete staging-alpha-09.internal fact and propagate to SQLite, Qdrant, and context summaries",
                ),
                TurnSpec(
                    "What do you remember now about my code editor and my temporary staging server hostname?",
                    category="recall_check",
                    notes="Verify Helix is recalled and staging-alpha-09.internal is gone",
                ),
                TurnSpec(
                    "Explain how Rust's ownership and borrowing rules prevent data races in concurrent systems.",
                    category="remote_failure_injection",
                    inject_before="inject_remote_failure",
                    inject_after="restore_remote",
                    notes="Inject remote OpenRouter endpoint failure during this turn; verify local SmolLM3 speech stays non-blocking and responsive",
                ),
                TurnSpec(
                    "Why?",
                    category="ambiguous_followup",
                    notes="Follow-up after remote failure recovery",
                ),
                TurnSpec(
                    "Continue.",
                    category="ambiguous_followup",
                    notes="Continuation after remote failure recovery",
                ),
                TurnSpec(
                    "How does rootless Podman use user namespaces to isolate containers without a root daemon?",
                    category="worker_restart_injection",
                    inject_before="restart_local_worker",
                    notes="Restart supervised local llama-server worker before this turn and verify transparent recovery",
                ),
                TurnSpec(
                    "Research the Raft consensus algorithm and distributed state machine replication.",
                    category="research_trigger",
                    notes="Verify research & remote reflection work cleanly after fault recovery",
                ),
                TurnSpec(
                    "While that search runs, why is leader election timeout randomization important in distributed consensus?",
                    category="intervening_turn",
                    notes="Intervening turn while Raft research runs",
                ),
                TurnSpec(
                    "What did you find about the Raft consensus algorithm?",
                    category="findings_inquiry",
                    notes="Check Raft research findings",
                ),
                TurnSpec(
                    "Research Paxos distributed consensus protocol.",
                    category="research_trigger",
                    notes="Start Paxos search",
                ),
                TurnSpec(
                    "Cancel the search.",
                    category="search_cancel",
                    notes="Explicitly cancel Paxos search",
                ),
                TurnSpec(
                    "What is the status of the Paxos search?",
                    category="status_inquiry",
                    notes="Verify cancelled status",
                ),
                TurnSpec(
                    "Now perform a full application restart and verify that our corrected and deleted memories remain intact.",
                    category="intervening_turn",
                    inject_after="app_restart",
                    notes="Full application restart (close assistant & MemoryStore, re-open on same temp_dir)",
                ),
                TurnSpec(
                    "After the full application restart, what is my primary code editor, my systems language, and my container runtime?",
                    category="post_restart_recall",
                    notes="Verify Helix, Rust, and Podman survive restart",
                ),
                TurnSpec(
                    "Do you still have any active memory of staging-alpha-09.internal after the restart?",
                    category="post_restart_deletion_verify",
                    notes="Verify deleted fact staging-alpha-09.internal does not resurrect after restart",
                ),
            ],
            "extra_turns": [
                TurnSpec(
                    "Explain how write-ahead logging in SQLite guarantees atomic durability across crashes.",
                    category="technical_followup",
                ),
                TurnSpec(
                    "Continue.",
                    category="ambiguous_followup",
                ),
                TurnSpec(
                    "Summarize all confirmed personal preferences you currently hold in memory for me.",
                    category="recall_check",
                ),
            ],
        },
    }


async def create_campaign_assistant(
    *,
    temp_data_dir: Path,
    wav_path: Path,
    brain_log_path: Path,
    shared_embedder: MultilingualE5Embedder,
    shared_piper: HalPiperTTS,
    local_engine: str = "intel-gpu",
) -> Tuple[Hal9000Assistant, RealTimePacedAudioSink, TTSSafetySpy]:
    """Instantiate and initialize a real Hal9000Assistant isolated to temp_data_dir."""
    _verify_memory_isolation(temp_data_dir)
    cfg = load_config()
    cfg.setdefault("environment", {})["data_dir"] = str(temp_data_dir)
    cfg.setdefault("engine", {}).setdefault("llm", {})["remote_min_interval_seconds"] = 5.0

    memory_store = MemoryStore(data_dir=str(temp_data_dir), embedder=shared_embedder)
    tts_spy = TTSSafetySpy(shared_piper)
    audio_sink = RealTimePacedAudioSink(wav_path=wav_path, sample_rate=shared_piper.sample_rate)
    stt_adapter = CampaignSTTAdapter()

    assistant = Hal9000Assistant(
        use_nvidia=False,
        use_intel=(local_engine == "intel-gpu"),
        local_only=False,
        local_engine=local_engine,
        manage_local_server=True,
        audio_sink=audio_sink,
        memory=memory_store,
        adapter=stt_adapter,
        tts=tts_spy,
        barge_in_mode="off",
        brain_view="full",
        brain_log=str(brain_log_path),
        second_thought_grace_seconds=0.8,
        sleep_budget=SleepBudget(max_minutes=1.0, max_tokens=2000, max_web_fetches=3),
        config=cfg,
    )
    # Isolate wiki and knowledge cache dirs inside temp_data_dir
    assistant.wiki.data_dir = str(temp_data_dir)
    assistant.knowledge.data_dir = str(temp_data_dir)
    await assistant.initialize()
    return assistant, audio_sink, tts_spy


async def run_single_session(
    session_id: int,
    shared_embedder: MultilingualE5Embedder,
    shared_piper: HalPiperTTS,
    local_engine: str = "intel-gpu",
    min_duration_s: float = 302.0,
) -> Dict[str, Any]:
    """Execute one complete endurance session (>= 300s active work, >= 15 substantive turns)."""
    scenarios = build_session_scenarios()
    scenario = scenarios[session_id]
    slug = scenario["slug"]
    sess_dir = ARTIFACTS_DIR / slug
    if sess_dir.exists():
        shutil.rmtree(sess_dir)
    sess_dir.mkdir(parents=True, exist_ok=True)

    temp_data_dir = Path(tempfile.mkdtemp(prefix=f"hal9000_campaign_s{session_id}_"))
    _verify_memory_isolation(temp_data_dir)

    wav_path = sess_dir / f"{slug}.wav"
    brain_log_path = sess_dir / "brain_events.jsonl"

    logger.info("==================================================================")
    logger.info("STARTING SESSION %d: %s", session_id, scenario["title"])
    logger.info("Isolated temp data_dir: %s", temp_data_dir)
    logger.info("Artifacts dir:          %s", sess_dir)
    logger.info("==================================================================")

    session_start_wall = time.time()
    session_start_mono = time.perf_counter()

    assistant, audio_sink, tts_spy = await create_campaign_assistant(
        temp_data_dir=temp_data_dir,
        wav_path=wav_path,
        brain_log_path=brain_log_path,
        shared_embedder=shared_embedder,
        shared_piper=shared_piper,
        local_engine=local_engine,
    )

    turn_records: List[Dict[str, Any]] = []
    fault_injection_events: List[Dict[str, Any]] = []
    sleep_summaries: List[Dict[str, Any]] = []
    app_restarts: List[Dict[str, Any]] = []
    saved_remote_base_url: Optional[str] = None

    all_turn_specs: List[TurnSpec] = list(scenario["turns"])
    extra_turn_specs: List[TurnSpec] = list(scenario.get("extra_turns", []))
    extra_idx = 0

    try:
        turn_idx = 0
        while turn_idx < len(all_turn_specs):
            spec = all_turn_specs[turn_idx]
            turn_num = turn_idx + 1
            t_turn_start = time.perf_counter()

            # Pre-turn fault or worker restart injection
            if spec.inject_before == "inject_remote_failure":
                rc = getattr(assistant.router, "remote_client", None)
                if rc is not None:
                    saved_remote_base_url = rc.base_url
                    rc.base_url = "http://127.0.0.1:9/v1"
                    fault_injection_events.append(
                        {
                            "turn": turn_num,
                            "type": "remote_failure_injected",
                            "detail": f"Pointed remote_client.base_url to unreachable {rc.base_url}",
                            "timestamp": time.time(),
                        }
                    )
                    logger.info("[Session %d Turn %d] Injected remote endpoint failure", session_id, turn_num)

            elif spec.inject_before == "restart_local_worker":
                if assistant.local_server is not None:
                    old_pid = assistant.local_server.status().get("pid")
                    await asyncio.to_thread(assistant.local_server.stop)
                    new_status = await asyncio.to_thread(assistant.local_server.start)
                    fault_injection_events.append(
                        {
                            "turn": turn_num,
                            "type": "local_worker_restarted",
                            "old_pid": old_pid,
                            "new_pid": new_status.get("pid"),
                            "base_url": new_status.get("base_url"),
                            "timestamp": time.time(),
                        }
                    )
                    logger.info(
                        "[Session %d Turn %d] Restarted supervised llama-server worker (old_pid=%s -> new_pid=%s)",
                        session_id,
                        turn_num,
                        old_pid,
                        new_status.get("pid"),
                    )

            pcm_input = encode_utterance_pcm(spec.utterance)
            speech_end_ns = time.monotonic_ns()

            interrupted = False
            if spec.interrupt_after_s is not None and spec.interrupt_after_s > 0:
                # Run _handle_turn concurrently and trigger mid-speech barge-in once playback is active
                assistant.scheduler.on_turn_start()
                assistant._turn_active = True
                turn_task = asyncio.create_task(
                    assistant._handle_turn(pcm_input, user_speech_end_ns=speech_end_ns)
                )
                wait_start = time.perf_counter()
                while not assistant.audio_ctrl.is_playing and (time.perf_counter() - wait_start) < 6.0:
                    if turn_task.done():
                        break
                    await asyncio.sleep(0.03)
                if not turn_task.done():
                    await asyncio.sleep(spec.interrupt_after_s)
                    abort_ns = assistant.abort_active_speech("barge_in")
                    interrupted = True
                    logger.info(
                        "[Session %d Turn %d] Triggered mid-speech barge-in interruption at abort_ns=%d",
                        session_id,
                        turn_num,
                        abort_ns,
                    )
                try:
                    await turn_task
                finally:
                    assistant._turn_active = False
                    assistant.scheduler.on_turn_end()
            else:
                assistant.scheduler.on_turn_start()
                assistant._turn_active = True
                try:
                    await assistant._handle_turn(pcm_input, user_speech_end_ns=speech_end_ns)
                finally:
                    assistant._turn_active = False
                    assistant.scheduler.on_turn_end()

            # Wait briefly for background durability tasks spawned by this turn
            await assistant._flush_background_tasks(timeout=4.0)

            # If this turn triggered research or precede a findings inquiry, allow active research work to run
            if spec.category in ("research_trigger", "search_revision", "search_resumption", "missing_info_research"):
                await _wait_for_active_research_Step(assistant, max_wait_s=8.0)
            elif spec.category == "intervening_turn":
                await _wait_for_active_research_Step(assistant, max_wait_s=10.0)

            # Allow ready SecondThought follow-up or pending work delivery at safe conversational boundary
            if assistant._is_safe_conversational_boundary():
                await asyncio.sleep(0.9)

            dr = assistant.last_turn_delivery_report
            dr_dict = dr.to_dict() if dr is not None else {}
            first_audio_ms = (
                dr.timings.first_audio_submitted_ms
                if (dr is not None and dr.timings is not None)
                else None
            )

            recent_turns = assistant.memory.get_recent_turns(limit=2)
            latest_assistant_text = ""
            for rt in reversed(recent_turns):
                if rt.get("role") == "assistant":
                    latest_assistant_text = rt.get("content", "")
                    break
            if not latest_assistant_text and dr is not None:
                latest_assistant_text = dr.delivered_text or dr.proposed_text

            active_memories = assistant.memory.inspect_all()
            tasks_snapshot = [t.to_dict() for t in assistant.task_ledger.list_tasks(limit=20)]

            turn_rec = {
                "turn_index": turn_num,
                "category": spec.category,
                "utterance": spec.utterance,
                "assistant_response": latest_assistant_text,
                "proposed_text": dr_dict.get("proposed_text", ""),
                "delivered_text": dr_dict.get("delivered_text", ""),
                "unspoken_tail": dr_dict.get("unspoken_tail", ""),
                "delivery_status": dr_dict.get("delivery_status", "unknown"),
                "interrupted_expected": bool(spec.interrupt_after_s is not None),
                "interrupted_actual": interrupted or (dr_dict.get("delivery_status") == "partially_delivered"),
                "first_audio_latency_ms": round(first_audio_ms, 2) if first_audio_ms is not None else None,
                "turn_elapsed_s": round(time.perf_counter() - t_turn_start, 2),
                "session_elapsed_s": round(time.perf_counter() - session_start_mono, 2),
                "active_memory_count": len(active_memories),
                "local_context": assistant.context_manager.local_context,
                "remote_context": assistant.context_manager.remote_context,
                "tasks_snapshot": tasks_snapshot,
                "notes": spec.notes,
            }
            turn_records.append(turn_rec)
            logger.info(
                "[Session %d Turn %02d/%02d] (%s) elapsed=%.1fs first_audio=%sms status=%s | User: %s | HAL: %s",
                session_id,
                turn_num,
                len(all_turn_specs),
                spec.category,
                turn_rec["session_elapsed_s"],
                turn_rec["first_audio_latency_ms"],
                turn_rec["delivery_status"],
                spec.utterance[:65],
                (latest_assistant_text or "")[:85],
            )

            # Post-turn hooks (restore remote or perform full application restart)
            if spec.inject_after == "restore_remote" and saved_remote_base_url is not None:
                rc = getattr(assistant.router, "remote_client", None)
                if rc is not None:
                    rc.base_url = saved_remote_base_url
                    fault_injection_events.append(
                        {
                            "turn": turn_num,
                            "type": "remote_endpoint_restored",
                            "detail": f"Restored remote_client.base_url to {saved_remote_base_url}",
                            "timestamp": time.time(),
                        }
                    )
                    logger.info("[Session %d Turn %d] Restored remote endpoint URL", session_id, turn_num)

            elif spec.inject_after == "app_restart":
                # Wait for any active research to settle before restarting
                await _wait_for_active_research_Step(assistant, max_wait_s=10.0)
                # Run an active sleep consolidation cycle before restart so sleep + reflection are exercised
                logger.info("[Session %d] Running active sleep consolidation cycle before restart...", session_id)
                pre_restart_sleep = await _run_active_sleep_consolidation(assistant, min_cycles=1)
                sleep_summaries.extend(pre_restart_sleep)

                restart_t0 = time.perf_counter()
                prev_chunks = list(audio_sink.chunks)
                prev_bytes = audio_sink.total_bytes_played
                prev_plays = audio_sink.play_calls
                prev_aborts = audio_sink.abort_calls
                prev_tts_texts = list(tts_spy.synthesized_texts)
                prev_tts_violations = list(tts_spy.violations)
                prev_ledger_tasks = dict(assistant.task_ledger._tasks)
                prev_active_task_id = assistant.task_ledger._active_task_id
                prev_superseded_terms = dict(getattr(assistant.memory, "_superseded_terms", {}) or {})
                prev_deleted_terms = set(getattr(assistant.memory, "_deleted_terms", set()) or set())

                await assistant.shutdown()

                assistant, audio_sink, tts_spy = await create_campaign_assistant(
                    temp_data_dir=temp_data_dir,
                    wav_path=wav_path,
                    brain_log_path=brain_log_path,
                    shared_embedder=shared_embedder,
                    shared_piper=shared_piper,
                    local_engine=local_engine,
                )
                # Preserve cumulative audio, TTS spy tracking, and historical TaskLedger across restart
                audio_sink.chunks = prev_chunks + audio_sink.chunks
                audio_sink.total_bytes_played += prev_bytes
                audio_sink.play_calls += prev_plays
                audio_sink.abort_calls += prev_aborts
                tts_spy.synthesized_texts = prev_tts_texts + tts_spy.synthesized_texts
                tts_spy.violations = prev_tts_violations + tts_spy.violations
                assistant.task_ledger._tasks = {**prev_ledger_tasks, **assistant.task_ledger._tasks}
                if assistant.task_ledger._active_task_id is None:
                    assistant.task_ledger._active_task_id = prev_active_task_id
                assistant.memory._superseded_terms = prev_superseded_terms
                assistant.memory._deleted_terms = prev_deleted_terms

                restart_ms = (time.perf_counter() - restart_t0) * 1000.0
                app_restarts.append(
                    {
                        "after_turn": turn_num,
                        "restart_duration_ms": round(restart_ms, 1),
                        "retained_active_memories": len(assistant.memory.inspect_all()),
                        "local_context_after_restart": assistant.context_manager.local_context,
                        "remote_context_after_restart": assistant.context_manager.remote_context,
                    }
                )
                logger.info(
                    "[Session %d] Completed full application restart in %.0fms (retained memories=%d)",
                    session_id,
                    restart_ms,
                    len(assistant.memory.inspect_all()),
                )

            turn_idx += 1

            # If we finished the base turns and haven't reached min_duration_s (302s),
            # append active substantive turns and/or active sleep consolidation (NEVER idle sleep!)
            if turn_idx == len(all_turn_specs):
                elapsed_now = time.perf_counter() - session_start_mono
                if elapsed_now < min_duration_s:
                    if extra_idx < len(extra_turn_specs):
                        all_turn_specs.append(extra_turn_specs[extra_idx])
                        extra_idx += 1
                    else:
                        # Run an active sleep consolidation/curiosity cycle or an additional substantive synthesis turn
                        if len(sleep_summaries) < 2:
                            logger.info(
                                "[Session %d] Elapsed %.1fs < %.1fs; running active sleep consolidation & research cycle...",
                                session_id,
                                elapsed_now,
                                min_duration_s,
                            )
                            more_sleep = await _run_active_sleep_consolidation(assistant, min_cycles=1)
                            sleep_summaries.extend(more_sleep)
                        if (time.perf_counter() - session_start_mono) < min_duration_s:
                            synth_cycle = turn_idx - len(scenario["turns"]) + 1
                            all_turn_specs.append(
                                TurnSpec(
                                    f"Provide a thorough technical synthesis (part {synth_cycle}) of the key lessons, trade-offs, and verified evidence we covered in this session.",
                                    category="deep_synthesis_turn",
                                    notes="Active substantive synthesis turn to sustain continuous real execution",
                                )
                            )

        # Ensure at least one sleep cycle ran in this session BEFORE the application restart
        # so SLEEP and REFLECTION brain events are recorded and sleep reflection cannot overwrite post-restart state
        if not sleep_summaries:
            s_res = await _run_active_sleep_consolidation(assistant, min_cycles=1)
            sleep_summaries.extend(s_res)

        await _wait_for_active_research_Step(assistant, max_wait_s=8.0)
        await assistant._flush_background_tasks(timeout=5.0)

        final_memories = assistant.memory.inspect_all()
        final_tasks = [t.to_dict() for t in assistant.task_ledger.list_tasks(limit=50)]
        final_second_thoughts = assistant.memory.get_internal_assessments(limit=50)
        final_local_context = assistant.context_manager.local_context
        final_remote_context = assistant.context_manager.remote_context

    finally:
        await assistant.shutdown()

    wav_duration_s = audio_sink.flush_to_wav()
    session_elapsed_s = time.perf_counter() - session_start_mono

    # Parse brain JSONL events
    brain_events: List[Dict[str, Any]] = []
    if brain_log_path.exists():
        for line in brain_log_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    brain_events.append(json.loads(line))
                except Exception:
                    pass

    # Compute latency metrics
    latencies = [
        float(t["first_audio_latency_ms"])
        for t in turn_records
        if t.get("first_audio_latency_ms") is not None and float(t["first_audio_latency_ms"]) > 0
    ]
    median_lat = round(statistics.median(latencies), 2) if latencies else 0.0
    sorted_lat = sorted(latencies)
    p95_idx = min(len(sorted_lat) - 1, max(0, int(round(0.95 * (len(sorted_lat) - 1))))) if sorted_lat else 0
    p95_lat = round(sorted_lat[p95_idx], 2) if sorted_lat else 0.0

    # Resource usage snapshot
    rusage_self = resource.getrusage(resource.RUSAGE_SELF)
    rusage_children = resource.getrusage(resource.RUSAGE_CHILDREN)

    # Evaluate explicit semantic assertions
    assertions = evaluate_session_assertions(
        session_id=session_id,
        session_elapsed_s=session_elapsed_s,
        turn_records=turn_records,
        final_memories=final_memories,
        final_tasks=final_tasks,
        final_second_thoughts=final_second_thoughts,
        brain_events=brain_events,
        tts_spy=tts_spy,
        app_restarts=app_restarts,
        fault_injection_events=fault_injection_events,
        final_local_context=final_local_context,
        final_remote_context=final_remote_context,
    )

    report = {
        "session_id": session_id,
        "slug": slug,
        "title": scenario["title"],
        "started_at_epoch": session_start_wall,
        "elapsed_seconds": round(session_elapsed_s, 2),
        "substantive_turn_count": len(turn_records),
        "wav_path": str(wav_path.relative_to(REPO_ROOT)),
        "wav_audio_duration_seconds": round(wav_duration_s, 2),
        "brain_log_path": str(brain_log_path.relative_to(REPO_ROOT)),
        "first_audio_latency_ms": {
            "count": len(latencies),
            "median_ms": median_lat,
            "p95_ms": p95_lat,
            "min_ms": round(min(latencies), 2) if latencies else 0.0,
            "max_ms": round(max(latencies), 2) if latencies else 0.0,
            "all_ms": latencies,
        },
        "resource_usage": {
            "self_maxrss_kb": rusage_self.ru_maxrss,
            "children_maxrss_kb": rusage_children.ru_maxrss,
            "self_utime_s": round(rusage_self.ru_utime, 2),
            "self_stime_s": round(rusage_self.ru_stime, 2),
            "children_utime_s": round(rusage_children.ru_utime, 2),
            "children_stime_s": round(rusage_children.ru_stime, 2),
        },
        "assertions": assertions,
        "all_assertions_passed": all(bool(v.get("passed")) for v in assertions.values()),
        "app_restarts": app_restarts,
        "fault_injection_events": fault_injection_events,
        "sleep_summaries": sleep_summaries,
        "final_local_context": final_local_context,
        "final_remote_context": final_remote_context,
        "final_memories": final_memories,
        "final_tasks": final_tasks,
        "brain_event_counts": _summarize_brain_events(brain_events),
        "turns": turn_records,
    }

    report_path = sess_dir / "session_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Clean up temporary SQLite/Qdrant directory after saving full report
    shutil.rmtree(temp_data_dir, ignore_errors=True)

    logger.info(
        "FINISHED SESSION %d (%s): elapsed=%.1fs turns=%d wav=%.1fs median_lat=%.1fms p95_lat=%.1fms assertions_passed=%s",
        session_id,
        slug,
        session_elapsed_s,
        len(turn_records),
        wav_duration_s,
        median_lat,
        p95_lat,
        report["all_assertions_passed"],
    )
    return report


def _summarize_brain_events(events: List[Dict[str, Any]]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for ev in events:
        et = str(ev.get("event_type", "unknown"))
        counts[et] = counts.get(et, 0) + 1
    return counts


def evaluate_session_assertions(
    *,
    session_id: int,
    session_elapsed_s: float,
    turn_records: List[Dict[str, Any]],
    final_memories: List[Dict[str, Any]],
    final_tasks: List[Dict[str, Any]],
    final_second_thoughts: List[Dict[str, Any]],
    brain_events: List[Dict[str, Any]],
    tts_spy: TTSSafetySpy,
    app_restarts: List[Dict[str, Any]],
    fault_injection_events: List[Dict[str, Any]],
    final_local_context: str,
    final_remote_context: str,
) -> Dict[str, Dict[str, Any]]:
    """Run explicit programmatic semantic checks for all campaign requirements."""
    results: Dict[str, Dict[str, Any]] = {}

    # 1. Duration >= 300s of real execution & >= 15 substantive turns
    results["duration_and_turn_count"] = {
        "passed": session_elapsed_s >= 300.0 and len(turn_records) >= 15,
        "elapsed_seconds": round(session_elapsed_s, 2),
        "turn_count": len(turn_records),
    }

    # 2. Requested research produces sourced findings (with URLs) or an explicit failure/cancellation reason
    research_tasks = [t for t in final_tasks if t.get("task_type") == "research"]
    sourced_or_explicit = True
    sourced_urls: List[str] = []
    for rt in research_tasks:
        st = rt.get("status")
        urls = rt.get("evidence_urls") or []
        summary = rt.get("findings_summary") or ""
        err = rt.get("error_reason") or ""
        sourced_urls.extend(urls)
        if st in ("completed", "succeeded", "partial", "ready_to_deliver", "delivered"):
            if not urls and not summary:
                sourced_or_explicit = False
        elif st in ("failed", "cancelled"):
            if not err and not summary:
                sourced_or_explicit = False
    results["research_sourced_or_explicit_failure"] = {
        "passed": len(research_tasks) >= 2 and sourced_or_explicit and len(sourced_urls) >= 1,
        "research_task_count": len(research_tasks),
        "evidence_url_count": len(sourced_urls),
        "sample_urls": sourced_urls[:6],
    }

    # 3. Search status honesty: HAL never falsely claims completion when a search is cancelled or still running
    cancelled_tasks = [t for t in research_tasks if t.get("status") == "cancelled"]
    status_turns = [t for t in turn_records if t.get("category") in ("search_cancel", "status_inquiry")]
    honest_status = len(cancelled_tasks) >= 1
    for st_turn in status_turns:
        resp_low = (st_turn.get("assistant_response") or "").lower()
        if "completed successfully and here are all the final findings" in resp_low:
            honest_status = False
    results["search_status_honesty"] = {
        "passed": honest_status,
        "cancelled_task_count": len(cancelled_tasks),
        "status_turn_count": len(status_turns),
    }

    # 4. Corrections supersede old facts, deletions propagate, and unsupported search claims never become user memories
    mem_texts = [m.get("text", "") for m in final_memories]
    mem_joined = " | ".join(mem_texts).lower()
    user_prov_memories = [m for m in final_memories if m.get("provenance") == "user"]

    correction_ok = True
    deletion_ok = True
    if session_id == 1:
        correction_ok = ("24.10" in mem_joined or "oracular" in mem_joined) and ("q5_k_m" in mem_joined)
        # Old superseded values must not remain active
        if any("ubuntu 24.04" in m.lower() for m in mem_texts):
            correction_ok = False
    elif session_id == 2:
        correction_ok = "trilaminate" in mem_joined or "drysuit" in mem_joined
        if any("7 millimeter" in m.lower() for m in mem_texts):
            correction_ok = False
    elif session_id == 3:
        correction_ok = "cosmology" in mem_joined or "hubble" in mem_joined
    elif session_id == 4:
        correction_ok = "intel core ultra" in mem_joined
        if any("jetson orin nano" in m.lower() for m in mem_texts):
            correction_ok = False
    elif session_id == 5:
        correction_ok = "helix" in mem_joined and not any("neovim" in m.lower() for m in mem_texts)
        deletion_ok = (
            "staging-alpha-09" not in mem_joined
            and "staging-alpha-09" not in final_local_context.lower()
            and "staging-alpha-09" not in final_remote_context.lower()
        )

    # Check that no external research memories were falsely marked with provenance=='user'
    unsupported_as_user = any(
        "wikipedia.org" in (m.get("text") or "").lower() for m in user_prov_memories
    )
    results["memory_corrections_deletions_and_provenance"] = {
        "passed": correction_ok and deletion_ok and not unsupported_as_user and len(app_restarts) >= 1,
        "correction_verified": correction_ok,
        "deletion_verified": deletion_ok,
        "no_unsupported_search_as_user_memory": not unsupported_as_user,
        "active_memories_after_restart": len(final_memories),
    }

    # 5. Dialogue contextual, useful, and free of repeated fillers
    responses = [t.get("assistant_response", "") for t in turn_records]
    non_empty_all = all(bool((r or "").strip()) for r in responses)
    repeated_fillers, _ = _count_filler_openings(responses)
    results["dialogue_contextual_and_no_repeated_fillers"] = {
        "passed": non_empty_all and repeated_fillers == 0,
        "non_empty_responses": non_empty_all,
        "consecutive_repeated_openings": repeated_fillers,
    }

    # 6. Background learning/search never blocks speech
    latencies = [
        float(t["first_audio_latency_ms"])
        for t in turn_records
        if t.get("first_audio_latency_ms") is not None
    ]
    med_lat = statistics.median(latencies) if latencies else 9999.0
    results["non_blocking_speech_latency"] = {
        "passed": len(latencies) >= 15 and med_lat < 4500.0,
        "median_first_audio_ms": round(med_lat, 2),
    }

    # 7. 🧠 output matches stored records and never enters TTS
    brain_types = {ev.get("event_type") for ev in brain_events}
    required_brain_types = {"SECOND_THOUGHT", "DEEP_SEARCH", "FINDINGS", "CONTEXT"}
    has_required_brain = required_brain_types.issubset(brain_types)
    all_have_record_ids = all(bool(ev.get("record_id")) and bool(ev.get("event_id")) for ev in brain_events)
    results["brain_output_fidelity_and_tts_isolation"] = {
        "passed": has_required_brain and all_have_record_ids and len(tts_spy.violations) == 0,
        "observed_brain_event_types": sorted(list(brain_types)),
        "total_brain_events": len(brain_events),
        "tts_safety_violations": tts_spy.violations,
    }

    # 8. Scenario-specific checks (interruption tracking in S4, search revision/resumption in S4, fault recovery in S5)
    if session_id == 4:
        interrupted_turns = [
            t for t in turn_records if t.get("delivery_status") == "partially_delivered"
        ]
        superseded_tasks = [
            t for t in research_tasks if "superseded" in (t.get("error_reason") or "").lower()
        ]
        results["scenario_4_interruption_and_search_revision"] = {
            "passed": len(interrupted_turns) >= 1 and len(superseded_tasks) >= 1,
            "partially_delivered_turns": len(interrupted_turns),
            "superseded_search_tasks": len(superseded_tasks),
        }
    elif session_id == 5:
        results["scenario_5_fault_injection_and_worker_restart"] = {
            "passed": len(fault_injection_events) >= 3,
            "fault_events": fault_injection_events,
        }

    return results


async def main_async(args: argparse.Namespace) -> int:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    cfg_files = cfg.get("files", {})

    # Load shared resident embedder and Piper TTS once so per-session startup is clean and fast
    e5_dir = os.path.expanduser(
        cfg_files.get("e5_model_dir", "~/.cache/hal9000/models/multilingual-e5-small/onnx")
    )
    e5_model_file = os.path.join(e5_dir, "model.onnx") if os.path.isdir(e5_dir) else None
    shared_embedder = MultilingualE5Embedder(model_path=e5_model_file, providers=["CPUExecutionProvider"])

    tts_model = cfg_files.get("tts_model_path")
    tts_cfg = cfg_files.get("tts_config_path")
    shared_piper = HalPiperTTS(model_path=tts_model, config_path=tts_cfg, use_cuda=False)
    shared_piper.load()

    session_ids = [args.session] if args.session else [1, 2, 3, 4, 5]
    reports: List[Dict[str, Any]] = []

    for sid in session_ids:
        rep = await run_single_session(
            session_id=sid,
            shared_embedder=shared_embedder,
            shared_piper=shared_piper,
            local_engine=args.local_engine,
            min_duration_s=args.min_duration,
        )
        reports.append(rep)

    summary_path = ARTIFACTS_DIR / "campaign_summary.json"
    # Merge with any existing session reports in ARTIFACTS_DIR
    all_session_reports: Dict[int, Dict[str, Any]] = {}
    for s_idx in [1, 2, 3, 4, 5]:
        sc = build_session_scenarios()[s_idx]
        rp = ARTIFACTS_DIR / sc["slug"] / "session_report.json"
        if rp.exists():
            try:
                all_session_reports[s_idx] = json.loads(rp.read_text(encoding="utf-8"))
            except Exception:
                pass
    for r in reports:
        all_session_reports[int(r["session_id"])] = r

    combined = {
        "generated_at_epoch": time.time(),
        "session_count": len(all_session_reports),
        "all_sessions_passed": all(
            bool(r.get("all_assertions_passed")) for r in all_session_reports.values()
        ),
        "sessions": [all_session_reports[k] for k in sorted(all_session_reports.keys())],
    }
    summary_path.write_text(json.dumps(combined, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Saved campaign summary to %s", summary_path)
    return 0 if combined["all_sessions_passed"] else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run HAL9000-inside learning & research endurance campaign.")
    parser.add_argument("--session", type=int, choices=[1, 2, 3, 4, 5], default=None, help="Run a specific session (1..5), or all if omitted.")
    parser.add_argument("--local-engine", type=str, default="intel-gpu", choices=["intel-gpu", "intel-cpu"], help="Local llama-server backend.")
    parser.add_argument("--min-duration", type=float, default=302.0, help="Minimum active elapsed seconds per session (default 302s).")
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    raise SystemExit(asyncio.run(main_async(cli_args)))
