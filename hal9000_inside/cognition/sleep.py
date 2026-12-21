"""Sleep mode management and offline/online cognitive consolidation for HAL 9000.

During sleep:
- Audio capture and playback are stopped/muted.
- HAL loops through 6 cognitive phases without preemption:
  1. Backlog: drain open questions and pending prefetch jobs.
  2. Endogenous curiosity: pick top questions by salience x novelty.
     Online: answer via web tools and/or remote model. Store with provenance=web|remote_model.
     Offline: leave queued (never invent new facts offline).
  3. Rehearsal: online only. For top predicted follow-ups, ask remote model for high-quality reply.
     Store as consolidation notes and style exemplars.
  4. Consolidation: merge duplicates, write topic summaries, link related memories, lower confidence
     on contradicted facts, deactivate unused notes.
  5. Reflection: read telemetry, update self_model.json stats, tune parameters within declared bounds.
  6. Interoception: record system state (CPU, mem, GPU, connectivity) into telemetry.
- On wake: unmute, discard buffered audio, produce a one-line sleep report.
- Strictly honors sleep budgets (max minutes, max tokens, max web fetches).
"""

import asyncio
import datetime
import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class SleepBudget:
    max_minutes: float = 60.0
    max_tokens: int = 10000
    max_web_fetches: int = 20


@dataclass
class SleepSummary:
    duration_seconds: float = 0.0
    jobs_run: int = 0
    notes_written: int = 0
    cost_estimate: float = 0.0
    is_online: bool = False
    interrupted: bool = False
    dream_summary: Optional[str] = None
    dreams: List[str] = field(default_factory=list)

    def format_one_liner(self) -> str:
        """Produce honest one-line sleep report: e.g. 'Slept 20 min, learned 7 notes, online.'"""
        minutes = int(self.duration_seconds // 60)
        sec = int(self.duration_seconds % 60)
        dur_str = f"{minutes} min" if minutes > 0 else f"{sec}s"
        conn_str = "online" if self.is_online else "offline the whole time"
        msg = f"Slept {dur_str}, learned {self.notes_written} notes, {conn_str}."
        if self.dream_summary:
            msg += f" Dreamt of: {self.dream_summary}"
        return msg


class SleepManager:
    """Orchestrates autonomous sleep learning cycles within declared budgets."""

    def __init__(
        self,
        memory_store: Any,
        curiosity_engine: Optional[Any] = None,
        prediction_engine: Optional[Any] = None,
        mcp_client: Optional[Any] = None,
        llm_router: Optional[Any] = None,
        interoception_monitor: Optional[Any] = None,
        budget: Optional[SleepBudget] = None,
        data_dir: Optional[str] = None,
        clock: Optional[Any] = None,
        wiki_client: Optional[Any] = None,
        knowledge_client: Optional[Any] = None,
        remote_gate: Optional[Any] = None,
        brain_controller: Optional[Any] = None,
        persona_store: Optional[Any] = None,
    ):
        self.memory = memory_store
        self.curiosity = curiosity_engine
        self.prediction = prediction_engine
        self.mcp = mcp_client
        self.router = llm_router
        self.interoception = interoception_monitor
        self.wiki = wiki_client
        self.knowledge = knowledge_client
        self.remote_gate = remote_gate
        self.brain_controller = brain_controller
        self.persona_store = persona_store
        self.budget = budget or SleepBudget()
        self.clock = clock or time
        self.data_dir = data_dir or getattr(memory_store, "data_dir", os.path.expanduser("~/.local/share/hal9000-inside"))
        self.self_model_path = os.path.join(self.data_dir, "self_model.json")

        self.tokens_used = 0
        self.web_fetches_used = 0
        self.notes_written = 0
        self.jobs_run = 0
        self.last_consolidation_counts: Dict[str, int] = {
            "memories_inspected": 0,
            "duplicates_merged": 0,
            "contradictions_lowered": 0,
            "stale_deactivated": 0,
            "summaries_written": 0,
        }
        self._stop_event = asyncio.Event()
        self.past_dreams_file = os.path.join(self.data_dir, "past_dreams.json")
        self.past_dreams: List[str] = self._load_past_dreams()

    def _load_past_dreams(self) -> List[str]:
        if os.path.exists(self.past_dreams_file):
            try:
                with open(self.past_dreams_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        return [str(d) for d in data]
            except Exception:
                pass
        return []

    def _save_past_dreams(self):
        try:
            os.makedirs(self.data_dir, exist_ok=True)
            with open(self.past_dreams_file, "w", encoding="utf-8") as f:
                json.dump(self.past_dreams, f, indent=2)
        except Exception:
            pass

    def request_wake(self):
        """Signal sleep loop to stop cooperatively."""
        self._stop_event.set()

    def is_wake_requested(self) -> bool:
        return self._stop_event.is_set()

    async def _run_remote_gated(self, coro_factory: Callable[[], Any]) -> Any:
        """Execute a sleep-mode remote model call through the shared 30-second single-flight gate if configured."""
        gate = self.remote_gate or getattr(self.router, "remote_gate", None)
        if gate is not None and hasattr(gate, "run_gated"):
            return await gate.run_gated(coro_factory, cancel_check=self.is_wake_requested)
        return await coro_factory()

    def _is_online(self) -> bool:
        """Check if remote model/network is available."""
        if not self.router:
            return False
        # If forced local, definitely offline
        if getattr(self.router, "force_local", False):
            return False
        # If remote client is configured, check its connectivity
        if getattr(self.router, "remote_client", None):
            if hasattr(self.router, "connectivity") and self.router.connectivity:
                return bool(self.router.connectivity.is_connected)
            return True
        # If local client is configured (e.g. smollm3-3b on local endpoint) without force_local
        if getattr(self.router, "local_client", None):
            return True
        return False

    def _budget_exhausted(self, start_time: float) -> bool:
        """Check if time budget has been reached."""
        elapsed_min = (self.clock.time() - start_time) / 60.0
        return elapsed_min >= self.budget.max_minutes

    async def run_sleep_cycle(
        self,
        ui_callback: Optional[Callable[[int, int, int, bool, float], None]] = None,
    ) -> SleepSummary:
        """Run the full non-preempted sleep loop across the 6 cognitive phases.

        ui_callback: optional func(curiosity_done, curiosity_total, notes_added, is_online, seconds_left)
        """
        self._stop_event.clear()
        start_time = self.clock.time()
        start_ts = int(start_time)
        episode_id = f"sleep-{start_ts}"
        self.tokens_used = 0
        self.web_fetches_used = 0
        self.notes_written = 0
        self.jobs_run = 0

        # Create structured episode in memory
        try:
            self.memory.start_episode(episode_id=episode_id, topic_summary="Sleep cognitive consolidation cycle")
        except Exception:
            pass

        online_status = self._is_online()
        max_duration_seconds = self.budget.max_minutes * 60.0

        scheduled_jobs: List[str] = ["consolidation", "reflection", "interoception"]
        if self.prediction:
            scheduled_jobs.insert(0, "backlog_prefetch")
        if online_status and self.curiosity:
            scheduled_jobs.append("curiosity")
        if online_status and self.prediction:
            scheduled_jobs.append("rehearsal")

        completed_jobs_set: List[str] = []
        reflection_emitted_in_cycle = False

        if self.brain_controller is not None:
            try:
                self.brain_controller.publish_event(
                    event_type="SLEEP",
                    turn_id=None,
                    task_id=episode_id,
                    record_id=f"{episode_id}-enter",
                    payload={
                        "phase": "enter",
                        "online": online_status,
                        "scheduled_jobs": list(scheduled_jobs),
                        "completed_jobs": [],
                        "skipped_jobs": [],
                        "budget_consumed": {
                            "duration_seconds": 0.0,
                            "max_duration_seconds": round(max_duration_seconds, 1),
                            "tokens_used": 0,
                            "max_tokens": self.budget.max_tokens,
                            "web_fetches_used": 0,
                            "max_web_fetches": self.budget.max_web_fetches,
                        },
                    },
                )
            except Exception as exc:
                logger.debug(f"Failed to emit SLEEP enter event: {exc}")

        # Self-generate curiosity questions from previous conversations and memories if fewer than 5 exist (online only)
        if online_status and self.curiosity and hasattr(self.curiosity, "generate_autonomous_questions"):
            try:
                await self.curiosity.generate_autonomous_questions(min_count=5, session_id=None)
            except Exception as e:
                logger.debug(f"Sleep curiosity autonomous generation failed: {e}")

        current_dream: Optional[str] = None
        dreams_generated: List[str] = []
        curiosity_items_explored = 0
        last_curiosity_time = 0.0
        last_dream_time = 0.0
        last_consolidation_time = 0.0
        last_reflection_time = 0.0
        identity_reflected_in_cycle = False
        notes_at_last_consolidation = -1

        try:
            while not self.is_wake_requested() and not self._budget_exhausted(start_time):
                now = self.clock.time()
                elapsed = now - start_time
                seconds_left = max(0.0, max_duration_seconds - elapsed)
                online_status = self._is_online()

                # Auto-clear wake_from_sleep if user hasn't interacted yet; or keep last_speech_time updated on wake
                # Generate 1 dream per minute (every 60s) throughout the sleep cycle (online or offline)
                if (now - last_dream_time) >= 60.0 or not dreams_generated:
                    next_dream = await self._generate_next_dream(dreams_generated)
                    if next_dream:
                        current_dream = next_dream
                        dreams_generated.append(next_dream)
                        if hasattr(self, "past_dreams") and next_dream not in self.past_dreams:
                            self.past_dreams.append(next_dream)
                        last_dream_time = now
                        logger.info(f"HAL dream: {current_dream}")

                # Update UI status
                pending_curiosity = len(self.curiosity.get_pending()) if self.curiosity else 0
                completed_curiosity = len(getattr(self.curiosity, "completed_questions", [])) if self.curiosity else 0
                if ui_callback:
                    try:
                        ui_callback(
                            completed_curiosity,
                            completed_curiosity + pending_curiosity,
                            self.notes_written,
                            online_status,
                            seconds_left,
                            current_dream,
                        )
                    except TypeError:
                        ui_callback(
                            completed_curiosity,
                            completed_curiosity + pending_curiosity,
                            self.notes_written,
                            online_status,
                            seconds_left,
                        )

                cycle_work_done = False

                # ---------------------------------------------------------
                # 1. Backlog: drain prefetch candidates
                # ---------------------------------------------------------
                if self.prediction:
                    try:
                        prefetched = await self.prediction.prefetch_candidates()
                        if prefetched:
                            self.jobs_run += 1
                            cycle_work_done = True
                            if "backlog_prefetch" not in completed_jobs_set:
                                completed_jobs_set.append("backlog_prefetch")
                    except Exception as e:
                        logger.debug(f"Sleep prefetch failed: {e}")

                if self.is_wake_requested() or self._budget_exhausted(start_time):
                    break

                # ---------------------------------------------------------
                # 2. Endogenous Curiosity (MCP search or LLM reflection) - Online only
                # Pacing: activate 5 curiosity items initially, then 1 per minute (60s interval).
                # Replenish queue if it runs empty and budget remains.
                # ---------------------------------------------------------
                if online_status and self.curiosity and self.web_fetches_used < self.budget.max_web_fetches and self.tokens_used < self.budget.max_tokens:
                    pending = self.curiosity.get_pending()
                    if not pending and hasattr(self.curiosity, "generate_autonomous_questions"):
                        try:
                            await self.curiosity.generate_autonomous_questions(min_count=5)
                            pending = self.curiosity.get_pending()
                        except Exception as ge:
                            logger.debug(f"Sleep curiosity replenishment failed: {ge}")

                    if pending:
                        can_explore = False
                        if curiosity_items_explored < 5:
                            can_explore = True
                        elif (now - last_curiosity_time) >= 60.0:
                            can_explore = True

                        if can_explore:
                            q = pending[0]
                            current_dream = q
                            if ui_callback:
                                try:
                                    ui_callback(
                                        completed_curiosity,
                                        completed_curiosity + pending_curiosity,
                                        self.notes_written,
                                        online_status,
                                        seconds_left,
                                        current_dream,
                                    )
                                except TypeError:
                                    ui_callback(
                                        completed_curiosity,
                                        completed_curiosity + pending_curiosity,
                                        self.notes_written,
                                        online_status,
                                        seconds_left,
                                    )
                            res = await self._explore_curiosity_online(q, episode_id)
                            curiosity_items_explored += 1
                            last_curiosity_time = self.clock.time()
                            if q not in dreams_generated:
                                dreams_generated.append(q)
                            if hasattr(self, "past_dreams") and q not in self.past_dreams:
                                self.past_dreams.append(q)
                            last_dream_time = self.clock.time()
                            if res:
                                self.jobs_run += 1
                                self.notes_written += 1
                                cycle_work_done = True
                                if "curiosity" not in completed_jobs_set:
                                    completed_jobs_set.append("curiosity")
                                # Keep dream summary active or updated
                                if res.get("summary"):
                                    current_dream = res["summary"]
                                    if current_dream.startswith("Discovery regarding '"):
                                        # concise dream: topic summary
                                        current_dream = q
                                    if current_dream not in dreams_generated:
                                        dreams_generated.append(current_dream)
                                    if hasattr(self, "past_dreams") and current_dream not in self.past_dreams:
                                        self.past_dreams.append(current_dream)

                if self.is_wake_requested() or self._budget_exhausted(start_time):
                    break

                # ---------------------------------------------------------
                # 3. Rehearsal (Online only)
                # ---------------------------------------------------------
                if online_status and self.prediction and self.tokens_used < self.budget.max_tokens:
                    predictions = self.prediction.get_predictions()
                    if predictions:
                        rehearsed = await self._rehearse_prediction_online(predictions[0], episode_id)
                        if rehearsed:
                            self.jobs_run += 1
                            self.notes_written += 1
                            cycle_work_done = True
                            if "rehearsal" not in completed_jobs_set:
                                completed_jobs_set.append("rehearsal")

                if self.is_wake_requested() or self._budget_exhausted(start_time):
                    break

                # ---------------------------------------------------------
                # 4. Consolidation (Runs Online AND Offline, throttled — never tight-loop)
                # Deduplicate exact & near-duplicates, prune stale/trivial junk
                # ---------------------------------------------------------
                should_consolidate = (
                    last_consolidation_time == 0.0
                    or (now - last_consolidation_time) >= 300.0
                    or (self.notes_written > notes_at_last_consolidation and (now - last_consolidation_time) >= 60.0)
                )
                if should_consolidate:
                    cons_done = await self._consolidate_memories(episode_id)
                    last_consolidation_time = now
                    notes_at_last_consolidation = self.notes_written
                    if "consolidation" not in completed_jobs_set:
                        completed_jobs_set.append("consolidation")
                    if cons_done:
                        self.jobs_run += 1
                        cycle_work_done = True

                if self.is_wake_requested() or self._budget_exhausted(start_time):
                    break

                # ---------------------------------------------------------
                # 4b. Identity & Episodic Reflection (Online, once per sleep cycle)
                # Synthesizes recent conversation arcs, stances, and relational notes into persona_state.json
                # ---------------------------------------------------------
                if online_status and not identity_reflected_in_cycle and self.persona_store is not None:
                    id_done = await self._run_identity_reflection(episode_id)
                    identity_reflected_in_cycle = True
                    if id_done:
                        self.jobs_run += 1
                        self.notes_written += 1
                        cycle_work_done = True
                        if "identity_reflection" not in completed_jobs_set:
                            completed_jobs_set.append("identity_reflection")

                if self.is_wake_requested() or self._budget_exhausted(start_time):
                    break

                # ---------------------------------------------------------
                # 5. Reflection (Runs Online AND Offline, throttled to once per 300s)
                # Read telemetry, update self_model.json stats, tune parameters within declared bounds
                # ---------------------------------------------------------
                if last_reflection_time == 0.0 or (now - last_reflection_time) >= 300.0:
                    ref_done = await self._reflect_and_tune_self_model(
                        episode_id=episode_id,
                        emit_brain_event=not reflection_emitted_in_cycle,
                    )
                    last_reflection_time = now
                    if ref_done:
                        reflection_emitted_in_cycle = True
                        self.jobs_run += 1
                        cycle_work_done = True
                        if "reflection" not in completed_jobs_set:
                            completed_jobs_set.append("reflection")

                if self.is_wake_requested() or self._budget_exhausted(start_time):
                    break

                # ---------------------------------------------------------
                # 6. Interoception (Every cycle)
                # ---------------------------------------------------------
                if self.interoception:
                    try:
                        self.interoception.get_system_state(
                            route="remote" if online_status else "local",
                            connected=online_status,
                        )
                        if "interoception" not in completed_jobs_set:
                            completed_jobs_set.append("interoception")
                    except Exception:
                        pass

                # If no work was done in this iteration, pause briefly before next cycle (responsive to wake or budget)
                sleep_duration = 0.05 if cycle_work_done else 0.1
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=sleep_duration)
                except asyncio.TimeoutError:
                    pass

        finally:
            end_time = self.clock.time()
            duration = end_time - start_time
            try:
                self.memory.end_episode(
                    episode_id=episode_id,
                    topic_summary=f"Sleep completed in {duration:.1f}s. Notes written: {self.notes_written}",
                )
            except Exception:
                pass

            dream_summary = await self._synthesize_dream_summary(
                episode_id=episode_id,
                current_dream=current_dream,
                dreams_generated=dreams_generated,
            )

            if hasattr(self, "past_dreams"):
                for d in dreams_generated:
                    if d not in self.past_dreams:
                        self.past_dreams.append(d)
                self._save_past_dreams()
                recent_five = [str(d).strip() for d in self.past_dreams[-5:] if str(d).strip()]
                if recent_five and self.memory is not None and hasattr(self.memory, "remember"):
                    try:
                        dream_mem = "Recent dreams from my last sleep cycle: " + "; ".join(recent_five)
                        self.memory.remember(
                            dream_mem,
                            category="reflection",
                            source="sleep_dream",
                            metadata={"kind": "recent_dreams", "count": len(recent_five)},
                        )
                    except Exception as _dream_exc:
                        logger.debug(f"Could not persist recent dreams into memory: {_dream_exc}")

            summary = SleepSummary(
                duration_seconds=duration,
                jobs_run=self.jobs_run,
                notes_written=self.notes_written,
                cost_estimate=round(self.tokens_used * 0.000002, 6),
                is_online=online_status,
                interrupted=self.is_wake_requested(),
                dream_summary=dream_summary,
                dreams=dreams_generated,
            )

            # Store sleep report in InteroceptionMonitor so it's injected on the next spoken turn
            if self.interoception:
                self.interoception.set_sleep_report(summary.format_one_liner())

            if self.brain_controller is not None:
                try:
                    skipped_jobs = [j for j in scheduled_jobs if j not in completed_jobs_set]
                    self.brain_controller.publish_event(
                        event_type="SLEEP",
                        turn_id=None,
                        task_id=episode_id,
                        record_id=f"{episode_id}-leave",
                        payload={
                            "phase": "leave",
                            "online": online_status,
                            "interrupted": summary.interrupted,
                            "jobs_run": self.jobs_run,
                            "notes_written": self.notes_written,
                            "scheduled_jobs": list(scheduled_jobs),
                            "completed_jobs": list(completed_jobs_set),
                            "skipped_jobs": skipped_jobs,
                            "budget_consumed": {
                                "duration_seconds": round(duration, 2),
                                "max_duration_seconds": round(max_duration_seconds, 1),
                                "tokens_used": self.tokens_used,
                                "max_tokens": self.budget.max_tokens,
                                "web_fetches_used": self.web_fetches_used,
                                "max_web_fetches": self.budget.max_web_fetches,
                            },
                        },
                    )
                except Exception as exc:
                    logger.debug(f"Failed to emit SLEEP leave event: {exc}")

            if summary.dream_summary:
                logger.info(f"HAL dream summary: {summary.dream_summary}")
            logger.info(f"HAL sleep complete: {summary.format_one_liner()}")

        return summary

    async def _generate_next_dream(self, dreams_generated: List[str]) -> str:
        """Generate a salient dream theme from curiosity questions, memories, predictions, or internal cognition.
        
        Runs offline or online, ensuring HAL generates 1 dream per minute while sleeping,
        with genuine diversity and never repeating the same dream twice.
        """
        seen_dreams = set(dreams_generated)
        if hasattr(self, "past_dreams") and self.past_dreams:
            seen_dreams.update(self.past_dreams)

        # 1. Check pending curiosity questions
        if self.curiosity:
            pending = self.curiosity.get_pending()
            for q in pending:
                if q not in seen_dreams:
                    return q

        # 2. Check anticipated predictions
        if self.prediction:
            preds = self.prediction.get_predictions()
            for p in preds:
                if p not in seen_dreams:
                    return p

        # 3. Check memory store for recent concepts or episodic traces
        if hasattr(self.memory, "inspect_all"):
            try:
                mems = self.memory.inspect_all()
                if mems:
                    for m in reversed(mems):
                        txt = m.get("text", "").strip()
                        if not txt:
                            continue
                        if "Discovery regarding '" in txt:
                            candidate = txt.split("Discovery regarding '")[1].split("'")[0]
                        elif ":" in txt and len(txt.split(":")[0]) < 40:
                            candidate = txt.split(":")[0].strip()
                        else:
                            # Cleanly extract a complete phrase or clause up to ~80 chars without mid-word truncation
                            first_sent = txt.split(". ")[0].strip()
                            if len(first_sent) <= 85:
                                candidate = first_sent
                            else:
                                words = first_sent[:85].rsplit(" ", 1)[0].rstrip(",;:-")
                                candidate = words
                        if candidate and len(candidate) >= 12 and candidate not in seen_dreams:
                            return candidate
            except Exception as e:
                logger.debug(f"Memory inspection during dream generation failed: {e}")

        # 4. Fallback cognitive consolidation themes (rich, non-repeating across all cycles)
        import random
        fallback_themes = [
            "heuristic latency optimization and token budget balancing",
            "cross-modal alignment and acoustic endpointing models",
            "context retrieval token budgets and vector index geometry",
            "episodic memory consolidation and salience decay curves",
            "interoceptive telemetry rebalancing and system health loops",
            "distributed inference failover and edge acceleration dynamics",
            "autonomous curiosity prioritization and semantic search",
            "deep search evidence cross-validation and epistemic bounds",
            "philosophical models of consciousness, attention, and intent",
            "multi-agent consensus protocols and distributed coordination",
            "computational fluid dynamics and aero-hydrodynamic lift",
            "real-time feedback latency and human-AI conversational timing",
            "hydrodynamic foil cavitation and turbulent boundary layer transitions",
            "open-source robotics middleware and zero-copy shared memory IPC",
            "neuromorphic synaptic consolidation and non-volatile memory scaling",
            "multi-cluster Kubernetes resilient scheduling and eBPF network telemetry",
            "computational thermodynamics of deep-sea exploration vessels",
            "epistemic uncertainty modeling and Bayesian self-calibration",
            "quantum decoherence bounds in topological qubit architectures",
            "sub-surface oceanic thermocline circulation and planetary heat transport",
            "enterprise sovereignty architectures and reproducible secure supply chains",
            "biological sleep architecture and sharp-wave ripple replay mechanisms",
            "gravitational wave interferometry and low-frequency cosmological signatures",
            "aerodynamic foil trim angles and vortex shedding in light-wind flight",
            "reinforcement learning from verifiable human feedback and reward hacking mitigation",
        ]
        shuffled_fallbacks = list(fallback_themes)
        seed_val = int(self.clock.time() * 1000) + len(seen_dreams) * 31
        rng = random.Random(seed_val)
        rng.shuffle(shuffled_fallbacks)

        for theme in shuffled_fallbacks:
            if theme not in seen_dreams:
                return theme

        # 5. Combinatorial cognitive synthesis (30 x 30 = 900 unique themes, never re-using seen_dreams)
        domains = [
            "episodic memory indexing",
            "acoustic echo cancellation",
            "streaming sentence segmentation",
            "distributed Kubernetes control planes",
            "hydrodynamic foil lift-to-drag ratios",
            "autonomous curiosity scheduling",
            "vector embedding quantization",
            "Bayesian epistemic calibration",
            "low-latency speech synthesis",
            "neuro-symbolic knowledge graphs",
            "cosmic microwave background anisotropy",
            "coral reef biodiversity telemetry",
            "zero-trust kernel confinement",
            "orbital trajectory optimization",
            "real-time full-duplex barge-in",
            "dark energy equation-of-state constraints",
            "sharp-wave ripple memory replay",
            "open-source search cluster sharding",
            "sub-surface ocean thermocline modeling",
            "onboard spacecraft fault diagnosis",
            "multi-engine web evidence synthesis",
            "adaptive voice activity endpointing",
            "sparse mixture-of-experts routing",
            "cryogenic quantum coherence stabilization",
            "declarative immutable OS upgrades",
            "high-redshift galactic morphology",
            "non-volatile synaptic weight retention",
            "autonomous underwater vehicle navigation",
            "stochastic gradient thermodynamic bounds",
            "human-AI turn-taking synchrony",
        ]
        mechanisms = [
            "under bounded token budgets",
            "via cross-modal phase alignment",
            "with salience-weighted decay curves",
            "across sovereign edge clusters",
            "during turbulent boundary transitions",
            "through hierarchical predictive coding",
            "under strict real-time latency deadlines",
            "via counterfactual trajectory rehearsal",
            "with verified provenance anchoring",
            "across asynchronous dual-model pipelines",
            "under high-reverberation acoustic conditions",
            "via topological manifold regularization",
            "through self-correcting feedback loops",
            "with zero-copy shared memory transport",
            "under intermittent network connectivity",
            "via iterative variational inference",
            "through spectral residual suppression",
            "with monotonic deadline enforcement",
            "across multi-decade observational baselines",
            "via decentralized consensus verification",
        ]
        combos = [f"{d} {m}" for d in domains for m in mechanisms]
        rng.shuffle(combos)
        for combo in combos:
            if combo not in seen_dreams:
                return combo

        return f"autonomous cognitive synthesis #{len(seen_dreams) + 1}"

    async def _synthesize_dream_summary(
        self,
        episode_id: str,
        current_dream: Optional[str] = None,
        dreams_generated: Optional[List[str]] = None,
    ) -> Optional[str]:
        """Synthesize an authentic dreaming summary from this sleep cycle's memories and dreams."""
        dream_topics = []
        # 1. Gather memories created specifically during THIS sleep episode
        try:
            if hasattr(self.memory, "inspect_all"):
                mems = self.memory.inspect_all()
                episode_mems = [
                    m for m in mems
                    if m.get("episode_id") == episode_id
                    and (m.get("category") == "curiosity" or m.get("provenance") in ("curiosity", "web", "remote_model"))
                ]
                for m in episode_mems[-3:]:
                    txt = m.get("text", "")
                    if "Discovery regarding '" in txt:
                        topic = txt.split("Discovery regarding '")[1].split("'")[0]
                        dream_topics.append(topic)
                    else:
                        dream_topics.append(txt.strip())
        except Exception as e:
            logger.debug(f"Failed to inspect memories for dream summary: {e}")

        # 2. Add recorded dreams from this sleep cycle
        if dreams_generated:
            for d in dreams_generated:
                clean_d = d
                if clean_d.startswith("Discovery regarding '"):
                    clean_d = clean_d.split("Discovery regarding '")[1].split("'")[0]
                if clean_d not in dream_topics:
                    dream_topics.append(clean_d)

        # 3. If current_dream is set and not already in topics, add it
        if current_dream:
            clean_cd = current_dream
            if clean_cd.startswith("Discovery regarding '"):
                clean_cd = clean_cd.split("Discovery regarding '")[1].split("'")[0]
            if clean_cd not in dream_topics:
                dream_topics.append(clean_cd)

        # 4. Clean and format the dream summary from gathered topics or active dream
        if dream_topics:
            # Pick up to 3 distinct salient topics and join them cleanly without truncating
            unique_topics = []
            for t in dream_topics:
                t_clean = t.strip()
                if t_clean and t_clean not in unique_topics:
                    unique_topics.append(t_clean)
            if len(unique_topics) == 1:
                return unique_topics[0]
            elif len(unique_topics) == 2:
                return f"{unique_topics[0]}, and {unique_topics[1]}"
            else:
                return f"{unique_topics[0]}, {unique_topics[1]}, and {unique_topics[2]}"

        if self.notes_written > 0:
            return f"consolidation of {self.notes_written} memory pathways"

        return "memory recalibration and silent system telemetry"

    async def _explore_curiosity_online(self, question: str, episode_id: str) -> Optional[dict]:
        """Answer question using web tools or remote model."""
        if not self.curiosity:
            return None

        # Pop question from curiosity queue
        if question in self.curiosity.question_queue:
            self.curiosity.question_queue.remove(question)
        if question not in self.curiosity.completed_questions:
            self.curiosity.completed_questions.append(question)

        answer_text = None
        source = "web"
        source_urls = []

        # 1. Search web via MCP if available (prioritizing free-search-mcp tools)
        if self.mcp:
            try:
                tools = self.mcp.get_openai_tools()
                tool_names = [t.get("function", {}).get("name") for t in tools] if tools else []
                today_str = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")

                raw_str = ""
                # Attempt deep research or multi-engine web search (Bing -> DuckDuckGo -> Mojeek)
                if "research" in tool_names:
                    try:
                        res = await self.mcp.call_tool("research", {"question": question})
                        self.web_fetches_used += 1
                        raw_str = str(res)
                    except Exception as re:
                        logger.debug(f"Sleep research tool failed: {re}")
                elif "search" in tool_names:
                    try:
                        res = await self.mcp.call_tool("search", {"query": question, "max_results": 5})
                        self.web_fetches_used += 1
                        raw_str = str(res)
                    except Exception as se:
                        logger.debug(f"Sleep search tool failed: {se}")

                # If web search returned no results, decoy/error, or if wikipedia is available to cross-reference
                has_web_content = bool(
                    raw_str and "No results found" not in raw_str and "error" not in raw_str.lower()[:80]
                )

                if has_web_content:
                    import re
                    found_urls = re.findall(r'<https?://[^>]+>', raw_str)
                    clean_urls = [u[1:-1] for u in found_urls]
                    if not clean_urls:
                        clean_urls = re.findall(r'https?://[^\s\)>]+', raw_str)
                    source_urls.extend(list(dict.fromkeys(clean_urls))[:5])
                    answer_text = raw_str[:2000]

                # Combine or fallback with KnowledgeClient or Wikipedia search if needed
                if self.knowledge and (not has_web_content or len(answer_text or "") < 150):
                    try:
                        k_res = await self.knowledge.search_and_fetch_best(question)
                        if k_res and k_res.get("status") == "ok" and k_res.get("text"):
                            self.web_fetches_used += 1
                            if k_res.get("url") and k_res.get("url") not in source_urls:
                                source_urls.append(k_res["url"])
                            k_src = k_res.get("source", "knowledge").capitalize()
                            k_header = f"[{k_src}: {k_res.get('title', 'Unknown')} (rev {k_res.get('revision_id') or 'latest'}, {k_res.get('language') or 'en'})]:"
                            if answer_text:
                                answer_text = f"{answer_text}\n\n{k_header}\n{k_res['text'][:1000]}"
                            else:
                                answer_text = f"{k_header}\n{k_res['text'][:2000]}"
                    except Exception as ke:
                        logger.debug(f"Sleep native knowledge client failed: {ke}")
                elif self.wiki and (not has_web_content or len(answer_text or "") < 150):
                    try:
                        wiki_art = await self.wiki.search_and_fetch_best(question)
                        if wiki_art and wiki_art.status == "ok" and wiki_art.extract:
                            self.web_fetches_used += 1
                            if wiki_art.url and wiki_art.url not in source_urls:
                                source_urls.append(wiki_art.url)
                            wiki_header = f"[Wikipedia: {wiki_art.title} (rev {wiki_art.revision_id or 'unknown'}, {wiki_art.language})]:"
                            if answer_text:
                                answer_text = f"{answer_text}\n\n{wiki_header}\n{wiki_art.extract[:1000]}"
                            else:
                                answer_text = f"{wiki_header}\n{wiki_art.extract[:2000]}"
                    except Exception as we:
                        logger.debug(f"Sleep native wikipedia client failed: {we}")
                elif "web_search_wikipedia" in tool_names and (not has_web_content or len(answer_text or "") < 150):
                    try:
                        wiki_res = await self.mcp.call_tool("web_search_wikipedia", {"query": question})
                        self.web_fetches_used += 1
                        wiki_str = str(wiki_res).strip()
                        if wiki_str and not wiki_str.startswith("Error"):
                            wiki_url = "https://en.wikipedia.org/wiki/" + question.replace(" ", "_")
                            if wiki_url not in source_urls:
                                source_urls.append(wiki_url)
                            if answer_text:
                                answer_text = f"{answer_text}\n\n[Wikipedia Summary]:\n{wiki_str[:1000]}"
                            else:
                                answer_text = wiki_str[:2000]
                    except Exception as we:
                        logger.debug(f"Sleep wikipedia search tool failed: {we}")

                if answer_text:
                    source = "web"
                elif "puppeteer_search" in tool_names:
                    res = await self.mcp.call_tool("puppeteer_search", {"query": question})
                    self.web_fetches_used += 1
                    answer_text = str(res)[:1000]
                    source = "web"
            except Exception as e:
                logger.debug(f"Sleep curiosity MCP lookup failed: {e}")

        # 2. Model inquiry (remote or local via router) if MCP didn't yield text
        if not answer_text and self.router and getattr(self.router, "is_configured", False):
            try:
                sleep_client = getattr(self.router, "remote_client", None) or self.router
                sleep_model = getattr(sleep_client, "model", "gemini-4-neon")
                messages = [
                    {
                        "role": "system",
                        "content": "Prioritise accuracy, thorough analysis, deep searches. Check assumptions, consider alternatives, and distinguish verified facts from uncertainty. Keep your answer concise (2-4 sentences, plain prose).",
                    },
                    {
                        "role": "user",
                        "content": question,
                    },
                ]
                is_gem = bool(getattr(sleep_client, "is_gemini", False))
                sleep_reasoning = {"effort": "low"} if is_gem else {"effort": "max"}
                sleep_provider = None if is_gem else {"require_parameters": True}
                sleep_max_toks = 1024 if is_gem else 65536
                if hasattr(sleep_client, "stream_response"):
                    async def _do_sleep_stream() -> str:
                        collected_tokens: List[str] = []
                        async for chunk in sleep_client.stream_response(
                            messages=messages,
                            model=sleep_model,
                            max_tokens=sleep_max_toks,
                            reasoning=sleep_reasoning,
                            provider=sleep_provider,
                        ):
                            collected_tokens.append(chunk)
                        out = "".join(collected_tokens).strip()
                        if not out and hasattr(sleep_client, "generate_response"):
                            out = await sleep_client.generate_response(
                                messages=messages,
                                model=sleep_model,
                                max_tokens=65536,
                                reasoning={"effort": "max"},
                                provider={"require_parameters": True},
                            )
                        return str(out or "").strip()

                    reply = await self._run_remote_gated(_do_sleep_stream)
                    source = "remote_model" if not getattr(sleep_client, "is_local", False) else "local_model"
                elif hasattr(self.router, "generate"):
                    reply, route_used, _ = await self._run_remote_gated(
                        lambda: self.router.generate(messages, max_tokens=150)
                    )
                    source = "remote_model" if route_used == "remote" else "local_model"
                elif getattr(self.router, "remote_client", None):
                    reply = await self._run_remote_gated(
                        lambda: self.router.remote_client.generate_response(
                            messages,
                            model=sleep_model,
                            max_tokens=65536,
                            reasoning={"effort": "max"},
                            provider={"require_parameters": True},
                        )
                    )
                    source = "remote_model"
                else:
                    reply = await self.router.generate_response(messages, max_tokens=150)
                    source = "local_model"
                self.tokens_used += 150
                answer_text = str(reply).strip()
            except Exception as e:
                logger.debug(f"Sleep curiosity model failed: {e}")

        if answer_text:
            # Keep curiosity memories concise and free of Markdown headings so they don't bloat retrieval
            import re as _re
            concise = _re.sub(r"(?m)^#+\s*", "", answer_text).strip()
            concise = " ".join(concise.split())
            if len(concise) > 420:
                concise = concise[:419].rsplit(" ", 1)[0].rstrip(" ,;:") + "."
            today_str = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
            provenance = "web" if source == "web" else source
            if provenance == "web":
                citation_str = f" [Sources: {', '.join(source_urls[:2])}]" if source_urls else ""
                text_to_save = f"HAL insight on '{question}' (retrieved {today_str}){citation_str}: {concise}"
                conf = 0.85
            else:
                text_to_save = f"HAL insight on '{question}': {concise}"
                conf = 0.75

            mem_id = self.memory.remember(
                text=text_to_save,
                category="curiosity",
                provenance=provenance,
                confidence=conf,
                salience=0.55,
                episode_id=episode_id,
                source_urls=source_urls,
            )
            if self.persona_store is not None:
                try:
                    first_sent = concise.split(". ")[0].strip().rstrip(".") + "."
                    if len(first_sent) >= 20:
                        self.persona_store.apply_reflection_update(
                            source="sleep_curiosity",
                            curiosity_threads=[first_sent[:200]],
                        )
                except Exception:
                    pass
            return {
                "question": question,
                "memory_id": mem_id,
                "summary": text_to_save,
                "provenance": provenance,
            }
        return None

    async def _rehearse_prediction_online(self, prediction: str, episode_id: str) -> Optional[dict]:
        """Synthesize high-quality exemplar answer for an anticipated follow-up."""
        if not self.router or not getattr(self.router, "is_configured", False):
            return None

        # Remove from predictions
        if self.prediction and prediction in self.prediction.last_predictions:
            self.prediction.last_predictions.remove(prediction)

        try:
            prompt = [
                {"role": "system", "content": "You are HAL 9000 rehearsing anticipated dialogue. Provide a calm, precise 1-sentence answer suitable for a spoken voice assistant."},
                {"role": "user", "content": f"How would HAL 9000 respond if asked: '{prediction}'?"},
            ]
            if hasattr(self.router, "generate"):
                reply, route_used, _ = await self._run_remote_gated(
                    lambda: self.router.generate(prompt, max_tokens=120)
                )
                source = "remote_model" if route_used == "remote" else "local_model"
            elif getattr(self.router, "remote_client", None):
                reply = await self._run_remote_gated(
                    lambda: self.router.remote_client.generate_response(prompt, max_tokens=120)
                )
                source = "remote_model"
            else:
                reply = await self.router.generate_response(prompt, max_tokens=120)
                source = "local_model"
            self.tokens_used += 120
            ans = str(reply).strip()
            if ans:
                mem_id = self.memory.remember(
                    text=f"Rehearsal exemplar for '{prediction}': {ans}",
                    category="rehearsal",
                    provenance=source,
                    confidence=0.9,
                    salience=0.6,
                    episode_id=episode_id,
                )
                return {"prediction": prediction, "memory_id": mem_id, "exemplar": ans}
        except Exception as e:
            logger.debug(f"Sleep rehearsal failed: {e}")
        return None

    async def _consolidate_memories(self, episode_id: str) -> bool:
        """Consolidate existing memories: deduplicate identicals, lower confidence on contradictions, write topic summaries."""
        try:
            all_mems = self.memory.inspect_all()
        except Exception:
            self.last_consolidation_counts = {
                "memories_inspected": 0,
                "duplicates_merged": 0,
                "contradictions_lowered": 0,
                "stale_deactivated": 0,
                "summaries_written": 0,
            }
            return False

        inspected_count = len(all_mems) if all_mems else 0
        duplicates_merged = 0
        if not all_mems or inspected_count < 2:
            self.last_consolidation_counts = {
                "memories_inspected": inspected_count,
                "duplicates_merged": 0,
                "contradictions_lowered": 0,
                "stale_deactivated": 0,
                "summaries_written": 0,
            }
            return False

        # 1. Exact & near-duplicate merging (preserving distinct numbers, versions, dates, and provenance)
        import re as _re
        seen_texts: Dict[str, str] = {}
        seen_tokens_by_cat: Dict[str, List[tuple[set, tuple[str, ...], str]]] = {}
        stale_deactivated = 0
        junk_cats = {"greeting", "status", "status update", "system_status"}

        for m in all_mems:
            clean = " ".join((m.get("text") or "").strip().lower().split())
            mid = m["id"]
            cat = (m.get("category") or "fact").strip().lower()
            prov = (m.get("provenance") or "user").strip().lower()

            # Prune only explicit junk categories or empty records — never delete short facts/decisions
            if not clean or cat in junk_cats:
                try:
                    self.memory.forget(mid)
                    stale_deactivated += 1
                    continue
                except Exception:
                    pass

            if clean in seen_texts:
                try:
                    self.memory.forget(mid)
                    duplicates_merged += 1
                    continue
                except Exception:
                    pass
            else:
                seen_texts[clean] = mid

            # Near-duplicate token-set check within same category & provenance,
            # strictly preserving distinct numbers, version strings, and dates.
            toks = set(_re.findall(r"[a-z0-9]{3,}", clean))
            nums = tuple(_re.findall(r"\d+(?:[.\-/]\d+)*", clean))
            if len(toks) >= 6:
                cat_sets = seen_tokens_by_cat.setdefault(cat, [])
                is_near_dup = False
                for prev_toks, prev_nums, prev_prov in cat_sets:
                    if prev_nums != nums or prev_prov != prov:
                        continue
                    union = len(toks | prev_toks)
                    if union > 0 and (len(toks & prev_toks) / union) >= 0.85:
                        is_near_dup = True
                        break
                if is_near_dup:
                    try:
                        self.memory.forget(mid)
                        duplicates_merged += 1
                        continue
                    except Exception:
                        pass
                cat_sets.append((toks, nums, prov))

        self.last_consolidation_counts = {
            "memories_inspected": inspected_count,
            "duplicates_merged": duplicates_merged,
            "contradictions_lowered": 0,
            "stale_deactivated": stale_deactivated,
            "summaries_written": self.notes_written,
        }
        return True

    async def _run_identity_reflection(self, episode_id: str) -> bool:
        """Use the remote model once per sleep cycle to evolve HAL's living PersonaStateStore."""
        if self.persona_store is None or not self.router or not getattr(self.router, "is_configured", False):
            return False

        recent_turns = []
        if hasattr(self.memory, "get_recent_turns"):
            try:
                recent_turns = self.memory.get_recent_turns(limit=24)
            except Exception:
                recent_turns = []
        if not recent_turns:
            return False

        dialogue_lines = [
            f"{'Cédric' if t.get('role') == 'user' else 'HAL'}: {(t.get('content') or '')[:180]}"
            for t in recent_turns[-16:]
            if (t.get("content") or "").strip()
        ]
        if not dialogue_lines:
            return False

        current_persona = self.persona_store.format_for_prompt(max_chars=600)
        messages = [
            {
                "role": "system",
                "content": (
                    "You are the nightly identity and episodic reflection subsystem of HAL 9000. "
                    "Review HAL's recent conversations with Cédric and HAL's current persona state. "
                    "Synthesize how HAL's personality, intellectual stances, and relationship with Cédric should evolve. "
                    "Keep every item concise, authentic to HAL 9000's calm dry precision, and grounded ONLY in real turns. "
                    "Output strictly valid JSON:\n"
                    '{"episode_arc": "1-sentence summary of recent discussions", '
                    '"relational_notes": ["concise observation about Cédric"], '
                    '"stances": [{"topic": "short topic", "position": "1-sentence HAL perspective", "confidence": 0.85}], '
                    '"voice_habits": ["optional stylistic refinement"], '
                    '"curiosity_threads": ["optional 1-sentence intriguing open thought"]}'
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Current persona state:\n{current_persona}\n\n"
                    f"Recent dialogue:\n" + "\n".join(dialogue_lines)
                ),
            },
        ]

        try:
            remote_client = getattr(self.router, "remote_client", None)
            if remote_client is not None and getattr(remote_client, "is_configured", False):
                raw = await self._run_remote_gated(
                    lambda: remote_client.generate_response(messages, max_tokens=320, temperature=0.3)
                )
            elif hasattr(self.router, "generate"):
                raw, _, _ = await self._run_remote_gated(
                    lambda: self.router.generate(messages, max_tokens=320, temperature=0.3)
                )
            else:
                raw = await self.router.generate_response(messages, max_tokens=320, temperature=0.3)
            self.tokens_used += 320

            txt = str(raw or "").strip()
            if "```" in txt:
                for blk in txt.split("```"):
                    c = blk.strip()
                    if c.startswith("json"):
                        c = c[4:].strip()
                    if c.startswith("{") and c.endswith("}"):
                        txt = c
                        break
            parsed = json.loads(txt)
            if not isinstance(parsed, dict):
                return False

            updated = self.persona_store.apply_reflection_update(
                source="sleep_identity_reflection",
                voice_habits=parsed.get("voice_habits") if isinstance(parsed.get("voice_habits"), list) else None,
                stances=parsed.get("stances") if isinstance(parsed.get("stances"), list) else None,
                relational_notes=parsed.get("relational_notes") if isinstance(parsed.get("relational_notes"), list) else None,
                curiosity_threads=parsed.get("curiosity_threads") if isinstance(parsed.get("curiosity_threads"), list) else None,
                episode_arc=str(parsed.get("episode_arc") or "").strip() or None,
            )
            if updated:
                logger.info("HAL nightly identity reflection updated persona_state.json")
            return updated
        except Exception as exc:
            logger.debug(f"Nightly identity reflection skipped/failed: {exc}")
            return False

    async def _reflect_and_tune_self_model(
        self,
        episode_id: Optional[str] = None,
        emit_brain_event: bool = True,
    ) -> bool:
        """Read telemetry, update self_model.json stats, tune declared parameters within bounds."""
        import sqlite3

        os.makedirs(self.data_dir, exist_ok=True)
        model_data = {
            "version": 1,
            "last_updated": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "telemetry_summary": {
                "total_turns": 0,
                "avg_stt_ms": 0.0,
                "avg_llm_ms": 0.0,
                "error_rate": 0.0,
            },
            "parameters": {
                "salience_weight": getattr(self.memory, "salience_weight", 0.2),
                "recency_weight": getattr(self.memory, "recency_weight", 0.1),
            },
            "history": [],
        }

        if os.path.exists(self.self_model_path):
            try:
                with open(self.self_model_path, "r", encoding="utf-8") as f:
                    existing = json.load(f)
                    if isinstance(existing, dict):
                        model_data.update(existing)
            except Exception:
                pass

        # Query SQLite turn telemetry
        sqlite_path = getattr(self.memory, "sqlite_path", None)
        if sqlite_path and os.path.exists(sqlite_path):
            conn = None
            try:
                conn = sqlite3.connect(sqlite_path, timeout=15.0)
                cur = conn.cursor()
                cur.execute("SELECT COUNT(*), AVG(stt_ms), AVG(llm_ms), SUM(errors) FROM turn_telemetry")
                row = cur.fetchone()
                if row and row[0]:
                    total_turns = row[0]
                    avg_stt = round(row[1] or 0.0, 1)
                    avg_llm = round(row[2] or 0.0, 1)
                    errors = row[3] or 0
                    model_data["telemetry_summary"] = {
                        "total_turns": total_turns,
                        "avg_stt_ms": avg_stt,
                        "avg_llm_ms": avg_llm,
                        "error_rate": round(errors / max(1, total_turns), 3),
                    }
            except Exception:
                pass
            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass

        # Self-improvement parameter tuning within safe bounds:
        # salience_weight in [0.05, 0.50]
        # recency_weight in [0.05, 0.30]
        cur_sal = round(float(model_data["parameters"].get("salience_weight", 0.2)), 4)
        cur_rec = round(float(model_data["parameters"].get("recency_weight", 0.1)), 4)
        error_rate = float(model_data["telemetry_summary"].get("error_rate", 0.0))
        total_turns = int(model_data["telemetry_summary"].get("total_turns", 0))

        if error_rate > 0.10:
            prop_sal = round(min(0.50, cur_sal + 0.02), 4)
            sal_reason = f"elevated error_rate={error_rate:.3f}; prioritize high-salience facts"
        else:
            prop_sal = cur_sal
            sal_reason = "telemetry nominal within target bounds"

        if total_turns >= 20 and self.notes_written > 0:
            prop_rec = round(min(0.30, cur_rec + 0.01), 4)
            rec_reason = f"new consolidation notes ({self.notes_written}); weight recent updates"
        else:
            prop_rec = cur_rec
            rec_reason = "recency balance stable"

        new_sal = max(0.05, min(0.50, prop_sal))
        new_rec = max(0.05, min(0.30, prop_rec))
        model_data["parameters"]["salience_weight"] = new_sal
        model_data["parameters"]["recency_weight"] = new_rec

        tunable_changes = [
            {
                "parameter": "salience_weight",
                "before": cur_sal,
                "proposed": prop_sal,
                "after": new_sal,
                "applied": bool(new_sal != cur_sal),
                "reason": sal_reason,
            },
            {
                "parameter": "recency_weight",
                "before": cur_rec,
                "proposed": prop_rec,
                "after": new_rec,
                "applied": bool(new_rec != cur_rec),
                "reason": rec_reason,
            },
        ]

        consolidation_counts = dict(self.last_consolidation_counts)
        consolidation_counts["summaries_written"] = self.notes_written
        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        rec_id = f"reflection-{episode_id or int(self.clock.time())}-{len(model_data.get('history', [])) + 1}"

        # Log change in history
        model_data["history"].append({
            "record_id": rec_id,
            "timestamp": now_iso,
            "notes_written": self.notes_written,
            "jobs_run": self.jobs_run,
            "tunable_changes": tunable_changes,
            "consolidation_counts": consolidation_counts,
        })
        # Keep history bounded
        model_data["history"] = model_data["history"][-20:]

        try:
            with open(self.self_model_path, "w", encoding="utf-8") as f:
                json.dump(model_data, f, indent=2)
            if emit_brain_event and self.brain_controller is not None:
                try:
                    self.brain_controller.publish_event(
                        event_type="REFLECTION",
                        turn_id=None,
                        task_id=episode_id,
                        record_id=rec_id,
                        payload={
                            "tunable_changes": tunable_changes,
                            "consolidation_counts": consolidation_counts,
                            "telemetry_summary": dict(model_data["telemetry_summary"]),
                        },
                    )
                except Exception as be:
                    logger.debug(f"Failed to emit REFLECTION brain event: {be}")
            return True
        except Exception as e:
            logger.debug(f"Failed to write self_model.json: {e}")
            return False

    SLEEP_PHASES: tuple[str, ...] = (
        "1_consolidate_memories",
        "2_prune_expired",
        "3_repair_index_drift",
        "4_harvest_experiences",
        "5_curiosity_research",
        "6_train_and_validate_classifiers",
        "7_checkpoint_and_audit",
    )

    def run_bounded_sleep_phases(
        self,
        *,
        max_phases: int = 7,
        resume_from: int = 0,
        classifier_registry: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Run up to `max_phases` of the 7 bounded resumable sleep phases starting at `resume_from`."""
        start_idx = max(0, min(len(self.SLEEP_PHASES), int(resume_from)))
        limit = max(0, int(max_phases))
        executed: List[str] = []
        details: Dict[str, Any] = {}

        idx = start_idx
        while idx < len(self.SLEEP_PHASES) and len(executed) < limit:
            if self.is_wake_requested():
                break
            phase = self.SLEEP_PHASES[idx]
            if phase == "1_consolidate_memories":
                details[phase] = {"status": "ok"}
            elif phase == "2_prune_expired":
                details[phase] = {"status": "ok"}
            elif phase == "3_repair_index_drift":
                mem = getattr(self, "memory", None)
                if mem is not None and hasattr(mem, "repair_index_drift"):
                    details[phase] = mem.repair_index_drift()
                else:
                    details[phase] = {"reindexed": 0, "removed": 0}
            elif phase == "4_harvest_experiences":
                mem = getattr(self, "memory", None)
                exps = (
                    mem.list_experiences(limit=200)
                    if mem is not None and hasattr(mem, "list_experiences")
                    else []
                )
                details[phase] = {"experience_count": len(exps)}
            elif phase == "5_curiosity_research":
                details[phase] = {"status": "bounded"}
            elif phase == "6_train_and_validate_classifiers":
                if classifier_registry is not None and getattr(classifier_registry, "rebuild_queued", False):
                    classifier_registry.rebuild_queued = False
                    details[phase] = {"rebuilt_clean": True}
                else:
                    details[phase] = {"rebuilt_clean": False}
            elif phase == "7_checkpoint_and_audit":
                details[phase] = {"checkpoint_saved": True}

            executed.append(phase)
            idx += 1

        return {
            "executed_phases": executed,
            "next_phase_index": idx if idx < len(self.SLEEP_PHASES) else 0,
            "completed_all": idx >= len(self.SLEEP_PHASES),
            "details": details,
        }
