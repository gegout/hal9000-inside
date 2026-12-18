"""Endogenous curiosity queue and web search integration for HAL 9000.

Extracts open questions from conversation, queues them for exploration during idle time,
and uses available MCP web search/Wikipedia tools or local reflection to answer them.
Writes synthesized discoveries into memory with provenance='curiosity'.
"""

import asyncio
import json
import logging
import time
from typing import Any, List, Optional

logger = logging.getLogger(__name__)


class CuriosityEngine:
    """Manages endogenous questions, searches, and autonomous learning."""

    def __init__(
        self,
        memory_store: Any,
        mcp_client: Optional[Any] = None,
        llm_client: Optional[Any] = None,
        max_pending: int = 20,
        wiki_client: Optional[Any] = None,
        knowledge_client: Optional[Any] = None,
        persona_store: Optional[Any] = None,
    ):
        self.memory = memory_store
        self.mcp = mcp_client
        self.llm = llm_client
        self.wiki = wiki_client
        self.knowledge = knowledge_client
        self.persona_store = persona_store
        self.max_pending = max_pending
        self.question_queue: List[str] = []
        self.completed_questions: List[str] = []
        if hasattr(self.memory, "register_mutation_callback"):
            self.memory.register_mutation_callback(self._on_memory_mutation)

    def _on_memory_mutation(
        self,
        action: str,
        mem_id: str,
        old_text: Optional[str],
        new_text: Optional[str],
    ) -> None:
        if action == "clear":
            self.question_queue.clear()
            self.completed_questions.clear()
            return
        if old_text and old_text.strip():
            needle = old_text.strip().lower()
            self.question_queue = [q for q in self.question_queue if needle not in q.lower()]
        for d_term in getattr(self.memory, "_deleted_terms", set()):
            if d_term:
                self.question_queue = [q for q in self.question_queue if d_term.lower() not in q.lower()]
        for o_str, n_str in getattr(self.memory, "_superseded_terms", {}).items():
            if o_str:
                import re as _re
                self.question_queue = [
                    _re.sub(_re.escape(o_str), n_str, q, flags=_re.IGNORECASE)
                    for q in self.question_queue
                ]

    def enqueue_questions(self, questions: List[str]):
        """Add newly discovered open questions to the curiosity queue."""
        import re as _re
        deleted_terms = getattr(self.memory, "_deleted_terms", set())
        superseded_terms = getattr(self.memory, "_superseded_terms", {})
        for q in questions:
            clean_q = q.strip()
            for o_str, n_str in superseded_terms.items():
                if o_str and o_str.lower() in clean_q.lower():
                    clean_q = _re.sub(_re.escape(o_str), n_str, clean_q, flags=_re.IGNORECASE)
            if any(d_term and d_term.lower() in clean_q.lower() for d_term in deleted_terms):
                continue
            if not clean_q or clean_q in self.completed_questions or clean_q in self.question_queue:
                continue
            if len(self.question_queue) < self.max_pending:
                self.question_queue.append(clean_q)

    def get_pending(self) -> List[str]:
        return list(self.question_queue)

    async def generate_autonomous_questions(self, min_count: int = 5, session_id: Optional[str] = None) -> List[str]:
        """Self-generate curiosity questions based on previous discussions and memories.

        Ensures at least min_count items are in the queue for sleep learning.
        """
        current_count = len(self.question_queue)
        needed = min_count - current_count
        if needed <= 0:
            return []

        # 1. Gather recent dialogue and active memories for context
        recent_turns: List[dict] = []
        if hasattr(self.memory, "get_recent_turns"):
            try:
                recent_turns = self.memory.get_recent_turns(limit=15, session_id=session_id)
            except Exception as e:
                logger.debug(f"Could not retrieve recent turns: {e}")

        recent_memories: List[dict] = []
        all_mems: List[dict] = []
        if hasattr(self.memory, "inspect_all"):
            try:
                all_mems = self.memory.inspect_all()
                # Sort by updated_at or created_at descending
                sorted_mems = sorted(all_mems, key=lambda m: m.get("updated_at") or m.get("created_at") or "", reverse=True)
                recent_memories = sorted_mems[:12]
            except Exception as e:
                logger.debug(f"Could not inspect memories: {e}")

        context_lines = []
        for t in recent_turns:
            role = "User" if t.get("role") == "user" else "HAL 9000"
            context_lines.append(f"{role}: {t.get('content', '')}")
        for m in recent_memories:
            context_lines.append(f"Memory: {m.get('text', '')}")

        # Also pull a few random/older memories to spark cross-domain curiosity if available
        if len(all_mems) > 12:
            import random
            older_sample = random.sample(all_mems[12:], min(5, len(all_mems) - 12))
            for m in older_sample:
                context_lines.append(f"Past knowledge: {m.get('text', '')}")

        context_text = "\n".join(context_lines).strip()
        new_questions: List[str] = []

        # 2. If LLM is available, generate thoughtful investigative questions
        if self.llm and context_text:
            try:
                # Include recently completed questions so LLM avoids repeating them
                completed_sample = self.completed_questions[-15:] if self.completed_questions else []
                avoid_clause = ""
                if completed_sample:
                    avoid_clause = f" Do NOT duplicate, paraphrase, or re-ask these previously investigated questions: {json.dumps(completed_sample)}."

                persona_clause = ""
                if self.persona_store is not None:
                    try:
                        ps = self.persona_store.format_for_prompt(max_chars=400)
                        if ps:
                            persona_clause = f"\nHAL 9000 current persona & interests:\n{ps}\n"
                    except Exception:
                        pass

                prompt = [
                    {
                        "role": "system",
                        "content": (
                            "You are the autonomous cognition and curiosity subsystem of HAL 9000. "
                            "Based on Cédric's real conversations, stored memories, and HAL's evolving stances, "
                            f"generate {needed} unique, concise, high-signal investigative questions that deepen HAL's perspective on Cédric's domains. "
                            "Never generate questions about single filler words, greetings, or STT typos. "
                            "Ensure each question is distinct, grounded, and explores a genuine technical, scientific, or philosophical angle."
                            f"{avoid_clause} "
                            "Output strictly valid JSON: a JSON array of strings, e.g. [\"question 1?\", \"question 2?\"]. "
                            "Do not include Markdown fencing, explanation, or notes outside the JSON array."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"{persona_clause}Previous conversation and memory context:\n{context_text}\n\nGenerate {needed} curiosity questions:",
                    },
                ]
                reply = await self.llm.generate_response(prompt, max_tokens=350)
                text = str(reply).strip()
                # Clean possible markdown fencing
                if "```" in text:
                    parts = text.split("```")
                    for p in parts:
                        clean_p = p.strip()
                        if clean_p.startswith("json"):
                            clean_p = clean_p[4:].strip()
                        if clean_p.startswith("[") and clean_p.endswith("]"):
                            text = clean_p
                            break

                parsed = json.loads(text)
                if isinstance(parsed, list):
                    for q in parsed:
                        if isinstance(q, str) and q.strip():
                            cq = q.strip()
                            if cq not in self.question_queue and cq not in self.completed_questions and cq not in new_questions:
                                new_questions.append(cq)
            except Exception as e:
                logger.debug(f"LLM curiosity self-generation failed: {e}")

        # 3. Persona-anchored curated fallback if LLM unavailable or yielded insufficient questions.
        # Never scrape raw single words from turns (which previously produced nonsense filler queries).
        if len(self.question_queue) + len(new_questions) < min_count:
            import time as _t
            import random as _rand
            epoch_cycle = int(_t.time())

            persona_topics: List[str] = []
            if self.persona_store is not None:
                for st in (getattr(self.persona_store, "state", {}).get("stances") or []):
                    t = str(st.get("topic", "")).strip()
                    if len(t) >= 8 and " " in t:
                        persona_topics.append(t)

            curated_domains = [
                "hydrodynamic foil cavitation and laminar flow boundary layers",
                "open-source robotics middleware and zero-copy ROS 2 message passing",
                "local-first quantized LLM inference and KV-cache prefix reuse",
                "hexagonal architecture boundaries and deterministic fault isolation",
                "epistemic uncertainty modeling and Bayesian self-calibration in autonomous systems",
                "biological sleep architecture and hippocampal replay mechanisms",
                "enterprise sovereignty architectures and reproducible secure supply chains",
                "gravitational wave interferometry and low-frequency cosmological signatures",
                "aerodynamic foil trim angles and vortex shedding in light-wind flight",
                "high-throughput edge tensor accelerators and integer quantization schemes",
                "vector retrieval indexing geometry and salience-weighted memory decay",
                "stochastic resonance in sensory perception and acoustic endpointing",
            ]

            base_templates = [
                "What recent empirical findings sharpen our understanding of {topic}?",
                "What are the primary failure modes and design trade-offs in {topic}?",
                "How does {topic} connect to reliable autonomous system design?",
            ]

            combined_topics = list(dict.fromkeys(persona_topics + curated_domains))
            _rand.seed(epoch_cycle)
            _rand.shuffle(combined_topics)

            for topic in combined_topics:
                if len(self.question_queue) + len(new_questions) >= min_count:
                    break
                tmpl = _rand.choice(base_templates)
                h = tmpl.format(topic=topic)
                if h not in self.question_queue and h not in self.completed_questions and h not in new_questions:
                    new_questions.append(h)

        self.enqueue_questions(new_questions)
        logger.info(f"HAL generated {len(new_questions)} autonomous curiosity questions (total pending: {len(self.question_queue)})")
        return new_questions

    async def explore_next(self) -> Optional[dict]:
        """Explore the next pending question using MCP search or LLM reflection."""
        if not self.question_queue:
            return None

        question = self.question_queue.pop(0)
        self.completed_questions.append(question)
        logger.info(f"HAL exploring curiosity question: {question}")

        answer_text = None
        source = "reflection"
        source_urls = []

        # Try KnowledgeClient (four adapters: Wikipedia, Wikidata, arXiv, Stack Exchange)
        if self.knowledge:
            try:
                k_res = await self.knowledge.search_and_fetch_best(question)
                if k_res and k_res.get("status") == "ok" and k_res.get("text"):
                    answer_text = k_res["text"][:1500]
                    source = k_res.get("source", "knowledge")
                    if k_res.get("url"):
                        source_urls.append(k_res["url"])
            except Exception as ke:
                logger.debug(f"Curiosity knowledge client failed: {ke}")

        # Try native WikipediaClient first if available
        if not answer_text and self.wiki:
            try:
                wiki_art = await self.wiki.search_and_fetch_best(question)
                if wiki_art and wiki_art.status == "ok" and wiki_art.extract:
                    answer_text = wiki_art.extract[:1500]
                    source = "wikipedia"
                    if wiki_art.url:
                        source_urls.append(wiki_art.url)
            except Exception as we:
                logger.debug(f"Curiosity native wikipedia search failed: {we}")

        # Try MCP web search if available and not yet answered
        if not answer_text and self.mcp:
            try:
                # Check for wikipedia or web search tool
                tools = self.mcp.get_openai_tools()
                tool_names = [t.get("function", {}).get("name") for t in tools] if tools else []
                if "web_search_wikipedia" in tool_names:
                    res = await self.mcp.call_tool("web_search_wikipedia", {"query": question})
                    answer_text = str(res)[:1000]
                    source = "wikipedia"
                elif "puppeteer_search" in tool_names:
                    res = await self.mcp.call_tool("puppeteer_search", {"query": question})
                    answer_text = str(res)[:1000]
                    source = "web"
            except Exception as e:
                logger.debug(f"Curiosity MCP lookup failed: {e}")

        # Fallback to LLM reflection if no web result
        if not answer_text and self.llm:
            try:
                prompt = [
                    {"role": "system", "content": "You are HAL 9000 conducting internal cognitive reflection. Synthesize a concise, factual note answering the question."},
                    {"role": "user", "content": question},
                ]
                reply = await self.llm.generate_response(prompt, max_tokens=150)
                answer_text = str(reply).strip()
            except Exception as e:
                logger.debug(f"Curiosity reflection failed: {e}")

        if answer_text:
            import re as _re
            concise = _re.sub(r"(?m)^#+\s*", "", answer_text).strip()
            concise = " ".join(concise.split())
            if len(concise) > 420:
                concise = concise[:419].rsplit(" ", 1)[0].rstrip(" ,;:") + "."
            today_str = time.strftime("%Y-%m-%d", time.gmtime())
            if source in ("wikipedia", "web") and source_urls:
                text_to_save = f"HAL insight on '{question}' ({today_str}) [Sources: {', '.join(source_urls[:2])}]: {concise}"
                prov = "web"
                conf = 0.85
            else:
                text_to_save = f"HAL insight on '{question}': {concise}"
                prov = "curiosity"
                conf = 0.70

            mem_kwargs = {
                "text": text_to_save,
                "category": "curiosity",
                "provenance": prov,
                "confidence": conf,
                "salience": 0.55,
            }
            if source_urls:
                mem_kwargs["source_urls"] = source_urls

            mem_id = self.memory.remember(**mem_kwargs)
            if self.persona_store is not None:
                try:
                    first_sent = concise.split(". ")[0].strip().rstrip(".") + "."
                    if len(first_sent) >= 20:
                        self.persona_store.apply_reflection_update(
                            source="curiosity",
                            curiosity_threads=[first_sent[:200]],
                        )
                except Exception:
                    pass
            return {
                "question": question,
                "memory_id": mem_id,
                "summary": text_to_save,
                "source": source,
            }
        return None
