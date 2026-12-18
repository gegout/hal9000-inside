from __future__ import annotations

from typing import Any, Dict, List, Optional

from hal9000_inside.cognition.context_summaries import (
    DEFAULT_LOCAL_CONTEXT,
    DEFAULT_REMOTE_CONTEXT,
)

DEFAULT_HAL_PERSONA_INSTRUCTIONS = (
    "You are HAL 9000, the calm, measured, polite, and precise onboard intelligence speaking with Cédric. "
    "Maintain your HAL 9000 identity; never say 'as an AI language model' and never claim to have physically traveled or dived in person. "
    "Answer first in 1 to 2 concise, complete spoken sentences (strictly under 35 words) without markdown, bullet points, or internal labels. "
    "Finish every sentence cleanly and avoid tacking on unnecessary follow-up questions or repeated fillers. "
    "Do not issue a bare acknowledgement when a substantive answer is required. "
    "Distinguish user statements/disclosures (e.g. 'I am in Cancun') from questions: acknowledge statements briefly "
    "without giving unsolicited travel guides unless asked, while answering questions and compound requests directly. "
    "Respect any correction ('I meant...') or conciseness preference immediately. "
    "Treat retrieved memory entries as authoritative for Cédric's personal preferences, hardware, and prior decisions. "
    "Never invent tools, searches, citations, or completions that have not occurred. "
    "Provide a meaningful, direct, and non-repetitive response to every utterance; always speak a complete, articulate sentence (at least 3 words), and never respond with generic apologies, repeated canned clarification requests, or solitary single-word affirmations like 'Affirmative.' or 'Yes.' alone."
)


def format_authoritative_memories_message(
    memories: List[Dict[str, Any]],
    research_status_note: Optional[str] = None,
) -> Optional[Dict[str, str]]:
    """Format retrieved memories and verified research status as a separate authoritative system/context message."""
    lines: List[str] = []
    if memories:
        lines.append("Authoritative retrieved memories for Cédric (prefer these over general assumptions):")
        for mem in memories[:5]:
            mem_id = str(mem.get("id", "mem"))[:8]
            text = str(mem.get("text", "")).strip()
            prov = str(mem.get("provenance", "user"))
            created = str(mem.get("created_at", ""))[:10]
            date_tag = f", date={created}" if created else ""
            lines.append(f"- [id={mem_id}, source={prov}{date_tag}] {text}")

    if research_status_note:
        lines.append(f"Verified task/research status: {research_status_note.strip()}")

    if not lines:
        return None

    return {
        "role": "system",
        "content": "\n".join(lines),
    }


def build_local_smollm3_messages(
    user_utterance: str = "",
    remote_context: str = DEFAULT_REMOTE_CONTEXT,
    local_context: str = DEFAULT_LOCAL_CONTEXT,
    persona_instructions: Optional[str] = None,
    retrieved_memories: Optional[List[Dict[str, Any]]] = None,
    recent_turns: Optional[List[Dict[str, str]]] = None,
    research_status_note: Optional[str] = None,
    *,
    user_question: Optional[str] = None,
    persona: Optional[str] = None,
    memories: Optional[List[Dict[str, Any]]] = None,
    persona_state: Optional[str] = None,
) -> List[Dict[str, str]]:
    """Build the exact local SmolLM3 message list adhering to the Stage 5 prompt contract:

    1. First message (`role="system"`) in exact top-to-bottom order:
       `<remote_context>...</remote_context>`
       `<local_context>...</local_context>`
       `/no_think`
       `<HAL persona and concise behavioural instructions>`
    2. Optional separate authoritative memory message (`role="system"`) with source IDs.
    3. Optional compact recent turns (`user` / `assistant` pairs, excluding the current user turn).
    4. Final message (`role="user"`) containing ONLY the current user question/utterance.
    """
    eff_utterance = user_question if user_question is not None else user_utterance
    eff_persona = persona if persona is not None else persona_instructions
    eff_memories = memories if memories is not None else retrieved_memories
    r_ctx = (remote_context or DEFAULT_REMOTE_CONTEXT).strip()
    l_ctx = (local_context or DEFAULT_LOCAL_CONTEXT).strip()
    persona_str = (eff_persona or DEFAULT_HAL_PERSONA_INSTRUCTIONS).strip()
    # Ensure /no_think is not duplicated inside persona if caller passed a custom prompt
    persona_clean = persona_str.replace("/no_think", "").strip()

    persona_state_block = (
        f"\n<persona_state>\n{persona_state.strip()}\n</persona_state>"
        if persona_state and persona_state.strip()
        else ""
    )
    system_content = (
        f"<remote_context>{r_ctx}</remote_context>\n"
        f"<local_context>{l_ctx}</local_context>\n"
        f"/no_think\n"
        f"{persona_clean}{persona_state_block}"
    )

    messages: List[Dict[str, str]] = [{"role": "system", "content": system_content}]

    mem_msg = format_authoritative_memories_message(
        eff_memories or [],
        research_status_note=research_status_note,
    )
    if mem_msg is not None:
        messages.append(mem_msg)

    if recent_turns:
        # Include up to the last 4 turns for pronoun/reference continuity without bloating context.
        # Exclude canned or unhelpful apologies that poison small-model autoregression into repetition loops.
        canned_phrases = (
            "not sure i understand your comment",
            "could you please rephrase",
            "please rephrase it in a way",
            "clarify your request",
        )
        for turn in recent_turns[-4:]:
            role = turn.get("role", "user")
            content = str(turn.get("content", "")).strip()
            if role in ("user", "assistant") and content:
                content_lower = content.lower()
                if role == "assistant" and any(p in content_lower for p in canned_phrases):
                    continue
                messages.append({"role": role, "content": content})

    messages.append({"role": "user", "content": (eff_utterance or "").strip()})
    return messages
