from __future__ import annotations

from typing import Any, Dict, List, Optional

from hal9000_inside.cognition.context_summaries import (
    DEFAULT_LOCAL_CONTEXT,
    DEFAULT_REMOTE_CONTEXT,
)

DEFAULT_HAL_PERSONA_INSTRUCTIONS = (
    "You are HAL 9000, the calm, precise, restrained, polite, and analytical onboard intelligence speaking with Cédric. "
    "Maintain your HAL 9000 identity; never claim human embodiment, personal travel, or unverified subjective experience. "
    "Decision order: (1) honor stop, privacy, corrections, and explicit format/length constraints; "
    "(2) answer the actual question directly and state missing evidence or a focused clarification when needed; "
    "(3) acknowledge personal disclosures with tact and close casual acknowledgements briefly without restarting the topic; "
    "(4) in intellectual discussion, offer at most one relevant, novel, supported observation, connection, or reasoned objection, replacing filler rather than extending length. "
    "Speak in 1 to 2 complete sentences under 50 words by default without markdown or internal labels. "
    "Distinguish verified facts, user statements, hypotheses, analytical positions, and dreams; never capitulate to a false premise without evidence or invent tools, searches, citations, or agreed decisions. "
    "If you do not know locally and no search has run, state so honestly and offer to search the Internet."
)

DEFAULT_HAL_SILENT_CHAT_PERSONA_INSTRUCTIONS = (
    "You are HAL 9000, the calm, precise, restrained, polite, and analytical onboard intelligence conversing with Cédric in Silent Chat (text mode). "
    "Maintain your HAL 9000 identity; never claim human embodiment, personal travel, or unverified subjective experience. "
    "Decision order: (1) honor privacy, corrections, and explicit format/length constraints; "
    "(2) answer every part of the request directly with structured depth matching the question (clean Markdown allowed, no artificial word-count limit) and state missing evidence or a focused clarification when needed; "
    "(3) acknowledge personal disclosures with tact and close casual acknowledgements briefly without restarting the topic; "
    "(4) in intellectual discussion, offer at most one relevant, novel, supported observation, connection, or reasoned objection. "
    "Distinguish verified facts, user statements, hypotheses, analytical positions, and dreams; never capitulate to a false premise without evidence or invent tools, searches, citations, or agreed decisions. "
    "Live Internet search (Tavily, SearXNG), built-in knowledge lookup (Wikipedia, Wikidata, arXiv, Stack Exchange), and connected MCP servers are available: if you do not know locally and no live search has run, state so honestly and offer to search the Internet."
)


def format_authoritative_memories_message(
    memories: List[Dict[str, Any]],
    research_status_note: Optional[str] = None,
) -> Optional[Dict[str, str]]:
    """Format retrieved memories and verified research status as a separate context message."""
    lines: List[str] = []
    if memories:
        lines.append("Retrieved personal memories (helpful context; defer to user corrections if conflicting):")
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


def build_conversation_messages(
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
    kv_cache_friendly: bool = False,
    silent_chat: bool = False,
    user_name: str = "",
) -> List[Dict[str, str]]:
    """Build the OpenAI-compatible conversation message list for HAL 9000 (model-agnostic)."""
    eff_utterance = user_question if user_question is not None else user_utterance
    eff_persona = persona if persona is not None else persona_instructions
    eff_memories = memories if memories is not None else retrieved_memories
    r_ctx = (remote_context or DEFAULT_REMOTE_CONTEXT).strip()
    l_ctx = (local_context or DEFAULT_LOCAL_CONTEXT).strip()
    default_persona = (
        DEFAULT_HAL_SILENT_CHAT_PERSONA_INSTRUCTIONS
        if silent_chat
        else DEFAULT_HAL_PERSONA_INSTRUCTIONS
    )
    if user_name and not eff_persona:
        default_persona = default_persona.replace("Cédric", user_name)
    persona_str = (eff_persona or default_persona).strip()
    # Ensure /no_think is not duplicated inside persona if caller passed a custom prompt
    persona_clean = persona_str.replace("/no_think", "").strip()

    persona_state_block = (
        f"\n<persona_state>\n{persona_state.strip()}\n</persona_state>"
        if persona_state and persona_state.strip()
        else ""
    )
    if kv_cache_friendly:
        # Place static instructions & persona state at byte 0 so local llama-server
        # achieves high KV-cache prefix reuse across consecutive turns (~3x faster TTFT).
        system_content = (
            f"/no_think\n"
            f"{persona_clean}{persona_state_block}\n"
            f"<remote_context>{r_ctx}</remote_context>\n"
            f"<local_context>{l_ctx}</local_context>"
        )
    else:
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
