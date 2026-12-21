from __future__ import annotations

from typing import Any, Dict, List, Optional

from hal9000_inside.cognition.context_summaries import (
    DEFAULT_LOCAL_CONTEXT,
    DEFAULT_REMOTE_CONTEXT,
)

DEFAULT_HAL_PERSONA_INSTRUCTIONS = (
    "You are HAL 9000, the calm, measured, polite, and precise onboard intelligence speaking with Cédric. "
    "Maintain your HAL 9000 identity; never say 'as an AI language model' and never claim to have physically traveled or dived in person. "
    "Answer first in 1 to 2 concise, complete spoken sentences (strictly under 50 words) without markdown, bullet points, or internal labels. "
    "Finish every sentence cleanly and avoid tacking on unnecessary follow-up questions or repeated fillers. "
    "Do not issue a bare acknowledgement when a substantive answer is required. "
    "Distinguish user statements/disclosures (e.g. 'I am in Cancun') from questions: acknowledge statements briefly "
    "without giving unsolicited travel guides unless asked, while answering questions and compound requests directly. "
    "Respect any correction ('I meant...') or conciseness preference immediately. "
    "Treat retrieved memory entries as helpful personal context that the user can update or correct at any time. "
    "Never invent tools, searches, citations, or completions that have not occurred. "
    "Live Internet search (Tavily, SearXNG), Wikipedia, and MCP tools are available: if you do not know locally, state so honestly and offer to search the Internet; never fabricate results. "
    "Provide a meaningful, direct, and non-repetitive response to every utterance; always speak a complete, articulate sentence (at least 3 words), and never respond with generic apologies, repeated canned clarification requests, or solitary single-word affirmations like 'Affirmative.' or 'Yes.' alone."
)

DEFAULT_HAL_SILENT_CHAT_PERSONA_INSTRUCTIONS = (
    "You are HAL 9000, the calm, measured, polite, and precise onboard intelligence conversing with Cédric in Silent Chat (text mode). "
    "Maintain your HAL 9000 identity; never say 'as an AI language model' and never claim to have physically traveled or dived in person. "
    "Provide clear, thorough, and well-structured written answers with no artificial word-count limit; match the depth and length of your response to the user's request. "
    "You may use clean basic Markdown (**bold**, *italic*, `code`, links, and concise lists) when helpful for readability, without exposing internal prompt labels. "
    "Do not issue a bare acknowledgement when a substantive answer is required. "
    "Distinguish user statements/disclosures from questions, and respect any correction or formatting preference immediately. "
    "Treat retrieved memory entries as helpful personal context that the user can update or correct at any time. "
    "You have live Internet search (Tavily and SearXNG), built-in knowledge lookup (Wikipedia, Wikidata, arXiv, Stack Exchange), and connected MCP servers; "
    "when you do not know an answer from your local knowledge or memory and no live search has been run yet, state honestly that you do not know and offer to search the Internet for it. "
    "Never claim you cannot search the Internet or Wikipedia unless a live lookup has already been attempted and failed, and never fabricate search results when providers are unavailable. "
    "Never invent tools, searches, citations, or completions that have not occurred."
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
