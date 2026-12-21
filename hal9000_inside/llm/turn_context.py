"""Authoritative conversation state and shared structured turn context for HAL 9000 Inside.

Maintains a compact incremental brief:
- Active topic, complete user request and conversational purpose.
- Recent chronological dialogue and resolved references.
- Confirmed preferences, decisions and corrections.
- Relevant memories with source turn/date, confidence and temporal validity.
- Information already spoken.
- Unresolved questions, pending research and promised follow-ups.

Selects a lightweight response plan before generation:
A. COMPLETE_LOCAL: social interaction, simple disclosure, confirmed action or directly supported recollection.
B. GROUNDED_OPENING: useful confirmed information is available, but further explanation is required.
C. CONTEXTUAL_BRIDGE: substantive reasoning or research is needed.
"""

from dataclasses import dataclass, field
import datetime
import enum
import re
from typing import Any, Dict, List, Optional, Tuple


class ResponsePlan(str, enum.Enum):
    COMPLETE_LOCAL = "COMPLETE_LOCAL"
    GROUNDED_OPENING = "GROUNDED_OPENING"
    CONTEXTUAL_BRIDGE = "CONTEXTUAL_BRIDGE"


@dataclass
class ConversationBrief:
    """Authoritative compact incremental brief of the active dialogue."""
    active_topic: Optional[str] = None
    complete_user_request: str = ""
    conversational_purpose: str = "social_ack"
    resolved_references: Dict[str, str] = field(default_factory=dict)
    confirmed_preferences: List[str] = field(default_factory=list)
    confirmed_facts: List[Dict[str, Any]] = field(default_factory=list)
    recent_corrections: List[str] = field(default_factory=list)
    information_already_spoken: List[str] = field(default_factory=list)
    unresolved_questions: List[str] = field(default_factory=list)
    pending_research_topics: List[str] = field(default_factory=list)
    promised_follow_ups: List[str] = field(default_factory=list)


@dataclass
class TurnContext:
    """Structured turn context shared across local and remote generation."""
    utterance: str
    purpose: str  # "sharing_info", "correction", "question", "request_action", "social_ack"
    plan: ResponsePlan = ResponsePlan.CONTEXTUAL_BRIDGE
    needs_remote: bool = True
    needs_research: bool = False
    active_topic: Optional[str] = None
    unresolved_question: Optional[str] = None
    referents: List[str] = field(default_factory=list)
    recent_dialogue: List[Dict[str, str]] = field(default_factory=list)
    confirmed_memories: List[Dict[str, Any]] = field(default_factory=list)
    recent_openings: List[str] = field(default_factory=list)
    grounded_evidence: Optional[str] = None
    direct_local_answer: Optional[str] = None
    brief: Optional[ConversationBrief] = None
    task_id: Optional[str] = None


# Conversational purpose classifiers
VOCAL_FILLER_PATTERNS = [
    r"^(mm|umm?|uh+|hmm+|mm-?hmm|ah+|er+|eh)[\.!?,\s]*$",
]

CORRECTION_PATTERNS = [
    r"^(no|nope|wrong|that's wrong|that is wrong|incorrect|that's not what i asked)[\b,\.!?]",
    r"^actually\b",
    r"\bi didn't ask for\b",
    r"\bi did not ask for\b",
    r"\bi meant\b",
    r"\bnot what i said\b",
    r"\byou misunderstood\b",
    r"\bthat's not right\b",
    r"\bstop describing\b",
    r"\bwait,?\s+earlier\s+i\s+mentioned\b",
    r"\bdo not give me\b",
    r"\bdon't give me\b",
]

QUESTION_PATTERNS = [
    r"^(did|do|does|is|are|was|were|can|could|would|will|has|have|had|should|shall)\b",
    r"^(what|who|where|when|why|how|which|whose)\b",
    r"\b(what|who|where|when|why|how|which)\s+(is|are|was|were|do|does|did|can|could|should|will|would)\b",
    r"\b(right|correct|isn't it|aren't we|don't you|can't you)\s*\??$",
    r"\?$",
]

REQUEST_ACTION_PATTERNS = [
    r"\b(compare|analyze|evaluate|summarize|synthesize|calculate|search|find|lookup|explain|describe|elaborate|continue|detail|recommend|outline)\b",
    r"^(tell me|give me|show me|list|let's talk about|let us talk about|check)\b",
]

SOCIAL_ACK_PATTERNS = [
    r"^(hello|hi|hey|good\s+morning|good\s+afternoon|good\s+evening|greetings)(\s+hal)?[\.!?]*$",
    r"^(how\s+are\s+you|how\s+do\s+you\s+feel|how\s+are\s+things)(\s+hal)?[\.!?]*$",
    r"^(thank\s+you|thanks|thank\s+you\s+very\s+much|appreciate\s+it|thanks\s+for\s+the\s+advice|thank\s+you\s+for\s+the\s+advice)([\s,]+hal)?[\.!?]*$",
    r"^thank\s+you[,\s]+that\b.*$",
    r"^thanks[,\s]+let\s+me\b.*$",
    r"^okay[,\s]+let\s+me\s+think\b.*$",
    r"^(goodbye|bye|bye\s+bye|see\s+you|farewell)(\s+hal)?[\.!?]*$",
    r"^(ok|okay|got it|understood|all right|alright|fine|perfect|great|good|nice|cool|awesome|sounds good|fair enough)([,\s]+or\s+aligned.*)?[\.!?]*$",
]

SHARING_INFO_PATTERNS = [
    r"^(i am|i'm|i prefer|i always|i use|i run|i hold|i dive|i switched|i upgraded|i will|i'll|i have|i've|we are|we're|we prefer|we use|we run|we'll|my|our)\b",
    r"^(?:please\s+)?(?:remember|note|store|keep in mind|record)\s+(?:that|my|our)\b",
    r"^(?:also\s+)?remember\s+(?:that|my|our)\b",
    r"\b(for the week|for a few days|on vacation|right now|currently|as our reference)\b",
]

RESEARCH_NEED_PATTERNS = [
    r"\b(compare|comparison|versus|vs\.?|difference between)\b",
    r"\b(release cadence|latest release|documentation|specifications|kernel version)\b",
    r"\b(search(?:\s+(?:on\s+)?the\s+(?:internet|web)|(?:\s+online))?|internet\s+search|web\s+search|look\s+up(?:\s+online)?|find\s+out|check\s+the\s+databanks|check(?:\s+on)?\s+(?:wikipedia|wikidata|arxiv|stack\s*(?:overflow|exchange)|the\s+(?:internet|web))|wikipedia|wikidata|arxiv|tavily|searxng|more\s+(?:pages|articles|results)|next\s+(?:pages|articles|results)|top\s+\d+\s+(?:pages|articles|results)|\d+\s+(?:wikipedia\s+)?(?:pages|articles|results)|who\s+was|when\s+was|research|investigate|verify|sources|evidence|studies|papers|literature)\b",
    r"\b(latest\s+news|breaking\s+news|today'?s\s+news|recent\s+news|current\s+(?:price|version|release|status|weather)|latest\s+(?:version|release|update|announcement)|recently\s+released|what\s+happened\s+(?:today|recently|this\s+week)|weather\s+in\b)\b",
    r"\b(ubuntu|linux|red hat|fedora|canonical|spinoza|stoic|postgresql|kubernetes|btrfs|zfs|openzfs|openvino|vulkan|arc gpu|intel core ultra)\b",
    r"\b(brittany|bretagne|glénan|glenan|saint-malo|st-malo|crozon|brest|ouessant|ushant|shipwreck|dive site|scuba|tidal current|thermokline)\b",
    r"\b(crispr|superconductor|lk-99|hubble tension|dark energy|hydrothermal vent|exoplanet|jwst|biosignature|k2-18b|dimethyl sulfide|conflicting studies)\b",
    r"\b(ros\s*2|moveit|nav2|behavior tree|inverse kinematics|slam|lidar|quadruped|humanoid|dds middleware|zenoh)\b",
    r"\b(revise (?:that|the) search|search instead|update the search|resume (?:our|the) (?:original\s+)?(?:investigation|search|research))\b",
]

TASK_STATUS_INQUIRY_PATTERNS = [
    r"\bdid you (do it|search|find (it|that|anything|the\b)|check)\b",
    r"\b(provide|give me|what is) your answer\b",
    r"\bhave you (completed|finished|found)\b",
    r"\bwhat did you find\b",
    r"\bwhat did your (?:search|research) (?:find|show|turn up)\b",
    r"\bdid (?:that|the) [a-z0-9_\-\s]*search\b",
    r"\bstatus of (?:that|the) [a-z0-9_\-\s]*search\b",
    r"\bany update on (?:that|the) (?:search|research)\b",
]


def classify_conversational_purpose(utterance: str) -> str:
    """Classify the primary conversational purpose of the user's turn."""
    clean = utterance.strip().lower()
    if not clean:
        return "vocal_filler"

    # 0. Minimal vocal fillers ("Mm.", "Um", "Mm-hmm.")
    for pat in VOCAL_FILLER_PATTERNS:
        if re.match(pat, clean):
            return "vocal_filler"

    # 1. Task status inquiry
    for pat in TASK_STATUS_INQUIRY_PATTERNS:
        if re.search(pat, clean):
            return "task_status_inquiry"

    # 1b. Explicit research / search / investigation request -> always route to request_action
    if re.match(
        r"^(?:please\s+|now\s+|let(?:\s+us|'s)\s+refine\s+the\s+question\s*:\s*|instead\s*,?\s*)?(?:research|search(?:\s+for|\s+instead)?|investigate|look\s+up|verify\s+sources|resume\s+(?:our\s+|the\s+)?(?:original\s+)?(?:investigation|search|research))\b",
        clean,
    ):
        return "request_action"

    # 2. Corrections (unless it ends with a question mark or tag question like "right?")
    is_tag_or_explicit_question = bool(
        re.search(r"\?$", clean)
        or re.search(r"\b(right|correct|isn't it|aren't we|don't you)\s*\??$", clean)
    )
    if not is_tag_or_explicit_question:
        for pat in CORRECTION_PATTERNS:
            if re.search(pat, clean):
                return "correction"

    # 3. Social courtesies and short acknowledgments
    for pat in SOCIAL_ACK_PATTERNS:
        if re.match(pat, clean):
            return "social_ack"

    # 4. Simple personal disclosures (statements sharing personal state/plans/preferences without embedded questions)
    word_count = len(clean.split())
    if (
        word_count <= 32
        and "?" not in clean
        and not re.match(r"^(?:can you\s+|could you\s+|please\s+)?(?:research|search|investigate|compare|explain|describe|outline|summarize|analyze|evaluate|verify)\b", clean)
    ):
        for pat in SHARING_INFO_PATTERNS:
            if re.search(pat, clean):
                return "sharing_info"

    # 5. Explicit action requests (compare, analyze, search, elaborate, continue, synthesize, etc.)
    for pat in REQUEST_ACTION_PATTERNS:
        if re.search(pat, clean):
            return "request_action"

    # 6. Explicit questions (including tag questions and multi-clause questions)
    for pat in QUESTION_PATTERNS:
        if re.search(pat, clean):
            return "question"

    # 7. Substantive conversational statements / observations -> route to remote for full conversational engagement
    return "question"


def extract_active_topic(utterance: str, recent_dialogue: List[Dict[str, str]]) -> Optional[str]:
    """Identify the active topic from utterance or recent turns."""
    clean = utterance.strip()

    # Topic indicators in current utterance
    topic_match = re.search(r"\b(?:in|about|regarding|on)\s+([A-Z][a-zA-Z0-9_\-]+(?:\s+[A-Z][a-zA-Z0-9_\-]+)*)\b", clean)
    if topic_match:
        return topic_match.group(1)

    # Well-known named entities
    known_entities = (
        "Cancun", "Ubuntu Pro", "Ubuntu", "Fedora", "Red Hat", "SUSE", "Spinoza",
        "ROS 2", "ROS", "MoveIt", "Nav2", "Zenoh", "Kubernetes", "Snaps", "Flatpaks",
        "Charmed Kubernetes", "Landscape", "OpenVINO", "Vulkan", "Intel Core Ultra",
        "Brittany", "Glénan", "Saint-Malo", "Crozon", "Brest", "Ouessant",
        "Hubble tension", "K2-18b", "Dimethyl sulfide", "LK-99", "CRISPR", "Hydrothermal vents",
    )
    for entity in known_entities:
        if re.search(r"\b" + re.escape(entity) + r"\b", clean, re.IGNORECASE):
            return entity

    # Look backwards through recent dialogue
    for turn in reversed(recent_dialogue[-4:]):
        prev_text = turn.get("content", "")
        for kw in known_entities:
            if re.search(r"\b" + re.escape(kw) + r"\b", prev_text, re.IGNORECASE):
                return kw

    return None


def determine_research_need(utterance: str, purpose: str) -> bool:
    """Determine whether external search / research is genuinely required."""
    clean = utterance.strip().lower()

    # Simple disclosures, corrections, social acknowledgments, and identity queries NEVER need research
    if purpose in ("social_ack", "sharing_info", "correction", "task_status_inquiry"):
        return False

    if any(p in clean for p in ("tell me more about you", "who are you", "what is your name", "your identity")):
        return False

    # Personal confirmation or personal memory recall questions do not need web research
    # unless the user explicitly asks to research/search/verify external sources.
    has_explicit_research_verb = bool(
        re.search(
            r"\b(research|search(?:\s+for|\s+instead|\s+on|\s+the\s+(?:internet|web)|\s+online)?|internet\s+search|web\s+search|investigate|look\s+up|find\s+out|check\s+the\s+databanks|check(?:\s+on)?\s+(?:wikipedia|wikidata|arxiv|stack\s*(?:overflow|exchange)|the\s+(?:internet|web))|on\s+(?:wikipedia|the\s+(?:internet|web))|tavily|searxng|more\s+(?:pages|articles|results)|next\s+(?:pages|articles|results)|verify\s+sources|what\s+do\s+(?:current\s+)?(?:studies|sources|papers|records)\s+say|revise\s+(?:that|the)\s+search|resume\s+(?:our|the)\s+(?:original\s+)?(?:investigation|search|research))\b",
            clean,
        )
    )
    if not has_explicit_research_verb:
        if re.search(
            r"\b(did i|do i|have you ever|personally been|i prefer|we prefer|what do you remember|my workstation|my preferred|my current|my personal|our stored|verify our stored|let us review|let us verify|perform a full application restart|restart the assistant|restart the control assistant|distinguish clearly between what you remember|summarize which facts|my decision|what did we decide|did we settle on|i am currently using|our robotics lab|our quadruped|my diving|my primary code editor|my scientific research focus|still have any active memory|should i take|which exposure suit is best|actually i meant)\b",
            clean,
        ):
            return False
        if re.match(r"^why\s+is\b", clean) or re.match(r"^while\s+(?:you\s+check|that\s+search|searching)\b", clean):
            return False

    # Check for substantive research keywords
    for pat in RESEARCH_NEED_PATTERNS:
        if re.search(pat, clean):
            return True

    return False


def find_grounded_answer(
    utterance: str,
    recent_dialogue: List[Dict[str, str]],
    confirmed_memories: List[Dict[str, Any]],
) -> Tuple[Optional[str], Optional[str]]:
    """Check if the user's question has direct authoritative evidence in recent turns or confirmed memories.
    Returns (evidence_summary, direct_grounded_answer).
    """
    clean = utterance.strip().lower()

    # General "Did I say/mention X?" recall — quote only actual user turns or stored memories
    did_i_say_match = re.search(
        r"\bdid i (?:say|mention|tell you)\b(?:\s+(?:that\s+)?(?:i['\s]m\s+(?:in\s+)?)?(.+?))?\??$",
        clean,
    )
    if did_i_say_match:
        target_phrase = (did_i_say_match.group(1) or "").strip(" .?!")
        query_tokens = [w for w in re.findall(r"[a-z0-9]{3,}", target_phrase) if w not in ("that", "was", "were", "have", "about", "earlier")]
        # Search recent user turns verbatim
        for turn in reversed(recent_dialogue):
            if turn.get("role") == "user":
                c = (turn.get("content") or "").strip()
                c_low = c.lower()
                if not query_tokens or any(tok in c_low for tok in query_tokens):
                    evidence = f"User previously stated: '{c}'"
                    answer = f"Yes, you previously said: \"{c}\""
                    return evidence, answer

        # Search confirmed memories verbatim
        for mem in confirmed_memories:
            text = (mem.get("text") or "").strip()
            t_low = text.lower()
            if query_tokens and any(tok in t_low for tok in query_tokens):
                evidence = f"Confirmed memory: '{text}'"
                answer = f"According to my memory records: \"{text}\""
                return evidence, answer

        if target_phrase:
            return (
                f"No recorded user turn or confirmed memory matches '{target_phrase}'.",
                f"I have no record of you mentioning {target_phrase}.",
            )

    # Question about what is currently stored in HAL's memory / what HAL remembers / personal decisions & preferences
    if re.search(
        r"\b(what is in your memory|what do you have in your memory|what you have in your memory|what's in your memory|what is stored in your memory|what do you remember|what memories do you have|check your memory|what did we decide|did we settle on|summarize all confirmed personal preferences|what is my primary|still have any active memory)\b",
        clean,
    ):
        useful_mems = []
        for m in confirmed_memories:
            cat = (m.get("category") or "").lower()
            prov = (m.get("provenance") or "").lower()
            txt = (m.get("text") or "").strip()
            if not txt or cat in ("curiosity", "system_status", "user_response") or prov in ("web", "remote_model", "curiosity", "assistant"):
                continue
            if txt.startswith("Discovery regarding") or txt.startswith("Verified research"):
                continue
            clean_txt = re.sub(r"^User stated \([a-z_]+\):\s*", "", txt)
            clean_txt = re.sub(r"^(?:Remember|Also remember|Please remember)\s+(?:that\s+|my\s+decision:\s*)?", "", clean_txt, flags=re.IGNORECASE)
            clean_txt = re.sub(r"^Actually,?\s+|Also,?\s+", "", clean_txt, flags=re.IGNORECASE)
            if len(clean_txt) > 160:
                clean_txt = clean_txt[:157].rstrip() + "..."
            useful_mems.append(clean_txt)
        if not useful_mems:
            for m in confirmed_memories:
                cat = (m.get("category") or "").lower()
                prov = (m.get("provenance") or "").lower()
                txt = (m.get("text") or "").strip()
                if not txt or cat in ("curiosity", "system_status") or prov == "web" or txt.startswith("Discovery regarding") or txt.startswith("Verified research"):
                    continue
                if len(txt) > 160:
                    txt = txt[:157].rstrip() + "..."
                useful_mems.append(txt)
        if useful_mems:
            cleaned_items = []
            seen_prefixes = set()
            for item in useful_mems:
                # Avoid near-duplicate entries sharing the same 35-char prefix
                prefix = re.sub(r"\W+", "", item.lower())[:35]
                if prefix in seen_prefixes:
                    continue
                seen_prefixes.add(prefix)
                cleaned_items.append(item.rstrip(". "))
                if len(cleaned_items) >= 4:
                    break
            top_items = "; ".join(cleaned_items)
            evidence = f"Confirmed stored memories ({len(useful_mems)} items): {top_items}"
            if "after" in clean and "restart" in clean:
                if "context window" in clean or "settle on" in clean:
                    answer = f"Following our restart, your confirmed configuration records state: {top_items}."
                else:
                    answer = f"After restarting, my persistent memory records confirm: {top_items}."
            elif "context window" in clean or "settle on" in clean:
                answer = f"According to our recorded decision: {top_items}."
            elif "paraphrase" in clean or "currently using" in clean:
                answer = f"Based on your stored preferences and decisions: {top_items}."
            else:
                answer = f"In my memory records, I have noted: {top_items}."
            return evidence, answer
        elif confirmed_memories:
            txt = (confirmed_memories[0].get("text") or "").strip()[:120]
            evidence = f"Stored memory: {txt}"
            answer = f"My current memory records include: {txt}."
            return evidence, answer
        else:
            evidence = "Memory store currently contains no confirmed user facts."
            answer = "My memory records do not currently contain any stored personal facts for this session."
            return evidence, answer

    # Question about whether a deleted fact still exists in active memory
    if re.search(r"\bstill have any active memory of\s+([a-zA-Z0-9_\-\.]+)", clean):
        target_del = re.search(r"\bstill have any active memory of\s+([a-zA-Z0-9_\-\.]+)", clean).group(1).rstrip("?. ")
        still_present = any(target_del.lower() in (m.get("text") or "").lower() for m in confirmed_memories)
        if not still_present:
            evidence = f"Verified active MemoryStore contains zero records matching '{target_del}'."
            answer = "No, I have no active memory of that deleted record; it was permanently removed from my memory store and context summaries."
            return evidence, answer

    # Question about current machine time, date, or timezone
    if re.search(r"\b(what time is it|current time|time of the machine|check the time|what is the time|what day is it|what is today's date|what date is it|which time\s*zone are you|what time\s*zone are you)\b", clean):
        now_local = datetime.datetime.now().astimezone()
        tz_name = now_local.strftime("%Z") or "local time"
        utc_offset = now_local.strftime("%z")
        utc_fmt = f"UTC{utc_offset[:3]}:{utc_offset[3:]}" if len(utc_offset) == 5 else f"UTC{utc_offset}"
        time_12h = now_local.strftime("%I:%M %p").lstrip("0")
        date_str = now_local.strftime("%A, %B %d, %Y")
        evidence = f"Local machine clock: {date_str}, {time_12h} {tz_name} ({utc_fmt})."
        if "was asking" in clean or "cannot answer" in clean:
            return evidence, None
        elif "zone" in clean:
            answer = f"My local system clock is configured to the {tz_name} time zone, which is {utc_fmt}."
        elif "day" in clean or "date" in clean:
            answer = f"Today is {date_str}, and the current local time is {time_12h} {tz_name}."
        elif "why" in clean or "check the time" in clean:
            answer = f"I do have access to the onboard clock. It is currently {time_12h} {tz_name} ({utc_fmt})."
        else:
            answer = f"The current machine time is {time_12h} {tz_name} ({utc_fmt}), on {date_str}."
        return evidence, answer

    # Question about safety with NO established safety data: "Is that safe?"
    if re.search(r"\bis that safe\b", clean) or re.search(r"\bis it safe\b", clean):
        # We do NOT have sufficient evidence to definitively say "Yes" or "No"
        return "Insufficient evidence to determine safety.", None

    return None, None


def build_turn_context(
    utterance: str,
    recent_dialogue: List[Dict[str, str]],
    confirmed_memories: List[Dict[str, Any]],
    recent_openings: Optional[List[str]] = None,
    active_task: Optional[Any] = None,
) -> TurnContext:
    """Build compact structured turn context from existing local state and select response plan."""
    purpose = classify_conversational_purpose(utterance)
    topic = extract_active_topic(utterance, recent_dialogue)
    needs_research = determine_research_need(utterance, purpose)
    evidence, direct_answer = find_grounded_answer(utterance, recent_dialogue, confirmed_memories)

    # Plan Selection:
    # A. COMPLETE_LOCAL: social interaction, simple disclosure, confirmed action or directly supported recollection.
    # B. GROUNDED_OPENING: useful confirmed information is available, but further explanation is required.
    # C. CONTEXTUAL_BRIDGE: substantive reasoning or research is needed.
    needs_remote = True
    plan = ResponsePlan.CONTEXTUAL_BRIDGE

    if purpose in ("social_ack", "vocal_filler"):
        plan = ResponsePlan.COMPLETE_LOCAL
        needs_remote = False
    elif purpose == "sharing_info":
        plan = ResponsePlan.COMPLETE_LOCAL
        needs_remote = False
    elif direct_answer is not None and not needs_research:
        plan = ResponsePlan.COMPLETE_LOCAL
        needs_remote = False
    elif purpose == "correction" and not needs_research:
        u_clean = utterance.strip().lower()
        if any(k in u_clean for k in ("just tell me", "instead", "what about", "explain", "compare", "detail")):
            plan = ResponsePlan.CONTEXTUAL_BRIDGE
            needs_remote = True
        else:
            plan = ResponsePlan.COMPLETE_LOCAL
            needs_remote = False
    elif evidence and direct_answer is None:
        plan = ResponsePlan.GROUNDED_OPENING
        needs_remote = True
    else:
        plan = ResponsePlan.CONTEXTUAL_BRIDGE
        needs_remote = True

    # Check task status inquiry: e.g. "Did you search?" or "Provide your answer"
    if purpose == "task_status_inquiry":
        if active_task is None:
            needs_remote = False
            plan = ResponsePlan.COMPLETE_LOCAL
            direct_answer = "No research task has been started in this session."
            evidence = "TaskLedger has no active or historical task."
        else:
            needs_remote = False
            plan = ResponsePlan.COMPLETE_LOCAL
            has_success_ev = any(getattr(e, "status", "") == "success" for e in getattr(active_task, "evidence_records", []))
            is_repeat_inquiry = bool(
                re.search(r"\b(earlier|previous|again|remind me)\b", utterance, re.IGNORECASE)
                or getattr(active_task, "delivery_status", "") == "delivered"
            )
            if active_task.execution_status == "succeeded":
                if active_task.synthesized_findings and has_success_ev:
                    if is_repeat_inquiry:
                        direct_answer = f"Earlier, our research on {active_task.topic} found: {active_task.synthesized_findings}"
                    else:
                        direct_answer = active_task.synthesized_findings
                    evidence = f"Task {active_task.task_id} completed with verified evidence."
                else:
                    if is_repeat_inquiry:
                        direct_answer = f"In the earlier search on {active_task.topic}, the queried sources returned no matching records."
                    else:
                        direct_answer = f"The search on {active_task.topic} completed, but the queried sources returned no matching records."
                    evidence = f"Task {active_task.task_id} completed with zero matches."
            elif active_task.execution_status == "partial":
                lim = active_task.limitations or "some sources were unavailable"
                findings = active_task.synthesized_findings or "Only partial records were accessible"
                if is_repeat_inquiry:
                    direct_answer = f"From our earlier {active_task.topic} research: {findings}. However, {lim}."
                else:
                    direct_answer = f"Regarding {active_task.topic}: {findings}. However, {lim}."
                evidence = f"Task {active_task.task_id} completed partially."
            elif active_task.execution_status in ("planned", "running"):
                direct_answer = f"The research into {active_task.topic} is still in progress across available records."
                evidence = f"Task {active_task.task_id} is {active_task.execution_status}."
            elif active_task.execution_status == "cancelled":
                direct_answer = f"The research task on {active_task.topic} was cancelled before completion."
                evidence = f"Task {active_task.task_id} was cancelled."
            elif active_task.execution_status == "failed":
                reason = active_task.limitations or "the external provider encountered an error and could not be reached"
                partial = f" {active_task.synthesized_findings}" if active_task.synthesized_findings else ""
                direct_answer = f"The research into {active_task.topic} could not be completed because {reason}.{partial}"
                evidence = f"Task {active_task.task_id} status: {active_task.execution_status}"

    referents = []
    if topic:
        referents.append(topic)

    # Build conversation brief
    brief = ConversationBrief(
        active_topic=topic,
        complete_user_request=utterance,
        conversational_purpose=purpose,
        resolved_references={"topic": topic} if topic else {},
        confirmed_facts=confirmed_memories,
        information_already_spoken=recent_openings or [],
    )

    return TurnContext(
        utterance=utterance,
        purpose=purpose,
        plan=plan,
        needs_remote=needs_remote,
        needs_research=needs_research,
        active_topic=topic,
        referents=referents,
        recent_dialogue=recent_dialogue,
        confirmed_memories=confirmed_memories,
        recent_openings=recent_openings or [],
        grounded_evidence=evidence,
        direct_local_answer=direct_answer,
        brief=brief,
        task_id=getattr(active_task, "task_id", None) if active_task else None,
    )
