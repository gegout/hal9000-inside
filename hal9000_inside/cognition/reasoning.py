"""Deterministic ReasoningContext (14 labels) and MemoryContext (10 labels) for Run E.

Maps user utterances (EN/FR) to structured reasoning and memory labels behind
feature flags and renders compact, bounded prompt guidance.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

REASONING_LABELS: Tuple[str, ...] = (
    "needs_clarification",
    "needs_decomposition",
    "needs_verification",
    "needs_computation",
    "needs_comparison",
    "needs_tradeoff_analysis",
    "needs_diagnosis",
    "needs_planning",
    "needs_constraint_check",
    "needs_correction_handling",
    "needs_uncertainty_disclosure",
    "needs_concise_direct",
    "needs_step_by_step",
    "needs_bilingual_alignment",
)

MEMORY_LABELS: Tuple[str, ...] = (
    "recall_personal_profile",
    "recall_preference",
    "recall_recent_dialogue",
    "recall_prior_decision",
    "recall_project_context",
    "recall_procedure",
    "store_new_fact",
    "update_existing_fact",
    "forget_or_erase",
    "skip_memory_injection",
)

_FRENCH_MARKERS = re.compile(
    r"\b(bonjour|salut|merci|pourquoi|comment|combien|quand|où|ou|est-ce|je|tu|nous|vous|mon|ma|mes|avec|sans|pour|dans|sur|les|des|une|aux|fait|fais|calcule|compare|oublie|efface|rappelle|décidé|semaine|prochaine|compromis|marche|veille|vite|ça|c'est|j'ai)\b",
    re.IGNORECASE,
)


@dataclass
class ReasoningContext:
    labels: List[str] = field(default_factory=list)
    language: str = "en"
    guidance: str = ""
    source: str = "rules"


@dataclass
class MemoryContext:
    labels: List[str] = field(default_factory=list)
    retrieval_ceiling: int = 2
    should_retrieve: bool = True
    should_search_procedures: bool = False
    source: str = "rules"


_GUIDANCE_SNIPPETS: Dict[str, str] = {
    "needs_clarification": "Ask one brief clarifying question before acting.",
    "needs_decomposition": "Break the problem into clear sub-parts.",
    "needs_verification": "Verify claims carefully and state any unverified gap.",
    "needs_computation": "Use exact verified calculation results.",
    "needs_comparison": "Compare the options directly on key criteria.",
    "needs_tradeoff_analysis": "Highlight key trade-offs and pros/cons.",
    "needs_diagnosis": "Isolate likely root causes and concrete checks.",
    "needs_planning": "Provide an ordered, actionable plan.",
    "needs_constraint_check": "Respect and verify all stated constraints.",
    "needs_correction_handling": "Acknowledge the correction directly and adopt the new fact.",
    "needs_uncertainty_disclosure": "Explicitly state uncertainty rather than guessing.",
    "needs_concise_direct": "Answer directly and concisely.",
    "needs_step_by_step": "Give ordered step-by-step instructions.",
    "needs_bilingual_alignment": "Respond in the user's language (French).",
}


def detect_language(text: str) -> str:
    if not text:
        return "en"
    hits = _FRENCH_MARKERS.findall(text)
    if len(hits) >= 2 or any(ch in text for ch in "éèêëàâçîïôùûœ"):
        return "fr"
    return "en"


def analyze_reasoning_and_memory(
    utterance: str,
    *,
    intent: str = "general",
    mode: str = "vocal",
    enable_reasoning_guidance: bool = True,
    enable_memory_guidance: bool = True,
) -> Tuple[ReasoningContext, MemoryContext]:
    """Classify an utterance into deterministic ReasoningContext (14) and MemoryContext (10) labels."""
    text = (utterance or "").strip()
    low = text.lower()
    lang = detect_language(text)
    intent_key = (intent or "general").strip().lower()

    r_labels: List[str] = []
    m_labels: List[str] = []

    if enable_reasoning_guidance:
        if lang == "fr":
            r_labels.append("needs_bilingual_alignment")

        # Clarification: very short ambiguous imperative without referent
        if len(low.split()) <= 4 and re.search(r"\b(fix it|do it|check it|handle it|fais-le|règle ça)\b", low):
            r_labels.append("needs_clarification")

        # Computation
        if (
            re.search(r"\d", low)
            and re.search(
                r"(%|percent|pourcent|calculate|calcule|compute|convert|convertis|combien|plus|minus|times|divided|interest|intérêts|mean|median|average|km|miles|kg|lb|celsius|fahrenheit|timezone|\+|\*|\^)",
                low,
            )
        ):
            r_labels.append("needs_computation")

        # Comparison & trade-offs
        if re.search(r"\b(compare|versus|vs\.?|difference between|better than|comparer)\b", low):
            r_labels.append("needs_comparison")
        if re.search(r"\b(trade-?offs?|pros and cons|compromis|avantages|inconvénients|options)\b", low):
            r_labels.append("needs_tradeoff_analysis")

        # Diagnosis & step-by-step
        if intent_key == "diagnosis" or re.search(
            r"\b(diagnose|broken|stopped|crash|failed|error|doesn't work|marche plus|panne|died|broke|bug|issue)\b",
            low,
        ):
            if "needs_clarification" not in r_labels:
                r_labels.append("needs_diagnosis")
        if re.search(r"\b(step by step|walk me through|steps|étapes|comment faire|on fait quoi|diagnose)\b", low):
            r_labels.append("needs_step_by_step")

        # Decomposition, planning, constraints
        if re.search(r"\b(break down|decompose|décompose|sub-?tasks?|checklist)\b", low):
            r_labels.append("needs_decomposition")
        if re.search(r"\b(plan|roadmap|schedule|checklist|sequential|planifie)\b", low):
            r_labels.append("needs_planning")
        if re.search(r"\b(constraint|limit|budget|requirement|contrainte|respect)\b", low):
            r_labels.append("needs_constraint_check")

        # Verification & uncertainty
        if re.search(r"\b(verify|double-?check|confirm|sure about|vérifie|certain)\b", low):
            r_labels.append("needs_verification")
        if re.search(r"\b(sure|certain|uncertain|predict|2027|2028|might|peut-être)\b", low):
            r_labels.append("needs_uncertainty_disclosure")

        # Correction / erasure handling
        if re.search(
            r"\b(actually no|not |i meant|update that|correction|wrong|forget|erase|delete|oublie|efface|en fait non)\b",
            low,
        ):
            r_labels.append("needs_correction_handling")

        # Concise direct default for social, vocal short queries, or explicit brevity
        if (
            intent_key == "social"
            or re.search(r"\b(remind me|exact|briefly|vite fait|quick|good morning|bonjour|hello|salut)\b", low)
            or (mode == "vocal" and not any(l in r_labels for l in ("needs_diagnosis", "needs_comparison", "needs_planning", "needs_decomposition", "needs_clarification")))
        ):
            r_labels.append("needs_concise_direct")

    # Preserve canonical order and deduplicate
    r_labels = [lbl for lbl in REASONING_LABELS if lbl in r_labels]

    if enable_memory_guidance:
        if re.search(r"\b(forget|erase|delete permanently|oublie|efface|supprime définitivement)\b", low):
            m_labels.append("forget_or_erase")
        if re.search(r"\b(actually no|update that|moved to|changed to|correction|remplace|mets à jour)\b", low):
            m_labels.append("update_existing_fact")
        if re.search(r"\b(remember that|note that|save that|souviens-toi|retiens que)\b", low):
            m_labels.append("store_new_fact")
        if re.search(r"\b(prefer|preference|favorite|like best|préfère|préférence)\b", low):
            m_labels.append("recall_preference")
        if re.search(r"\b(where i|my name|who am i|i said|j'ai dit|où est-ce que j'ai|my trip|traveling)\b", low):
            m_labels.append("recall_personal_profile")
        if re.search(r"\b(said|earlier|last time|fix it|that|dernière fois|tout à l'heure|j'ai dit)\b", low):
            m_labels.append("recall_recent_dialogue")
        if intent_key == "decisions" or re.search(r"\b(decided|decision|checklist|release|décidé|décision)\b", low):
            m_labels.append("recall_prior_decision")
        if re.search(r"\b(project|architecture|repo|pipewire|fts5|qdrant|projet|notre)\b", low):
            m_labels.append("recall_project_context")
        if intent_key == "diagnosis" or re.search(r"\b(diagnose|checklist|procedure|alsa|pipewire|micro|audio|walk me through)\b", low):
            m_labels.append("recall_procedure")

        if intent_key == "social" or (
            not m_labels and ("needs_computation" in r_labels or "needs_verification" in r_labels)
        ):
            m_labels = ["skip_memory_injection"]

    m_labels = [lbl for lbl in MEMORY_LABELS if lbl in m_labels]

    # Build compact bounded guidance (<= 45 words)
    guidance_parts = [_GUIDANCE_SNIPPETS[lbl] for lbl in r_labels if lbl in _GUIDANCE_SNIPPETS]
    guidance = " ".join(guidance_parts[:3])

    from hal9000_inside.memory.store import INTENT_RETRIEVAL_CEILINGS

    ceiling = INTENT_RETRIEVAL_CEILINGS.get(intent_key, 4)
    should_retrieve = ceiling > 0 and "skip_memory_injection" not in m_labels

    return (
        ReasoningContext(labels=r_labels, language=lang, guidance=guidance, source="rules"),
        MemoryContext(
            labels=m_labels,
            retrieval_ceiling=0 if not should_retrieve else ceiling,
            should_retrieve=should_retrieve,
            should_search_procedures=("recall_procedure" in m_labels),
            source="rules",
        ),
    )
