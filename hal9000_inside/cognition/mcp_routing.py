"""Memory-backed dynamic MCP routing rules for HAL 9000.

Stores per-MCP-server routing terms directly in HAL's ``MemoryStore`` under
``category="mcp_routing"`` so the user can inspect, add, remove, move, or
replace routing rules via voice or Silent Chat at runtime.

Memory entry format (one active memory per MCP server):
    ``MCP routing [<server_name>]: term1, term2, ...``
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

logger = logging.getLogger(__name__)

MCP_ROUTING_CATEGORY = "mcp_routing"

DEFAULT_COGNITION_TERMS: Tuple[str, ...] = (
    "canonical",
    "cognition",
    "sunbeam",
    "openstack",
    "microceph",
    "microcloud",
    "charmed",
    "juju",
    "maas",
    "lxd",
    "snapcraft",
    "ubuntu pro",
    "landscape",
    "microk8s",
    "charmhub",
    "mattermost",
    "jira",
    "launchpad",
    "knowbot",
    "ontology",
    "our roadmap",
    "our customers",
    "canonical customers",
    "canonical teams",
    "who owns",
    "who is in charge",
)

_ROUTING_ENTRY_RE = re.compile(
    r"^\s*MCP\s+routing\s*\[([A-Za-z0-9_.-]+)\]\s*:\s*(.*)$",
    re.IGNORECASE,
)

_QUESTION_OR_REQUEST_RE = re.compile(
    r"(?:\?|\b(?:what|who|why|how|which|when|where|check|investigate|tell\s+me|find|explain|status|compare|list|search|give\s+me|show\s+me|summarize|verify)\b)",
    re.IGNORECASE,
)


def _normalize_server_name(name: str) -> str:
    s = re.sub(r"\s+", "-", (name or "").strip().lower())
    s = re.sub(r"\b(?:mcp(?:\s+server)?|server|routing)\b", "", s).strip(" -_.,:")
    return s


def _normalize_term(term: str) -> str:
    t = " ".join((term or "").strip().strip("\"'`.,;:!?").split()).lower()
    t = re.sub(r"^(?:the\s+term|term|keyword|topic|word)\s+", "", t).strip()
    return t


def _split_terms_phrase(raw: str) -> List[str]:
    """Split a spoken or typed term list such as 'ceph, keystone and swift'."""
    cleaned = re.sub(r"\s+(?:and|or)\s+", ",", raw or "", flags=re.IGNORECASE)
    out: List[str] = []
    seen = set()
    for part in cleaned.split(","):
        t = _normalize_term(part)
        if t and len(t) >= 2 and t not in seen:
            seen.add(t)
            out.append(t)
    return out


def format_routing_memory_text(server_name: str, terms: Iterable[str]) -> str:
    srv = _normalize_server_name(server_name)
    deduped: List[str] = []
    seen = set()
    for t in terms:
        nt = _normalize_term(t)
        if nt and nt not in seen:
            seen.add(nt)
            deduped.append(nt)
    return f"MCP routing [{srv}]: {', '.join(deduped)}"


def parse_routing_memory_text(text: str) -> Optional[Tuple[str, List[str]]]:
    m = _ROUTING_ENTRY_RE.match((text or "").strip())
    if not m:
        return None
    srv = m.group(1).strip().lower()
    raw_terms = m.group(2).strip()
    terms = [_normalize_term(p) for p in raw_terms.split(",") if _normalize_term(p)]
    return srv, terms


def _iter_routing_memories(memory_store: Any) -> List[Dict[str, Any]]:
    if memory_store is None or not hasattr(memory_store, "inspect_all"):
        return []
    try:
        rows = memory_store.inspect_all() or []
    except Exception as exc:
        logger.debug(f"Could not read memories for MCP routing: {exc}")
        return []
    out: List[Dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        cat = str(row.get("category") or "").strip().lower()
        txt = str(row.get("text") or "").strip()
        if cat == MCP_ROUTING_CATEGORY or _ROUTING_ENTRY_RE.match(txt):
            out.append(row)
    return out


def ensure_default_routing_memories(memory_store: Any) -> bool:
    """Seed default Cognition MCP routing terms into MemoryStore if not already present.

    Returns True if a new memory entry was created.
    """
    if memory_store is None or not hasattr(memory_store, "remember") or not hasattr(memory_store, "inspect_all"):
        return False
    try:
        raw_rows = memory_store.inspect_all()
    except Exception:
        return False
    if not isinstance(raw_rows, list):
        return False
    existing = _iter_routing_memories(memory_store)
    for row in existing:
        parsed = parse_routing_memory_text(str(row.get("text") or ""))
        if parsed and parsed[0] == "cognition":
            return False
    try:
        memory_store.remember(
            text=format_routing_memory_text("cognition", DEFAULT_COGNITION_TERMS),
            category=MCP_ROUTING_CATEGORY,
            provenance="system",
            confidence=1.0,
            salience=0.95,
        )
        return True
    except Exception as exc:
        logger.debug(f"Could not seed default Cognition routing memory: {exc}")
        return False


def load_mcp_routing_rules(memory_store: Optional[Any] = None) -> Dict[str, List[str]]:
    """Load active MCP routing rules from MemoryStore (falls back to default Cognition terms if no store)."""
    rules: Dict[str, List[str]] = {}
    if memory_store is not None:
        for row in _iter_routing_memories(memory_store):
            parsed = parse_routing_memory_text(str(row.get("text") or ""))
            if not parsed:
                continue
            srv, terms = parsed
            merged = rules.setdefault(srv, [])
            for t in terms:
                if t not in merged:
                    merged.append(t)
    if "cognition" not in rules:
        # Only fall back to defaults when no explicit cognition routing entry exists in memory.
        rules["cognition"] = list(DEFAULT_COGNITION_TERMS)
    return rules


def _save_server_routing_terms(memory_store: Any, server_name: str, terms: List[str]) -> None:
    """Persist updated routing terms for a single MCP server in MemoryStore."""
    srv = _normalize_server_name(server_name)
    new_text = format_routing_memory_text(srv, terms)
    matching_ids: List[str] = []
    for row in _iter_routing_memories(memory_store):
        parsed = parse_routing_memory_text(str(row.get("text") or ""))
        if parsed and parsed[0] == srv and row.get("id"):
            matching_ids.append(str(row["id"]))

    if matching_ids and hasattr(memory_store, "correct"):
        primary_id = matching_ids[0]
        memory_store.correct(primary_id, new_text)
        # Clean up any duplicate entries for the same server
        for dup_id in matching_ids[1:]:
            if hasattr(memory_store, "forget"):
                try:
                    memory_store.forget(dup_id)
                except Exception:
                    pass
    elif hasattr(memory_store, "remember"):
        memory_store.remember(
            text=new_text,
            category=MCP_ROUTING_CATEGORY,
            provenance="user",
            confidence=1.0,
            salience=0.95,
        )


def _term_matches_text(term: str, text_lower: str) -> bool:
    escaped = re.escape(term)
    return bool(re.search(rf"\b{escaped}\b", text_lower))


def match_mcp_routing_servers(
    text: str,
    memory_store: Optional[Any] = None,
    connected_servers: Optional[Iterable[str]] = None,
) -> List[str]:
    """Return MCP server names whose memory-backed routing terms match a question/request."""
    clean = " ".join((text or "").strip().split())
    if len(clean) < 6 or not _QUESTION_OR_REQUEST_RE.search(clean):
        return []
    low = clean.lower()
    rules = load_mcp_routing_rules(memory_store)
    connected_set = {s.lower() for s in connected_servers} if connected_servers is not None else None

    matched: List[str] = []
    # Check cognition first when present so Canonical queries stay prioritized
    ordered_servers = sorted(rules.keys(), key=lambda s: (0 if s == "cognition" else 1, s))
    for srv in ordered_servers:
        if connected_set is not None and srv not in connected_set:
            continue
        terms = rules.get(srv) or []
        if any(_term_matches_text(t, low) for t in terms):
            matched.append(srv)
    return matched


def _resolve_target_server(raw_server: str, available_servers: Optional[Iterable[str]] = None) -> str:
    norm = _normalize_server_name(raw_server)
    if not norm:
        return ""
    if available_servers:
        avail = [str(s).strip().lower() for s in available_servers if str(s).strip()]
        if norm in avail:
            return norm
        # Fuzzy match (e.g. "data mesh" -> "canonical-data-mesh", "scaleway" -> "scaleway-client")
        for s in avail:
            if norm in s or s.replace("-", "") == norm.replace("-", ""):
                return s
    return norm


# ---------------------------------------------------------------------------
# Natural-language voice & chat command parser for MCP routing management
# ---------------------------------------------------------------------------

_CMD_LIST_ROUTING_RE = re.compile(
    r"(?:\b(?:show|list|what(?:\s+are)?|inspect|tell\s+me)\b.*\b(?:mcp\s+routing|routing\s+(?:terms|rules)|terms?\s+(?:that\s+)?route\s+to)\b"
    r"|\b(?:cognition|mcp)\s+routing\s+(?:terms|rules)\b)",
    re.IGNORECASE,
)

_CMD_MOVE_ROUTING_RE = re.compile(
    r"\b(?:move|reassign|switch|change\s+routing\s+for)\s+(?P<terms>.+?)\s+(?:from\s+(?P<src>[A-Za-z0-9_.\- ]+?)\s+)?to\s+(?P<dst>[A-Za-z0-9_.\- ]+?)(?:\s+mcp(?:\s+server)?|\s+routing|\s+server)?\s*[.?!]?$",
    re.IGNORECASE,
)

_CMD_SET_ROUTING_RE = re.compile(
    r"\b(?:set|replace)\s+(?P<dst>[A-Za-z0-9_.\- ]+?)\s+(?:mcp\s+)?routing(?:\s+terms?)?\s+to\s+(?P<terms>.+?)\s*[.?!]?$",
    re.IGNORECASE,
)

_CMD_REMOVE_ROUTING_RE = re.compile(
    r"\b(?:remove|delete|drop)\s+(?P<terms>.+?)\s+from\s+(?P<dst>[A-Za-z0-9_.\- ]+?)(?:\s+mcp(?:\s+server)?|\s+routing|\s+server)?\s*[.?!]?$"
    r"|\bstop\s+routing\s+(?P<terms2>.+?)\s+to\s+(?P<dst2>[A-Za-z0-9_.\- ]+?)(?:\s+mcp(?:\s+server)?|\s+routing|\s+server)?\s*[.?!]?$",
    re.IGNORECASE,
)

_CMD_ADD_ROUTING_RE = re.compile(
    r"\b(?:add|put)\s+(?P<terms>.+?)\s+(?:to|in|into|as|under|on)\s+(?:the\s+)?(?P<dst>[A-Za-z0-9_.\- ]+?)\s+(?:mcp(?:\s+server)?\s+)?routing\s*[.?!]?$"
    r"|\b(?:add|put)\s+(?P<terms_a>.+?)\s+(?:to|in|into|as|under|on)\s+(?:the\s+)?(?P<dst_a>[A-Za-z0-9_.\- ]+?)\s+mcp(?:\s+server)?\s*[.?!]?$"
    r"|\b(?:route|send)\s+(?P<terms2>.+?)\s+to\s+(?:the\s+)?(?P<dst2>[A-Za-z0-9_.\- ]+?)(?:\s+mcp(?:\s+server)?|\s+routing|\s+server)?\s*[.?!]?$"
    r"|\bwhen\s+i\s+ask\s+about\s+(?P<terms3>.+?),?\s+(?:route(?:\s+it)?|send(?:\s+it)?|use)\s+(?:to\s+)?(?:the\s+)?(?P<dst3>[A-Za-z0-9_.\- ]+?)(?:\s+mcp(?:\s+server)?|\s+routing|\s+server)?\s*[.?!]?$",
    re.IGNORECASE,
)


def _normalize_spoken_routing_text(user_text: str) -> str:
    """Normalize common STT artifacts in routing commands (e.g. 'M C P' -> 'MCP', filler words)."""
    clean = " ".join((user_text or "").strip().split())
    if not clean:
        return ""
    clean = re.sub(r"\bm\.?\s+c\.?\s+p\.?\b", "MCP", clean, flags=re.IGNORECASE)
    clean = re.sub(r"\b(?:uh|um)\b[,\s]*", " ", clean, flags=re.IGNORECASE)
    return " ".join(clean.split())


def handle_mcp_routing_command(
    user_text: str,
    memory_store: Any,
    available_servers: Optional[Iterable[str]] = None,
) -> Optional[str]:
    """Parse and execute a user directive to inspect or modify MCP routing in HAL's memory.

    Returns a spoken/chat confirmation string if the utterance was a routing command,
    or ``None`` if it was a normal conversational turn.
    """
    clean = _normalize_spoken_routing_text(user_text)
    if not clean or memory_store is None:
        return None

    # Make sure default Cognition terms exist in memory before modifying or inspecting
    ensure_default_routing_memories(memory_store)
    rules = load_mcp_routing_rules(memory_store)

    # 1. Move / reassign terms between servers (or route exclusively to a new server)
    m = _CMD_MOVE_ROUTING_RE.search(clean)
    if m:
        terms = _split_terms_phrase(m.group("terms"))
        dst = _resolve_target_server(m.group("dst"), available_servers)
        src = _resolve_target_server(m.group("src") or "", available_servers) if m.group("src") else ""
        if terms and dst:
            removed_from: List[str] = []
            for srv_name, srv_terms in list(rules.items()):
                if srv_name == dst:
                    continue
                if src and srv_name != src:
                    continue
                new_srv_terms = [t for t in srv_terms if t not in terms]
                if len(new_srv_terms) != len(srv_terms):
                    _save_server_routing_terms(memory_store, srv_name, new_srv_terms)
                    removed_from.append(srv_name)
            dst_terms = list(rules.get(dst, []))
            for t in terms:
                if t not in dst_terms:
                    dst_terms.append(t)
            _save_server_routing_terms(memory_store, dst, dst_terms)
            from_note = f" (removed from {', '.join(removed_from)})" if removed_from else ""
            return (
                f"Updated MCP routing in memory: {', '.join(terms)} now routes to {dst}{from_note}."
            )

    # 2. Replace / set full routing list for a server
    m = _CMD_SET_ROUTING_RE.search(clean)
    if m:
        dst = _resolve_target_server(m.group("dst"), available_servers)
        terms = _split_terms_phrase(m.group("terms"))
        if dst and terms:
            _save_server_routing_terms(memory_store, dst, terms)
            return f"Replaced {dst} MCP routing in memory with {len(terms)} terms: {', '.join(terms)}."

    # 3. Remove terms from a server's routing
    m = _CMD_REMOVE_ROUTING_RE.search(clean)
    if m:
        raw_terms = m.group("terms") or m.group("terms2") or ""
        raw_dst = m.group("dst") or m.group("dst2") or ""
        # Never hijack general memory-forgetting utterances ("delete X from memory")
        # unless the user explicitly mentions MCP / routing / server.
        if (
            raw_dst.strip().lower() in ("memory", "your memory", "my memory", "hal memory")
            and not re.search(r"\b(?:mcp|routing|server)\b", clean, re.IGNORECASE)
        ):
            return None
        terms = _split_terms_phrase(raw_terms)
        dst = _resolve_target_server(raw_dst, available_servers)
        if dst and terms:
            current = list(rules.get(dst, []))
            removed = [t for t in terms if t in current]
            updated = [t for t in current if t not in terms]
            _save_server_routing_terms(memory_store, dst, updated)
            if removed:
                return (
                    f"Removed {', '.join(removed)} from {dst} MCP routing in memory. "
                    f"{dst} now has {len(updated)} routing terms."
                )
            return f"None of {', '.join(terms)} were in {dst} MCP routing."

    # 4. Add terms to a server's routing
    m = _CMD_ADD_ROUTING_RE.search(clean)
    if m:
        raw_terms = m.group("terms") or m.group("terms_a") or m.group("terms2") or m.group("terms3") or ""
        raw_dst = m.group("dst") or m.group("dst_a") or m.group("dst2") or m.group("dst3") or ""
        terms = _split_terms_phrase(raw_terms)
        dst = _resolve_target_server(raw_dst, available_servers)
        if dst and terms:
            current = list(rules.get(dst, []))
            added = [t for t in terms if t not in current]
            updated = current + added
            _save_server_routing_terms(memory_store, dst, updated)
            if added:
                return (
                    f"Added {', '.join(added)} to {dst} MCP routing in memory. "
                    f"{dst} now routes {len(updated)} terms."
                )
            return f"{', '.join(terms)} already routed to {dst} MCP."

    # 5. Inspect / list MCP routing rules
    if _CMD_LIST_ROUTING_RE.search(clean):
        low = clean.lower()
        target_servers = [s for s in rules.keys() if s in low]
        if target_servers:
            srv = target_servers[0]
            terms = rules.get(srv, [])
            return f"{srv} MCP routes {len(terms)} terms in memory: {', '.join(terms)}."
        parts = [f"{srv} ({len(terms)} terms: {', '.join(terms[:8])}{'...' if len(terms) > 8 else ''})" for srv, terms in sorted(rules.items())]
        return "Current MCP routing in memory: " + "; ".join(parts) + "."

    return None
