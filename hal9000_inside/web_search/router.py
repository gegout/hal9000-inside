"""Pluggable WebSearchRouter with priority ordering, async timeouts, automatic fallback, and privacy sanitization."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from typing import Any, Dict, Iterable, List, Optional

from .models import ProviderHealth, WebSearchProvider, WebSearchResponse
from .providers import PROVIDER_REGISTRY

logger = logging.getLogger(__name__)

DEFAULT_PROVIDER_PRIORITY: List[str] = ["tavily", "searxng", "gemini_grounding"]

# Strip any internal prompt tags or memory context if accidentally included in a query
_INTERNAL_TAG_RE = re.compile(
    r"<(?:persona_state|local_context|remote_context|think|reasoning|memory)>.*?</(?:persona_state|local_context|remote_context|think|reasoning|memory)>",
    re.IGNORECASE | re.DOTALL,
)
_SEARCH_PREFIX_RE = re.compile(
    r"^(?:(?:ok|okay|well|so|now|hey|hal|please|can you|could you|would you)[,\s]+)*"
    r"(?:(?:do\s+a\s+)?(?:web\s+|internet\s+|online\s+)?search(?:\s+(?:on|the)\s+(?:the\s+)?(?:internet|web|online))?(?:\s+for|\s+about)?|"
    r"look\s+up(?:\s+on\s+the\s+(?:internet|web))?|"
    r"find\s+(?:on\s+the\s+(?:internet|web)\s+)?|"
    r"check\s+(?:on\s+)?the\s+(?:internet|web)\s+(?:for|about)?)\s+",
    re.IGNORECASE,
)


def sanitize_search_query(raw_query: str, max_chars: int = 240) -> str:
    """Produce a minimal, privacy-safe standalone search query.

    Never transmits private memories, internal prompt tags, or multi-turn conversation history.
    """
    text = _INTERNAL_TAG_RE.sub(" ", raw_query or "")
    # Keep only the first line so multi-line transcripts or memory blocks are never sent
    text = text.splitlines()[0] if text.strip() else ""
    text = _SEARCH_PREFIX_RE.sub("", text.strip())
    text = re.sub(r"\band\s+(?:give\s+me\s+a\s+|do\s+a\s+)?summar(?:y|ize)\s*(?:of\s+it)?\s*[?.!]*$", "", text, flags=re.IGNORECASE)
    text = " ".join(text.split()).strip(" ?!.,;:")
    return text[:max_chars].strip()


class WebSearchRouter:
    """Orchestrates pluggable web search providers with priority ordering and automatic fallback."""

    def __init__(
        self,
        providers: Dict[str, WebSearchProvider],
        *,
        priority: Optional[Iterable[str]] = None,
        default_max_results: int = 5,
        max_results_cap: int = 25,
        timeout_seconds: float = 6.0,
    ) -> None:
        self.providers: Dict[str, WebSearchProvider] = {k.lower(): v for k, v in providers.items()}
        order = [p.strip().lower() for p in (priority or DEFAULT_PROVIDER_PRIORITY) if p and p.strip()]
        for name in self.providers:
            if name not in order:
                order.append(name)
        self.priority: List[str] = order
        self.default_max_results: int = max(1, min(int(default_max_results), max_results_cap))
        self.max_results_cap: int = max(5, int(max_results_cap))
        self.timeout_seconds: float = max(1.0, float(timeout_seconds))

    def ordered_providers(self, preferred_provider: Optional[str] = None) -> List[WebSearchProvider]:
        names = list(self.priority)
        if preferred_provider:
            pref = preferred_provider.strip().lower()
            if pref in self.providers:
                names = [pref] + [n for n in names if n != pref]
        return [self.providers[n] for n in names if n in self.providers]

    def has_enabled_provider(self) -> bool:
        return any(p.enabled and p.is_configured() for p in self.providers.values())

    async def search(
        self,
        query: str,
        *,
        max_results: Optional[int] = None,
        timeout_s: Optional[float] = None,
        preferred_provider: Optional[str] = None,
    ) -> WebSearchResponse:
        t0 = time.perf_counter()
        clean_query = sanitize_search_query(query)
        if not clean_query:
            return WebSearchResponse(
                query="",
                provider="none",
                status="empty",
                error="Empty search query",
            )

        eff_limit = max(1, min(int(max_results or self.default_max_results), self.max_results_cap))
        eff_timeout = float(timeout_s if timeout_s is not None else self.timeout_seconds)

        attempted: List[str] = []
        errors: List[str] = []
        primary_attempted = False

        for provider in self.ordered_providers(preferred_provider=preferred_provider):
            if not provider.enabled or not provider.is_configured():
                continue
            attempted.append(provider.name)
            try:
                res = await asyncio.wait_for(
                    provider.search(clean_query, max_results=eff_limit, timeout_s=eff_timeout),
                    timeout=eff_timeout + 0.5,
                )
            except asyncio.TimeoutError:
                errors.append(f"{provider.name}: timed out after {eff_timeout:.1f}s")
                primary_attempted = True
                continue
            except Exception as exc:
                errors.append(f"{provider.name}: {type(exc).__name__}")
                primary_attempted = True
                continue

            if res.ok:
                res.fallback_used = primary_attempted
                res.attempted_providers = list(attempted)
                return res

            errors.append(f"{provider.name}: {res.error or res.status}")
            primary_attempted = True

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if not attempted:
            return WebSearchResponse(
                query=clean_query,
                provider="none",
                status="unavailable",
                error="No enabled and configured web search providers",
                latency_ms=elapsed_ms,
                attempted_providers=[],
            )
        return WebSearchResponse(
            query=clean_query,
            provider=attempted[-1],
            status="unavailable",
            error="; ".join(errors) or "All web search providers failed",
            latency_ms=elapsed_ms,
            fallback_used=len(attempted) > 1,
            attempted_providers=attempted,
        )

    async def check_provider_health(self, name: str, timeout_s: float = 3.5) -> ProviderHealth:
        key = name.strip().lower()
        provider = self.providers.get(key)
        if provider is None:
            return ProviderHealth(
                name=key,
                enabled=False,
                configured=False,
                status="unconfigured",
                detail="Unknown provider",
            )
        return await provider.check_health(timeout_s=timeout_s)

    async def check_all_health(self, timeout_s: float = 3.5) -> Dict[str, ProviderHealth]:
        ordered = self.ordered_providers()
        results = await asyncio.gather(
            *(p.check_health(timeout_s=timeout_s) for p in ordered),
            return_exceptions=True,
        )
        out: Dict[str, ProviderHealth] = {}
        for provider, res in zip(ordered, results):
            if isinstance(res, ProviderHealth):
                out[provider.name] = res
            else:
                out[provider.name] = ProviderHealth(
                    name=provider.name,
                    enabled=provider.enabled,
                    configured=provider.is_configured(),
                    status="failed",
                    detail=f"Health probe error: {type(res).__name__}",
                )
        return out

    @staticmethod
    def format_for_reasoning(response: WebSearchResponse, *, max_items: Optional[int] = None) -> str:
        """Format verified search results for HAL's reasoning model to synthesize."""
        if not response.ok:
            return ""
        items = response.results[:max_items] if max_items else response.results
        lines: List[str] = []
        if response.answer:
            lines.append(f"Direct summary ({response.provider}): {response.answer[:400]}")
        for idx, item in enumerate(items, start=1):
            snip = f" — {item.snippet[:220]}" if item.snippet else ""
            lines.append(f"{idx}. {item.title} ({item.url}){snip}")
        return "\n".join(lines)


def build_web_search_router(config: Optional[Dict[str, Any]] = None) -> WebSearchRouter:
    """Build a WebSearchRouter from HAL 9000's unified config dict."""
    cfg = config if isinstance(config, dict) else {}
    ws_cfg = cfg.get("engine", {}).get("web_search", {})
    if not isinstance(ws_cfg, dict):
        ws_cfg = {}

    priority = ws_cfg.get("priority") or list(DEFAULT_PROVIDER_PRIORITY)
    if isinstance(priority, str):
        priority = [p.strip() for p in priority.split(",") if p.strip()]

    default_max_results = int(ws_cfg.get("default_max_results", 5))
    timeout_seconds = float(ws_cfg.get("timeout_seconds", 6.0))

    provider_configs: Dict[str, Dict[str, Any]] = {
        "tavily": {
            "enabled": bool(ws_cfg.get("tavily_enabled", True)),
            "endpoint": str(ws_cfg.get("tavily_endpoint") or "https://api.tavily.com/search"),
            "search_depth": str(ws_cfg.get("tavily_search_depth") or "basic"),
            "include_answer": bool(ws_cfg.get("tavily_include_answer", True)),
        },
        "searxng": {
            "enabled": bool(ws_cfg.get("searxng_enabled", True)),
            "endpoint": str(ws_cfg.get("searxng_url") or "http://localhost:8080"),
            "language": str(ws_cfg.get("language") or "en"),
        },
        "gemini_grounding": {
            "enabled": bool(ws_cfg.get("gemini_grounding_enabled", False)),
            "model": str(ws_cfg.get("gemini_grounding_model") or "gemini-2.5-flash"),
        },
    }

    providers: Dict[str, WebSearchProvider] = {}
    for name, factory in PROVIDER_REGISTRY.items():
        providers[name] = factory(provider_configs.get(name, {}))

    return WebSearchRouter(
        providers,
        priority=priority,
        default_max_results=default_max_results,
        timeout_seconds=timeout_seconds,
    )
