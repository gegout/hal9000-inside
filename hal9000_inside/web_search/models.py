"""Domain models and provider protocol for HAL 9000 pluggable Web Search."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, runtime_checkable


@dataclass(frozen=True)
class WebSearchResult:
    """Single normalized web search result preserving source URL."""

    title: str
    url: str
    snippet: str
    provider: str
    score: Optional[float] = None
    published_date: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "title": self.title,
            "url": self.url,
            "snippet": self.snippet,
            "provider": self.provider,
            "score": self.score,
            "published_date": self.published_date,
        }

    def to_evidence_dict(self) -> Dict[str, Any]:
        """Format compatible with TaskLedger & GUI DialogueView/SilentChat source links."""
        return {
            "title": self.title or self.url,
            "url": self.url,
            "source": self.provider,
            "text": self.snippet,
        }


@dataclass
class WebSearchResponse:
    """Normalized response from a web search provider or fallback router."""

    query: str
    provider: str
    results: List[WebSearchResult] = field(default_factory=list)
    answer: Optional[str] = None
    status: str = "ok"  # "ok" | "empty" | "unavailable" | "error"
    error: Optional[str] = None
    latency_ms: float = 0.0
    fallback_used: bool = False
    attempted_providers: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.status == "ok" and bool(self.results or self.answer)

    def urls(self) -> List[str]:
        seen: List[str] = []
        for item in self.results:
            if item.url and item.url not in seen:
                seen.append(item.url)
        return seen

    def to_evidence_list(self) -> List[Dict[str, Any]]:
        return [r.to_evidence_dict() for r in self.results if r.url]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "provider": self.provider,
            "status": self.status,
            "error": self.error,
            "latency_ms": round(self.latency_ms, 1),
            "fallback_used": self.fallback_used,
            "attempted_providers": list(self.attempted_providers),
            "answer": self.answer,
            "results": [r.to_dict() for r in self.results],
        }


@dataclass
class ProviderHealth:
    """Live health and configuration status of a single search provider."""

    name: str
    enabled: bool
    configured: bool
    status: str  # "healthy" | "degraded" | "failed" | "disabled" | "unconfigured"
    detail: str
    latency_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "enabled": self.enabled,
            "configured": self.configured,
            "status": self.status,
            "detail": self.detail,
            "latency_ms": round(self.latency_ms, 1),
        }


@runtime_checkable
class WebSearchProvider(Protocol):
    """Pluggable contract implemented by every web search provider."""

    name: str
    enabled: bool

    def is_configured(self) -> bool: ...

    async def search(
        self,
        query: str,
        *,
        max_results: int = 5,
        timeout_s: float = 6.0,
    ) -> WebSearchResponse: ...

    async def check_health(self, timeout_s: float = 3.0) -> ProviderHealth: ...
