"""Pluggable Web Search providers: Tavily (primary), SearXNG (self-hosted fallback), and Gemini Grounding slot."""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Callable, Dict, List, Optional

import httpx

from .models import ProviderHealth, WebSearchProvider, WebSearchResponse, WebSearchResult
from .secrets import load_searxng_url, load_tavily_api_key

logger = logging.getLogger(__name__)

TAVILY_SEARCH_URL = "https://api.tavily.com/search"
GEMINI_GROUNDING_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"


class TavilySearchProvider:
    """Primary web search provider using the Tavily Search REST API."""

    name = "tavily"

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        endpoint: str = TAVILY_SEARCH_URL,
        enabled: bool = True,
        search_depth: str = "basic",
        include_answer: bool = True,
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        self._explicit_api_key = (api_key or "").strip()
        self.endpoint = (endpoint or TAVILY_SEARCH_URL).strip()
        self.enabled = bool(enabled)
        self.search_depth = search_depth if search_depth in ("basic", "advanced") else "basic"
        self.include_answer = bool(include_answer)
        self._http_client = http_client

    def _resolve_api_key(self) -> str:
        return self._explicit_api_key or load_tavily_api_key()

    def is_configured(self) -> bool:
        return bool(self._resolve_api_key())

    async def search(
        self,
        query: str,
        *,
        max_results: int = 5,
        timeout_s: float = 6.0,
    ) -> WebSearchResponse:
        t0 = time.perf_counter()
        if not self.enabled:
            return WebSearchResponse(
                query=query,
                provider=self.name,
                status="unavailable",
                error="Provider disabled",
                attempted_providers=[self.name],
            )
        api_key = self._resolve_api_key()
        if not api_key:
            return WebSearchResponse(
                query=query,
                provider=self.name,
                status="unavailable",
                error="TAVILY_API_KEY not configured",
                attempted_providers=[self.name],
            )

        clamped_max = max(1, min(int(max_results), 20))
        payload = {
            "query": query,
            "max_results": clamped_max,
            "search_depth": self.search_depth,
            "include_answer": self.include_answer,
            "include_raw_content": False,
        }
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "hal9000-inside-web-search",
        }

        try:
            if self._http_client is not None:
                resp = await self._http_client.post(
                    self.endpoint,
                    json=payload,
                    headers=headers,
                    timeout=timeout_s,
                )
            else:
                async with httpx.AsyncClient(timeout=timeout_s) as client:
                    resp = await client.post(self.endpoint, json=payload, headers=headers)

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if resp.status_code in (401, 403):
                return WebSearchResponse(
                    query=query,
                    provider=self.name,
                    status="error",
                    error=f"Authentication failed (HTTP {resp.status_code})",
                    latency_ms=elapsed_ms,
                    attempted_providers=[self.name],
                )
            if resp.status_code == 429:
                return WebSearchResponse(
                    query=query,
                    provider=self.name,
                    status="error",
                    error="Rate limited (HTTP 429)",
                    latency_ms=elapsed_ms,
                    attempted_providers=[self.name],
                )
            resp.raise_for_status()
            data = resp.json()
        except httpx.TimeoutException:
            return WebSearchResponse(
                query=query,
                provider=self.name,
                status="error",
                error=f"Timed out after {timeout_s:.1f}s",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                attempted_providers=[self.name],
            )
        except Exception as exc:
            return WebSearchResponse(
                query=query,
                provider=self.name,
                status="error",
                error=f"Request failed: {type(exc).__name__}",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                attempted_providers=[self.name],
            )

        raw_results = data.get("results") if isinstance(data, dict) else []
        results: List[WebSearchResult] = []
        seen_urls: set[str] = set()
        for row in raw_results or []:
            if not isinstance(row, dict):
                continue
            url = str(row.get("url") or "").strip()
            title = str(row.get("title") or url).strip()
            snippet = str(row.get("content") or row.get("snippet") or "").strip()[:500]
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)
            score_val = row.get("score")
            results.append(
                WebSearchResult(
                    title=title,
                    url=url,
                    snippet=snippet,
                    provider=self.name,
                    score=float(score_val) if isinstance(score_val, (int, float)) else None,
                    published_date=str(row.get("published_date")).strip() if row.get("published_date") else None,
                )
            )
            if len(results) >= clamped_max:
                break

        answer = str(data.get("answer") or "").strip() or None if isinstance(data, dict) else None
        status = "ok" if (results or answer) else "empty"
        return WebSearchResponse(
            query=query,
            provider=self.name,
            results=results,
            answer=answer,
            status=status,
            latency_ms=elapsed_ms,
            attempted_providers=[self.name],
        )

    async def check_health(self, timeout_s: float = 3.5) -> ProviderHealth:
        if not self.enabled:
            return ProviderHealth(
                name=self.name,
                enabled=False,
                configured=self.is_configured(),
                status="disabled",
                detail="Disabled in settings",
            )
        if not self.is_configured():
            return ProviderHealth(
                name=self.name,
                enabled=True,
                configured=False,
                status="unconfigured",
                detail="TAVILY_API_KEY not configured",
            )
        res = await self.search("Tavily Search API", max_results=1, timeout_s=timeout_s)
        if res.ok:
            return ProviderHealth(
                name=self.name,
                enabled=True,
                configured=True,
                status="healthy",
                detail=f"Connected ({len(res.results)} result, {res.latency_ms:.0f} ms)",
                latency_ms=res.latency_ms,
            )
        if res.error and "Authentication" in res.error:
            return ProviderHealth(
                name=self.name,
                enabled=True,
                configured=True,
                status="failed",
                detail=res.error,
                latency_ms=res.latency_ms,
            )
        return ProviderHealth(
            name=self.name,
            enabled=True,
            configured=True,
            status="degraded",
            detail=res.error or f"Status: {res.status}",
            latency_ms=res.latency_ms,
        )


class SearXNGSearchProvider:
    """Self-hosted SearXNG fallback web search provider using JSON output."""

    name = "searxng"

    def __init__(
        self,
        *,
        base_url: Optional[str] = None,
        enabled: bool = True,
        language: str = "en",
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        self.base_url = load_searxng_url(base_url)
        self.enabled = bool(enabled)
        self.language = (language or "en").strip()
        self._http_client = http_client

    def is_configured(self) -> bool:
        return bool(self.base_url and self.base_url.startswith(("http://", "https://")))

    async def search(
        self,
        query: str,
        *,
        max_results: int = 5,
        timeout_s: float = 6.0,
    ) -> WebSearchResponse:
        t0 = time.perf_counter()
        if not self.enabled:
            return WebSearchResponse(
                query=query,
                provider=self.name,
                status="unavailable",
                error="Provider disabled",
                attempted_providers=[self.name],
            )
        if not self.is_configured():
            return WebSearchResponse(
                query=query,
                provider=self.name,
                status="unavailable",
                error="SearXNG endpoint URL not configured",
                attempted_providers=[self.name],
            )

        clamped_max = max(1, min(int(max_results), 25))
        url = f"{self.base_url}/search"
        params = {
            "q": query,
            "format": "json",
            "language": self.language,
            "safesearch": "0",
        }
        headers = {
            "Accept": "application/json",
            "User-Agent": "hal9000-inside-web-search",
        }

        try:
            if self._http_client is not None:
                resp = await self._http_client.get(
                    url,
                    params=params,
                    headers=headers,
                    timeout=timeout_s,
                )
            else:
                async with httpx.AsyncClient(timeout=timeout_s) as client:
                    resp = await client.get(url, params=params, headers=headers)

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if resp.status_code == 403:
                return WebSearchResponse(
                    query=query,
                    provider=self.name,
                    status="error",
                    error="JSON format forbidden (HTTP 403 — enable json in SearXNG settings.yml)",
                    latency_ms=elapsed_ms,
                    attempted_providers=[self.name],
                )
            resp.raise_for_status()
            data = resp.json()
        except httpx.TimeoutException:
            return WebSearchResponse(
                query=query,
                provider=self.name,
                status="error",
                error=f"Timed out after {timeout_s:.1f}s",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                attempted_providers=[self.name],
            )
        except Exception as exc:
            return WebSearchResponse(
                query=query,
                provider=self.name,
                status="error",
                error=f"Unreachable at {self.base_url} ({type(exc).__name__})",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                attempted_providers=[self.name],
            )

        raw_results = data.get("results") if isinstance(data, dict) else []
        results: List[WebSearchResult] = []
        seen_urls: set[str] = set()
        for row in raw_results or []:
            if not isinstance(row, dict):
                continue
            r_url = str(row.get("url") or "").strip()
            title = str(row.get("title") or r_url).strip()
            snippet = str(row.get("content") or row.get("snippet") or "").strip()[:500]
            if not r_url or r_url in seen_urls:
                continue
            seen_urls.add(r_url)
            score_val = row.get("score")
            results.append(
                WebSearchResult(
                    title=title,
                    url=r_url,
                    snippet=snippet,
                    provider=self.name,
                    score=float(score_val) if isinstance(score_val, (int, float)) else None,
                    published_date=str(row.get("publishedDate")).strip() if row.get("publishedDate") else None,
                )
            )
            if len(results) >= clamped_max:
                break

        status = "ok" if results else "empty"
        return WebSearchResponse(
            query=query,
            provider=self.name,
            results=results,
            status=status,
            latency_ms=elapsed_ms,
            attempted_providers=[self.name],
        )

    async def check_health(self, timeout_s: float = 3.5) -> ProviderHealth:
        if not self.enabled:
            return ProviderHealth(
                name=self.name,
                enabled=False,
                configured=self.is_configured(),
                status="disabled",
                detail="Disabled in settings",
            )
        if not self.is_configured():
            return ProviderHealth(
                name=self.name,
                enabled=True,
                configured=False,
                status="unconfigured",
                detail="Endpoint URL not configured",
            )
        res = await self.search("Ubuntu Linux", max_results=2, timeout_s=timeout_s)
        if res.ok:
            return ProviderHealth(
                name=self.name,
                enabled=True,
                configured=True,
                status="healthy",
                detail=f"JSON API ready at {self.base_url} ({len(res.results)} results, {res.latency_ms:.0f} ms)",
                latency_ms=res.latency_ms,
            )
        if res.status == "empty":
            return ProviderHealth(
                name=self.name,
                enabled=True,
                configured=True,
                status="degraded",
                detail=f"Reachable at {self.base_url}, but returned 0 results",
                latency_ms=res.latency_ms,
            )
        return ProviderHealth(
            name=self.name,
            enabled=True,
            configured=True,
            status="failed",
            detail=res.error or f"Unreachable at {self.base_url}",
            latency_ms=res.latency_ms,
        )


class GeminiGroundingSearchProvider:
    """Pluggable Google Gemini Search Grounding provider (disabled by default, ready to enable)."""

    name = "gemini_grounding"

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        model: str = "gemini-2.5-flash",
        enabled: bool = False,
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        self._explicit_api_key = (api_key or "").strip()
        self.model = (model or "gemini-2.5-flash").strip()
        self.enabled = bool(enabled)
        self._http_client = http_client

    def _resolve_api_key(self) -> str:
        if self._explicit_api_key:
            return self._explicit_api_key
        env_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if env_key:
            return env_key
        try:
            from hal9000_inside.llm.client import load_gemini_api_key
            return (load_gemini_api_key() or "").strip()
        except Exception:
            return ""

    def is_configured(self) -> bool:
        return bool(self._resolve_api_key())

    async def search(
        self,
        query: str,
        *,
        max_results: int = 5,
        timeout_s: float = 8.0,
    ) -> WebSearchResponse:
        t0 = time.perf_counter()
        if not self.enabled:
            return WebSearchResponse(
                query=query,
                provider=self.name,
                status="unavailable",
                error="Provider disabled",
                attempted_providers=[self.name],
            )
        api_key = self._resolve_api_key()
        if not api_key:
            return WebSearchResponse(
                query=query,
                provider=self.name,
                status="unavailable",
                error="GEMINI_API_KEY not configured",
                attempted_providers=[self.name],
            )

        url = f"{GEMINI_GROUNDING_BASE_URL}/models/{self.model}:generateContent"
        payload = {
            "contents": [{"parts": [{"text": f"Search and concisely summarize verified facts for: {query}"}]}],
            "tools": [{"google_search": {}}],
        }
        headers = {
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
        }
        try:
            if self._http_client is not None:
                resp = await self._http_client.post(url, json=payload, headers=headers, timeout=timeout_s)
            else:
                async with httpx.AsyncClient(timeout=timeout_s) as client:
                    resp = await client.post(url, json=payload, headers=headers)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            return WebSearchResponse(
                query=query,
                provider=self.name,
                status="error",
                error=f"Gemini grounding failed: {type(exc).__name__}",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                attempted_providers=[self.name],
            )

        candidates = data.get("candidates") if isinstance(data, dict) else []
        answer_text = ""
        results: List[WebSearchResult] = []
        if candidates and isinstance(candidates[0], dict):
            parts = candidates[0].get("content", {}).get("parts", [])
            answer_text = " ".join(str(p.get("text") or "").strip() for p in parts if isinstance(p, dict)).strip()
            meta = candidates[0].get("groundingMetadata") or {}
            chunks = meta.get("groundingChunks") or []
            seen_urls: set[str] = set()
            for ch in chunks:
                web = ch.get("web") if isinstance(ch, dict) else None
                if not isinstance(web, dict):
                    continue
                r_url = str(web.get("uri") or "").strip()
                title = str(web.get("title") or r_url).strip()
                if not r_url or r_url in seen_urls:
                    continue
                seen_urls.add(r_url)
                results.append(
                    WebSearchResult(
                        title=title,
                        url=r_url,
                        snippet=answer_text[:280],
                        provider=self.name,
                    )
                )
                if len(results) >= max(1, min(int(max_results), 20)):
                    break

        return WebSearchResponse(
            query=query,
            provider=self.name,
            results=results,
            answer=answer_text or None,
            status="ok" if (results or answer_text) else "empty",
            latency_ms=elapsed_ms,
            attempted_providers=[self.name],
        )

    async def check_health(self, timeout_s: float = 3.5) -> ProviderHealth:
        if not self.enabled:
            return ProviderHealth(
                name=self.name,
                enabled=False,
                configured=self.is_configured(),
                status="disabled",
                detail="Disabled (pluggable slot ready)",
            )
        if not self.is_configured():
            return ProviderHealth(
                name=self.name,
                enabled=True,
                configured=False,
                status="unconfigured",
                detail="GEMINI_API_KEY not configured",
            )
        return ProviderHealth(
            name=self.name,
            enabled=True,
            configured=True,
            status="healthy",
            detail=f"Configured ({self.model})",
        )


# Pluggable provider registry — additional providers can register here without editing core routing.
ProviderFactory = Callable[[Dict[str, Any]], WebSearchProvider]
PROVIDER_REGISTRY: Dict[str, ProviderFactory] = {}


def register_provider(name: str, factory: ProviderFactory) -> None:
    """Register a custom WebSearchProvider factory by name."""
    PROVIDER_REGISTRY[name.strip().lower()] = factory


def _register_builtin_providers() -> None:
    register_provider(
        "tavily",
        lambda cfg: TavilySearchProvider(
            api_key=cfg.get("api_key"),
            endpoint=str(cfg.get("endpoint") or TAVILY_SEARCH_URL),
            enabled=bool(cfg.get("enabled", True)),
            search_depth=str(cfg.get("search_depth") or "basic"),
            include_answer=bool(cfg.get("include_answer", True)),
        ),
    )
    register_provider(
        "searxng",
        lambda cfg: SearXNGSearchProvider(
            base_url=cfg.get("endpoint") or cfg.get("base_url"),
            enabled=bool(cfg.get("enabled", True)),
            language=str(cfg.get("language") or "en"),
        ),
    )
    register_provider(
        "gemini_grounding",
        lambda cfg: GeminiGroundingSearchProvider(
            api_key=cfg.get("api_key"),
            model=str(cfg.get("model") or "gemini-2.5-flash"),
            enabled=bool(cfg.get("enabled", False)),
        ),
    )


_register_builtin_providers()
