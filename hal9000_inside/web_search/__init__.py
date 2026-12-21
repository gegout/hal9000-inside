"""Pluggable Web Search subsystem for HAL 9000 Inside (Tavily primary, SearXNG fallback, extensible registry)."""

from .models import ProviderHealth, WebSearchProvider, WebSearchResponse, WebSearchResult
from .secrets import (
    SECRETS_PATH,
    load_searxng_url,
    load_tavily_api_key,
    redact_key,
    save_provider_api_key,
)

try:
    from .providers import (
        GEMINI_GROUNDING_BASE_URL,
        PROVIDER_REGISTRY,
        TAVILY_SEARCH_URL,
        GeminiGroundingSearchProvider,
        SearXNGSearchProvider,
        TavilySearchProvider,
        register_provider,
    )
    from .router import (
        DEFAULT_PROVIDER_PRIORITY,
        WebSearchRouter,
        build_web_search_router,
        sanitize_search_query,
    )
except ModuleNotFoundError:
    DEFAULT_PROVIDER_PRIORITY = ("tavily", "searxng", "gemini_grounding")  # type: ignore[assignment]

__all__ = [
    "DEFAULT_PROVIDER_PRIORITY",
    "GEMINI_GROUNDING_BASE_URL",
    "PROVIDER_REGISTRY",
    "SECRETS_PATH",
    "TAVILY_SEARCH_URL",
    "GeminiGroundingSearchProvider",
    "ProviderHealth",
    "SearXNGSearchProvider",
    "TavilySearchProvider",
    "WebSearchProvider",
    "WebSearchResponse",
    "WebSearchResult",
    "WebSearchRouter",
    "build_web_search_router",
    "load_searxng_url",
    "load_tavily_api_key",
    "redact_key",
    "register_provider",
    "sanitize_search_query",
    "save_provider_api_key",
]
