from .client import (
    LLMClient,
    RemoteUnreachableError,
    load_openrouter_api_key,
    load_system_prompt,
    resolve_system_prompt_path,
    DEFAULT_SYSTEM_PROMPT_PATH,
    HAL9000_SYSTEM_PROMPT,
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    FALLBACK_MODEL,
)
from .local_server import (
    LocalServerConfig,
    LocalServerManager,
    VALID_ENGINES,
    discover_engine,
    build_engine_environment,
    verify_model_file,
)
from .prompts import (
    DEFAULT_HAL_PERSONA_INSTRUCTIONS,
    build_local_smollm3_messages,
    format_authoritative_memories_message,
)
from .router import LLMRouter, ConnectivityMonitor, DEFAULT_LOCAL_ENDPOINT, DEFAULT_LOCAL_MODEL

__all__ = [
    "LLMClient",
    "LLMRouter",
    "RemoteUnreachableError",
    "ConnectivityMonitor",
    "DEFAULT_LOCAL_ENDPOINT",
    "DEFAULT_LOCAL_MODEL",
    "LocalServerConfig",
    "LocalServerManager",
    "VALID_ENGINES",
    "discover_engine",
    "build_engine_environment",
    "verify_model_file",
    "DEFAULT_HAL_PERSONA_INSTRUCTIONS",
    "build_local_smollm3_messages",
    "format_authoritative_memories_message",
    "load_openrouter_api_key",
    "load_system_prompt",
    "resolve_system_prompt_path",
    "DEFAULT_SYSTEM_PROMPT_PATH",
    "HAL9000_SYSTEM_PROMPT",
    "DEFAULT_BASE_URL",
    "DEFAULT_MODEL",
    "FALLBACK_MODEL",
]
