"""HAL 9000 Inside Unified Configuration System.

Config file location: ~/.hal9000-inside/config.toml
Organized across 4 primary layers and sublayers:
1. [cli]           - Command-line interfaces, flags, interactive/auto mode, devices
2. [environment]   - Base data directories, socket paths, external binary paths, environment overrides
3. [files]         - Dedicated configuration & model file paths (OpenRouter, Piper TTS, models)
4. [engine]        - Core internal defaults (LLM router, speech/audio VAD, sleep budgets, embeddings)
"""

import os
from pathlib import Path
from typing import Any, Dict, Optional

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib  # Fallback for Python < 3.11 if needed

def _resolve_config_dir() -> str:
    """Resolve ~/.hal9000-inside, preferring SNAP_REAL_HOME inside a Snap when accessible."""
    real_home = os.environ.get("SNAP_REAL_HOME", "").strip()
    if real_home:
        candidate = os.path.join(real_home, ".hal9000-inside")
        try:
            os.makedirs(candidate, exist_ok=True)
            if os.path.isdir(candidate) and os.access(candidate, os.R_OK):
                return candidate
        except OSError:
            pass
    return os.path.expanduser("~/.hal9000-inside")


CONFIG_DIR = _resolve_config_dir()
CONFIG_PATH = os.path.join(CONFIG_DIR, "config.toml")

DEFAULT_CONFIG_TOML = """# ==============================================================================
# HAL 9000 Inside - Master Configuration
# Location: ~/.hal9000-inside/config.toml
# ==============================================================================

# ------------------------------------------------------------------------------
# Layer 1: CLI & Interface Parameters
# ------------------------------------------------------------------------------
[cli]
auto_mode = true                  # Auto conversation mode with continuous voice detection
brain_view = "compact"            # Brain activity stdout view: "compact" | "full" | "off"
brain_log = ""                    # Optional append-only JSONL log path for brain activity events
local_engine = "auto"             # Bundled SmolLM3 engine: "intel-cpu" | "intel-gpu" | "nvidia-gpu" | "auto"
capture_device = ""               # ALSA capture device name (e.g. "hw:CARD=Talk,DEV=0" or "" for system default)
playback_device = ""              # ALSA playback device name ("" for system default)
input_wav = ""                    # Path to input WAV file to drive session from file instead of microphone
output_wav = ""                   # Path to output WAV file to record assistant speech instead of speaker
sleep_after_minutes = 2.0         # Minutes of continuous silence before auto-entering sleep mode
remote_deadline_seconds = 8.0     # Maximum seconds before falling back from remote to local LLM
enable_nvidia = true              # Force enable/disable NVIDIA GPU acceleration (null = auto-detect)
enable_intel = true               # Force enable/disable Intel GPU acceleration (null = auto-detect)

[cli.sleep]
duration_minutes = 10.0           # Default duration for standalone headless sleep command (`hal9000-inside sleep`)

[cli.runlocal]
endpoint = "http://localhost:8336/v1" # Local OpenAI-compatible endpoint URL
model = "gemma4-e4b"                  # Local model ID
engine = "auto"                       # Local engine: "intel-cpu" | "intel-gpu" | "nvidia-gpu" | "auto"
system_prompt = "models/hal9000/system_prompt.md" # Markdown file describing the system prompt for HAL 9000

# ------------------------------------------------------------------------------
# Layer 2: Environment & System Paths
# ------------------------------------------------------------------------------
[environment]
# Storage base directory (dialogue_history.db, Qdrant vectors, logs)
data_dir = "~/.local/share/hal9000-inside"

# STT socket communication
myna_socket_path = "/tmp/myna.sock"

# Hardware environment restrictions / visibility overrides
cuda_visible_devices = ""         # Set to restrict CUDA visible devices (e.g. "0"), or "" for all
ze_affinity_mask = ""             # Set to restrict Intel oneAPI Level Zero affinity mask, or "" for all

# MCP External Browser paths (Puppeteer)
node_bin = ""                     # Path to Node.js executable ("" for auto-discovery)
chrome_bin = ""                   # Path to Chromium/Chrome executable ("" for auto-discovery)
node_path = ""                    # NODE_PATH for global node modules ("" for auto-discovery)

# ------------------------------------------------------------------------------
# Layer 3: Configuration Files & Models on Disk
# ------------------------------------------------------------------------------
[files]
# LLM credentials configuration file
openrouter_config_path = "~/.openrouter.config"

# Markdown file describing the system prompt for HAL 9000
system_prompt_path = "models/hal9000/system_prompt.md"

# Voice model files (Piper TTS)
tts_model_path = "models/hal9000/hal.onnx"
tts_config_path = "models/hal9000/hal.onnx.json"

# Multilingual embedding model directory
e5_model_dir = "~/.cache/hal9000/models/multilingual-e5-small/onnx"

# Myna Parakeet speech recognition model directory
parakeet_model_dir = "~/.cache/myna/models/parakeet-tdt-0.6b-v3-int8"

# ------------------------------------------------------------------------------
[persona]
system_prompt = ""                # Custom HAL 9000 system prompt (empty = built-in HAL 9000 prompt)

# Layer 4: Engine Defaults & Cognitive Subsystems
# ------------------------------------------------------------------------------

# Sublayer 4.1: LLM Client, Local SmolLM3 & Second-Thought Reflection
[engine.llm]
remote_base_url = "https://generativelanguage.googleapis.com/v1beta/openai"
remote_model = "gemini-4-neon"
remote_fallback_model = "gemini-2.5-flash"
local_base_url = "http://localhost:8336/v1"
local_model = "gemma4-e4b"
local_engine = "auto"             # "intel-cpu" | "intel-gpu" | "nvidia-gpu" | "auto"
local_port = 8336
local_context_size = 4096
local_parallel_slots = 1
local_gpu_layers = 999
remote_min_cadence_seconds = 30.0
second_thought_grace_seconds = 2.0
second_thought_spoken_followups = false
retrieval_deadline_ms = 150.0
context_summary_max_tokens = 64
probe_interval_seconds = 15.0
probe_timeout_seconds = 2.0
local_word_limit = 48

# Sublayer 4.2: Audio & Voice Activity Detection (VAD)
[engine.audio]
sample_rate = 16000               # Parakeet STT input sampling rate (Hz)
piper_sample_rate = 22050         # Piper HAL 9000 native voice rate (Hz)
vad_frame_duration_ms = 30        # Duration of each VAD frame
vad_speech_pad_ms = 300           # Padding duration around detected speech
vad_silence_threshold_factor = 2.0# Dynamic threshold multiplier against baseline noise floor
vad_min_silence_duration_ms = 1100 # Silence duration required to endpoint speech turn
vad_min_speech_duration_ms = 150  # Minimum speech duration to qualify as a turn
half_duplex_cooldown_seconds = 0.6# Mute cooldown period following speech playback
hpf_cutoff_hz = 100.0             # High-pass filter cutoff frequency in Hz (removes chassis rumble & DC)

# Sublayer 4.3: Cognitive Sleep & Consolidation Budgets
[engine.sleep]
max_minutes = 60.0                # Max sleep duration budget
max_tokens = 10000                # Token budget for endogenous curiosity & rehearsal
max_web_fetches = 20              # Max web retrieval queries during a sleep cycle

# Sublayer 4.4: Vector Memory & Retrieval
[engine.memory]
vector_dim = 384                  # Dimension of multilingual-e5 embeddings
distance = "Cosine"               # Metric used for vector similarity in Qdrant
top_k = 5                         # Default top_k context memories retrieved per turn

# Sublayer 4.5: Native MediaWiki / Wikipedia Client
[engine.wikipedia]
language = "en"                   # Default language code ("en" or "fr")
timeout_seconds = 12.0            # Request timeout in seconds
cache_ttl_seconds = 604800        # SQLite cache TTL in seconds (7 days)
max_text_chars = 4000             # Bounded text extraction limit per article
max_retries = 3                   # Retries with exponential backoff on HTTP/API errors
concurrency = 4                   # Concurrency limit for simultaneous requests

# Sublayer 4.6: Four-Adapter Knowledge Client (Wikipedia, Wikidata, arXiv, Stack Exchange)
[engine.knowledge]
timeout_seconds = 15.0            # Overall request deadline in seconds
cache_ttl_seconds = 604800        # Fresh SQLite cache TTL in seconds (7 days)
stale_ttl_seconds = 2592000       # Stale-while-revalidate TTL in seconds (30 days)
max_output_chars = 6000           # Total serialized output bounding limit
max_retries = 3                   # Retries with exponential backoff
wikipedia_enabled = true
wikipedia_endpoint = "https://en.wikipedia.org/w/api.php"
wikidata_enabled = true
wikidata_endpoint = "https://www.wikidata.org/w/api.php"
arxiv_enabled = true
arxiv_endpoint = "https://export.arxiv.org/api/query"
stackexchange_enabled = true
stackexchange_endpoint = "https://api.stackexchange.com/2.3/info?site=stackoverflow"

# Sublayer 4.7: Pluggable Web Search (Tavily Primary, Self-Hosted SearXNG Fallback, Gemini Grounding Slot)
[engine.web_search]
priority = ["tavily", "searxng", "gemini_grounding"]
default_max_results = 5           # Default number of web search results (expandable on demand up to 25)
timeout_seconds = 6.0             # Per-provider async request timeout in seconds
language = "en"                   # Default search language
tavily_enabled = true             # Primary provider (API key read from TAVILY_API_KEY env, ~/.bashrc, or secrets.json)
tavily_endpoint = "https://api.tavily.com/search"
tavily_search_depth = "basic"     # "basic" | "advanced"
tavily_include_answer = true      # Request concise answer hint alongside results
searxng_enabled = true            # Self-hosted fallback provider (JSON format required)
searxng_url = "http://localhost:8080"
gemini_grounding_enabled = false  # Pluggable Google Gemini Search Grounding slot (disabled by default)
gemini_grounding_model = "gemini-2.5-flash"
concurrency = 4                   # Concurrency limit for simultaneous requests
user_agent = "HAL9000-Inside/0.8.1 (https://github.com/cgegout/hal9000-inside; contact: hal@discovery-one.space)"

# ------------------------------------------------------------------------------
# Layer 5: Desktop Integration (GNOME Top-Bar Extension & Autostart)
# ------------------------------------------------------------------------------
[desktop]
top_bar_enabled = true            # Enable native GNOME top-bar telemetry & quick controls
autostart = false                 # Start HAL 9000 automatically at login (XDG autostart)
startup_mode = "active"           # Initial state at launch: "active" | "sleeping" | "disabled"
show_lens = true                  # Show HAL lens indicator in top bar
show_speaker = true               # Show speaker mute indicator in top bar
show_microphone = true            # Show microphone capture indicator in top bar
show_meter = true                 # Show 5-bar voice input VU meter in top bar
show_sleep = true                 # Show sleep crescent indicator in top bar
show_health = true                # Show overall health indicator in top bar
meter_enabled = true              # Enable live microphone RMS VU meter streaming
meter_sensitivity = 1.0           # Voice meter sensitivity multiplier (0.25 - 4.0)
meter_refresh_hz = 12.0           # Voice meter publish cadence in Hz (5.0 - 20.0)
"""


def _deep_merge(base: dict, update: dict) -> dict:
    """Recursively merge update dict into base dict."""
    result = base.copy()
    for key, value in update.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def ensure_config_file(config_path: str = CONFIG_PATH) -> str:
    """Ensure ~/.hal9000-inside/config.toml exists. Create it with defaults if missing."""
    p = Path(os.path.expanduser(config_path))
    if not p.is_file():
        p.parent.mkdir(parents=True, exist_ok=True, mode=0o755)
        p.write_text(DEFAULT_CONFIG_TOML, encoding="utf-8")
        p.chmod(0o644)
    return str(p)


def load_config(config_path: str = CONFIG_PATH) -> Dict[str, Any]:
    """Load configuration from ~/.hal9000-inside/config.toml, creating it if needed."""
    resolved_path = ensure_config_file(config_path)
    try:
        with open(resolved_path, "rb") as f:
            user_config = tomllib.load(f)
        default_dict = tomllib.loads(DEFAULT_CONFIG_TOML)
        return _deep_merge(default_dict, user_config)
    except Exception as e:
        import logging
        logging.getLogger(__name__).warning(f"Could not parse config from {resolved_path} ({e}), using defaults.")
        return tomllib.loads(DEFAULT_CONFIG_TOML)


def get_default_config() -> Dict[str, Any]:
    """Return default configuration dictionary."""
    return tomllib.loads(DEFAULT_CONFIG_TOML)


def save_config_atomic(updates: Dict[str, Any], config_path: str = CONFIG_PATH) -> Dict[str, Any]:
    """Atomically update config.toml preserving existing formatting and comments.
    
    `updates` is a dictionary structured by section, e.g.:
    {
        "cli": {"auto_mode": True},
        "engine.llm": {"local_port": 8366}
    }
    """
    import re
    import tempfile

    resolved_path = ensure_config_file(config_path)
    p = Path(resolved_path)

    content = p.read_text(encoding="utf-8")

    def _update_section_key(text: str, section: str, key: str, val: Any) -> str:
        sec_pattern = re.compile(rf'(\[{re.escape(section)}\][\s\S]*?)(?=\n\[|\Z)')
        m = sec_pattern.search(text)
        if not m:
            # Section not found, append it
            val_repr = _format_toml_val(val)
            return text.rstrip() + f"\n\n[{section}]\n{key} = {val_repr}\n"

        sec_text = m.group(1)
        val_repr = _format_toml_val(val)
        line_pattern = re.compile(rf'^(?P<indent>\s*){re.escape(key)}\s*=\s*[^#\n]+(?P<comment>\s*#.*)?$', re.MULTILINE)
        if line_pattern.search(sec_text):
            new_sec_text = line_pattern.sub(rf'\g<indent>{key} = {val_repr}\g<comment>', sec_text)
        else:
            new_sec_text = sec_text.rstrip() + f"\n{key} = {val_repr}\n"
        return text[:m.start()] + new_sec_text + text[m.end():]

    def _format_toml_val(v: Any) -> str:
        if isinstance(v, bool):
            return "true" if v else "false"
        elif isinstance(v, (int, float)):
            return str(v)
        elif isinstance(v, str):
            escaped = v.replace('"', '\\"')
            return f'"{escaped}"'
        elif isinstance(v, list):
            items = ", ".join(_format_toml_val(i) for i in v)
            return f"[{items}]"
        return str(v)

    # Flatten nested dictionaries if needed
    for sec_or_group, items in updates.items():
        if isinstance(items, dict):
            for k, v in items.items():
                if isinstance(v, dict):
                    nested_sec = f"{sec_or_group}.{k}"
                    for sub_k, sub_v in v.items():
                        content = _update_section_key(content, nested_sec, sub_k, sub_v)
                else:
                    content = _update_section_key(content, sec_or_group, k, v)

    # Atomic write via temporary file
    temp_dir = p.parent
    with tempfile.NamedTemporaryFile("w", dir=temp_dir, delete=False, encoding="utf-8") as tf:
        tf.write(content)
        temp_name = tf.name

    os.replace(temp_name, str(p))
    os.chmod(str(p), 0o644)
    return load_config(config_path)
