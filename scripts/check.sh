#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

if [ -x ".venv/bin/python" ]; then
    PYTHON=".venv/bin/python"
else
    PYTHON="python3"
fi

ISO_DIR="$(mktemp -d -t hal9000_check_XXXXXX)"
trap 'rm -rf "$ISO_DIR"' EXIT
export HOME="$ISO_DIR"
export XDG_CONFIG_HOME="$ISO_DIR/.config"
export XDG_DATA_HOME="$ISO_DIR/.local/share"
export XDG_CACHE_HOME="$ISO_DIR/.cache"
export XDG_RUNTIME_DIR="$ISO_DIR/run"
export SNAP_USER_COMMON="$ISO_DIR/snap"
export SNAP_USER_DATA="$ISO_DIR/snap"
unset OPENROUTER_API_KEY GEMINI_API_KEY GOOGLE_API_KEY OPENAI_API_KEY GEMINI_BASE_URL GEMINI_API_URL || true

echo "=== 1. Checking core imports ==="
"$PYTHON" -c "import hal9000_inside; import hal9000_inside.assistant; import hal9000_inside.cli.main; import hal9000_inside.memory; import hal9000_inside.llm; import hal9000_inside.audio; import hal9000_inside.hardware; import hal9000_inside.mcp.server; print(f'hal9000-inside {hal9000_inside.__version__}: core imports OK')"

echo "=== 2. Running pytest discovery (isolated, offline, no secrets) ==="
"$PYTHON" -m pytest -ra --strict-markers "$@"
RC=$?
if [ "$RC" -eq 5 ]; then
    echo "ERROR: pytest collected zero tests!" >&2
    exit 1
fi
exit "$RC"
