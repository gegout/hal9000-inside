#!/usr/bin/env bash
# Package the HAL 9000 GNOME Shell extension as a standalone .shell-extension.zip
# artifact suitable for `gnome-extensions install`.

set -euo pipefail

UUID="hal9000@canonical.com"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
SRC_DIR="${REPO_ROOT}/gnome-extension/${UUID}"
DIST_DIR="${REPO_ROOT}/dist"

VERSION="$(python3 -c 'import pathlib, re; m = re.search(r"version\s*=\s*\"([^\"]+)\"", pathlib.Path("pyproject.toml").read_text()); print(m.group(1) if m else "0.8.1")')"
OUT_ZIP="${DIST_DIR}/${UUID}-${VERSION}.shell-extension.zip"

mkdir -p "${DIST_DIR}"
rm -f "${OUT_ZIP}"

python3 - "${SRC_DIR}" "${OUT_ZIP}" <<'PY'
import pathlib, sys, zipfile

src = pathlib.Path(sys.argv[1]).resolve()
out = pathlib.Path(sys.argv[2]).resolve()

required = ["metadata.json", "extension.js", "stylesheet.css"]
for req in required:
    if not (src / req).is_file():
        raise SystemExit(f"Missing required extension file: {src / req}")

with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for path in sorted(src.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            rel = path.relative_to(src)
            zf.write(path, arcname=str(rel))

print(f"Packaged GNOME extension artifact: {out} ({out.stat().st_size} bytes)")
PY
