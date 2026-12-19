#!/usr/bin/env bash
# Host installer / updater / remover for the HAL 9000 GNOME Shell extension.
# Must be run on the Ubuntu host session (strictly confined snaps cannot
# install or enable host GNOME Shell extensions directly).

set -euo pipefail

UUID="hal9000@canonical.com"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
SRC_DIR="${REPO_ROOT}/gnome-extension/${UUID}"
DEST_DIR="${HOME}/.local/share/gnome-shell/extensions/${UUID}"

if [[ -n "${SNAP:-}" ]]; then
    echo "ERROR: Cannot install host GNOME Shell extensions from inside snap confinement." >&2
    echo "Run this script from a normal Ubuntu host terminal instead." >&2
    exit 1
fi

usage() {
    cat <<EOF
Usage: $(basename "$0") [install | update | uninstall | status | --from-zip <zip>]

Commands:
  install            Install (or overwrite) ${UUID} from this repository and enable it
  update             Update an existing installation in place and re-enable it
  uninstall          Disable and remove ${UUID} from ~/.local/share/gnome-shell/extensions
  status             Print current GNOME Shell extension status
  --from-zip <path>  Install from a packaged .shell-extension.zip artifact
EOF
}

check_gnome_shell() {
    if ! command -v gnome-extensions >/dev/null 2>&1; then
        echo "WARNING: 'gnome-extensions' CLI not found; files will be copied but not enabled." >&2
        return 1
    fi
    return 0
}

do_install() {
    if [[ ! -f "${SRC_DIR}/metadata.json" || ! -f "${SRC_DIR}/extension.js" ]]; then
        echo "ERROR: Extension source not found at ${SRC_DIR}" >&2
        exit 1
    fi

    mkdir -p "${DEST_DIR}"
    rm -rf "${DEST_DIR:?}/"*
    cp -a "${SRC_DIR}/." "${DEST_DIR}/"
    echo "Installed ${UUID} to ${DEST_DIR}"

    # Ensure Wayland GNOME Dock matches com.canonical.hal9000.gui to the HAL 9000 icon
    local apps_dir="${HOME}/.local/share/applications"
    local icon_dir="${HOME}/.local/share/icons/hicolor/256x256/apps"
    mkdir -p "${apps_dir}" "${icon_dir}"
    if [[ -f "${REPO_ROOT}/hal9000_inside/gui/assets/hal9000.png" && ! -f "${icon_dir}/hal9000.png" ]]; then
        cp "${REPO_ROOT}/hal9000_inside/gui/assets/hal9000.png" "${icon_dir}/hal9000.png"
    fi
    cat > "${apps_dir}/com.canonical.hal9000.gui.desktop" <<DESKTOP
[Desktop Entry]
Type=Application
Version=1.0
Name=HAL 9000
Comment=HAL 9000 Inside — Dialogue, Mind, Dreams, and Settings
Exec=${HOME}/.local/bin/hal9000-inside gui
Icon=hal9000
Terminal=false
Categories=Utility;AudioVideo;
StartupWMClass=com.canonical.hal9000.gui
DESKTOP
    command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "${apps_dir}" 2>/dev/null || true

    if check_gnome_shell; then
        if gnome-extensions info "${UUID}" >/dev/null 2>&1; then
            gnome-extensions enable "${UUID}" || true
            gnome-extensions info "${UUID}" || true
        else
            echo "NOTE: On Wayland, GNOME Shell discovers newly added user extensions at session login."
            echo "      Log out and log back in once, then run: gnome-extensions enable ${UUID}"
        fi
    fi
}

do_install_zip() {
    local zip_path="$1"
    if [[ ! -f "${zip_path}" ]]; then
        echo "ERROR: Zip artifact not found: ${zip_path}" >&2
        exit 1
    fi
    if check_gnome_shell; then
        gnome-extensions install --force "${zip_path}"
        gnome-extensions enable "${UUID}" || true
        gnome-extensions info "${UUID}" || true
    else
        mkdir -p "${DEST_DIR}"
        python3 -m zipfile -e "${zip_path}" "${DEST_DIR}"
        echo "Extracted ${zip_path} to ${DEST_DIR}"
    fi
}

do_uninstall() {
    if check_gnome_shell; then
        gnome-extensions disable "${UUID}" >/dev/null 2>&1 || true
    fi
    if [[ -d "${DEST_DIR}" ]]; then
        rm -rf "${DEST_DIR}"
        echo "Removed ${DEST_DIR}"
    else
        echo "${UUID} is not installed at ${DEST_DIR}"
    fi
}

do_status() {
    if [[ -d "${DEST_DIR}" ]]; then
        echo "Installed at: ${DEST_DIR}"
    else
        echo "Not installed at: ${DEST_DIR}"
    fi
    if check_gnome_shell; then
        gnome-extensions info "${UUID}" || true
    fi
}

CMD="${1:-install}"
case "${CMD}" in
    install|update)
        do_install
        ;;
    uninstall|remove)
        do_uninstall
        ;;
    status)
        do_status
        ;;
    --from-zip)
        shift
        [[ $# -ge 1 ]] || { usage; exit 2; }
        do_install_zip "$1"
        ;;
    -h|--help)
        usage
        ;;
    *)
        usage >&2
        exit 2
        ;;
esac
