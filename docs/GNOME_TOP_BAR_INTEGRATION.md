# HAL 9000 Inside — Native GNOME Top-Bar Integration

Permanent top-bar access and live telemetry for HAL 9000 on Ubuntu 26.04 Wayland (GNOME Shell 46–50), without requiring an open terminal or visible application window.

## Architecture & Security Boundaries

- **Single authoritative state owner:** HAL 9000 (`hal9000-inside run`) owns all runtime state, audio capture, inference, memory, and configuration. The GNOME Shell extension is a thin, non-blocking view/controller.
- **Telemetry-only Unix domain socket (`hal9000-panel.sock`):**
  - Bound at `$XDG_RUNTIME_DIR/hal9000/hal9000-panel.sock` (or `$XDG_RUNTIME_DIR/snap.hal9000-inside/hal9000/hal9000-panel.sock` for snap deployments) with `0600` permissions.
  - Transmits **only** `HANDSHAKE`, `SNAPSHOT` (status, health, desktop display preferences), `ACK`, `EVT_STATUS`, `EVT_HEALTH`, `EVT_AUDIO_METER`, and `EVT_PLAYBACK_AMPLITUDE`.
  - **Never** transmits raw microphone audio, credentials/API keys, `CMD_GET_CONFIG`, `CMD_INJECT_UTTERANCE`, `CMD_SEND_CHAT_MESSAGE`, `CMD_GET_CHAT_HISTORY`, chat text (`EVT_CHAT_CHUNK`, `EVT_CHAT_DONE`, `EVT_CHAT_MESSAGE`), conversation dialogue (`EVT_DIALOGUE`), private thoughts (`EVT_MIND`), or dreams (`EVT_DREAM`).
- **Non-blocking GJS IPC:** Uses asynchronous `Gio.SocketClient.connect_async`, `Gio.DataInputStream.read_line_async`, and `Gio.OutputStream.write_bytes_async` with bounded reconnect backoff (`1s → 2s → 4s → 5s`) and a `1.5s` stale-meter reset timer. All timers, cancellables, streams, and actors are torn down cleanly in `disable()`.

## Top-Bar Indicator & Interactions

- **Compact right-side pill (<160 logical px)** using original lightweight symbolic SVGs:
  - **HAL lens:** luminous red when enabled, dim grey when disabled or stopped.
  - **Speaker:** normal or crossed-out when muted.
  - **Microphone:** active or crossed-out when capture is disabled.
  - **Voice input meter:** miniature 5-bar dynamic VU meter driven solely by normalized, smoothed microphone RMS (fast attack, slower decay, 10–15 Hz). Resets automatically when capture stops or telemetry becomes stale.
  - **Sleep:** crescent moon, highlighted in amber when sleeping.
  - **Health:** green (`healthy`), amber (`degraded`), red (`failed`), or grey (`unknown`). Intentional local-only / offline remote operation is reported as `Local only` and does not trigger a failure state.
- **Left-click:** toggles the HAL 9000 desktop window (`hal9000-inside gui --toggle`). Closing the window leaves HAL and the top-bar indicator running.
- **Right-click:** opens the quick-control menu (**Silent Chat** CTA button, `Enabled`, `Speaker` [ON = unmuted, OFF = muted], `Microphone`, `Sleep`, `Local model` and `Remote model` health, expandable `Health details`, `Open Settings`, and `Quit HAL` / `Start HAL`).
- **Two-mode locking:** While **Silent Chat** is active, `Speaker`, `Microphone`, and `Sleep` are shown locked (speaker muted, microphone off, HAL awake) and an **Exit Silent Chat (Restore voice)** action is displayed. Exiting Silent Chat returns HAL to Vocal Mode (leaving the chat window grayed/read-only if still open).
- **Independent states:** `Enabled` is independent of `Sleep` and `Speaker`. Disabling HAL from the GNOME top-bar menu exits Silent Chat if active and stops audio capture and speech output without terminating the daemon.

## Installation, Update & Removal (Ubuntu Host)

> **Snap confinement note:** Because `hal9000-inside` is strictly confined (`confinement: strict`), the snap cannot directly write into `~/.local/share/gnome-shell/extensions/` or invoke host `gnome-extensions enable`. Install the GNOME extension on the host alongside the snap using either the packaged `.zip` artifact or the host helper script.

### Option A — Install from the packaged extension artifact

```bash
gnome-extensions install --force dist/hal9000@canonical.com-0.8.6.shell-extension.zip
gnome-extensions enable hal9000@canonical.com
```

### Option B — Install / Update / Remove via helper script

```bash
# Install from repository
./scripts/install-gnome-extension.sh install

# Update in place
./scripts/install-gnome-extension.sh update

# Check status
./scripts/install-gnome-extension.sh status

# Disable and remove
./scripts/install-gnome-extension.sh uninstall
```

On Wayland, GNOME Shell 46–50 loads newly installed user extensions automatically or on next session login if the shell hasn't scanned `~/.local/share/gnome-shell/extensions/` yet.

## Desktop Integration Settings

Open **Settings → Desktop Integration** (or right-click the top-bar indicator → **Open Settings**) to configure:

- Enable/disable top-bar integration
- Start HAL automatically at login (`~/.config/autostart/hal9000-inside.desktop`)
- Startup mode (`active`, `sleeping`, `disabled`, or `silent_chat`)
- Individual indicator visibility (lens, speaker, microphone, voice meter, sleep, health)
- Enable/disable voice meter telemetry, meter sensitivity (`0.25–4.0`), and refresh rate (`5–20 Hz`)

## Snap Permissions Verified

`snapcraft.yaml` declares `desktop`, `desktop-legacy`, `wayland`, `gsettings`, `audio-playback`, `audio-record`, `network`, `network-bind`, `home`, `personal-files`, and `opengl`. The host GNOME extension connects over the user-owned runtime socket `$XDG_RUNTIME_DIR/snap.hal9000-inside/hal9000/hal9000-panel.sock` without weakening snap confinement.
