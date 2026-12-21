/* HAL 9000 Inside — Native Animated GNOME Shell Top-Bar Indicator
 *
 * Compatible with GNOME Shell 46–50 (Ubuntu 26.04 Wayland, GJS ESM).
 * Implements the 7-state visual specification using lightweight Cairo drawing:
 *   HAL lens | Activity area | Divider | Speaker | Microphone | Moon | Health
 *
 * Connects asynchronously to HAL 9000's telemetry-only Unix domain socket
 * (hal9000-panel.sock). Never accesses models, databases, Qdrant, raw audio,
 * credentials, conversation transcripts, or private memories.
 */

import Cairo from 'cairo';
import Clutter from 'gi://Clutter';
import Gio from 'gi://Gio';
import GLib from 'gi://GLib';
import GObject from 'gi://GObject';
import St from 'gi://St';

import {Extension} from 'resource:///org/gnome/shell/extensions/extension.js';
import * as Main from 'resource:///org/gnome/shell/ui/main.js';
import * as PanelMenu from 'resource:///org/gnome/shell/ui/panelMenu.js';
import * as PopupMenu from 'resource:///org/gnome/shell/ui/popupMenu.js';

const RECONNECT_DELAYS_MS = [1000, 2000, 4000, 5000];
const METER_STALE_TIMEOUT_MS = 1200;
const PLAYBACK_STALE_TIMEOUT_MS = 600;
const STATUS_POLL_INTERVAL_MS = 10000;

// Animation timing constants (30 FPS cap)
const ANIM_FRAME_MS = 33;
const CROSSFADE_MS = 150.0;
const LENS_TRANSITION_MS = 200.0;
const THINKING_CYCLE_MS = 900.0;
const RESEARCHING_CYCLE_MS = 1400.0;

// Reference silhouette weights
const LISTENING_BAR_WEIGHTS = [0.50, 0.78, 1.00, 0.76, 0.48];
const SPEAKING_BAR_WEIGHTS = [
    0.10, 0.14, 0.22, 0.34, 0.56, 0.78, 1.00,
    0.78, 0.56, 0.34, 0.22, 0.14, 0.10,
];

const TEXT_DECODER = new TextDecoder('utf-8');
const TEXT_ENCODER = new TextEncoder();

function resolveHalBinary() {
    const inPath = GLib.find_program_in_path('hal9000-inside');
    if (inPath)
        return inPath;

    const home = GLib.get_home_dir();
    const candidates = [
        GLib.build_filenamev([home, '.local', 'bin', 'hal9000-inside']),
        '/snap/bin/hal9000-inside',
        '/usr/local/bin/hal9000-inside',
        '/usr/bin/hal9000-inside',
    ];
    for (const candidate of candidates) {
        if (GLib.file_test(candidate, GLib.FileTest.IS_EXECUTABLE))
            return candidate;
    }
    return null;
}

function resolveSocketCandidates() {
    const runtimeDir = GLib.get_user_runtime_dir();
    const candidates = [];
    if (runtimeDir) {
        candidates.push(GLib.build_filenamev([runtimeDir, 'hal9000', 'hal9000-panel.sock']));
        candidates.push(GLib.build_filenamev([runtimeDir, 'snap.hal9000-inside', 'hal9000', 'hal9000-panel.sock']));
        candidates.push(GLib.build_filenamev([runtimeDir, 'hal9000', 'hal9000.sock']));
        candidates.push(GLib.build_filenamev([runtimeDir, 'snap.hal9000-inside', 'hal9000', 'hal9000.sock']));
    }
    const home = GLib.get_home_dir();
    candidates.push(GLib.build_filenamev([home, '.local', 'share', 'hal9000-inside', 'hal9000-panel.sock']));
    candidates.push(GLib.build_filenamev([home, '.local', 'share', 'hal9000-inside', 'hal9000.sock']));
    return candidates;
}

function spawnDetached(argv) {
    try {
        Gio.Subprocess.new(argv, Gio.SubprocessFlags.NONE);
        return true;
    } catch (e) {
        console.error(`[hal9000] Failed to spawn ${argv.join(' ')}: ${e.message}`);
        return false;
    }
}

function healthStatusToDotClass(status) {
    switch (status) {
    case 'healthy':
        return 'hal-dot-green';
    case 'degraded':
    case 'offline_intentional':
        return 'hal-dot-amber';
    case 'failed':
        return 'hal-dot-red';
    default:
        return 'hal-dot-grey';
    }
}

function healthStatusToPanelClass(status, disabled) {
    if (disabled)
        return 'hal-health-unknown';
    switch (status) {
    case 'healthy':
        return 'hal-health-healthy';
    case 'degraded':
    case 'offline_intentional':
        return 'hal-health-degraded';
    case 'failed':
        return 'hal-health-failed';
    default:
        return 'hal-health-unknown';
    }
}

function healthStatusToShortLabel(status, isRemote = false) {
    switch (status) {
    case 'healthy':
        return isRemote ? 'Online' : 'Ready';
    case 'offline_intentional':
        return 'Local only';
    case 'degraded':
        return 'Degraded';
    case 'failed':
        return 'Failed';
    default:
        return 'Unknown';
    }
}

function clamp01(v) {
    return Math.max(0.0, Math.min(1.0, Number(v) || 0.0));
}

/**
 * Deterministic 7-state resolver (mirrors hal9000_inside.indicator_state):
 * DISABLED -> SLEEPING -> SPEAKING -> LISTENING (active user speech)
 * -> RESEARCHING -> THINKING -> LISTENING (armed) -> IDLE
 */
function resolveIndicatorState(st) {
    if (!st.connected || !st.enabled)
        return 'disabled';
    if (st.is_sleeping)
        return 'sleeping';
    if (st.silent_chat_active) {
        if (st.is_researching)
            return 'researching';
        if (st.is_thinking)
            return 'thinking';
        return 'silent_chat';
    }
    if (st.is_speaking)
        return 'speaking';
    if (st.user_speech_active && st.mic_capturing)
        return 'listening';
    if (st.is_researching)
        return 'researching';
    if (st.is_thinking)
        return 'thinking';
    if (st.mic_capturing)
        return 'listening';
    return 'idle';
}

function stateDisplayLabel(resolved, st) {
    if (!st.connected)
        return 'Stopped';
    if (st.silent_chat_active && resolved !== 'disabled' && resolved !== 'sleeping')
        return 'Silent chat active';
    switch (resolved) {
    case 'disabled':
        return 'Disabled';
    case 'sleeping':
        return 'Sleeping';
    case 'speaking':
        return 'Speaking';
    case 'researching':
        return 'Researching';
    case 'thinking':
        return 'Thinking';
    case 'silent_chat':
        return 'Silent chat active';
    case 'listening':
        return st.user_speech_active ? 'Listening (speech)' : 'Listening';
    default:
        return 'Idle';
    }
}

function stateStatusDotClass(resolved, connected) {
    if (!connected || resolved === 'disabled' || resolved === 'silent_chat')
        return 'hal-dot-grey';
    if (resolved === 'sleeping' || resolved === 'thinking')
        return 'hal-dot-amber';
    return 'hal-dot-green';
}

/**
 * Asynchronous non-blocking Unix domain socket NDJSON IPC client.
 */
class HalIpcClient {
    constructor(callbacks) {
        this._callbacks = callbacks;
        this._destroyed = false;
        this._connected = false;
        this._reconnectAttempt = 0;
        this._reconnectTimerId = 0;
        this._pollTimerId = 0;
        this._cancellable = null;
        this._connection = null;
        this._dataInput = null;
        this._outputStream = null;
        this._msgSeq = 0;
    }

    get connected() {
        return this._connected;
    }

    start() {
        if (!this._destroyed)
            this._connect();
    }

    destroy() {
        this._destroyed = true;
        this._clearTimers();
        this._closeConnection(false);
    }

    sendCommand(type, payload = {}) {
        if (!this._connected || !this._outputStream || this._destroyed)
            return false;

        this._msgSeq += 1;
        const msg = {
            v: '1.0',
            type,
            id: `gnome_${Date.now()}_${this._msgSeq}`,
            seq: this._msgSeq,
            ts: Date.now() / 1000.0,
            payload,
        };

        try {
            const bytes = new GLib.Bytes(TEXT_ENCODER.encode(`${JSON.stringify(msg)}\n`));
            this._outputStream.write_bytes_async(
                bytes,
                GLib.PRIORITY_DEFAULT,
                this._cancellable,
                (stream, res) => {
                    try {
                        stream.write_bytes_finish(res);
                    } catch (e) {
                        if (!this._destroyed && !e.matches(Gio.IOErrorEnum, Gio.IOErrorEnum.CANCELLED))
                            this._handleDisconnect();
                    }
                }
            );
            return true;
        } catch (_e) {
            if (!this._destroyed)
                this._handleDisconnect();
            return false;
        }
    }

    _clearTimers() {
        if (this._reconnectTimerId) {
            GLib.source_remove(this._reconnectTimerId);
            this._reconnectTimerId = 0;
        }
        if (this._pollTimerId) {
            GLib.source_remove(this._pollTimerId);
            this._pollTimerId = 0;
        }
    }

    _closeConnection(notify = true) {
        const wasConnected = this._connected;
        this._connected = false;

        if (this._cancellable) {
            this._cancellable.cancel();
            this._cancellable = null;
        }
        if (this._dataInput) {
            try {
                this._dataInput.close(null);
            } catch (_e) {}
            this._dataInput = null;
        }
        this._outputStream = null;
        if (this._connection) {
            try {
                this._connection.close(null);
            } catch (_e) {}
            this._connection = null;
        }

        if (notify && wasConnected && !this._destroyed)
            this._callbacks.onDisconnect?.();
    }

    _findActiveSocketPath() {
        for (const path of resolveSocketCandidates()) {
            if (GLib.file_test(path, GLib.FileTest.EXISTS))
                return path;
        }
        return null;
    }

    _connect() {
        if (this._destroyed || this._connected)
            return;

        const socketPath = this._findActiveSocketPath();
        if (!socketPath) {
            this._scheduleReconnect();
            return;
        }

        this._cancellable = new Gio.Cancellable();
        const client = new Gio.SocketClient();
        const address = Gio.UnixSocketAddress.new(socketPath);

        client.connect_async(address, this._cancellable, (src, res) => {
            if (this._destroyed)
                return;
            try {
                const conn = src.connect_finish(res);
                this._connection = conn;
                this._dataInput = new Gio.DataInputStream({
                    base_stream: conn.get_input_stream(),
                });
                this._outputStream = conn.get_output_stream();
                this._connected = true;
                this._reconnectAttempt = 0;
                this._callbacks.onConnect?.();
                this._startStatusPoll();
                this._readNextLine();
            } catch (e) {
                if (!this._destroyed && !e.matches(Gio.IOErrorEnum, Gio.IOErrorEnum.CANCELLED)) {
                    this._closeConnection(false);
                    this._scheduleReconnect();
                }
            }
        });
    }

    _startStatusPoll() {
        if (this._pollTimerId) {
            GLib.source_remove(this._pollTimerId);
            this._pollTimerId = 0;
        }
        this._pollTimerId = GLib.timeout_add(GLib.PRIORITY_DEFAULT, STATUS_POLL_INTERVAL_MS, () => {
            if (this._destroyed || !this._connected) {
                this._pollTimerId = 0;
                return GLib.SOURCE_REMOVE;
            }
            this.sendCommand('CMD_GET_SNAPSHOT', {});
            return GLib.SOURCE_CONTINUE;
        });
    }

    _readNextLine() {
        if (this._destroyed || !this._dataInput || !this._connected)
            return;

        this._dataInput.read_line_async(
            GLib.PRIORITY_DEFAULT,
            this._cancellable,
            (stream, res) => {
                if (this._destroyed)
                    return;
                try {
                    const [bytes] = stream.read_line_finish(res);
                    if (bytes === null) {
                        this._handleDisconnect();
                        return;
                    }
                    const line = TEXT_DECODER.decode(bytes).trim();
                    if (line.length > 0)
                        this._handleLine(line);
                    this._readNextLine();
                } catch (e) {
                    if (!this._destroyed && !e.matches(Gio.IOErrorEnum, Gio.IOErrorEnum.CANCELLED))
                        this._handleDisconnect();
                }
            }
        );
    }

    _handleLine(line) {
        try {
            const msg = JSON.parse(line);
            if (msg && typeof msg === 'object')
                this._callbacks.onMessage?.(msg);
        } catch (_e) {}
    }

    _handleDisconnect() {
        if (this._pollTimerId) {
            GLib.source_remove(this._pollTimerId);
            this._pollTimerId = 0;
        }
        this._closeConnection(true);
        this._scheduleReconnect();
    }

    _scheduleReconnect() {
        if (this._destroyed || this._reconnectTimerId)
            return;
        const idx = Math.min(this._reconnectAttempt, RECONNECT_DELAYS_MS.length - 1);
        const delayMs = RECONNECT_DELAYS_MS[idx];
        this._reconnectAttempt += 1;

        this._reconnectTimerId = GLib.timeout_add(GLib.PRIORITY_DEFAULT, delayMs, () => {
            this._reconnectTimerId = 0;
            this._connect();
            return GLib.SOURCE_REMOVE;
        });
    }
}

const Hal9000Indicator = GObject.registerClass(
class Hal9000Indicator extends PanelMenu.Button {
    _init(extensionPath) {
        super._init(0.0, 'HAL 9000', false);
        this._destroyed = false;
        this._extensionPath = extensionPath;
        this._iconsDir = GLib.build_filenamev([extensionPath, 'icons']);
        this._iconCache = new Map();
        this._syncingSwitches = false;
        this._meterStaleTimerId = 0;
        this._playbackStaleTimerId = 0;
        this._animTimerId = 0;
        this._doctorRunning = false;
        this._lastDoctorTs = 0;

        // Accessibility / reduced-motion preference
        this._interfaceSettings = null;
        this._animationsEnabled = true;
        this._animSettingSigId = 0;
        try {
            this._interfaceSettings = new Gio.Settings({schema_id: 'org.gnome.desktop.interface'});
            this._animationsEnabled = this._interfaceSettings.get_boolean('enable-animations');
            this._animSettingSigId = this._interfaceSettings.connect('changed::enable-animations', () => {
                if (this._destroyed)
                    return;
                this._animationsEnabled = this._interfaceSettings.get_boolean('enable-animations');
                this._updateAnimationTimer();
                this._queueCanvasRedraw();
            });
        } catch (_e) {}

        // Authoritative HAL state
        this._state = {
            connected: false,
            enabled: false,
            is_muted: false,
            mic_enabled: false,
            mic_capturing: false,
            is_sleeping: false,
            is_speaking: false,
            is_thinking: false,
            is_researching: false,
            silent_chat_active: false,
            chat_streaming: false,
            user_speech_active: false,
            turn_id: 0,
            task_revision: 0,
            health: {
                overall: 'unknown',
                summary: 'HAL 9000 is not running',
                subsystems: {},
            },
            desktop: {
                top_bar_enabled: true,
                show_lens: true,
                show_speaker: true,
                show_microphone: true,
                show_meter: true,
                show_sleep: true,
                show_health: true,
                meter_enabled: true,
            },
        };

        // Visual animation & transition state
        this._resolvedState = 'disabled';
        this._prevState = 'disabled';
        this._crossfadeStartMs = 0;
        this._crossfadeAlpha = 1.0;

        this._lensBrightness = 0.0;       // 0 = grey/disabled, 0.25 = sleeping, 1.0 = steady red, >1.0 = speaking glow
        this._lensTargetBrightness = 0.0;
        this._lensStartBrightness = 0.0;
        this._lensTransitionStartMs = 0;
        this._lensDesaturated = true;

        this._micLevel = 0.0;             // Smoothed microphone envelope [0, 1]
        this._micDisplayLevel = 0.0;
        this._playbackLevel = 0.0;        // Smoothed TTS playback envelope [0, 1]
        this._playbackDisplayLevel = 0.0;
        this._lastFrameMs = GLib.get_monotonic_time() / 1000.0;

        this.accessible_name = 'HAL 9000: Stopped';
        this.add_style_class_name('hal-panel-button');
        this._buildPanelWidget();
        this._buildMenu();

        this._ipc = new HalIpcClient({
            onConnect: () => this._onIpcConnect(),
            onDisconnect: () => this._onIpcDisconnect(),
            onMessage: msg => this._onIpcMessage(msg),
        });
        this.connect('destroy', () => this._cleanup());
        this._renderAll();
        this._ipc.start();
    }

    _getIcon(filename) {
        if (!this._iconCache.has(filename)) {
            const path = GLib.build_filenamev([this._iconsDir, filename]);
            this._iconCache.set(filename, Gio.icon_new_for_string(path));
        }
        return this._iconCache.get(filename);
    }

    _buildPanelWidget() {
        // Native transparent GNOME panel layout — NO permanent capsule
        this._bar = new St.BoxLayout({
            style_class: 'hal-panel-bar',
            y_align: Clutter.ActorAlign.CENTER,
        });

        // 1. Photorealistic miniature HAL 9000 lens (20x20 Cairo canvas)
        this._lensCanvas = new St.DrawingArea({
            style_class: 'hal-lens-canvas',
            width: 20,
            height: 20,
            y_align: Clutter.ActorAlign.CENTER,
        });
        this._lensCanvas.connect('repaint', area => this._drawLens(area));

        // 2. Fixed-width Activity Area (44x20 Cairo canvas — zero icon displacement)
        this._activityCanvas = new St.DrawingArea({
            style_class: 'hal-activity-canvas',
            width: 44,
            height: 20,
            y_align: Clutter.ActorAlign.CENTER,
        });
        this._activityCanvas.connect('repaint', area => this._drawActivity(area));

        // 3. Thin vertical divider (1px x 14px)
        this._divider = new St.Widget({
            style_class: 'hal-divider',
            y_align: Clutter.ActorAlign.CENTER,
        });

        // 4. Independent status icons: Speaker | Microphone | Moon | Health dot
        this._speakerIcon = new St.Icon({
            gicon: this._getIcon('hal-speaker-muted-symbolic.svg'),
            style_class: 'hal-status-icon hal-status-icon-disabled',
            y_align: Clutter.ActorAlign.CENTER,
        });

        this._micIcon = new St.Icon({
            gicon: this._getIcon('hal-mic-off-symbolic.svg'),
            style_class: 'hal-status-icon hal-status-icon-disabled',
            y_align: Clutter.ActorAlign.CENTER,
        });

        this._moonIcon = new St.Icon({
            gicon: this._getIcon('hal-sleep-symbolic.svg'),
            style_class: 'hal-status-icon hal-moon-awake',
            y_align: Clutter.ActorAlign.CENTER,
        });

        this._healthDot = new St.Widget({
            style_class: 'hal-health-dot hal-health-unknown',
            y_align: Clutter.ActorAlign.CENTER,
        });

        this._bar.add_child(this._lensCanvas);
        this._bar.add_child(this._activityCanvas);
        this._bar.add_child(this._divider);
        this._bar.add_child(this._speakerIcon);
        this._bar.add_child(this._micIcon);
        this._bar.add_child(this._moonIcon);
        this._bar.add_child(this._healthDot);

        this.add_child(this._bar);
    }

    // -------------------------------------------------------------------------
    // Cairo Rendering: Photorealistic HAL 9000 Lens
    // -------------------------------------------------------------------------

    _drawLens(area) {
        if (this._destroyed)
            return;
        const cr = area.get_context();
        const [w, h] = area.get_surface_size();
        const cx = w / 2.0;
        const cy = h / 2.0;
        const r = Math.min(w, h) / 2.0 - 0.5;

        // 1. Metallic outer bezel ring
        const bezelGrad = new Cairo.LinearGradient(cx - r, cy - r, cx + r, cy + r);
        bezelGrad.addColorStopRGB(0.0, 0.42, 0.45, 0.49);
        bezelGrad.addColorStopRGB(0.35, 0.22, 0.24, 0.27);
        bezelGrad.addColorStopRGB(0.70, 0.12, 0.13, 0.15);
        bezelGrad.addColorStopRGB(1.0, 0.36, 0.39, 0.43);
        cr.arc(cx, cy, r, 0, Math.PI * 2);
        cr.setSource(bezelGrad);
        cr.fill();

        // Thin bright metallic rim highlight
        cr.arc(cx, cy, r - 0.6, 0, Math.PI * 2);
        cr.setSourceRGBA(0.68, 0.72, 0.77, 0.35);
        cr.setLineWidth(0.7);
        cr.stroke();

        // 2. Recessed dark optical housing
        const innerR = r * 0.78;
        cr.arc(cx, cy, innerR, 0, Math.PI * 2);
        cr.setSourceRGB(0.04, 0.04, 0.05);
        cr.fill();

        // 3. Lens glass core (desaturated grey when disabled, red modulated by brightness otherwise)
        const glassR = r * 0.72;
        if (this._lensDesaturated || this._lensBrightness <= 0.02) {
            const greyGrad = new Cairo.RadialGradient(
                cx - glassR * 0.22, cy - glassR * 0.25, glassR * 0.05,
                cx, cy, glassR
            );
            greyGrad.addColorStopRGB(0.0, 0.58, 0.60, 0.63);
            greyGrad.addColorStopRGB(0.45, 0.32, 0.34, 0.37);
            greyGrad.addColorStopRGB(1.0, 0.12, 0.13, 0.15);
            cr.arc(cx, cy, glassR, 0, Math.PI * 2);
            cr.setSource(greyGrad);
            cr.fill();
        } else {
            // Speaking dynamically boosts lens brightness with actual playback amplitude
            const speakingBoost = this._resolvedState === 'speaking'
                ? 0.45 * this._playbackDisplayLevel
                : 0.0;
            const b = Math.max(0.20, Math.min(1.5, this._lensBrightness + speakingBoost));

            const redGrad = new Cairo.RadialGradient(cx, cy, glassR * 0.04, cx, cy, glassR);
            // Hot core -> vibrant crimson -> deep dark red edge
            const coreG = Math.min(1.0, Math.max(0.08, (b - 0.55) * 0.95));
            const coreB = Math.min(1.0, Math.max(0.04, (b - 0.80) * 0.75));
            redGrad.addColorStopRGB(0.0, Math.min(1.0, 0.95 * b + 0.15), coreG, coreB);
            redGrad.addColorStopRGB(0.28, Math.min(1.0, 0.92 * b), Math.min(0.22, 0.09 * b), 0.02);
            redGrad.addColorStopRGB(0.62, Math.min(0.85, 0.48 * b), 0.015, 0.015);
            redGrad.addColorStopRGB(1.0, Math.min(0.25, 0.12 * b), 0.01, 0.01);
            cr.arc(cx, cy, glassR, 0, Math.PI * 2);
            cr.setSource(redGrad);
            cr.fill();

            // Subtle pinpoint specular center when awake
            if (b > 0.4) {
                const pinGrad = new Cairo.RadialGradient(cx, cy, 0, cx, cy, glassR * 0.34);
                pinGrad.addColorStopRGBA(0.0, 1.0, 0.92, 0.78, Math.min(0.95, 0.65 * b));
                pinGrad.addColorStopRGBA(0.5, 1.0, 0.25, 0.10, Math.min(0.6, 0.35 * b));
                pinGrad.addColorStopRGBA(1.0, 1.0, 0.0, 0.0, 0.0);
                cr.arc(cx, cy, glassR * 0.34, 0, Math.PI * 2);
                cr.setSource(pinGrad);
                cr.fill();
            }
        }

        // 4. Curved glass specular reflection in upper-left quadrant
        cr.save();
        cr.arc(cx, cy, glassR * 0.86, Math.PI * 1.08, Math.PI * 1.62);
        cr.setSourceRGBA(1.0, 1.0, 1.0, this._lensDesaturated ? 0.22 : 0.28);
        cr.setLineWidth(Math.max(1.0, w * 0.055));
        cr.setLineCap(Cairo.LineCap.ROUND);
        cr.stroke();
        cr.restore();

        cr.$dispose();
    }

    // -------------------------------------------------------------------------
    // Cairo Rendering: Fixed-Width 7-State Activity Area (with 150ms crossfade)
    // -------------------------------------------------------------------------

    _drawActivity(area) {
        if (this._destroyed)
            return;
        const cr = area.get_context();
        const [w, h] = area.get_surface_size();
        const nowMs = GLib.get_monotonic_time() / 1000.0;

        const alpha = this._crossfadeAlpha;
        if (alpha < 0.99 && this._prevState !== this._resolvedState) {
            this._drawStateGraphic(cr, w, h, this._prevState, 1.0 - alpha, nowMs);
            this._drawStateGraphic(cr, w, h, this._resolvedState, alpha, nowMs);
        } else {
            this._drawStateGraphic(cr, w, h, this._resolvedState, 1.0, nowMs);
        }

        cr.$dispose();
    }

    _drawStateGraphic(cr, w, h, stateName, opacity, nowMs) {
        if (opacity <= 0.01)
            return;
        switch (stateName) {
        case 'idle':
            this._drawIdleDots(cr, w, h, opacity);
            break;
        case 'listening':
            this._drawListeningBars(cr, w, h, opacity, nowMs);
            break;
        case 'thinking':
            this._drawThinkingDots(cr, w, h, opacity, nowMs);
            break;
        case 'speaking':
            this._drawSpeakingWaveform(cr, w, h, opacity, nowMs);
            break;
        case 'researching':
            this._drawResearchingDots(cr, w, h, opacity, nowMs);
            break;
        case 'silent_chat':
            this._drawSilentChatIcon(cr, w, h, opacity, nowMs);
            break;
        case 'sleeping':
        case 'disabled':
        default:
            // Empty activity area per visual spec
            break;
        }
    }

    _drawIdleDots(cr, w, h, opacity) {
        // Three small stationary grey dots, zero animation
        const cy = h / 2.0;
        const r = Math.max(1.5, h * 0.085);
        const spacing = w * 0.22;
        const cx = w / 2.0;
        cr.setSourceRGBA(0.58, 0.60, 0.64, 0.72 * opacity);
        for (let i = -1; i <= 1; i++) {
            cr.arc(cx + i * spacing, cy, r, 0, Math.PI * 2);
            cr.fill();
        }
    }

    _drawListeningBars(cr, w, h, opacity, nowMs) {
        // Five white vertical bars with rounded ends driven by actual microphone amplitude
        const count = LISTENING_BAR_WEIGHTS.length;
        const barW = Math.max(2.2, w * 0.062);
        const step = w * 0.145;
        const startX = (w - (count - 1) * step) / 2.0;
        const baseY = h * 0.80;
        const minH = Math.max(2.8, h * 0.16);
        const maxH = h * 0.62;
        const level = this._micDisplayLevel;

        cr.setLineWidth(barW);
        cr.setLineCap(Cairo.LineCap.ROUND);
        cr.setSourceRGBA(1.0, 1.0, 1.0, 0.96 * opacity);

        for (let i = 0; i < count; i++) {
            const x = startX + i * step;
            let barH = minH;
            if (level > 0.01) {
                const wave = this._animationsEnabled
                    ? (0.86 + 0.14 * Math.sin(nowMs * 0.018 + i * 1.3))
                    : 1.0;
                barH = minH + (maxH - minH) * level * LISTENING_BAR_WEIGHTS[i] * wave;
            }
            cr.moveTo(x, baseY);
            cr.lineTo(x, baseY - barH);
            cr.stroke();
        }
    }

    _drawThinkingDots(cr, w, h, opacity, nowMs) {
        // Three amber dots (#FFBF47) pulsing sequentially left-to-right (~900 ms cycle) with soft glow
        const cy = h / 2.0;
        const cx = w / 2.0;
        const spacing = w * 0.26;
        const phase = this._animationsEnabled
            ? ((nowMs % THINKING_CYCLE_MS) / THINKING_CYCLE_MS) * 3.0
            : 1.0; // Static center highlight in reduced-motion mode

        for (let i = 0; i < 3; i++) {
            const x = cx + (i - 1) * spacing;
            // Circular distance to travelling pulse peak
            let d = Math.abs(phase - i);
            d = Math.min(d, 3.0 - d);
            const intensity = Math.max(0.0, Math.cos(Math.min(1.0, d / 1.15) * (Math.PI / 2.0)));
            const boost = intensity * intensity;

            const dotR = (h * 0.125) + (h * 0.045) * boost;

            // Soft amber glow around brightest dot
            if (boost > 0.12) {
                const glowR = dotR * 2.5;
                const glow = new Cairo.RadialGradient(x, cy, dotR * 0.3, x, cy, glowR);
                glow.addColorStopRGBA(0.0, 1.0, 0.75, 0.28, 0.55 * boost * opacity);
                glow.addColorStopRGBA(1.0, 1.0, 0.75, 0.28, 0.0);
                cr.arc(x, cy, glowR, 0, Math.PI * 2);
                cr.setSource(glow);
                cr.fill();
            }

            // Dot fill (#FFBF47 = 1.0, 0.749, 0.278)
            const a = (0.38 + 0.62 * boost) * opacity;
            cr.setSourceRGBA(1.0, 0.749 + 0.15 * boost, 0.278 + 0.28 * boost, a);
            cr.arc(x, cy, dotR, 0, Math.PI * 2);
            cr.fill();
        }
    }

    _drawSpeakingWaveform(cr, w, h, opacity, nowMs) {
        // Centred symmetrical red waveform (#FF3030), 13 rounded bars driven by actual playback amplitude
        const count = SPEAKING_BAR_WEIGHTS.length;
        const cy = h / 2.0;
        const barW = Math.max(1.5, w * 0.040);
        const step = (w - 4.0) / (count - 1);
        const startX = 2.0;
        const maxHalfH = h * 0.40;
        const minHalfH = Math.max(0.8, h * 0.04);
        const level = Math.max(0.12, this._playbackDisplayLevel);

        cr.setLineCap(Cairo.LineCap.ROUND);

        // Soft ambient crimson glow behind waveform center
        const glow = new Cairo.RadialGradient(w / 2.0, cy, 1.0, w / 2.0, cy, w * 0.46);
        glow.addColorStopRGBA(0.0, 1.0, 0.19, 0.19, 0.32 * level * opacity);
        glow.addColorStopRGBA(1.0, 1.0, 0.19, 0.19, 0.0);
        cr.setSource(glow);
        cr.rectangle(0, 0, w, h);
        cr.fill();

        cr.setLineWidth(barW);
        for (let i = 0; i < count; i++) {
            const x = startX + i * step;
            const symIdx = Math.abs(i - 6);
            const dyn = this._animationsEnabled
                ? (0.78 + 0.22 * Math.sin(nowMs * 0.024 - symIdx * 0.85))
                : 1.0;
            const halfH = minHalfH + (maxHalfH - minHalfH) * SPEAKING_BAR_WEIGHTS[i] * level * dyn;

            // #FF3030 = (1.0, 0.188, 0.188)
            const a = (0.72 + 0.28 * SPEAKING_BAR_WEIGHTS[i]) * opacity;
            cr.setSourceRGBA(1.0, 0.188, 0.188, a);
            cr.moveTo(x, cy - halfH);
            cr.lineTo(x, cy + halfH);
            cr.stroke();
        }
    }

    _drawResearchingDots(cr, w, h, opacity, nowMs) {
        // Three blue dots (#39BFFF) with soft travelling luminous trail left-to-right (~1.4s cycle)
        const cy = h / 2.0;
        const cx = w / 2.0;
        const spacing = w * 0.26;
        const phase = this._animationsEnabled
            ? ((nowMs % RESEARCHING_CYCLE_MS) / RESEARCHING_CYCLE_MS)
            : 0.0; // Static left dot highlight in reduced-motion mode

        const headX = (cx - spacing) + phase * (spacing * 2.2);

        // Soft travelling luminous trail behind the active blue pulse
        const trailGrad = new Cairo.LinearGradient(headX - spacing * 1.4, cy, headX + spacing * 0.35, cy);
        trailGrad.addColorStopRGBA(0.0, 0.224, 0.749, 1.0, 0.0);
        trailGrad.addColorStopRGBA(0.65, 0.224, 0.749, 1.0, 0.26 * opacity);
        trailGrad.addColorStopRGBA(1.0, 0.224, 0.749, 1.0, 0.0);
        cr.setSource(trailGrad);
        cr.rectangle(0, cy - h * 0.22, w, h * 0.44);
        cr.fill();

        const pulsePos = phase * 3.0;
        for (let i = 0; i < 3; i++) {
            const x = cx + (i - 1) * spacing;
            // Asymmetric trail: bright at head, soft decay behind
            let dist = pulsePos - i;
            if (dist < -0.5)
                dist += 3.0;
            const intensity = (dist >= -0.4 && dist <= 1.4)
                ? Math.max(0.0, 1.0 - Math.abs(dist) / 1.4)
                : 0.0;
            const boost = intensity * intensity;

            const dotR = (h * 0.115) + (h * 0.055) * boost;

            if (boost > 0.10) {
                const glowR = dotR * 2.6;
                const glow = new Cairo.RadialGradient(x, cy, dotR * 0.25, x, cy, glowR);
                glow.addColorStopRGBA(0.0, 0.224, 0.749, 1.0, 0.65 * boost * opacity);
                glow.addColorStopRGBA(1.0, 0.224, 0.749, 1.0, 0.0);
                cr.arc(x, cy, glowR, 0, Math.PI * 2);
                cr.setSource(glow);
                cr.fill();
            }

            // #39BFFF = (0.224, 0.749, 1.0)
            const a = (0.35 + 0.65 * boost) * opacity;
            cr.setSourceRGBA(0.224 + 0.45 * boost, 0.749 + 0.20 * boost, 1.0, a);
            cr.arc(x, cy, dotR, 0, Math.PI * 2);
            cr.fill();
        }
    }

    // -------------------------------------------------------------------------
    // Animation Loop (30 FPS max, stops automatically when settled/static)
    // -------------------------------------------------------------------------

    _drawSilentChatIcon(cr, w, h, opacity, nowMs) {
        // White symbolic speech-bubble icon (with subtle streaming dot animation when generating)
        const cx = w / 2.0;
        const cy = h / 2.0 - 0.5;
        const bw = 13.5;
        const bh = 9.5;
        const x0 = cx - bw / 2.0;
        const y0 = cy - bh / 2.0;
        const rad = 2.4;

        cr.save();
        cr.setSourceRGBA(1.0, 1.0, 1.0, 0.94 * opacity);
        cr.setLineWidth(1.4);
        cr.newSubPath();
        cr.arc(x0 + bw - rad, y0 + rad, rad, -Math.PI / 2, 0);
        cr.arc(x0 + bw - rad, y0 + bh - rad, rad, 0, Math.PI / 2);
        cr.lineTo(x0 + 5.2, y0 + bh);
        cr.lineTo(x0 + 2.6, y0 + bh + 2.6);
        cr.lineTo(x0 + 2.6, y0 + bh);
        cr.arc(x0 + rad, y0 + bh - rad, rad, Math.PI / 2, Math.PI);
        cr.arc(x0 + rad, y0 + rad, rad, Math.PI, Math.PI * 1.5);
        cr.closePath();
        cr.stroke();

        // Subtle streaming dots inside bubble when chat is actively streaming text
        if (this._state.chat_streaming) {
            const phase = this._animationsEnabled ? ((nowMs % 900.0) / 900.0) * 3.0 : 1.0;
            for (let i = 0; i < 3; i++) {
                const dx = cx + (i - 1) * 3.2;
                let d = Math.abs(phase - i);
                d = Math.min(d, 3.0 - d);
                const a = (0.35 + 0.65 * Math.max(0.0, 1.0 - d)) * opacity;
                cr.setSourceRGBA(1.0, 1.0, 1.0, a);
                cr.arc(dx, cy, 1.05, 0, Math.PI * 2);
                cr.fill();
            }
        }
        cr.restore();
    }

    _needsAnimationTick() {
        if (this._destroyed)
            return false;
        if (this._crossfadeAlpha < 0.99)
            return true;
        if (Math.abs(this._lensBrightness - this._lensTargetBrightness) > 0.01)
            return true;
        if (!this._animationsEnabled)
            return false;
        if (this._resolvedState === 'thinking' || this._resolvedState === 'researching' || this._resolvedState === 'speaking')
            return true;
        if (this._resolvedState === 'silent_chat' && this._state.chat_streaming)
            return true;
        if (this._resolvedState === 'listening' && (this._micLevel > 0.005 || this._micDisplayLevel > 0.005))
            return true;
        return false;
    }

    _updateAnimationTimer() {
        if (this._needsAnimationTick()) {
            if (!this._animTimerId) {
                this._lastFrameMs = GLib.get_monotonic_time() / 1000.0;
                this._animTimerId = GLib.timeout_add(GLib.PRIORITY_DEFAULT, ANIM_FRAME_MS, () => {
                    if (this._destroyed) {
                        this._animTimerId = 0;
                        return GLib.SOURCE_REMOVE;
                    }
                    this._stepAnimation();
                    if (!this._needsAnimationTick()) {
                        this._animTimerId = 0;
                        return GLib.SOURCE_REMOVE;
                    }
                    return GLib.SOURCE_CONTINUE;
                });
            }
        } else if (this._animTimerId) {
            GLib.source_remove(this._animTimerId);
            this._animTimerId = 0;
        }
    }

    _stepAnimation() {
        const nowMs = GLib.get_monotonic_time() / 1000.0;
        const dtMs = Math.max(1.0, Math.min(100.0, nowMs - this._lastFrameMs));
        this._lastFrameMs = nowMs;

        let redrawLens = false;
        let redrawActivity = false;

        // 1. Crossfade (150 ms)
        if (this._crossfadeAlpha < 1.0) {
            this._crossfadeAlpha = this._animationsEnabled
                ? Math.min(1.0, (nowMs - this._crossfadeStartMs) / CROSSFADE_MS)
                : 1.0;
            redrawActivity = true;
        }

        // 2. Lens brightness transition (200 ms)
        if (Math.abs(this._lensBrightness - this._lensTargetBrightness) > 0.005) {
            if (!this._animationsEnabled) {
                this._lensBrightness = this._lensTargetBrightness;
            } else {
                const t = Math.min(1.0, (nowMs - this._lensTransitionStartMs) / LENS_TRANSITION_MS);
                this._lensBrightness = this._lensStartBrightness +
                    (this._lensTargetBrightness - this._lensStartBrightness) * t;
            }
            redrawLens = true;
        }

        // 3. Smooth mic envelope (40 ms attack / 180 ms release)
        const micTau = this._micLevel >= this._micDisplayLevel ? 40.0 : 180.0;
        const micAlpha = 1.0 - Math.exp(-dtMs / micTau);
        const nextMic = this._micDisplayLevel + (this._micLevel - this._micDisplayLevel) * micAlpha;
        if (Math.abs(nextMic - this._micDisplayLevel) > 0.002 || nextMic > 0.005) {
            this._micDisplayLevel = nextMic < 0.005 ? 0.0 : nextMic;
            if (this._resolvedState === 'listening')
                redrawActivity = true;
        }

        // 4. Smooth playback envelope (30 ms attack / 120 ms release)
        const pbTau = this._playbackLevel >= this._playbackDisplayLevel ? 30.0 : 120.0;
        const pbAlpha = 1.0 - Math.exp(-dtMs / pbTau);
        const nextPb = this._playbackDisplayLevel + (this._playbackLevel - this._playbackDisplayLevel) * pbAlpha;
        if (Math.abs(nextPb - this._playbackDisplayLevel) > 0.002 || this._resolvedState === 'speaking') {
            this._playbackDisplayLevel = nextPb < 0.005 ? 0.0 : nextPb;
            if (this._resolvedState === 'speaking') {
                redrawActivity = true;
                redrawLens = true;
            }
        }

        // 5. Continuous cyclic states
        if (this._animationsEnabled && (
            this._resolvedState === 'thinking' ||
            this._resolvedState === 'researching' ||
            (this._resolvedState === 'silent_chat' && this._state.chat_streaming)
        ))
            redrawActivity = true;

        if (redrawLens)
            this._lensCanvas.queue_repaint();
        if (redrawActivity)
            this._activityCanvas.queue_repaint();
    }

    _queueCanvasRedraw() {
        if (this._destroyed)
            return;
        this._lensCanvas?.queue_repaint();
        this._activityCanvas?.queue_repaint();
    }

    // -------------------------------------------------------------------------
    // Quick-Control Menu (preserved 100% with live Doctor checks)
    // -------------------------------------------------------------------------

    _makeSwitchRow(iconFile, label, onToggled, {lockable = false} = {}) {
        const item = new PopupMenu.PopupSwitchMenuItem(label, false);
        let lockIcon = null;
        if (lockable) {
            lockIcon = new St.Icon({
                gicon: this._getIcon('hal-lock-symbolic.svg'),
                style_class: 'hal-lock-icon',
                visible: false,
            });
            item.insert_child_at_index(lockIcon, 1);
        }
        const icon = new St.Icon({
            gicon: this._getIcon(iconFile),
            style_class: 'popup-menu-icon',
        });
        item.insert_child_at_index(icon, lockable ? 2 : 1);
        item._lockIcon = lockIcon;
        item.connect('toggled', (_item, state) => {
            if (this._syncingSwitches)
                return;
            onToggled(state);
        });
        return item;
    }

    _makeHealthRow(iconFile, title) {
        const item = new PopupMenu.PopupBaseMenuItem({reactive: false, can_focus: false});
        const icon = new St.Icon({
            gicon: this._getIcon(iconFile),
            style_class: 'popup-menu-icon',
        });
        const titleLabel = new St.Label({
            text: title,
            y_align: Clutter.ActorAlign.CENTER,
            x_expand: true,
        });
        const dot = new St.Widget({
            style_class: 'hal-status-dot hal-dot-grey',
            y_align: Clutter.ActorAlign.CENTER,
        });
        const valueLabel = new St.Label({
            text: 'Unknown',
            style_class: 'hal-menu-health-value',
            y_align: Clutter.ActorAlign.CENTER,
        });
        const rightBox = new St.BoxLayout({
            style_class: 'hal-menu-status-row',
            y_align: Clutter.ActorAlign.CENTER,
        });
        rightBox.add_child(dot);
        rightBox.add_child(valueLabel);

        item.add_child(icon);
        item.add_child(titleLabel);
        item.add_child(rightBox);

        return {item, dot, valueLabel};
    }

    _makeActionRow(iconFile, label, callback) {
        const item = new PopupMenu.PopupBaseMenuItem();
        const icon = new St.Icon({
            gicon: this._getIcon(iconFile),
            style_class: 'popup-menu-icon',
        });
        const text = new St.Label({
            text: label,
            y_align: Clutter.ActorAlign.CENTER,
        });
        item.add_child(icon);
        item.add_child(text);
        item.connect('activate', () => callback());
        return item;
    }

    _buildMenu() {
        const headerItem = new PopupMenu.PopupBaseMenuItem({reactive: false, can_focus: false});
        const headerBox = new St.BoxLayout({
            style_class: 'hal-menu-header',
            y_align: Clutter.ActorAlign.CENTER,
        });
        this._menuLensIcon = new St.Icon({
            gicon: this._getIcon('hal-lens-disabled.svg'),
            style_class: 'hal-menu-lens',
            y_align: Clutter.ActorAlign.CENTER,
        });
        const titleCol = new St.BoxLayout({
            vertical: true,
            y_align: Clutter.ActorAlign.CENTER,
        });
        const titleLabel = new St.Label({
            text: 'HAL 9000',
            style_class: 'hal-menu-title',
        });
        const statusRow = new St.BoxLayout({
            style_class: 'hal-menu-status-row',
            y_align: Clutter.ActorAlign.CENTER,
        });
        this._menuStatusDot = new St.Widget({
            style_class: 'hal-status-dot hal-dot-grey',
            y_align: Clutter.ActorAlign.CENTER,
        });
        this._menuStatusLabel = new St.Label({
            text: 'Stopped',
            style_class: 'hal-menu-status-label',
            y_align: Clutter.ActorAlign.CENTER,
        });
        statusRow.add_child(this._menuStatusDot);
        statusRow.add_child(this._menuStatusLabel);
        titleCol.add_child(titleLabel);
        titleCol.add_child(statusRow);

        headerBox.add_child(this._menuLensIcon);
        headerBox.add_child(titleCol);
        headerItem.add_child(headerBox);
        this.menu.addMenuItem(headerItem);

        // Prominent full-width pale-orange Silent Chat / Show chat CTA button
        const chatCtaItem = new PopupMenu.PopupBaseMenuItem({reactive: false, can_focus: false});
        this._chatCtaBtn = new St.Button({
            style_class: 'hal-chat-cta-btn',
            x_expand: true,
            can_focus: true,
        });
        const chatCtaBox = new St.BoxLayout({
            style_class: 'hal-chat-cta-box',
            x_align: Clutter.ActorAlign.CENTER,
            y_align: Clutter.ActorAlign.CENTER,
        });
        const chatCtaIcon = new St.Icon({
            gicon: this._getIcon('hal-chat-symbolic.svg'),
            style_class: 'popup-menu-icon',
        });
        this._chatCtaLabel = new St.Label({
            text: 'Silent Chat',
            y_align: Clutter.ActorAlign.CENTER,
        });
        chatCtaBox.add_child(chatCtaIcon);
        chatCtaBox.add_child(this._chatCtaLabel);
        this._chatCtaBtn.set_child(chatCtaBox);
        this._chatCtaBtn.connect('clicked', () => {
            this.menu.close();
            this._onSilentChatClicked();
        });
        chatCtaItem.add_child(this._chatCtaBtn);
        this.menu.addMenuItem(chatCtaItem);

        this._enabledSwitch = this._makeSwitchRow('hal-power-symbolic.svg', 'Enabled', state => {
            this._ipc.sendCommand('CMD_SET_ENABLED', {enabled: state});
        });
        this._speakerSwitch = this._makeSwitchRow('hal-speaker-on-symbolic.svg', 'Speaker', state => {
            this._ipc.sendCommand('CMD_SET_MUTE', {muted: !state});
        }, {lockable: true});
        this._micSwitch = this._makeSwitchRow('hal-mic-on-symbolic.svg', 'Microphone', state => {
            this._ipc.sendCommand('CMD_SET_MIC_ENABLED', {enabled: state, mic_enabled: state});
        }, {lockable: true});
        this._sleepSwitch = this._makeSwitchRow('hal-sleep-symbolic.svg', 'Sleep', state => {
            this._ipc.sendCommand(state ? 'CMD_ENTER_SLEEP' : 'CMD_WAKE_UP', {});
        }, {lockable: true});

        this.menu.addMenuItem(this._enabledSwitch);
        this.menu.addMenuItem(this._speakerSwitch);
        this.menu.addMenuItem(this._micSwitch);
        this.menu.addMenuItem(this._sleepSwitch);

        // Audio restriction explanation & recovery action shown when Silent Chat is active
        this._audioLockedItem = new PopupMenu.PopupBaseMenuItem({reactive: false, can_focus: false});
        this._audioLockedLabel = new St.Label({
            text: 'Audio off while chat is open',
            style_class: 'hal-audio-locked-caption',
        });
        this._audioLockedItem.add_child(this._audioLockedLabel);
        this._audioLockedItem.visible = false;
        this.menu.addMenuItem(this._audioLockedItem);

        this._stopSpeakingItem = this._makeActionRow('hal-speaker-muted-symbolic.svg', 'Stop speaking', () => {
            this._ipc.sendCommand('CMD_STOP_SPEAKING', {});
        });
        this._stopSpeakingItem.visible = false;
        this.menu.addMenuItem(this._stopSpeakingItem);

        this._restoreVoiceItem = this._makeActionRow('hal-speaker-on-symbolic.svg', 'Exit Silent Chat (Restore voice)', () => {
            this._ipc.sendCommand('CMD_EXIT_SILENT_CHAT', {});
        });
        this._restoreVoiceItem.visible = false;
        this.menu.addMenuItem(this._restoreVoiceItem);

        this.menu.addMenuItem(new PopupMenu.PopupSeparatorMenuItem());

        this._localHealthRow = this._makeHealthRow('hal-local-model-symbolic.svg', 'Local model');
        this._remoteHealthRow = this._makeHealthRow('hal-remote-model-symbolic.svg', 'Remote model');
        this.menu.addMenuItem(this._localHealthRow.item);
        this.menu.addMenuItem(this._remoteHealthRow.item);

        this._healthDetailsSubmenu = new PopupMenu.PopupSubMenuMenuItem('Health details');
        this._runDoctorItem = this._makeActionRow('hal-settings-symbolic.svg', 'Run Doctor Check', () => {
            this._runDoctorCheck();
        });
        this._healthDetailsSubmenu.menu.addMenuItem(this._runDoctorItem);
        this._healthDetailsSubmenu.menu.addMenuItem(new PopupMenu.PopupSeparatorMenuItem());

        this._subsystemLabels = {};
        const subsystemOrder = [
            ['local_inference', 'Local model'],
            ['remote_inference', 'Remote model'],
            ['cognition_mcp', 'Cognition MCP'],
            ['wikipedia', 'Wikipedia'],
            ['wikidata', 'Wikidata'],
            ['arxiv', 'arXiv'],
            ['stackexchange', 'Stack Exchange'],
            ['tavily', 'Tavily'],
            ['searxng', 'SearXNG'],
            ['stt', 'Speech-to-text'],
            ['tts', 'Text-to-speech'],
            ['memory', 'Memory'],
            ['audio', 'Audio devices'],
            ['workers', 'Daemon workers'],
        ];
        for (const [key, label] of subsystemOrder) {
            const subItem = new PopupMenu.PopupBaseMenuItem({reactive: false, can_focus: false});
            const subRow = new St.BoxLayout({
                style_class: 'hal-menu-status-row',
                y_align: Clutter.ActorAlign.CENTER,
            });
            const subDot = new St.Widget({
                style_class: 'hal-status-dot hal-dot-grey',
                y_align: Clutter.ActorAlign.CENTER,
            });
            const subText = new St.Label({
                text: `${label}: Checking…`,
                style_class: 'hal-menu-sub-detail',
                y_align: Clutter.ActorAlign.CENTER,
            });
            subRow.add_child(subDot);
            subRow.add_child(subText);
            subItem.add_child(subRow);
            this._healthDetailsSubmenu.menu.addMenuItem(subItem);
            this._subsystemLabels[key] = {title: label, dot: subDot, widget: subText};
        }
        this.menu.addMenuItem(this._healthDetailsSubmenu);

        this.menu.connect('open-state-changed', (_menu, isOpen) => {
            if (isOpen && !this._destroyed) {
                const ageMs = Date.now() - this._lastDoctorTs;
                if (this._state.health.overall === 'unknown' || ageMs > 45000)
                    this._runDoctorCheck();
            }
        });

        this.menu.addMenuItem(new PopupMenu.PopupSeparatorMenuItem());

        this._settingsItem = this._makeActionRow('hal-settings-symbolic.svg', 'Open Settings', () => {
            this._openSettings();
        });
        this._quitItem = this._makeActionRow('hal-power-symbolic.svg', 'Quit HAL', () => {
            this._ipc.sendCommand('CMD_SHUTDOWN', {});
        });
        this._startItem = this._makeActionRow('hal-power-symbolic.svg', 'Start HAL', () => {
            this._startHalDaemon();
        });

        this.menu.addMenuItem(this._settingsItem);
        this.menu.addMenuItem(this._quitItem);
        this.menu.addMenuItem(this._startItem);
    }

    // -------------------------------------------------------------------------
    // User Interactions
    // -------------------------------------------------------------------------

    vfunc_event(event) {
        if (event.type() === Clutter.EventType.BUTTON_PRESS) {
            const button = event.get_button();
            if (button === Clutter.BUTTON_PRIMARY) {
                if (this.menu.isOpen)
                    this.menu.close();
                this._onPrimaryClick();
                return Clutter.EVENT_STOP;
            }
            if (button === Clutter.BUTTON_SECONDARY) {
                this.menu.toggle();
                return Clutter.EVENT_STOP;
            }
        }
        return super.vfunc_event(event);
    }

    _onPrimaryClick() {
        const bin = resolveHalBinary();
        if (!bin || !this._state.connected) {
            this.menu.toggle();
            return;
        }
        spawnDetached([bin, 'gui', '--toggle']);
    }

    _openSettings() {
        const bin = resolveHalBinary();
        if (bin)
            spawnDetached([bin, 'gui', '--open-settings']);
    }

    _startHalDaemon() {
        const bin = resolveHalBinary();
        if (bin)
            spawnDetached(['/bin/bash', '-lc', `source ~/.bashrc 2>/dev/null || true; exec "${bin}" run`]);
    }

    _onSilentChatClicked() {
        const bin = resolveHalBinary();
        if (!bin)
            return;
        if (!this._state.connected) {
            // Start HAL directly in Silent Chat mode without ever briefly activating mic/speech
            spawnDetached(['/bin/bash', '-lc', `source ~/.bashrc 2>/dev/null || true; "${bin}" run --startup-mode silent_chat & sleep 1; exec "${bin}" gui --silent-chat`]);
            return;
        }
        spawnDetached([bin, 'gui', '--silent-chat']);
    }

    _runDoctorCheck() {
        if (this._destroyed || this._doctorRunning)
            return;
        this._lastDoctorTs = Date.now();

        if (this._state.connected) {
            this._ipc.sendCommand('CMD_RUN_DOCTOR', {});
            return;
        }

        const bin = resolveHalBinary();
        if (!bin)
            return;

        this._doctorRunning = true;
        try {
            const proc = Gio.Subprocess.new(
                ['/bin/bash', '-lc', `source ~/.bashrc 2>/dev/null || true; exec "${bin}" doctor --json`],
                Gio.SubprocessFlags.STDOUT_PIPE | Gio.SubprocessFlags.STDERR_SILENCE
            );
            proc.communicate_utf8_async(null, null, (p, res) => {
                this._doctorRunning = false;
                if (this._destroyed)
                    return;
                try {
                    const [, stdout] = p.communicate_utf8_finish(res);
                    if (stdout && stdout.trim().startsWith('{')) {
                        const parsed = JSON.parse(stdout.trim());
                        if (parsed && typeof parsed === 'object' && parsed.subsystems) {
                            this._state.health = parsed;
                            this._renderHealth();
                        }
                    }
                } catch (_e) {}
            });
        } catch (_e) {
            this._doctorRunning = false;
        }
    }

    // -------------------------------------------------------------------------
    // IPC State Handling & Deterministic Transitions
    // -------------------------------------------------------------------------

    _onIpcConnect() {
        if (this._destroyed)
            return;
        this._state.connected = true;
        this._renderAll();
    }

    _onIpcDisconnect() {
        if (this._destroyed)
            return;
        // Spec: immediately stop animations and display unavailable appearance with unknown health
        this._state.connected = false;
        this._state.enabled = false;
        this._state.is_speaking = false;
        this._state.is_thinking = false;
        this._state.is_researching = false;
        this._state.silent_chat_active = false;
        this._state.chat_streaming = false;
        this._state.user_speech_active = false;
        this._state.mic_capturing = false;
        this._state.turn_id = 0;
        this._state.task_revision = 0;
        this._state.health = {
            overall: 'unknown',
            summary: 'HAL 9000 is stopped',
            subsystems: {},
        };
        this._resetMicMeter();
        this._resetPlaybackMeter();
        this._renderAll();
    }

    _onIpcMessage(msg) {
        if (this._destroyed)
            return;
        const type = msg.type;
        const payload = msg.payload || {};

        if (type === 'SNAPSHOT' && payload.status) {
            this._applyStatus(payload.status, {isSnapshot: true});
        } else if (type === 'ACK' && payload.status && typeof payload.status === 'object') {
            this._applyStatus(payload.status, {force: true});
        } else if (type === 'EVT_STATUS') {
            this._applyStatus(payload);
        } else if (type === 'EVT_HEALTH') {
            this._state.health = payload;
            this._renderHealth();
        } else if (type === 'EVT_AUDIO_METER') {
            this._applyMicMeter(payload);
        } else if (type === 'EVT_PLAYBACK_AMPLITUDE') {
            this._applyPlaybackAmplitude(payload);
        }
    }

    _applyStatus(status, {isSnapshot = false, force = false} = {}) {
        this._state.connected = true;

        if (isSnapshot) {
            this._state.turn_id = typeof status.turn_id === 'number' ? status.turn_id : 0;
            this._state.task_revision = typeof status.task_revision === 'number' ? status.task_revision : 0;
        } else {
            // Reject obsolete turn_id updates when a newer turn is already active (never reject explicit ACKs)
            if (!force && typeof status.turn_id === 'number' && status.turn_id < this._state.turn_id)
                return;
            if (typeof status.turn_id === 'number')
                this._state.turn_id = Math.max(this._state.turn_id, status.turn_id);
            if (typeof status.task_revision === 'number')
                this._state.task_revision = Math.max(this._state.task_revision, status.task_revision);
        }

        if (typeof status.enabled === 'boolean')
            this._state.enabled = status.enabled;
        if (typeof status.is_muted === 'boolean')
            this._state.is_muted = status.is_muted;
        else if (typeof status.muted === 'boolean')
            this._state.is_muted = status.muted;
        if (typeof status.mic_enabled === 'boolean')
            this._state.mic_enabled = status.mic_enabled;
        if (typeof status.mic_capturing === 'boolean')
            this._state.mic_capturing = status.mic_capturing;
        else
            this._state.mic_capturing = this._state.enabled && !this._state.is_sleeping && this._state.mic_enabled;
        if (typeof status.is_sleeping === 'boolean')
            this._state.is_sleeping = status.is_sleeping;
        if (typeof status.is_speaking === 'boolean')
            this._state.is_speaking = status.is_speaking;
        if (typeof status.is_thinking === 'boolean')
            this._state.is_thinking = status.is_thinking;
        if (typeof status.is_researching === 'boolean')
            this._state.is_researching = status.is_researching;
        if (typeof status.silent_chat_active === 'boolean')
            this._state.silent_chat_active = status.silent_chat_active;
        if (typeof status.chat_streaming === 'boolean')
            this._state.chat_streaming = status.chat_streaming;
        if (typeof status.user_speech_active === 'boolean')
            this._state.user_speech_active = status.user_speech_active;

        if (status.health && typeof status.health === 'object')
            this._state.health = status.health;
        if (status.desktop && typeof status.desktop === 'object')
            this._state.desktop = Object.assign({}, this._state.desktop, status.desktop);

        if (!this._state.enabled || !this._state.mic_capturing || this._state.is_sleeping)
            this._resetMicMeter();
        if (!this._state.is_speaking)
            this._resetPlaybackMeter();

        this._renderAll();
    }

    _applyMicMeter(payload) {
        this._clearMeterStaleTimer();
        const capturing = Boolean(payload.capturing ?? payload.mic_active) &&
            this._state.enabled && this._state.mic_enabled && !this._state.is_sleeping;

        this._state.mic_capturing = capturing;
        this._state.user_speech_active = capturing && Boolean(payload.speech_detected);
        this._micLevel = capturing ? clamp01(payload.level) : 0.0;

        this._syncResolvedState();
        this._updateAnimationTimer();
        this._activityCanvas.queue_repaint();

        const staleMs = Math.max(400, Number(payload.stale_after_ms) || METER_STALE_TIMEOUT_MS);
        if (this._micLevel > 0.005 || capturing) {
            this._meterStaleTimerId = GLib.timeout_add(GLib.PRIORITY_DEFAULT, staleMs, () => {
                this._meterStaleTimerId = 0;
                this._resetMicMeter();
                return GLib.SOURCE_REMOVE;
            });
        }
    }

    _applyPlaybackAmplitude(payload) {
        this._clearPlaybackStaleTimer();
        const playing = Boolean(payload.playing) && this._state.enabled && !this._state.is_sleeping;
        this._playbackLevel = playing ? clamp01(payload.level) : 0.0;
        if (playing !== this._state.is_speaking) {
            this._state.is_speaking = playing;
            this._syncResolvedState();
        }
        this._updateAnimationTimer();
        if (this._resolvedState === 'speaking') {
            this._activityCanvas.queue_repaint();
            this._lensCanvas.queue_repaint();
        }

        if (playing) {
            this._playbackStaleTimerId = GLib.timeout_add(GLib.PRIORITY_DEFAULT, PLAYBACK_STALE_TIMEOUT_MS, () => {
                this._playbackStaleTimerId = 0;
                this._resetPlaybackMeter();
                return GLib.SOURCE_REMOVE;
            });
        }
    }

    _clearMeterStaleTimer() {
        if (this._meterStaleTimerId) {
            GLib.source_remove(this._meterStaleTimerId);
            this._meterStaleTimerId = 0;
        }
    }

    _clearPlaybackStaleTimer() {
        if (this._playbackStaleTimerId) {
            GLib.source_remove(this._playbackStaleTimerId);
            this._playbackStaleTimerId = 0;
        }
    }

    _resetMicMeter() {
        this._clearMeterStaleTimer();
        this._micLevel = 0.0;
        this._micDisplayLevel = 0.0;
        this._state.user_speech_active = false;
        this._activityCanvas?.queue_repaint();
    }

    _resetPlaybackMeter() {
        this._clearPlaybackStaleTimer();
        this._playbackLevel = 0.0;
        this._playbackDisplayLevel = 0.0;
        this._activityCanvas?.queue_repaint();
        this._lensCanvas?.queue_repaint();
    }

    _syncResolvedState() {
        const nextState = resolveIndicatorState(this._state);
        const nowMs = GLib.get_monotonic_time() / 1000.0;

        if (nextState !== this._resolvedState) {
            this._prevState = this._resolvedState;
            this._resolvedState = nextState;
            this._crossfadeStartMs = nowMs;
            this._crossfadeAlpha = this._animationsEnabled ? 0.0 : 1.0;
        }

        // Smooth lens brightness target (200 ms)
        const nextDesat = nextState === 'disabled';
        const nextBrightness = nextState === 'disabled'
            ? 0.0
            : (nextState === 'sleeping' ? 0.25 : 1.0);

        if (nextDesat !== this._lensDesaturated || Math.abs(nextBrightness - this._lensTargetBrightness) > 0.01) {
            this._lensDesaturated = nextDesat;
            this._lensStartBrightness = this._lensBrightness;
            this._lensTargetBrightness = nextBrightness;
            this._lensTransitionStartMs = nowMs;
            if (!this._animationsEnabled)
                this._lensBrightness = nextBrightness;
        }
    }

    // -------------------------------------------------------------------------
    // Render All UI Elements (never delaying privacy/mute indicators)
    // -------------------------------------------------------------------------

    _renderAll() {
        if (this._destroyed)
            return;

        this._syncResolvedState();

        const d = this._state.desktop;
        const connected = this._state.connected;
        const disabled = this._resolvedState === 'disabled';
        const sleeping = this._resolvedState === 'sleeping';
        const silentChat = connected && this._state.silent_chat_active;

        this.visible = !connected || d.top_bar_enabled !== false;

        // Prominent Chat CTA button text
        if (!connected)
            this._chatCtaLabel.text = 'Start in Silent Chat';
        else if (silentChat)
            this._chatCtaLabel.text = 'Show chat';
        else
            this._chatCtaLabel.text = 'Silent Chat';

        // Individual indicator visibility preferences (keep fixed geometry when shown)
        this._lensCanvas.visible = d.show_lens !== false;
        this._activityCanvas.visible = d.show_meter !== false && d.meter_enabled !== false;
        this._speakerIcon.visible = d.show_speaker !== false;
        this._micIcon.visible = d.show_microphone !== false;
        this._moonIcon.visible = d.show_sleep !== false;
        this._healthDot.visible = d.show_health !== false;

        // Speaker icon (immediate — never delayed)
        const speakerMuted = disabled || silentChat || this._state.is_muted;
        this._speakerIcon.gicon = this._getIcon(
            speakerMuted ? 'hal-speaker-muted-symbolic.svg' : 'hal-speaker-on-symbolic.svg'
        );
        this._speakerIcon.style_class = disabled
            ? 'hal-status-icon hal-status-icon-disabled'
            : (sleeping || speakerMuted ? 'hal-status-icon hal-status-icon-dim' : 'hal-status-icon');

        // Microphone icon (immediate — reflects actual capture & privacy state)
        const micCapturing = !disabled && !sleeping && !silentChat && this._state.mic_enabled && this._state.mic_capturing;
        const micOff = disabled || sleeping || silentChat || !this._state.mic_enabled;
        this._micIcon.gicon = this._getIcon(
            micOff ? 'hal-mic-off-symbolic.svg' : 'hal-mic-on-symbolic.svg'
        );
        this._micIcon.style_class = disabled
            ? 'hal-status-icon hal-status-icon-disabled'
            : (micCapturing ? 'hal-status-icon' : 'hal-status-icon hal-status-icon-dim');

        // Moon icon (dim grey when awake, luminous white with subtle glow when sleeping)
        this._moonIcon.style_class = sleeping
            ? 'hal-status-icon hal-moon-sleeping'
            : (disabled ? 'hal-status-icon hal-status-icon-disabled' : 'hal-status-icon hal-moon-awake');

        // Menu header lens + status
        this._menuLensIcon.gicon = this._getIcon(
            disabled ? 'hal-lens-disabled.svg' : 'hal-lens-enabled.svg'
        );
        const statusText = stateDisplayLabel(this._resolvedState, this._state);
        this._menuStatusLabel.text = statusText;
        this._menuStatusDot.style_class = `hal-status-dot ${stateStatusDotClass(this._resolvedState, connected)}`;

        // Sync menu switches & lock icons cleanly
        this._syncingSwitches = true;
        try {
            const enabled = connected && this._state.enabled;
            this._enabledSwitch.setToggleState(enabled);
            this._speakerSwitch.setToggleState((!enabled || silentChat) ? false : !this._state.is_muted);
            this._micSwitch.setToggleState((!enabled || silentChat) ? false : this._state.mic_enabled);
            this._sleepSwitch.setToggleState((!enabled || silentChat) ? false : sleeping);

            this._enabledSwitch.reactive = connected;
            this._speakerSwitch.reactive = enabled && !silentChat;
            this._micSwitch.reactive = enabled && !silentChat;
            this._sleepSwitch.reactive = enabled && !silentChat;

            if (this._speakerSwitch._lockIcon)
                this._speakerSwitch._lockIcon.visible = silentChat;
            if (this._micSwitch._lockIcon)
                this._micSwitch._lockIcon.visible = silentChat;
            if (this._sleepSwitch._lockIcon)
                this._sleepSwitch._lockIcon.visible = silentChat;
        } finally {
            this._syncingSwitches = false;
        }

        this._audioLockedItem.visible = silentChat;
        this._stopSpeakingItem.visible = connected && this._state.is_speaking && !silentChat;
        this._restoreVoiceItem.visible = silentChat;
        this._quitItem.visible = connected;
        this._startItem.visible = !connected;

        this._renderHealth();
        this._queueCanvasRedraw();
        this._updateAnimationTimer();

        const micDesc = micCapturing ? 'Mic active' : 'Mic off';
        const spkDesc = this._state.is_muted ? 'Muted' : 'Speaker on';
        this.accessible_name = `HAL 9000: ${statusText} (${spkDesc}, ${micDesc})`;
    }

    _renderHealth() {
        if (this._destroyed)
            return;
        const health = this._state.health || {};
        const overall = health.overall || 'unknown';
        const disabled = this._resolvedState === 'disabled';

        // 5px circular health dot in top bar (#83E8AD / #FFBF47 / #FF4040 / #888888)
        this._healthDot.style_class = `hal-health-dot ${healthStatusToPanelClass(overall, disabled)}`;

        const subsystems = health.subsystems || {};
        const localSub = subsystems.local_inference || {status: 'unknown', detail: 'Not checked yet'};
        const remoteSub = subsystems.remote_inference || {status: 'unknown', detail: 'Not checked yet'};

        this._localHealthRow.dot.style_class = `hal-status-dot ${healthStatusToDotClass(localSub.status)}`;
        this._localHealthRow.valueLabel.text = healthStatusToShortLabel(localSub.status, false);

        this._remoteHealthRow.dot.style_class = `hal-status-dot ${healthStatusToDotClass(remoteSub.status)}`;
        this._remoteHealthRow.valueLabel.text = healthStatusToShortLabel(remoteSub.status, true);

        for (const [key, entry] of Object.entries(this._subsystemLabels)) {
            const sub = subsystems[key];
            if (sub) {
                const statusLabel = healthStatusToShortLabel(sub.status, key === 'remote_inference');
                const detail = sub.detail ? ` — ${sub.detail}` : '';
                entry.dot.style_class = `hal-status-dot ${healthStatusToDotClass(sub.status)}`;
                entry.widget.text = `${entry.title}: ${statusLabel}${detail}`;
            } else {
                entry.dot.style_class = 'hal-status-dot hal-dot-grey';
                entry.widget.text = `${entry.title}: Unknown`;
            }
        }
    }

    // Helper for deterministic state verification / screenshot capture
    _setPreviewState(stateName, {micLevel = 0.0, playbackLevel = 0.0, health = 'healthy'} = {}) {
        this._state.connected = true;
        this._state.enabled = stateName !== 'disabled';
        this._state.is_sleeping = stateName === 'sleeping';
        this._state.silent_chat_active = stateName === 'silent_chat';
        this._state.chat_streaming = false;
        this._state.is_speaking = stateName === 'speaking';
        this._state.is_thinking = stateName === 'thinking';
        this._state.is_researching = stateName === 'researching';
        this._state.user_speech_active = stateName === 'listening';
        this._state.mic_enabled = stateName !== 'disabled' && stateName !== 'sleeping' && stateName !== 'silent_chat';
        this._state.mic_capturing = stateName === 'listening';
        this._state.is_muted = stateName === 'disabled' || stateName === 'silent_chat';
        this._state.health = {overall: stateName === 'disabled' ? 'unknown' : health, subsystems: {}};
        this._micLevel = micLevel;
        this._micDisplayLevel = micLevel;
        this._playbackLevel = playbackLevel;
        this._playbackDisplayLevel = playbackLevel;
        this._renderAll();
        this._crossfadeAlpha = 1.0;
        this._lensBrightness = this._lensTargetBrightness;
        this._queueCanvasRedraw();
    }

    _cleanup() {
        this._destroyed = true;
        this._clearMeterStaleTimer();
        this._clearPlaybackStaleTimer();
        if (this._animTimerId) {
            GLib.source_remove(this._animTimerId);
            this._animTimerId = 0;
        }
        if (this._interfaceSettings && this._animSettingSigId) {
            this._interfaceSettings.disconnect(this._animSettingSigId);
            this._animSettingSigId = 0;
        }
        this._interfaceSettings = null;
        if (this._ipc) {
            this._ipc.destroy();
            this._ipc = null;
        }
        this._iconCache.clear();
    }

    destroy() {
        this._cleanup();
        super.destroy();
    }
});

export default class Hal9000Extension extends Extension {
    enable() {
        this._indicator = new Hal9000Indicator(this.path);
        Main.panel.addToStatusArea(this.uuid, this._indicator, 0, 'right');
    }

    disable() {
        if (this._indicator) {
            this._indicator.destroy();
            this._indicator = null;
        }
    }
}
