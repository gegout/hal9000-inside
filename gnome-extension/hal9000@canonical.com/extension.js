/* HAL 9000 Inside — Native GNOME Shell Top-Bar Extension
 *
 * Compatible with GNOME Shell 46–50 (Ubuntu 26.04 Wayland, GJS ESM).
 * Connects asynchronously to HAL 9000's telemetry-only Unix domain socket
 * (hal9000-panel.sock). Never accesses models, databases, Qdrant, raw audio,
 * credentials, conversation transcripts, or private memories.
 */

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
const METER_STALE_TIMEOUT_MS = 1500;
const STATUS_POLL_INTERVAL_MS = 10000;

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

/**
 * Asynchronous non-blocking Unix domain socket NDJSON IPC client.
 * Handles auto-reconnect with bounded backoff and clean cancellation.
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
        if (this._destroyed)
            return;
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
        } catch (e) {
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
            } catch (_e) {
                // Ignore close errors during teardown
            }
            this._dataInput = null;
        }
        this._outputStream = null;
        if (this._connection) {
            try {
                this._connection.close(null);
            } catch (_e) {
                // Ignore close errors during teardown
            }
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
        } catch (_e) {
            // Ignore malformed NDJSON frames
        }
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

        this._state = {
            connected: false,
            enabled: false,
            is_muted: false,
            mic_enabled: false,
            ptt_active: false,
            is_sleeping: false,
            is_listening: false,
            is_thinking: false,
            is_speaking: false,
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
            meter: {
                bars: 0,
                level: 0.0,
                mic_active: false,
                speech_detected: false,
                ptt_ready: false,
            },
        };

        this.accessible_name = 'HAL 9000 status and controls';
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
        this._pill = new St.BoxLayout({
            style_class: 'hal-panel-pill',
            y_align: Clutter.ActorAlign.CENTER,
        });

        this._lensIcon = new St.Icon({
            gicon: this._getIcon('hal-lens-disabled.svg'),
            style_class: 'hal-panel-lens',
            y_align: Clutter.ActorAlign.CENTER,
        });

        this._speakerIcon = new St.Icon({
            gicon: this._getIcon('hal-speaker-on-symbolic.svg'),
            style_class: 'system-status-icon hal-panel-icon',
            y_align: Clutter.ActorAlign.CENTER,
        });

        this._micIcon = new St.Icon({
            gicon: this._getIcon('hal-mic-off-symbolic.svg'),
            style_class: 'system-status-icon hal-panel-icon',
            y_align: Clutter.ActorAlign.CENTER,
        });

        this._vuBox = new St.BoxLayout({
            style_class: 'hal-vu-box',
            y_align: Clutter.ActorAlign.CENTER,
        });
        this._vuBars = [];
        for (let i = 1; i <= 5; i++) {
            const bar = new St.Widget({
                style_class: `hal-vu-bar hal-vu-bar-${i}`,
                y_align: Clutter.ActorAlign.END,
            });
            this._vuBars.push(bar);
            this._vuBox.add_child(bar);
        }

        this._sleepIcon = new St.Icon({
            gicon: this._getIcon('hal-sleep-symbolic.svg'),
            style_class: 'system-status-icon hal-panel-icon hal-panel-icon-dim',
            y_align: Clutter.ActorAlign.CENTER,
        });

        this._healthIcon = new St.Icon({
            gicon: this._getIcon('hal-health-unknown.svg'),
            style_class: 'hal-panel-icon',
            y_align: Clutter.ActorAlign.CENTER,
        });

        this._pill.add_child(this._lensIcon);
        this._pill.add_child(this._speakerIcon);
        this._pill.add_child(this._micIcon);
        this._pill.add_child(this._vuBox);
        this._pill.add_child(this._sleepIcon);
        this._pill.add_child(this._healthIcon);

        this.add_child(this._pill);
    }

    _makeSwitchRow(iconFile, label, onToggled) {
        const item = new PopupMenu.PopupSwitchMenuItem(label, false);
        const icon = new St.Icon({
            gicon: this._getIcon(iconFile),
            style_class: 'popup-menu-icon',
        });
        item.insert_child_at_index(icon, 1);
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
        // Header: large HAL lens + title + live state dot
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

        this.menu.addMenuItem(new PopupMenu.PopupSeparatorMenuItem());

        // Quick-control switches
        this._enabledSwitch = this._makeSwitchRow('hal-power-symbolic.svg', 'Enabled', state => {
            this._ipc.sendCommand('CMD_SET_ENABLED', {enabled: state});
        });
        this._muteSwitch = this._makeSwitchRow('hal-speaker-muted-symbolic.svg', 'Mute speaker', state => {
            this._ipc.sendCommand('CMD_SET_MUTE', {muted: state});
        });
        this._micSwitch = this._makeSwitchRow('hal-mic-on-symbolic.svg', 'Microphone', state => {
            this._ipc.sendCommand('CMD_SET_MIC_ENABLED', {enabled: state});
        });
        this._pttSwitch = this._makeSwitchRow('hal-ptt-symbolic.svg', 'Push-to-talk', state => {
            this._ipc.sendCommand('CMD_TOGGLE_PTT', {active: state});
        });
        this._sleepSwitch = this._makeSwitchRow('hal-sleep-symbolic.svg', 'Sleep', state => {
            this._ipc.sendCommand(state ? 'CMD_ENTER_SLEEP' : 'CMD_WAKE_UP', {});
        });

        this.menu.addMenuItem(this._enabledSwitch);
        this.menu.addMenuItem(this._muteSwitch);
        this.menu.addMenuItem(this._micSwitch);
        this.menu.addMenuItem(this._pttSwitch);
        this.menu.addMenuItem(this._sleepSwitch);

        this.menu.addMenuItem(new PopupMenu.PopupSeparatorMenuItem());

        // Model health rows + expandable system health breakdown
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

        // Automatically run a doctor check when opening the menu if health is unknown or stale
        this._doctorRunning = false;
        this._lastDoctorTs = 0;
        this.menu.connect('open-state-changed', (_menu, isOpen) => {
            if (isOpen && !this._destroyed) {
                const ageMs = Date.now() - this._lastDoctorTs;
                if (this._state.health.overall === 'unknown' || ageMs > 45000)
                    this._runDoctorCheck();
            }
        });

        this.menu.addMenuItem(new PopupMenu.PopupSeparatorMenuItem());

        // Settings & Lifecycle actions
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
        if (!bin) {
            this.menu.toggle();
            return;
        }
        if (!this._state.connected) {
            // HAL daemon is stopped: open the quick-control menu so Start HAL is accessible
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
                } catch (_e) {
                    // Ignore parse/subprocess errors cleanly
                }
            });
        } catch (_e) {
            this._doctorRunning = false;
        }
    }

    _onIpcConnect() {
        if (this._destroyed)
            return;
        this._state.connected = true;
        this._renderAll();
    }

    _onIpcDisconnect() {
        if (this._destroyed)
            return;
        this._state.connected = false;
        this._state.enabled = false;
        this._state.is_listening = false;
        this._state.is_thinking = false;
        this._state.is_speaking = false;
        this._state.health = {
            overall: 'unknown',
            summary: 'HAL 9000 is stopped',
            subsystems: {},
        };
        this._resetMeter();
        this._renderAll();
    }

    _onIpcMessage(msg) {
        if (this._destroyed)
            return;
        const type = msg.type;
        const payload = msg.payload || {};

        if (type === 'SNAPSHOT' && payload.status) {
            this._applyStatus(payload.status);
        } else if (type === 'ACK' && payload.status && typeof payload.status === 'object') {
            this._applyStatus(payload.status);
        } else if (type === 'EVT_STATUS') {
            this._applyStatus(payload);
        } else if (type === 'EVT_HEALTH') {
            this._state.health = payload;
            this._renderHealth();
        } else if (type === 'EVT_AUDIO_METER') {
            this._applyMeter(payload);
        }
    }

    _applyStatus(status) {
        this._state.connected = true;
        if (typeof status.enabled === 'boolean')
            this._state.enabled = status.enabled;
        if (typeof status.is_muted === 'boolean')
            this._state.is_muted = status.is_muted;
        if (typeof status.mic_enabled === 'boolean')
            this._state.mic_enabled = status.mic_enabled;
        if (typeof status.ptt_active === 'boolean')
            this._state.ptt_active = status.ptt_active;
        if (typeof status.is_sleeping === 'boolean')
            this._state.is_sleeping = status.is_sleeping;
        if (typeof status.is_listening === 'boolean')
            this._state.is_listening = status.is_listening;
        if (typeof status.is_thinking === 'boolean')
            this._state.is_thinking = status.is_thinking;
        if (typeof status.is_speaking === 'boolean')
            this._state.is_speaking = status.is_speaking;
        if (status.health && typeof status.health === 'object')
            this._state.health = status.health;
        if (status.desktop && typeof status.desktop === 'object')
            this._state.desktop = Object.assign({}, this._state.desktop, status.desktop);

        if (!this._state.enabled || !this._state.mic_enabled || this._state.is_sleeping)
            this._resetMeter();

        this._renderAll();
    }

    _applyMeter(payload) {
        this._clearMeterStaleTimer();

        const capturing = Boolean(payload.capturing ?? payload.mic_active);
        const micActive = capturing && this._state.enabled && this._state.mic_enabled;
        this._state.meter = {
            bars: micActive ? Math.max(0, Math.min(5, Number(payload.bars) || 0)) : 0,
            level: micActive ? Math.max(0, Math.min(1, Number(payload.level) || 0)) : 0.0,
            mic_active: micActive,
            speech_detected: micActive && Boolean(payload.speech_detected),
            ptt_ready: Boolean(payload.ptt_ready),
        };
        this._renderMeter();

        const staleMs = Math.max(400, Number(payload.stale_after_ms) || METER_STALE_TIMEOUT_MS);
        if (this._state.meter.bars > 0 || micActive) {
            this._meterStaleTimerId = GLib.timeout_add(
                GLib.PRIORITY_DEFAULT,
                staleMs,
                () => {
                    this._meterStaleTimerId = 0;
                    this._resetMeter();
                    return GLib.SOURCE_REMOVE;
                }
            );
        }
    }

    _clearMeterStaleTimer() {
        if (this._meterStaleTimerId) {
            GLib.source_remove(this._meterStaleTimerId);
            this._meterStaleTimerId = 0;
        }
    }

    _resetMeter() {
        this._clearMeterStaleTimer();
        this._state.meter = {
            bars: 0,
            level: 0.0,
            mic_active: false,
            speech_detected: false,
            ptt_ready: false,
        };
        this._renderMeter();
    }

    _computeStatusTextAndDot() {
        if (!this._state.connected)
            return ['Stopped', 'hal-dot-grey'];
        if (!this._state.enabled)
            return ['Disabled', 'hal-dot-grey'];
        if (this._state.is_sleeping)
            return ['Sleeping', 'hal-dot-amber'];
        if (this._state.is_thinking)
            return ['Thinking', 'hal-dot-amber'];
        if (this._state.is_speaking)
            return ['Speaking', 'hal-dot-green'];
        if (this._state.ptt_active && this._state.mic_enabled)
            return ['PTT Ready', 'hal-dot-green'];
        if (this._state.mic_enabled)
            return ['Listening', 'hal-dot-green'];
        return ['Ready (Mic off)', 'hal-dot-amber'];
    }

    _renderAll() {
        if (this._destroyed)
            return;
        const d = this._state.desktop;
        const connected = this._state.connected;
        const active = connected && this._state.enabled;

        this.visible = !connected || d.top_bar_enabled !== false;

        // Top-bar visibility per desktop preferences
        this._lensIcon.visible = d.show_lens !== false;
        this._speakerIcon.visible = d.show_speaker !== false;
        this._micIcon.visible = d.show_microphone !== false;
        this._vuBox.visible = d.show_meter !== false && d.meter_enabled !== false;
        this._sleepIcon.visible = d.show_sleep !== false;
        this._healthIcon.visible = d.show_health !== false;

        // Lens icon
        const lensFile = active ? 'hal-lens-enabled.svg' : 'hal-lens-disabled.svg';
        const lensGIcon = this._getIcon(lensFile);
        this._lensIcon.gicon = lensGIcon;
        this._menuLensIcon.gicon = lensGIcon;

        // Speaker icon
        const speakerMuted = !active || this._state.is_muted;
        this._speakerIcon.gicon = this._getIcon(
            speakerMuted ? 'hal-speaker-muted-symbolic.svg' : 'hal-speaker-on-symbolic.svg'
        );
        this._speakerIcon.style_class = speakerMuted
            ? 'system-status-icon hal-panel-icon hal-panel-icon-dim'
            : 'system-status-icon hal-panel-icon';

        // Microphone icon
        const micActive = active && this._state.mic_enabled && !this._state.is_sleeping;
        this._micIcon.gicon = this._getIcon(
            micActive ? 'hal-mic-on-symbolic.svg' : 'hal-mic-off-symbolic.svg'
        );
        this._micIcon.style_class = micActive
            ? 'system-status-icon hal-panel-icon'
            : 'system-status-icon hal-panel-icon hal-panel-icon-dim';

        // Sleep crescent icon
        const sleeping = connected && this._state.is_sleeping;
        this._sleepIcon.style_class = sleeping
            ? 'system-status-icon hal-panel-icon hal-panel-icon-sleep-active'
            : 'system-status-icon hal-panel-icon hal-panel-icon-dim';

        // Menu header status
        const [statusText, dotClass] = this._computeStatusTextAndDot();
        this._menuStatusLabel.text = statusText;
        this._menuStatusDot.style_class = `hal-status-dot ${dotClass}`;

        // Sync switches without triggering IPC feedback loops
        this._syncingSwitches = true;
        try {
            this._enabledSwitch.setToggleState(connected && this._state.enabled);
            this._muteSwitch.setToggleState(this._state.is_muted);
            this._micSwitch.setToggleState(connected && this._state.mic_enabled);
            this._pttSwitch.setToggleState(connected && this._state.ptt_active);
            this._sleepSwitch.setToggleState(sleeping);

            this._enabledSwitch.reactive = connected;
            this._muteSwitch.reactive = connected;
            this._micSwitch.reactive = connected;
            this._pttSwitch.reactive = connected;
            this._sleepSwitch.reactive = connected;
        } finally {
            this._syncingSwitches = false;
        }

        // Start vs Quit visibility
        this._quitItem.visible = connected;
        this._startItem.visible = !connected;

        this._renderMeter();
        this._renderHealth();

        this.accessible_name = `HAL 9000: ${statusText}`;
    }

    _renderMeter() {
        if (this._destroyed)
            return;
        const bars = this._state.meter.bars;
        const speech = this._state.meter.speech_detected;
        for (let i = 0; i < this._vuBars.length; i++) {
            const idx = i + 1;
            const active = i < bars;
            let cls = `hal-vu-bar hal-vu-bar-${idx}`;
            if (active)
                cls += speech ? ' hal-vu-bar-speech' : ' hal-vu-bar-active';
            this._vuBars[i].style_class = cls;
        }
    }

    _renderHealth() {
        if (this._destroyed)
            return;
        const health = this._state.health || {};
        const overall = health.overall || 'unknown';

        const iconMap = {
            healthy: 'hal-health-healthy.svg',
            degraded: 'hal-health-degraded.svg',
            failed: 'hal-health-failed.svg',
            unknown: 'hal-health-unknown.svg',
        };
        this._healthIcon.gicon = this._getIcon(iconMap[overall] || iconMap.unknown);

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

    _cleanup() {
        this._destroyed = true;
        this._clearMeterStaleTimer();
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
