"""First-audio latency regression benchmark comparing GUI connected vs disconnected."""

import asyncio
import os
import time
import pytest
import numpy as np

from hal9000_inside.audio.manager import AudioSink, MeteredAudioSink
from hal9000_inside.ipc.protocol import MessageType
from hal9000_inside.ipc.server import IpcServer
from hal9000_inside.ipc.client import IpcClient


class MockAudioSink(AudioSink):
    """Mock audio sink measuring first audio submission timestamp."""
    def __init__(self):
        self.play_calls = []

    def play_pcm(self, pcm_bytes: bytes):
        self.play_calls.append((time.monotonic_ns(), len(pcm_bytes)))


@pytest.mark.asyncio
async def test_first_audio_latency_gui_connected_vs_disconnected(tmp_path):
    """Measure latency delta between GUI connected vs disconnected under identical speech turns."""
    sock_path = tmp_path / "bench_hal.sock"

    # Baseline 1: Disconnected (No server, standard AudioSink)
    raw_sink = MockAudioSink()
    metered_sink_no_server = MeteredAudioSink(wrapped_sink=raw_sink, amplitude_callback=None)

    dummy_pcm = np.zeros(22050, dtype=np.int16).tobytes()  # 1 sec audio

    # Warmup
    for _ in range(5):
        metered_sink_no_server.play_pcm(dummy_pcm)

    times_disconnected = []
    for _ in range(30):
        t0 = time.monotonic_ns()
        metered_sink_no_server.play_pcm(dummy_pcm)
        t_sub = raw_sink.play_calls[-1][0]
        times_disconnected.append((t_sub - t0) / 1_000_000.0)  # ms

    # Baseline 2: Connected (IPC Server active + Client connected + 25Hz RMS callback)
    server = IpcServer(socket_path=sock_path)
    await server.start()

    events_received = []
    client = IpcClient(socket_path=sock_path, on_event=lambda m: events_received.append(m))
    client.start()

    for _ in range(20):
        if client.is_connected:
            break
        await asyncio.sleep(0.05)
    assert client.is_connected

    raw_sink_conn = MockAudioSink()
    def _broadcast_amp(amp: float):
        server.broadcast_event(MessageType.EVT_AMPLITUDE, {"amp": amp}, is_amplitude=True)

    metered_sink_connected = MeteredAudioSink(
        wrapped_sink=raw_sink_conn,
        amplitude_callback=_broadcast_amp,
    )

    # Warmup
    for _ in range(5):
        metered_sink_connected.play_pcm(dummy_pcm)

    times_connected = []
    for _ in range(30):
        t0 = time.monotonic_ns()
        metered_sink_connected.play_pcm(dummy_pcm)
        t_sub = raw_sink_conn.play_calls[-1][0]
        times_connected.append((t_sub - t0) / 1_000_000.0)

    client.stop()
    await server.stop()

    med_disc = float(np.median(times_disconnected))
    p95_disc = float(np.percentile(times_disconnected, 95))

    med_conn = float(np.median(times_connected))
    p95_conn = float(np.percentile(times_connected, 95))

    delta_med = med_conn - med_disc
    delta_p95 = p95_conn - p95_disc

    print(f"\nLatency Benchmark (30 turns):")
    print(f"  Disconnected: median = {med_disc:.3f} ms, p95 = {p95_disc:.3f} ms")
    print(f"  Connected:    median = {med_conn:.3f} ms, p95 = {p95_conn:.3f} ms")
    print(f"  Delta:        median = {delta_med:+.3f} ms, p95 = {delta_p95:+.3f} ms")

    # Verify within budget (median <= 5.0ms, p95 <= 15.0ms)
    assert delta_med <= 5.0, f"Median latency regression exceeded budget: {delta_med:.3f} ms > 5.0 ms"
    assert delta_p95 <= 15.0, f"p95 latency regression exceeded budget: {delta_p95:.3f} ms > 15.0 ms"
