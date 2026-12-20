"""Run C efficiency & modularization verification tests."""

import math
import time
from pathlib import Path
import numpy as np

from hal9000_inside.audio.manager import BiquadHighPass
from hal9000_inside.memory.store import MemoryStore


def _scalar_biquad_reference(pcm_bytes: bytes, cutoff_hz: float = 100.0, sample_rate: int = 16000) -> bytes:
    w0 = math.tan(math.pi * cutoff_hz / sample_rate)
    k = math.sqrt(2.0) * w0
    denom = 1.0 + k + w0 * w0
    b0 = 1.0 / denom
    b1 = -2.0 / denom
    b2 = 1.0 / denom
    a1 = 2.0 * (w0 * w0 - 1.0) / denom
    a2 = (1.0 - k + w0 * w0) / denom
    samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float64)
    out = np.empty_like(samples)
    x1 = x2 = y1 = y2 = 0.0
    for i in range(len(samples)):
        x0 = samples[i]
        y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        x2, x1 = x1, x0
        y2, y1 = y1, y0
        out[i] = y0
    return np.clip(out, -32768, 32767).astype(np.int16).tobytes()


def test_biquad_highpass_vectorized_exact_streaming_equivalence():
    rng = np.random.default_rng(42)
    # 1 second of 16kHz audio with DC offset + low-freq rumble + speech band
    t = np.arange(16000, dtype=np.float64) / 16000.0
    signal = 4000.0 + 3000.0 * np.sin(2.0 * math.pi * 30.0 * t) + 5000.0 * np.sin(2.0 * math.pi * 800.0 * t)
    signal += rng.normal(0.0, 200.0, size=16000)
    pcm = np.clip(signal, -32768, 32767).astype(np.int16).tobytes()

    ref_bytes = _scalar_biquad_reference(pcm, cutoff_hz=100.0, sample_rate=16000)
    ref = np.frombuffer(ref_bytes, dtype=np.int16)

    # Stream in 30ms frames (480 samples = 960 bytes) to test state continuity across frames
    hpf = BiquadHighPass(cutoff_hz=100.0, sample_rate=16000)
    chunks = []
    frame_bytes = 480 * 2
    for offset in range(0, len(pcm), frame_bytes):
        chunks.append(hpf.process(pcm[offset : offset + frame_bytes]))
    vec = np.frombuffer(b"".join(chunks), dtype=np.int16)

    assert len(vec) == len(ref)
    max_diff = int(np.max(np.abs(vec.astype(np.int32) - ref.astype(np.int32))))
    assert max_diff <= 1


def test_memory_store_single_query_vector_reuse_and_wal_once(tmp_path):
    class CountingEmbedder:
        def __init__(self):
            self.query_calls = 0

        def encode_query(self, text: str):
            self.query_calls += 1
            return [0.1] * 384

        def encode_passage(self, text: str):
            return [0.1] * 384

    emb = CountingEmbedder()
    store = MemoryStore(data_dir=str(tmp_path), embedder=emb)
    try:
        assert store._wal_initialized is True
        store.remember("User prefers dark mode.", category="preference")
        hits1 = store.search("dark mode", limit=3, score_threshold=0.0)
        hits2 = store.search("dark mode", limit=3, score_threshold=0.0)
        assert len(hits1) == 1
        assert len(hits2) == 1
        # Cached query vector reused on second identical query
        assert emb.query_calls == 1

        # Explicit precomputed query_vector skips encode_query entirely
        vec = store.encode_query_cached("dark mode")
        hits3 = store.search("different query string", limit=3, score_threshold=0.0, query_vector=vec)
        assert len(hits3) == 1
        assert emb.query_calls == 1
    finally:
        store.close()


def test_assistant_modularization_line_reduction():
    repo_root = Path(__file__).resolve().parent.parent
    assistant_lines = len((repo_root / "hal9000_inside" / "assistant.py").read_text(encoding="utf-8").splitlines())
    turn_lines = len((repo_root / "hal9000_inside" / "turn_pipeline.py").read_text(encoding="utf-8").splitlines())
    ipc_lines = len((repo_root / "hal9000_inside" / "ipc_handlers.py").read_text(encoding="utf-8").splitlines())
    # Original baseline assistant.py was 3610 lines; must be reduced by at least 1/3 (<= 2406 lines)
    assert assistant_lines <= 2406
    assert turn_lines > 500
    assert ipc_lines > 300
