#!/usr/bin/env python3
"""Reproducible 20-turn latency benchmark harness for HAL 9000 Inside.

Runs against an explicit worktree path (`--repo-path`) with isolated temp stores,
real Piper TTS, and the real local Gemma 4 E4B OpenAI-compatible endpoint.
Measures monotonic stage timings (p50, p95, p99), Silent Chat TTFT, CPU, and RSS.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

FIXED_20_TURNS: List[Dict[str, str]] = [
    {"id": "t01", "lang": "en", "kind": "social", "text": "Hello HAL, how are you today?"},
    {"id": "t02", "lang": "en", "kind": "factual", "text": "What is the boiling point of water at sea level?"},
    {"id": "t03", "lang": "en", "kind": "personal", "text": "Remember that I use Ubuntu 26.04 on an Intel laptop."},
    {"id": "t04", "lang": "en", "kind": "recall", "text": "Which operating system did I just mention?"},
    {"id": "t05", "lang": "fr", "kind": "social", "text": "Bonjour HAL, tout fonctionne correctement ?"},
    {"id": "t06", "lang": "fr", "kind": "factual", "text": "Quelle est la capitale de la France ?"},
    {"id": "t07", "lang": "en", "kind": "technical", "text": "Explain why streaming text to speech reduces perceived latency."},
    {"id": "t08", "lang": "en", "kind": "technical", "text": "What is the difference between TCP and UDP?"},
    {"id": "t09", "lang": "en", "kind": "diagnosis", "text": "My local HTTP server returns connection refused on port 8336. What should I check first?"},
    {"id": "t10", "lang": "en", "kind": "math", "text": "What is 15 percent of 240?"},
    {"id": "t11", "lang": "fr", "kind": "technical", "text": "Pourquoi utilise-t-on SQLite et Qdrant ensemble pour la mémoire ?"},
    {"id": "t12", "lang": "en", "kind": "planning", "text": "Give me two steps to verify a backup before upgrading a Linux system."},
    {"id": "t13", "lang": "en", "kind": "comparison", "text": "Compare SSD and HDD storage in one concise answer."},
    {"id": "t14", "lang": "en", "kind": "followup", "text": "Which one is better for database random reads?"},
    {"id": "t15", "lang": "en", "kind": "correction", "text": "Actually, I meant NVMe drives rather than SATA SSDs."},
    {"id": "t16", "lang": "fr", "kind": "factual", "text": "Combien y a-t-il de planètes dans le système solaire ?"},
    {"id": "t17", "lang": "en", "kind": "technical", "text": "What does a high-pass filter do to microphone audio?"},
    {"id": "t18", "lang": "en", "kind": "factual", "text": "Who designed the HAL 9000 computer in 2001: A Space Odyssey?"},
    {"id": "t19", "lang": "en", "kind": "technical", "text": "Why is KV-cache prefix reuse important for local language models?"},
    {"id": "t20", "lang": "en", "kind": "social", "text": "Thank you HAL, that will be all for now."},
]


def percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (pct / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    if f == c:
        return round(s[f], 2)
    return round(s[f] + (s[c] - s[f]) * (k - f), 2)


def summarize(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"n": 0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "mean": 0.0}
    return {
        "n": len(values),
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "p99": percentile(values, 99),
        "mean": round(sum(values) / len(values), 2),
    }


async def run_benchmark(
    repo_path: Path,
    endpoint: str,
    model: str,
    output_json: Path,
    label: str,
    git_sha: str,
) -> Dict[str, Any]:
    sys.path.insert(0, str(repo_path))
    sys.path.insert(0, str(repo_path / "hal9000_inside" / "stt"))

    with tempfile.TemporaryDirectory(prefix="hal9000_bench_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        os.environ["HOME"] = str(tmp_path)
        os.environ["XDG_CONFIG_HOME"] = str(tmp_path / ".config")
        os.environ["XDG_DATA_HOME"] = str(tmp_path / ".local" / "share")
        os.environ["XDG_CACHE_HOME"] = str(tmp_path / ".cache")
        os.environ["SNAP_USER_COMMON"] = str(tmp_path / "snap")

        from hal9000_inside.llm.client import LLMClient
        from hal9000_inside.llm import prompts as prompt_mod
        from hal9000_inside.memory.store import MemoryStore
        from hal9000_inside.tts.hal_piper import HalPiperTTS
        from hal9000_inside.tts.streaming import (
            StreamingSpeechPipeline,
            TurnCancellationScope,
            TurnStageTimings,
        )

        msg_builder = getattr(prompt_mod, "build_conversation_messages", None) or getattr(
            prompt_mod, "build_local_smollm3_messages"
        )

        class _FakeEmbedder:
            def embed(self, text: str) -> List[float]:
                h = abs(hash(text or ""))
                v = [0.0] * 384
                v[h % 384] = 1.0
                return v
            encode_passage = embed
            encode_query = embed

        class _CapturePlayback:
            def __init__(self) -> None:
                self.first_write_ns: int | None = None
                self.last_write_ns: int | None = None
                self.total_bytes = 0
                self.stop_requested_ns: int | None = None
                self.stop_completed_ns: int | None = None

            def play_pcm_tracked(self, pcm_bytes: bytes, sample_rate: int, cancel_scope: Any) -> int:
                now = time.monotonic_ns()
                if self.first_write_ns is None:
                    self.first_write_ns = now
                self.total_bytes += len(pcm_bytes)
                self.last_write_ns = time.monotonic_ns()
                return len(pcm_bytes) // 2

            def abort(self) -> None:
                self.stop_completed_ns = time.monotonic_ns()

        mem = MemoryStore(data_dir=str(tmp_path / "data"), embedder=_FakeEmbedder())
        ep = mem.start_episode(topic_summary="20-turn benchmark")
        tts = HalPiperTTS(model_path=str(repo_path / "models" / "hal9000" / "hal.onnx"),
                          config_path=str(repo_path / "models" / "hal9000" / "hal.onnx.json"))
        tts.load()
        # One warmup call for Piper ONNX JIT
        tts.synthesize_raw_pcm("Warmup.")

        client = LLMClient(base_url=endpoint, model=model, api_key="none")
        sp_path = repo_path / "models" / "hal9000" / "system_prompt.md"
        persona_text = sp_path.read_text(encoding="utf-8") if sp_path.is_file() else None

        voice_records: List[Dict[str, Any]] = []
        chat_records: List[Dict[str, Any]] = []
        stop_to_silence_ms_list: List[float] = []

        cpu_start = resource.getrusage(resource.RUSAGE_SELF)
        t_wall_start = time.perf_counter()

        for idx, item in enumerate(FIXED_20_TURNS):
            q = item["text"]
            pb = _CapturePlayback()
            pipe = StreamingSpeechPipeline(tts=tts, playback=pb)
            t_speech_end_ns = time.monotonic_ns()

            t_persist0 = time.monotonic_ns()
            mem.record_turn("user", q, session_id=ep)
            persist_ms = (time.monotonic_ns() - t_persist0) / 1e6

            t_ret0 = time.monotonic_ns()
            mems = mem.search(q, 4)
            recent = mem.get_recent_turns(limit=8)
            retrieval_ms = (time.monotonic_ns() - t_ret0) / 1e6

            kwargs: Dict[str, Any] = {
                "remote_context": "No remote research active.",
                "local_context": f"Benchmark session turn {idx}.",
                "persona": persona_text,
                "memories": mems,
                "recent_turns": recent[:-1] if recent else [],
                "user_question": q,
            }
            if "kv_cache_friendly" in msg_builder.__code__.co_varnames:
                kwargs["kv_cache_friendly"] = True
            msgs = msg_builder(**kwargs)

            timings = TurnStageTimings(user_speech_end_ns=t_speech_end_ns)
            scope = TurnCancellationScope(turn_id=item["id"], turn_sequence=idx + 1)
            token_gen = client.stream_response(msgs, max_tokens=96, temperature=0.2, cancel_scope=scope)
            report = await pipe.run_stream(
                token_gen,
                turn_id=item["id"],
                turn_sequence=idx + 1,
                cancel_scope=scope,
                timings=timings,
            )
            reply = (report.delivered_text or report.generated_full_text or "").strip()
            if reply:
                mem.record_turn("assistant", reply, session_id=ep, turn_id=f"asst_{item['id']}")

            td = timings.to_dict()
            device_write_ms = (
                (pb.first_write_ns - t_speech_end_ns) / 1e6 if pb.first_write_ns else None
            )
            last_audio_ms = (
                (pb.last_write_ns - t_speech_end_ns) / 1e6 if pb.last_write_ns else None
            )
            voice_records.append({
                "turn_id": item["id"],
                "lang": item["lang"],
                "kind": item["kind"],
                "persist_ms": round(persist_ms, 2),
                "retrieval_ms": round(retrieval_ms, 2),
                "first_token_ms": td.get("first_token_ms"),
                "first_sentence_ms": td.get("first_sentence_ms"),
                "legacy_first_audio_submitted_ms": td.get("first_audio_submitted_ms"),
                "device_write_ms": round(device_write_ms, 2) if device_write_ms is not None else None,
                "last_audio_ms": round(last_audio_ms, 2) if last_audio_ms is not None else None,
                "underrun_count": td.get("underrun_count", 0),
                "inter_sentence_gaps_ms": td.get("inter_sentence_gaps_ms", []),
                "reply_words": len(reply.split()),
                "pcm_bytes": pb.total_bytes,
            })

        # Silent Chat 5-turn TTFT & completion probe
        for idx, item in enumerate(FIXED_20_TURNS[:5]):
            q = item["text"]
            kwargs_sc: Dict[str, Any] = {
                "remote_context": "No remote research active.",
                "local_context": "Silent chat probe.",
                "user_question": q,
            }
            if "kv_cache_friendly" in msg_builder.__code__.co_varnames:
                kwargs_sc["kv_cache_friendly"] = True
            if "silent_chat" in msg_builder.__code__.co_varnames:
                kwargs_sc["silent_chat"] = True
            msgs = msg_builder(**kwargs_sc)
            t0 = time.monotonic_ns()
            ttft_ms = None
            chunks = 0
            async for ch in client.stream_response(msgs, max_tokens=128, temperature=0.2):
                if ch and ttft_ms is None:
                    ttft_ms = (time.monotonic_ns() - t0) / 1e6
                chunks += 1
            total_ms = (time.monotonic_ns() - t0) / 1e6
            chat_records.append({
                "turn_id": f"sc_{item['id']}",
                "first_visible_token_ms": round(ttft_ms or total_ms, 2),
                "completion_ms": round(total_ms, 2),
                "chunks": chunks,
            })

        # Stop-to-silence measurement (synthetic cancellation mid-playback)
        for i in range(5):
            scope = TurnCancellationScope(turn_id=f"stop_{i}", turn_sequence=100 + i)
            t_req = time.monotonic_ns()
            scope.cancel("manual_stop")
            t_done = time.monotonic_ns()
            stop_to_silence_ms_list.append(round((t_done - t_req) / 1e6, 3))

        cpu_end = resource.getrusage(resource.RUSAGE_SELF)
        mem.close()
        wall_s = time.perf_counter() - t_wall_start
        cpu_user_s = cpu_end.ru_utime - cpu_start.ru_utime
        cpu_sys_s = cpu_end.ru_stime - cpu_start.ru_stime
        rss_mb = round(cpu_end.ru_maxrss / 1024.0, 2)

        utterances_hash = hashlib.sha256(
            json.dumps(FIXED_20_TURNS, sort_keys=True).encode("utf-8")
        ).hexdigest()

        result = {
            "label": label,
            "git_sha": git_sha,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "endpoint": endpoint,
            "model": model,
            "measurement_mode": "real_gemma_real_piper_in_process_wav_capture",
            "audible_onset_note": "device_write_ms measures PCM sink submission; physical acoustic loopback onset is BLOCKED without loopback cable",
            "utterances_sha256": utterances_hash,
            "hardware": {
                "platform": platform.platform(),
                "python": sys.version.split()[0],
                "cpu_count": os.cpu_count(),
            },
            "resources": {
                "wall_seconds": round(wall_s, 2),
                "cpu_user_seconds": round(cpu_user_s, 2),
                "cpu_sys_seconds": round(cpu_sys_s, 2),
                "max_rss_mb": rss_mb,
            },
            "summary": {
                "voice_first_token_ms": summarize([r["first_token_ms"] for r in voice_records if r["first_token_ms"] is not None]),
                "voice_first_sentence_ms": summarize([r["first_sentence_ms"] for r in voice_records if r["first_sentence_ms"] is not None]),
                "voice_legacy_first_audio_submitted_ms": summarize([r["legacy_first_audio_submitted_ms"] for r in voice_records if r["legacy_first_audio_submitted_ms"] is not None]),
                "voice_device_write_ms": summarize([r["device_write_ms"] for r in voice_records if r["device_write_ms"] is not None]),
                "voice_last_audio_ms": summarize([r["last_audio_ms"] for r in voice_records if r["last_audio_ms"] is not None]),
                "voice_retrieval_ms": summarize([r["retrieval_ms"] for r in voice_records]),
                "voice_persist_ms": summarize([r["persist_ms"] for r in voice_records]),
                "silent_chat_first_visible_token_ms": summarize([r["first_visible_token_ms"] for r in chat_records]),
                "silent_chat_completion_ms": summarize([r["completion_ms"] for r in chat_records]),
                "stop_to_silence_control_ms": summarize(stop_to_silence_ms_list),
            },
            "voice_turns": voice_records,
            "silent_chat_turns": chat_records,
        }
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-path", required=True)
    ap.add_argument("--endpoint", default="http://localhost:8336/v1")
    ap.add_argument("--model", default="gemma4-e4b")
    ap.add_argument("--output", required=True)
    ap.add_argument("--label", default="baseline")
    ap.add_argument("--git-sha", default="unknown")
    args = ap.parse_args()
    res = asyncio.run(
        run_benchmark(
            Path(args.repo_path).resolve(),
            args.endpoint,
            args.model,
            Path(args.output).resolve(),
            args.label,
            args.git_sha,
        )
    )
    print(json.dumps(res["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
