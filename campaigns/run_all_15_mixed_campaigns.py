import subprocess
import sys
import time
import json
from pathlib import Path

def sync_and_pack():
    print("\n[Snap] Syncing changes to snap_root and packing snap...")
    cmd1 = "rsync -av --delete hal9000_inside/ snap_root/hal9000_inside/"
    res1 = subprocess.run(cmd1, shell=True, check=True)
    cmd2 = "snap pack snap_root/ ."
    res2 = subprocess.run(cmd2, shell=True, check=True)
    print("[Snap] Rebuild complete: hal9000-inside_0.3.11_amd64.snap\n")

def get_latest_transcript(session_num: int):
    transcripts = list(Path("campaigns/transcripts").glob(f"session_15_mixed_{session_num}_*.json"))
    if not transcripts:
        return None
    transcripts.sort(key=lambda p: p.stat().st_mtime)
    return transcripts[-1]

def run_all(start_session=1, end_session=15):
    print("=" * 80)
    print("STARTING 15-SESSION CAMPAIGN (30 MINUTES EACH: TALK 10M -> SLEEP 15M -> TALK 5M)")
    print(f"Targeting Sessions {start_session} through {end_session}")
    print("=" * 80)

    summary_file = Path("campaigns/campaign_15_summary.json")
    all_summaries = {}
    if summary_file.exists():
        try:
            with open(summary_file, "r") as f:
                all_summaries = json.load(f)
        except Exception:
            all_summaries = {}

    for session_idx in range(start_session, end_session + 1):
        # Step 1: Pack snap before session
        sync_and_pack()

        # Step 2: Run session
        print(f"\n{'='*80}")
        print(f">>> EXECUTING CAMPAIGN SESSION {session_idx:02d}/15 <<<")
        print(f"{'='*80}\n")
        
        cmd_run = f"PYTHONPATH=. .venv/bin/python campaigns/run_15_mixed_sessions.py {session_idx}"
        res = subprocess.run(cmd_run, shell=True)
        if res.returncode != 0:
            print(f"\n[ERROR] Session {session_idx} failed with exit code {res.returncode}")
            sys.exit(res.returncode)

        # Step 3: Analyze session transcript
        latest_t = get_latest_transcript(session_idx)
        if latest_t and latest_t.exists():
            with open(latest_t, "r") as f:
                t_data = json.load(f)

            # Verification of criteria
            sleep_m = t_data.get("sleep_metrics", {})
            dreams = sleep_m.get("dreams", [])
            unique_dreams = set(dreams)
            dream_summary = sleep_m.get("dream_summary", "")
            filler_counts = t_data.get("filler_counts", {})
            total_fillers = sum(filler_counts.values())
            median_latency = t_data.get("median_latency_sec", 0.0)

            issues = []
            if len(unique_dreams) < len(dreams):
                issues.append(f"Repetitive dreams ({len(dreams) - len(unique_dreams)} duplicates)")
            if dream_summary.endswith("..."):
                issues.append("Truncated dream summary ending with '...'")
            if total_fillers > 5:
                issues.append(f"Elevated filler count: {total_fillers}")

            session_eval = {
                "session_num": session_idx,
                "topic": t_data.get("topic"),
                "total_duration_min": round(t_data.get("total_duration_sec", 0.0) / 60.0, 2),
                "median_latency_sec": round(median_latency, 2),
                "total_fillers": total_fillers,
                "filler_counts": filler_counts,
                "dreams_count": len(dreams),
                "dream_summary": dream_summary,
                "issues": issues,
                "status": "PASSED" if not issues else "FLAGGED",
            }

            all_summaries[f"session_{session_idx}"] = session_eval
            with open(summary_file, "w") as f:
                json.dump(all_summaries, f, indent=2)

            print(f"\n>>> SESSION {session_idx:02d}/15 SUMMARY REPORT <<<")
            print(f"Topic: {t_data.get('topic')}")
            print(f"Total Duration: {session_eval['total_duration_min']} minutes")
            print(f"Median Turn Latency: {session_eval['median_latency_sec']}s")
            print(f"Total Fillers: {session_eval['total_fillers']}")
            print(f"Dreams Generated: {session_eval['dreams_count']} (Unique: {len(unique_dreams)})")
            print(f"Final Dream Summary: \"{dream_summary}\"")
            print(f"Status: {session_eval['status']}")
            if issues:
                print(f"Issues to address: {issues}")
            print(f"{'='*80}\n")

        # Step 4: Rebuild snap for next session
        sync_and_pack()

    print("=" * 80)
    print("ALL 15 SESSIONS COMPLETED AND REBUILT!")
    print("=" * 80)

if __name__ == "__main__":
    start = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    end = int(sys.argv[2]) if len(sys.argv) > 2 else 15
    run_all(start, end)
