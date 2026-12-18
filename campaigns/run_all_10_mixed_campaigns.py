import subprocess
import sys
import time

def sync_and_pack():
    print("\n[Snap] Syncing changes to snap_root and packing snap...")
    cmd1 = "rsync -av --delete hal9000_inside/ snap_root/hal9000_inside/"
    res1 = subprocess.run(cmd1, shell=True, check=True)
    cmd2 = "snap pack snap_root/ ."
    res2 = subprocess.run(cmd2, shell=True, check=True)
    print("[Snap] Rebuild complete: hal9000-inside_0.3.11_amd64.snap\n")

def run_all():
    print("======================================================================")
    print("STARTING 10-SESSION CAMPAIGN (6 MINUTES EACH: TALK 2M -> SLEEP 3M -> TALK 1M)")
    print("======================================================================")

    for session_idx in range(1, 11):
        # Step 1: Pack snap before session
        sync_and_pack()

        # Step 2: Run session
        print(f"\n>>> EXECUTING SESSION {session_idx}/10 <<<")
        cmd_run = f"PYTHONPATH=. .venv/bin/python campaigns/run_10_mixed_sessions.py {session_idx}"
        res = subprocess.run(cmd_run, shell=True)
        if res.returncode != 0:
            print(f"[ERROR] Session {session_idx} failed with exit code {res.returncode}")
            sys.exit(res.returncode)

        print(f"\n>>> SESSION {session_idx}/10 SUCCEEDED <<<\n")

    # Final build after session 10
    sync_and_pack()
    print("======================================================================")
    print("ALL 10 SESSIONS SUCCESSFULLY COMPLETED AND VALIDATED!")
    print("======================================================================")

if __name__ == "__main__":
    run_all()
