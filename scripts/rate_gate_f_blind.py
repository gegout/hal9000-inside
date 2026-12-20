#!/usr/bin/env python3
"""Interactive blind human rating tool for Gate F 4-way A/B/C/D answer comparison.

Randomizes the display order of systems A (v0.9.0 baseline), B (Run E rules),
C (Run F learned classifier), and D (Run F hybrid) and conceals system identities
until all ratings are saved.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List


def main() -> None:
    parser = argparse.ArgumentParser(description="Blind human rater for Gate F A/B/C/D answers.")
    parser.add_argument("--candidates", required=True, help="JSON file with list of {id, prompt, answers: {A,B,C,D}}.")
    parser.add_argument("--output", required=True, help="Output JSON file for recorded blind ratings.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    items: List[Dict[str, Any]] = json.loads(Path(args.candidates).read_text(encoding="utf-8"))
    rng = random.Random(args.seed)
    results: List[Dict[str, Any]] = []

    for idx, item in enumerate(items, start=1):
        print(f"\n=== Prompt {idx}/{len(items)}: {item['prompt']} ===")
        keys = ["A", "B", "C", "D"]
        rng.shuffle(keys)
        scores: Dict[str, float] = {}
        for slot, sys_key in enumerate(keys, start=1):
            print(f"\n[Candidate {slot}]:\n{item['answers'].get(sys_key, '')}")
            while True:
                raw = input(f"Score Candidate {slot} (0-5): ").strip()
                try:
                    val = float(raw)
                    if 0.0 <= val <= 5.0:
                        scores[sys_key] = val
                        break
                except ValueError:
                    pass
                print("Enter a number between 0 and 5.")
        results.append({"id": item.get("id", idx), "scores": scores})

    Path(args.output).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved {len(results)} blind ratings to {args.output}")


if __name__ == "__main__":
    main()
