"""Run E1 machine-readable traceability matrix validator & Run F1 L01-L10 latency gate unit tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
MATRIX_PATH = REPO_ROOT / "tests" / "traceability_matrix_e1.json"

REQUIRED_E2_IDS = (
    [f"D{i:02d}" for i in range(1, 19)]
    + [f"K{i:02d}" for i in range(1, 17)]
    + [f"M{i:02d}" for i in range(1, 21)]
    + [f"V{i:02d}" for i in range(1, 19)]
    + [f"R{i:02d}" for i in range(1, 21)]
)
REQUIRED_F1_IDS = [f"L{i:02d}" for i in range(1, 11)]
REQUIRED_FIELDS = (
    "test_id",
    "principle",
    "risk",
    "code_owner",
    "setup",
    "input",
    "expected_result",
    "failure_assertion",
    "mode",
    "build",
    "seed",
    "test_node",
    "evidence_path",
    "observed_result",
)


def evaluate_latency_gate(
    bq: Optional[float],
    cq: Optional[float],
    upper_bound_e: Optional[float],
    *,
    missed_required_reply: bool = False,
) -> str:
    """Strict Run F1 2% latency gate decision function."""
    if missed_required_reply:
        return "FAIL"
    if bq is None or cq is None or upper_bound_e is None:
        return "BLOCKED"
    if bq == 0.0:
        return "PASS" if (cq == 0.0 and upper_bound_e <= 0.0) else "FAIL"
    excess = cq - 1.02 * bq
    if excess > 0.0:
        return "FAIL"
    if upper_bound_e > 0.0:
        return "BLOCKED"
    return "PASS"


def test_e1_traceability_matrix_completeness_and_bindings():
    assert MATRIX_PATH.is_file(), "Missing E1 traceability matrix"
    data = json.loads(MATRIX_PATH.read_text(encoding="utf-8"))
    rows = data.get("rows", [])
    assert len(rows) == 102, f"Expected 92 E2 + 10 F1 = 102 rows, got {len(rows)}"

    seen_ids = [r["test_id"] for r in rows]
    assert len(seen_ids) == len(set(seen_ids)), "Duplicate test_id in traceability matrix"

    missing_e2 = set(REQUIRED_E2_IDS) - set(seen_ids)
    missing_f1 = set(REQUIRED_F1_IDS) - set(seen_ids)
    assert not missing_e2, f"Missing E2 test families: {sorted(missing_e2)}"
    assert not missing_f1, f"Missing F1 gate tests: {sorted(missing_f1)}"

    for row in rows:
        for field in REQUIRED_FIELDS:
            assert row.get(field) not in (None, ""), f"Row {row['test_id']} missing field {field}"
        owner_path = REPO_ROOT / row["code_owner"]
        test_path = REPO_ROOT / row["test_node"]
        assert owner_path.exists(), f"Row {row['test_id']} unbound code_owner: {row['code_owner']}"
        assert test_path.exists(), f"Row {row['test_id']} unbound test_node: {row['test_node']}"


@pytest.mark.parametrize(
    "gate_id,bq,cq,ub,missed,expected",
    [
        ("L01", 500.0, 490.0, -10.0, False, "PASS"),
        ("L02", 500.0, 510.0, 0.0, False, "PASS"),
        ("L03", 500.0, 510.01, 1.0, False, "FAIL"),
        ("L04", 500.0, 508.0, 2.0, False, "BLOCKED"),
        ("L05", 0.0, 0.0, 0.0, False, "PASS"),
        ("L06", 0.0, 1.0, 1.0, False, "FAIL"),
        ("L07a", 500.0, None, None, False, "BLOCKED"),
        ("L07b", 500.0, None, None, True, "FAIL"),
        ("L08", 500.0, 515.0, 8.0, False, "FAIL"),
        ("L09", 500.0, 505.0, None, False, "BLOCKED"),
        ("L10", 500.0, 512.0, 4.0, False, "FAIL"),
    ],
)
def test_f1_mandatory_latency_gates(gate_id, bq, cq, ub, missed, expected):
    assert evaluate_latency_gate(bq, cq, ub, missed_required_reply=missed) == expected
