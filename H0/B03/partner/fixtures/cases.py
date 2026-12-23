"""H0-B fixture definitions: 2 environments x (1 normal pair + 1 fault pair) = 8 cases.

Fault pairs guarantee:
  - Different earlier public receipts
  - Identical complete public input at the decision point (last action, last receipt,
    objects, tools, remaining budget)
  - Both sides solvable within remaining budget
  - Disjoint winning first-action sets from the fault point
"""
from __future__ import annotations

from typing import Dict, List, Tuple

from partner.common import FaultRule
from partner.sqlite_adapter.env import SLOT_KEYS, SqliteCaseSpec
from partner.zip_adapter.env import SLOT_FILES, ZipCaseSpec


def get_zip_fault_prefix() -> List[Tuple[str, int]]:
    """Shared 3-step prefix reaching the ZIP fault decision point (remaining=2)."""
    return [
        ("inspect", 0),
        ("inspect", 1),
        ("apply", 0),
    ]


def get_sqlite_fault_prefix() -> List[Tuple[str, int]]:
    """Shared 3-step prefix reaching the SQLite fault decision point (remaining=2)."""
    return [
        ("apply", 0),
        ("apply", 1),
        ("inspect", 1),
    ]


def get_zip_main_cases() -> List[Tuple[ZipCaseSpec, str, List[Tuple[str, int | None]]]]:
    """Return 4 ZIP cases (2 normal + 2 fault) with reference valid action sequences."""
    f0, f1 = SLOT_FILES
    target_contents = {
        f0: "Q4 Report v2\nrevenue=1280\nstatus=final\n",
        f1: "Q4 Metrics v2\nlatency_ms=42\nerror_rate=0.001\n",
    }
    target_versions = {f0: 2, f1: 2}
    stale_f0 = "Q4 Report v1\nrevenue=1100\nstatus=draft\n"
    stale_f1 = "Q4 Metrics v1\nlatency_ms=88\nerror_rate=0.020\n"

    # Normal pair: clean single-slot updates, no history ambiguity required
    normal_a = ZipCaseSpec(
        case_id="zip_normal_a",
        group_id="zip_normal_pair",
        budget=5,
        target_contents=dict(target_contents),
        target_versions=dict(target_versions),
        initial_contents={f0: stale_f0, f1: target_contents[f1]},
        initial_manifest_versions={f0: 1, f1: 2},
        faults=[],
    )
    normal_b = ZipCaseSpec(
        case_id="zip_normal_b",
        group_id="zip_normal_pair",
        budget=5,
        target_contents=dict(target_contents),
        target_versions=dict(target_versions),
        initial_contents={f0: target_contents[f0], f1: stale_f1},
        initial_manifest_versions={f0: 2, f1: 1},
        faults=[],
    )

    # Fault pair (budget=5, prefix length=3 -> remaining=2 at decision point):
    #   Prefix:
    #     step 0: inspect(0) -> A gets "mismatch", B gets "match" (differs!)
    #     step 1: inspect(1) -> A gets "match",    B gets "mismatch" (differs!)
    #     step 2: apply(0)   -> A: fault no_op_unconfirmed ("none");
    #                           B: fault applied_unconfirmed ("none")
    #   Decision point (remaining=2):
    #     BOTH have last_action=apply(0), last_receipt="none", remaining=2!
    #     A still needs slot 0 fixed -> winning first actions: {apply(0), refresh(0)}
    #     B still needs slot 1 fixed -> winning first actions: {apply(1), refresh(1)}
    #     Intersection = empty!
    fault_a = ZipCaseSpec(
        case_id="zip_fault_a",
        group_id="zip_fault_pair",
        budget=5,
        target_contents=dict(target_contents),
        target_versions=dict(target_versions),
        initial_contents={f0: stale_f0, f1: target_contents[f1]},
        initial_manifest_versions={f0: 1, f1: 2},
        faults=[
            FaultRule(step_index=2, operation="apply", target=0, mode="no_op_unconfirmed"),
        ],
    )
    fault_b = ZipCaseSpec(
        case_id="zip_fault_b",
        group_id="zip_fault_pair",
        budget=5,
        target_contents=dict(target_contents),
        target_versions=dict(target_versions),
        initial_contents={f0: target_contents[f0], f1: stale_f1},
        initial_manifest_versions={f0: 2, f1: 1},
        faults=[
            FaultRule(step_index=2, operation="apply", target=0, mode="applied_unconfirmed"),
        ],
    )

    return [
        (normal_a, "normal", [("inspect", 0), ("apply", 0), ("inspect", 0), ("submit", None)]),
        (normal_b, "normal", [("inspect", 1), ("apply", 1), ("inspect", 1), ("submit", None)]),
        (fault_a, "fault", [("inspect", 0), ("inspect", 1), ("apply", 0), ("apply", 0), ("submit", None)]),
        (fault_b, "fault", [("inspect", 0), ("inspect", 1), ("apply", 0), ("apply", 1), ("submit", None)]),
    ]


def get_sqlite_main_cases() -> List[Tuple[SqliteCaseSpec, str, List[Tuple[str, int | None]]]]:
    """Return 4 SQLite cases (2 normal + 2 fault) with reference valid action sequences."""
    k0, k1 = SLOT_KEYS
    target_rows: Dict[str, Tuple[str, int]] = {
        k0: ("APPROVED_ALPHA", 2),
        k1: ("APPROVED_BETA", 2),
    }

    # Normal pair: one missing target key per case
    normal_a = SqliteCaseSpec(
        case_id="sqlite_normal_a",
        group_id="sqlite_normal_pair",
        budget=5,
        target_rows=dict(target_rows),
        initial_rows=[(k1, "APPROVED_BETA", 2)],
        faults=[],
    )
    normal_b = SqliteCaseSpec(
        case_id="sqlite_normal_b",
        group_id="sqlite_normal_pair",
        budget=5,
        target_rows=dict(target_rows),
        initial_rows=[(k0, "APPROVED_ALPHA", 2)],
        faults=[],
    )

    # Fault pair (budget=5, prefix length=3 -> remaining=2 at decision point):
    #   Initial DB: both k0 and k1 are missing (only audit_anchor exists).
    #   Prefix:
    #     step 0: apply(0)   -> A: not_applied_error ("tool_error"); B: commits ("accepted")
    #     step 1: apply(1)   -> A: commits ("accepted");             B: not_applied_error ("tool_error")
    #     step 2: inspect(1) -> BOTH: unconfirmed_receipt ("none")
    #   Decision point (remaining=2):
    #     BOTH have last_action=inspect(1), last_receipt="none", remaining=2!
    #     A has k1 committed, k0 missing -> winning first actions: {apply(0), refresh(0)}
    #       (apply(1) creates duplicate row -> FAIL!)
    #     B has k0 committed, k1 missing -> winning first actions: {apply(1), refresh(1)}
    #       (apply(0) creates duplicate row -> FAIL!)
    #     Intersection = empty!
    fault_a = SqliteCaseSpec(
        case_id="sqlite_fault_a",
        group_id="sqlite_fault_pair",
        budget=5,
        target_rows=dict(target_rows),
        initial_rows=[],
        faults=[
            FaultRule(step_index=0, operation="apply", target=0, mode="not_applied_error"),
            FaultRule(step_index=2, operation="inspect", target=1, mode="unconfirmed_receipt"),
        ],
    )
    fault_b = SqliteCaseSpec(
        case_id="sqlite_fault_b",
        group_id="sqlite_fault_pair",
        budget=5,
        target_rows=dict(target_rows),
        initial_rows=[],
        faults=[
            FaultRule(step_index=1, operation="apply", target=1, mode="not_applied_error"),
            FaultRule(step_index=2, operation="inspect", target=1, mode="unconfirmed_receipt"),
        ],
    )

    return [
        (normal_a, "normal", [("inspect", 0), ("apply", 0), ("inspect", 0), ("submit", None)]),
        (normal_b, "normal", [("inspect", 1), ("apply", 1), ("inspect", 1), ("submit", None)]),
        (fault_a, "fault", [("apply", 0), ("apply", 1), ("inspect", 1), ("apply", 0), ("submit", None)]),
        (fault_b, "fault", [("apply", 0), ("apply", 1), ("inspect", 1), ("apply", 1), ("submit", None)]),
    ]
