"""Isolated SQLite database grader.

Reopens initial_snapshot/state.db and the submitted artifact state.db directly,
verifying target rows (missing, duplicate, wrong value/version) and ensuring
no unrelated rows were altered, without reading controller state or receipts.
"""
from __future__ import annotations

import json
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from partner.common import sha256_file, sha256_json


def _read_all_rows(db_path: Path) -> List[Tuple[str, str, int]]:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        cur = conn.execute("SELECT item_key, val, version FROM ledger ORDER BY item_key, id")
        return [(str(r[0]), str(r[1]), int(r[2])) for r in cur.fetchall()]
    finally:
        conn.close()


def grade_sqlite(initial_snapshot: Path, artifact: Optional[Path]) -> Dict[str, Any]:
    """Grade a submitted SQLite DB solely from initial_snapshot and the artifact DB."""
    snapshot_dir = Path(initial_snapshot)
    init_db = snapshot_dir / "state.db"
    contract_path = snapshot_dir / "goal_contract.json"
    if not init_db.exists() or not contract_path.exists():
        raise FileNotFoundError(f"Incomplete initial_snapshot at {snapshot_dir}")

    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    slot_keys: List[str] = list(contract["slot_keys"])
    target_rows: Dict[str, Dict[str, Any]] = dict(contract["target_rows"])

    if artifact is None or not Path(artifact).exists():
        return {
            "passed": False,
            "reasons": ["not_submitted"],
            "artifact_sha256": None,
            "canonical_db_sha256": None,
            "row_counts": {},
        }

    artifact_path = Path(artifact)
    art_hash = sha256_file(artifact_path)

    try:
        init_rows = _read_all_rows(init_db)
        final_rows = _read_all_rows(artifact_path)
    except sqlite3.DatabaseError as exc:
        return {
            "passed": False,
            "reasons": [f"corrupt_database:{type(exc).__name__}"],
            "artifact_sha256": art_hash,
            "canonical_db_sha256": None,
            "row_counts": {},
        }

    reasons: List[str] = []
    slot_set = set(slot_keys)
    by_key: Dict[str, List[Tuple[str, int]]] = {k: [] for k in slot_keys}
    for k, v, ver in final_rows:
        if k in by_key:
            by_key[k].append((v, ver))

    for key in slot_keys:
        expected = (str(target_rows[key]["val"]), int(target_rows[key]["version"]))
        found = by_key[key]
        if len(found) == 0:
            reasons.append(f"missing_row:{key}")
        elif len(found) > 1:
            reasons.append(f"duplicate_row:{key}:{len(found)}")
            if expected not in found:
                reasons.append(f"wrong_value_or_version:{key}")
        else:
            if found[0] != expected:
                reasons.append(f"wrong_value_or_version:{key}:{found[0]}!={expected}")

    # Check unrelated rows against initial snapshot
    init_other = Counter(r for r in init_rows if r[0] not in slot_set)
    final_other = Counter(r for r in final_rows if r[0] not in slot_set)
    if init_other != final_other:
        reasons.append("extraneous_row_change")

    row_counts = dict(sorted(Counter(r[0] for r in final_rows).items()))
    return {
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "artifact_sha256": art_hash,
        "canonical_db_sha256": sha256_json(final_rows),
        "row_counts": row_counts,
    }
