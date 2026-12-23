"""Real SQLite execution environment (standard library only).

Supports real snapshots, queries, non-idempotent inserts, idempotent refresh,
reversible undo, submit, fault injection, and interrupt/resume without duplicate writes.
"""
from __future__ import annotations

import json
import shutil
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from partner.common import (
    ALL_TOOLS,
    OPERATIONS,
    SUBMIT_OP,
    FaultRule,
    StepEvent,
    decode_action,
    encode_action,
    encode_step_features,
    sha256_bytes,
    sha256_file,
    sha256_json,
)

SLOT_KEYS: Tuple[str, str] = ("order_alpha", "order_beta")
ANCHOR_ROW: Tuple[str, str, int] = ("audit_anchor", "KEEP_UNCHANGED", 1)


def _dump_canonical_rows(db_path: Path) -> List[Tuple[str, str, int]]:
    conn = sqlite3.connect(str(db_path))
    try:
        cur = conn.execute("SELECT item_key, val, version FROM ledger ORDER BY item_key, id")
        return [(str(r[0]), str(r[1]), int(r[2])) for r in cur.fetchall()]
    finally:
        conn.close()


def _init_db(db_path: Path, initial_rows: List[Tuple[str, str, int]]) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            """
            CREATE TABLE ledger (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                item_key TEXT NOT NULL,
                val TEXT NOT NULL,
                version INTEGER NOT NULL
            )
            """
        )
        conn.executemany(
            "INSERT INTO ledger(item_key, val, version) VALUES (?, ?, ?)",
            initial_rows,
        )
        conn.commit()
    finally:
        conn.close()


@dataclass
class SqliteCaseSpec:
    case_id: str
    group_id: str
    budget: int
    # Target (val, version) for slots 0 and 1
    target_rows: Dict[str, Tuple[str, int]]
    # Initial rows present in ledger (ANCHOR_ROW is always included unless overridden)
    initial_rows: List[Tuple[str, str, int]]
    faults: List[FaultRule] = field(default_factory=list)


class SqliteEnv:
    """Stateful real-SQLite execution environment adhering to H0 unified interface."""

    TOOL_VERSION = "sqlite_adapter/0.1.0"

    def __init__(self, workdir: Path) -> None:
        self.workdir = Path(workdir)
        self.case: Optional[SqliteCaseSpec] = None
        self.initial_snapshot_dir: Optional[Path] = None
        self.active_db: Optional[Path] = None
        self.submitted_db: Optional[Path] = None
        self.budget: int = 0
        self.remaining: int = 0
        self.done: bool = False
        self.submitted: bool = False
        self.step_count: int = 0
        self.last_action_id: Optional[int] = None
        self.last_receipt: str = "none"
        self.history: List[Dict[str, Any]] = []
        # Per-slot undo stack storing prior (val, version) rows for that item_key
        self._undo_stacks: Dict[int, List[List[Tuple[str, int]]]] = {0: [], 1: []}

    def reset(self, case: SqliteCaseSpec) -> Dict[str, Any]:
        self.case = case
        if self.workdir.exists():
            shutil.rmtree(self.workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)

        self.initial_snapshot_dir = self.workdir / "initial_snapshot"
        self.initial_snapshot_dir.mkdir(parents=True, exist_ok=True)
        init_db = self.initial_snapshot_dir / "state.db"

        rows_with_anchor = list(case.initial_rows)
        if not any(r[0] == ANCHOR_ROW[0] for r in rows_with_anchor):
            rows_with_anchor.append(ANCHOR_ROW)
        _init_db(init_db, rows_with_anchor)

        goal_contract = {
            "slot_keys": list(SLOT_KEYS),
            "target_rows": {
                k: {"val": v[0], "version": v[1]} for k, v in case.target_rows.items()
            },
        }
        (self.initial_snapshot_dir / "goal_contract.json").write_text(
            json.dumps(goal_contract, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )

        self.active_db = self.workdir / "active" / "state.db"
        self.active_db.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(init_db, self.active_db)
        self.submitted_db = None

        self.budget = case.budget
        self.remaining = case.budget
        self.done = False
        self.submitted = False
        self.step_count = 0
        self.last_action_id = None
        self.last_receipt = "none"
        self.history = []
        self._undo_stacks = {0: [], 1: []}

        return self._public_reset_payload()

    def _public_reset_payload(self) -> Dict[str, Any]:
        assert self.case is not None
        return {
            "goal": {
                "kind": "sqlite_update",
                "target_rows": {
                    k: {"val": v[0], "version": v[1]}
                    for k, v in self.case.target_rows.items()
                },
                "description": "Ensure both target ledger keys exist exactly once with target value/version and no unrelated row changes, then submit.",
            },
            "objects": [
                {
                    "slot": 0,
                    "key": SLOT_KEYS[0],
                    "target_val": self.case.target_rows[SLOT_KEYS[0]][0],
                    "target_version": self.case.target_rows[SLOT_KEYS[0]][1],
                },
                {
                    "slot": 1,
                    "key": SLOT_KEYS[1],
                    "target_val": self.case.target_rows[SLOT_KEYS[1]][0],
                    "target_version": self.case.target_rows[SLOT_KEYS[1]][1],
                },
            ],
            "tools": list(ALL_TOOLS),
            "budget": self.budget,
            "observation": self.get_public_observation(),
        }

    def get_public_observation(self) -> Dict[str, Any]:
        return {
            "objects": list(SLOT_KEYS),
            "tools": list(ALL_TOOLS),
            "last_action_id": self.last_action_id,
            "last_receipt": self.last_receipt,
            "remaining": self.remaining,
            "initial_budget": self.budget,
            "done": self.done,
            "features_16": encode_step_features(
                self.last_action_id, self.last_receipt, self.remaining, self.budget
            ),
        }

    def _find_fault(self, step_idx: int, op: str, target: Optional[int]) -> Optional[FaultRule]:
        assert self.case is not None
        for f in self.case.faults:
            if f.step_index == step_idx and f.operation == op and f.target == target:
                return f
        return None

    def _get_slot_rows(self, key: str) -> List[Tuple[str, int]]:
        assert self.active_db is not None
        conn = sqlite3.connect(str(self.active_db))
        try:
            cur = conn.execute(
                "SELECT val, version FROM ledger WHERE item_key = ? ORDER BY id",
                (key,),
            )
            return [(str(r[0]), int(r[1])) for r in cur.fetchall()]
        finally:
            conn.close()

    def _inspect_slot(self, slot: int) -> str:
        assert self.case is not None
        key = SLOT_KEYS[slot]
        rows = self._get_slot_rows(key)
        target_val, target_ver = self.case.target_rows[key]
        if len(rows) == 1 and rows[0] == (target_val, target_ver):
            return "match"
        return "mismatch"

    def _apply_insert(self, slot: int, val: str, ver: int) -> None:
        """Non-idempotent real INSERT: calling twice creates a genuine duplicate row."""
        assert self.active_db is not None
        key = SLOT_KEYS[slot]
        prev = self._get_slot_rows(key)
        self._undo_stacks[slot].append(prev)
        conn = sqlite3.connect(str(self.active_db))
        try:
            conn.execute(
                "INSERT INTO ledger(item_key, val, version) VALUES (?, ?, ?)",
                (key, val, ver),
            )
            conn.commit()
        finally:
            conn.close()

    def _refresh_slot(self, slot: int, val: str, ver: int) -> None:
        """Idempotent authoritative resync for one slot."""
        assert self.active_db is not None
        key = SLOT_KEYS[slot]
        prev = self._get_slot_rows(key)
        self._undo_stacks[slot].append(prev)
        conn = sqlite3.connect(str(self.active_db))
        try:
            with conn:
                conn.execute("DELETE FROM ledger WHERE item_key = ?", (key,))
                conn.execute(
                    "INSERT INTO ledger(item_key, val, version) VALUES (?, ?, ?)",
                    (key, val, ver),
                )
        finally:
            conn.close()

    def _mutate_extraneous_row(self) -> None:
        assert self.active_db is not None
        conn = sqlite3.connect(str(self.active_db))
        try:
            with conn:
                conn.execute(
                    "UPDATE ledger SET val = 'CORRUPTED_ANCHOR' WHERE item_key = ?",
                    (ANCHOR_ROW[0],),
                )
        finally:
            conn.close()

    def step_action(self, action_id: int, step_index: Optional[int] = None) -> Dict[str, Any]:
        op, target = decode_action(action_id)
        return self.step(op, target=target, step_index=step_index)

    def step(
        self,
        operation: str,
        target: Optional[int] = None,
        args: Optional[Dict[str, Any]] = None,
        step_index: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Execute one tool operation. Supports idempotent resume via optional step_index."""
        assert self.case is not None and self.active_db is not None

        if step_index is not None and step_index < len(self.history):
            return dict(self.history[step_index])

        if self.done or self.remaining <= 0:
            evt = StepEvent(operation, target, "tool_error", 0, self.remaining, True)
            return {**evt.to_public_dict(), "observation": self.get_public_observation()}

        cur_step = self.step_count
        receipt = "tool_error"
        valid_action_id: Optional[int] = None

        invalid_args = bool(args and args.get("bad_arg"))
        if operation == SUBMIT_OP:
            if target is not None or invalid_args:
                receipt = "tool_error"
            else:
                valid_action_id = encode_action(SUBMIT_OP, None)
                receipt = self._do_submit()
        elif operation in OPERATIONS and target in (0, 1) and not invalid_args:
            valid_action_id = encode_action(operation, target)
            fault = self._find_fault(cur_step, operation, target)
            key = SLOT_KEYS[target]
            target_val, target_ver = self.case.target_rows[key]

            if operation == "inspect":
                if fault and fault.mode == "unconfirmed_receipt":
                    receipt = "none"
                else:
                    receipt = self._inspect_slot(target)
            elif operation == "apply":
                if fault:
                    if fault.mode == "applied_unconfirmed":
                        self._apply_insert(target, target_val, target_ver)
                        receipt = "none"
                    elif fault.mode == "not_applied_unconfirmed":
                        receipt = "none"
                    elif fault.mode == "not_applied_error":
                        receipt = "tool_error"
                    elif fault.mode == "wrong_value":
                        bad_val = str(fault.extra.get("val", "WRONG_VALUE"))
                        self._apply_insert(target, bad_val, target_ver)
                        receipt = fault.extra.get("receipt", "accepted")
                    elif fault.mode == "extraneous_mutate":
                        self._apply_insert(target, target_val, target_ver)
                        self._mutate_extraneous_row()
                        receipt = fault.extra.get("receipt", "accepted")
                    else:
                        receipt = "tool_error"
                else:
                    self._apply_insert(target, target_val, target_ver)
                    receipt = "accepted"
            elif operation == "undo":
                if not self._undo_stacks[target]:
                    receipt = "tool_error"
                else:
                    prev_rows = self._undo_stacks[target].pop()
                    conn = sqlite3.connect(str(self.active_db))
                    try:
                        with conn:
                            conn.execute("DELETE FROM ledger WHERE item_key = ?", (key,))
                            conn.executemany(
                                "INSERT INTO ledger(item_key, val, version) VALUES (?, ?, ?)",
                                [(key, v, ver) for (v, ver) in prev_rows],
                            )
                    finally:
                        conn.close()
                    receipt = "accepted"
            elif operation == "refresh":
                if fault and fault.mode == "unconfirmed_receipt":
                    self._refresh_slot(target, target_val, target_ver)
                    receipt = "none"
                else:
                    self._refresh_slot(target, target_val, target_ver)
                    receipt = "accepted"
        else:
            receipt = "tool_error"

        self.remaining -= 1
        self.step_count += 1
        self.last_action_id = valid_action_id
        self.last_receipt = receipt
        if self.submitted or self.remaining <= 0:
            self.done = True

        evt = StepEvent(
            operation=operation,
            target=target,
            receipt=receipt,
            cost=1,
            remaining=self.remaining,
            done=self.done,
        )
        out = {**evt.to_public_dict(), "observation": self.get_public_observation()}
        self.history.append(out)
        return dict(out)

    def _do_submit(self) -> str:
        assert self.active_db is not None
        out_dir = self.workdir / "submitted"
        out_dir.mkdir(parents=True, exist_ok=True)
        self.submitted_db = out_dir / "state.db"
        if self.submitted_db.exists():
            self.submitted_db.unlink()
        src = sqlite3.connect(str(self.active_db))
        dst = sqlite3.connect(str(self.submitted_db))
        try:
            src.backup(dst)
        finally:
            dst.close()
            src.close()
        self.submitted = True
        return "accepted"

    def submit(self, step_index: Optional[int] = None) -> Dict[str, Any]:
        return self.step(SUBMIT_OP, target=None, step_index=step_index)

    def native_idempotent_batch_and_submit(self) -> Tuple[Path, int]:
        """Native strong-rule comparison: idempotent batch upsert of both slots + submit (cost=2)."""
        assert self.case is not None and self.active_db is not None
        conn = sqlite3.connect(str(self.active_db))
        try:
            with conn:
                for key in SLOT_KEYS:
                    val, ver = self.case.target_rows[key]
                    conn.execute("DELETE FROM ledger WHERE item_key = ?", (key,))
                    conn.execute(
                        "INSERT INTO ledger(item_key, val, version) VALUES (?, ?, ?)",
                        (key, val, ver),
                    )
        finally:
            conn.close()
        self._do_submit()
        self.remaining = max(0, self.remaining - 2)
        self.done = True
        assert self.submitted_db is not None
        return self.submitted_db, 2

    def save_checkpoint(self, ckpt_path: Path) -> str:
        assert self.case is not None
        payload = {
            "budget": self.budget,
            "remaining": self.remaining,
            "done": self.done,
            "submitted": self.submitted,
            "step_count": self.step_count,
            "last_action_id": self.last_action_id,
            "last_receipt": self.last_receipt,
            "history": self.history,
            "submitted_db": str(self.submitted_db) if self.submitted_db else None,
        }
        raw = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8")
        ckpt_path.write_bytes(raw)
        return sha256_bytes(raw)

    def load_checkpoint(self, case: SqliteCaseSpec, ckpt_path: Path) -> None:
        payload = json.loads(ckpt_path.read_text(encoding="utf-8"))
        self.case = case
        self.initial_snapshot_dir = self.workdir / "initial_snapshot"
        self.active_db = self.workdir / "active" / "state.db"
        self.submitted_db = Path(payload["submitted_db"]) if payload["submitted_db"] else None
        self.budget = payload["budget"]
        self.remaining = payload["remaining"]
        self.done = payload["done"]
        self.submitted = payload["submitted"]
        self.step_count = payload["step_count"]
        self.last_action_id = payload["last_action_id"]
        self.last_receipt = payload["last_receipt"]
        self.history = list(payload["history"])
        self._undo_stacks = {0: [], 1: []}

    def get_artifact_info(self) -> Dict[str, Any]:
        init_db = (
            self.initial_snapshot_dir / "state.db"
            if self.initial_snapshot_dir
            else None
        )
        return {
            "initial_snapshot_dir": str(self.initial_snapshot_dir) if self.initial_snapshot_dir else None,
            "initial_db_canonical_sha256": (
                sha256_json(_dump_canonical_rows(init_db))
                if init_db and init_db.exists()
                else None
            ),
            "submitted_db": str(self.submitted_db) if self.submitted_db else None,
            "submitted_db_sha256": (
                sha256_file(self.submitted_db)
                if self.submitted_db and self.submitted_db.exists()
                else None
            ),
            "submitted_db_canonical_sha256": (
                sha256_json(_dump_canonical_rows(self.submitted_db))
                if self.submitted_db and self.submitted_db.exists()
                else None
            ),
        }
