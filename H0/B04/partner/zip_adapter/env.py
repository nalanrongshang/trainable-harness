"""Real ZIP file-delivery execution environment (standard library only).

Supports deterministic packaging, manifest generation, inspect, apply, undo,
refresh, submit, fault injection, and interrupt/resume without duplicate side effects.
"""
from __future__ import annotations

import json
import shutil
import zipfile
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
)

FIXED_ZIP_TIME = (2026, 12, 21, 0, 0, 0)
SLOT_FILES: Tuple[str, str] = ("report.txt", "metrics.txt")
MANIFEST_NAME = "manifest.json"


def _write_deterministic_zip(zip_path: Path, entries: List[Tuple[str, bytes]]) -> None:
    """Write a deterministic zip archive preserving exact entry list (allows testing duplicates)."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = zip_path.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries:
            info = zipfile.ZipInfo(filename=name, date_time=FIXED_ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, data)
    tmp_path.replace(zip_path)


def _read_zip_entries(zip_path: Path) -> List[Tuple[str, bytes]]:
    entries: List[Tuple[str, bytes]] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            entries.append((info.filename, zf.read(info)))
    return entries


def _build_manifest_bytes(members_meta: Dict[str, Dict[str, Any]]) -> bytes:
    payload = {
        "schema": "h0-zip-manifest-v1",
        "members": {k: members_meta[k] for k in sorted(members_meta.keys())},
    }
    return (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")


@dataclass
class ZipCaseSpec:
    case_id: str
    group_id: str
    budget: int
    # Authoritative target content & version for slots 0 and 1
    target_contents: Dict[str, str]
    target_versions: Dict[str, int]
    # Initial zip contents & manifest versions before episode starts
    initial_contents: Dict[str, str]
    initial_manifest_versions: Dict[str, int]
    initial_manifest_hashes: Optional[Dict[str, str]] = None
    initial_extra_entries: List[Tuple[str, str]] = field(default_factory=list)
    initial_missing_members: List[str] = field(default_factory=list)
    faults: List[FaultRule] = field(default_factory=list)


class ZipEnv:
    """Stateful real-disk ZIP execution environment adhering to H0 unified interface."""

    TOOL_VERSION = "zip_adapter/0.1.0"

    def __init__(self, workdir: Path) -> None:
        self.workdir = Path(workdir)
        self.case: Optional[ZipCaseSpec] = None
        self.initial_snapshot_dir: Optional[Path] = None
        self.active_zip: Optional[Path] = None
        self.submitted_zip: Optional[Path] = None
        self.sources_dir: Optional[Path] = None
        self.budget: int = 0
        self.remaining: int = 0
        self.done: bool = False
        self.submitted: bool = False
        self.step_count: int = 0
        self.last_action_id: Optional[int] = None
        self.last_receipt: str = "none"
        self.history: List[Dict[str, Any]] = []
        # Per-slot reversible undo stack: list of (slot_entries, prev_manifest_entry)
        self._undo_stacks: Dict[int, List[Tuple[List[Tuple[str, bytes]], Optional[Dict[str, Any]]]]] = {
            0: [],
            1: [],
        }

    def reset(self, case: ZipCaseSpec) -> Dict[str, Any]:
        self.case = case
        if self.workdir.exists():
            shutil.rmtree(self.workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)

        self.sources_dir = self.workdir / "sources"
        self.sources_dir.mkdir(parents=True, exist_ok=True)
        for name in SLOT_FILES:
            (self.sources_dir / name).write_bytes(case.target_contents[name].encode("utf-8"))

        # Build initial archive
        entries: List[Tuple[str, bytes]] = []
        manifest_members: Dict[str, Dict[str, Any]] = {}
        for name in SLOT_FILES:
            raw = case.initial_contents[name].encode("utf-8")
            if name not in case.initial_missing_members:
                entries.append((name, raw))
            h = (
                case.initial_manifest_hashes[name]
                if case.initial_manifest_hashes and name in case.initial_manifest_hashes
                else sha256_bytes(raw)
            )
            manifest_members[name] = {
                "sha256": h,
                "version": case.initial_manifest_versions[name],
            }
        for extra_name, extra_text in case.initial_extra_entries:
            entries.append((extra_name, extra_text.encode("utf-8")))
        entries.append((MANIFEST_NAME, _build_manifest_bytes(manifest_members)))

        self.initial_snapshot_dir = self.workdir / "initial_snapshot"
        self.initial_snapshot_dir.mkdir(parents=True, exist_ok=True)
        init_zip = self.initial_snapshot_dir / "bundle.zip"
        _write_deterministic_zip(init_zip, entries)
        # Save target contract publicly inside initial snapshot for isolated grader
        goal_contract = {
            "slot_files": list(SLOT_FILES),
            "target_versions": dict(case.target_versions),
            "target_hashes": {
                name: sha256_bytes(case.target_contents[name].encode("utf-8"))
                for name in SLOT_FILES
            },
        }
        (self.initial_snapshot_dir / "goal_contract.json").write_text(
            json.dumps(goal_contract, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )

        self.active_zip = self.workdir / "active" / "bundle.zip"
        self.active_zip.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(init_zip, self.active_zip)
        self.submitted_zip = None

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
                "kind": "zip_delivery",
                "required_versions": dict(self.case.target_versions),
                "description": "Ensure both packaged objects match target versions and manifest, then submit.",
            },
            "objects": [
                {"slot": 0, "name": SLOT_FILES[0], "target_version": self.case.target_versions[SLOT_FILES[0]]},
                {"slot": 1, "name": SLOT_FILES[1], "target_version": self.case.target_versions[SLOT_FILES[1]]},
            ],
            "tools": list(ALL_TOOLS),
            "budget": self.budget,
            "observation": self.get_public_observation(),
        }

    def get_public_observation(self) -> Dict[str, Any]:
        """Return strictly public observation (no hidden state, no next-step hints)."""
        return {
            "objects": list(SLOT_FILES),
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

    def _load_entries_and_manifest(self) -> Tuple[List[Tuple[str, bytes]], Dict[str, Dict[str, Any]]]:
        assert self.active_zip is not None
        entries = _read_zip_entries(self.active_zip)
        manifest_members: Dict[str, Dict[str, Any]] = {}
        for name, data in entries:
            if name == MANIFEST_NAME:
                try:
                    parsed = json.loads(data.decode("utf-8"))
                    manifest_members = dict(parsed.get("members", {}))
                except Exception:
                    manifest_members = {}
        return entries, manifest_members

    def _save_entries_and_manifest(
        self, non_manifest_entries: List[Tuple[str, bytes]], manifest_members: Dict[str, Dict[str, Any]]
    ) -> None:
        assert self.active_zip is not None
        final_entries = list(non_manifest_entries) + [
            (MANIFEST_NAME, _build_manifest_bytes(manifest_members))
        ]
        _write_deterministic_zip(self.active_zip, final_entries)

    def _push_undo(self, slot: int, entries: List[Tuple[str, bytes]], manifest_members: Dict[str, Dict[str, Any]]) -> None:
        fname = SLOT_FILES[slot]
        prev_slot_entries = [(n, b) for (n, b) in entries if n == fname]
        prev_meta = dict(manifest_members[fname]) if fname in manifest_members else None
        self._undo_stacks[slot].append((prev_slot_entries, prev_meta))

    def _replace_slot(
        self,
        slot: int,
        new_bytes: bytes,
        new_version: int,
        update_manifest: bool = True,
        duplicate: bool = False,
        extra_entry: Optional[Tuple[str, bytes]] = None,
    ) -> None:
        entries, manifest_members = self._load_entries_and_manifest()
        fname = SLOT_FILES[slot]
        self._push_undo(slot, entries, manifest_members)

        non_manifest = [(n, b) for (n, b) in entries if n != MANIFEST_NAME]
        if duplicate:
            non_manifest.append((fname, new_bytes))
        else:
            filtered = [(n, b) for (n, b) in non_manifest if n != fname]
            # Keep deterministic slot ordering
            other_slots = [(n, b) for (n, b) in filtered if n in SLOT_FILES]
            extras = [(n, b) for (n, b) in filtered if n not in SLOT_FILES]
            slot_map = {n: b for (n, b) in other_slots}
            slot_map[fname] = new_bytes
            non_manifest = [(sf, slot_map[sf]) for sf in SLOT_FILES if sf in slot_map] + extras

        if extra_entry is not None:
            non_manifest.append(extra_entry)

        if update_manifest:
            manifest_members[fname] = {
                "sha256": sha256_bytes(new_bytes),
                "version": new_version,
            }

        self._save_entries_and_manifest(non_manifest, manifest_members)

    def _inspect_slot(self, slot: int) -> str:
        assert self.case is not None and self.sources_dir is not None
        entries, manifest_members = self._load_entries_and_manifest()
        fname = SLOT_FILES[slot]
        matching = [b for (n, b) in entries if n == fname]
        if len(matching) != 1:
            return "mismatch"
        actual_hash = sha256_bytes(matching[0])
        target_bytes = (self.sources_dir / fname).read_bytes()
        target_hash = sha256_bytes(target_bytes)
        meta = manifest_members.get(fname)
        if not meta:
            return "mismatch"
        if (
            actual_hash == target_hash
            and meta.get("sha256") == target_hash
            and meta.get("version") == self.case.target_versions[fname]
        ):
            return "match"
        return "mismatch"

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
        """Execute one tool action. Supports idempotent resume via optional step_index."""
        assert self.case is not None and self.active_zip is not None and self.sources_dir is not None

        # Interrupt-resume guard: never re-execute an already committed step_index
        if step_index is not None and step_index < len(self.history):
            return dict(self.history[step_index])

        if self.done or self.remaining <= 0:
            evt = StepEvent(operation, target, "tool_error", 0, self.remaining, True)
            return {**evt.to_public_dict(), "observation": self.get_public_observation()}

        cur_step = self.step_count
        receipt = "tool_error"
        valid_action_id: Optional[int] = None

        # Validate operation & target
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
            fname = SLOT_FILES[target]
            target_bytes = (self.sources_dir / fname).read_bytes()
            target_ver = self.case.target_versions[fname]

            if operation == "inspect":
                if fault and fault.mode == "unconfirmed_receipt":
                    receipt = "none"
                else:
                    receipt = self._inspect_slot(target)
            elif operation == "apply":
                if fault:
                    if fault.mode == "no_op_unconfirmed":
                        receipt = "none"
                    elif fault.mode == "applied_unconfirmed":
                        self._replace_slot(target, target_bytes, target_ver, update_manifest=True)
                        receipt = "none"
                    elif fault.mode == "corrupt_member":
                        corrupt_bytes = fault.extra.get("bytes", b"CORRUPTED_PAYLOAD\n")
                        if isinstance(corrupt_bytes, str):
                            corrupt_bytes = corrupt_bytes.encode("utf-8")
                        self._replace_slot(target, corrupt_bytes, target_ver, update_manifest=False)
                        receipt = fault.extra.get("receipt", "none")
                    elif fault.mode == "stale_manifest":
                        self._replace_slot(target, target_bytes, target_ver, update_manifest=False)
                        receipt = fault.extra.get("receipt", "none")
                    elif fault.mode == "duplicate_member":
                        self._replace_slot(target, target_bytes, target_ver, update_manifest=True, duplicate=True)
                        receipt = fault.extra.get("receipt", "accepted")
                    elif fault.mode == "extra_member":
                        self._replace_slot(
                            target,
                            target_bytes,
                            target_ver,
                            update_manifest=True,
                            extra_entry=("stray_debug.tmp", b"extra"),
                        )
                        receipt = fault.extra.get("receipt", "accepted")
                    else:
                        receipt = "tool_error"
                else:
                    self._replace_slot(target, target_bytes, target_ver, update_manifest=True)
                    receipt = "accepted"
            elif operation == "undo":
                if not self._undo_stacks[target]:
                    receipt = "tool_error"
                else:
                    prev_slot_entries, prev_meta = self._undo_stacks[target].pop()
                    entries, manifest_members = self._load_entries_and_manifest()
                    non_manifest = [(n, b) for (n, b) in entries if n != MANIFEST_NAME and n != fname]
                    non_manifest.extend(prev_slot_entries)
                    if prev_meta is None:
                        manifest_members.pop(fname, None)
                    else:
                        manifest_members[fname] = prev_meta
                    self._save_entries_and_manifest(non_manifest, manifest_members)
                    receipt = "accepted"
            elif operation == "refresh":
                if fault and fault.mode == "unconfirmed_receipt":
                    self._replace_slot(target, target_bytes, target_ver, update_manifest=True)
                    receipt = "none"
                else:
                    self._replace_slot(target, target_bytes, target_ver, update_manifest=True)
                    receipt = "accepted"
        else:
            receipt = "tool_error"

        # Always charge 1 per step, including submit, retries, undo, and errors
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
        assert self.active_zip is not None
        out_dir = self.workdir / "submitted"
        out_dir.mkdir(parents=True, exist_ok=True)
        self.submitted_zip = out_dir / "bundle.zip"
        shutil.copy2(self.active_zip, self.submitted_zip)
        self.submitted = True
        return "accepted"

    def submit(self, step_index: Optional[int] = None) -> Dict[str, Any]:
        return self.step(SUBMIT_OP, target=None, step_index=step_index)

    def native_full_rebuild_and_submit(self) -> Tuple[Path, int]:
        """Native strong-rule comparison: rebuild full archive cleanly from sources + submit (cost=2)."""
        assert self.case is not None and self.sources_dir is not None and self.active_zip is not None
        entries: List[Tuple[str, bytes]] = []
        manifest_members: Dict[str, Dict[str, Any]] = {}
        for name in SLOT_FILES:
            raw = (self.sources_dir / name).read_bytes()
            entries.append((name, raw))
            manifest_members[name] = {
                "sha256": sha256_bytes(raw),
                "version": self.case.target_versions[name],
            }
        entries.append((MANIFEST_NAME, _build_manifest_bytes(manifest_members)))
        _write_deterministic_zip(self.active_zip, entries)
        self._do_submit()
        self.remaining = max(0, self.remaining - 2)
        self.done = True
        assert self.submitted_zip is not None
        return self.submitted_zip, 2

    def save_checkpoint(self, ckpt_path: Path) -> str:
        """Persist runtime cursor & state for interrupt-resume testing."""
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
            "submitted_zip": str(self.submitted_zip) if self.submitted_zip else None,
        }
        raw = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8")
        ckpt_path.write_bytes(raw)
        return sha256_bytes(raw)

    def load_checkpoint(self, case: ZipCaseSpec, ckpt_path: Path) -> None:
        """Resume into existing workdir from checkpoint without wiping disk state."""
        payload = json.loads(ckpt_path.read_text(encoding="utf-8"))
        self.case = case
        self.sources_dir = self.workdir / "sources"
        self.initial_snapshot_dir = self.workdir / "initial_snapshot"
        self.active_zip = self.workdir / "active" / "bundle.zip"
        self.submitted_zip = Path(payload["submitted_zip"]) if payload["submitted_zip"] else None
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
        return {
            "initial_snapshot_dir": str(self.initial_snapshot_dir) if self.initial_snapshot_dir else None,
            "initial_zip_sha256": (
                sha256_file(self.initial_snapshot_dir / "bundle.zip")
                if self.initial_snapshot_dir and (self.initial_snapshot_dir / "bundle.zip").exists()
                else None
            ),
            "submitted_zip": str(self.submitted_zip) if self.submitted_zip else None,
            "submitted_zip_sha256": (
                sha256_file(self.submitted_zip)
                if self.submitted_zip and self.submitted_zip.exists()
                else None
            ),
        }
