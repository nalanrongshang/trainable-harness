"""Shared H0 protocol definitions, action encoding, feature encoding, and hashing helpers."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

OPERATIONS: Tuple[str, ...] = ("inspect", "apply", "undo", "refresh")
SUBMIT_OP: str = "submit"
ALL_TOOLS: Tuple[str, ...] = OPERATIONS + (SUBMIT_OP,)
NUM_SLOTS: int = 2
NUM_ACTIONS: int = len(OPERATIONS) * NUM_SLOTS + 1  # 9 (0..7 + 8=submit)

RECEIPTS: Tuple[str, ...] = ("none", "match", "mismatch", "tool_error", "accepted")
RECEIPT_TO_IDX: Dict[str, int] = {r: i for i, r in enumerate(RECEIPTS)}


def decode_action(action_id: int) -> Tuple[str, Optional[int]]:
    """Decode unified action id 0..8 into (operation, target_slot)."""
    if not isinstance(action_id, int) or action_id < 0 or action_id >= NUM_ACTIONS:
        raise ValueError(f"Invalid action_id: {action_id}")
    if action_id == NUM_ACTIONS - 1:
        return SUBMIT_OP, None
    return OPERATIONS[action_id // NUM_SLOTS], action_id % NUM_SLOTS


def encode_action(operation: str, target: Optional[int]) -> int:
    """Encode (operation, target_slot) into unified action id 0..8."""
    if operation == SUBMIT_OP:
        if target is not None:
            raise ValueError("submit does not take a target")
        return NUM_ACTIONS - 1
    if operation not in OPERATIONS:
        raise ValueError(f"Unknown operation: {operation}")
    if target not in (0, 1):
        raise ValueError(f"Invalid target slot: {target}")
    return OPERATIONS.index(operation) * NUM_SLOTS + target


def encode_step_features(
    last_action_id: Optional[int],
    last_receipt: str,
    remaining: int,
    initial_budget: int,
) -> List[float]:
    """Encode public decision-point input into the 16-dim controller prototype vector.

    Layout per 接口与回传.md:
      [0:9]   one-hot of last action (all zeros before first action)
      [9:14]  one-hot of last public receipt (none, match, mismatch, tool_error, accepted)
      [14]    remaining / initial_budget
      [15]    initial_budget / 16.0
    """
    vec = [0.0] * 16
    if last_action_id is not None:
        if 0 <= last_action_id < NUM_ACTIONS:
            vec[last_action_id] = 1.0
    if last_receipt not in RECEIPT_TO_IDX:
        raise ValueError(f"Unknown public receipt: {last_receipt}")
    vec[9 + RECEIPT_TO_IDX[last_receipt]] = 1.0
    vec[14] = (float(remaining) / float(initial_budget)) if initial_budget > 0 else 0.0
    vec[15] = float(initial_budget) / 16.0
    return vec


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_json(obj: Any) -> str:
    return sha256_bytes(canonical_json(obj).encode("utf-8"))


@dataclass
class StepEvent:
    operation: str
    target: Optional[int]
    receipt: str
    cost: int
    remaining: int
    done: bool

    def to_public_dict(self) -> Dict[str, Any]:
        return {
            "operation": self.operation,
            "target": self.target,
            "receipt": self.receipt,
            "cost": self.cost,
            "remaining": self.remaining,
            "done": self.done,
        }


@dataclass
class FaultRule:
    """Private fault injection rule applied only inside the environment runtime.

    Never exposed in public observations or receipts.
    """
    step_index: int  # 0-based step number
    operation: str
    target: Optional[int]
    mode: str
    extra: Dict[str, Any] = field(default_factory=dict)
