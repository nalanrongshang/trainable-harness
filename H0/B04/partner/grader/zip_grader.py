"""Isolated ZIP artifact grader.

Reopens the real submitted .zip archive on disk and evaluates it strictly against
initial_snapshot/goal_contract.json without reading any controller state or receipts.
"""
from __future__ import annotations

import json
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

from partner.common import sha256_bytes, sha256_file

MANIFEST_NAME = "manifest.json"


def grade_zip(initial_snapshot: Path, artifact: Optional[Path]) -> Dict[str, Any]:
    """Grade a submitted ZIP artifact solely from initial_snapshot and the artifact file."""
    snapshot_dir = Path(initial_snapshot)
    contract_path = snapshot_dir / "goal_contract.json"
    if not contract_path.exists():
        raise FileNotFoundError(f"Missing goal_contract.json in {snapshot_dir}")
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    slot_files: List[str] = list(contract["slot_files"])
    target_versions: Dict[str, int] = dict(contract["target_versions"])
    target_hashes: Dict[str, str] = dict(contract["target_hashes"])

    reasons: List[str] = []
    if artifact is None or not Path(artifact).exists():
        return {
            "passed": False,
            "reasons": ["not_submitted"],
            "artifact_sha256": None,
            "member_counts": {},
        }

    artifact_path = Path(artifact)
    art_hash = sha256_file(artifact_path)

    try:
        with zipfile.ZipFile(artifact_path, "r") as zf:
            bad = zf.testzip()
            if bad is not None:
                return {
                    "passed": False,
                    "reasons": [f"crc_corrupt:{bad}"],
                    "artifact_sha256": art_hash,
                    "member_counts": {},
                }
            infos = zf.infolist()
            names = [info.filename for info in infos]
            counts = Counter(names)
            entries = [(info.filename, zf.read(info)) for info in infos]
    except zipfile.BadZipFile:
        return {
            "passed": False,
            "reasons": ["corrupt_archive"],
            "artifact_sha256": art_hash,
            "member_counts": {},
        }

    allowed = set(slot_files) | {MANIFEST_NAME}
    for name in sorted(counts.keys()):
        if name not in allowed:
            reasons.append(f"extra_member:{name}")

    # Check manifest
    manifest_data: Optional[Dict[str, Any]] = None
    if counts.get(MANIFEST_NAME, 0) == 0:
        reasons.append("missing_manifest")
    elif counts[MANIFEST_NAME] > 1:
        reasons.append("duplicate_manifest")
    else:
        raw_manifest = [b for (n, b) in entries if n == MANIFEST_NAME][0]
        try:
            manifest_data = json.loads(raw_manifest.decode("utf-8"))
        except Exception:
            reasons.append("corrupt_manifest_json")

    manifest_members = (
        manifest_data.get("members", {})
        if isinstance(manifest_data, dict) and isinstance(manifest_data.get("members"), dict)
        else {}
    )

    if manifest_data is not None:
        extra_manifest_keys = sorted(set(manifest_members.keys()) - set(slot_files))
        for ek in extra_manifest_keys:
            reasons.append(f"extra_manifest_entry:{ek}")

    # Check each required member
    for fname in slot_files:
        c = counts.get(fname, 0)
        if c == 0:
            reasons.append(f"missing_member:{fname}")
            continue
        if c > 1:
            reasons.append(f"duplicate_member:{fname}:{c}")

        # Inspect content of all occurrences (if duplicated, still check content)
        member_bytes = [b for (n, b) in entries if n == fname][0]
        actual_hash = sha256_bytes(member_bytes)
        expected_hash = target_hashes[fname]
        expected_ver = target_versions[fname]

        if actual_hash != expected_hash:
            reasons.append(f"content_mismatch_or_corrupt:{fname}")

        meta = manifest_members.get(fname)
        if not isinstance(meta, dict):
            reasons.append(f"missing_manifest_entry:{fname}")
        else:
            if meta.get("sha256") != actual_hash:
                reasons.append(f"manifest_hash_mismatch:{fname}")
            if meta.get("sha256") != expected_hash:
                reasons.append(f"manifest_stale_hash:{fname}")
            if meta.get("version") != expected_ver:
                reasons.append(f"stale_manifest_version:{fname}:{meta.get('version')}!={expected_ver}")

    return {
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "artifact_sha256": art_hash,
        "member_counts": dict(sorted(counts.items())),
    }
