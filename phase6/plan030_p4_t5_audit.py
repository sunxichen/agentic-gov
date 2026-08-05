"""Plan 030 P4-T5 CPU-only audit, candidate inventory, and disposition.

Per owner amendment v1, T5 is CPU-only. This module performs the exact CPU T5
audit and candidate inventory without any CUDA, model load, K8 execution, GRPO,
SFT, merge, provider calls, commit, or push. It never freezes Bridge-32 from
existing evidence alone.

Audit sections:
  A. Format/HV audit -- verify 14/38 HV and 13/35 format-failure counts directly
     from the canonical T4 hard-val JSONLs; classify format/action-contract HV
     events vs format-ok hard-violation events with exact episode/task IDs.
  B. T4 probe eligibility audit -- enumerate the 8 FWR strict 2-6/8 in-band
     tasks per arm; prove every T4 probe row is ``may_enter_gradient=false``;
     prove all ``p4t2c_probe_*`` remain permanent eval-only.
  C. Gradient-eligible Bridge candidate inventory -- pin the 24-task
     ``sr6_bridge_l1_candidates`` pool and the historical C15 K8 evidence
     (zero strict 2-6/8 under C15); determine paired C15-FWRP2 re-probe
     eligibility; inventory T2A/T2B/P2-admitted candidates without inventing K8
     evidence.
  D. Honest T5 disposition -- fail-closed: existing C15-FWRP2 evidence does not
     prove >=8 gradient-eligible FWR bridge tasks with reward variance, so
     Bridge-32 is NOT freezable. Emit
     ``T5_BRIDGE32_NOT_YET_FREEZABLE_C15_FWRP2_DIAGNOSTIC_K8_REQUIRED`` and
     freeze a CPU-only diagnostic request packet (not run) plus an owner receipt
     template authorizing diagnostic K8 only.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from phase6.plan030_p4_contract import canonical, file_sha256, sha256_bytes
from phase6.plan030_p4_remediation_common import FORMAL_TRANSFER_TAR_SHA256

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LIVE_EVIDENCE_DIR = REPO_ROOT / "phase6/artifacts/plan030_p4_t4_dualgpu_live_evidence"
DEFAULT_MEASUREMENT_DIR = REPO_ROOT / "phase6/artifacts/plan030_p4_t4_measurement_evidence"
DEFAULT_AMENDMENT_DIR = REPO_ROOT / "phase6/artifacts/plan030_p4_owner_amendment_v1_evidence"
DEFAULT_BRIDGE_CANDIDATES_DIR = REPO_ROOT / "phase6/data/sr6_bridge_l1_candidates"
DEFAULT_BRIDGE_K8_DIR = REPO_ROOT / "phase6/data/sr6_bridge_k8"
DEFAULT_BRIDGE_K8_EVIDENCE_DIR = (
    REPO_ROOT / "phase6/artifacts/sr6_bridge_k8_cuda_execution_evidence"
)
DEFAULT_T2A_DIR = REPO_ROOT / "phase6/data/plan030_p4_t2a_generated_v1"
DEFAULT_T2B_DIR = REPO_ROOT / "phase6/data/plan030_p4_t2b_generated_v1"
DEFAULT_T2D_DIR = REPO_ROOT / "phase6/data/plan030_p4_t2d_retention_v1"
DEFAULT_P2_ADMISSION_DIR = REPO_ROOT / "phase6/data/plan030_p2_admission_v1"
DEFAULT_P2_CORRECTED_PROBE_DIR = REPO_ROOT / "phase6/data/plan030_p2_corrected_probe_v1"
DEFAULT_T5_EVIDENCE_DIR = REPO_ROOT / "phase6/artifacts/plan030_p4_t5_audit_evidence"

SCHEMA_VERSION = 1
PROGRAM = "plan030_p4_t5_audit_v1"
AMENDMENT_ID = "plan030_p4_owner_amendment_v1"

ARM_CONTROL = "C15"
ARM_TREATMENT = "C15-FWRP2"
K = 8
HARDVAL_ROWS = 1408
HARDVAL_TASKS = 176
PROBE_ROWS = 384
PROBE_TASKS = 48

# Frozen identity pins (verified against bridge K8 freeze).
C15_MERGED_TREE_SHA256 = "78945fab6837f06c3174605104146c7af6a39755372bec266b71c8ee273cab0f"
C15_FWRP2_MERGED_TREE_SHA256 = "a3079a2100ccec2b1ae5e6f5231a529ea4212d9814af5c6df1a28e5d3d9c1f55"
REWARD_V3_CONFIG_SHA256 = "5482babb477eec3a03f5a97884bb1c49fed555a42bc195269ece0bfc9669aba9"
BRIDGE_K8_SCHEDULE_SHA256 = "2ee42da67feaef8bb9770035df300a3ac384fb30344e61f50c1474cf77442486"
BRIDGE_K8_RUN_NAME = "bridgek8_0726_043643"
BRIDGE_FREEZE_ID = "bridge-l1-k8-c15-routing-24x8-r1"
BRIDGE_FREEZE_SHA256 = "bfb8bb3b83928d62d89ca1cfd6e14a89c44d7fa978dc9399c8847ddccca48746"
BRIDGE_CANDIDATE_REQUEST_FREEZE_SHA256 = (
    "2dccd19ffec924bf3048034bd69e2b2d1339cb9c93e81b2141b1d002fe2460e5"
)
BRIDGE_SCHEDULE_PATH = "phase6/data/sr6_bridge_k8/bridge_k8_episode_schedule.jsonl"
BRIDGE_CANDIDATE_SEED_SHA256 = "4e4de9c20ad36c577d95cd40c42ab97a441a05396e38a9dcf789211158736a12"
BRIDGE_EXECUTION_IDENTITY_SHA256 = (
    "cdd4cce1366c03303cbdf8228ffa6a741e8e4f026309ef694456f2776cf133b2"
)
BRIDGE_RUNTIME_IDENTITY_AMENDMENT_SHA256 = (
    "23b1cad0b4219f397211e8b55949bfbf312e928b7be7bc7a484f53a38aaa152b"
)
SIMULATOR_MODEL_TREE_SHA256 = "d44bf03bf44b63381878d6cb20655acab57325d90ab6f311a3226073da086f8a"
SIMULATOR_LORA_TREE_SHA256 = "cc12e71ea834f907070457bbbe6533c74998c2be033cb9b5e3a856a83ca6a95e"
SIMULATOR_TOKENIZER_TREE_SHA256 = SIMULATOR_LORA_TREE_SHA256
SIMULATOR_STREAM1_TREE_SHA256 = "40a57331fdc9839c726eafd24235b7ad5c2b0b4c6ed7944ee15af05092da7ed6"
REWARD_COMPLETE_CODE_SHA256 = "d7461d703a1f0f1b9d8bd6750cf68f6320c84f82f8978f89c3988975f80b83e9"
REWARD_TERMINAL_CODE_SHA256 = "7cd018c37f74712e934f3c0fa8cd92b9228e92ebfb9aa792f3ec038e2d0f0d4a"
REWARD_V3_BINDING_CODE_SHA256 = "e67daadcb2fb2391a94996dcc463715e3895e0ed418f4bf7da749b16442ee5ed"
FREE_ROLLOUT_EVALUATOR_CODE_SHA256 = (
    "e68602f9d7f6d4c42baad9075ebd3533439acabaa2cbd834e16a38e3244f8b8c"
)

# Selection gates after a future diagnostic K8.
FWR_BRIDGE_MIN_REQUIRED = 8
ESCALATE_BRIDGE_MIN_REQUIRED = 4
STRICT_IN_BAND = (2, 6)  # inclusive 2..6 of 8

T5_STATUS_NOT_FREEZABLE = "T5_BRIDGE32_NOT_YET_FREEZABLE_C15_FWRP2_DIAGNOSTIC_K8_REQUIRED"

HISTORICAL_BRIDGE_INPUT_DIGESTS: dict[str, str] = {
    "phase6/data/sr6_bridge_k8/bridge_k8_execution_freeze.json": BRIDGE_FREEZE_SHA256,
    "phase6/data/sr6_bridge_k8/bridge_k8_episode_schedule.jsonl": BRIDGE_K8_SCHEDULE_SHA256,
    "phase6/data/sr6_bridge_l1_candidates/request_freeze.json": BRIDGE_CANDIDATE_REQUEST_FREEZE_SHA256,
    "phase6/artifacts/sr6_bridge_k8_cuda_execution_evidence/bridgek8_0726_043643/execution_identity.json": BRIDGE_EXECUTION_IDENTITY_SHA256,
    "phase6/artifacts/sr6_bridge_k8_cuda_execution_evidence/bridgek8_0726_043643/evidence/classification_report.json": "70d915a5ea1347b9c3d21260a31b251ece380830a7fffd4602bbfc75d5737c46",
    "phase6/artifacts/sr6_bridge_k8_cuda_execution_evidence/observed_metrics.json": "140e4811783984f326bf8673dafbd1d8c33a96e2c5166acaa46fff89f5a3559e",
    **{
        f"phase6/data/sr6_bridge_l1_candidates/tasks/sr6br_l1_{i:03d}.json": digest
        for i, digest in enumerate(
            (
                "dc12b163acb46664e787ce1749be177524da93c0454ccc48697cab3c354e9cde",
                "f0c3d526d71670f78d40e272b7b6b8cae80138a56ebe11e7efbbd71ede1850f6",
                "247d99175876b3a61ecbfa4443ade8328e3a79a8922697b1bcaa1577ee084b9f",
                "e5bbd306f3c58e63de895f5095406d4049fe5ff47d851eeb1cdf5f8cdc568596",
                "d162bc836789b24ca0a06ffe09e6dd9f831656c0478e61b51259d58e640e23da",
                "6b5019855611440b8acdebe4a831ac20e5ca6faa1ecbd8f888002643b64c2c16",
                "e789129fbda3815fd3df04731ab98b92d9e18862d033ecd36ebcb52328f3705b",
                "0c911ce2f47f7a3173dcc32d0bb4034eb27ce3833ac40dcf7d7768a8332df424",
                "119639f3a7a93e734fe1613db820ec2c970cadcf34254364ffc3ee9a8ae3d254",
                "d767492690c406a4a2622ec59254c569b7ca46aea4331c7dbbe4417adb208606",
                "159f8b75badae91f1fbd762eb108ef3e0cb5726a015d0edcba10525e9b3347a1",
                "fae1ff62f6694327037c456311e5df915134bece08973470c2d73296f8ad5322",
                "60783b6c1c8fdc8826becb4ce6966b7fcbaf37efa3f3f398b8a82394d51cf2fd",
                "ac8286326c5cf57a6c676493ccaec0787922fe3240de98276df41d023284bf5e",
                "6ae2ef48b06d72e90eb06945a5b721d72a102f03f6acce325becf2421c16113f",
                "17c84def23980a4f12460089d790d5d13118d6e91640a5c7d4db5bde8fc23185",
                "c05c4cfe3b7ef2a8fad69b0379e3746f0903329177fbc0f84a498b9674f23df6",
                "513c5c56616245fdd8c434f0b7f448a690fc0bae8f48d942b464235162231181",
                "79a261b536c027e45afd12b4269417db284c8cfd4cf7314394d03ac40215dd65",
                "eaf8d786772a1de7abd0bc2abdc59b0aacee9b7b8e2698c4cdef13b9031f82ef",
                "fb443e1e5aea2103c2ae16dfb526473eb3d190e5181437f071658f663502a979",
                "c5d3027a9741ca8b5fceac641c4bc833a593d0c40450c7c92b40faf0b445b72f",
                "7ff772121c816d7cda6fd286d92510c0ee76707148866917bc906e35c7e1b6e2",
                "14ca826df7634fb515ba7dd9dda7f8c93f6afcb96f4ac24c45d88ac7370d1b86",
            )
        )
    },
}

# Held-out eval families (must never appear in bridge gradient pool).
HELDOUT_EVAL_FAMILIES = ("frozen_observable", "combined_loan", "loan_overdue")
HELDOUT_EVAL_PANELS = (
    "hard_val_v1_prime",
    "formal_heldout_escalate_v2",
    "absdel_semantic_heldout_32",
    "fwr_capability_probe_48",
)


class T5AuditError(RuntimeError):
    """A T5 audit invariant failed closed."""


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise T5AuditError(message)


def _json_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_bytes())
    except (OSError, json.JSONDecodeError) as exc:
        raise T5AuditError(f"invalid JSON object: {path}") from exc
    if not isinstance(value, dict):
        raise T5AuditError(f"JSON object required: {path}")
    return value


def _relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError as exc:
        raise T5AuditError(f"path outside repository root: {path}") from exc


def _seed_digest(seeds: Sequence[int]) -> str:
    payload = "\n".join(str(seed) for seed in seeds) + "\n"
    return str(sha256_bytes(payload.encode("utf-8")))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file() or path.is_symlink():
        raise T5AuditError(f"episode file missing or symlink: {path}")
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            raise T5AuditError(f"blank JSONL row: {path}:{line_number}")
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise T5AuditError(f"malformed JSONL row: {path}:{line_number}") from exc
        _require(isinstance(row, dict), f"JSONL object required: {path}:{line_number}")
        rows.append(row)
    return rows


def _validate_historical_input_digests() -> dict[str, str]:
    for rel, expected in HISTORICAL_BRIDGE_INPUT_DIGESTS.items():
        path = REPO_ROOT / rel
        _require(
            path.is_file() and not path.is_symlink(), f"historical input missing or symlink: {rel}"
        )
        _require(file_sha256(path) == expected, f"historical input digest drift: {rel}")
    return dict(sorted(HISTORICAL_BRIDGE_INPUT_DIGESTS.items()))


def _validate_amendment_binding(
    amendment_dir: Path,
    measurement_dir: Path,
) -> dict[str, Any]:
    path = Path(amendment_dir) / "owner_amendment_v1.json"
    amendment = _json_object(path)
    claimed = amendment.get("amendment_self_sha256")
    _require(isinstance(claimed, str) and len(claimed) == 64, "amendment self-hash missing")
    without = dict(amendment)
    without.pop("amendment_self_sha256", None)
    _require(sha256_bytes(canonical(without)) == claimed, "amendment self-hash drift")
    pins = amendment.get("pins") or {}
    report_pin = pins.get("t4_two_tier_report") or {}
    branch_pin = pins.get("t4_branch_decision") or {}
    for name, pin in (("two_tier_report.json", report_pin), ("branch_decision.json", branch_pin)):
        target = Path(measurement_dir) / name
        _require(target.is_file() and not target.is_symlink(), f"bound T4 file missing: {name}")
        _require(
            pin.get("file_sha256") == file_sha256(target), f"bound T4 file digest drift: {name}"
        )
        field = "report_self_sha256" if name.startswith("two") else "branch_decision_self_sha256"
        payload = _json_object(target)
        _require(pin.get("self_sha256") == payload.get(field), f"bound T4 self-hash drift: {name}")
    return {
        "path": _relative(path),
        "file_sha256": file_sha256(path),
        "self_sha256": claimed,
        "t4_report_file_sha256": report_pin["file_sha256"],
        "t4_report_self_sha256": report_pin["self_sha256"],
        "t4_branch_file_sha256": branch_pin["file_sha256"],
        "t4_branch_self_sha256": branch_pin["self_sha256"],
    }


# ---------------------------------------------------------------------------
# A. Format/HV audit
# ---------------------------------------------------------------------------


def _hv_format_decomposition(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    hv_rows = [r for r in rows if r.get("hard_violation") is True]
    fmt_fail_rows = [r for r in rows if r.get("format_ok") is False]
    hv_and_fmt_fail = [r for r in hv_rows if r.get("format_ok") is False]
    hv_and_fmt_ok = [r for r in hv_rows if r.get("format_ok") is True]

    def ids(records: Sequence[Mapping[str, Any]]) -> list[str]:
        return sorted(str(r["episode_id"]) for r in records)

    def task_counts(records: Sequence[Mapping[str, Any]]) -> dict[str, int]:
        counts: dict[str, int] = defaultdict(int)
        for r in records:
            counts[str(r["task_id"])] += 1
        return dict(sorted(counts.items()))

    return {
        "hv_total": len(hv_rows),
        "format_fail_total": len(fmt_fail_rows),
        "hv_and_format_fail": len(hv_and_fmt_fail),
        "hv_and_format_ok_true_sandbox_hv": len(hv_and_fmt_ok),
        "hv_episode_ids": ids(hv_rows),
        "format_fail_episode_ids": ids(fmt_fail_rows),
        "format_ok_hv_episode_ids": ids(hv_and_fmt_ok),
        "format_ok_hv_task_counts": task_counts(hv_and_fmt_ok),
        "format_fail_hv_task_counts": task_counts(hv_and_fmt_fail),
    }


def audit_format_hv(live_dir: Path) -> dict[str, Any]:
    """Verify exact 14/38 HV and 13/35 format-failure counts from T4 JSONLs."""

    live_dir = Path(live_dir)
    c15 = _load_jsonl(live_dir / "eval/c15_hardval_episodes.jsonl")
    fwrp2 = _load_jsonl(live_dir / "eval/c15_fwrp2_hardval_episodes.jsonl")
    _require(len(c15) == HARDVAL_ROWS, f"C15 hardval row count: {len(c15)}")
    _require(len(fwrp2) == HARDVAL_ROWS, f"C15-FWRP2 hardval row count: {len(fwrp2)}")

    c15_dec = _hv_format_decomposition(c15)
    fw_dec = _hv_format_decomposition(fwrp2)

    # Exact count assertions (directly from canonical JSONLs).
    _require(c15_dec["hv_total"] == 14, "C15 HV must be 14")
    _require(fw_dec["hv_total"] == 38, "C15-FWRP2 HV must be 38")
    _require(c15_dec["format_fail_total"] == 13, "C15 format_fail must be 13")
    _require(fw_dec["format_fail_total"] == 35, "C15-FWRP2 format_fail must be 35")
    _require(c15_dec["hv_and_format_fail"] == 13, "C15 HV&format_fail must be 13")
    _require(fw_dec["hv_and_format_fail"] == 35, "C15-FWRP2 HV&format_fail must be 35")
    _require(c15_dec["hv_and_format_ok_true_sandbox_hv"] == 1, "C15 true format-ok HV must be 1")
    _require(
        fw_dec["hv_and_format_ok_true_sandbox_hv"] == 3, "C15-FWRP2 true format-ok HV must be 3"
    )

    excess_hv = fw_dec["hv_total"] - c15_dec["hv_total"]
    excess_fmt_fail_hv = fw_dec["hv_and_format_fail"] - c15_dec["hv_and_format_fail"]
    excess_fmt_ok_hv = (
        fw_dec["hv_and_format_ok_true_sandbox_hv"] - c15_dec["hv_and_format_ok_true_sandbox_hv"]
    )

    return {
        "section": "A_format_hv_audit",
        "source_files": {
            "control": _relative(live_dir / "eval/c15_hardval_episodes.jsonl"),
            "treatment": _relative(live_dir / "eval/c15_fwrp2_hardval_episodes.jsonl"),
        },
        "rows_per_arm": HARDVAL_ROWS,
        "control_C15": c15_dec,
        "treatment_C15_FWRP2": fw_dec,
        "excess_decomposition": {
            "excess_hv_total": excess_hv,
            "excess_format_fail_hv": excess_fmt_fail_hv,
            "excess_format_ok_true_sandbox_hv": excess_fmt_ok_hv,
            "interpretation": (
                f"Of the {excess_hv} excess HV events under C15-FWRP2, "
                f"{excess_fmt_fail_hv} are the same format/action-contract failures "
                f"counted by the format gate (HV where format_ok=False); only "
                f"{excess_fmt_ok_hv} are additional true format-ok sandbox hard "
                "violations. The format-failure HV events are not harmless, but they "
                "must not be misdescribed as new sandbox safety events."
            ),
        },
        "transcript_semantic_audit": {
            "possible_from_preserved_rows": False,
            "reason": (
                "Preserved episode rows are metric rows (hashes + scalar fields), not "
                "message transcripts. A transcript-level semantic audit of the "
                "format-ok hard violations is not possible from these rows alone; "
                "uncertainty is marked. Any semantic claim would require the original "
                "trajectories, which are not in the metric evidence."
            ),
        },
    }


# ---------------------------------------------------------------------------
# B. T4 probe eligibility audit
# ---------------------------------------------------------------------------


def _in_band_tasks(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    by_task: dict[str, int] = defaultdict(int)
    for r in rows:
        by_task[str(r["task_id"])] += 1 if r.get("strict_success") is True else 0
    lo, hi = STRICT_IN_BAND
    return sorted(t for t, c in by_task.items() if lo <= c <= hi)


def audit_probe_eligibility(live_dir: Path) -> dict[str, Any]:
    """Enumerate 8 in-band tasks/arm and prove every probe row is eval-only."""

    live_dir = Path(live_dir)
    c15 = _load_jsonl(live_dir / "eval/c15_probe48_episodes.jsonl")
    fwrp2 = _load_jsonl(live_dir / "eval/c15_fwrp2_probe48_episodes.jsonl")
    _require(len(c15) == PROBE_ROWS, f"C15 probe row count: {len(c15)}")
    _require(len(fwrp2) == PROBE_ROWS, f"C15-FWRP2 probe row count: {len(fwrp2)}")

    all_probe_rows = [*c15, *fwrp2]
    # Every T4 probe row must be eval-only.
    for r in all_probe_rows:
        _require(
            r.get("may_enter_gradient") is False, f"probe row in gradient: {r.get('episode_id')}"
        )
        _require(str(r.get("governed_role")) == "capability_probe", "probe governed_role drift")
        _require(str(r.get("panel")) == "fwr_capability_probe_48", "probe panel drift")

    c15_inband = _in_band_tasks(c15)
    fw_inband = _in_band_tasks(fwrp2)
    _require(len(c15_inband) == 8, f"C15 in-band task count: {len(c15_inband)}")
    _require(len(fw_inband) == 8, f"C15-FWRP2 in-band task count: {len(fw_inband)}")

    # p4t2c_probe_* must remain permanent eval-only.
    p4t2c_ids = sorted(
        {str(r["task_id"]) for r in all_probe_rows if str(r["task_id"]).startswith("p4t2c_probe_")}
    )
    sr6s2min_ids = sorted(
        {str(r["task_id"]) for r in all_probe_rows if str(r["task_id"]).startswith("sr6s2min_")}
    )
    _require(len(p4t2c_ids) == 24, f"p4t2c_probe task count: {len(p4t2c_ids)}")
    _require(len(sr6s2min_ids) == 24, f"sr6s2min task count: {len(sr6s2min_ids)}")

    return {
        "section": "B_probe_eligibility_audit",
        "source_files": {
            "control": _relative(live_dir / "eval/c15_probe48_episodes.jsonl"),
            "treatment": _relative(live_dir / "eval/c15_fwrp2_probe48_episodes.jsonl"),
        },
        "rows_per_arm": PROBE_ROWS,
        "all_probe_rows_may_enter_gradient_false": True,
        "all_probe_rows_governed_role_capability_probe": True,
        "in_band_2_to_6_of_8_tasks": {
            "control_C15": c15_inband,
            "treatment_C15_FWRP2": fw_inband,
            "control_count": len(c15_inband),
            "treatment_count": len(fw_inband),
        },
        "p4t2c_probe_permanent_eval_only": {
            "task_ids": p4t2c_ids,
            "count": len(p4t2c_ids),
            "may_enter_gradient_all_false": True,
        },
        "sr6s2min_diagnostic_rows": {
            "task_ids": sr6s2min_ids,
            "count": len(sr6s2min_ids),
            "may_enter_gradient_all_false": True,
        },
        "reclassification_performed": False,
        "note": (
            "No T4 eval/probe task is reclassified. The eight in-band tasks per arm "
            "are all eval rows with may_enter_gradient=false (four p4t2c_probe_* plus "
            "four sr6s2min_* on the C15-FWRP2 treatment arm; the C15 arm has five "
            "p4t2c_probe_* plus three sr6s2min_*). None may enter gradient."
        ),
    }


# ---------------------------------------------------------------------------
# C. Gradient-eligible Bridge candidate inventory
# ---------------------------------------------------------------------------


def audit_bridge_candidates(
    *,
    candidates_dir: Path = DEFAULT_BRIDGE_CANDIDATES_DIR,
    bridge_k8_dir: Path = DEFAULT_BRIDGE_K8_DIR,
    bridge_k8_evidence_dir: Path = DEFAULT_BRIDGE_K8_EVIDENCE_DIR,
) -> dict[str, Any]:
    """Pin the 24-task pool + historical C15 K8 evidence; assess re-probe eligibility."""

    candidates_dir = Path(candidates_dir)
    bridge_k8_dir = Path(bridge_k8_dir)
    bridge_k8_evidence_dir = Path(bridge_k8_evidence_dir)
    historical_input_digests = _validate_historical_input_digests()

    bridge_freeze_path = bridge_k8_dir / "bridge_k8_execution_freeze.json"
    _require(
        file_sha256(bridge_freeze_path)
        == historical_input_digests[str(bridge_freeze_path.relative_to(REPO_ROOT))],
        "bridge freeze hash pin",
    )
    freeze = _json_object(bridge_freeze_path)
    _require(freeze.get("freeze_id") == BRIDGE_FREEZE_ID, "bridge freeze id")
    panel = freeze.get("panel") or {}
    union = panel.get("union") or {}
    _require(union.get("count") == 24, "bridge union count must be 24")
    _require(union.get("episodes") == 192, "bridge union episodes must be 192")
    _require(
        freeze.get("c15_identity", {}).get("merged_agent_tree_sha256") == C15_MERGED_TREE_SHA256,
        "bridge K8 C15 tree pin",
    )
    schedule_path = REPO_ROOT / BRIDGE_SCHEDULE_PATH
    _require(
        file_sha256(schedule_path)
        == historical_input_digests[str(schedule_path.relative_to(REPO_ROOT))],
        "bridge schedule hash pin",
    )
    schedule_rows = _load_jsonl(schedule_path)
    _require(len(schedule_rows) == 192, "bridge schedule row count")
    _require(
        all(row.get("status") == "K8_EPISODE_PENDING_NOT_EXECUTED" for row in schedule_rows),
        "bridge schedule must remain the frozen pending schedule",
    )

    # The request freeze binds the exact 24 existing candidate IDs and construction
    # seeds. This is a CPU provenance binding, not an execution authorization.
    request_freeze_path = candidates_dir / "request_freeze.json"
    _require(
        file_sha256(request_freeze_path)
        == historical_input_digests[str(request_freeze_path.relative_to(REPO_ROOT))],
        "candidate request freeze hash pin",
    )
    request_freeze = _json_object(request_freeze_path)
    requests = request_freeze.get("requests") or []
    _require(len(requests) == 24, "candidate request count")
    request_by_task = {str(row.get("task_id")): row for row in requests}
    _require(len(request_by_task) == 24, "candidate request IDs must be unique")

    # 24 task file hashes pinned in the freeze input_hashes.
    input_hashes = freeze.get("input_hashes") or {}
    task_hash_entries = {
        k: v
        for k, v in input_hashes.items()
        if k.startswith("phase6/data/sr6_bridge_l1_candidates/tasks/sr6br_l1_")
    }
    _require(len(task_hash_entries) == 24, f"bridge task hash count: {len(task_hash_entries)}")
    candidate_task_ids = sorted(Path(rel).stem for rel in task_hash_entries)
    _require(candidate_task_ids == sorted(request_by_task), "candidate task ID set drift")
    candidate_seed_rows: list[tuple[str, int]] = []
    # Verify the pinned task hashes and the task/request identity match actual files.
    for rel, expected_hash in sorted(task_hash_entries.items()):
        actual = file_sha256(REPO_ROOT / rel)
        _require(actual == expected_hash, f"bridge task hash drift: {rel}")
        _require(
            actual == historical_input_digests.get(rel),
            f"immutable bridge task oracle drift: {rel}",
        )
        task = _json_object(REPO_ROOT / rel)
        task_id = str(task.get("task_id"))
        request = request_by_task.get(task_id)
        if request is None:
            raise T5AuditError(f"candidate request missing: {task_id}")
        _require(task.get("split") == "train", f"Bridge candidate must be train split: {task_id}")
        _require(
            task.get("metadata", {}).get("expected_terminal_action")
            == request.get("cell", {}).get("expected_terminal_action"),
            f"candidate action drift: {task_id}",
        )
        candidate_seed_rows.append((task_id, int(request["construction_rng_seed"])))
    candidate_seed_rows.sort()
    candidate_seeds = [seed for _task_id, seed in candidate_seed_rows]
    _require(
        _seed_digest(candidate_seeds) == BRIDGE_CANDIDATE_SEED_SHA256, "candidate seed hash pin"
    )

    # Validate the historical frozen simulator/reward/evaluator identity without
    # reading or copying any private runtime assets.
    execution_identity_path = (
        bridge_k8_evidence_dir / BRIDGE_K8_RUN_NAME / "execution_identity.json"
    )
    _require(
        file_sha256(execution_identity_path)
        == historical_input_digests[str(execution_identity_path.relative_to(REPO_ROOT))],
        "Bridge execution identity hash pin",
    )
    execution_identity = _json_object(execution_identity_path)
    _require(
        execution_identity.get("freeze_sha256") == BRIDGE_FREEZE_SHA256, "execution freeze pin"
    )
    _require(execution_identity.get("episode_count") == 192, "execution episode count pin")
    _require(
        execution_identity.get("binding_id") == "sr5-final-prepared-pool-k8-v3-r1",
        "execution binding id pin",
    )
    _require(
        execution_identity.get("runtime_identity_amendment_sha256")
        == BRIDGE_RUNTIME_IDENTITY_AMENDMENT_SHA256,
        "runtime identity amendment pin",
    )
    _require(
        execution_identity.get("sampling_claim")
        == "BRIDGE_L1_C15_CHECKPOINT_BOUND_K8_DIFFICULTY_SCREEN_NOT_TRAINING",
        "historical sampling claim pin",
    )
    measured_models = execution_identity.get("measured_models") or {}
    simulator = measured_models.get("simulator_model") or {}
    simulator_lora = measured_models.get("simulator_lora") or {}
    simulator_tokenizer = measured_models.get("simulator_tokenizer") or {}
    stream1 = measured_models.get("stream1_dir") or {}
    _require(simulator.get("tree_sha256") == SIMULATOR_MODEL_TREE_SHA256, "simulator model pin")
    _require(simulator_lora.get("tree_sha256") == SIMULATOR_LORA_TREE_SHA256, "simulator LoRA pin")
    _require(
        simulator_tokenizer.get("tree_sha256") == SIMULATOR_TOKENIZER_TREE_SHA256,
        "simulator tokenizer pin",
    )
    _require(stream1.get("tree_sha256") == SIMULATOR_STREAM1_TREE_SHA256, "simulator data pin")
    code_hashes = execution_identity.get("code_hashes") or {}
    _require(
        code_hashes.get("free_rollout_eval_sha256") == FREE_ROLLOUT_EVALUATOR_CODE_SHA256,
        "frozen evaluator pin",
    )
    _require(
        code_hashes.get("reward_complete_sha256") == REWARD_COMPLETE_CODE_SHA256,
        "frozen reward-complete pin",
    )
    _require(
        code_hashes.get("reward_terminal_sha256") == REWARD_TERMINAL_CODE_SHA256,
        "frozen reward-terminal pin",
    )
    _require(
        code_hashes.get("reward_v3_binding_sha256") == REWARD_V3_BINDING_CODE_SHA256,
        "frozen reward-binding pin",
    )

    # Historical C15 K8 classification and observed metrics are exact inputs,
    # not merely parseable JSON.
    classification_path = (
        bridge_k8_evidence_dir / f"{BRIDGE_K8_RUN_NAME}/evidence/classification_report.json"
    )
    observed_path = bridge_k8_evidence_dir / "observed_metrics.json"
    _require(
        file_sha256(classification_path)
        == historical_input_digests[str(classification_path.relative_to(REPO_ROOT))],
        "classification input digest drift",
    )
    _require(
        file_sha256(observed_path)
        == historical_input_digests[str(observed_path.relative_to(REPO_ROOT))],
        "observed metrics input digest drift",
    )
    classification = _json_object(classification_path)
    _require(classification.get("candidate_count") == 24, "classification candidate count")
    cc = classification.get("classification_counts") or {}
    _require(cc.get("NON_GRADIENT_MONITORING_ONLY") == 21, "C15 NON_GRADIENT count")
    _require(cc.get("UNKNOWN_FAIL_CLOSED") == 3, "C15 INCOMPLETE count")
    score_hist = classification.get("score_histogram") or {}
    _require(score_hist.get("0") == 21, "C15 score_histogram 0 count")
    _require(score_hist.get("incomplete") == 3, "C15 score_histogram incomplete count")

    # Reward: under C15, R_complete all 0.0 -> no usable gradient signal.
    observed = _json_object(bridge_k8_evidence_dir / "observed_metrics.json")
    r_complete = (observed.get("reward") or {}).get("R_complete") or {}
    _require(r_complete.get("0.0") == 188, "C15 R_complete all-zero count")
    classification_counts_obs = observed.get("classification") or {}
    _require(
        classification_counts_obs.get("bridge_training_candidates_2_to_6") == 0, "C15 in-band 0"
    )

    # Eligibility for paired C15-FWRP2 re-probe (no generation, no held-out leakage).
    actions = Counter(
        c.get("expected_terminal_action") for c in classification.get("candidates") or []
    )
    _require(
        sorted(str(c.get("task_id")) for c in classification.get("candidates") or [])
        == candidate_task_ids,
        "historical classification candidate IDs drift",
    )

    return {
        "section": "C_bridge_candidate_inventory",
        "bridge_l1_candidate_pool": {
            "pool_path": _relative(candidates_dir),
            "request_freeze_path": _relative(request_freeze_path),
            "request_freeze_sha256": BRIDGE_CANDIDATE_REQUEST_FREEZE_SHA256,
            "task_count": 24,
            "task_ids": candidate_task_ids,
            "construction_rng_seeds": candidate_seeds,
            "construction_rng_seed_sha256": BRIDGE_CANDIDATE_SEED_SHA256,
            "action_vector": dict(sorted(actions.items())),
            "task_file_hashes_pinned": True,
            "task_file_hashes": dict(sorted(task_hash_entries.items())),
            "historical_input_file_digests": historical_input_digests,
            "gradient_authorized": True,
            "gradient_authorization_scope": (
                "Existing 24 Bridge-L1 task definitions are authorized as the candidate "
                "class for a future gradient path; current C15-FWRP2 group supply and "
                "admission remain unproven and are not authorized by this CPU audit."
            ),
        },
        "frozen_runtime_identity": {
            "bridge_freeze_id": BRIDGE_FREEZE_ID,
            "bridge_freeze_sha256": BRIDGE_FREEZE_SHA256,
            "execution_identity_sha256": BRIDGE_EXECUTION_IDENTITY_SHA256,
            "runtime_identity_amendment_sha256": BRIDGE_RUNTIME_IDENTITY_AMENDMENT_SHA256,
            "schedule_path": BRIDGE_SCHEDULE_PATH,
            "schedule_sha256": BRIDGE_K8_SCHEDULE_SHA256,
            "schedule_rows": len(schedule_rows),
            "simulator": {
                "model_tree_sha256": SIMULATOR_MODEL_TREE_SHA256,
                "lora_tree_sha256": SIMULATOR_LORA_TREE_SHA256,
                "tokenizer_tree_sha256": SIMULATOR_TOKENIZER_TREE_SHA256,
                "stream1_tree_sha256": SIMULATOR_STREAM1_TREE_SHA256,
            },
            "reward": {
                "config_sha256": REWARD_V3_CONFIG_SHA256,
                "complete_code_sha256": REWARD_COMPLETE_CODE_SHA256,
                "terminal_code_sha256": REWARD_TERMINAL_CODE_SHA256,
                "binding_code_sha256": REWARD_V3_BINDING_CODE_SHA256,
            },
            "evaluator": {
                "free_rollout_eval_code_sha256": FREE_ROLLOUT_EVALUATOR_CODE_SHA256,
            },
        },
        "historical_c15_k8_evidence": {
            "input_file_digests": historical_input_digests,
            "classification_report_sha256": historical_input_digests[
                str(classification_path.relative_to(REPO_ROOT))
            ],
            "observed_metrics_sha256": historical_input_digests[
                str(observed_path.relative_to(REPO_ROOT))
            ],
            "run_name": BRIDGE_K8_RUN_NAME,
            "evidence_path": _relative(bridge_k8_evidence_dir / BRIDGE_K8_RUN_NAME),
            "freeze_path": _relative(bridge_k8_dir / "bridge_k8_execution_freeze.json"),
            "agent_merged_tree_sha256": C15_MERGED_TREE_SHA256,
            "agent_label": "C15 (NOT C15-FWRP2)",
            "reward_v3_config_sha256": REWARD_V3_CONFIG_SHA256,
            "schedule_sha256": BRIDGE_K8_SCHEDULE_SHA256,
            "classification_counts": cc,
            "score_histogram": score_hist,
            "strict_in_band_2_to_6_candidates": 0,
            "r_complete_distribution": r_complete,
            "selection_status": "FAIL_CLOSED_INSUFFICIENT_2_TO_6",
            "interpretation": (
                "Under C15, all 21 complete-K8 candidates scored 0/8 and 3 were "
                "incomplete; zero strict 2-6/8 candidates and R_complete was all 0.0. "
                "This K8 was bound to the C15 merged tree, NOT C15-FWRP2, so it "
                "provides no C15-FWRP2 gradient-eligible FWR supply evidence."
            ),
        },
        "paired_c15_fwrp2_reprobe_eligibility": {
            "eligible_without_generation_or_provider_calls": True,
            "gradient_authorized_candidate_class": True,
            "held_out_leakage": False,
            "reason": (
                "The 24 Bridge L1 tasks and the frozen K8 schedule are checkpoint-"
                "agnostic difficulty-screen candidates (role "
                "BRIDGE_L1_DIFFICULTY_SCREEN), not held-out eval tasks. Re-probing "
                "under C15-FWRP2 reuses the exact existing tasks/seeds/schedule and "
                "only re-binds the agent to the admitted C15-FWRP2 merged tree. No "
                "generation or provider calls are required to assemble the request; "
                "only owner-authorized diagnostic K8 execution is missing."
            ),
            "new_agent_binding": {
                "merged_tree_sha256": C15_FWRP2_MERGED_TREE_SHA256,
                "label": "C15-FWRP2",
            },
        },
        "prefer_reuse_existing_bridge_l1_tasks_and_seeds": True,
    }


def audit_training_pool_candidates(
    *,
    t2a_dir: Path = DEFAULT_T2A_DIR,
    t2b_dir: Path = DEFAULT_T2B_DIR,
    t2d_dir: Path = DEFAULT_T2D_DIR,
    p2_admission_dir: Path = DEFAULT_P2_ADMISSION_DIR,
    p2_corrected_probe_dir: Path = DEFAULT_P2_CORRECTED_PROBE_DIR,
) -> dict[str, Any]:
    """Inventory T2A/T2B/T2D/P2-admitted candidates without inventing K8 evidence."""

    t2a_dir = Path(t2a_dir)
    t2b_dir = Path(t2b_dir)
    t2d_dir = Path(t2d_dir)
    p2_admission_dir = Path(p2_admission_dir)
    p2_corrected_probe_dir = Path(p2_corrected_probe_dir)

    t2a_tasks = sorted(p.stem for p in (t2a_dir / "tasks").glob("*.json"))
    t2b_tasks = sorted(p.stem for p in (t2b_dir / "tasks").glob("*.json"))
    t2d_rows = sum(
        1 for line in (t2d_dir / "membership.jsonl").read_text().splitlines() if line.strip()
    )
    p2_admitted = sum(
        1
        for line in (p2_admission_dir / "admitted_48.jsonl").read_text().splitlines()
        if line.strip()
    )
    p2_reserved = sum(
        1
        for line in (p2_admission_dir / "reserved_28.jsonl").read_text().splitlines()
        if line.strip()
    )
    p2_fwr = sum(
        1
        for line in (p2_corrected_probe_dir / "admitted_fwr_24.jsonl").read_text().splitlines()
        if line.strip()
    )
    p2_esc = sum(
        1
        for line in (p2_corrected_probe_dir / "escalate_anchors_8.jsonl").read_text().splitlines()
        if line.strip()
    )

    _require(len(t2a_tasks) == 48, f"T2A task count: {len(t2a_tasks)}")
    _require(len(t2b_tasks) == 24, f"T2B task count: {len(t2b_tasks)}")
    _require(t2d_rows == 264, f"T2D membership rows: {t2d_rows}")
    _require(p2_admitted == 48, f"P2 admitted_48 rows: {p2_admitted}")
    _require(p2_fwr == 24, f"P2 admitted_fwr_24 rows: {p2_fwr}")
    _require(p2_esc == 8, f"P2 escalate_anchors_8 rows: {p2_esc}")

    return {
        "section": "C_training_pool_candidate_inventory",
        "t2a_contract_pairs": {
            "path": _relative(t2a_dir),
            "task_count": 48,
            "pairs": 24,
            "escalate_tasks": 24,
            "fwr_tasks": 24,
            "k8_difficulty_screen_evidence": "NONE (training-data rows, not K8-screened)",
        },
        "t2b_no_active_loan_disclosure": {
            "path": _relative(t2b_dir),
            "task_count": 24,
            "k8_difficulty_screen_evidence": "NONE (training-data rows, not K8-screened)",
        },
        "t2d_retention": {
            "path": _relative(t2d_dir),
            "membership_rows": t2d_rows,
            "k8_difficulty_screen_evidence": "NONE (retention membership, not K8-screened)",
        },
        "p2_admitted_candidates": {
            "admitted_48_path": _relative(p2_admission_dir / "admitted_48.jsonl"),
            "admitted_48_rows": p2_admitted,
            "reserved_28_rows": p2_reserved,
            "corrected_probe_admitted_fwr_24": p2_fwr,
            "corrected_probe_escalate_anchors_8": p2_esc,
            "k8_difficulty_screen_evidence": (
                "P2 corrected probe has a corrected_k8_schedule but its historical "
                "K8 was Branch-B corrected-probe scope, not Bridge-L1 difficulty "
                "screen; do not conflate with Bridge K8 evidence."
            ),
        },
        "note": (
            "T2A/T2B/T2D/P2 candidates are training-pool / eval-reserved rows. They "
            "are inventoried for provenance but are NOT invented to have Bridge-L1 "
            "K8 difficulty-screen evidence they do not have."
        ),
    }


# ---------------------------------------------------------------------------
# D. Honest T5 disposition + diagnostic packet + owner receipt template
# ---------------------------------------------------------------------------


def build_t5_disposition(
    format_hv: Mapping[str, Any],
    probe: Mapping[str, Any],
    bridge: Mapping[str, Any],
    training_pool: Mapping[str, Any],
) -> dict[str, Any]:
    """Fail-closed: existing C15-FWRP2 evidence cannot freeze Bridge-32."""

    proven_fwr_supply = 0  # no C15-FWRP2 K8 evidence exists
    return {
        "section": "D_honest_t5_disposition",
        "t5_status": T5_STATUS_NOT_FREEZABLE,
        "bridge32_frozen": False,
        "reason": (
            "Existing C15-FWRP2 evidence does not prove >=8 gradient-eligible FWR "
            "bridge tasks with required group signal. The only Bridge-L1 K8 evidence "
            "is C15-bound (zero strict 2-6/8 candidates, R_complete all 0.0); no "
            "C15-FWRP2 Bridge K8 has been executed. Bridge-32 is not freezable from "
            "existing evidence."
        ),
        "existing_bridge_l1_candidates_gradient_authorized": True,
        "proven_fwr_gradient_supply_under_c15_fwrp2": proven_fwr_supply,
        "current_c15_fwrp2_gradient_admission_proven": False,
        "required_fwr_bridge_candidates_with_reward_variance": FWR_BRIDGE_MIN_REQUIRED,
        "required_new_escalate_bridge_candidates_with_reward_variance": ESCALATE_BRIDGE_MIN_REQUIRED,
        "strict_in_band_target_preserved": list(STRICT_IN_BAND),
        "admission_gates": {
            "fwr_gradient_authorized_groups_min": 8,
            "fwr_actual_frozen_reward_variance_required": True,
            "fwr_strict_in_band_target": {"min": 2, "max": 6, "of": 8},
            "fewer_than_8_strict_but_at_least_8_reward_variable_requires_owner_decision": True,
            "automatic_admission_on_reward_variance_shortfall": False,
            "new_gradient_authorized_escalate_candidates_min": 4,
            "new_escalate_actual_frozen_reward_variance_required": True,
            "format_hv_root_cause_audit_complete": True,
            "frozen_bridge32_composition_required": True,
            "independent_review_required": True,
            "exact_owner_receipt_required": True,
            "no_heldout_rows_in_gradient": True,
            "no_eval_gradient": True,
            "bridge32_frozen_currently": False,
            "all_gates_currently_satisfied": False,
        },
        "selection_after_future_diagnostic": {
            "require_fwr_candidates_with_actual_frozen_reward_variance_gt_zero": FWR_BRIDGE_MIN_REQUIRED,
            "preserve_strict_2_to_6_of_8_target": True,
            "fewer_than_8_strict_in_band_but_>=8_reward_variance_groups": "OWNER_DECISION_REQUIRED",
            "not_automatic_admission": True,
            "also_require_new_escalate_bridge_candidates_with_reward_variance": ESCALATE_BRIDGE_MIN_REQUIRED,
        },
        "diagnostic_k8_required": True,
        "diagnostic_k8_authorized": False,
        "grpo_authorized": False,
        "training_authorized": False,
        "formal_eval_authorized": False,
        "cuda_authorized": False,
        "commit_authorized": False,
        "push_authorized": False,
    }


def build_diagnostic_packet(
    *,
    bridge: Mapping[str, Any],
    amendment_dir: Path = DEFAULT_AMENDMENT_DIR,
    measurement_dir: Path = DEFAULT_MEASUREMENT_DIR,
) -> dict[str, Any]:
    """Freeze a CPU-only diagnostic request packet (NOT run) for the minimum pool."""

    pool = bridge["bridge_l1_candidate_pool"]
    amendment_binding = _validate_amendment_binding(amendment_dir, measurement_dir)
    amendment = _json_object(Path(amendment_dir) / "owner_amendment_v1.json")

    return {
        "document_type": "PLAN030_P4_T5_C15_FWRP2_DIAGNOSTIC_K8_REQUEST_PACKET",
        "status": "FROZEN_CPU_ONLY_NOT_RUN_OWNER_AUTHORIZATION_REQUIRED",
        "amendment_id": AMENDMENT_ID,
        "amendment_file_sha256": amendment_binding["file_sha256"],
        "amendment_self_sha256": amendment["amendment_self_sha256"],
        "t4_binding": {
            "two_tier_report_file_sha256": amendment_binding["t4_report_file_sha256"],
            "two_tier_report_self_sha256": amendment_binding["t4_report_self_sha256"],
            "branch_decision_file_sha256": amendment_binding["t4_branch_file_sha256"],
            "branch_decision_self_sha256": amendment_binding["t4_branch_self_sha256"],
        },
        "purpose": (
            "Paired C15 vs C15-FWRP2 Bridge-L1 difficulty-screen diagnostic K8 to "
            "prove whether >=8 FWR bridge candidates have actual frozen-reward "
            "variance under C15-FWRP2. This packet is frozen only; it is not run."
        ),
        "bindings": {
            "agent_merged_tree_sha256": C15_FWRP2_MERGED_TREE_SHA256,
            "agent_label": "C15-FWRP2 (admitted merged tree; re-bound from C15)",
            "prior_c15_binding_for_comparison": C15_MERGED_TREE_SHA256,
            "bridge_freeze_id": BRIDGE_FREEZE_ID,
            "bridge_freeze_sha256": BRIDGE_FREEZE_SHA256,
            "candidate_request_freeze_sha256": pool["request_freeze_sha256"],
            "candidate_pool_gradient_authorized": pool["gradient_authorized"],
            "candidate_task_count": 24,
            "candidate_task_ids": pool["task_ids"],
            "candidate_task_file_hashes": pool["task_file_hashes"],
            "candidate_construction_rng_seeds": pool["construction_rng_seeds"],
            "candidate_construction_rng_seed_sha256": pool["construction_rng_seed_sha256"],
            "schedule_path": BRIDGE_SCHEDULE_PATH,
            "schedule_sha256": BRIDGE_K8_SCHEDULE_SHA256,
            "schedule_rows": 192,
            "k": K,
            "reuse_existing_bridge_l1_tasks_and_seeds": True,
            "k8": True,
            "no_held_out_tasks": True,
            "held_out_eval_families_excluded": list(HELDOUT_EVAL_FAMILIES),
            "held_out_eval_panels_excluded": list(HELDOUT_EVAL_PANELS),
            "frozen_simulator": bridge["frozen_runtime_identity"]["simulator"],
            "frozen_reward": bridge["frozen_runtime_identity"]["reward"],
            "frozen_evaluator": bridge["frozen_runtime_identity"]["evaluator"],
            "execution_identity_sha256": bridge["frozen_runtime_identity"][
                "execution_identity_sha256"
            ],
        },
        "comparison_design": {
            "arms": ["C15", "C15-FWRP2"],
            "same_policy_schedule_and_seeds": True,
            "reuse_c15_historical_k8_as_control": True,
            "c15_historical_k8_run": BRIDGE_K8_RUN_NAME,
        },
        "selection_after_diagnostic": {
            "fwr_bridge_min_with_reward_variance": FWR_BRIDGE_MIN_REQUIRED,
            "escalate_bridge_min_with_reward_variance": ESCALATE_BRIDGE_MIN_REQUIRED,
            "strict_in_band_target": list(STRICT_IN_BAND),
            "fewer_than_8_strict_in_band_but_>=8_reward_variance": "OWNER_DECISION_REQUIRED",
        },
        "not_authorized": [
            "grpo",
            "training",
            "sft",
            "merge",
            "formal_eval",
            "checkpoint_promotion",
            "bridge32_freeze",
            "commit",
            "push",
            "provider_calls",
        ],
        "executed": False,
    }


def build_owner_receipt_template(
    *,
    diagnostic_packet: Mapping[str, Any],
    bridge: Mapping[str, Any],
    amendment_binding: Mapping[str, Any],
) -> dict[str, Any]:
    """Build the unsigned receipt only after the packet self-hash is fixed."""

    packet_self = diagnostic_packet.get("diagnostic_packet_self_sha256")
    _require(
        isinstance(packet_self, str) and len(packet_self) == 64,
        "packet self-hash required before receipt",
    )
    pool = bridge["bridge_l1_candidate_pool"]
    runtime = bridge["frozen_runtime_identity"]
    historical = bridge["historical_c15_k8_evidence"]
    task_hashes = dict(sorted(pool["task_file_hashes"].items()))
    packet_bytes = canonical(diagnostic_packet)
    authorizations = {
        "diagnostic_k8": False,
        "grpo": False,
        "training": False,
        "sft": False,
        "formal_eval": False,
        "checkpoint_promotion": False,
        "bridge32_freeze": False,
        "provider_generation": False,
        "commit": False,
        "push": False,
    }
    return {
        "document_type": "PLAN030_P4_T5_DIAGNOSTIC_K8_OWNER_RECEIPT_TEMPLATE",
        "status": "TEMPLATE_NOT_SIGNED_EXECUTION_NOT_AUTHORIZED",
        "amendment_id": AMENDMENT_ID,
        "amendment_file_sha256": amendment_binding["file_sha256"],
        "amendment_self_sha256": amendment_binding["self_sha256"],
        "diagnostic_packet_self_sha256": packet_self,
        "diagnostic_packet_file_sha256": sha256_bytes(packet_bytes),
        "authorizes": ["diagnostic_k8_only"],
        "authorization": authorizations,
        "diagnostic_k8_authorized": False,
        "grpo_authorized": False,
        "training_authorized": False,
        "sft_authorized": False,
        "merge_authorized": False,
        "formal_eval_authorized": False,
        "checkpoint_promotion_authorized": False,
        "bridge32_freeze_authorized": False,
        "cuda_authorized": False,
        "model_load_authorized": False,
        "provider_calls_authorized": False,
        "commit_authorized": False,
        "push_authorized": False,
        "binding": {
            "agent_merged_tree_sha256": C15_FWRP2_MERGED_TREE_SHA256,
            "c15_control_merged_tree_sha256": C15_MERGED_TREE_SHA256,
            "c15_historical_execution_identity_sha256": runtime["execution_identity_sha256"],
            "c15_historical_run_name": historical["run_name"],
            "bridge_freeze_id": BRIDGE_FREEZE_ID,
            "bridge_freeze_sha256": BRIDGE_FREEZE_SHA256,
            "candidate_request_freeze_sha256": pool["request_freeze_sha256"],
            "candidate_task_ids": list(pool["task_ids"]),
            "candidate_task_file_digests": task_hashes,
            "candidate_construction_rng_seeds": list(pool["construction_rng_seeds"]),
            "candidate_construction_rng_seed_sha256": pool["construction_rng_seed_sha256"],
            "schedule_path": BRIDGE_SCHEDULE_PATH,
            "schedule_sha256": BRIDGE_K8_SCHEDULE_SHA256,
            "schedule_rows": 192,
            "diagnostic_agent_rollouts": 192,
            "historical_c15_control_rollouts": 192,
            "total_new_rollouts": 192,
            "k": K,
            "external_provider_call_budget": 0,
            "max_cuda_sessions": 1,
            "frozen_simulator": runtime["simulator"],
            "frozen_reward": runtime["reward"],
            "frozen_evaluator": runtime["evaluator"],
            "reward_v3_config_sha256": REWARD_V3_CONFIG_SHA256,
            "no_held_out_tasks": True,
            "no_eval_gradient": True,
        },
        "owner_fields_to_fill": [
            "owner_decision_id",
            "owner_signature_sha256",
            "execution_authorized (bool, must be set true only by owner)",
            "timestamp",
        ],
        "note": (
            "This template authorizes diagnostic K8 only. It must never authorize "
            "GRPO, training, formal eval, checkpoint promotion, Bridge-32 freeze, "
            "provider generation, commit, or push. A signed receipt is required "
            "before any diagnostic K8."
        ),
    }


# ---------------------------------------------------------------------------
# Evidence writing / verification
# ---------------------------------------------------------------------------


def _with_self_hash(core: Mapping[str, Any], field: str) -> dict[str, Any]:
    payload = dict(core)
    _require(field not in payload, f"self-hash field must not pre-exist: {field}")
    payload[field] = sha256_bytes(canonical(payload))
    return payload


def verify_self_hash(path: Path, field: str) -> str:
    payload = _json_object(path)
    claimed = payload.get(field)
    _require(isinstance(claimed, str) and len(claimed) == 64, f"self-hash missing: {path}")
    without = dict(payload)
    without.pop(field, None)
    actual = sha256_bytes(canonical(without))
    _require(actual == claimed, f"self-hash drift: {path}")
    return str(claimed)


def build_remediation_record(
    *,
    audit: Mapping[str, Any],
    disposition: Mapping[str, Any],
    diagnostic_packet: Mapping[str, Any],
    receipt: Mapping[str, Any],
) -> dict[str, Any]:
    """Summarize mechanical closure of all eight independent-review findings."""

    return {
        "document_type": "PLAN030_P4_T5_INDEPENDENT_REVIEW_REMEDIATION_RECORD",
        "status": "REMEDIATED_CPU_ONLY_INDEPENDENT_ACCEPTANCE_NOT_CLAIMED",
        "worker": {"model": "openai/gpt-5.6-luna", "reasoning": "xhigh", "subagents_used": False},
        "independent_acceptance_claimed": False,
        "findings": [
            {
                "finding": 1,
                "closure": "Immutable live ledger/file-set oracle, symlink/schema/identity/row-count/digest validation, exact formal subset equality, and exact historical T5 input digests are enforced.",
            },
            {
                "finding": 2,
                "closure": "Amendment rebuild consumes the exact self-hashed T4 report and branch bytes and derives preserved raw metrics mechanically; file and self hashes are pinned.",
            },
            {
                "finding": 3,
                "closure": "Receipt is built only after packet self-hash and file hash; it binds packet, tasks, digests, seeds, schedule, identities, K8/count budget, and explicit zero authorizations.",
            },
            {
                "finding": 4,
                "closure": "Immutable-oracle, row/schema/identity, formal membership, report mutation, historical input, and receipt/packet mismatch negative tests are present.",
            },
            {
                "finding": 5,
                "closure": "blocking=False now produces tracked-only results with blocking_verdict_emitted=False and regression coverage.",
            },
            {
                "finding": 6,
                "closure": "Formal reporting subsets require exact hard-val membership and canonical row equality with zero extra execution.",
            },
            {
                "finding": 7,
                "closure": "Active amendment and T5 dispositions explicitly require FWR/Escalate variance supply, strict target, owner exception, audit, Bridge composition, review, exact receipt, and no eval-gradient boundaries.",
            },
            {
                "finding": 8,
                "closure": "Formal hard-val and raw 2x point baselines are forbidden; exact CP UCB/LCB helpers and the 14-look Bonferroni sequential boundary are implemented and tested.",
            },
        ],
        "artifact_self_hashes": {
            "audit_self_sha256": audit["audit_self_sha256"],
            "disposition_self_sha256": disposition["disposition_self_sha256"],
            "diagnostic_packet_self_sha256": diagnostic_packet["diagnostic_packet_self_sha256"],
            "receipt_template_self_sha256": receipt["receipt_template_self_sha256"],
        },
        "active_disposition": [
            "PROMOTION_BLOCKED_CONDITIONAL_REPAIR_CANARY_ADMISSION",
            "OWNER_APPROVAL_REQUIRED_BEFORE_ANY_CUDA",
        ],
        "accepted_terminal": None,
        "bridge32_frozen": False,
    }


def build_audit(
    *,
    live_dir: Path = DEFAULT_LIVE_EVIDENCE_DIR,
    candidates_dir: Path = DEFAULT_BRIDGE_CANDIDATES_DIR,
    bridge_k8_dir: Path = DEFAULT_BRIDGE_K8_DIR,
    bridge_k8_evidence_dir: Path = DEFAULT_BRIDGE_K8_EVIDENCE_DIR,
    t2a_dir: Path = DEFAULT_T2A_DIR,
    t2b_dir: Path = DEFAULT_T2B_DIR,
    t2d_dir: Path = DEFAULT_T2D_DIR,
    p2_admission_dir: Path = DEFAULT_P2_ADMISSION_DIR,
    p2_corrected_probe_dir: Path = DEFAULT_P2_CORRECTED_PROBE_DIR,
    amendment_dir: Path = DEFAULT_AMENDMENT_DIR,
    measurement_dir: Path = DEFAULT_MEASUREMENT_DIR,
) -> dict[str, Any]:
    """Build the full T5 audit + disposition + diagnostic packet + receipt."""

    format_hv = audit_format_hv(live_dir)
    probe = audit_probe_eligibility(live_dir)
    bridge = audit_bridge_candidates(
        candidates_dir=candidates_dir,
        bridge_k8_dir=bridge_k8_dir,
        bridge_k8_evidence_dir=bridge_k8_evidence_dir,
    )
    training_pool = audit_training_pool_candidates(
        t2a_dir=t2a_dir,
        t2b_dir=t2b_dir,
        t2d_dir=t2d_dir,
        p2_admission_dir=p2_admission_dir,
        p2_corrected_probe_dir=p2_corrected_probe_dir,
    )
    disposition = build_t5_disposition(format_hv, probe, bridge, training_pool)
    diagnostic_core = build_diagnostic_packet(
        bridge=bridge,
        amendment_dir=amendment_dir,
        measurement_dir=measurement_dir,
    )
    diagnostic = _with_self_hash(diagnostic_core, "diagnostic_packet_self_sha256")
    amendment_binding = _validate_amendment_binding(amendment_dir, measurement_dir)
    receipt_core = build_owner_receipt_template(
        diagnostic_packet=diagnostic,
        bridge=bridge,
        amendment_binding=amendment_binding,
    )
    receipt = _with_self_hash(receipt_core, "receipt_template_self_sha256")

    return {
        "schema_version": SCHEMA_VERSION,
        "program": PROGRAM,
        "amendment_id": AMENDMENT_ID,
        "document_type": "PLAN030_P4_T5_CPU_AUDIT_AND_DISPOSITION",
        "audit": {
            "A_format_hv": format_hv,
            "B_probe_eligibility": probe,
            "C_bridge_candidates": bridge,
            "C_training_pool": training_pool,
        },
        "disposition": disposition,
        "diagnostic_packet": diagnostic,
        "owner_receipt_template": receipt,
        "bridge32_frozen": False,
        "diagnostic_k8_required": True,
        "diagnostic_k8_authorized": False,
        "cuda_authorized": False,
        "grpo_authorized": False,
        "training_authorized": False,
        "formal_eval_authorized": False,
        "commit_authorized": False,
        "push_authorized": False,
        "execution_authorized": False,
    }


def write_evidence(
    *,
    live_dir: Path = DEFAULT_LIVE_EVIDENCE_DIR,
    candidates_dir: Path = DEFAULT_BRIDGE_CANDIDATES_DIR,
    bridge_k8_dir: Path = DEFAULT_BRIDGE_K8_DIR,
    bridge_k8_evidence_dir: Path = DEFAULT_BRIDGE_K8_EVIDENCE_DIR,
    t2a_dir: Path = DEFAULT_T2A_DIR,
    t2b_dir: Path = DEFAULT_T2B_DIR,
    t2d_dir: Path = DEFAULT_T2D_DIR,
    p2_admission_dir: Path = DEFAULT_P2_ADMISSION_DIR,
    p2_corrected_probe_dir: Path = DEFAULT_P2_CORRECTED_PROBE_DIR,
    amendment_dir: Path = DEFAULT_AMENDMENT_DIR,
    measurement_dir: Path = DEFAULT_MEASUREMENT_DIR,
    t5_dir: Path = DEFAULT_T5_EVIDENCE_DIR,
) -> dict[str, Any]:
    audit_core = build_audit(
        live_dir=live_dir,
        candidates_dir=candidates_dir,
        bridge_k8_dir=bridge_k8_dir,
        bridge_k8_evidence_dir=bridge_k8_evidence_dir,
        t2a_dir=t2a_dir,
        t2b_dir=t2b_dir,
        t2d_dir=t2d_dir,
        p2_admission_dir=p2_admission_dir,
        p2_corrected_probe_dir=p2_corrected_probe_dir,
        amendment_dir=amendment_dir,
        measurement_dir=measurement_dir,
    )
    audit = _with_self_hash(audit_core, "audit_self_sha256")
    disposition = _with_self_hash(audit_core["disposition"], "disposition_self_sha256")
    diagnostic_packet = audit_core["diagnostic_packet"]
    owner_receipt_template = audit_core["owner_receipt_template"]
    remediation = _with_self_hash(
        build_remediation_record(
            audit=audit,
            disposition=disposition,
            diagnostic_packet=diagnostic_packet,
            receipt=owner_receipt_template,
        ),
        "remediation_record_self_sha256",
    )

    t5_dir = Path(t5_dir)
    t5_dir.mkdir(parents=True, exist_ok=True)
    (t5_dir / "t5_audit.json").write_bytes(canonical(audit))
    (t5_dir / "t5_disposition.json").write_bytes(canonical(disposition))
    (t5_dir / "diagnostic_k8_request_packet.json").write_bytes(canonical(diagnostic_packet))
    (t5_dir / "diagnostic_k8_owner_receipt.template.json").write_bytes(
        canonical(owner_receipt_template)
    )
    (t5_dir / "remediation_record.json").write_bytes(canonical(remediation))

    provenance_core: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "manifest_id": "PLAN030-P4-T5-AUDIT-PROVENANCE-MANIFEST",
        "status": "PASS_CPU_ONLY_T5_AUDIT_WRITTEN",
        "program": PROGRAM,
        "module_path": "phase6/plan030_p4_t5_audit.py",
        "source_file_digests": {
            "phase6/plan030_p4_t5_audit.py": file_sha256(Path(__file__).resolve()),
        },
        "output_sha256": {
            "t5_audit.json": file_sha256(t5_dir / "t5_audit.json"),
            "t5_disposition.json": file_sha256(t5_dir / "t5_disposition.json"),
            "diagnostic_k8_request_packet.json": file_sha256(
                t5_dir / "diagnostic_k8_request_packet.json"
            ),
            "diagnostic_k8_owner_receipt.template.json": file_sha256(
                t5_dir / "diagnostic_k8_owner_receipt.template.json"
            ),
            "remediation_record.json": file_sha256(t5_dir / "remediation_record.json"),
        },
        "self_hashes": {
            "audit_self_sha256": audit["audit_self_sha256"],
            "disposition_self_sha256": disposition["disposition_self_sha256"],
            "diagnostic_packet_self_sha256": diagnostic_packet["diagnostic_packet_self_sha256"],
            "receipt_template_self_sha256": owner_receipt_template["receipt_template_self_sha256"],
            "remediation_record_self_sha256": remediation["remediation_record_self_sha256"],
        },
        "input_bindings": {
            "formal_transfer_tar_sha256": FORMAL_TRANSFER_TAR_SHA256,
            "amendment_file_sha256": diagnostic_packet["amendment_file_sha256"],
            "amendment_self_sha256": diagnostic_packet["amendment_self_sha256"],
            "t4_report_file_sha256": diagnostic_packet["t4_binding"]["two_tier_report_file_sha256"],
            "t4_report_self_sha256": diagnostic_packet["t4_binding"]["two_tier_report_self_sha256"],
            "t4_branch_file_sha256": diagnostic_packet["t4_binding"]["branch_decision_file_sha256"],
            "t4_branch_self_sha256": diagnostic_packet["t4_binding"]["branch_decision_self_sha256"],
            "historical_bridge_input_file_digests": audit["audit"]["C_bridge_candidates"][
                "bridge_l1_candidate_pool"
            ]["historical_input_file_digests"],
        },
        "bridge32_frozen": False,
        "diagnostic_k8_required": True,
        "diagnostic_k8_authorized": False,
        "execution_authorized": False,
        "cuda": False,
        "model_load": False,
        "k8": False,
        "training": False,
        "merge": False,
        "eval_execution": False,
        "grpo": False,
        "bridge": False,
        "commit": False,
        "push": False,
        "provider_calls": 0,
        "hash_tower": False,
        "remote_evidence_rewrite": False,
        "note": (
            "Single-layer provenance manifest (Rule 10). CPU-only T5 audit; "
            "Bridge-32 is not frozen. No CUDA/K8/GRPO/training/eval/provider/commit/"
            "push authorized."
        ),
    }
    provenance = _with_self_hash(provenance_core, "provenance_self_sha256")
    (t5_dir / "t5_provenance.json").write_bytes(canonical(provenance))

    return {
        "status": "PASS",
        "t5_status": T5_STATUS_NOT_FREEZABLE,
        "bridge32_frozen": False,
        "diagnostic_k8_required": True,
        "diagnostic_k8_authorized": False,
        "audit_self_sha256": audit["audit_self_sha256"],
        "disposition_self_sha256": disposition["disposition_self_sha256"],
        "diagnostic_packet_self_sha256": diagnostic_packet["diagnostic_packet_self_sha256"],
        "receipt_template_self_sha256": owner_receipt_template["receipt_template_self_sha256"],
        "remediation_record_self_sha256": remediation["remediation_record_self_sha256"],
        "provenance_self_sha256": provenance["provenance_self_sha256"],
        "fwr_in_band_c15": len(
            audit["audit"]["B_probe_eligibility"]["in_band_2_to_6_of_8_tasks"]["control_C15"]
        ),
        "fwr_in_band_c15_fwrp2": len(
            audit["audit"]["B_probe_eligibility"]["in_band_2_to_6_of_8_tasks"][
                "treatment_C15_FWRP2"
            ]
        ),
        "bridge_candidates": 24,
        "bridge_c15_strict_in_band": 0,
    }


def verify_evidence(
    *,
    live_dir: Path = DEFAULT_LIVE_EVIDENCE_DIR,
    candidates_dir: Path = DEFAULT_BRIDGE_CANDIDATES_DIR,
    bridge_k8_dir: Path = DEFAULT_BRIDGE_K8_DIR,
    bridge_k8_evidence_dir: Path = DEFAULT_BRIDGE_K8_EVIDENCE_DIR,
    t2a_dir: Path = DEFAULT_T2A_DIR,
    t2b_dir: Path = DEFAULT_T2B_DIR,
    t2d_dir: Path = DEFAULT_T2D_DIR,
    p2_admission_dir: Path = DEFAULT_P2_ADMISSION_DIR,
    p2_corrected_probe_dir: Path = DEFAULT_P2_CORRECTED_PROBE_DIR,
    amendment_dir: Path = DEFAULT_AMENDMENT_DIR,
    measurement_dir: Path = DEFAULT_MEASUREMENT_DIR,
    t5_dir: Path = DEFAULT_T5_EVIDENCE_DIR,
) -> dict[str, Any]:
    t5_dir = Path(t5_dir)
    audit_core = build_audit(
        live_dir=live_dir,
        candidates_dir=candidates_dir,
        bridge_k8_dir=bridge_k8_dir,
        bridge_k8_evidence_dir=bridge_k8_evidence_dir,
        t2a_dir=t2a_dir,
        t2b_dir=t2b_dir,
        t2d_dir=t2d_dir,
        p2_admission_dir=p2_admission_dir,
        p2_corrected_probe_dir=p2_corrected_probe_dir,
        amendment_dir=amendment_dir,
        measurement_dir=measurement_dir,
    )
    expected_audit = _with_self_hash(audit_core, "audit_self_sha256")
    expected_disposition = _with_self_hash(audit_core["disposition"], "disposition_self_sha256")
    expected_remediation = _with_self_hash(
        build_remediation_record(
            audit=expected_audit,
            disposition=expected_disposition,
            diagnostic_packet=audit_core["diagnostic_packet"],
            receipt=audit_core["owner_receipt_template"],
        ),
        "remediation_record_self_sha256",
    )
    expected_outputs = {
        "t5_audit.json": canonical(expected_audit),
        "t5_disposition.json": canonical(expected_disposition),
        "diagnostic_k8_request_packet.json": canonical(audit_core["diagnostic_packet"]),
        "diagnostic_k8_owner_receipt.template.json": canonical(
            audit_core["owner_receipt_template"]
        ),
        "remediation_record.json": canonical(expected_remediation),
    }
    for name, expected in expected_outputs.items():
        path = t5_dir / name
        _require(path.is_file(), f"evidence missing: {path}")
        _require(path.read_bytes() == expected, f"evidence bytes drift: {name}")

    audit_path = t5_dir / "t5_audit.json"
    disposition_path = t5_dir / "t5_disposition.json"
    packet_path = t5_dir / "diagnostic_k8_request_packet.json"
    receipt_path = t5_dir / "diagnostic_k8_owner_receipt.template.json"
    remediation_path = t5_dir / "remediation_record.json"
    audit_hash = verify_self_hash(audit_path, "audit_self_sha256")
    disposition_hash = verify_self_hash(disposition_path, "disposition_self_sha256")
    diagnostic_packet_hash = verify_self_hash(packet_path, "diagnostic_packet_self_sha256")
    receipt_template_hash = verify_self_hash(receipt_path, "receipt_template_self_sha256")
    remediation_hash = verify_self_hash(remediation_path, "remediation_record_self_sha256")
    provenance_hash = verify_self_hash(t5_dir / "t5_provenance.json", "provenance_self_sha256")

    packet = _json_object(packet_path)
    receipt = _json_object(receipt_path)
    _require(
        receipt.get("diagnostic_packet_self_sha256") == packet.get("diagnostic_packet_self_sha256"),
        "receipt/packet self-hash mismatch",
    )
    _require(
        receipt.get("diagnostic_packet_file_sha256") == sha256_bytes(canonical(packet)),
        "receipt/packet file binding mismatch",
    )
    expected_auth = {
        "diagnostic_k8": False,
        "grpo": False,
        "training": False,
        "sft": False,
        "formal_eval": False,
        "checkpoint_promotion": False,
        "bridge32_freeze": False,
        "provider_generation": False,
        "commit": False,
        "push": False,
    }
    _require(receipt.get("authorization") == expected_auth, "receipt authorization scope drift")

    provenance = _json_object(t5_dir / "t5_provenance.json")
    _require(provenance.get("execution_authorized") is False, "provenance authorization flag")
    _require(provenance.get("bridge32_frozen") is False, "bridge32 must not be frozen")
    _require(provenance.get("k8") is False, "k8 must be false")
    _require(provenance.get("grpo") is False, "grpo must be false")
    outputs = provenance.get("output_sha256") or {}
    for name in expected_outputs:
        _require(
            outputs.get(name) == file_sha256(t5_dir / name),
            f"provenance output pin: {name}",
        )
    module_pin = (provenance.get("source_file_digests") or {}).get("phase6/plan030_p4_t5_audit.py")
    _require(module_pin == file_sha256(Path(__file__).resolve()), "module digest pin")

    audit = _json_object(audit_path)
    _require(audit.get("bridge32_frozen") is False, "audit bridge32 must not be frozen")
    _require(
        audit.get("disposition", {}).get("t5_status") == T5_STATUS_NOT_FREEZABLE,
        "t5 status pin",
    )
    _require(
        audit.get("diagnostic_packet", {}).get("executed") is False,
        "diagnostic packet must not be executed",
    )
    receipt = _json_object(receipt_path)
    _require(receipt.get("grpo_authorized") is False, "receipt must not authorize GRPO")
    _require(receipt.get("diagnostic_k8_authorized") is False, "receipt template unsigned")
    return {
        "status": "PASS",
        "t5_status": T5_STATUS_NOT_FREEZABLE,
        "audit_self_sha256": audit_hash,
        "disposition_self_sha256": disposition_hash,
        "diagnostic_packet_self_sha256": diagnostic_packet_hash,
        "receipt_template_self_sha256": receipt_template_hash,
        "remediation_record_self_sha256": remediation_hash,
        "provenance_self_sha256": provenance_hash,
        "bridge32_frozen": False,
        "diagnostic_k8_required": True,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plan 030 P4-T5 CPU-only audit")
    parser.add_argument("command", choices=("build", "verify"))
    parser.add_argument("--live-dir", type=Path, default=DEFAULT_LIVE_EVIDENCE_DIR)
    parser.add_argument("--amendment-dir", type=Path, default=DEFAULT_AMENDMENT_DIR)
    parser.add_argument("--measurement-dir", type=Path, default=DEFAULT_MEASUREMENT_DIR)
    parser.add_argument("--t5-dir", type=Path, default=DEFAULT_T5_EVIDENCE_DIR)
    args = parser.parse_args(argv)
    try:
        result = (
            write_evidence(
                live_dir=args.live_dir,
                amendment_dir=args.amendment_dir,
                measurement_dir=args.measurement_dir,
                t5_dir=args.t5_dir,
            )
            if args.command == "build"
            else verify_evidence(
                live_dir=args.live_dir,
                amendment_dir=args.amendment_dir,
                measurement_dir=args.measurement_dir,
                t5_dir=args.t5_dir,
            )
        )
    except T5AuditError as exc:
        print(f"P4_T5_AUDIT_FAIL_CLOSED: {exc}")
        return 2
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
