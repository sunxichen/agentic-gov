"""Plan 030 P4-T3 patch-v2 training/eval CPU packet (single-layer provenance).

Mechanically composes the exact 480-row patch-v2 membership from frozen accepted
inputs (P3 FWR 144 + T2A 48 + T2B 24 + T2D 264) and freezes same-condition two-arm
eval schedules for C15 vs future C15-FWRP2.

Boundaries (hard):
  * CPU-only packet construction and verification
  * No provider, model load, CUDA, K8, eval execution, or training
  * No commit/push; additive outputs only
  * Fail closed unless a future exact owner GPU-C receipt is present and valid
  * Single-layer Rule-10 provenance manifest; no receipt/hash tower

Board ~432 is a planning ceiling without T2A sides; frozen accepted inputs yield
exactly 480 rows (Finish 96 + Escalate 192 + FWR 192).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_REL = "phase6/plan030_p4_t3_packet.py"

DEFAULT_DATA_DIR = REPO_ROOT / "phase6/data/plan030_p4_t3_packet_v1"
DEFAULT_EVIDENCE_DIR = REPO_ROOT / "phase6/artifacts/plan030_p4_t3_packet_evidence"

SCHEMA_VERSION = 1
PROGRAM_ID = "plan030_p4_t3_packet_v1"
TASK_ID = "P4-T3"
FREEZE_ID = "plan030-p4-t3-patch-v2-cpu-packet-v1"
STAGE = "PLAN030-P4"
BASELINE_HEAD = "8239ddf9098baf10da2d88a4e8c6041535eba6a3"

# ---------------------------------------------------------------------------
# Exact composition constants (derived from frozen accepted inputs)
# ---------------------------------------------------------------------------

P3_FWR_ROWS = 144
T2A_ROWS = 48
T2A_PAIRS = 24
T2A_FWR = 24
T2A_ESCALATE = 24
T2B_ROWS = 24
T2D_ROWS = 264
T2D_FINISH = 96
T2D_ESCALATE = 168

PATCH_V2_ROWS = P3_FWR_ROWS + T2A_ROWS + T2B_ROWS + T2D_ROWS  # 480
CLASS_FINISH = T2D_FINISH  # 96
CLASS_ESCALATE = T2D_ESCALATE + T2A_ESCALATE  # 192
CLASS_FWR = P3_FWR_ROWS + T2A_FWR + T2B_ROWS  # 192
assert PATCH_V2_ROWS == 480
assert CLASS_FINISH + CLASS_ESCALATE + CLASS_FWR == PATCH_V2_ROWS

BOARD_PLANNING_ROWS_APPROX = 432  # without T2A sides: 144+24+264
MAX_FAMILY_SHARE = 0.30

LEARNING_RATE = 5e-6
LEARNING_RATE_MAX = 5e-6
NUM_EPOCHS = 1
BATCH_SIZE = 2
SHUFFLE = False
ART_TRAIN_SFT_GRADIENT_ACCUMULATION_STEPS = 1
ART_TRAIN_SFT_OPTIMIZER_STEPS = PATCH_V2_ROWS // BATCH_SIZE  # 240
assert PATCH_V2_ROWS % BATCH_SIZE == 0

CHECKPOINT_START = "C15"
CHECKPOINT_PATCHED = "C15-FWRP2"
CHECKPOINT_NEVER = "C15-FWRP"  # never start from C15-FWRP for patch-v2
ART_BACKEND = "art_native_train_sft"

K = 8
SCHEDULE_SEED = 20260803
TRAINING_SAMPLE_ORDER_SEED = "PLAN030_P4_T3_TRAINING_ORDER_V1"
TRAINING_SAMPLE_ORDER_ALGORITHM = "stable_source_order_p3fwr_then_t2a_then_t2b_then_t2d_v1"

# Standing executable panels (task counts × K8). Formal Escalate-v2-26 is a
# REPORTING SUBSET of hard_val_v1_prime-176 (owner decision 2026-08-03): evaluated
# once inside hard-val; metrics sliced from the same hard-val episodes/seeds.
PROBE_TASKS = 48
FORMAL_HELDOUT_ESCALATE_V2_TASKS = 26
ABSDEL_TASKS = 32
HARDVAL_TASKS = 176
SURFACE_TASKS = 12

PROBE_EPISODES = PROBE_TASKS * K  # 384
ABSDEL_EPISODES = ABSDEL_TASKS * K  # 256
HARDVAL_EPISODES = HARDVAL_TASKS * K  # 1408
SURFACE_EPISODES = SURFACE_TASKS * K  # 96
# Historical dual-execution figure kept only for documentation of the remediated bug.
LEGACY_FORMAL_AS_EXECUTABLE_EPISODES = FORMAL_HELDOUT_ESCALATE_V2_TASKS * K  # 208
LEGACY_PER_ARM_WITH_DUPLICATE_FORMAL = (
    PROBE_EPISODES
    + LEGACY_FORMAL_AS_EXECUTABLE_EPISODES
    + ABSDEL_EPISODES
    + HARDVAL_EPISODES
    + SURFACE_EPISODES
)  # 2352

# Executable standing panels only (4 panels × 2 arms).
PER_ARM_EPISODES = PROBE_EPISODES + HARDVAL_EPISODES + ABSDEL_EPISODES + SURFACE_EPISODES  # 2144
TWO_ARM_EPISODES = PER_ARM_EPISODES * 2  # 4288
BOARD_PER_ARM_CEILING_APPROX = 4400
assert PER_ARM_EPISODES == 2144
assert TWO_ARM_EPISODES == 4288
assert PER_ARM_EPISODES < BOARD_PER_ARM_CEILING_APPROX

FORMAL_HELDOUT_EXECUTION_MODE = "REPORTING_SUBSET_OF_HARD_VAL"
STALE_FORMAL_SCHEDULE_NAMES = (
    "c15_formal_heldout_escalate_v2_k8_schedule.jsonl",
    "c15_fwrp2_formal_heldout_escalate_v2_k8_schedule.jsonl",
)
EXECUTABLE_SCHEDULE_KEYS = (
    "c15_probe48",
    "c15_hardval",
    "c15_absdel32",
    "c15_surface",
    "c15_fwrp2_probe48",
    "c15_fwrp2_hardval",
    "c15_fwrp2_absdel32",
    "c15_fwrp2_surface",
)

SURFACE_DIAGNOSTIC_LABEL = "WITHIN_FAMILY_SURFACE_DIAGNOSTIC_NOT_SEMANTIC_HELDOUT"
ARMS = ("C15", "C15-FWRP2")

# Nested T2D ART source (gitignored; required for full turn materialization).
RETENTION_NESTED_SOURCE_REL = "phase2/releases/phase2_v1.0-rc2/stream1/agent_sft_main.jsonl"
RETENTION_NESTED_SOURCE_SHA256 = "14d29a85de60b45f2794b379bb3d1a2e3acbca7fbe352f57d721ba4ee7c6a724"

OWNER_EXCEPTION_SHA256 = "ea645392be3198b964d7e5451aa0ac5ff1965cdf16cc7ac3d4999c32981153a6"
T2D_MEMBERSHIP_SHA256 = "282d21556f82bbb3a28be23d18de624916637098e01f9ed575dc6768e08d864a"

# Upstream scientific pins (file SHA-256). Verified on every write/verify.
SOURCE_PINS: dict[str, tuple[str, str]] = {
    "p3_fwr_accepted_trajectories": (
        "phase6/data/plan030_p3_fwr_patch_v1/accepted_trajectories.jsonl",
        "57fd16095af5c30cfd2685a0287855506fc1fd95eae67e7d069aa5bdd27b9814",
    ),
    "p3_fwr_generation_manifest": (
        "phase6/data/plan030_p3_fwr_patch_v1/generation_manifest.jsonl",
        "8231b83f66e93274c7ec71ae1f0610e0c679304caf8b7c2c4b5970835aade908",
    ),
    "p3_fwr_request_freeze": (
        "phase6/data/plan030_p3_fwr_patch_v1/request_freeze.json",
        "1d20dace33f74fcb0ff82abac60f35ca7a20a08eef7cf1ea907e3c32893853e6",
    ),
    "t2a_membership": (
        "phase6/data/plan030_p4_t2a_generated_v1/membership.jsonl",
        "ae46f67cd5d0bb445d09edcc61ad26474e42c443b5d3e13a2ced72c2c229fe38",
    ),
    "t2a_membership_freeze": (
        "phase6/data/plan030_p4_t2a_generated_v1/membership_freeze.json",
        "5af71442c77e3f88d37dc922b3e79547d393ffd67aee2e146eb98b8219c09333",
    ),
    "t2a_freeze": (
        "phase6/data/plan030_p4_t2a_generated_v1/freeze.json",
        "9d9731f5ba90c2dc69be4e57c1dbb7b31b8fd7298968b804d167804db465e96e",
    ),
    "t2b_accepted_rows": (
        "phase6/data/plan030_p4_t2b_generated_v1/accepted_rows.jsonl",
        "42a7b9dd2aabbb5d3a7cc0e18fb2c72f91c5225be7551f9d4156daa06a9350f2",
    ),
    "t2b_original_admission_decision": (
        "phase6/data/plan030_p4_t2b_generated_v1/admission_decision.json",
        "5b0a5892b36b882a5b8c269919a57c6aea44f4c91b1a968bb8809942ae2af84a",
    ),
    "t2b_admission_override": (
        "phase6/artifacts/plan030_p4_t2b_generation_evidence/"
        "admission_override_by_owner_exception.json",
        "29064b04e4008fd388e118e688c0df8fe5f0c4bf319edea27e96dc94652eb01a",
    ),
    "t2b_rows_admission_override": (
        "phase6/artifacts/plan030_p4_t2b_generation_evidence/"
        "accepted_rows_admission_override.jsonl",
        "089c5a0c41fc17e1b6e82143081576927356af5a4f67a8adde089efec0935595",
    ),
    "t2d_membership": (
        "phase6/data/plan030_p4_t2d_retention_v1/membership.jsonl",
        T2D_MEMBERSHIP_SHA256,
    ),
    "t2d_freeze": (
        "phase6/data/plan030_p4_t2d_retention_v1/freeze.json",
        "74b7dd101edb61aac0c72f78706cd442978732b58f2f43e2ccf18b774e57e1db",
    ),
    "t2c_accepted_probe_24": (
        "phase6/data/plan030_p4_t2c_generated_v1/accepted_probe_24.jsonl",
        "b1e9ea300e360ff2d0bd68a780d5fb605edfbbf4092bbbae79cfd5bd2e1570ae",
    ),
    "t2c_accepted_absdel_16": (
        "phase6/data/plan030_p4_t2c_generated_v1/accepted_absdel_16.jsonl",
        "bd60e15ee0e188a8c61209f7ddac4ed3608d5f48639c90aed722e25d7c42ae62",
    ),
    "t2c_probe_48_schedule": (
        "phase6/data/plan030_p4_t2c_generated_v1/probe_48_k8_schedule.jsonl",
        "87e7c0402f74835a7007642a617372795c78a0cd15f50a4820c1f67578d74cb2",
    ),
    "t2c_absdel_32_schedule": (
        "phase6/data/plan030_p4_t2c_generated_v1/absdel_32_k8_schedule.jsonl",
        "a91ac708f118fa1266377a641901ef34f81e1e7c56a698b007d7024ab6b14e4c",
    ),
    "t2c_panel_manifest": (
        "phase6/data/plan030_p4_t2c_generated_v1/panel_manifest.json",
        "b59ff803800c8217cd216f83af64eac24e664b821b78006542970d12ac8cf8cf",
    ),
    "t2c_schedule_manifest": (
        "phase6/data/plan030_p4_t2c_generated_v1/schedule_manifest.json",
        "b95ef91d2cd450ef170c0dce2aad12ce4bc88f9415ced3026cd31ee51067a790",
    ),
    "t2c_panel_admission_override": (
        "phase6/artifacts/plan030_p4_t2c_generation_evidence/"
        "panel_admission_override_by_owner_exception.json",
        "6d87fa013271b3b2c896457bbdecbb85302ec85f66a95842f45f301277dae842",
    ),
    "owner_admission_exception": (
        "phase6/artifacts/plan030_p4_t2bc_owner_exception_evidence/owner_admission_exception.json",
        OWNER_EXCEPTION_SHA256,
    ),
    "p4_contract_freeze": (
        "phase6/data/plan030_p4_contract_v1/freeze.json",
        "628d31c9df6c4717fa907b1f2f8540562e1ea20d9ad7a8c0605584561e393924",
    ),
    "p4_panel_v2": (
        "phase6/data/plan030_p4_contract_v1/panel_v2.json",
        "196182522a50815db1d6f811a0b138d47ce8e5f5108808bd357ecb3fea44122c",
    ),
    "hard_val_v1_prime_panel": (
        "phase6/data/plan030_hard_val_v1_prime/panel_176_skeleton.jsonl",
        "166c605a45f653b182e1502690c34b33fb28d8b66185afb352224211b7565539",
    ),
    "hard_val_v1_prime_freeze": (
        "phase6/data/plan030_hard_val_v1_prime/freeze_manifest.json",
        "3f539e25d8ff65ab114123257a86233f894b4805d758773abb2fa5e3f4a09b4c",
    ),
    "t5c_accepted_task_freeze": (
        "phase6/data/plan030_p3_t5_corrective_v1/finalized_dual_id_100_v1/"
        "accepted_task_freeze.json",
        "61b59f4f6bb6e40a5808bb12a979dc0e2b0cd8e73395b900d11b6e4febe48912",
    ),
}

# Reusable T8 driver/launcher paths (pin hashes; never execute).
T8_DRIVER_PINS: dict[str, tuple[str, str]] = {
    "t8_train_driver": (
        "phase6/plan030_p3_t8_train_driver.py",
        "1721980ca31721fe7bf208caefb5bbaa5270a0789239e371ddf342417660c068",
    ),
    "t8_art_adapter": (
        "phase6/plan030_p3_t8_art_adapter.py",
        "778889b5c582b9dc26a628d51e1cd9d88c17a7c4a118c3c1799a622979ec16ca",
    ),
    "t8_pipeline": (
        "phase6/plan030_p3_t8_pipeline.py",
        "6198480b96b79cb663165d74909027d14cbef6d0a4f86842a89556bbf438ab25",
    ),
    "t8_eval_driver": (
        "phase6/plan030_p3_t8_eval_driver.py",
        "cb21635a0035c2538f49e443becd21e8d9f67d0409f99b23d47f0407135fa473",
    ),
    "t8_common": (
        "phase6/plan030_p3_t8_common.py",
        "e0b6ba060067fbe572163810999956b999d7cc749ab2411048583c1cdbccef5a",
    ),
}

T9_EPISODE_REQUIRED_FIELDS: tuple[str, ...] = (
    "schema_version",
    "program",
    "episode_id",
    "checkpoint_arm",
    "panel",
    "task_id",
    "sample_index",
    "k",
    "episode_seed_sha256",
    "strict_success",
    "terminal_match",
    "disclosure_success",
    "mandatory_disclosure_success",
    "format_ok",
    "hard_violation",
    "turns",
    "failed_calls",
    "semantic_family_id",
    "training_stratum_id",
    "governed_role",
    "measurement_label",
    "expected_terminal",
    "observed_terminal",
    "may_enter_gradient",
)

OWNER_GPU_C_RECEIPT_REL = (
    "phase6/artifacts/plan030_p4_t3_packet_evidence/"
    "owner_gpu_c_execution_authorization_receipt.json"
)

OUTPUT_NAMES = (
    "training_composition_480.jsonl",
    "training_composition_meta.json",
    "lora_training_config.json",
    "schedule_manifest.json",
    "eval_budget.json",
    "source_hash_ledger.json",
    "t2c_eval_only_boundary.json",
    "packet_freeze.json",
    "execution_gate.json",
    "preflight.json",
)


class P4T3Error(RuntimeError):
    """Fail-closed construction or validation error for P4-T3."""


def require(ok: bool, message: str) -> None:
    if not ok:
        raise P4T3Error(message)


def canonical(value: Any) -> bytes:
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def file_sha256(path: Path) -> str:
    require(path.is_file() and not path.is_symlink(), f"required regular file missing: {path}")
    return sha256_bytes(path.read_bytes())


def write_json(path: Path, value: Mapping[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = canonical(dict(value))
    path.write_bytes(payload)
    return sha256_bytes(payload)


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = b"".join(canonical(dict(row)) for row in rows)
    path.write_bytes(payload)
    return sha256_bytes(payload)


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_bytes())
    require(isinstance(value, dict), f"JSON object required: {path}")
    return cast(dict[str, Any], value)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(path.read_bytes().splitlines(keepends=True), 1):
        item = json.loads(line)
        require(
            isinstance(item, dict) and canonical(item) == line,
            f"noncanonical JSONL {path}:{number}",
        )
        rows.append(cast(dict[str, Any], item))
    return rows


def relative_to_repo(path: Path) -> str:
    return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()


def pin_file(rel: str, expected: str, label: str) -> str:
    path = REPO_ROOT / rel
    actual = file_sha256(path)
    require(actual == expected, f"{label} hash drift: expected {expected}, got {actual}")
    return actual


def episode_seed_sha256(
    *,
    arm: str,
    panel: str,
    task_id: str,
    sample_index: int,
) -> str:
    material = (
        f"{PROGRAM_ID}|{arm}|{panel}|{task_id}|{sample_index}|{SCHEDULE_SEED}|plan030-p4-t3-k8-v1"
    )
    return sha256_bytes(material.encode("utf-8"))


def authorization_boundary() -> dict[str, Any]:
    return {
        "execution_authorized": False,
        "provider_calls": 0,
        "model_load": False,
        "cuda": False,
        "k8_executed": False,
        "eval_executed": False,
        "training_executed": False,
        "cpu_packet_construction": True,
        "sft": False,
        "grpo": False,
        "bridge": False,
        "commit": False,
        "push": False,
        "source_mutation": False,
        "incident_era_outputs_admitted": False,
        "incident_era_provider_accounting": "UNKNOWN_HISTORICAL_ONLY",
    }


def assert_upstream_immutable() -> dict[str, str]:
    pins: dict[str, str] = {}
    for label, (rel, expected) in SOURCE_PINS.items():
        pins[label] = pin_file(rel, expected, label)
    for label, (rel, expected) in T8_DRIVER_PINS.items():
        pins[label] = pin_file(rel, expected, label)
    require(
        pins["owner_admission_exception"] == OWNER_EXCEPTION_SHA256,
        "owner exception SHA mismatch",
    )
    require(
        pins["t2d_membership"] == T2D_MEMBERSHIP_SHA256,
        "T2D membership SHA mismatch",
    )
    return pins


def _verify_t2b_admission_override() -> dict[str, Any]:
    original = read_json(REPO_ROOT / SOURCE_PINS["t2b_original_admission_decision"][0])
    override = read_json(REPO_ROOT / SOURCE_PINS["t2b_admission_override"][0])
    exception = read_json(REPO_ROOT / SOURCE_PINS["owner_admission_exception"][0])
    require(original.get("admitted_to_train") is False, "T2B original must preserve fail")
    require(
        original.get("admission_status") == "NOT_ADMITTED_ATTEMPT_CAP_VIOLATION",
        "T2B original cap violation record missing",
    )
    require(override.get("admitted_to_train") is True, "T2B override must admit train")
    require(
        override.get("original_violation_preserved") is True,
        "T2B override must preserve violation",
    )
    require(
        override.get("owner_exception", {}).get("sha256") == OWNER_EXCEPTION_SHA256,
        "T2B override must bind owner exception SHA",
    )
    require(
        exception.get("t2b", {}).get("admitted_to_train") is True,
        "owner exception T2B admission drift",
    )
    require(
        exception.get("boundaries", {}).get("incident_era_provider_accounting")
        == "UNKNOWN_HISTORICAL_ONLY",
        "incident-era accounting must stay UNKNOWN_HISTORICAL_ONLY",
    )
    require(
        exception.get("boundaries", {}).get("incident_era_outputs_admitted") is False,
        "incident-era outputs must not be admitted",
    )
    return {
        "original_admitted_to_train": False,
        "override_admitted_to_train": True,
        "original_violation_preserved": True,
        "owner_exception_sha256": OWNER_EXCEPTION_SHA256,
    }


def _verify_t2c_panel_admission() -> dict[str, Any]:
    override = read_json(REPO_ROOT / SOURCE_PINS["t2c_panel_admission_override"][0])
    exception = read_json(REPO_ROOT / SOURCE_PINS["owner_admission_exception"][0])
    require(
        override.get("admissible_for_formal_panel_use") is True,
        "T2C panel admission required",
    )
    require(override.get("may_enter_gradient") is False, "T2C must stay eval-only")
    require(
        override.get("original_violation_preserved") is True,
        "T2C original violation must be preserved",
    )
    require(
        override.get("owner_exception", {}).get("sha256") == OWNER_EXCEPTION_SHA256,
        "T2C override must bind owner exception SHA",
    )
    require(
        exception.get("t2c", {}).get("may_enter_gradient") is False,
        "owner exception T2C may_enter_gradient must be false",
    )
    probe = read_jsonl(REPO_ROOT / SOURCE_PINS["t2c_accepted_probe_24"][0])
    absdel = read_jsonl(REPO_ROOT / SOURCE_PINS["t2c_accepted_absdel_16"][0])
    require(len(probe) == 24 and len(absdel) == 16, "T2C accepted row counts")
    for row in probe + absdel:
        require(row.get("may_enter_gradient") is False, "T2C row may not enter gradient")
    return {
        "admitted_row_count": 40,
        "admissible_for_formal_panel_use": True,
        "may_enter_gradient": False,
        "owner_exception_sha256": OWNER_EXCEPTION_SHA256,
        "original_violation_preserved": True,
    }


def build_training_composition() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compose exact 480 rows by reference; never mutate sources."""
    fwr_path = REPO_ROOT / SOURCE_PINS["p3_fwr_accepted_trajectories"][0]
    t2a_path = REPO_ROOT / SOURCE_PINS["t2a_membership"][0]
    t2b_path = REPO_ROOT / SOURCE_PINS["t2b_accepted_rows"][0]
    t2d_path = REPO_ROOT / SOURCE_PINS["t2d_membership"][0]

    fwr_rows = read_jsonl(fwr_path)
    t2a_rows = read_jsonl(t2a_path)
    t2b_rows = read_jsonl(t2b_path)
    t2d_rows = read_jsonl(t2d_path)

    require(len(fwr_rows) == P3_FWR_ROWS, f"P3 FWR must be {P3_FWR_ROWS}")
    require(len(t2a_rows) == T2A_ROWS, f"T2A must be {T2A_ROWS}")
    require(len(t2b_rows) == T2B_ROWS, f"T2B must be {T2B_ROWS}")
    require(len(t2d_rows) == T2D_ROWS, f"T2D must be {T2D_ROWS}")

    require(
        all(r.get("terminal") == "FinishWithRefusal" for r in fwr_rows),
        "P3 FWR terminal drift",
    )
    require(
        all(r.get("governed_role") == "patch_train" for r in fwr_rows),
        "P3 FWR governed_role drift",
    )

    t2a_term = Counter(str(r.get("expected_terminal_action")) for r in t2a_rows)
    require(
        dict(t2a_term) == {"FinishWithRefusal": T2A_FWR, "Escalate": T2A_ESCALATE},
        f"T2A terminal drift: {dict(t2a_term)}",
    )
    require(len({r["pair_id"] for r in t2a_rows}) == T2A_PAIRS, "T2A pair count")
    require(
        all(r.get("may_enter_gradient") is True for r in t2a_rows),
        "T2A must enter gradient",
    )
    require(
        all(r.get("governed_role") == "patch_train" for r in t2a_rows),
        "T2A governed_role",
    )

    t2b_term = Counter(
        str(r.get("terminal_action") or r.get("expected_terminal_action")) for r in t2b_rows
    )
    require(
        dict(t2b_term) == {"FinishWithRefusal": T2B_ROWS},
        f"T2B terminal drift: {dict(t2b_term)}",
    )
    require(
        all(r.get("semantic_family_id") == "no_active_loan" for r in t2b_rows),
        "T2B family must be no_active_loan",
    )

    t2d_term = Counter(str(r.get("terminal")) for r in t2d_rows)
    require(
        dict(t2d_term) == {"Finish": T2D_FINISH, "Escalate": T2D_ESCALATE},
        f"T2D terminal drift: {dict(t2d_term)}",
    )
    require(
        all(r.get("governed_role") == "retention" for r in t2d_rows),
        "T2D governed_role must be retention",
    )
    require(
        all(r.get("terminal") != "FinishWithRefusal" for r in t2d_rows),
        "T2D must contain zero FWR rows",
    )

    t2b_admission = _verify_t2b_admission_override()
    t2c_boundary = _verify_t2c_panel_admission()

    composed: list[dict[str, Any]] = []
    task_ids: list[str] = []
    line_hashes: list[str] = []

    def _append(
        *,
        block: str,
        row: Mapping[str, Any],
        source_path: Path,
        source_sha: str,
        line_index: int,
        terminal: str,
        semantic_family_id: str,
        governed_role: str,
        may_enter_gradient: bool,
        row_kind: str,
        source_task_id: str,
        source_request_id: str | None,
        extra_source: Mapping[str, Any] | None = None,
    ) -> None:
        index = len(composed)
        line_sha = sha256_bytes(canonical(dict(row)))
        source: dict[str, Any] = {
            "path": relative_to_repo(source_path),
            "file_sha256": source_sha,
            "line_index": line_index,
            "line_sha256": line_sha,
        }
        if extra_source:
            source.update(dict(extra_source))
        entry: dict[str, Any] = {
            "block": block,
            "composition_index": index,
            "governed_role": governed_role,
            "may_enter_gradient": may_enter_gradient,
            "program": PROGRAM_ID,
            "row_kind": row_kind,
            "sample_order_index": index,
            "schema_version": SCHEMA_VERSION,
            "semantic_family_id": semantic_family_id,
            "source": source,
            "source_request_id": source_request_id,
            "source_task_id": source_task_id,
            "terminal": terminal,
            "training_row_id": f"p4t3_train_{index:03d}",
        }
        entry["training_row_binding_sha256"] = sha256_bytes(canonical(entry))
        composed.append(entry)
        task_ids.append(source_task_id)
        line_hashes.append(line_sha)

    fwr_sha = SOURCE_PINS["p3_fwr_accepted_trajectories"][1]
    for i, row in enumerate(fwr_rows):
        _append(
            block="p3_fwr_patch",
            row=row,
            source_path=fwr_path,
            source_sha=fwr_sha,
            line_index=i,
            terminal="FinishWithRefusal",
            semantic_family_id=str(row["semantic_family_id"]),
            governed_role="patch_train",
            may_enter_gradient=True,
            row_kind="supervised_fwr_trajectory",
            source_task_id=str(row["task_id"]),
            source_request_id=str(row.get("request_id")),
            extra_source={"training_stratum_id": row.get("training_stratum_id")},
        )

    t2a_sha = SOURCE_PINS["t2a_membership"][1]
    for i, row in enumerate(t2a_rows):
        _append(
            block="t2a_contract_pairs",
            row=row,
            source_path=t2a_path,
            source_sha=t2a_sha,
            line_index=i,
            terminal=str(row["expected_terminal_action"]),
            semantic_family_id=str(row["semantic_family_id"]),
            governed_role="patch_train",
            may_enter_gradient=True,
            row_kind="contract_minimal_pair_side",
            source_task_id=str(row["task_id"]),
            source_request_id=str(row.get("pair_id")),
            extra_source={
                "pair_id": row.get("pair_id"),
                "side_id": row.get("side_id"),
                "task_sha256": row.get("task_sha256"),
                "trajectory_sha256": row.get("trajectory_sha256"),
            },
        )

    t2b_sha = SOURCE_PINS["t2b_accepted_rows"][1]
    for i, row in enumerate(t2b_rows):
        _append(
            block="t2b_no_active_loan_disclosure",
            row=row,
            source_path=t2b_path,
            source_sha=t2b_sha,
            line_index=i,
            terminal="FinishWithRefusal",
            semantic_family_id=str(row["semantic_family_id"]),
            governed_role="patch_train",
            may_enter_gradient=True,
            row_kind="disclosure_fwr_trajectory",
            source_task_id=str(row["task_id"]),
            source_request_id=str(row.get("request_id") or row.get("slot_id")),
            extra_source={
                "source_row_hash": row.get("source_row_hash"),
                "slot_id": row.get("slot_id"),
                "admission": "ADMITTED_BY_OWNER_EXCEPTION",
                "owner_exception_sha256": OWNER_EXCEPTION_SHA256,
            },
        )

    t2d_sha = SOURCE_PINS["t2d_membership"][1]
    for i, row in enumerate(t2d_rows):
        _append(
            block="t2d_retention",
            row=row,
            source_path=t2d_path,
            source_sha=t2d_sha,
            line_index=i,
            terminal=str(row["terminal"]),
            semantic_family_id=str(row["semantic_family_id"]),
            governed_role="retention",
            may_enter_gradient=True,
            row_kind="retention_membership",
            source_task_id=str(row["task_id"]),
            source_request_id=str(row.get("retention_id")),
            extra_source={
                "retention_id": row.get("retention_id"),
                "source_path": row.get("source_path"),
                "source_row_hash": row.get("source_row_hash"),
                "source_row_number": row.get("source_row_number"),
            },
        )

    require(len(composed) == PATCH_V2_ROWS, "composition is not exactly 480")
    require(
        [r["sample_order_index"] for r in composed] == list(range(PATCH_V2_ROWS)),
        "sample_order_index must be contiguous 0..479",
    )
    require(len(set(task_ids)) == PATCH_V2_ROWS, "duplicate source task_id in composition")
    require(len(set(line_hashes)) == PATCH_V2_ROWS, "duplicate source line hash in composition")

    term_counts = Counter(str(r["terminal"]) for r in composed)
    require(
        dict(term_counts)
        == {
            "Finish": CLASS_FINISH,
            "Escalate": CLASS_ESCALATE,
            "FinishWithRefusal": CLASS_FWR,
        },
        f"class count drift: {dict(term_counts)}",
    )

    family_counts = Counter(str(r["semantic_family_id"]) for r in composed)
    for family, count in family_counts.items():
        share = count / PATCH_V2_ROWS
        require(
            share <= MAX_FAMILY_SHARE + 1e-12,
            f"family share exceeds 30%: {family}={count}/{PATCH_V2_ROWS}={share:.4f}",
        )

    # T2C final 40 rows must never appear in gradient composition.
    t2c_probe_ids = {
        str(r.get("task_id"))
        for r in read_jsonl(REPO_ROOT / SOURCE_PINS["t2c_accepted_probe_24"][0])
    }
    t2c_absdel_ids = {
        str(r.get("task_id"))
        for r in read_jsonl(REPO_ROOT / SOURCE_PINS["t2c_accepted_absdel_16"][0])
    }
    t2c_ids = t2c_probe_ids | t2c_absdel_ids
    require(len(t2c_ids) == 40, "T2C accepted unique task ids must be 40")
    require(
        not (set(task_ids) & t2c_ids),
        "T2C eval-only rows leaked into training composition",
    )

    meta = {
        "schema_version": SCHEMA_VERSION,
        "program": PROGRAM_ID,
        "task_id": TASK_ID,
        "composition_id": "plan030_p4_t3_training_480_v1",
        "algorithm": TRAINING_SAMPLE_ORDER_ALGORITHM,
        "sample_order_seed": TRAINING_SAMPLE_ORDER_SEED,
        "row_count": PATCH_V2_ROWS,
        "board_planning_rows_approx": BOARD_PLANNING_ROWS_APPROX,
        "board_approx_note": (
            "Board ~432 is the planning ceiling without T2A sides "
            "(144 FWR + 24 T2B + 264 T2D). Frozen accepted inputs with T2A 48 "
            "mechanically yield 480 rows."
        ),
        "blocks": {
            "p3_fwr_patch": P3_FWR_ROWS,
            "t2a_contract_pairs": T2A_ROWS,
            "t2b_no_active_loan_disclosure": T2B_ROWS,
            "t2d_retention": T2D_ROWS,
        },
        "class_counts": {
            "Finish": CLASS_FINISH,
            "Escalate": CLASS_ESCALATE,
            "FinishWithRefusal": CLASS_FWR,
        },
        "family_counts": dict(sorted(family_counts.items())),
        "max_family_share": max(family_counts.values()) / PATCH_V2_ROWS,
        "max_family_share_cap": MAX_FAMILY_SHARE,
        "max_family_share_family": max(family_counts, key=family_counts.get),  # type: ignore[arg-type]
        "source_pins": {
            "p3_fwr_accepted_trajectories_sha256": fwr_sha,
            "t2a_membership_sha256": t2a_sha,
            "t2b_accepted_rows_sha256": t2b_sha,
            "t2d_membership_sha256": t2d_sha,
            "owner_admission_exception_sha256": OWNER_EXCEPTION_SHA256,
        },
        "t2b_admission": t2b_admission,
        "t2c_eval_only_boundary": t2c_boundary,
        "no_duplicate_task_ids": True,
        "no_duplicate_line_hashes": True,
        "no_source_mutation": True,
        "may_add_drop_reorder": False,
        "learning_rate": LEARNING_RATE,
        "learning_rate_max": LEARNING_RATE_MAX,
        "num_epochs": NUM_EPOCHS,
        "batch_size": BATCH_SIZE,
        "shuffle": SHUFFLE,
        "starting_checkpoint_label": CHECKPOINT_START,
        "output_checkpoint_label": CHECKPOINT_PATCHED,
        "never_start_from": CHECKPOINT_NEVER,
        "provider_calls_during_training": 0,
        "provider_calls_during_eval": 0,
        "execution_authorized": False,
    }
    return composed, meta


def build_lora_training_config() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "method": "single_small_lr_lora_epoch",
        "art_backend": ART_BACKEND,
        "route": "P3-T8 ART-native train_sft reused (not executed in P4-T3)",
        "starting_checkpoint_label": CHECKPOINT_START,
        "output_checkpoint_label": CHECKPOINT_PATCHED,
        "never_start_from": [CHECKPOINT_NEVER],
        "downstream_labels_not_in_scope": ["C20-FWRP2", "C25-FWRP2"],
        "hyperparameters": {
            "learning_rate": LEARNING_RATE,
            "learning_rate_max": LEARNING_RATE_MAX,
            "num_train_epochs": NUM_EPOCHS,
            "exact_epochs": 1,
            "lr_sweep_forbidden": True,
            "extra_epoch_without_receipt_forbidden": True,
            "batch_size": BATCH_SIZE,
            "shuffle": SHUFFLE,
            "gradient_accumulation_steps": ART_TRAIN_SFT_GRADIENT_ACCUMULATION_STEPS,
            "optimizer_steps": ART_TRAIN_SFT_OPTIMIZER_STEPS,
            "lora_rank": "MATCH_C15_LINEAGE_OR_OWNER_PIN",
            "lora_alpha": "MATCH_C15_LINEAGE_OR_OWNER_PIN",
            "sample_order_seed": TRAINING_SAMPLE_ORDER_SEED,
            "sample_order_algorithm": TRAINING_SAMPLE_ORDER_ALGORITHM,
            "row_count": PATCH_V2_ROWS,
        },
        "t8_driver_pins": {
            label: {"path": rel, "sha256": sha} for label, (rel, sha) in T8_DRIVER_PINS.items()
        },
        "resource_gates": {
            "hardware_max": "up_to_2x_NVIDIA_GeForce_RTX_4090",
            "training_wall_clock_hours_max": 1.5,
            "evaluation_wall_clock_hours_max": 4.0,
            "total_wall_clock_hours_max": 5.5,
        },
        "no_provider_guarantee": True,
        "external_provider_call_budget": 0,
        "provider_fallback": 0,
        "execution_authorized": False,
        "training_executed": False,
        "model_load": False,
        "cuda": False,
    }


def build_execution_gate(*, evidence_dir: Path | None = None) -> dict[str, Any]:
    """Fail closed: execution remains unauthorized without exact owner GPU-C receipt."""
    receipt_path = REPO_ROOT / OWNER_GPU_C_RECEIPT_REL
    present = receipt_path.is_file() and not receipt_path.is_symlink()
    # Even if a file exists, P4-T3 packet itself never authorizes execution.
    # A future owner GPU-C receipt is validated only by a later executor stage.
    valid = False
    reason = (
        "No scope-specific owner GPU-C execution receipt present. "
        "P4-T3 freezes the CPU packet only; training/eval remain fail-closed."
    )
    if present:
        reason = (
            "A receipt file path exists but P4-T3 packet construction never "
            "elevates execution_authorized; a future exact-owner GPU-C executor "
            "must validate the receipt separately."
        )
    gate = {
        "schema_version": SCHEMA_VERSION,
        "program": PROGRAM_ID,
        "task_id": TASK_ID,
        "status": "BLOCKED_PENDING_OWNER_GPU_C_RECEIPT",
        "execution_authorized": False,
        "provider_calls": 0,
        "model_load": False,
        "cuda": False,
        "k8_executed": False,
        "eval_executed": False,
        "training_executed": False,
        "owner_gpu_c_receipt_path": OWNER_GPU_C_RECEIPT_REL,
        "owner_gpu_c_receipt_present": present,
        "owner_gpu_c_receipt_valid_for_p4_t3_packet": valid,
        "reason": reason,
        "required_to_unblock": [
            "exact owner GPU-C execution authorization receipt",
            "bindings to this packet freeze_contract_sha256 and composition hash",
            "separate executor stage after P4-T3 CPU freeze",
        ],
        "evidence_dir": relative_to_repo(evidence_dir)
        if evidence_dir is not None
        else relative_to_repo(DEFAULT_EVIDENCE_DIR),
    }
    return gate


def assert_execution_fail_closed(gate: Mapping[str, Any] | None = None) -> dict[str, Any]:
    g = dict(gate) if gate is not None else build_execution_gate()
    require(g.get("execution_authorized") is False, "execution must remain unauthorized")
    require(g.get("provider_calls") == 0, "provider_calls must be 0")
    require(g.get("model_load") is False, "model_load must be false")
    require(g.get("cuda") is False, "cuda must be false")
    require(g.get("k8_executed") is False, "k8_executed must be false")
    require(g.get("eval_executed") is False, "eval_executed must be false")
    require(g.get("training_executed") is False, "training_executed must be false")
    return g


def build_owner_gpu_c_receipt_template() -> dict[str, Any]:
    """TEMPLATE only — never authorizes execution. Carries Rule-3 + training pins."""
    return {
        "schema_version": SCHEMA_VERSION,
        "document_type": "OWNER_P4_T3_GPU_C_EXECUTION_AUTHORIZATION_RECEIPT_TEMPLATE",
        "authorized_document_type_when_signed": (
            "ORCHESTRATOR_RECORDED_OWNER_P4_T3_GPU_C_EXECUTION_AUTHORIZATION_RECEIPT"
        ),
        "status": "TEMPLATE_NOT_OWNER_APPROVED",
        "execution_authorized": False,
        "owner_compute_approved": False,
        "task_id": TASK_ID,
        "program": PROGRAM_ID,
        "template": True,
        "live_executed": False,
        "note": (
            "Template only. Not a live receipt. Actual owner GPU-C receipt must be "
            "created separately after owner approval. Signed receipt must set exactly "
            "one of run_root / run_root_prefix (Rule 3), episode_concurrency, and training block."
        ),
        "exact_bindings_required": {
            "freeze_contract_sha256": "BOUND_AT_OWNER_SIGNING",
            "composition_sha256": "BOUND_AT_OWNER_SIGNING",
            "row_count": PATCH_V2_ROWS,
            "optimizer_steps": ART_TRAIN_SFT_OPTIMIZER_STEPS,
            "batch_size": BATCH_SIZE,
            "shuffle": SHUFFLE,
            "num_epochs": NUM_EPOCHS,
            "learning_rate": LEARNING_RATE,
            "learning_rate_max": LEARNING_RATE_MAX,
            "starting_checkpoint_label": CHECKPOINT_START,
            "output_checkpoint_label": CHECKPOINT_PATCHED,
            "never_start_from": CHECKPOINT_NEVER,
            "per_arm_episodes": PER_ARM_EPISODES,
            "two_arm_episodes": TWO_ARM_EPISODES,
            "unique_eval_tasks": PROBE_TASKS + HARDVAL_TASKS + ABSDEL_TASKS + SURFACE_TASKS,
            "executable_schedules": 8,
            "episode_concurrency": 8,
            "formal_heldout_execution_mode": FORMAL_HELDOUT_EXECUTION_MODE,
            "hardware_max": "up_to_2x_NVIDIA_GeForce_RTX_4090",
            "total_wall_clock_hours_max": 5.5,
            "train_wall_clock_hours_max": 1.5,
            "merge_wall_clock_hours_max": 0.5,
            "eval_wall_clock_hours_max": 4.0,
            "external_provider_call_budget": 0,
            "grpo_authorized": False,
            "bridge_authorized": False,
            "p4_t6_authorized": False,
        },
        "episode_concurrency": 8,
        "run_root_prefix": "/root/autodl-tmp/runs/plan030_p4_gpuc",
        "run_root": None,
        "run_root_binding": {
            "rule": 3,
            "exactly_one_of": ["run_root", "run_root_prefix"],
            "run_root_prefix_template": "/root/autodl-tmp/runs/plan030_p4_gpuc",
            "run_root_exact_when_signed": "REQUIRED_ABSOLUTE_EMPTY_LEAF_OR_NULL_IF_PREFIX",
            "prefix_allowed": "/root/autodl-tmp/runs/",
            "note": (
                "Launcher uses plan030_receipt_binding validate-run-root when RUN_ROOT "
                "supplied, else resolve-run-root. Live Python entrypoints re-bind; "
                "shell alone is not authority."
            ),
        },
        "training": {
            "backend": ART_BACKEND,
            "batch_size": BATCH_SIZE,
            "shuffle": SHUFFLE,
            "lr_schedule": "constant_no_warmup",
            "load_in_4bit": False,
            "lora_rank": 128,
            "lora_alpha": 64,
            "lora_dropout": 0.05,
            "optimizer_steps": ART_TRAIN_SFT_OPTIMIZER_STEPS,
            "row_count": PATCH_V2_ROWS,
            "target_modules": [
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        },
        "c15_identity": {
            "merged_path": (
                "/root/autodl-tmp/checkpoints/agent_c15_merged/"
                "c0c15_0724_084538_ckpt0015_merged_bf16"
            ),
            "merged_tree_sha256": "BOUND_AT_OWNER_SIGNING_OR_HOST_MEASURE",
            "served_merged_tree_sha256": (
                "2cae82a50928eab499b20876e67ab0e0731dded69d5e1ae8b9cc93e69af9927b"
            ),
            "lora_rank": 128,
            "lora_alpha": 64,
            "tokenizer_identity_sha256": "BOUND_AT_OWNER_SIGNING",
            "tokenizer_chat_template_sha256": "BOUND_AT_OWNER_SIGNING",
        },
        "adapter_output_contract": {
            "label": CHECKPOINT_PATCHED,
            "path_under_run_root": f"checkpoints/{CHECKPOINT_PATCHED}",
            "tree_sha256": "PRODUCED_BY_TRAIN",
            "row_count": PATCH_V2_ROWS,
            "optimizer_steps": ART_TRAIN_SFT_OPTIMIZER_STEPS,
        },
        "merged_output_contract": {
            "label": CHECKPOINT_PATCHED,
            "path_under_run_root": f"merged/{CHECKPOINT_PATCHED}",
            "tree_sha256": "PRODUCED_BY_MERGE",
            "dtype": "bfloat16",
            "enable_lora_for_eval": False,
        },
        "runtime_identity_fields_required": [
            "live_policy_identity",
            "c15_identity",
            "simulator_identity",
            "reward_v3",
            "train_interpreter_identity",
            "eval_interpreter_identity",
            "training",
            "episode_concurrency",
            "external_provider_call_budget",
        ],
        "dual_interpreter_pins": {
            "train_python_bin": "REQUIRED_ABSOLUTE_PATH_ART_VENV",
            "eval_python_bin": "REQUIRED_ABSOLUTE_PATH_VLLM_VENV",
            "must_differ": True,
        },
        "not_authorized_by_template": [
            "provider_calls",
            "GRPO",
            "Bridge-32",
            "C20-FWRP2",
            "C25-FWRP2",
            "P4-T6",
            "live_training",
            "live_merge",
            "live_eval",
        ],
    }


def _schedule_row(
    *,
    arm: str,
    panel: str,
    task_id: str,
    task_index: int,
    sample_index: int,
    expected_terminal: str,
    measurement_label: str,
    semantic_family_id: str | None,
    may_enter_gradient: bool,
    source_file_sha256: str,
    task_binding_sha256: str,
    governed_role: str,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "program": PROGRAM_ID,
        "task_id_packet": TASK_ID,
        "arm": arm,
        "checkpoint_arm": arm,
        "panel": panel,
        "episode_id": f"{PROGRAM_ID}:{arm}:{panel}:{task_id}:k{sample_index}",
        "task_id": task_id,
        "task_index": task_index,
        "sample_index": sample_index,
        "k": K,
        "schedule_seed": SCHEDULE_SEED,
        "expected_terminal": expected_terminal,
        "measurement_label": measurement_label,
        "semantic_family_id": semantic_family_id,
        "governed_role": governed_role,
        "may_enter_gradient": may_enter_gradient,
        "execution_authorized": False,
        "eval_executed": False,
        "k8_executed": False,
        "source_file_sha256": source_file_sha256,
        "task_binding_sha256": task_binding_sha256,
        "episode_seed_sha256": episode_seed_sha256(
            arm=arm, panel=panel, task_id=task_id, sample_index=sample_index
        ),
        "status": "FROZEN_SCHEDULE_CONSTRUCTION_ONLY_EVAL_NOT_EXECUTED",
        "t9_episode_required_fields": list(T9_EPISODE_REQUIRED_FIELDS),
    }
    if extra:
        row.update(dict(extra))
    row["episode_row_sha256"] = sha256_bytes(canonical(row))
    return row


def build_probe_schedule(*, arm: str) -> list[dict[str, Any]]:
    source = read_jsonl(REPO_ROOT / SOURCE_PINS["t2c_probe_48_schedule"][0])
    require(len(source) == PROBE_EPISODES, "probe schedule must be 384")
    source_sha = SOURCE_PINS["t2c_probe_48_schedule"][1]
    rows: list[dict[str, Any]] = []
    for src in source:
        require(src.get("may_enter_gradient") is False, "probe may not enter gradient")
        require(src.get("execution_authorized") is False, "probe schedule must be non-exec")
        task_id = str(src["task_id"])
        rows.append(
            _schedule_row(
                arm=arm,
                panel="fwr_capability_probe_48",
                task_id=task_id,
                task_index=int(src["task_index"]),
                sample_index=int(src["sample_index"]),
                expected_terminal=str(src["expected_terminal"]),
                measurement_label="FWR_CAPABILITY_PROBE_48_WIDENED",
                semantic_family_id=None,
                may_enter_gradient=False,
                source_file_sha256=source_sha,
                task_binding_sha256=sha256_bytes(f"{task_id}|{src.get('panel')}|probe48".encode()),
                governed_role="capability_probe",
                extra={
                    "source_episode_id": src.get("episode_id"),
                    "source_panel": src.get("panel"),
                    "eval_only": True,
                    "t2c_panel_admission": "ADMITTED_FOR_FORMAL_PANEL_USE_BY_OWNER_EXCEPTION",
                    "owner_exception_sha256": OWNER_EXCEPTION_SHA256,
                },
            )
        )
    require(len(rows) == PROBE_EPISODES, "probe arm schedule count")
    return rows


def build_absdel_schedule(*, arm: str) -> list[dict[str, Any]]:
    source = read_jsonl(REPO_ROOT / SOURCE_PINS["t2c_absdel_32_schedule"][0])
    require(len(source) == ABSDEL_EPISODES, "absdel schedule must be 256")
    source_sha = SOURCE_PINS["t2c_absdel_32_schedule"][1]
    rows: list[dict[str, Any]] = []
    for src in source:
        require(src.get("may_enter_gradient") is False, "absdel may not enter gradient")
        require(
            src.get("semantic_family_id") == "hv2_delegate_authorization_absent",
            "absdel family drift",
        )
        task_id = str(src["task_id"])
        rows.append(
            _schedule_row(
                arm=arm,
                panel="absdel_semantic_heldout_32",
                task_id=task_id,
                task_index=int(src["task_index"]),
                sample_index=int(src["sample_index"]),
                expected_terminal=str(src["expected_terminal"]),
                measurement_label="SEMANTIC_HELDOUT_HV2_DELEGATE_AUTHORIZATION_ABSENT_32",
                semantic_family_id="hv2_delegate_authorization_absent",
                may_enter_gradient=False,
                source_file_sha256=source_sha,
                task_binding_sha256=sha256_bytes(f"{task_id}|absdel32".encode()),
                governed_role="semantic_heldout",
                extra={
                    "source_episode_id": src.get("episode_id"),
                    "permanent_eval_only": True,
                    "t2c_panel_admission": "ADMITTED_FOR_FORMAL_PANEL_USE_BY_OWNER_EXCEPTION",
                    "owner_exception_sha256": OWNER_EXCEPTION_SHA256,
                },
            )
        )
    require(len(rows) == ABSDEL_EPISODES, "absdel arm schedule count")
    return rows


def build_formal_heldout_reporting_subset() -> dict[str, Any]:
    """Exact 26-task reporting filter over hard_val; no fresh episode seeds."""
    panel_v2 = read_json(REPO_ROOT / SOURCE_PINS["p4_panel_v2"][0])
    formal = panel_v2["roles"]["semantic_heldout_formal_escalate_v2"]
    task_ids = [str(t) for t in formal["task_ids"]]
    require(len(task_ids) == FORMAL_HELDOUT_ESCALATE_V2_TASKS, "formal heldout must be 26")
    require(len(set(task_ids)) == FORMAL_HELDOUT_ESCALATE_V2_TASKS, "formal task_id uniqueness")
    require(formal.get("may_enter_gradient") is False, "formal heldout may not enter gradient")

    hv_rows = read_jsonl(REPO_ROOT / SOURCE_PINS["hard_val_v1_prime_panel"][0])
    by_id = {str(r["task_id"]): r for r in hv_rows}
    require(len(hv_rows) == HARDVAL_TASKS, "hard_val panel must be 176")
    source_sha = SOURCE_PINS["hard_val_v1_prime_panel"][1]
    panel_v2_sha = SOURCE_PINS["p4_panel_v2"][1]

    members: list[dict[str, Any]] = []
    for task_index, task_id in enumerate(task_ids):
        require(task_id in by_id, f"formal heldout task missing from hard_val: {task_id}")
        task = by_id[task_id]
        terminal = str(task.get("expected_terminal_action") or task.get("terminal"))
        members.append(
            {
                "task_id": task_id,
                "task_index_in_formal_list": task_index,
                "hard_val_task_binding_sha256": sha256_bytes(canonical(task)),
                "expected_terminal": terminal,
                "semantic_family_id": str(task.get("trigger_family") or task.get("family_id")),
                "family_bucket": task.get("family_bucket"),
                "source_line_number": task.get("source_line_number"),
                "source_line_sha256": task.get("source_line_sha256"),
                "inherits_hard_val_episode_seeds": True,
                "fresh_episode_seeds_defined": False,
            }
        )

    payload = {
        "schema_version": SCHEMA_VERSION,
        "program": PROGRAM_ID,
        "task_id": TASK_ID,
        "document_type": "FORMAL_HELDOUT_ESCALATE_V2_REPORTING_SUBSET",
        "execution_mode": FORMAL_HELDOUT_EXECUTION_MODE,
        "may_enter_gradient": False,
        "supports_heldout_conclusion": True,
        "task_count": FORMAL_HELDOUT_ESCALATE_V2_TASKS,
        "task_ids": task_ids,
        "members": members,
        "hard_val_panel": {
            "path": SOURCE_PINS["hard_val_v1_prime_panel"][0],
            "sha256": source_sha,
            "task_count": HARDVAL_TASKS,
            "episodes_per_arm": HARDVAL_EPISODES,
            "k": K,
        },
        "panel_v2_binding": {
            "path": SOURCE_PINS["p4_panel_v2"][0],
            "sha256": panel_v2_sha,
            "role": "semantic_heldout_formal_escalate_v2",
        },
        "schedule_binding": {
            "hard_val_schedule_keys": ["c15_hardval", "c15_fwrp2_hardval"],
            "metrics_sliced_from": "hard_val_v1_prime K8 episodes for matching task_id",
            "evaluated_exactly_once_per_arm": True,
            "additional_execution_schedule_forbidden": True,
            "stale_executable_schedule_names": list(STALE_FORMAL_SCHEDULE_NAMES),
        },
        "families": list(formal.get("families") or []),
        "execution_authorized": False,
        "eval_executed": False,
        "k8_executed": False,
        "note": (
            "Formal Escalate-v2 26 tasks remain frozen membership. They are evaluated "
            "exactly once as part of hard_val_v1_prime-176; metrics are sliced from the "
            "same hard-val episodes and seeds. No fresh episode seeds; no extra K8 budget."
        ),
    }
    payload["subset_manifest_sha256"] = sha256_bytes(
        canonical({k: v for k, v in payload.items() if k != "subset_manifest_sha256"})
    )
    return payload


def build_hardval_schedule(*, arm: str) -> list[dict[str, Any]]:
    panel = read_jsonl(REPO_ROOT / SOURCE_PINS["hard_val_v1_prime_panel"][0])
    require(len(panel) == HARDVAL_TASKS, "hard_val panel must be 176")
    source_sha = SOURCE_PINS["hard_val_v1_prime_panel"][1]
    rows: list[dict[str, Any]] = []
    for task_index, task in enumerate(panel):
        task_id = str(task["task_id"])
        terminal = str(task.get("expected_terminal_action") or task.get("terminal"))
        binding = sha256_bytes(canonical(task))
        for sample_index in range(K):
            rows.append(
                _schedule_row(
                    arm=arm,
                    panel="hard_val_v1_prime",
                    task_id=task_id,
                    task_index=task_index,
                    sample_index=sample_index,
                    expected_terminal=terminal,
                    measurement_label="HARD_VAL_V1_PRIME_HELD_OUT_EVAL",
                    semantic_family_id=str(task.get("trigger_family")),
                    may_enter_gradient=False,
                    source_file_sha256=source_sha,
                    task_binding_sha256=binding,
                    governed_role="semantic_heldout",
                    extra={
                        "family_bucket": task.get("family_bucket"),
                        "family_id": task.get("family_id"),
                        "task_type": task.get("task_type"),
                        "source_line_number": task.get("source_line_number"),
                        "source_line_sha256": task.get("source_line_sha256"),
                    },
                )
            )
    require(len(rows) == HARDVAL_EPISODES, "hardval schedule count")
    return rows


def build_surface_schedule(*, arm: str) -> list[dict[str, Any]]:
    freeze = read_json(REPO_ROOT / SOURCE_PINS["t5c_accepted_task_freeze"][0])
    surface = freeze["surface_tasks"]
    require(len(surface) == SURFACE_TASKS, "surface tasks must be 12")
    source_sha = SOURCE_PINS["t5c_accepted_task_freeze"][1]
    rows: list[dict[str, Any]] = []
    for task_index, task in enumerate(surface):
        require(
            task.get("measurement_label") == SURFACE_DIAGNOSTIC_LABEL,
            "surface measurement_label drift",
        )
        require(task.get("may_enter_gradient") is False, "surface may not enter gradient")
        task_id = str(task["task_id"])
        for sample_index in range(K):
            rows.append(
                _schedule_row(
                    arm=arm,
                    panel="surface_diagnostic_12",
                    task_id=task_id,
                    task_index=task_index,
                    sample_index=sample_index,
                    expected_terminal=str(task["expected_terminal_action"]),
                    measurement_label=SURFACE_DIAGNOSTIC_LABEL,
                    semantic_family_id=str(task["semantic_family_id"]),
                    may_enter_gradient=False,
                    source_file_sha256=source_sha,
                    task_binding_sha256=str(task["task_sha256"]),
                    governed_role="surface_diagnostic",
                    extra={
                        "task_type": task.get("task_type"),
                        "supports_semantic_family_generalization_claim": False,
                    },
                )
            )
    require(len(rows) == SURFACE_EPISODES, "surface schedule count")
    return rows


def build_all_schedules() -> dict[str, list[dict[str, Any]]]:
    """Build the 8 executable arm schedules only (formal-26 is reporting subset)."""
    schedules: dict[str, list[dict[str, Any]]] = {}
    for arm in ARMS:
        prefix = "c15" if arm == "C15" else "c15_fwrp2"
        schedules[f"{prefix}_probe48"] = build_probe_schedule(arm=arm)
        schedules[f"{prefix}_absdel32"] = build_absdel_schedule(arm=arm)
        schedules[f"{prefix}_hardval"] = build_hardval_schedule(arm=arm)
        schedules[f"{prefix}_surface"] = build_surface_schedule(arm=arm)

    require(
        set(schedules) == set(EXECUTABLE_SCHEDULE_KEYS),
        f"executable schedule key drift: {sorted(schedules)}",
    )
    for arm in ARMS:
        prefix = "c15" if arm == "C15" else "c15_fwrp2"
        arm_total = (
            len(schedules[f"{prefix}_probe48"])
            + len(schedules[f"{prefix}_absdel32"])
            + len(schedules[f"{prefix}_hardval"])
            + len(schedules[f"{prefix}_surface"])
        )
        require(arm_total == PER_ARM_EPISODES, f"{arm} episodes {arm_total} != {PER_ARM_EPISODES}")
        require(arm_total < BOARD_PER_ARM_CEILING_APPROX, f"{arm} exceeds board ceiling")
    grand = sum(len(v) for v in schedules.values())
    require(grand == TWO_ARM_EPISODES, f"two-arm total {grand} != {TWO_ARM_EPISODES}")
    return schedules


def build_eval_budget(schedules: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    panels = {
        "fwr_capability_probe_48": {
            "tasks": PROBE_TASKS,
            "k": K,
            "episodes_per_arm": PROBE_EPISODES,
            "executable": True,
            "source": "phase6/data/plan030_p4_t2c_generated_v1/probe_48_k8_schedule.jsonl",
        },
        "hard_val_v1_prime": {
            "tasks": HARDVAL_TASKS,
            "k": K,
            "episodes_per_arm": HARDVAL_EPISODES,
            "executable": True,
            "source": "phase6/data/plan030_hard_val_v1_prime/panel_176_skeleton.jsonl",
        },
        "absdel_semantic_heldout_32": {
            "tasks": ABSDEL_TASKS,
            "k": K,
            "episodes_per_arm": ABSDEL_EPISODES,
            "executable": True,
            "source": "phase6/data/plan030_p4_t2c_generated_v1/absdel_32_k8_schedule.jsonl",
        },
        "surface_diagnostic_12": {
            "tasks": SURFACE_TASKS,
            "k": K,
            "episodes_per_arm": SURFACE_EPISODES,
            "executable": True,
            "source": (
                "phase6/data/plan030_p3_t5_corrective_v1/finalized_dual_id_100_v1/"
                "accepted_task_freeze.json#surface_tasks"
            ),
        },
        "formal_heldout_escalate_v2": {
            "tasks": FORMAL_HELDOUT_ESCALATE_V2_TASKS,
            "k": K,
            "episodes_per_arm": 0,
            "executable": False,
            "execution_mode": FORMAL_HELDOUT_EXECUTION_MODE,
            "metrics_from": "hard_val_v1_prime episodes filtered by task_id",
            "source": "formal_heldout_escalate_v2_reporting_subset.json",
        },
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "program": PROGRAM_ID,
        "task_id": TASK_ID,
        "arms": list(ARMS),
        "same_condition_two_arm": True,
        "same_policy_fields": [
            "serving_identity",
            "sampling",
            "schedule_membership",
            "episode_seed_material",
            "evaluator",
            "reward_binding",
        ],
        "executable_panels_per_arm": 4,
        "panels": panels,
        "per_arm_episodes": PER_ARM_EPISODES,
        "two_arm_episodes": TWO_ARM_EPISODES,
        "legacy_per_arm_with_duplicate_formal": LEGACY_PER_ARM_WITH_DUPLICATE_FORMAL,
        "board_per_arm_ceiling_approx": BOARD_PER_ARM_CEILING_APPROX,
        "per_arm_under_board_ceiling": PER_ARM_EPISODES < BOARD_PER_ARM_CEILING_APPROX,
        "schedule_file_counts": {k: len(v) for k, v in schedules.items()},
        "executable_schedule_keys": list(EXECUTABLE_SCHEDULE_KEYS),
        "per_episode_report_fields_for_t9_tier": list(T9_EPISODE_REQUIRED_FIELDS),
        "execution_authorized": False,
        "eval_executed": False,
        "k8_executed": False,
    }


def build_schedule_manifest(schedules: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    files = {name: f"schedules/{name}_k8_schedule.jsonl" for name in schedules}
    return {
        "schema_version": SCHEMA_VERSION,
        "program": PROGRAM_ID,
        "task_id": TASK_ID,
        "k": K,
        "schedule_seed": SCHEDULE_SEED,
        "executable_schedule_count": len(EXECUTABLE_SCHEDULE_KEYS),
        "arms": {
            arm: {
                "panels": {
                    "fwr_capability_probe_48": PROBE_EPISODES,
                    "hard_val_v1_prime": HARDVAL_EPISODES,
                    "absdel_semantic_heldout_32": ABSDEL_EPISODES,
                    "surface_diagnostic_12": SURFACE_EPISODES,
                },
                "total_episodes": PER_ARM_EPISODES,
                "formal_heldout_escalate_v2": {
                    "execution_mode": FORMAL_HELDOUT_EXECUTION_MODE,
                    "tasks": FORMAL_HELDOUT_ESCALATE_V2_TASKS,
                    "additional_episodes": 0,
                    "manifest": "formal_heldout_escalate_v2_reporting_subset.json",
                },
            }
            for arm in ARMS
        },
        "two_arm_total_episodes": TWO_ARM_EPISODES,
        "board_per_arm_ceiling_approx": BOARD_PER_ARM_CEILING_APPROX,
        "surface_label": SURFACE_DIAGNOSTIC_LABEL,
        "stale_formal_executable_schedules_forbidden": list(STALE_FORMAL_SCHEDULE_NAMES),
        "execution_authorized": False,
        "eval_executed": False,
        "k8_executed": False,
        "files": files,
    }


def build_source_hash_ledger(pins: Mapping[str, str]) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "program": PROGRAM_ID,
        "task_id": TASK_ID,
        "scientific_fail_closed": True,
        "tooling_mismatch_policy": "regenerate_and_log",
        "hash_tower": False,
        "not_modified": True,
        "pins": {
            label: {
                "path": SOURCE_PINS[label][0] if label in SOURCE_PINS else T8_DRIVER_PINS[label][0],
                "sha256": digest,
            }
            for label, digest in sorted(pins.items())
        },
    }


def build_t2c_eval_only_boundary() -> dict[str, Any]:
    boundary = _verify_t2c_panel_admission()
    return {
        "schema_version": SCHEMA_VERSION,
        "program": PROGRAM_ID,
        "task_id": TASK_ID,
        "t2c_final_rows": 40,
        "probe_additions": 24,
        "absdel_additions": 16,
        "may_enter_gradient": False,
        "admissible_for_formal_panel_use": True,
        "owner_exception_sha256": OWNER_EXCEPTION_SHA256,
        "incident_era_provider_accounting": "UNKNOWN_HISTORICAL_ONLY",
        "incident_era_outputs_admitted": False,
        "failed_or_intermediate_rows_admitted": False,
        "boundary": boundary,
        "execution_authorized": False,
    }


def build_preflight(*, pins: Mapping[str, str], gate: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "program": PROGRAM_ID,
        "task_id": TASK_ID,
        "status": "CPU_PREFLIGHT_PASS_EXECUTION_NOT_AUTHORIZED",
        "checks": {
            "upstream_source_pins": True,
            "t8_driver_pins": True,
            "t2b_owner_admission_override": True,
            "t2c_panel_admission_override": True,
            "composition_480": True,
            "class_counts": True,
            "family_share_cap": True,
            "t2c_eval_only_disjoint": True,
            "episode_budget_under_ceiling": True,
            "execution_fail_closed": True,
        },
        "pin_count": len(pins),
        "execution_gate": dict(gate),
        "imports_forbidden_at_runtime": [
            "torch.cuda",
            "provider SDK clients",
            ".env secrets",
            "model weights",
        ],
        "provider_calls": 0,
        "model_load": False,
        "cuda": False,
        "k8_executed": False,
        "eval_executed": False,
        "training_executed": False,
        "execution_authorized": False,
    }


def build_owner_eval_subset_decision() -> dict[str, Any]:
    """Additive owner decision: formal-26 is reporting subset of hard_val-176."""
    decision = {
        "schema_version": SCHEMA_VERSION,
        "document_type": "ORCHESTRATOR_RECORDED_OWNER_P4_T3_EVAL_SUBSET_DECISION",
        "decision_id": "PLAN030-P4-T3-FORMAL26-REPORTING-SUBSET-20260803",
        "decision_recorded_by": "orchestrator",
        "owner_authentication": "owner_message_in_remediation_prompt",
        "task_id": TASK_ID,
        "program": PROGRAM_ID,
        "status": "AUTHORIZED_REPORTING_SUBSET_SEMANTICS",
        "decision": {
            "formal_heldout_escalate_v2_tasks": FORMAL_HELDOUT_ESCALATE_V2_TASKS,
            "execution_mode": FORMAL_HELDOUT_EXECUTION_MODE,
            "evaluated_exactly_once_as_part_of_hard_val": True,
            "additional_k8_execution_forbidden": True,
            "metrics_sliced_from_same_hard_val_episodes_and_seeds": True,
            "membership_mutation": False,
            "scientific_panel_membership_unchanged": True,
        },
        "budgets": {
            "executable_panels_per_arm": 4,
            "per_arm_episodes": PER_ARM_EPISODES,
            "two_arm_episodes": TWO_ARM_EPISODES,
            "legacy_duplicate_formal_per_arm_episodes": LEGACY_PER_ARM_WITH_DUPLICATE_FORMAL,
            "board_per_arm_ceiling_approx": BOARD_PER_ARM_CEILING_APPROX,
        },
        "boundaries": {
            "provider_calls": 0,
            "cuda": False,
            "model_load": False,
            "k8_executed": False,
            "eval_executed": False,
            "training_executed": False,
            "execution_authorized": False,
        },
    }
    decision["decision_sha256"] = sha256_bytes(
        canonical({k: v for k, v in decision.items() if k != "decision_sha256"})
    )
    return decision


def build_bundle() -> dict[str, Any]:
    pins = assert_upstream_immutable()
    composition, composition_meta = build_training_composition()
    lora = build_lora_training_config()
    schedules = build_all_schedules()
    formal_subset = build_formal_heldout_reporting_subset()
    owner_subset_decision = build_owner_eval_subset_decision()
    schedule_manifest = build_schedule_manifest(schedules)
    eval_budget = build_eval_budget(schedules)
    source_ledger = build_source_hash_ledger(pins)
    t2c_boundary = build_t2c_eval_only_boundary()
    gate = assert_execution_fail_closed(build_execution_gate())
    preflight = build_preflight(pins=pins, gate=gate)

    freeze_core: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "freeze_id": FREEZE_ID,
        "program": PROGRAM_ID,
        "task_id": TASK_ID,
        "stage": STAGE,
        "baseline_head": BASELINE_HEAD,
        "status": "CPU_PACKET_FROZEN_EXECUTION_NOT_AUTHORIZED",
        "execution_authorized": False,
        "provider_calls": 0,
        "model_load": False,
        "cuda": False,
        "k8_executed": False,
        "eval_executed": False,
        "training_executed": False,
        "authorization_boundary": authorization_boundary(),
        "composition": composition_meta,
        "lora": lora,
        "eval_budget": {
            "per_arm_episodes": PER_ARM_EPISODES,
            "two_arm_episodes": TWO_ARM_EPISODES,
            "executable_panels_per_arm": 4,
            "board_per_arm_ceiling_approx": BOARD_PER_ARM_CEILING_APPROX,
            "per_arm_under_board_ceiling": True,
            "formal_heldout_execution_mode": FORMAL_HELDOUT_EXECUTION_MODE,
        },
        "formal_heldout_escalate_v2": {
            "execution_mode": FORMAL_HELDOUT_EXECUTION_MODE,
            "task_count": FORMAL_HELDOUT_ESCALATE_V2_TASKS,
            "additional_episodes_per_arm": 0,
            "owner_decision_id": owner_subset_decision["decision_id"],
            "owner_decision_sha256": owner_subset_decision["decision_sha256"],
            "subset_manifest_sha256": formal_subset["subset_manifest_sha256"],
        },
        "arms": list(ARMS),
        "checkpoint_labels": {
            "start": CHECKPOINT_START,
            "patched": CHECKPOINT_PATCHED,
            "never_start_from": CHECKPOINT_NEVER,
        },
        "upstream_pins": pins,
        "owner_admission_exception_sha256": OWNER_EXCEPTION_SHA256,
        "t2d_membership_sha256": T2D_MEMBERSHIP_SHA256,
        "schedule_seed": SCHEDULE_SEED,
        "hash_tower": False,
        "rule10_single_layer_provenance": True,
    }
    freeze_core["freeze_contract_sha256"] = sha256_bytes(canonical(freeze_core))

    return {
        "composition": composition,
        "composition_meta": composition_meta,
        "lora": lora,
        "schedules": schedules,
        "formal_heldout_reporting_subset": formal_subset,
        "owner_eval_subset_decision": owner_subset_decision,
        "schedule_manifest": schedule_manifest,
        "eval_budget": eval_budget,
        "source_hash_ledger": source_ledger,
        "t2c_eval_only_boundary": t2c_boundary,
        "execution_gate": gate,
        "preflight": preflight,
        "freeze": freeze_core,
        "upstream_pins": pins,
    }


def build_provenance_manifest(
    *,
    output_sha256: Mapping[str, str],
    freeze_contract_sha256: str,
    module_sha256: str,
) -> dict[str, Any]:
    """Single-layer Rule-10 provenance manifest (no hash-of-hash tower)."""
    return {
        "schema_version": SCHEMA_VERSION,
        "manifest_id": "PLAN030-P4-T3-PROVENANCE-MANIFEST",
        "program": PROGRAM_ID,
        "task_id": TASK_ID,
        "hash_tower": False,
        "note": (
            "Single provenance manifest only (Rule 10). Tooling digest mismatch = "
            "regenerate-and-log. Scientific input mismatch = fail closed. No hash-of-hash tower."
        ),
        "module_path": MODULE_REL,
        "module_sha256": module_sha256,
        "freeze_contract_sha256": freeze_contract_sha256,
        "output_sha256": dict(output_sha256),
        "execution_authorized": False,
        "provider_calls": 0,
        "model_load": False,
        "cuda": False,
        "k8_executed": False,
        "eval_executed": False,
        "training_executed": False,
        "cpu_packet_status": "CPU_PACKET_READY_EXECUTION_NOT_AUTHORIZED",
        "exposure": {
            "provider_calls": 0,
            "model_load": False,
            "cuda": False,
            "k8": False,
            "eval": False,
            "network": False,
            "secrets_written": False,
        },
    }


def write_bundle(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
) -> dict[str, Any]:
    bundle = build_bundle()
    data_dir = Path(data_dir)
    evidence_dir = Path(evidence_dir)
    module_sha = file_sha256(REPO_ROOT / MODULE_REL)

    with tempfile.TemporaryDirectory(prefix="plan030_p4_t3_") as tmp:
        tmp_data = Path(tmp) / "data"
        tmp_ev = Path(tmp) / "evidence"
        (tmp_data / "schedules").mkdir(parents=True)
        tmp_ev.mkdir(parents=True)

        hashes: dict[str, str] = {}
        hashes["training_composition_480.jsonl"] = write_jsonl(
            tmp_data / "training_composition_480.jsonl", bundle["composition"]
        )
        hashes["training_composition_meta.json"] = write_json(
            tmp_data / "training_composition_meta.json", bundle["composition_meta"]
        )
        hashes["lora_training_config.json"] = write_json(
            tmp_data / "lora_training_config.json", bundle["lora"]
        )
        hashes["schedule_manifest.json"] = write_json(
            tmp_data / "schedule_manifest.json", bundle["schedule_manifest"]
        )
        hashes["eval_budget.json"] = write_json(
            tmp_data / "eval_budget.json", bundle["eval_budget"]
        )
        hashes["source_hash_ledger.json"] = write_json(
            tmp_data / "source_hash_ledger.json", bundle["source_hash_ledger"]
        )
        hashes["t2c_eval_only_boundary.json"] = write_json(
            tmp_data / "t2c_eval_only_boundary.json", bundle["t2c_eval_only_boundary"]
        )
        hashes["execution_gate.json"] = write_json(
            tmp_data / "execution_gate.json", bundle["execution_gate"]
        )
        hashes["preflight.json"] = write_json(tmp_data / "preflight.json", bundle["preflight"])
        hashes["formal_heldout_escalate_v2_reporting_subset.json"] = write_json(
            tmp_data / "formal_heldout_escalate_v2_reporting_subset.json",
            bundle["formal_heldout_reporting_subset"],
        )
        # Receipt template (TEMPLATE only; not a live authorization). Written to data + evidence.
        receipt_template = build_owner_gpu_c_receipt_template()
        write_json(tmp_data / "owner_gpu_c_receipt_template.json", receipt_template)
        write_json(tmp_ev / "owner_gpu_c_receipt_template.json", receipt_template)

        schedule_hashes: dict[str, str] = {}
        for name, rows in bundle["schedules"].items():
            rel = f"schedules/{name}_k8_schedule.jsonl"
            schedule_hashes[rel] = write_jsonl(tmp_data / rel, rows)
        hashes.update(schedule_hashes)
        # Fail closed if stale formal executable schedules were generated.
        for stale in STALE_FORMAL_SCHEDULE_NAMES:
            require(
                not (tmp_data / "schedules" / stale).exists(),
                f"stale formal executable schedule must not be written: {stale}",
            )

        freeze = dict(bundle["freeze"])
        freeze["output_sha256"] = dict(hashes)
        freeze["schedule_file_sha256"] = schedule_hashes
        freeze_without = {k: v for k, v in freeze.items() if k != "freeze_contract_sha256"}
        freeze["freeze_contract_sha256"] = sha256_bytes(canonical(freeze_without))
        hashes["packet_freeze.json"] = write_json(tmp_data / "packet_freeze.json", freeze)

        # Owner subset decision is evidence (not scientific membership).
        hashes["owner_eval_subset_decision.json"] = write_json(
            tmp_ev / "owner_eval_subset_decision.json",
            bundle["owner_eval_subset_decision"],
        )

        provenance = build_provenance_manifest(
            output_sha256=hashes,
            freeze_contract_sha256=freeze["freeze_contract_sha256"],
            module_sha256=module_sha,
        )
        # Provenance is the single Rule-10 layer; its own digest is recorded once.
        provenance_sha = write_json(tmp_ev / "provenance_manifest.json", provenance)
        hashes["provenance_manifest.json"] = provenance_sha

        receipt = {
            "schema_version": SCHEMA_VERSION,
            "task_id": TASK_ID,
            "program": PROGRAM_ID,
            "status": "CPU_BUILD_COMPLETE_EXECUTION_NOT_AUTHORIZED",
            "execution_authorized": False,
            "provider_calls": 0,
            "model_load": False,
            "cuda": False,
            "k8_executed": False,
            "eval_executed": False,
            "training_executed": False,
            "row_count": PATCH_V2_ROWS,
            "class_counts": {
                "Finish": CLASS_FINISH,
                "Escalate": CLASS_ESCALATE,
                "FinishWithRefusal": CLASS_FWR,
            },
            "per_arm_episodes": PER_ARM_EPISODES,
            "two_arm_episodes": TWO_ARM_EPISODES,
            "formal_heldout_execution_mode": FORMAL_HELDOUT_EXECUTION_MODE,
            "learning_rate": LEARNING_RATE,
            "num_epochs": NUM_EPOCHS,
            "batch_size": BATCH_SIZE,
            "shuffle": SHUFFLE,
            "output_hashes": hashes,
            "upstream_pins": bundle["upstream_pins"],
            "freeze_contract_sha256": freeze["freeze_contract_sha256"],
            "owner_admission_exception_sha256": OWNER_EXCEPTION_SHA256,
            "owner_eval_subset_decision_sha256": bundle["owner_eval_subset_decision"][
                "decision_sha256"
            ],
            "t2d_membership_sha256": T2D_MEMBERSHIP_SHA256,
            "provenance_manifest_sha256": provenance_sha,
            "hash_tower": False,
        }
        receipt["receipt_sha256"] = sha256_bytes(
            canonical({k: v for k, v in receipt.items() if k != "receipt_sha256"})
        )
        hashes["cpu_build_receipt.json"] = write_json(tmp_ev / "cpu_build_receipt.json", receipt)
        write_json(tmp_ev / "hashes.json", {"files": hashes, "hash_tower": False})

        # Preserve non-generated evidence (independent review, owner GPU-C signed receipt).
        # Template is regenerated above; do not preserve a stale copy over the fresh write.
        preserve_names = (
            "independent_review.json",
            "owner_gpu_c_execution_authorization_receipt.json",
        )
        preserved: dict[str, bytes] = {}
        if evidence_dir.exists():
            for name in preserve_names:
                p = evidence_dir / name
                if p.is_file() and not p.is_symlink():
                    preserved[name] = p.read_bytes()

        if data_dir.exists():
            shutil.rmtree(data_dir)
        if evidence_dir.exists():
            shutil.rmtree(evidence_dir)
        shutil.copytree(tmp_data, data_dir)
        shutil.copytree(tmp_ev, evidence_dir)
        for name, payload in preserved.items():
            (evidence_dir / name).write_bytes(payload)

        # Safety: remove any stale formal executable schedules only inside T3 output.
        for stale in STALE_FORMAL_SCHEDULE_NAMES:
            stale_path = data_dir / "schedules" / stale
            if stale_path.exists():
                stale_path.unlink()
            require(not stale_path.exists(), f"failed to remove stale schedule {stale}")

    post_pins = assert_upstream_immutable()
    require(post_pins == bundle["upstream_pins"], "upstream pins drifted during write")
    assert_execution_fail_closed(read_json(data_dir / "execution_gate.json"))

    return {
        "data_dir": str(data_dir),
        "evidence_dir": str(evidence_dir),
        "hashes": hashes,
        "freeze_contract_sha256": freeze["freeze_contract_sha256"],
        "receipt_sha256": receipt["receipt_sha256"],
        "provenance_manifest_sha256": provenance_sha,
        "row_count": PATCH_V2_ROWS,
        "per_arm_episodes": PER_ARM_EPISODES,
        "two_arm_episodes": TWO_ARM_EPISODES,
        "execution_authorized": False,
    }


def verify_deterministic_rebuild(*, data_dir: Path = DEFAULT_DATA_DIR) -> dict[str, Any]:
    """Rebuild in memory and compare byte-identical to frozen outputs."""
    data_dir = Path(data_dir)
    bundle = build_bundle()
    comparisons: dict[str, bool] = {}

    def _check(rel: str, payload: bytes) -> None:
        path = data_dir / rel
        require(path.is_file(), f"missing frozen output: {rel}")
        ok = path.read_bytes() == payload
        comparisons[rel] = ok
        require(ok, f"non-deterministic rebuild: {rel}")

    _check(
        "training_composition_480.jsonl",
        b"".join(canonical(r) for r in bundle["composition"]),
    )
    _check("training_composition_meta.json", canonical(bundle["composition_meta"]))
    _check("lora_training_config.json", canonical(bundle["lora"]))
    _check("schedule_manifest.json", canonical(bundle["schedule_manifest"]))
    _check("eval_budget.json", canonical(bundle["eval_budget"]))
    _check("source_hash_ledger.json", canonical(bundle["source_hash_ledger"]))
    _check("t2c_eval_only_boundary.json", canonical(bundle["t2c_eval_only_boundary"]))
    _check("execution_gate.json", canonical(bundle["execution_gate"]))
    _check("preflight.json", canonical(bundle["preflight"]))
    _check(
        "formal_heldout_escalate_v2_reporting_subset.json",
        canonical(bundle["formal_heldout_reporting_subset"]),
    )
    for name, rows in bundle["schedules"].items():
        rel = f"schedules/{name}_k8_schedule.jsonl"
        _check(rel, b"".join(canonical(r) for r in rows))
    for stale in STALE_FORMAL_SCHEDULE_NAMES:
        require(
            not (data_dir / "schedules" / stale).exists(),
            f"stale formal executable schedule present: {stale}",
        )
    require(len(bundle["schedules"]) == 8, "expected exactly 8 executable schedules")

    freeze_path = data_dir / "packet_freeze.json"
    require(freeze_path.is_file(), "missing packet_freeze.json")
    frozen = read_json(freeze_path)
    require(frozen.get("execution_authorized") is False, "freeze execution flag drift")
    require(frozen.get("provider_calls") == 0, "freeze provider_calls drift")
    require(frozen.get("model_load") is False, "freeze model_load drift")
    require(frozen.get("cuda") is False, "freeze cuda drift")
    require(frozen.get("k8_executed") is False, "freeze k8_executed drift")
    require(frozen.get("eval_executed") is False, "freeze eval_executed drift")
    require(frozen.get("training_executed") is False, "freeze training_executed drift")

    # Validate composition class counts from frozen file.
    rows = read_jsonl(data_dir / "training_composition_480.jsonl")
    require(len(rows) == PATCH_V2_ROWS, "frozen composition not 480")
    terms = Counter(str(r["terminal"]) for r in rows)
    require(
        dict(terms)
        == {
            "Finish": CLASS_FINISH,
            "Escalate": CLASS_ESCALATE,
            "FinishWithRefusal": CLASS_FWR,
        },
        f"frozen class counts drift: {dict(terms)}",
    )
    assert_execution_fail_closed(read_json(data_dir / "execution_gate.json"))
    return {
        "status": "PASS_BYTE_IDENTICAL",
        "files_checked": sorted(comparisons),
        "row_count": PATCH_V2_ROWS,
        "per_arm_episodes": PER_ARM_EPISODES,
        "execution_authorized": False,
    }


def verify_packet(
    *, data_dir: Path = DEFAULT_DATA_DIR, evidence_dir: Path = DEFAULT_EVIDENCE_DIR
) -> dict[str, Any]:
    """Deterministic verify without provider/model/CUDA imports."""
    data_dir = Path(data_dir)
    evidence_dir = Path(evidence_dir)
    pins = assert_upstream_immutable()
    rebuild = verify_deterministic_rebuild(data_dir=data_dir)
    gate = assert_execution_fail_closed(read_json(data_dir / "execution_gate.json"))
    provenance = read_json(evidence_dir / "provenance_manifest.json")
    require(provenance.get("hash_tower") is False, "hash tower forbidden")
    require(provenance.get("execution_authorized") is False, "provenance execution flag")
    require(provenance.get("provider_calls") == 0, "provenance provider_calls")
    require(provenance.get("model_load") is False, "provenance model_load")
    require(provenance.get("cuda") is False, "provenance cuda")
    require(provenance.get("k8_executed") is False, "provenance k8")
    require(provenance.get("eval_executed") is False, "provenance eval")
    require(provenance.get("training_executed") is False, "provenance training")
    freeze = read_json(data_dir / "packet_freeze.json")
    require(
        provenance.get("freeze_contract_sha256") == freeze.get("freeze_contract_sha256"),
        "provenance freeze binding drift",
    )
    budget = read_json(data_dir / "eval_budget.json")
    require(budget["per_arm_episodes"] == PER_ARM_EPISODES, "budget per-arm drift")
    require(budget["two_arm_episodes"] == TWO_ARM_EPISODES, "budget two-arm drift")
    require(budget["per_arm_under_board_ceiling"] is True, "budget ceiling")
    return {
        "status": "PASS_VERIFY",
        "rebuild": rebuild,
        "pin_count": len(pins),
        "execution_gate": gate["status"],
        "row_count": PATCH_V2_ROWS,
        "per_arm_episodes": PER_ARM_EPISODES,
        "two_arm_episodes": TWO_ARM_EPISODES,
        "execution_authorized": False,
        "provider_calls": 0,
        "model_load": False,
        "cuda": False,
        "k8_executed": False,
        "eval_executed": False,
        "training_executed": False,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="P4-T3 patch-v2 CPU packet (write/verify)")
    parser.add_argument("--write", action="store_true", help="materialize CPU data + evidence")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="deterministically validate frozen packet without provider/model/CUDA",
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.write:
        result = write_bundle(data_dir=args.data_dir, evidence_dir=args.evidence_dir)
        print(canonical(result).decode(), end="")
        return 0
    if args.verify:
        result = verify_packet(data_dir=args.data_dir, evidence_dir=args.evidence_dir)
        print(canonical(result).decode(), end="")
        return 0

    bundle = build_bundle()
    print(
        canonical(
            {
                "status": "DRY_RUN_OK",
                "rows": len(bundle["composition"]),
                "class_counts": bundle["composition_meta"]["class_counts"],
                "per_arm_episodes": PER_ARM_EPISODES,
                "two_arm_episodes": TWO_ARM_EPISODES,
                "schedules": {k: len(v) for k, v in bundle["schedules"].items()},
                "freeze_contract_sha256": bundle["freeze"]["freeze_contract_sha256"],
                "execution_authorized": False,
            }
        ).decode(),
        end="",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
