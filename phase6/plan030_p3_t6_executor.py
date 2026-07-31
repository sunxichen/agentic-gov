"""P3-T6 CPU-only receipt, preflight, and identity gates.

Hard-stops before any backend/CUDA/model import. Owner must supply an exact
receipt before GPU-A execution (separately gated; this module never launches).
"""

from __future__ import annotations

import argparse
import json
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from phase6.plan030_p3_t6_common import (
    ART_TRAIN_SFT_BATCH_SIZE,
    ART_TRAIN_SFT_GRADIENT_ACCUMULATION_STEPS,
    ART_TRAIN_SFT_OPTIMIZER_STEPS,
    C15_CHECKPOINT_CONTENT_SHA256,
    C15_MERGED_AGENT_PATH,
    C15_SERVED_MERGED_TREE_SHA256,
    DEFAULT_DATA_DIR,
    DEFAULT_EVIDENCE_DIR,
    DEFAULT_PACKET_DIR,
    EPISODE_CEILING_NORMAL,
    FIXED_INTERPRETER,
    FREEZE_ID,
    LEARNING_RATE,
    LEARNING_RATE_MAX,
    NUM_EPOCHS,
    PATCH_ROW_COUNT,
    PROGRAM_ID,
    REPO_ROOT,
    REWARD_BINDING_ID,
    REWARD_CONFIG_SHA256,
    SIMULATOR_BASE,
    SIMULATOR_LORA,
    TASK_ID,
    P3T6Error,
    canonical,
    file_sha256,
    is_commit,
    is_sha256,
    read_json,
    require,
    sha256_bytes,
    verify_retention_nested_source,
)
from phase6.plan030_receipt_binding import (
    resolve_code_identity,
    validate_receipt_module_manifest_fields,
    validate_resolved_run_root,
    validate_run_root_fields,
)

# Keep ART identity pins here (not import runtime_identity at module top) to avoid
# circular import: t6_executor ↔ t8_common ↔ runtime_identity.
ART_GIT_HEAD = "e7606bf92e109981d9793c6e592d2c261253f11e"
ART_PACKAGE_VERSION = "0.5.18"
ART_ROOT_DEFAULT = "/root/autodl-tmp/src/OpenPipe-ART-main"
ART_CRITICAL_SOURCE_HASHES: dict[str, str] = {
    "src/art/model.py": "f2faff7fb5d1e50e86afc04aa9097563d23f8b4a59262604f4ce5a56c599e2ca",
    "src/art/types.py": "5156f5ebfea29ff489debc6be87c28b95e8b488e0eb042ff532183fcf4e91e90",
    "src/art/utils/sft.py": "1dbf206be1c10656a08f2fc53a9801b15d5625d5fcbab9a7959b6bb1d85d0f07",
    "src/art/local/backend.py": "5a2132a672fe8cdfeeb41bd201a719f3d74ea4a28d1eb27ff9e368ac0ebaa29b",
    "src/art/unsloth/service.py": "25f9f4166b33bcd2822c52693f64add774d2fd80e39ab8e8a54b306811a17ac1",
    "src/art/unsloth/train.py": "633ebccecc29659b671864fa2fb44c21adfbb13880073369e7478098e9a3e88b",
    "src/art/preprocessing/tokenize.py": (
        "0cd2538e5c3d23423c28a90875cb79d8938ee96b7e5d9eac4449ed6339944b5f"
    ),
    "src/art/preprocessing/response_masking.py": (
        "02668318a7d6235d3390e736b7f96b6f2a83016dfea2e8b29800adf2960ab12d"
    ),
    "src/art/dev/model.py": "3e413819ac8575c1349d250bc9b347e5dd0573c4ac9d817360eb8148937c63d4",
    "src/art/dev/get_model_config.py": (
        "1bf8ee590f8a962b28d9f2c46309e20e79d42bdb89ff1c6d5696cf6b6e87a59e"
    ),
    "src/art/loss.py": "b94553517e765417a9c2667894275d6ba9adaaca8c2b03403287909a64225687",
}

EXPECTED_LORA_TARGET_MODULES: list[str] = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

DEFAULT_EVIDENCE_HASHES = DEFAULT_EVIDENCE_DIR / "hashes.json"

# Exact packet-data paths that must match evidence digests before any GPU step.
REQUIRED_PACKET_DIGEST_RELS: tuple[str, ...] = (
    "training_composition_288.jsonl",
    "training_composition_meta.json",
    "lora_training_config.json",
    "reuse_audit.json",
    "identity_manifest.json",
    "schedule_manifest.json",
    "packet_freeze.json",
    "schedules/c15_fwrp_probe_k8_schedule.jsonl",
    "schedules/c15_fwrp_hardval_k8_schedule.jsonl",
    "schedules/c15_fwrp_surface_k8_schedule.jsonl",
    "schedules/c15_fwrp_absent_k8_schedule.jsonl",
    "schedules/c15_hardval_k8_schedule.jsonl",
    "schedules/c15_surface_k8_schedule.jsonl",
    "schedules/c15_absent_k8_schedule.jsonl",
)


def load_expected_packet_digests(hashes_path: Path) -> dict[str, str]:
    """Load expected digests from frozen evidence hashes.json (launch-time pin)."""
    path = Path(hashes_path)
    require(path.is_file() and not path.is_symlink(), f"evidence hashes missing: {path}")
    payload = read_json(path)
    files_raw = payload.get("files")
    require(isinstance(files_raw, Mapping), "evidence hashes.json missing files map")
    assert isinstance(files_raw, Mapping)
    expected: dict[str, str] = {}
    for rel in REQUIRED_PACKET_DIGEST_RELS:
        digest = files_raw.get(rel)
        require(is_sha256(digest), f"evidence hashes missing/invalid digest for {rel}")
        assert isinstance(digest, str)
        expected[rel] = digest
    return expected


def verify_packet_data_digests(
    *,
    data_dir: Path,
    expected_digests: Mapping[str, str],
) -> dict[str, str]:
    """Fail closed if any required packet-data file drifts from the expected SHA-256."""
    data_dir = Path(data_dir)
    require(data_dir.is_dir(), f"packet data dir missing: {data_dir}")
    verified: dict[str, str] = {}
    for rel in REQUIRED_PACKET_DIGEST_RELS:
        require(rel in expected_digests, f"expected digests missing entry: {rel}")
        path = data_dir / rel
        require(path.is_file() and not path.is_symlink(), f"required packet file missing: {rel}")
        actual = file_sha256(path)
        expected = expected_digests[rel]
        require(
            actual == expected,
            f"packet data digest mismatch for {rel}: expected {expected}, got {actual}",
        )
        verified[rel] = actual
    require(len(verified) == len(REQUIRED_PACKET_DIGEST_RELS), "digest verification count drift")
    return verified


def resolve_expected_packet_digests(
    *,
    receipt: Mapping[str, Any],
    evidence_hashes_path: Path,
) -> tuple[dict[str, str], str]:
    """Prefer receipt-bound digests when present; else freeze evidence hashes.json."""
    receipt_digests = receipt.get("packet_data_digests")
    if isinstance(receipt_digests, Mapping) and receipt_digests:
        expected: dict[str, str] = {}
        for rel in REQUIRED_PACKET_DIGEST_RELS:
            digest = receipt_digests.get(rel)
            require(is_sha256(digest), f"receipt packet_data_digests missing/invalid for {rel}")
            assert isinstance(digest, str)
            expected[rel] = digest
        return expected, "receipt.packet_data_digests"

    # Optional pin of the evidence ledger file itself.
    expected = load_expected_packet_digests(evidence_hashes_path)
    ledger_sha = file_sha256(Path(evidence_hashes_path))
    claimed = receipt.get("evidence_hashes_sha256")
    if claimed is not None:
        require(is_sha256(claimed), "receipt evidence_hashes_sha256 malformed")
        require(
            claimed == ledger_sha,
            f"evidence hashes.json digest mismatch: expected {claimed}, got {ledger_sha}",
        )
    return expected, f"evidence_hashes:{Path(evidence_hashes_path).as_posix()}"


def packet_sha256(*, packet_dir: Path = DEFAULT_PACKET_DIR) -> str:
    root = Path(packet_dir)
    require(root.is_dir(), f"packet dir missing: {root}")
    files = sorted(p for p in root.iterdir() if p.is_file() and not p.is_symlink())
    names = {p.name for p in files}
    require(
        {"task_packet.md", "launch_gpua_fwrp.sh", "sync_and_preflight.sh"}.issubset(names),
        f"packet inventory incomplete: {sorted(names)}",
    )
    return sha256_bytes(canonical({p.name: file_sha256(p) for p in files}))


def build_owner_receipt_template(
    *,
    implementation_commit: str = "TODO_OWNER_FULL_CLEAN_COMMIT",
    run_root: str = "TODO_OWNER_RUN_ROOT",
    data_dir: Path = DEFAULT_DATA_DIR,
) -> dict[str, Any]:
    freeze = read_json(Path(data_dir) / "packet_freeze.json")
    reuse = read_json(Path(data_dir) / "reuse_audit.json")
    composition_sha = file_sha256(Path(data_dir) / "training_composition_288.jsonl")
    core = {
        "schema_version": 1,
        "receipt_id": "PLAN030-P3-GPUA-FWRP-OWNER-RECEIPT-V1",
        "status": "TEMPLATE_NOT_OWNER_APPROVED",
        "owner_compute_approved": False,
        "execution_authorized": False,
        "program": PROGRAM_ID,
        "task_id": TASK_ID,
        "freeze_id": FREEZE_ID,
        "implementation_commit": implementation_commit,
        "run_root": run_root,
        "packet_dir": "phase6/cuda-packets/PLAN030-P3-GPUA-FWRP",
        "packet_sha256": "TODO_AFTER_PACKET_FILES_WRITTEN",
        "freeze_contract_sha256": freeze["freeze_contract_sha256"],
        "reuse_audit_sha256": reuse["audit_sha256"],
        "training_composition_sha256": composition_sha,
        "evidence_hashes_path": "phase6/artifacts/plan030_p3_t6_evidence/hashes.json",
        "evidence_hashes_sha256": (
            file_sha256(DEFAULT_EVIDENCE_HASHES)
            if DEFAULT_EVIDENCE_HASHES.is_file()
            else "TODO_AFTER_EVIDENCE_WRITTEN"
        ),
        "packet_data_digest_rels": list(REQUIRED_PACKET_DIGEST_RELS),
        "episode_ceiling": freeze["episode_ceiling"]["new_episode_ceiling"],
        "probe_c15_reuse": True,
        "training": {
            "row_count": PATCH_ROW_COUNT,
            "num_epochs": NUM_EPOCHS,
            "learning_rate": LEARNING_RATE,
            "learning_rate_max": LEARNING_RATE_MAX,
            "starting_checkpoint": "C15",
            "output_checkpoint": "C15-FWRP",
            "backend": "art_native_train_sft",
            "batch_size": ART_TRAIN_SFT_BATCH_SIZE,
            "gradient_accumulation_steps": ART_TRAIN_SFT_GRADIENT_ACCUMULATION_STEPS,
            "optimizer_steps": ART_TRAIN_SFT_OPTIMIZER_STEPS,
            "lr_schedule": "constant_no_warmup",
            "shuffle": False,
            "lora_rank": 128,
            "lora_alpha": 64,
            "lora_dropout": 0.05,
            "lora_bias": "none",
            "load_in_4bit": False,
            "target_modules": list(EXPECTED_LORA_TARGET_MODULES),
            "assistant_only_masking": "art_response_only_labels",
            "forbidden_helpers": [
                "train_sft_from_file",
                "create_sft_dataset_iterator",
                "transformers.Trainer",
                "LLaMAFactory",
            ],
        },
        "eval_budget": {
            "c15_fwrp_episodes": 1888,
            "c15_refresh_episodes": 1632,
            "probe_c15_new_episodes": 0,
            "total_new_episodes": EPISODE_CEILING_NORMAL,
        },
        "resource_gates": {
            "hardware_max": "up_to_2x_NVIDIA_GeForce_RTX_4090",
            "training_wall_clock_hours_max": 1.5,
            "evaluation_wall_clock_hours_max": 4.0,
            "total_wall_clock_hours_max": 5.5,
        },
        "c15_identity": {
            "adapter_content_sha256": C15_CHECKPOINT_CONTENT_SHA256,
            "merged_agent_path": C15_MERGED_AGENT_PATH,
            "served_merged_tree_sha256": C15_SERVED_MERGED_TREE_SHA256,
            "tokenizer_identity_sha256": (
                "bfeb2cd71b29cf06c381c988347a432f56bbae668d8bf8e2b58dec0f4345ae5f"
            ),
            "tokenizer_chat_template_sha256": (
                "72b15a81c6358691d5af5ace9fbe845b5aa33cca921c2449d5f6a83c4ab3f4ee"
            ),
        },
        "simulator_identity": {
            "base_path": SIMULATOR_BASE,
            "lora_path": SIMULATOR_LORA,
            "base_tree_sha256": (
                "d44bf03bf44b63381878d6cb20655acab57325d90ab6f311a3226073da086f8a"
            ),
            "lora_tree_sha256": (
                "cc12e71ea834f907070457bbbe6533c74998c2be033cb9b5e3a856a83ca6a95e"
            ),
        },
        "reward_v3": {
            "binding_id": REWARD_BINDING_ID,
            "config_sha256": REWARD_CONFIG_SHA256,
        },
        # Legacy single interpreter is deprecated for live T8; dual identities required.
        "interpreter_identity": {
            "status": "DEPRECATED_USE_TRAIN_AND_EVAL_INTERPRETER_IDENTITY",
            "resolved_path": FIXED_INTERPRETER,
            "sha256": "TODO_OWNER_MEASURED_LEGACY_ONLY",
        },
        "train_interpreter_identity": {
            "resolved_path": "/root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python",
            "binary_sha256": "TODO_OWNER_MEASURED",
            "pyvenv_cfg_sha256": "TODO_OWNER_MEASURED",
            "package_version_fingerprint_sha256": "TODO_OWNER_MEASURED",
        },
        "eval_interpreter_identity": {
            "resolved_path": (
                "/root/autodl-tmp/src/OpenPipe-ART-main/vllm_runtime/.venv/bin/python"
            ),
            "binary_sha256": "TODO_OWNER_MEASURED",
            "pyvenv_cfg_sha256": "TODO_OWNER_MEASURED",
            "package_version_fingerprint_sha256": "TODO_OWNER_MEASURED",
        },
        "art_runtime_identity": {
            "git_head": ART_GIT_HEAD,
            "openpipe_art_version": ART_PACKAGE_VERSION,
            "art_root": ART_ROOT_DEFAULT,
            "source_tree_may_be_dirty": True,
            # F-ART-04: full critical SFT source map required by runtime gate.
            "critical_source_hashes": dict(ART_CRITICAL_SOURCE_HASHES),
            "source_hashes_sha256": dict(ART_CRITICAL_SOURCE_HASHES),
            "note": "Host ART tree may be pre-dirty; fingerprint source hashes not git-clean alone",
        },
        "external_provider_call_budget": 0,
        "provider_fallback": 0,
        "resume_rule": (
            "exact receipt SHA + run root + freeze + composition + schedule hashes; "
            "no overwrite or mixed resume"
        ),
        "hard_stop_conditions": [
            "policy_or_checkpoint_or_schedule_identity_drift",
            "eval_gradient_intersection",
            "surface_mislabeled_as_semantic_heldout",
            "provider_call_or_fallback",
            "gpu_not_idle_before_launch",
            "residual_gpu_process_after_exit",
            "wall_clock_exceeded",
            "episode_ceiling_exceeded",
        ],
        "authorization_scope": "PLAN030_P3_GPUA_C15_TO_C15_FWRP_TRAIN_AND_PATCH_EVAL_ONLY",
        "not_authorized": [
            "Bridge-32",
            "GRPO",
            "C20-FWRP",
            "C25-FWRP",
            "provider_calls",
            "full_hard_val_v2",
            "hyperparameter_search",
            "extra_patch_epoch_without_new_receipt",
        ],
    }
    return core


def validate_owner_receipt(receipt: Mapping[str, Any], *, packet_sha: str) -> None:
    require(receipt.get("status") == "OWNER_APPROVED", "receipt status is not OWNER_APPROVED")
    require(receipt.get("owner_compute_approved") is True, "owner_compute_approved must be true")
    require(receipt.get("execution_authorized") is True, "execution_authorized must be true")
    require(is_commit(receipt.get("implementation_commit")), "implementation_commit must be 40-hex")
    # Rule 3: exactly one of run_root / run_root_prefix.
    validate_run_root_fields(receipt)
    # Rule 2: optional executed-module content binding (self-consistent when present).
    validate_receipt_module_manifest_fields(receipt)
    require(receipt.get("packet_sha256") == packet_sha, "packet_sha256 mismatch")
    require(is_sha256(receipt.get("freeze_contract_sha256")), "freeze hash missing")
    require(receipt.get("episode_ceiling") == EPISODE_CEILING_NORMAL, "episode ceiling drift")
    training_raw = receipt.get("training")
    require(isinstance(training_raw, Mapping), "training block required")
    assert isinstance(training_raw, Mapping)
    training = dict(training_raw)
    require(training.get("row_count") == PATCH_ROW_COUNT, "row_count must be 288")
    require(training.get("num_epochs") == NUM_EPOCHS, "epochs must be 1")
    require(float(training.get("learning_rate", 99)) <= LEARNING_RATE_MAX, "LR exceeds cap")
    require(
        training.get("backend") == "art_native_train_sft",
        "training.backend must be art_native_train_sft",
    )
    batch = training.get("batch_size")
    require(
        isinstance(batch, int)
        and not isinstance(batch, bool)
        and batch == ART_TRAIN_SFT_BATCH_SIZE,
        f"training.batch_size must be exact owner pin {ART_TRAIN_SFT_BATCH_SIZE}",
    )
    # Optional fields: if present must match owner pin (no accumulation; 144 steps).
    if "gradient_accumulation_steps" in training:
        require(
            int(training["gradient_accumulation_steps"])
            == ART_TRAIN_SFT_GRADIENT_ACCUMULATION_STEPS,
            "training.gradient_accumulation_steps must be 1 (no accumulation)",
        )
    if "optimizer_steps" in training:
        require(
            int(training["optimizer_steps"]) == ART_TRAIN_SFT_OPTIMIZER_STEPS,
            f"training.optimizer_steps must be {ART_TRAIN_SFT_OPTIMIZER_STEPS}",
        )
    require(training.get("shuffle") is False, "training.shuffle must be false")
    require(
        training.get("lr_schedule") in {"constant_no_warmup", "constant"},
        "training.lr_schedule must be constant_no_warmup",
    )
    require(training.get("load_in_4bit") is False, "training.load_in_4bit must be false")
    require(int(training.get("lora_rank", -1)) == 128, "training.lora_rank must be 128")
    require(int(training.get("lora_alpha", -1)) == 64, "training.lora_alpha must be 64")
    require(float(training.get("lora_dropout", -1)) == 0.05, "training.lora_dropout must be 0.05")
    # F-ART-04: exact seven target_modules list required at receipt validate time.
    targets = training.get("target_modules")
    require(
        isinstance(targets, list) and targets == EXPECTED_LORA_TARGET_MODULES,
        "training.target_modules must be exact seven C15 lineage modules",
    )
    require(receipt.get("external_provider_call_budget") == 0, "provider budget must be 0")
    require(receipt.get("provider_fallback") == 0, "provider fallback must be 0")
    c15_raw = receipt.get("c15_identity")
    require(isinstance(c15_raw, Mapping), "c15_identity required")
    assert isinstance(c15_raw, Mapping)
    c15 = dict(c15_raw)
    require(is_sha256(c15.get("tokenizer_identity_sha256")), "tokenizer identity TODO")
    require(c15.get("adapter_content_sha256") == C15_CHECKPOINT_CONTENT_SHA256, "C15 adapter drift")
    require(
        c15.get("served_merged_tree_sha256") == C15_SERVED_MERGED_TREE_SHA256
        or c15.get("tree_sha256") == C15_SERVED_MERGED_TREE_SHA256,
        "C15 served tree drift",
    )
    require(
        c15.get("tokenizer_identity_sha256")
        == "bfeb2cd71b29cf06c381c988347a432f56bbae668d8bf8e2b58dec0f4345ae5f",
        "tokenizer identity must be corrected-C15 pin",
    )
    require(
        c15.get("tokenizer_chat_template_sha256")
        == "72b15a81c6358691d5af5ace9fbe845b5aa33cca921c2449d5f6a83c4ab3f4ee",
        "chat template must be corrected-C15 pin",
    )
    sim_raw = receipt.get("simulator_identity")
    require(isinstance(sim_raw, Mapping), "simulator_identity required")
    assert isinstance(sim_raw, Mapping)
    sim = dict(sim_raw)
    require(is_sha256(sim.get("base_tree_sha256")), "simulator base tree TODO")
    require(is_sha256(sim.get("lora_tree_sha256")), "simulator lora tree TODO")
    require(
        sim.get("base_tree_sha256")
        == "d44bf03bf44b63381878d6cb20655acab57325d90ab6f311a3226073da086f8a",
        "simulator base tree must match corrected pin",
    )
    require(
        sim.get("lora_tree_sha256")
        == "cc12e71ea834f907070457bbbe6533c74998c2be033cb9b5e3a856a83ca6a95e",
        "simulator lora tree must match corrected pin",
    )
    # Dual interpreter identity required; legacy single-only fails closed for live T8.
    train_interp = receipt.get("train_interpreter_identity")
    eval_interp = receipt.get("eval_interpreter_identity")
    require(
        isinstance(train_interp, Mapping),
        "train_interpreter_identity required (legacy single interpreter fails closed)",
    )
    require(
        isinstance(eval_interp, Mapping),
        "eval_interpreter_identity required (legacy single interpreter fails closed)",
    )
    assert isinstance(train_interp, Mapping) and isinstance(eval_interp, Mapping)
    require(
        train_interp.get("resolved_path") == FIXED_INTERPRETER,
        "train interpreter path drift",
    )
    require(
        eval_interp.get("resolved_path")
        == "/root/autodl-tmp/src/OpenPipe-ART-main/vllm_runtime/.venv/bin/python",
        "eval interpreter path drift",
    )
    for label, block in (("train", train_interp), ("eval", eval_interp)):
        require(is_sha256(block.get("binary_sha256")), f"{label} binary_sha256 TODO")
        require(is_sha256(block.get("pyvenv_cfg_sha256")), f"{label} pyvenv_cfg_sha256 TODO")
        require(
            is_sha256(block.get("package_version_fingerprint_sha256")),
            f"{label} package_version_fingerprint_sha256 TODO",
        )
    art_id = receipt.get("art_runtime_identity")
    require(isinstance(art_id, Mapping), "art_runtime_identity required")
    assert isinstance(art_id, Mapping)
    require(
        art_id.get("git_head") == ART_GIT_HEAD,
        "art_runtime_identity.git_head drift",
    )
    # F-ART-04: every ART critical source hash key/value required by runtime gate.
    hashes = art_id.get("source_hashes_sha256") or art_id.get("critical_source_hashes")
    require(isinstance(hashes, Mapping), "art_runtime_identity source hashes required")
    assert isinstance(hashes, Mapping)
    for rel, expected in ART_CRITICAL_SOURCE_HASHES.items():
        require(rel in hashes, f"missing ART critical source hash key: {rel}")
        require(
            hashes[rel] == expected,
            f"ART critical source hash drift for {rel}: expected {expected}, got {hashes.get(rel)}",
        )


def assert_gpu_idle() -> dict[str, Any]:
    """Pre-launch / post-exit zero residual GPU compute check (no model import)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.STDOUT,
        )
    except FileNotFoundError as exc:
        raise P3T6Error("nvidia-smi unavailable for GPU idle check") from exc
    except subprocess.CalledProcessError as exc:
        raise P3T6Error(f"nvidia-smi failed: {exc.output}") from exc
    active = [line.strip() for line in out.splitlines() if line.strip()]
    require(not active, f"GPU not idle; residual compute PIDs: {active}")
    return {"status": "GPU_IDLE", "active_pids": []}


def cpu_preflight(
    *,
    receipt_path: Path,
    receipt_sha256: str,
    expected_run_root: Path,
    data_dir: Path = DEFAULT_DATA_DIR,
    packet_dir: Path = DEFAULT_PACKET_DIR,
    evidence_hashes_path: Path = DEFAULT_EVIDENCE_HASHES,
    require_clean_git: bool = True,
    check_gpu: bool = True,
) -> dict[str, Any]:
    """All gates before any backend import. Never loads models or CUDA libraries."""
    receipt_path = Path(receipt_path)
    require(
        receipt_path.is_file() and not receipt_path.is_symlink(), "receipt must be regular file"
    )
    actual_sha = file_sha256(receipt_path)
    require(actual_sha == receipt_sha256, "receipt SHA mismatch")
    receipt = json.loads(receipt_path.read_bytes())
    require(isinstance(receipt, dict), "receipt must be object")

    pkt = packet_sha256(packet_dir=packet_dir)
    validate_owner_receipt(receipt, packet_sha=pkt)

    freeze = read_json(Path(data_dir) / "packet_freeze.json")
    require(
        receipt["freeze_contract_sha256"] == freeze["freeze_contract_sha256"],
        "receipt freeze hash mismatch",
    )
    # Rule 3: exact run_root match, or prefix-derived leaf validated against constraints.
    resolved_run_root = validate_resolved_run_root(
        receipt,
        receipt_sha256=receipt_sha256,
        run_root=expected_run_root,
    )
    require(str(resolved_run_root) == str(expected_run_root), "run_root mismatch")

    composition = Path(data_dir) / "training_composition_288.jsonl"
    require(composition.is_file(), "composition missing")
    lines = composition.read_bytes().splitlines()
    require(len(lines) == PATCH_ROW_COUNT, "composition not 288 rows")

    # F-T7-01: bind exact digests of composition/config/schedules before any GPU step.
    expected_digests, digest_source = resolve_expected_packet_digests(
        receipt=receipt,
        evidence_hashes_path=Path(evidence_hashes_path),
    )
    verified_digests = verify_packet_data_digests(
        data_dir=Path(data_dir),
        expected_digests=expected_digests,
    )
    # Gitignored nested retention source (all 144 T4 rows): present/size/SHA pin.
    # Must fail closed here so missing exact-commit deploy assets never reach launch.
    retention_nested_source = verify_retention_nested_source(repo_root=REPO_ROOT)
    # Cross-check receipt-level composition/reuse pins when present.
    if is_sha256(receipt.get("training_composition_sha256")):
        require(
            verified_digests["training_composition_288.jsonl"]
            == receipt["training_composition_sha256"],
            "receipt training_composition_sha256 mismatch vs data file",
        )
    if is_sha256(receipt.get("reuse_audit_sha256")):
        reuse = read_json(Path(data_dir) / "reuse_audit.json")
        require(
            receipt["reuse_audit_sha256"] == reuse["audit_sha256"],
            "receipt reuse_audit_sha256 mismatch vs reuse_audit.json audit_sha256 field",
        )
        require(
            verified_digests["reuse_audit.json"]
            == file_sha256(Path(data_dir) / "reuse_audit.json"),
            "reuse_audit file digest internal inconsistency",
        )

    # Rule 2: content manifest is the code-identity authority when present;
    # otherwise clean-git (or UNVERIFIED under --skip-git) as before.
    code_identity = resolve_code_identity(
        receipt,
        repo_root=REPO_ROOT,
        require_clean_git=require_clean_git,
    )

    gpu = assert_gpu_idle() if check_gpu else {"status": "GPU_CHECK_SKIPPED"}

    # F-ART-01: early dual-runtime preflight — live-measure BOTH train/eval
    # interpreter identities (path, binary SHA, pyvenv.cfg, package fingerprint)
    # and host assets/ART identity against receipt before launch approval is
    # consumed. Missing host paths stay receipt-pinned (CPU laptop safe).
    # Later per-phase gates remain defense-in-depth. No ML package/model imports.
    # Lazy import avoids t6_executor ↔ t8_common circular import at module load.
    from phase6.plan030_p3_t8_runtime_identity import gate_runtime_before_phase

    dual_runtime: dict[str, Any] = {}
    for phase in ("train", "eval"):
        dual_runtime[phase] = gate_runtime_before_phase(
            receipt=receipt,
            phase=phase,
            measure_assets=True,
            measure_interpreter=True,
            measure_art=(phase == "train"),
        )
        require(
            dual_runtime[phase].get("status") == "RUNTIME_GATE_PASS",
            f"early dual-runtime preflight failed for phase={phase}",
        )

    report = {
        "schema_version": 1,
        "status": "CPU_PREFLIGHT_PASS_EXECUTION_STILL_OWNER_GATED_BY_LAUNCHER",
        "program": PROGRAM_ID,
        "implementation_commit": receipt["implementation_commit"],
        "git_head": code_identity.get("git_head"),
        "code_identity_source": code_identity["code_identity_source"],
        "code_identity": code_identity,
        "resolved_run_root": str(resolved_run_root),
        "receipt_sha256": receipt_sha256,
        "packet_sha256": pkt,
        "freeze_contract_sha256": freeze["freeze_contract_sha256"],
        "episode_ceiling": receipt["episode_ceiling"],
        "packet_data_digest_source": digest_source,
        "packet_data_digests_verified": verified_digests,
        "packet_data_digest_count": len(verified_digests),
        "retention_nested_source": retention_nested_source,
        "dual_runtime_preflight": dual_runtime,
        "gpu_idle": gpu,
        "backend_import": False,
        "model_load": False,
        "cuda": False,
        "sft": False,
        "k8": False,
        "execution_authorized": False,
    }
    report["preflight_sha256"] = sha256_bytes(canonical(report))
    return report


def refuse_execution_without_owner() -> None:
    raise P3T6Error(
        "GPU-A execution is not authorized by the CPU packet alone. "
        "Owner must issue an exact receipt and set the launch environment gate."
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="P3-T6 CPU preflight / receipt tools")
    sub = parser.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("receipt-template")
    t.add_argument("--output", type=Path, required=True)
    t.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p = sub.add_parser("cpu-preflight")
    p.add_argument("--owner-receipt", type=Path, required=True)
    p.add_argument("--owner-receipt-sha256", required=True)
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--packet-dir", type=Path, default=DEFAULT_PACKET_DIR)
    p.add_argument(
        "--evidence-hashes",
        type=Path,
        default=DEFAULT_EVIDENCE_HASHES,
        help="Frozen evidence hashes.json used to bind packet-data digests (F-T7-01)",
    )
    p.add_argument("--skip-git", action="store_true")
    p.add_argument("--skip-gpu", action="store_true")
    v = sub.add_parser("verify-packet-digests")
    v.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    v.add_argument("--evidence-hashes", type=Path, default=DEFAULT_EVIDENCE_HASHES)
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.cmd == "receipt-template":
        value = build_owner_receipt_template(data_dir=args.data_dir)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(canonical(value))
        print(file_sha256(args.output))
        return 0
    if args.cmd == "verify-packet-digests":
        expected = load_expected_packet_digests(args.evidence_hashes)
        verified = verify_packet_data_digests(data_dir=args.data_dir, expected_digests=expected)
        print(
            canonical(
                {
                    "status": "PACKET_DATA_DIGESTS_MATCH",
                    "count": len(verified),
                    "digests": verified,
                    "execution_authorized": False,
                }
            ).decode(),
            end="",
        )
        return 0
    if args.cmd == "cpu-preflight":
        report = cpu_preflight(
            receipt_path=args.owner_receipt,
            receipt_sha256=args.owner_receipt_sha256,
            expected_run_root=args.run_root,
            data_dir=args.data_dir,
            packet_dir=args.packet_dir,
            evidence_hashes_path=args.evidence_hashes,
            require_clean_git=not args.skip_git,
            check_gpu=not args.skip_gpu,
        )
        print(canonical(report).decode(), end="")
        return 0
    refuse_execution_without_owner()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
