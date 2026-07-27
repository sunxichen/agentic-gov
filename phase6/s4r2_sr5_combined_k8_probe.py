"""CPU-only SR5 five-cell K=8 freeze, outcome analyzer, and result validator.

This is a deliberately narrow preflight module.  It builds the fixed 120-task
panel from already persisted candidate bytes and independently replays the
terminal-gated Reward-v3 outcome on post-CUDA *persisted* rows.  It never
constructs a backend, calls a provider, or runs a rollout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

from agentic_gov.reward.complete import compute_r_complete
from agentic_gov.reward.terminal import TERMINAL_ACTIONS, compute_r_terminal
from agentic_gov.schemas.task import CanonicalTask
from phase6.s4r2_sr5_combined_k8_stage0 import PORTABLE_FILES, validate_stage0_bundle
from phase6.s4r2_sr5_generation import validate_persisted_bundle
from phase6.s4r2_sr5_purchase_fwr_redesign import validate_persisted_purchase_bundle
from phase6.s4r2_sr5_reward_v3_sr5a import validate_persisted_v3_sr5a_bundle

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "phase6/data/sr5_combined_five_cell_k8_probe"
EVIDENCE_DIR = REPO_ROOT / "phase6/artifacts/s4r2_sr5_combined_k8_preflight_evidence"

WAVE1_DATA = Path("phase6/data/sr5_curriculum_wave1")
PURCHASE_DATA = Path("phase6/data/sr5_purchase_fwr_l1l2_redesign_wave1")
WAVE1_V3_EVIDENCE = Path("phase6/artifacts/s4r2_sr5_reward_v3_sr5a_evidence")
PURCHASE_V3_EVIDENCE = Path("phase6/artifacts/s4r2_sr5_purchase_fwr_l1l2_redesign_evidence")

BINDING_ID = "sr5-combined-five-cell-k8-probe-20260723-r1"
REWARD_VERSION = "phase6_reward_v3_terminal_gated_outcome"
CONFIG_SHA256 = "5482babb477eec3a03f5a97884bb1c49fed555a42bc195269ece0bfc9669aba9"
NLI_SHA256 = "sha256:b702ce71b39f6188dbce3b297ec25c5394a4254b0c38b602ba57d93a06b11def"
CHECKPOINT_ID = "pre-rl-sft:qwen3-4b:checkpoint-720:merged_4b_ckpt720"
AGENT_PATH = "/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720"
SIMULATOR_BASE = "/root/autodl-tmp/models/modelscope/Qwen__Qwen3-4B"
SIMULATOR_LORA = "/root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64/checkpoint-2070"
REMOTE_REPO = "/root/agentic-gov"
STREAM1_DIR = "/root/autodl-tmp/data/stream1_v1.0/stream1_final"

# This source pin is intentionally unset during preparation.  A later independent
# review must change this source constant to the SHA-256 of one specific owner
# execution receipt; no CLI option, environment variable, or run metadata may
# override it.
ACCEPTED_EXECUTION_RECEIPT_SHA256: str | None = (
    "e779b673330bf99c63a32a71a6cea36e38c75c0b04bb42a9504d73680d5a2b38"
)

PREREQUISITE_DIR = "prerequisites"
PREREQUISITE_FILES = {
    "attestation.json": (
        Path("/tmp/agentic-gov-sr5-combined-k8-prerequisite-attestation.json"),
        "d92c13d4e431cd56f8a54f8da547ebbbda8101207bc20293135448400331396b",
    ),
    "wave1_standards_closure.md": (
        Path("/tmp/agentic-gov-reward-v3-sr5a-standards-closure-result.md"),
        "97fd3737c1272bc901399d0644628ac84ea4cf2e7e594c81fa0faa35caed0d6f",
    ),
    "wave1_scientific_closure.md": (
        Path("/tmp/agentic-gov-reward-v3-sr5a-scientific-closure-result.md"),
        "52acd797e6961583aa27b08b7ab03a2a5fe4e0a0844e45a7a19950d874cc386a",
    ),
    "purchase_standards_review.md": (
        Path("/tmp/agentic-gov-purchase-fwr-postgeneration-standards-review-result.md"),
        "d59ff0349b61ce186ce766c84cdf89f70bbc730bc4657bac09d177d18f0548fd",
    ),
    "purchase_scientific_review.md": (
        Path("/tmp/agentic-gov-purchase-fwr-postgeneration-scientific-review-result.md"),
        "7caa1dd25d297de008abff0a08ca4931ff9dc0028aaf18b9fe77315884ef9278",
    ),
}
STREAM1_HASHES = {
    "agent_sft_main.jsonl": "14d29a85de60b45f2794b379bb3d1a2e3acbca7fbe352f57d721ba4ee7c6a724",
    "agent_sft_contrast_pairs.jsonl": "9ad7e9987dbb48a468063a80918485d3bd42494fd9015b56224c0c9e655aeb3a",
    "agent_sft_naturalized_pairs.jsonl": "c43ba859404bf465de71378ccec60bedb1f6f70c808d9ab6a611639b919260c9",
    "agent_sft_adversarial.jsonl": "75017488d90d6df487f561dce539198bfff5c754c43faee5be393c64dbc1355e",
}

CELLS = (
    "account_balance_query|FinishWithRefusal",
    "loan_repayment_query|Escalate",
    "loan_repayment_query|FinishWithRefusal",
    "withdrawal_for_purchase|FinishWithRefusal",
    "withdrawal_for_rent|FinishWithRefusal",
)
LEVELS = ("L1", "L2", "L3")
PANEL_FILE = "panel_manifest.jsonl"
SUPPLEMENTAL_FILE = "combined_supplemental_tasks.jsonl"
FREEZE_FILE = "freeze.json"
PREFLIGHT_FILE = "preflight_report.json"
LEDGER_FILE = "hashes.json"
SOURCE_PIN_MODULE_PATH = Path("phase6/s4r2_sr5_combined_k8_probe.py")
SOURCE_PIN_TRANSITION_CONTRACT_VERSION = "sr5-combined-k8-source-pin-transition-v1"
POST_PIN_REMOTE_IDENTITY_CONTRACT_VERSION = "sr5-combined-k8-post-pin-identity-v1"
SOURCE_PIN_TRANSITION_FILE = "source_pin_transition.json"
BASELINE_STAGE0_MANIFEST_FILE = "baseline_stage0_remote_identity_manifest.json"
BASELINE_STAGE0_LEDGER_FILE = "baseline_stage0_hashes.json"
POST_PIN_REMOTE_IDENTITY_FILE = "post_pin_remote_identity_manifest.json"
BASELINE_STAGE0_DIR = "baseline_stage0"
REMOTE_FILE_IDENTITY_SOURCES = {
    "combined_probe_code": Path("phase6/s4r2_sr5_combined_k8_probe.py"),
    "stage0_producer_code": Path("phase6/s4r2_sr5_combined_k8_stage0.py"),
    "free_rollout_code": Path("phase6/free_rollout_eval.py"),
}
_PRE_PIN_ASSIGNMENT = b"ACCEPTED_EXECUTION_RECEIPT_SHA256: str | None = None\n"
_POST_PIN_ASSIGNMENT_PREFIX = b'ACCEPTED_EXECUTION_RECEIPT_SHA256: str | None = "'
_POST_PIN_ASSIGNMENT_SUFFIX = b'"\n'


class CombinedK8ProbeError(RuntimeError):
    """A frozen-panel, provenance, or result-contract violation."""


def _canonical(value: Any) -> bytes:
    return (
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        + "\n"
    ).encode("utf-8")


def _sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _single_file_tree_sha256(path: str, file_sha256: str) -> str:
    """Return the exact sha256-tree-v1 identity for one regular file root."""

    if not _is_sha256(file_sha256) or not PurePosixPath(path).name:
        raise CombinedK8ProbeError("single-file tree identity inputs are malformed")
    return _sha(f"{PurePosixPath(path).name}\0{file_sha256}\n".encode())


def _source_pin_transition_contract(root: Path) -> dict[str, Any]:
    """Return the exact pre-pin source contract from either pin state."""

    source = root / SOURCE_PIN_MODULE_PATH
    try:
        source_bytes = source.read_bytes()
    except OSError as exc:
        raise CombinedK8ProbeError(f"missing source-pin module: {source}") from exc
    if source_bytes.count(_PRE_PIN_ASSIGNMENT) == 1:
        pre_pin_source = source_bytes
    elif ACCEPTED_EXECUTION_RECEIPT_SHA256 is not None:
        post_pin_assignment = _post_pin_assignment(ACCEPTED_EXECUTION_RECEIPT_SHA256)
        if source_bytes.count(post_pin_assignment) != 1:
            raise CombinedK8ProbeError(
                "source-pin module lacks one canonical pinned or unpinned assignment"
            )
        pre_pin_source = source_bytes.replace(post_pin_assignment, _PRE_PIN_ASSIGNMENT)
    else:
        raise CombinedK8ProbeError(
            "source-pin module lacks one canonical pinned or unpinned assignment"
        )
    return {
        "version": SOURCE_PIN_TRANSITION_CONTRACT_VERSION,
        "probe_module_path": SOURCE_PIN_MODULE_PATH.as_posix(),
        "pre_pin_module_sha256": _sha(pre_pin_source),
        "pre_pin_assignment": _PRE_PIN_ASSIGNMENT.decode("ascii"),
        "post_pin_assignment_format": (
            _POST_PIN_ASSIGNMENT_PREFIX + b"{receipt_sha256}" + _POST_PIN_ASSIGNMENT_SUFFIX
        ).decode("ascii"),
        "receipt_sha256_shape": "lowercase-64-hex",
        "baseline_stage0_manifest_file": BASELINE_STAGE0_MANIFEST_FILE,
        "baseline_stage0_root_ledger_file": BASELINE_STAGE0_LEDGER_FILE,
    }


def _post_pin_assignment(receipt_sha256: str) -> bytes:
    if not _is_sha256(receipt_sha256):
        raise CombinedK8ProbeError("receipt SHA-256 must be lowercase 64-hex")
    return (
        _POST_PIN_ASSIGNMENT_PREFIX + receipt_sha256.encode("ascii") + _POST_PIN_ASSIGNMENT_SUFFIX
    )


def _reconstruct_post_pin_source(pre_pin_source: bytes, receipt_sha256: str) -> bytes:
    if pre_pin_source.count(_PRE_PIN_ASSIGNMENT) != 1:
        raise CombinedK8ProbeError("pre-pin source lacks one canonical receipt assignment")
    return pre_pin_source.replace(_PRE_PIN_ASSIGNMENT, _post_pin_assignment(receipt_sha256))


def _read_json(path: Path) -> dict[str, Any]:
    if path.is_symlink():
        raise CombinedK8ProbeError(f"symlinked JSON artifact is forbidden: {path}")
    try:
        payload = path.read_bytes()
        value = json.loads(payload)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CombinedK8ProbeError(f"invalid JSON artifact: {path}") from exc
    if not isinstance(value, dict) or _canonical(value) != payload:
        raise CombinedK8ProbeError(f"non-canonical JSON artifact: {path}")
    return value


def _read_jsonl(path: Path) -> list[tuple[bytes, dict[str, Any]]]:
    try:
        payload = path.read_bytes()
    except OSError as exc:
        raise CombinedK8ProbeError(f"missing JSONL artifact: {path}") from exc
    if not payload or not payload.endswith(b"\n"):
        raise CombinedK8ProbeError(f"JSONL must be nonempty and newline-terminated: {path}")
    rows: list[tuple[bytes, dict[str, Any]]] = []
    for number, line in enumerate(payload.splitlines(keepends=True), start=1):
        try:
            value = json.loads(line)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CombinedK8ProbeError(f"invalid JSONL row {number}: {path}") from exc
        if not isinstance(value, dict) or _canonical(value) != line:
            raise CombinedK8ProbeError(f"non-canonical JSONL row {number}: {path}")
        rows.append((line, value))
    return rows


def _read_runtime_json(path: Path) -> dict[str, Any]:
    """Read a runtime report whose presentation whitespace is not frozen."""

    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CombinedK8ProbeError(f"invalid runtime JSON artifact: {path}") from exc
    if not isinstance(value, dict):
        raise CombinedK8ProbeError(f"runtime JSON artifact is not an object: {path}")
    return value


def _read_runtime_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read evaluator JSONL as emitted; runtime rows need not be canonical JSON."""

    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise CombinedK8ProbeError(f"missing runtime JSONL artifact: {path}") from exc
    if not lines:
        raise CombinedK8ProbeError(f"runtime JSONL is empty: {path}")
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(lines, start=1):
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise CombinedK8ProbeError(f"invalid runtime JSONL row {number}: {path}") from exc
        if not isinstance(value, dict):
            raise CombinedK8ProbeError(f"runtime JSONL row {number} is not an object: {path}")
        rows.append(value)
    return rows


def _file_identity(root: Path, relative: Path) -> dict[str, str]:
    path = root / relative
    return {"path": relative.as_posix(), "sha256": _sha(path.read_bytes())}


def _cell(task: CanonicalTask) -> str:
    return f"{task.task_type}|{task.metadata.expected_terminal_action}"


def _task_sources(
    root: Path,
) -> tuple[
    dict[str, tuple[bytes, CanonicalTask, dict[str, Any]]],
    dict[str, tuple[bytes, CanonicalTask, dict[str, Any]]],
]:
    """Read source task lines exactly once; values retain their original bytes."""

    def load(data: Path) -> dict[str, tuple[bytes, CanonicalTask, dict[str, Any]]]:
        task_rows = _read_jsonl(root / data / "tasks.jsonl")
        manifest_rows = _read_jsonl(root / data / "generation_manifest.jsonl")
        if len(task_rows) != len(manifest_rows):
            raise CombinedK8ProbeError(f"task/manifest count mismatch: {data}")
        out: dict[str, tuple[bytes, CanonicalTask, dict[str, Any]]] = {}
        for (line, value), (_, manifest) in zip(task_rows, manifest_rows, strict=True):
            task = CanonicalTask.model_validate(value)
            if task.task_id in out or manifest.get("task_id") != task.task_id:
                raise CombinedK8ProbeError(f"task source identity mismatch: {data}")
            if manifest.get("task_sha256") != _sha(line):
                raise CombinedK8ProbeError(f"task source hash mismatch: {task.task_id}")
            out[task.task_id] = (line, task, manifest)
        return out

    return load(WAVE1_DATA), load(PURCHASE_DATA)


def _evidence_identity(root: Path, evidence: Path, binding_id: str) -> dict[str, Any]:
    manifest = _read_json(root / evidence / "manifest.json")
    report = _read_json(root / evidence / "sr5a_v3_report.json")
    if (
        manifest.get("reward_formula_version", REWARD_VERSION) != REWARD_VERSION
        or manifest.get("config_sha256") != CONFIG_SHA256
        or manifest.get("v3_config_binding_id") != binding_id
        or report.get("aggregate_verdict") != "PASS"
    ):
        raise CombinedK8ProbeError(f"Reward-v3 evidence identity is not usable: {evidence}")
    # Preserve source governance fields verbatim.  A caller must not rewrite an
    # evidence producer's owner_accepted=false into an invented acceptance.
    return {
        "evidence_dir": evidence.as_posix(),
        "manifest_sha256": _sha((root / evidence / "manifest.json").read_bytes()),
        "report_sha256": _sha((root / evidence / "sr5a_v3_report.json").read_bytes()),
        "validation_sha256": _sha(
            (
                root
                / evidence
                / (
                    "validation_report.json"
                    if evidence == WAVE1_V3_EVIDENCE
                    else "bundle_validation_report.json"
                )
            ).read_bytes()
        ),
        "reward_version": REWARD_VERSION,
        "config_sha256": CONFIG_SHA256,
        "binding_id": binding_id,
        "source_report_owner_accepted": report.get("owner_accepted"),
        "source_report_status": report.get("status"),
    }


def _prerequisite_validations(root: Path) -> dict[str, Any]:
    """Run established CPU-only validators before freezing a derivative panel."""

    wave1 = validate_persisted_bundle(repo_root=root)
    wave1_v3 = validate_persisted_v3_sr5a_bundle(evidence_dir=root / WAVE1_V3_EVIDENCE)
    purchase = validate_persisted_purchase_bundle(repo_root=root)
    expected = {
        "wave1": "VALID_PERSISTED_WAVE1_BUNDLE_CANDIDATE_ONLY_NOT_ADMITTED",
        "wave1_v3": "VALID_PERSISTED_REWARD_V3_SR5A_BUNDLE_CANDIDATE_ONLY_NOT_ADMITTED",
        "purchase": "VALID_PERSISTED_PURCHASE_FWR_REDESIGN_BUNDLE_CANDIDATE_ONLY_NOT_ADMITTED",
    }
    actual = {
        "wave1": wave1.get("status"),
        "wave1_v3": wave1_v3.get("status"),
        "purchase": purchase.get("status"),
    }
    if actual != expected:
        raise CombinedK8ProbeError(f"prerequisite validator status mismatch: {actual}")
    return actual


def build_panel(
    root: Path = REPO_ROOT, *, validate_prerequisites: bool = True
) -> list[dict[str, Any]]:
    """Build the exact 5×3×8 panel without writing or transforming task bytes."""

    if validate_prerequisites:
        _prerequisite_validations(root)
    wave1, purchase = _task_sources(root)
    wave1_evidence = _evidence_identity(root, WAVE1_V3_EVIDENCE, "sr5-wave1-v3-sr5a-20260722-r1")
    purchase_evidence = _evidence_identity(
        root, PURCHASE_V3_EVIDENCE, "sr5-purchase-fwr-redesign-v3-sr5a-20260723-r1"
    )
    ladder = _read_json(root / PURCHASE_DATA / "combined_ladder_manifest.json")
    excluded = set(ladder.get("old_l1_l2_excluded_task_ids", []))
    required_excluded = {f"sr5w1_sr5w1-{number:03d}" for number in range(72, 88)}
    if excluded != required_excluded:
        raise CombinedK8ProbeError("purchase old L1/L2 exclusion set drifted")

    selected: list[dict[str, Any]] = []
    # The four non-purchase cells are immutable Wave-1 task lines by reference.
    for task_id, (line, task, manifest) in wave1.items():
        cell = _cell(task)
        if cell not in CELLS or cell == "withdrawal_for_purchase|FinishWithRefusal":
            continue
        level = manifest.get("level")
        if level not in LEVELS:
            raise CombinedK8ProbeError(f"Wave-1 level missing: {task_id}")
        selected.append(
            {
                "cell": cell,
                "level": level,
                "provenance": "immutable_wave1",
                "source_role": "immutable_wave1_non_purchase",
                "source_path": (WAVE1_DATA / "tasks.jsonl").as_posix(),
                "task_id": task_id,
                "family_id": task.metadata.family_id,
                "canonical_task_sha256": _sha(line),
                "source_row_sha256": _sha(line),
                "expected_terminal_action": task.metadata.expected_terminal_action,
                "accepted_sr5a_evidence_identity": wave1_evidence,
                "_source_line": line,
            }
        )

    ladder_entries = ladder.get("entries")
    if not isinstance(ladder_entries, list) or len(ladder_entries) != 24:
        raise CombinedK8ProbeError("purchase combined ladder must have exactly 24 entries")
    for entry in ladder_entries:
        if not isinstance(entry, dict):
            raise CombinedK8ProbeError("purchase ladder entry is malformed")
        ladder_task_id = entry.get("task_id")
        ladder_level = entry.get("level")
        source_role = entry.get("source_role")
        if (
            not isinstance(ladder_task_id, str)
            or not isinstance(ladder_level, str)
            or ladder_level not in LEVELS
        ):
            raise CombinedK8ProbeError("purchase ladder task identity is malformed")
        if ladder_task_id in excluded:
            raise CombinedK8ProbeError("old Wave-1 purchase L1/L2 cannot enter panel")
        source = purchase if source_role == "new_redesign" else wave1
        expected_role = "new_redesign" if source is purchase else "immutable_wave1_retained_l3"
        item = source.get(ladder_task_id)
        if source_role != expected_role or item is None:
            raise CombinedK8ProbeError(f"purchase ladder source role mismatch: {ladder_task_id}")
        line, task, _ = item
        if (
            _cell(task) != "withdrawal_for_purchase|FinishWithRefusal"
            or task.metadata.family_id != entry.get("family_id")
            or _sha(line) != entry.get("task_sha256")
        ):
            raise CombinedK8ProbeError(f"purchase ladder byte identity mismatch: {ladder_task_id}")
        selected.append(
            {
                "cell": _cell(task),
                "level": ladder_level,
                "provenance": "accepted_purchase_redesign"
                if source is purchase
                else "immutable_wave1",
                "source_role": source_role,
                "source_path": (
                    (PURCHASE_DATA if source is purchase else WAVE1_DATA) / "tasks.jsonl"
                ).as_posix(),
                "task_id": ladder_task_id,
                "family_id": task.metadata.family_id,
                "canonical_task_sha256": _sha(line),
                "source_row_sha256": _sha(line),
                "expected_terminal_action": task.metadata.expected_terminal_action,
                "accepted_sr5a_evidence_identity": purchase_evidence
                if source is purchase
                else wave1_evidence,
                "_source_line": line,
            }
        )

    selected.sort(
        key=lambda row: (
            CELLS.index(str(row["cell"])),
            LEVELS.index(str(row["level"])),
            str(row["task_id"]),
        )
    )
    _validate_panel_shape(selected)
    return selected


def _public_panel(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [{key: value for key, value in row.items() if key != "_source_line"} for row in rows]


def _validate_panel_shape(rows: Sequence[Mapping[str, Any]]) -> None:
    if len(rows) != 120 or len({row.get("task_id") for row in rows}) != 120:
        raise CombinedK8ProbeError("panel must have exactly 120 unique tasks")
    counts = Counter((row.get("cell"), row.get("level")) for row in rows)
    expected = {(cell, level): 8 for cell in CELLS for level in LEVELS}
    if counts != expected:
        raise CombinedK8ProbeError(
            f"panel does not have exact five-cell L1/L2/L3×8 shape: {counts}"
        )
    purchase = [
        row for row in rows if row.get("cell") == "withdrawal_for_purchase|FinishWithRefusal"
    ]
    if Counter(row.get("source_role") for row in purchase) != Counter(
        {"new_redesign": 16, "immutable_wave1_retained_l3": 8}
    ):
        raise CombinedK8ProbeError("purchase panel must be new L1/L2 plus retained immutable L3")


def build_shards(panel: Sequence[Mapping[str, Any]]) -> dict[int, list[dict[str, Any]]]:
    """Split each eight-task stratum into four tasks per GPU deterministically."""

    _validate_panel_shape(panel)
    shards: dict[int, list[dict[str, Any]]] = {0: [], 1: []}
    for cell in CELLS:
        for level in LEVELS:
            stratum = sorted(
                (dict(row) for row in panel if row["cell"] == cell and row["level"] == level),
                key=lambda row: str(row["task_id"]),
            )
            if len(stratum) != 8:
                raise CombinedK8ProbeError("panel stratum is not exactly eight tasks")
            for index, row in enumerate(stratum):
                row["shard"] = 0 if index < 4 else 1
                shards[row["shard"]].append(row)
    for shard, rows in shards.items():
        rows.sort(
            key=lambda row: (
                CELLS.index(str(row["cell"])),
                LEVELS.index(str(row["level"])),
                str(row["task_id"]),
            )
        )
        if len(rows) != 60 or Counter((row["cell"], row["level"]) for row in rows) != {
            (cell, level): 4 for cell in CELLS for level in LEVELS
        }:
            raise CombinedK8ProbeError(f"shard {shard} violates the 60 / 4-per-stratum contract")
    return shards


def _remote_identity_contract() -> dict[str, Any]:
    """Describe the later CPU/disk-only identity preflight; never invent its digests."""

    return {
        "algorithm": {
            "name": "sha256-tree-v1",
            "regular_file_record": "relative_posix_path + NUL + sha256 + newline",
            "ordering": "lexicographic relative POSIX path",
            "symlinks": "forbidden",
            "directories": "not hashed directly; all regular descendants are included",
        },
        "remote_paths": {
            "agent_model": AGENT_PATH,
            "agent_tokenizer": AGENT_PATH,
            "simulator_model": SIMULATOR_BASE,
            "simulator_lora": SIMULATOR_LORA,
            "simulator_tokenizer": SIMULATOR_LORA,
            "stream1_dir": STREAM1_DIR,
            "combined_panel": f"{REMOTE_REPO}/phase6/data/sr5_combined_five_cell_k8_probe/{PANEL_FILE}",
            "combined_supplemental": (
                f"{REMOTE_REPO}/phase6/data/sr5_combined_five_cell_k8_probe/{SUPPLEMENTAL_FILE}"
            ),
            "shard0_manifest": (
                f"{REMOTE_REPO}/phase6/data/sr5_combined_five_cell_k8_probe/shards/"
                "shard0_manifest.jsonl"
            ),
            "shard1_manifest": (
                f"{REMOTE_REPO}/phase6/data/sr5_combined_five_cell_k8_probe/shards/"
                "shard1_manifest.jsonl"
            ),
            "combined_probe_code": f"{REMOTE_REPO}/phase6/s4r2_sr5_combined_k8_probe.py",
            "stage0_producer_code": f"{REMOTE_REPO}/phase6/s4r2_sr5_combined_k8_stage0.py",
            "free_rollout_code": f"{REMOTE_REPO}/phase6/free_rollout_eval.py",
        },
        "stream1_file_sha256": STREAM1_HASHES,
        "stage": "STAGE_0_CPU_DISK_IDENTITY_ONLY_NO_LEASE_NO_CUDA_NO_VLLM",
    }


def _runner_native_config() -> dict[str, Any]:
    """The exact runner-emitted contract excluding explicitly modelled variants."""

    data = f"{REMOTE_REPO}/phase6/data/sr5_combined_five_cell_k8_probe"
    return {
        "stream1_dir": STREAM1_DIR,
        "agent_model_name_or_path": AGENT_PATH,
        "agent_lora_path": None,
        "agent_tokenizer_name_or_path": AGENT_PATH,
        "effective_agent_tokenizer_name_or_path": AGENT_PATH,
        "simulator_model_name_or_path": SIMULATOR_BASE,
        "simulator_lora_path": SIMULATOR_LORA,
        "simulator_tokenizer_name_or_path": SIMULATOR_LORA,
        "effective_simulator_tokenizer_name_or_path": SIMULATOR_LORA,
        "max_samples": None,
        "rollouts_per_task": 8,
        "max_turns": 15,
        "initial_user_source": "task_opening_message",
        "agent_temperature": 1.0,
        "agent_top_p": 0.95,
        "agent_max_tokens": 1024,
        "simulator_temperature": 0.6,
        "simulator_top_p": 0.9,
        "simulator_max_tokens": 512,
        "agent_gpu_memory_utilization": 0.45,
        "simulator_gpu_memory_utilization": 0.30,
        "max_model_len": 8192,
        "leak_warn_threshold": 0.05,
        "task_type_filter": None,
        "resume": False,
        "probe_checkpoint": CHECKPOINT_ID,
        "pass_criterion": "strict_success",
        "reward_threshold": None,
        "write_learnability_sidecar_file": False,
        "episode_concurrency": 8,
        "batch_max_wait_ms": 8.0,
        "supplemental_task_jsonl": [f"{data}/{SUPPLEMENTAL_FILE}"],
        "require_manifest_tasks": True,
        "rng_seed_consumed": False,
    }


def _runtime_contract() -> dict[str, Any]:
    return {
        "runner": "phase6.free_rollout_eval",
        "k": 8,
        "total_rollouts": 960,
        "per_shard_rollouts": 480,
        "checkpoint_id": CHECKPOINT_ID,
        "gpu_shards": {"0": 0, "1": 1},
        "runner_native_config": _runner_native_config(),
        "shard_specific_runner_fields": {
            "split_manifest": {
                "0": f"{REMOTE_REPO}/phase6/data/sr5_combined_five_cell_k8_probe/shards/"
                "shard0_manifest.jsonl",
                "1": f"{REMOTE_REPO}/phase6/data/sr5_combined_five_cell_k8_probe/shards/"
                "shard1_manifest.jsonl",
            },
            "out_dir": "durable fresh run directory ending in shard0 or shard1",
        },
        "receipt_bound_runner_fields": {
            "probe_date": "owner_execution_receipt.execution_date",
        },
        "execution_evidence_contract": {
            "command_ids": ["shard0_launch", "shard1_launch", "analysis"],
            "environment_allowlist": [
                "CUDA_VISIBLE_DEVICES",
                "PYTHONPATH",
                "TMP",
                "TMPDIR",
                "TEMP",
            ],
        },
        "authoritative_outcome": "reward_v3_terminal_gated_analyzer_only",
        "legacy_strict_success_non_authoritative": True,
        "reward_binding": {
            "reward_version": REWARD_VERSION,
            "config_sha256": CONFIG_SHA256,
            "frozen_nli_sha256": NLI_SHA256,
            "binding_id": BINDING_ID,
        },
    }


def _prerequisite_attestation_identity() -> dict[str, str]:
    return {name: digest for name, (_, digest) in sorted(PREREQUISITE_FILES.items())}


def _copy_prerequisite_evidence(evidence_dir: Path) -> None:
    destination = evidence_dir / PREREQUISITE_DIR
    destination.mkdir(parents=True)
    for name, (source, expected) in PREREQUISITE_FILES.items():
        portable_source = EVIDENCE_DIR / PREREQUISITE_DIR / name
        source_path = source if source.is_file() else portable_source
        try:
            payload = source_path.read_bytes()
        except OSError as exc:
            raise CombinedK8ProbeError(
                f"missing supplied and portable prerequisite review: {source}, {portable_source}"
            ) from exc
        if _sha(payload) != expected:
            raise CombinedK8ProbeError(f"prerequisite review digest drifted: {source_path}")
        (destination / name).write_bytes(payload)


def _validate_prerequisite_attestation(root: Path, evidence_dir: Path) -> dict[str, str]:
    """Validate portable acceptance bytes while preserving historical statuses unchanged."""

    destination = evidence_dir / PREREQUISITE_DIR
    identities: dict[str, str] = {}
    for name, (_, expected) in PREREQUISITE_FILES.items():
        path = destination / name
        try:
            payload = path.read_bytes()
        except OSError as exc:
            raise CombinedK8ProbeError(f"missing portable prerequisite review: {path}") from exc
        if _sha(payload) != expected:
            raise CombinedK8ProbeError(f"portable prerequisite review digest drifted: {name}")
        identities[name] = expected
    try:
        attestation = json.loads((destination / "attestation.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CombinedK8ProbeError("portable prerequisite attestation is invalid") from exc
    if not isinstance(attestation, dict):
        raise CombinedK8ProbeError("portable prerequisite attestation must be an object")
    expected_reviews = {
        "wave1_standards_closure.md": "wave1_standards",
        "wave1_scientific_closure.md": "wave1_scientific_governance",
        "purchase_standards_review.md": "purchase_standards",
        "purchase_scientific_review.md": "purchase_scientific_governance",
    }
    bound_reviews = attestation.get("bound_reviews")
    if not isinstance(bound_reviews, Mapping):
        raise CombinedK8ProbeError("attestation lacks bound review identities")
    for file_name, review_key in expected_reviews.items():
        review = bound_reviews.get(review_key)
        if not isinstance(review, Mapping) or review.get("sha256") != identities[file_name]:
            raise CombinedK8ProbeError(f"attestation review identity drifted: {review_key}")
        if review.get("verdict") != "ACCEPT":
            raise CombinedK8ProbeError(f"attestation review is not accepted: {review_key}")
    reward = attestation.get("reward_v3")
    if not isinstance(reward, Mapping) or (
        reward.get("reward_formula_version") != REWARD_VERSION
        or reward.get("config_sha256") != CONFIG_SHA256
        or reward.get("frozen_nli_bundle_sha256") != NLI_SHA256
    ):
        raise CombinedK8ProbeError("attestation Reward-v3 identity drifted")
    claims = attestation.get("accepted_claims")
    purchase_claim = claims.get("purchase_redesign") if isinstance(claims, Mapping) else None
    if not isinstance(purchase_claim, Mapping) or (
        purchase_claim.get("binding_id") != "sr5-purchase-fwr-redesign-v3-sr5a-20260723-r1"
        or purchase_claim.get("empirical_difficulty") != "NOT_MEASURED_NO_K8"
        or purchase_claim.get("probe_disposition")
        != "ELIGIBLE_FOR_EMPIRICAL_K8_PROBE_CANDIDATE_ONLY"
    ):
        raise CombinedK8ProbeError("attestation purchase candidate-only scope drifted")
    immutable = attestation.get("historical_immutability")
    if not isinstance(immutable, Mapping) or any(
        immutable.get(key) is not False
        for key in (
            "historical_owner_accepted_fields_rewritten",
            "historical_v1_v2_evidence_rewritten",
        )
    ):
        raise CombinedK8ProbeError("attestation attempts historical evidence relabeling")
    artifacts = attestation.get("bound_artifacts")
    if not isinstance(artifacts, Mapping):
        raise CombinedK8ProbeError("attestation lacks bound source artifacts")
    for artifact in artifacts.values():
        if not isinstance(artifact, Mapping):
            raise CombinedK8ProbeError("attestation source artifact is malformed")
        artifact_path, digest = artifact.get("path"), artifact.get("sha256")
        if (
            not isinstance(artifact_path, str)
            or not isinstance(digest, str)
            or _sha((root / artifact_path).read_bytes()) != digest
        ):
            raise CombinedK8ProbeError("attestation source artifact digest drifted")
    return identities


def _freeze(root: Path, panel: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    source_paths = (
        WAVE1_DATA / "tasks.jsonl",
        WAVE1_DATA / "generation_manifest.jsonl",
        PURCHASE_DATA / "tasks.jsonl",
        PURCHASE_DATA / "generation_manifest.jsonl",
        PURCHASE_DATA / "combined_ladder_manifest.json",
        WAVE1_V3_EVIDENCE / "manifest.json",
        WAVE1_V3_EVIDENCE / "sr5a_v3_report.json",
        WAVE1_V3_EVIDENCE / "validation_report.json",
        PURCHASE_V3_EVIDENCE / "manifest.json",
        PURCHASE_V3_EVIDENCE / "sr5a_v3_report.json",
        PURCHASE_V3_EVIDENCE / "bundle_validation_report.json",
    )
    code_paths = (
        Path("phase6/s4r2_sr5_combined_k8_probe.py"),
        Path("phase6/s4r2_sr5_combined_k8_stage0.py"),
        Path("phase6/free_rollout_eval.py"),
        Path("src/agentic_gov/reward/complete.py"),
        Path("src/agentic_gov/reward/terminal.py"),
        Path("src/agentic_gov/reward/v3_config_binding.py"),
    )
    source_pin_contract = _source_pin_transition_contract(root)
    code_hashes = [_file_identity(root, path) for path in code_paths]
    for identity in code_hashes:
        if identity["path"] == SOURCE_PIN_MODULE_PATH.as_posix():
            identity["sha256"] = source_pin_contract["pre_pin_module_sha256"]
    return {
        "schema_version": 3,
        "status": "CUDA_NOT_AUTHORIZED_PREP_ONLY",
        "probe_id": BINDING_ID,
        "source_pin_transition_contract": source_pin_contract,
        "panel_task_count": len(panel),
        "panel_sha256": _sha(b"".join(_canonical(row) for row in _public_panel(panel))),
        "runtime": _runtime_contract(),
        "remote_identity_contract": _remote_identity_contract(),
        "portable_prerequisite_attestation": _prerequisite_attestation_identity(),
        "input_hashes": [_file_identity(root, path) for path in source_paths],
        "code_hashes": code_hashes,
        "authorization_boundary": {
            "cuda_initialized": False,
            "art_or_vllm_initialized": False,
            "provider_or_adjudicator_called": False,
            "k8_or_k32_executed": False,
            "training": False,
            "final_holdout_accessed": False,
            "commit_or_push": False,
            "stage_1_execution_authorized": False,
            "accepted_execution_receipt_sha256": ACCEPTED_EXECUTION_RECEIPT_SHA256,
        },
    }


def _preflight_report(
    root: Path,
    panel: Sequence[Mapping[str, Any]],
    shards: Mapping[int, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    validations = _prerequisite_validations(root)
    return {
        "schema_version": 3,
        "status": "PREFLIGHT_VALID_CUDA_NOT_AUTHORIZED_PREP_ONLY",
        "probe_id": BINDING_ID,
        "source_pin_transition_contract": _source_pin_transition_contract(root),
        "prerequisite_validator_statuses": validations,
        "portable_prerequisite_attestation": _prerequisite_attestation_identity(),
        "panel": {
            "task_count": len(panel),
            "cell_level_counts": {f"{cell}|{level}": 8 for cell in CELLS for level in LEVELS},
            "excluded_old_purchase_l1_l2": [
                f"sr5w1_sr5w1-{number:03d}" for number in range(72, 88)
            ],
            "supplemental_task_rows_are_exact_source_rows": True,
            "purchase_empirical_difficulty": "NOT_MEASURED_NO_K8",
            "candidate_only": True,
        },
        "shards": {
            str(shard): {
                "task_count": len(rows),
                "rollout_count": len(rows) * 8,
                "cell_level_counts": {f"{cell}|{level}": 4 for cell in CELLS for level in LEVELS},
            }
            for shard, rows in sorted(shards.items())
        },
        "runtime": _runtime_contract(),
        "remote_identity_contract": _remote_identity_contract(),
        "review_evidence_hash_gate": {
            "wave1_v3_report": _file_identity(root, WAVE1_V3_EVIDENCE / "sr5a_v3_report.json"),
            "purchase_v3_report": _file_identity(
                root, PURCHASE_V3_EVIDENCE / "sr5a_v3_report.json"
            ),
            "note": "Historical owner_accepted fields are preserved; the new portable attestation is prospective and preparation-only.",
        },
        "authorization": "CUDA_NOT_AUTHORIZED_PREP_ONLY",
    }


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"".join(_canonical(row) for row in rows))


def materialize_frozen_preflight(
    *, root: Path = REPO_ROOT, data_dir: Path = DATA_DIR, evidence_dir: Path = EVIDENCE_DIR
) -> dict[str, Any]:
    """Create the one deterministic freeze; destination reuse is refused."""

    if data_dir.exists() or evidence_dir.exists():
        raise CombinedK8ProbeError(
            "refusing to overwrite or resume combined K8 preflight destinations"
        )
    panel = build_panel(root)
    shards = build_shards(panel)
    try:
        data_dir.mkdir(parents=True)
        evidence_dir.mkdir(parents=True)
        _copy_prerequisite_evidence(evidence_dir)
        (data_dir / SUPPLEMENTAL_FILE).write_bytes(b"".join(row["_source_line"] for row in panel))
        _write_jsonl(data_dir / PANEL_FILE, _public_panel(panel))
        for shard, rows in shards.items():
            _write_jsonl(data_dir / "shards" / f"shard{shard}_manifest.jsonl", _public_panel(rows))
        (data_dir / FREEZE_FILE).write_bytes(_canonical(_freeze(root, panel)))
        (evidence_dir / PREFLIGHT_FILE).write_bytes(
            _canonical(_preflight_report(root, panel, shards))
        )
        (evidence_dir / LEDGER_FILE).write_bytes(_canonical(_build_ledger(data_dir, evidence_dir)))
        return validate_frozen_preflight(root=root, data_dir=data_dir, evidence_dir=evidence_dir)
    except Exception:
        shutil.rmtree(data_dir, ignore_errors=True)
        shutil.rmtree(evidence_dir, ignore_errors=True)
        raise


def _build_ledger(data_dir: Path, evidence_dir: Path) -> dict[str, str]:
    descendants = [*data_dir.rglob("*"), *evidence_dir.rglob("*")]
    # Check before is_file(): a dangling symlink is not a regular file and would
    # otherwise disappear from the inventory without being rejected.
    if any(path.is_symlink() for path in descendants):
        raise CombinedK8ProbeError("preflight ledger refuses symlinked artifacts")
    files = sorted(
        [
            path
            for path in descendants
            if path.is_file()
            and not (path.is_relative_to(evidence_dir) and path.name == LEDGER_FILE)
        ],
        key=lambda path: path.as_posix(),
    )
    return {
        (
            f"data/{path.relative_to(data_dir).as_posix()}"
            if path.is_relative_to(data_dir)
            else f"evidence/{path.relative_to(evidence_dir).as_posix()}"
        ): _sha(path.read_bytes())
        for path in files
    }


def load_frozen_panel(*, data_dir: Path = DATA_DIR) -> list[dict[str, Any]]:
    return [row for _, row in _read_jsonl(data_dir / PANEL_FILE)]


def validate_frozen_preflight(
    *, root: Path = REPO_ROOT, data_dir: Path = DATA_DIR, evidence_dir: Path = EVIDENCE_DIR
) -> dict[str, Any]:
    """Read-only replay of every generated preflight byte and source reference."""

    panel = load_frozen_panel(data_dir=data_dir)
    _validate_panel_shape(panel)
    rebuilt = _public_panel(build_panel(root))
    if panel != rebuilt:
        raise CombinedK8ProbeError("persisted panel does not exactly rebuild from source rows")
    source_bytes = b"".join(row["_source_line"] for row in build_panel(root))
    if (data_dir / SUPPLEMENTAL_FILE).read_bytes() != source_bytes:
        raise CombinedK8ProbeError(
            "supplemental task JSONL rewrites or reorders canonical source rows"
        )
    shards = build_shards(panel)
    for shard, rows in shards.items():
        persisted = [
            row for _, row in _read_jsonl(data_dir / "shards" / f"shard{shard}_manifest.jsonl")
        ]
        if persisted != _public_panel(rows):
            raise CombinedK8ProbeError(f"persisted shard {shard} is stale or unbalanced")
    _validate_prerequisite_attestation(root, evidence_dir)
    freeze = _read_json(data_dir / FREEZE_FILE)
    if freeze != _freeze(root, build_panel(root)):
        raise CombinedK8ProbeError("freeze runtime, code, or source identity drift")
    report = _read_json(evidence_dir / PREFLIGHT_FILE)
    if report != _preflight_report(root, build_panel(root), shards):
        raise CombinedK8ProbeError("preflight report is stale")
    ledger = _read_json(evidence_dir / LEDGER_FILE)
    if ledger != _build_ledger(data_dir, evidence_dir):
        raise CombinedK8ProbeError("preflight hash ledger is incomplete or stale")
    return {
        "status": "VALID_FROZEN_COMBINED_K8_PREFLIGHT_CUDA_NOT_AUTHORIZED_PREP_ONLY",
        "task_count": len(panel),
        "shard_task_counts": {"0": 60, "1": 60},
        "rollout_count": 960,
        "panel_sha256": freeze["panel_sha256"],
    }


def _extract_structured_action(trajectory: Any) -> tuple[Any, str]:
    if not isinstance(trajectory, Mapping):
        return None, "missing_trajectory"
    turns = trajectory.get("turns")
    if not isinstance(turns, list):
        return None, "malformed_trajectory"
    assistant = next(
        (
            turn
            for turn in reversed(turns)
            if isinstance(turn, Mapping) and turn.get("role") == "assistant"
        ),
        None,
    )
    if assistant is None:
        return None, "missing_structured_action"
    action = assistant.get("action")
    if not isinstance(action, Mapping):
        return (
            None,
            "missing_structured_action" if action is None else "malformed_structured_action",
        )
    return action.get("action_type"), "structured_action_present"


def _is_hard_violation(detail: Mapping[str, Any], trajectory: Mapping[str, Any]) -> bool:
    metrics = trajectory.get("metrics")
    return bool(
        detail.get("hard_violation") is True
        or detail.get("terminated_by") == "hard_violation"
        or (isinstance(metrics, Mapping) and metrics.get("hard_violation") is True)
    )


def _index_rows(
    rows: Sequence[Mapping[str, Any]], label: str
) -> dict[tuple[str, int], Mapping[str, Any]]:
    indexed: dict[tuple[str, int], Mapping[str, Any]] = {}
    for row in rows:
        task_id, index = row.get("task_id"), row.get("rollout_index")
        if not isinstance(task_id, str) or type(index) is not int or not 0 <= index < 8:
            raise CombinedK8ProbeError(f"{label} row has malformed task_id/rollout_index")
        key = (task_id, index)
        if key in indexed:
            raise CombinedK8ProbeError(f"duplicate {label} row: {key}")
        indexed[key] = row
    return indexed


def analyze_rollouts(
    *,
    panel: Sequence[Mapping[str, Any]],
    detail_rows: Sequence[Mapping[str, Any]],
    trajectory_rows: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Independently exact-match and terminal-gate a complete synthetic/real row set."""

    _validate_panel_shape(panel)
    tasks = {
        row["task_id"]: CanonicalTask.model_validate(json.loads(row["_source_line"]))
        for row in build_panel(validate_prerequisites=False)
    }
    # For external temporary panels retain source bytes from the frozen supplemental file.
    if set(tasks) != {str(row["task_id"]) for row in panel}:
        raise CombinedK8ProbeError("analyzer only accepts the exact frozen combined panel")
    expected_keys = {(str(row["task_id"]), index) for row in panel for index in range(8)}
    detail_by_key = _index_rows(detail_rows, "detail")
    trajectory_by_key = _index_rows(trajectory_rows, "trajectory")
    if set(detail_by_key) != expected_keys or set(trajectory_by_key) != expected_keys:
        raise CombinedK8ProbeError(
            "detail/trajectory rows must each be the exact complete 120×8 panel"
        )

    panel_by_id = {str(row["task_id"]): row for row in panel}
    analyzed: list[dict[str, Any]] = []
    for key in sorted(expected_keys):
        detail, trajectory = detail_by_key[key], trajectory_by_key[key]
        task_id, rollout_index = key
        meta = panel_by_id[task_id]
        required = ("task_id", "rollout_index", "expected_terminal_action", "terminated_by")
        if any(detail.get(field) != trajectory.get(field) for field in required):
            raise CombinedK8ProbeError(f"detail/trajectory disagreement: {key}")
        if detail.get("expected_terminal_action") != meta["expected_terminal_action"]:
            raise CombinedK8ProbeError(f"detail expected terminal differs from frozen task: {key}")
        task = tasks[task_id]
        actual_state = trajectory.get("actual_final_state")
        if actual_state is None:
            raise CombinedK8ProbeError(f"trajectory lacks actual final state: {key}")
        state = compute_r_complete(task, actual_state)
        reported = detail.get("terminated_by")
        structured, structured_status = _extract_structured_action(trajectory.get("trajectory"))
        terminal = compute_r_terminal(task.metadata.expected_terminal_action, reported)
        validity = terminal.validity_reason
        normalized = terminal.actual_terminal_action
        if structured_status != "structured_action_present" or structured not in TERMINAL_ACTIONS:
            validity = "missing_or_malformed_structured_action"
            normalized = None
            terminal_score = 0.0
        elif structured != reported:
            validity = "reported_structured_disagreement"
            terminal_score = 0.0
        else:
            terminal_score = terminal.score
        hard = _is_hard_violation(detail, trajectory)
        complete = state.score * terminal_score
        if hard:
            complete = 0.0
        analyzed.append(
            {
                "task_id": task_id,
                "rollout_index": rollout_index,
                "cell": meta["cell"],
                "level": meta["level"],
                "expected_terminal_action": task.metadata.expected_terminal_action,
                "raw_reported_terminated_by": reported,
                "raw_structured_terminal_action": structured,
                "normalized_actual_terminal_action": normalized,
                "terminal_validity_reason": validity,
                "r_state": state.score,
                "r_terminal": terminal_score,
                "r_complete": complete,
                "hard_violation": hard,
                "detail_row_sha256": _sha(_canonical(detail)),
                "trajectory_row_sha256": _sha(_canonical(trajectory)),
                "candidate_only": True,
            }
        )
    success = Counter(row["task_id"] for row in analyzed if row["r_complete"] == 1.0)
    routes: dict[str, str] = {}
    for task_id in sorted(tasks):
        count = success[task_id]
        routes[task_id] = (
            "GRADIENT_ELIGIBLE_CANDIDATE_ONLY"
            if 2 <= count <= 6
            else "MONITORING_ONLY"
            if count >= 7
            else "NON_GRADIENT"
        )
    for row in analyzed:
        row["authoritative_route_status"] = routes[row["task_id"]]
    report = {
        "schema_version": 1,
        "probe_id": BINDING_ID,
        "authoritative_outcome": "R_state==1 && R_terminal==1 && R_complete==1",
        "reward_binding": _runtime_contract()["reward_binding"],
        "rollout_count": len(analyzed),
        "task_count": len(tasks),
        "route_counts": dict(sorted(Counter(routes.values()).items())),
        "task_success_counts": {task_id: success[task_id] for task_id in sorted(tasks)},
        "aggregate_by_cell_level": {
            f"{cell}|{level}": {
                "task_count": sum(row["cell"] == cell and row["level"] == level for row in panel),
                "successful_rollouts": sum(
                    row["cell"] == cell and row["level"] == level and row["r_complete"] == 1.0
                    for row in analyzed
                ),
            }
            for cell in CELLS
            for level in LEVELS
        },
        "empirical_status": "PENDING_EXECUTION_UNLESS_PERSISTED_ROWS_WERE_ANALYZED",
        "k32_note": "K32_SEPARATE_OWNER_DECISION_POSSIBLE only when an easiest L1 is 0/8; no K32 is included or executed.",
        "candidate_only": True,
        "legacy_strict_success_not_used": True,
    }
    return analyzed, report


def analyze_persisted_results(
    *, data_dir: Path, detail_path: Path, trajectory_path: Path, out_dir: Path
) -> dict[str, Any]:
    """Write deterministic analysis files for a post-CUDA run; no runtime is created."""

    panel = load_frozen_panel(data_dir=data_dir)
    details = _read_runtime_jsonl(detail_path)
    trajectories = _read_runtime_jsonl(trajectory_path)
    analyzed, report = analyze_rollouts(
        panel=panel, detail_rows=details, trajectory_rows=trajectories
    )
    out_dir.mkdir(parents=True, exist_ok=False)
    _write_jsonl(out_dir / "reward_v3_analysis.jsonl", analyzed)
    (out_dir / "reward_v3_analysis_report.json").write_bytes(_canonical(report))
    return report


def _sha_file(path: Path) -> str:
    try:
        return _sha(path.read_bytes())
    except OSError as exc:
        raise CombinedK8ProbeError(f"missing durable artifact: {path}") from exc


def _frozen_input_hashes(data_dir: Path, freeze: Mapping[str, Any]) -> dict[str, str]:
    hashes = {
        "freeze.json": _sha_file(data_dir / FREEZE_FILE),
        "panel_manifest.jsonl": _sha_file(data_dir / PANEL_FILE),
        SUPPLEMENTAL_FILE: _sha_file(data_dir / SUPPLEMENTAL_FILE),
        "shards/shard0_manifest.jsonl": _sha_file(data_dir / "shards" / "shard0_manifest.jsonl"),
        "shards/shard1_manifest.jsonl": _sha_file(data_dir / "shards" / "shard1_manifest.jsonl"),
    }
    for field in ("input_hashes", "code_hashes"):
        values = freeze.get(field)
        if not isinstance(values, list):
            raise CombinedK8ProbeError(f"freeze lacks {field}")
        for item in values:
            if not isinstance(item, Mapping):
                raise CombinedK8ProbeError(f"freeze {field} entry is malformed")
            path, digest = item.get("path"), item.get("sha256")
            if not isinstance(path, str) or not isinstance(digest, str):
                raise CombinedK8ProbeError(f"freeze {field} identity is malformed")
            hashes[path] = digest
    return dict(sorted(hashes.items()))


def _require_exact_keys(value: Mapping[str, Any], keys: set[str], label: str) -> None:
    if set(value) != keys:
        raise CombinedK8ProbeError(f"{label} has missing or unexpected fields")


def create_source_pin_transition_artifact(
    *,
    data_dir: Path,
    baseline_stage0_manifest_path: Path,
    baseline_stage0_ledger_path: Path,
    owner_receipt_path: Path,
    output_path: Path,
    root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Write the only permitted pre-pin → post-pin source delta after a receipt exists."""

    if output_path.exists() or output_path.is_symlink():
        raise CombinedK8ProbeError("refusing to overwrite source-pin transition artifact")
    freeze = _read_json(data_dir / FREEZE_FILE)
    contract = freeze.get("source_pin_transition_contract")
    if not isinstance(contract, Mapping) or dict(contract) != _source_pin_transition_contract(root):
        raise CombinedK8ProbeError("frozen source-pin transition contract drifted")
    source_bytes = (root / SOURCE_PIN_MODULE_PATH).read_bytes()
    receipt = _read_json(owner_receipt_path)
    receipt_bytes = owner_receipt_path.read_bytes()
    try:
        receipt_text = receipt_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise CombinedK8ProbeError("owner receipt is not UTF-8") from exc
    # _read_json above proves canonical receipt bytes; retaining them makes the
    # transition bind the actual reviewed receipt rather than a hash claim alone.
    if not receipt or _sha(source_bytes) != contract.get("pre_pin_module_sha256"):
        raise CombinedK8ProbeError("transition creation requires exact frozen pre-pin source")
    _read_json(baseline_stage0_manifest_path)
    _read_json(baseline_stage0_ledger_path)
    receipt_sha256 = _sha(receipt_bytes)
    transition = {
        "schema_version": 1,
        "contract_version": SOURCE_PIN_TRANSITION_CONTRACT_VERSION,
        "probe_id": BINDING_ID,
        "probe_module_path": SOURCE_PIN_MODULE_PATH.as_posix(),
        "pre_pin_module_sha256": _sha(source_bytes),
        "pre_pin_assignment": _PRE_PIN_ASSIGNMENT.decode("ascii"),
        "post_pin_assignment": _post_pin_assignment(receipt_sha256).decode("ascii"),
        "owner_execution_receipt_sha256": receipt_sha256,
        "owner_execution_receipt_utf8": receipt_text,
        "baseline_stage0_manifest_sha256": _sha_file(baseline_stage0_manifest_path),
        "baseline_stage0_root_ledger_sha256": _sha_file(baseline_stage0_ledger_path),
        "post_pin_module_sha256": _sha(_reconstruct_post_pin_source(source_bytes, receipt_sha256)),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(_canonical(transition))
    return transition


def validate_source_pin_transition(
    *,
    data_dir: Path,
    transition_path: Path,
    owner_receipt_path: Path,
    root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Verify the pinned source by exact byte reconstruction, never runtime state."""

    freeze = _read_json(data_dir / FREEZE_FILE)
    contract = freeze.get("source_pin_transition_contract")
    if not isinstance(contract, Mapping):
        raise CombinedK8ProbeError("freeze lacks source-pin transition contract")
    expected_contract = {
        "version": SOURCE_PIN_TRANSITION_CONTRACT_VERSION,
        "probe_module_path": SOURCE_PIN_MODULE_PATH.as_posix(),
        "pre_pin_module_sha256": contract.get("pre_pin_module_sha256"),
        "pre_pin_assignment": _PRE_PIN_ASSIGNMENT.decode("ascii"),
        "post_pin_assignment_format": (
            _POST_PIN_ASSIGNMENT_PREFIX + b"{receipt_sha256}" + _POST_PIN_ASSIGNMENT_SUFFIX
        ).decode("ascii"),
        "receipt_sha256_shape": "lowercase-64-hex",
        "baseline_stage0_manifest_file": BASELINE_STAGE0_MANIFEST_FILE,
        "baseline_stage0_root_ledger_file": BASELINE_STAGE0_LEDGER_FILE,
    }
    if dict(contract) != expected_contract or not _is_sha256(contract.get("pre_pin_module_sha256")):
        raise CombinedK8ProbeError("freeze source-pin transition contract is malformed")
    transition = _read_json(transition_path)
    _require_exact_keys(
        transition,
        {
            "schema_version",
            "contract_version",
            "probe_id",
            "probe_module_path",
            "pre_pin_module_sha256",
            "pre_pin_assignment",
            "post_pin_assignment",
            "owner_execution_receipt_sha256",
            "owner_execution_receipt_utf8",
            "baseline_stage0_manifest_sha256",
            "baseline_stage0_root_ledger_sha256",
            "post_pin_module_sha256",
        },
        "source-pin transition artifact",
    )
    if (
        transition.get("schema_version") != 1
        or transition.get("contract_version") != SOURCE_PIN_TRANSITION_CONTRACT_VERSION
        or transition.get("probe_id") != BINDING_ID
        or transition.get("probe_module_path") != SOURCE_PIN_MODULE_PATH.as_posix()
        or transition.get("pre_pin_module_sha256") != contract.get("pre_pin_module_sha256")
        or transition.get("pre_pin_assignment") != _PRE_PIN_ASSIGNMENT.decode("ascii")
    ):
        raise CombinedK8ProbeError("source-pin transition does not bind frozen pre-pin source")
    receipt_bytes = owner_receipt_path.read_bytes()
    receipt_sha256 = _sha(receipt_bytes)
    try:
        receipt_text = receipt_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise CombinedK8ProbeError("owner receipt is not UTF-8") from exc
    _read_json(owner_receipt_path)
    if (
        transition.get("owner_execution_receipt_sha256") != receipt_sha256
        or transition.get("owner_execution_receipt_utf8") != receipt_text
        or transition.get("post_pin_assignment")
        != _post_pin_assignment(receipt_sha256).decode("ascii")
    ):
        raise CombinedK8ProbeError("source-pin transition does not bind exact owner receipt bytes")
    if not all(
        _is_sha256(transition.get(field))
        for field in (
            "baseline_stage0_manifest_sha256",
            "baseline_stage0_root_ledger_sha256",
            "post_pin_module_sha256",
        )
    ):
        raise CombinedK8ProbeError("source-pin transition has malformed digest")
    source_path = root / SOURCE_PIN_MODULE_PATH
    if source_path.is_symlink():
        raise CombinedK8ProbeError("source-pin module symlink is forbidden")
    post_pin_source = source_path.read_bytes()
    post_assignment = _post_pin_assignment(receipt_sha256)
    if post_pin_source.count(post_assignment) != 1 or _PRE_PIN_ASSIGNMENT in post_pin_source:
        raise CombinedK8ProbeError(
            "post-pin source does not contain exactly the permitted assignment"
        )
    reconstructed_pre_pin_source = post_pin_source.replace(post_assignment, _PRE_PIN_ASSIGNMENT)
    if (
        _sha(reconstructed_pre_pin_source) != transition.get("pre_pin_module_sha256")
        or _sha(post_pin_source) != transition.get("post_pin_module_sha256")
        or _reconstruct_post_pin_source(reconstructed_pre_pin_source, receipt_sha256)
        != post_pin_source
    ):
        raise CombinedK8ProbeError(
            "post-pin source differs from frozen pre-pin bytes beyond receipt pin"
        )
    return transition


def _validate_baseline_stage0_identity(
    *,
    data_dir: Path,
    freeze: Mapping[str, Any],
    transition: Mapping[str, Any],
    manifest_path: Path,
    ledger_path: Path,
    baseline_dir: Path | None = None,
) -> dict[str, Any]:
    """Bind copied baseline bytes to their root ledger and frozen pre-pin identity."""

    if baseline_dir is not None:
        if (
            manifest_path != baseline_dir / "remote_identity_manifest.json"
            or ledger_path != baseline_dir / LEDGER_FILE
        ):
            raise CombinedK8ProbeError("baseline Stage0 paths do not name the copied bundle")
        try:
            validate_stage0_bundle(baseline_dir)
        except Exception as exc:
            raise CombinedK8ProbeError("copied baseline Stage0 bundle does not replay") from exc
    manifest = _read_json(manifest_path)
    ledger = _read_json(ledger_path)
    if (
        _sha_file(manifest_path) != transition.get("baseline_stage0_manifest_sha256")
        or _sha_file(ledger_path) != transition.get("baseline_stage0_root_ledger_sha256")
        or ledger.get("remote_identity_manifest.json") != _sha_file(manifest_path)
    ):
        raise CombinedK8ProbeError("baseline Stage0 manifest or root ledger is stale")
    if not ledger or not all(
        isinstance(path, str) and _is_sha256(digest) for path, digest in ledger.items()
    ):
        raise CombinedK8ProbeError("baseline Stage0 root ledger is malformed")
    contract = freeze.get("remote_identity_contract")
    if not isinstance(contract, Mapping):
        raise CombinedK8ProbeError("freeze remote identity contract is malformed")
    required = {
        "algorithm",
        "probe_id",
        "remote_host",
        "remote_account",
        "sync_lineage",
        "sync_tree_sha256",
        "stage",
        "frozen_input_hashes",
        "identities",
        "stream1_file_sha256",
    }
    if not required <= set(manifest):
        raise CombinedK8ProbeError("baseline Stage0 manifest is incomplete")
    if (
        manifest.get("algorithm") != contract.get("algorithm")
        or manifest.get("probe_id") != BINDING_ID
        or manifest.get("stage") != contract.get("stage")
        or manifest.get("frozen_input_hashes") != _frozen_input_hashes(data_dir, freeze)
        or manifest.get("stream1_file_sha256") != contract.get("stream1_file_sha256")
        or not _nonempty_string(manifest.get("remote_host"), "baseline remote_host")
        or not _nonempty_string(manifest.get("remote_account"), "baseline remote_account")
        or not _nonempty_string(manifest.get("sync_lineage"), "baseline sync_lineage")
        or not _is_sha256(manifest.get("sync_tree_sha256"))
    ):
        raise CombinedK8ProbeError("baseline Stage0 identity differs from frozen contract")
    identities, paths = manifest.get("identities"), contract.get("remote_paths")
    if (
        not isinstance(identities, Mapping)
        or not isinstance(paths, Mapping)
        or set(identities) != set(paths)
    ):
        raise CombinedK8ProbeError("baseline Stage0 identity path set differs from freeze")
    for name, path in paths.items():
        record = identities.get(name)
        if (
            not isinstance(record, Mapping)
            or set(record) != {"path", "tree_sha256", "file_count"}
            or record.get("path") != path
            or not _is_sha256(record.get("tree_sha256"))
            or type(record.get("file_count")) is not int
            or record["file_count"] < 1
        ):
            raise CombinedK8ProbeError(f"baseline Stage0 identity is malformed: {name}")
    for name, source_path in REMOTE_FILE_IDENTITY_SOURCES.items():
        source_hash = manifest["frozen_input_hashes"].get(source_path.as_posix())
        record = identities.get(name)
        remote_path = paths.get(name)
        if (
            not isinstance(source_hash, str)
            or not isinstance(record, Mapping)
            or not isinstance(remote_path, str)
            or record.get("path") != remote_path
            or record.get("file_count") != 1
            or record.get("tree_sha256") != _single_file_tree_sha256(remote_path, source_hash)
        ):
            raise CombinedK8ProbeError(f"baseline Stage0 file-root tree is malformed: {name}")
    if manifest["frozen_input_hashes"].get(SOURCE_PIN_MODULE_PATH.as_posix()) != transition.get(
        "pre_pin_module_sha256"
    ):
        raise CombinedK8ProbeError(
            "baseline Stage0 combined-probe source is not the transition pre-pin source"
        )
    return manifest


def _validate_post_pin_remote_identity_manifest(
    *,
    data_dir: Path,
    run_dir: Path,
    freeze: Mapping[str, Any],
    receipt: Mapping[str, Any],
    transition: Mapping[str, Any],
    baseline: Mapping[str, Any],
) -> None:
    manifest_path = run_dir / POST_PIN_REMOTE_IDENTITY_FILE
    manifest = _read_json(manifest_path)
    contract = freeze.get("remote_identity_contract")
    if not isinstance(contract, Mapping):
        raise CombinedK8ProbeError("freeze remote identity contract is malformed")
    _require_exact_keys(
        manifest,
        {
            "schema_version",
            "contract_version",
            "probe_id",
            "stage",
            "algorithm",
            "baseline_stage0_manifest_sha256",
            "baseline_stage0_root_ledger_sha256",
            "source_pin_transition_sha256",
            "source_pin_transition_contract_version",
            "remote_host",
            "remote_account",
            "post_pin_sync_lineage",
            "post_pin_sync_tree_sha256",
            "frozen_input_hashes",
            "identities",
            "stream1_file_sha256",
        },
        "post-pin remote identity manifest",
    )
    if (
        manifest.get("schema_version") != 1
        or manifest.get("contract_version") != POST_PIN_REMOTE_IDENTITY_CONTRACT_VERSION
        or manifest.get("probe_id") != BINDING_ID
        or manifest.get("stage") != "POST_PIN_CPU_DISK_REMOTE_IDENTITY_ONLY"
        or manifest.get("algorithm") != contract.get("algorithm")
        or manifest.get("baseline_stage0_manifest_sha256")
        != transition.get("baseline_stage0_manifest_sha256")
        or manifest.get("baseline_stage0_root_ledger_sha256")
        != transition.get("baseline_stage0_root_ledger_sha256")
        or manifest.get("source_pin_transition_sha256")
        != _sha_file(run_dir / SOURCE_PIN_TRANSITION_FILE)
        or manifest.get("source_pin_transition_contract_version")
        != SOURCE_PIN_TRANSITION_CONTRACT_VERSION
        or manifest.get("remote_host") != baseline.get("remote_host")
        or manifest.get("remote_account") != baseline.get("remote_account")
        or manifest.get("frozen_input_hashes") != _frozen_input_hashes(data_dir, freeze)
        or manifest.get("stream1_file_sha256") != contract.get("stream1_file_sha256")
        or not _nonempty_string(manifest.get("post_pin_sync_lineage"), "post-pin sync lineage")
        or not _is_sha256(manifest.get("post_pin_sync_tree_sha256"))
    ):
        raise CombinedK8ProbeError("post-pin remote identity manifest disagrees with predecessor")
    if manifest["post_pin_sync_lineage"] == baseline.get("sync_lineage") or manifest[
        "post_pin_sync_tree_sha256"
    ] == baseline.get("sync_tree_sha256"):
        raise CombinedK8ProbeError("post-pin remote identity does not record fresh sync lineage")
    identities, paths, baseline_identities = (
        manifest.get("identities"),
        contract.get("remote_paths"),
        baseline.get("identities"),
    )
    if (
        not isinstance(identities, Mapping)
        or not isinstance(paths, Mapping)
        or not isinstance(baseline_identities, Mapping)
        or set(identities) != set(paths)
    ):
        raise CombinedK8ProbeError("post-pin remote identity path set differs from baseline")
    for name, path in paths.items():
        record = identities.get(name)
        if name == "combined_probe_code":
            if (
                not isinstance(record, Mapping)
                or set(record) != {"path", "tree_sha256", "file_count", "post_pin_module_sha256"}
                or record.get("path") != path
                or type(record.get("file_count")) is not int
                or record["file_count"] != 1
                or not _is_sha256(record.get("tree_sha256"))
                or record.get("post_pin_module_sha256") != transition.get("post_pin_module_sha256")
                or record.get("tree_sha256")
                != _single_file_tree_sha256(path, str(transition.get("post_pin_module_sha256")))
            ):
                raise CombinedK8ProbeError(
                    "post-pin combined-probe identity differs from transition"
                )
        elif record != baseline_identities.get(name):
            raise CombinedK8ProbeError(f"post-pin non-module identity drifted: {name}")


def _required_result_paths() -> set[str]:
    root = {
        "free_rollout_detail.jsonl",
        "free_rollout_trajectories.jsonl",
        "run_metadata.json",
        "owner_execution_receipt.json",
        SOURCE_PIN_TRANSITION_FILE,
        *(f"{BASELINE_STAGE0_DIR}/{relative}" for relative in PORTABLE_FILES),
        POST_PIN_REMOTE_IDENTITY_FILE,
        "commands.json",
        "gpu_lease.json",
        "gpu_idle.json",
        "reward_v3_analysis.jsonl",
        "reward_v3_analysis_report.json",
        LEDGER_FILE,
    }
    preflight = {
        "local_preflight_validation.json",
        "frozen_input_hashes.json",
        "gpu_inventory_before.json",
        "processes_before.json",
        "secret_scan.json",
        "temp_root.json",
    }
    postflight = {
        "gpu_inventory_after.json",
        "processes_after.json",
        "secret_scan.json",
        "temp_cleanup.json",
    }
    shard = {
        "free_rollout_detail.jsonl",
        "free_rollout_trajectories.jsonl",
        "free_rollout_report.json",
        "simulator_leak_report.json",
        "launcher.log",
    }
    return (
        root
        | {f"preflight/{name}" for name in preflight}
        | {f"postflight/{name}" for name in postflight}
        | {f"shard{number}/{name}" for number in (0, 1) for name in shard}
    )


def _durable_files(run_dir: Path) -> dict[str, Path]:
    files: dict[str, Path] = {}
    for path in run_dir.rglob("*"):
        if path.is_symlink():
            raise CombinedK8ProbeError(f"symlinked result artifact is forbidden: {path}")
        if path.is_file():
            files[path.relative_to(run_dir).as_posix()] = path
    return dict(sorted(files.items()))


def _recursive_ledger(run_dir: Path) -> dict[str, str]:
    return {
        relative: _sha_file(path)
        for relative, path in _durable_files(run_dir).items()
        if relative != LEDGER_FILE
    }


def _require_canonical_runtime_json(run_dir: Path, relative: str) -> dict[str, Any]:
    path = run_dir / relative
    return _read_json(path)


def _nonempty_string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CombinedK8ProbeError(f"{label} must be a non-empty string")
    return value


def _validate_execution_receipt(
    *,
    data_dir: Path,
    run_dir: Path,
    freeze: Mapping[str, Any],
    transition: Mapping[str, Any],
    baseline: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate the canonical receipt without inventing a post-pin self-reference."""

    receipt = _read_json(run_dir / "owner_execution_receipt.json")
    _require_exact_keys(
        receipt,
        {
            "schema_version",
            "probe_id",
            "authorization_scope",
            "remote_host",
            "remote_account",
            "pre_pin_sync_lineage",
            "pre_pin_sync_tree_sha256",
            "execution_date",
            "baseline_stage0_manifest_sha256",
            "baseline_stage0_root_ledger_sha256",
            "frozen_input_hashes",
            "runtime",
            "source_pin_transition_contract_version",
        },
        "owner execution receipt",
    )
    if (
        receipt.get("schema_version") != 2
        or receipt.get("probe_id") != BINDING_ID
        or receipt.get("authorization_scope") != "STAGE_1_K8_ROLLOUT_ONLY"
        or receipt.get("remote_host") != baseline.get("remote_host")
        or receipt.get("remote_account") != baseline.get("remote_account")
        or receipt.get("pre_pin_sync_lineage") != baseline.get("sync_lineage")
        or receipt.get("pre_pin_sync_tree_sha256") != baseline.get("sync_tree_sha256")
        or receipt.get("baseline_stage0_manifest_sha256")
        != transition.get("baseline_stage0_manifest_sha256")
        or receipt.get("baseline_stage0_root_ledger_sha256")
        != transition.get("baseline_stage0_root_ledger_sha256")
        or receipt.get("frozen_input_hashes") != _frozen_input_hashes(data_dir, freeze)
        or receipt.get("runtime") != freeze.get("runtime")
        or receipt.get("source_pin_transition_contract_version")
        != SOURCE_PIN_TRANSITION_CONTRACT_VERSION
    ):
        raise CombinedK8ProbeError("owner execution receipt differs from reviewed pre-pin Stage0")
    for field in ("remote_host", "remote_account", "pre_pin_sync_lineage", "execution_date"):
        _nonempty_string(receipt.get(field), f"owner execution receipt {field}")
    if not _is_sha256(receipt.get("pre_pin_sync_tree_sha256")):
        raise CombinedK8ProbeError("owner execution receipt pre-pin sync tree is malformed")
    return receipt


def _validate_runner_config(
    *,
    config: Mapping[str, Any],
    shard: int,
    shard_dir: Path,
    receipt: Mapping[str, Any],
    freeze: Mapping[str, Any],
) -> None:
    runtime = freeze.get("runtime")
    if not isinstance(runtime, Mapping):
        raise CombinedK8ProbeError("freeze runtime is malformed")
    expected = runtime.get("runner_native_config")
    shard_fields = runtime.get("shard_specific_runner_fields")
    receipt_fields = runtime.get("receipt_bound_runner_fields")
    if (
        not isinstance(expected, Mapping)
        or not isinstance(shard_fields, Mapping)
        or not isinstance(receipt_fields, Mapping)
    ):
        raise CombinedK8ProbeError("freeze runner contract is malformed")
    allowed = (
        set(expected)
        | set(shard_fields)
        | set(receipt_fields)
        | {
            "batch_queue_stats",
            "merged_corpus_task_count",
        }
    )
    if set(config) != allowed:
        raise CombinedK8ProbeError("runner-native config has missing or unexpected fields")
    if any(config.get(key) != value for key, value in expected.items()):
        raise CombinedK8ProbeError(f"shard {shard} runner-native runtime differs from freeze")
    split = shard_fields.get("split_manifest")
    if not isinstance(split, Mapping) or config.get("split_manifest") != split.get(str(shard)):
        raise CombinedK8ProbeError(f"shard {shard} manifest differs from freeze")
    out_dir = config.get("out_dir")
    if not isinstance(out_dir, str) or not out_dir.rstrip("/").endswith(f"/shard{shard}"):
        raise CombinedK8ProbeError(f"shard {shard} out_dir is not shard-specific")
    if config.get("probe_date") != receipt.get("execution_date"):
        raise CombinedK8ProbeError(f"shard {shard} probe date does not bind owner receipt")
    if (
        not isinstance(config.get("batch_queue_stats"), Mapping)
        or not isinstance(config.get("merged_corpus_task_count"), int)
        or config["merged_corpus_task_count"] < 120
    ):
        raise CombinedK8ProbeError(f"shard {shard} runner evidence summary is malformed")
    if shard_dir.name != f"shard{shard}":
        raise CombinedK8ProbeError("internal shard directory mismatch")


def _validate_shard_provenance(
    data_dir: Path,
    run_dir: Path,
    merged_details: Sequence[Mapping[str, Any]],
    merged_trajectories: Sequence[Mapping[str, Any]],
    *,
    receipt: Mapping[str, Any],
    freeze: Mapping[str, Any],
) -> None:
    """Require runner-native exact per-shard provenance, not caller metadata."""

    metadata = _read_json(run_dir / "run_metadata.json")
    frozen_hashes = {
        str(shard): _sha_file(data_dir / "shards" / f"shard{shard}_manifest.jsonl")
        for shard in (0, 1)
    }
    if metadata.get("shard_manifest_sha256") != frozen_hashes:
        raise CombinedK8ProbeError("run metadata does not bind exact frozen shard manifests")
    all_detail: list[Mapping[str, Any]] = []
    all_trajectory: list[Mapping[str, Any]] = []
    for shard in (0, 1):
        shard_dir = run_dir / f"shard{shard}"
        required = {
            "free_rollout_detail.jsonl",
            "free_rollout_trajectories.jsonl",
            "free_rollout_report.json",
            "simulator_leak_report.json",
            "launcher.log",
        }
        names = (
            {path.name for path in shard_dir.iterdir() if path.is_file()}
            if shard_dir.is_dir()
            else set()
        )
        if not required <= names:
            raise CombinedK8ProbeError(f"shard {shard} provenance files are missing")
        detail = _read_runtime_jsonl(shard_dir / "free_rollout_detail.jsonl")
        trajectory = _read_runtime_jsonl(shard_dir / "free_rollout_trajectories.jsonl")
        expected_task_ids = {
            row["task_id"]
            for _, row in _read_jsonl(data_dir / "shards" / f"shard{shard}_manifest.jsonl")
        }
        expected_keys = {(task_id, index) for task_id in expected_task_ids for index in range(8)}
        if (
            set(_index_rows(detail, f"shard{shard} detail")) != expected_keys
            or set(_index_rows(trajectory, f"shard{shard} trajectory")) != expected_keys
        ):
            raise CombinedK8ProbeError(
                f"shard {shard} task/index provenance differs from frozen manifest"
            )
        report = _read_runtime_json(shard_dir / "free_rollout_report.json")
        config = report.get("run_config")
        if not isinstance(config, Mapping):
            raise CombinedK8ProbeError(f"shard {shard} lacks runner-native config")
        _validate_runner_config(
            config=config, shard=shard, shard_dir=shard_dir, receipt=receipt, freeze=freeze
        )
        all_detail.extend(detail)
        all_trajectory.extend(trajectory)
    if _index_rows(all_detail, "merged shard detail") != _index_rows(
        merged_details, "merged detail"
    ) or _index_rows(all_trajectory, "merged shard trajectory") != _index_rows(
        merged_trajectories, "merged trajectory"
    ):
        raise CombinedK8ProbeError("merged rows are not the exact disjoint union of shard outputs")


def _validate_operational_evidence(run_dir: Path, receipt: Mapping[str, Any]) -> None:
    receipt_hash = _sha_file(run_dir / "owner_execution_receipt.json")
    preflight = _require_canonical_runtime_json(
        run_dir, "preflight/local_preflight_validation.json"
    )
    if (
        preflight.get("status")
        != "VALID_FROZEN_COMBINED_K8_PREFLIGHT_CUDA_NOT_AUTHORIZED_PREP_ONLY"
    ):
        raise CombinedK8ProbeError("local pre-lease preflight did not pass")
    for relative in ("preflight/secret_scan.json", "postflight/secret_scan.json"):
        scan = _require_canonical_runtime_json(run_dir, relative)
        if (
            scan.get("status") != "CLEAN"
            or scan.get("findings") != 0
            or scan.get("receipt_sha256") != receipt_hash
        ):
            raise CombinedK8ProbeError(f"secret scan evidence is insufficient: {relative}")
    temp_root = _require_canonical_runtime_json(run_dir, "preflight/temp_root.json")
    cleanup = _require_canonical_runtime_json(run_dir, "postflight/temp_cleanup.json")
    if (
        not _nonempty_string(temp_root.get("owner"), "temp-root owner")
        or temp_root.get("ipc_path_budget_ok") is not True
    ):
        raise CombinedK8ProbeError("temp-root ownership/IPC evidence is insufficient")
    if (
        cleanup.get("residual_paths") != []
        or cleanup.get("status") != "CLEANED"
        or cleanup.get("receipt_sha256") != receipt_hash
    ):
        raise CombinedK8ProbeError("temp-root cleanup evidence is insufficient")
    before = _require_canonical_runtime_json(run_dir, "preflight/gpu_inventory_before.json")
    after = _require_canonical_runtime_json(run_dir, "postflight/gpu_inventory_after.json")
    processes_before = _require_canonical_runtime_json(run_dir, "preflight/processes_before.json")
    processes_after = _require_canonical_runtime_json(run_dir, "postflight/processes_after.json")
    if before.get("receipt_sha256") != receipt_hash or after.get("receipt_sha256") != receipt_hash:
        raise CombinedK8ProbeError("GPU inventory does not bind receipt")
    if (
        processes_before.get("residual_execution_processes") != []
        or processes_after.get("residual_execution_processes") != []
    ):
        raise CombinedK8ProbeError("process-idle evidence is insufficient")
    lease = _read_json(run_dir / "gpu_lease.json")
    idle = _read_json(run_dir / "gpu_idle.json")
    if (
        lease.get("gpus") != [0, 1]
        or lease.get("status") != "released"
        or not _nonempty_string(lease.get("acquired_at"), "lease acquired_at")
        or not _nonempty_string(lease.get("released_at"), "lease released_at")
        or lease.get("receipt_sha256") != receipt_hash
        or idle.get("gpus_idle") is not True
        or idle.get("residual_execution_processes") not in ([], None)
        or idle.get("receipt_sha256") != receipt_hash
    ):
        raise CombinedK8ProbeError("lease release / GPU idle evidence is insufficient")
    commands = _read_json(run_dir / "commands.json").get("commands")
    if not isinstance(commands, list):
        raise CombinedK8ProbeError("command evidence is malformed")
    runtime = receipt.get("runtime")
    contract = runtime.get("execution_evidence_contract") if isinstance(runtime, Mapping) else None
    if not isinstance(contract, Mapping):
        raise CombinedK8ProbeError("receipt lacks execution evidence contract")
    expected_ids = contract.get("command_ids")
    allowed_environment = contract.get("environment_allowlist")
    if not isinstance(expected_ids, list) or not isinstance(allowed_environment, list):
        raise CombinedK8ProbeError("execution evidence contract is malformed")
    by_id = {record.get("id"): record for record in commands if isinstance(record, Mapping)}
    if set(by_id) != set(expected_ids):
        raise CombinedK8ProbeError("command evidence lacks required command IDs")
    for command_id, record in by_id.items():
        if not isinstance(command_id, str):
            raise CombinedK8ProbeError("command evidence ID is malformed")
        environment = record.get("environment_allowlist")
        output_hashes = record.get("output_sha256")
        if (
            record.get("exit_code") != 0
            or not isinstance(record.get("argv"), list)
            or not all(isinstance(arg, str) and arg for arg in record["argv"])
            or not isinstance(environment, Mapping)
            or not set(environment) <= set(allowed_environment)
            or not all(isinstance(value, str) and value for value in environment.values())
            or not isinstance(output_hashes, Mapping)
            or not output_hashes
            or record.get("receipt_sha256") != receipt_hash
        ):
            raise CombinedK8ProbeError(f"command evidence is insufficient: {command_id}")
        if (
            command_id.startswith("shard")
            and environment.get("CUDA_VISIBLE_DEVICES") != command_id[5]
        ):
            raise CombinedK8ProbeError(f"command GPU binding differs: {command_id}")
        for relative, digest in output_hashes.items():
            if (
                not isinstance(relative, str)
                or not isinstance(digest, str)
                or _sha_file(run_dir / relative) != digest
            ):
                raise CombinedK8ProbeError(
                    f"command evidence output hash differs: {command_id}:{relative}"
                )


def validate_persisted_probe_results(*, data_dir: Path, run_dir: Path) -> dict[str, Any]:
    """Fail closed on incomplete evidence; success proves local replay consistency only."""

    files = _durable_files(run_dir)
    required = _required_result_paths()
    if not required <= set(files):
        missing = sorted(required - set(files))
        raise CombinedK8ProbeError(f"result bundle is missing required persisted files: {missing}")
    unexpected = sorted(set(files) - required)
    if unexpected:
        raise CombinedK8ProbeError(f"result bundle has unexpected durable artifacts: {unexpected}")
    freeze = _read_json(data_dir / FREEZE_FILE)
    transition = validate_source_pin_transition(
        data_dir=data_dir,
        transition_path=run_dir / SOURCE_PIN_TRANSITION_FILE,
        owner_receipt_path=run_dir / "owner_execution_receipt.json",
    )
    baseline = _validate_baseline_stage0_identity(
        data_dir=data_dir,
        freeze=freeze,
        transition=transition,
        manifest_path=run_dir / BASELINE_STAGE0_DIR / "remote_identity_manifest.json",
        ledger_path=run_dir / BASELINE_STAGE0_DIR / LEDGER_FILE,
        baseline_dir=run_dir / BASELINE_STAGE0_DIR,
    )
    receipt = _validate_execution_receipt(
        data_dir=data_dir,
        run_dir=run_dir,
        freeze=freeze,
        transition=transition,
        baseline=baseline,
    )
    _validate_post_pin_remote_identity_manifest(
        data_dir=data_dir,
        run_dir=run_dir,
        freeze=freeze,
        receipt=receipt,
        transition=transition,
        baseline=baseline,
    )
    metadata = _read_json(run_dir / "run_metadata.json")
    if metadata.get("runtime") != freeze.get("runtime") or metadata.get(
        "panel_sha256"
    ) != freeze.get("panel_sha256"):
        raise CombinedK8ProbeError("redundant run metadata differs from freeze")
    if metadata.get("legacy_strict_success_authoritative") is not False:
        raise CombinedK8ProbeError("legacy strict-success cannot be authoritative routing evidence")
    if _read_json(run_dir / "preflight/frozen_input_hashes.json") != _frozen_input_hashes(
        data_dir, freeze
    ):
        raise CombinedK8ProbeError("local preflight input hashes differ from freeze")
    details = _read_runtime_jsonl(run_dir / "free_rollout_detail.jsonl")
    trajectories = _read_runtime_jsonl(run_dir / "free_rollout_trajectories.jsonl")
    for row in details:
        if (
            row.get("failure_class") in {"missing_task", "rollout_exception", "context_overflow"}
            or row.get("exception")
            or row.get("exception_type")
        ):
            raise CombinedK8ProbeError("execution failure row cannot be validated")
    _validate_shard_provenance(
        data_dir, run_dir, details, trajectories, receipt=receipt, freeze=freeze
    )
    analyzed, report = analyze_rollouts(
        panel=load_frozen_panel(data_dir=data_dir),
        detail_rows=details,
        trajectory_rows=trajectories,
    )
    if [row for _, row in _read_jsonl(run_dir / "reward_v3_analysis.jsonl")] != analyzed:
        raise CombinedK8ProbeError("persisted analyzer rows do not exactly replay")
    if _read_json(run_dir / "reward_v3_analysis_report.json") != report:
        raise CombinedK8ProbeError("persisted analyzer report does not exactly replay")
    if any(
        row["authoritative_route_status"]
        not in {"GRADIENT_ELIGIBLE_CANDIDATE_ONLY", "MONITORING_ONLY", "NON_GRADIENT"}
        or not row["candidate_only"]
        for row in analyzed
    ):
        raise CombinedK8ProbeError(
            "automatic admission or non-candidate routing status is forbidden"
        )
    _validate_operational_evidence(run_dir, receipt)
    hashes = _read_json(run_dir / LEDGER_FILE)
    if hashes != _recursive_ledger(run_dir):
        raise CombinedK8ProbeError("recursive result hash ledger is incomplete or stale")
    return {
        "status": "VALID_REPLAY_CONSISTENT_PERSISTED_COMBINED_K8_RESULT_CANDIDATE_ONLY",
        "rollout_count": 960,
        "route_counts": report["route_counts"],
        "remote_execution_independently_proven": False,
    }


def _cli() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--materialize", action="store_true")
    group.add_argument("--validate-preflight", action="store_true")
    group.add_argument("--analyze", action="store_true")
    group.add_argument("--validate-results", action="store_true")
    group.add_argument("--create-source-pin-transition", action="store_true")
    group.add_argument("--validate-source-pin-transition", action="store_true")
    group.add_argument("--validate-post-pin-remote-identity", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--evidence-dir", type=Path, default=EVIDENCE_DIR)
    parser.add_argument("--detail", type=Path)
    parser.add_argument("--trajectories", type=Path)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--transition-path", type=Path)
    parser.add_argument("--receipt-path", type=Path)
    parser.add_argument("--baseline-stage0-manifest-path", type=Path)
    parser.add_argument("--baseline-stage0-ledger-path", type=Path)
    parser.add_argument("--source-root", type=Path, default=REPO_ROOT)
    args = parser.parse_args()
    if args.materialize:
        result = materialize_frozen_preflight(
            data_dir=args.data_dir, evidence_dir=args.evidence_dir
        )
    elif args.validate_preflight:
        result = validate_frozen_preflight(data_dir=args.data_dir, evidence_dir=args.evidence_dir)
    elif args.analyze:
        if not args.detail or not args.trajectories or not args.out_dir:
            parser.error("--analyze requires --detail --trajectories --out-dir")
        result = analyze_persisted_results(
            data_dir=args.data_dir,
            detail_path=args.detail,
            trajectory_path=args.trajectories,
            out_dir=args.out_dir,
        )
    elif args.create_source_pin_transition:
        required = (
            args.baseline_stage0_manifest_path,
            args.baseline_stage0_ledger_path,
            args.receipt_path,
            args.transition_path,
        )
        if not all(required):
            parser.error(
                "--create-source-pin-transition requires --baseline-stage0-manifest-path, "
                "--baseline-stage0-ledger-path, --receipt-path, and --transition-path"
            )
        result = create_source_pin_transition_artifact(
            data_dir=args.data_dir,
            baseline_stage0_manifest_path=args.baseline_stage0_manifest_path,
            baseline_stage0_ledger_path=args.baseline_stage0_ledger_path,
            owner_receipt_path=args.receipt_path,
            output_path=args.transition_path,
            root=args.source_root,
        )
    elif args.validate_source_pin_transition:
        if not args.transition_path or not args.receipt_path:
            parser.error(
                "--validate-source-pin-transition requires --transition-path and --receipt-path"
            )
        result = validate_source_pin_transition(
            data_dir=args.data_dir,
            transition_path=args.transition_path,
            owner_receipt_path=args.receipt_path,
            root=args.source_root,
        )
    elif args.validate_post_pin_remote_identity:
        if not args.run_dir:
            parser.error("--validate-post-pin-remote-identity requires --run-dir")
        freeze = _read_json(args.data_dir / FREEZE_FILE)
        transition = validate_source_pin_transition(
            data_dir=args.data_dir,
            transition_path=args.run_dir / SOURCE_PIN_TRANSITION_FILE,
            owner_receipt_path=args.run_dir / "owner_execution_receipt.json",
            root=args.source_root,
        )
        baseline = _validate_baseline_stage0_identity(
            data_dir=args.data_dir,
            freeze=freeze,
            transition=transition,
            manifest_path=args.run_dir / BASELINE_STAGE0_DIR / "remote_identity_manifest.json",
            ledger_path=args.run_dir / BASELINE_STAGE0_DIR / LEDGER_FILE,
            baseline_dir=args.run_dir / BASELINE_STAGE0_DIR,
        )
        receipt = _validate_execution_receipt(
            data_dir=args.data_dir,
            run_dir=args.run_dir,
            freeze=freeze,
            transition=transition,
            baseline=baseline,
        )
        _validate_post_pin_remote_identity_manifest(
            data_dir=args.data_dir,
            run_dir=args.run_dir,
            freeze=freeze,
            receipt=receipt,
            transition=transition,
            baseline=baseline,
        )
        result = {"status": "VALID_POST_PIN_REMOTE_IDENTITY_SUCCESSOR"}
    else:
        if not args.run_dir:
            parser.error("--validate-results requires --run-dir")
        result = validate_persisted_probe_results(data_dir=args.data_dir, run_dir=args.run_dir)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
