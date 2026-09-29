"""Freeze-specific Reward-v3 K=8 runtime adapter.

This is deliberately *not* a replacement for ``free_rollout_eval`` and never
constructs vLLM, CUDA, a simulator, or a provider itself.  A future authorized
owner may supply an executor factory only after this module has validated the
immutable 390 x 8 freeze, Reward-v3 binding, execution receipt, and any prior
paid episode evidence.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import tempfile
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from agentic_gov.reward.schemas import RewardConfig, RewardV3ConfigBinding
from agentic_gov.reward.v3_config_binding import validate_v3_config_binding
from agentic_gov.runtime.episode_runner import EpisodeResult
from agentic_gov.runtime.reward_glue import attach_reward_breakdown
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.schemas.trajectory import AssistantAction, AssistantTurn, Trajectory

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FREEZE = (
    REPO_ROOT
    / "phase6/data/sr5_final_prepared_pool_k8_preflight/reward_v3_k8_execution_freeze.json"
)
DEFAULT_SKELETON = (
    REPO_ROOT / "phase6/data/sr5_final_prepared_pool_k8_preflight/balanced_candidate_skeleton.jsonl"
)
DEFAULT_SCHEDULE = (
    REPO_ROOT / "phase6/data/sr5_final_prepared_pool_k8_preflight/k8_episode_schedule.jsonl"
)
EXPECTED_FREEZE_SHA256 = "a4d564a69c144c9dfd32f464c75ae9da99d6e58b93af2083b216a49cdd06b352"
EXPECTED_BINDING_ID = "sr5-final-prepared-pool-k8-v3-r1"
EXPECTED_CONFIG_SHA256 = "5482babb477eec3a03f5a97884bb1c49fed555a42bc195269ece0bfc9669aba9"
K = 8
OWNER_MONITORED_NO_TOTAL_CAP = "OWNER_MONITORED_NO_TOTAL_CAP"
WORKER_EPISODES = 1_560


class FreezeRuntimeError(RuntimeError):
    """Raised before backend initialization or when persisted evidence drifts."""


def _canonical(value: Any) -> bytes:
    return (
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        + "\n"
    ).encode()


def _sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _is_sha(value: Any) -> bool:
    return (
        isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)
    )


def _read_canonical_json(path: Path) -> dict[str, Any]:
    try:
        payload = path.read_bytes()
        value = json.loads(payload)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise FreezeRuntimeError(f"invalid required JSON: {path}") from exc
    if not isinstance(value, dict) or _canonical(value) != payload:
        raise FreezeRuntimeError(f"required JSON is not canonical: {path}")
    return value


def _read_canonical_jsonl(path: Path) -> list[dict[str, Any]]:
    try:
        payload = path.read_bytes()
    except OSError as exc:
        raise FreezeRuntimeError(f"missing required JSONL: {path}") from exc
    if not payload or not payload.endswith(b"\n"):
        raise FreezeRuntimeError(f"required JSONL is empty or unterminated: {path}")
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(payload.splitlines(keepends=True), 1):
        try:
            value = json.loads(line)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise FreezeRuntimeError(f"invalid JSONL row {line_number}: {path}") from exc
        if not isinstance(value, dict) or _canonical(value) != line:
            raise FreezeRuntimeError(f"noncanonical JSONL row {line_number}: {path}")
        rows.append(value)
    return rows


@dataclass(frozen=True, slots=True)
class FreezeContract:
    """Fully checked local interpretation of the immutable execution freeze."""

    freeze_sha256: str
    binding_id: str
    config_sha256: str
    skeleton_sha256: str
    schedule_sha256: str
    skeleton: tuple[dict[str, Any], ...]
    schedule: tuple[dict[str, Any], ...]

    @property
    def schedule_by_id(self) -> dict[str, dict[str, Any]]:
        return {str(row["episode_id"]): row for row in self.schedule}


def load_freeze_contract(
    freeze_path: Path = DEFAULT_FREEZE,
    skeleton_path: Path = DEFAULT_SKELETON,
    schedule_path: Path = DEFAULT_SCHEDULE,
) -> FreezeContract:
    """Validate all static identities before an executor can be constructed."""

    freeze_bytes = freeze_path.read_bytes()
    if _sha(freeze_bytes) != EXPECTED_FREEZE_SHA256:
        raise FreezeRuntimeError("exact execution freeze SHA-256 drifted")
    freeze = _read_canonical_json(freeze_path)
    skeleton = _read_canonical_jsonl(skeleton_path)
    schedule = _read_canonical_jsonl(schedule_path)
    reward = freeze.get("reward_v3_k8_contract", {}).get("authoritative_reward", {})
    skeleton_spec, episode_spec = freeze.get("skeleton"), freeze.get("episodes")
    if (
        not isinstance(reward, Mapping)
        or not isinstance(skeleton_spec, Mapping)
        or not isinstance(episode_spec, Mapping)
    ):
        raise FreezeRuntimeError("freeze lacks reward, skeleton, or schedule contract")
    if (
        reward.get("binding_id") != EXPECTED_BINDING_ID
        or reward.get("config_sha256") != EXPECTED_CONFIG_SHA256
    ):
        raise FreezeRuntimeError("freeze Reward-v3 binding/config identity drifted")
    skeleton_hash, schedule_hash = (
        _sha(skeleton_path.read_bytes()),
        _sha(schedule_path.read_bytes()),
    )
    if (
        skeleton_spec.get("sha256") != skeleton_hash
        or episode_spec.get("schedule_sha256") != schedule_hash
    ):
        raise FreezeRuntimeError("freeze skeleton/schedule hash mismatch")
    if len(skeleton) != 390 or len(schedule) != 3120 or episode_spec.get("k") != K:
        raise FreezeRuntimeError("freeze must be exactly 390 candidates x K=8")
    candidate_ids = {row.get("prepared_candidate_id") for row in skeleton}
    if len(candidate_ids) != 390 or any(
        not isinstance(item, str) or not item for item in candidate_ids
    ):
        raise FreezeRuntimeError("skeleton candidate identity is malformed")
    vector = Counter(row.get("expected_terminal_action") for row in skeleton)
    if vector != Counter({"Finish": 195, "Escalate": 117, "FinishWithRefusal": 78}):
        raise FreezeRuntimeError("skeleton action vector drifted")
    expected_keys = {
        (row["prepared_candidate_id"], index) for row in skeleton for index in range(K)
    }
    actual_keys: set[tuple[Any, Any]] = set()
    for row in schedule:
        key = (row.get("prepared_candidate_id"), row.get("rollout_index"))
        if (
            key in actual_keys
            or key not in expected_keys
            or row.get("status") != "K8_EPISODE_PENDING_NOT_EXECUTED"
        ):
            raise FreezeRuntimeError("schedule has duplicate, extra, or malformed episode")
        if row.get("skeleton_row_sha256") not in {
            item.get("skeleton_row_sha256") for item in skeleton
        }:
            raise FreezeRuntimeError("schedule skeleton binding drifted")
        actual_keys.add(key)
    if actual_keys != expected_keys or len({row.get("episode_id") for row in schedule}) != 3120:
        raise FreezeRuntimeError("schedule is not an exact 390 x 8 bijection")
    return FreezeContract(
        EXPECTED_FREEZE_SHA256,
        EXPECTED_BINDING_ID,
        EXPECTED_CONFIG_SHA256,
        skeleton_hash,
        schedule_hash,
        tuple(skeleton),
        tuple(schedule),
    )


# Receipt fields are deliberately explicit.  ``unresolved_execution_identity``
# is the only template shipped here; it is rejected by the runner.
IDENTITY_FIELDS = (
    "remote_model",
    "agent_tokenizer",
    "stream_protocol",
    "simulator",
    "gpu_topology",
    "code_hashes",
    "hard_wallclock_cap_seconds",
)


def runtime_code_sha256() -> str:
    """The one local source hash that a receipt can validate without a backend."""
    return _sha(Path(__file__).read_bytes())


def unresolved_execution_identity() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "status": "UNSET_BLOCKED_OWNER_AUTHORIZATION_REQUIRED",
        "remote_model": "UNSET",
        "agent_tokenizer": "UNSET",
        "stream_protocol": "UNSET",
        "simulator": "UNSET",
        "gpu_topology": "UNSET",
        "code_hashes": {"runner_adapter_sha256": "UNSET"},
        "hard_wallclock_cap_seconds": OWNER_MONITORED_NO_TOTAL_CAP,
    }


def fake_execution_identity() -> dict[str, Any]:
    """Explicit CPU-test-only receipt; never valid unless allow_fake_identity=True."""
    return {
        "schema_version": 1,
        "status": "CPU_TEST_FAKE_IDENTITY",
        "remote_model": "fake://agent",
        "agent_tokenizer": "fake://tokenizer",
        "stream_protocol": "fake://local-stream-v1",
        "simulator": "fake://simulator",
        "gpu_topology": "fake://none-cpu-only",
        "code_hashes": {"runner_adapter_sha256": runtime_code_sha256(), "fake_backend": "0" * 64},
        "hard_wallclock_cap_seconds": OWNER_MONITORED_NO_TOTAL_CAP,
    }


def execution_identity_sha256(identity: Mapping[str, Any]) -> str:
    return _sha(_canonical(dict(identity)))


def validate_execution_identity(
    identity: Mapping[str, Any] | None, *, allow_fake_identity: bool
) -> dict[str, Any]:
    if not isinstance(identity, Mapping):
        raise FreezeRuntimeError(
            "execution identity receipt is required before backend initialization"
        )
    receipt = dict(identity)
    prior_identity_sha = receipt.get("accepted_prior_execution_identity_sha256")
    if prior_identity_sha is not None and (
        not isinstance(prior_identity_sha, str) or not _is_sha(prior_identity_sha)
    ):
        raise FreezeRuntimeError("accepted prior execution identity SHA is malformed")
    if receipt.get("schema_version") != 1 or any(field not in receipt for field in IDENTITY_FIELDS):
        raise FreezeRuntimeError("execution identity receipt schema is incomplete")
    is_fake = receipt.get("status") == "CPU_TEST_FAKE_IDENTITY"
    if is_fake and not allow_fake_identity:
        raise FreezeRuntimeError("CPU fake execution identity is forbidden outside CPU tests")
    if not is_fake and receipt.get("status") != "OWNER_AUTHORIZED_RUNTIME_IDENTITY":
        raise FreezeRuntimeError("execution identity is UNSET/BLOCKED or not owner-authorized")
    for field in IDENTITY_FIELDS[:-2]:
        value = receipt.get(field)
        if not isinstance(value, str) or not value or value in {"UNSET", "BLOCKED"}:
            raise FreezeRuntimeError(f"execution identity {field} is unresolved")
    cap = receipt.get("hard_wallclock_cap_seconds")
    if cap != OWNER_MONITORED_NO_TOTAL_CAP:
        raise FreezeRuntimeError(
            "execution identity requires hard_wallclock_cap_seconds="
            f"{OWNER_MONITORED_NO_TOTAL_CAP} (owner-monitored; no total wallclock cap)"
        )
    hashes = receipt.get("code_hashes")
    if (
        not isinstance(hashes, Mapping)
        or hashes.get("runner_adapter_sha256") != runtime_code_sha256()
    ):
        raise FreezeRuntimeError("runner adapter code hash is absent or drifted")
    if any(not isinstance(name, str) or not _is_sha(digest) for name, digest in hashes.items()):
        raise FreezeRuntimeError("execution identity code hashes are malformed")
    return receipt


def validate_reward_binding(
    contract: FreezeContract, config: RewardConfig | None, binding: RewardV3ConfigBinding | None
) -> None:
    if config is None or binding is None:
        raise FreezeRuntimeError(
            "Reward-v3 config and binding are required before backend initialization"
        )
    validate_v3_config_binding(config, binding, expected_binding_id=contract.binding_id)
    if binding.binding_id != EXPECTED_BINDING_ID or binding.config_sha256 != contract.config_sha256:
        raise FreezeRuntimeError("Reward-v3 binding/config SHA does not match exact freeze")


class EpisodeExecutor(Protocol):
    async def run(
        self, schedule_row: Mapping[str, Any], seed: int
    ) -> tuple[CanonicalTask, EpisodeResult]: ...


ExecutorFactory = Callable[[Mapping[str, Any]], EpisodeExecutor]


def episode_seed(contract: FreezeContract, episode_id: str) -> int:
    """Stable seed is derived only from the immutable freeze and episode ID."""
    return int.from_bytes(
        hashlib.sha256(f"{contract.freeze_sha256}:{episode_id}".encode()).digest()[:8], "big"
    )


def _no_success_count(value: Any) -> bool:
    if isinstance(value, Mapping):
        return "success_count" not in value and all(
            _no_success_count(item) for item in value.values()
        )
    if isinstance(value, list):
        return all(_no_success_count(item) for item in value)
    return True


def _final_structured_action(result: EpisodeResult) -> str:
    turns = result.trajectory.turns
    assistant = next((turn for turn in reversed(turns) if isinstance(turn, AssistantTurn)), None)
    if assistant is None or not isinstance(assistant.action, AssistantAction):
        raise FreezeRuntimeError("missing or malformed final structured action")
    action = assistant.action.action_type
    if action not in {"Finish", "Escalate", "FinishWithRefusal"}:
        raise FreezeRuntimeError("final structured action is nonterminal")
    return action


def _finite_score(value: Any, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise FreezeRuntimeError(f"{name} is not a finite numeric reward fact")
    return float(value)


def build_pair(
    contract: FreezeContract,
    identity: Mapping[str, Any],
    schedule_row: Mapping[str, Any],
    task: CanonicalTask,
    result: EpisodeResult,
) -> dict[str, Any]:
    """Make a self-validating detail/trajectory pair after formal v3 scoring."""
    if task.task_id != schedule_row.get(
        "task_id"
    ) or task.metadata.expected_terminal_action != schedule_row.get("expected_terminal_action"):
        raise FreezeRuntimeError("executor task does not match frozen schedule")
    structured = _final_structured_action(result)
    reported = result.terminated_by
    if not isinstance(reported, str) or reported != structured:
        raise FreezeRuntimeError("reported terminated_by and final structured action mismatch")
    breakdown = result.reward_breakdown
    if breakdown is None:
        raise FreezeRuntimeError("official Reward-v3 breakdown was not attached")
    diagnostics = breakdown.diagnostics
    r_state = _finite_score(diagnostics.get("r_state"), "R_state")
    r_terminal = _finite_score(diagnostics.get("r_terminal"), "R_terminal")
    r_complete = _finite_score(breakdown.r_complete, "R_complete")
    if r_complete != r_state * r_terminal:
        raise FreezeRuntimeError("Reward-v3 R_complete product invariant failed")
    if diagnostics.get("terminal_validity_reason") not in {"matched", "mismatched_legal_action"}:
        raise FreezeRuntimeError("formal Reward-v3 terminal gate rejected execution evidence")
    seed = episode_seed(contract, str(schedule_row["episode_id"]))
    detail = {
        "schema_version": 1,
        "record_type": "reward_v3_k8_detail",
        "episode_id": schedule_row["episode_id"],
        "prepared_candidate_id": schedule_row["prepared_candidate_id"],
        "replicate": schedule_row["rollout_index"],
        "seed": seed,
        "task_id": schedule_row["task_id"],
        "expected_terminal_action": schedule_row["expected_terminal_action"],
        "reported_terminated_by": reported,
        "final_structured_action_type": structured,
        "R_state": r_state,
        "R_terminal": r_terminal,
        "R_complete": r_complete,
        "strict_success_fact": bool(breakdown.success_strict),
        "freeze_sha256": contract.freeze_sha256,
        "schedule_sha256": contract.schedule_sha256,
        "binding_id": contract.binding_id,
        "config_sha256": contract.config_sha256,
        "execution_identity_sha256": execution_identity_sha256(identity),
    }
    persisted_trajectory = result.trajectory.model_copy(
        update={"actual_final_state": result.actual_final_state}
    )
    trajectory = {
        "schema_version": 1,
        "record_type": "reward_v3_k8_trajectory",
        "episode_id": schedule_row["episode_id"],
        "prepared_candidate_id": schedule_row["prepared_candidate_id"],
        "replicate": schedule_row["rollout_index"],
        "seed": seed,
        "freeze_sha256": contract.freeze_sha256,
        "schedule_sha256": contract.schedule_sha256,
        "binding_id": contract.binding_id,
        "config_sha256": contract.config_sha256,
        "execution_identity_sha256": execution_identity_sha256(identity),
        "trajectory": persisted_trajectory.model_dump(mode="json"),
    }
    if not _no_success_count(detail) or not _no_success_count(trajectory):
        raise FreezeRuntimeError("legacy success_count is forbidden from pair evidence")
    pair = {
        "schema_version": 1,
        "record_type": "reward_v3_k8_atomic_pair",
        "detail": detail,
        "trajectory": trajectory,
        "detail_sha256": _sha(_canonical(detail)),
        "trajectory_sha256": _sha(_canonical(trajectory)),
    }
    pair["pair_sha256"] = _sha(_canonical(pair))
    return pair


def validate_pair(
    contract: FreezeContract, identity: Mapping[str, Any], pair: Mapping[str, Any]
) -> dict[str, Any]:
    """Validate a persisted pair without calling an executor or a verifier."""
    if not _no_success_count(pair) or pair.get("record_type") != "reward_v3_k8_atomic_pair":
        raise FreezeRuntimeError("pair is malformed or uses forbidden success_count")
    detail, trajectory = pair.get("detail"), pair.get("trajectory")
    if not isinstance(detail, Mapping) or not isinstance(trajectory, Mapping):
        raise FreezeRuntimeError("orphan detail/trajectory in atomic pair")
    check = dict(pair)
    pair_sha = check.pop("pair_sha256", None)
    if not _is_sha(pair_sha) or pair_sha != _sha(_canonical(check)):
        raise FreezeRuntimeError("pair hash drift")
    if pair.get("detail_sha256") != _sha(_canonical(dict(detail))) or pair.get(
        "trajectory_sha256"
    ) != _sha(_canonical(dict(trajectory))):
        raise FreezeRuntimeError("detail/trajectory hash drift")
    episode_id = detail.get("episode_id")
    row = contract.schedule_by_id.get(str(episode_id))
    if row is None or trajectory.get("episode_id") != episode_id:
        raise FreezeRuntimeError("pair episode is not in frozen schedule")
    identity_sha = execution_identity_sha256(identity)
    accepted_identity_shas = {identity_sha}
    prior_identity_sha = identity.get("accepted_prior_execution_identity_sha256")
    if isinstance(prior_identity_sha, str) and _is_sha(prior_identity_sha):
        accepted_identity_shas.add(prior_identity_sha)
    shared = (
        "prepared_candidate_id",
        "replicate",
        "seed",
        "freeze_sha256",
        "schedule_sha256",
        "binding_id",
        "config_sha256",
        "execution_identity_sha256",
    )
    expected = {
        "prepared_candidate_id": row["prepared_candidate_id"],
        "replicate": row["rollout_index"],
        "seed": episode_seed(contract, str(episode_id)),
        "freeze_sha256": contract.freeze_sha256,
        "schedule_sha256": contract.schedule_sha256,
        "binding_id": contract.binding_id,
        "config_sha256": contract.config_sha256,
        "execution_identity_sha256": identity_sha,
    }
    for field in shared:
        actual_detail = detail.get(field)
        actual_trajectory = trajectory.get(field)
        if field == "execution_identity_sha256":
            if actual_detail != actual_trajectory or actual_detail not in accepted_identity_shas:
                raise FreezeRuntimeError(f"pair {field} drift")
        elif actual_detail != expected[field] or actual_trajectory != expected[field]:
            raise FreezeRuntimeError(f"pair {field} drift")
    if (
        detail.get("task_id") != row["task_id"]
        or detail.get("expected_terminal_action") != row["expected_terminal_action"]
    ):
        raise FreezeRuntimeError("pair task or expected terminal drift")
    reported, structured = (
        detail.get("reported_terminated_by"),
        detail.get("final_structured_action_type"),
    )
    if (
        not isinstance(reported, str)
        or reported not in {"Finish", "Escalate", "FinishWithRefusal"}
        or reported != structured
    ):
        raise FreezeRuntimeError("pair terminal evidence is missing, nonterminal, or mismatched")
    try:
        persisted_trajectory = Trajectory.model_validate(trajectory.get("trajectory"))
    except Exception as exc:
        raise FreezeRuntimeError("pair trajectory payload is malformed") from exc
    persisted_assistant = next(
        (turn for turn in reversed(persisted_trajectory.turns) if isinstance(turn, AssistantTurn)),
        None,
    )
    if (
        persisted_trajectory.task_id != row["task_id"]
        or persisted_trajectory.actual_final_state is None
        or persisted_assistant is None
        or not isinstance(persisted_assistant.action, AssistantAction)
        or persisted_assistant.action.action_type != structured
    ):
        raise FreezeRuntimeError("pair detail terminal fact does not bind persisted trajectory")
    r_state, r_terminal, r_complete = (
        _finite_score(detail.get(key), key) for key in ("R_state", "R_terminal", "R_complete")
    )
    if r_complete != r_state * r_terminal or not isinstance(
        detail.get("strict_success_fact"), bool
    ):
        raise FreezeRuntimeError("pair Reward-v3 facts are invalid")
    return dict(detail)


def _atomic_write(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _canonical(dict(value))
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def load_resumable_pairs(
    contract: FreezeContract, identity: Mapping[str, Any], output_dir: Path
) -> dict[str, dict[str, Any]]:
    """Fail closed on all persisted inconsistencies; never decide to rerun them."""
    for forbidden in (output_dir / "details", output_dir / "trajectories"):
        if forbidden.exists() and any(forbidden.iterdir()):
            raise FreezeRuntimeError("separate/orphan detail or trajectory artifact is forbidden")
    pair_dir = output_dir / "pairs"
    if not pair_dir.exists():
        return {}
    loaded: dict[str, dict[str, Any]] = {}
    keys: set[tuple[Any, Any]] = set()
    filenames: list[tuple[Path, str]] = []
    paths = sorted(pair_dir.iterdir())
    if any(not path.is_file() or path.suffix != ".json" for path in paths):
        raise FreezeRuntimeError("unrecognized persisted pair artifact")
    for path in paths:
        pair = _read_canonical_json(path)
        detail = validate_pair(contract, identity, pair)
        episode_id, key = (
            str(detail["episode_id"]),
            (detail["prepared_candidate_id"], detail["replicate"]),
        )
        if episode_id in loaded or key in keys:
            raise FreezeRuntimeError("duplicate persisted episode/candidate replicate key")
        loaded[episode_id], keys = dict(pair), keys | {key}
        filenames.append((path, episode_id))
    for path, episode_id in filenames:
        if path.name != f"{episode_id}.json":
            raise FreezeRuntimeError("pair filename does not bind episode identity")
    return loaded


def deterministic_two_worker_partition(contract: FreezeContract) -> dict[str, tuple[str, ...]]:
    """Exact 1560+1560 partition by frozen schedule order (candidates stay whole)."""
    if len(contract.schedule) != 3_120:
        raise FreezeRuntimeError("partition requires the exact 3120-episode freeze schedule")
    ordered_candidates: list[str] = []
    seen: set[str] = set()
    for row in contract.schedule:
        candidate = str(row["prepared_candidate_id"])
        if candidate not in seen:
            ordered_candidates.append(candidate)
            seen.add(candidate)
    if len(ordered_candidates) != 390:
        raise FreezeRuntimeError("partition candidate order is not an exact 390-bijection")
    mid = 195
    shard_candidates = {
        "0": set(ordered_candidates[:mid]),
        "1": set(ordered_candidates[mid:]),
    }
    partitions: dict[str, list[str]] = {"0": [], "1": []}
    for row in contract.schedule:
        candidate = str(row["prepared_candidate_id"])
        if candidate in shard_candidates["0"]:
            partitions["0"].append(str(row["episode_id"]))
        else:
            partitions["1"].append(str(row["episode_id"]))
    if len(partitions["0"]) != WORKER_EPISODES or len(partitions["1"]) != WORKER_EPISODES:
        raise FreezeRuntimeError("deterministic partition is not 1560+1560")
    if set(partitions["0"]) & set(partitions["1"]):
        raise FreezeRuntimeError("deterministic partition overlaps")
    if set(partitions["0"]) | set(partitions["1"]) != {
        str(row["episode_id"]) for row in contract.schedule
    }:
        raise FreezeRuntimeError("deterministic partition does not cover the schedule")
    return {key: tuple(value) for key, value in partitions.items()}


async def run_freeze_bound_k8_adapter(
    *,
    output_dir: Path,
    executor_factory: ExecutorFactory,
    config: RewardConfig | None,
    binding: RewardV3ConfigBinding | None,
    nli_checker: Any,
    execution_identity: Mapping[str, Any] | None,
    nli_bundle: Any = None,
    adjudicator: Any = None,
    resume: bool = True,
    allow_fake_identity: bool = False,
    contract: FreezeContract | None = None,
    episode_ids: set[str] | None = None,
    episode_concurrency: int = 1,
) -> dict[str, int]:
    """Run pending episodes only after all gates; CPU tests inject a fake executor.

    Calling this with the shipped ``UNSET`` receipt is intentionally impossible.
    This function never imports backend implementations; the factory is the sole
    future authorization seam and is invoked after all pre-backend gates.
    """
    if episode_concurrency < 1:
        raise FreezeRuntimeError("episode_concurrency must be >= 1")
    checked_contract = contract or load_freeze_contract()
    validate_reward_binding(checked_contract, config, binding)
    identity = validate_execution_identity(
        execution_identity, allow_fake_identity=allow_fake_identity
    )
    existing = load_resumable_pairs(checked_contract, identity, output_dir)
    if existing and not resume:
        raise FreezeRuntimeError("fresh execution refuses existing paid episode evidence")
    scheduled_rows = [
        row
        for row in checked_contract.schedule
        if episode_ids is None or str(row["episode_id"]) in episode_ids
    ]
    if episode_ids is not None and len(scheduled_rows) != len(episode_ids):
        raise FreezeRuntimeError("episode_ids are not an exact subset of the frozen schedule")
    # This is the first possible backend/executor construction point.
    executor = executor_factory(identity)
    pending = [row for row in scheduled_rows if str(row["episode_id"]) not in existing]
    write_lock = asyncio.Lock()
    written_ids: list[str] = []
    rejected_ids: list[str] = []
    rejected_path = output_dir / "rejected_episodes.jsonl"

    def _append_rejected(episode_id: str, reason: str) -> None:
        # Fail-closed for that episode's classification evidence only: no pair is written.
        # Incomplete K=8 candidates stay UNKNOWN in the generic analyzer.
        rejected_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "episode_id": episode_id,
            "reason": reason,
            "disposition": "NO_PAIR_WRITTEN_FAIL_CLOSED_EVIDENCE",
            "freeze_sha256": checked_contract.freeze_sha256,
            "binding_id": checked_contract.binding_id,
            "config_sha256": checked_contract.config_sha256,
        }
        with rejected_path.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                + "\n"
            )

    async def _run_one(row: Mapping[str, Any]) -> None:
        episode_id = str(row["episode_id"])
        try:
            task, result = await executor.run(row, episode_seed(checked_contract, episode_id))
            attach_reward_breakdown(
                result,
                task,
                nli_checker=nli_checker,
                adjudicator=adjudicator,
                nli_bundle=nli_bundle,
                config=config,
                v3_config_binding=binding,
                expected_v3_config_binding_id=checked_contract.binding_id,
            )
            pair = build_pair(checked_contract, identity, row, task, result)
        except Exception as exc:
            # Terminal/malformed/runtime evidence is rejected without a pair; worker continues.
            # Incomplete K=8 candidates remain UNKNOWN.  Identity/binding gates still fail before backend init.
            async with write_lock:
                rejected_ids.append(episode_id)
                _append_rejected(episode_id, f"{type(exc).__name__}: {exc}")
            print(f"[reward-v3-k8] REJECTED episode_id={episode_id} reason={exc}", flush=True)
            return
        _atomic_write(output_dir / "pairs" / f"{episode_id}.json", pair)
        async with write_lock:
            written_ids.append(episode_id)
            count = len(written_ids)
        print(
            f"[reward-v3-k8] wrote={count}/{len(pending)} rejected={len(rejected_ids)} "
            f"resumed_in_shard="
            f"{sum(1 for item in scheduled_rows if str(item['episode_id']) in existing)} "
            f"episode_id={episode_id}",
            flush=True,
        )

    if episode_concurrency == 1 or len(pending) <= 1:
        for row in pending:
            await _run_one(row)
    else:
        semaphore = asyncio.Semaphore(episode_concurrency)

        async def _bounded(row: Mapping[str, Any]) -> None:
            async with semaphore:
                await _run_one(row)

        await asyncio.gather(*(_bounded(row) for row in pending))
    return {
        "written": len(written_ids),
        "rejected": len(rejected_ids),
        "resumed": sum(1 for row in scheduled_rows if str(row["episode_id"]) in existing),
        "scheduled": len(scheduled_rows),
    }


def run_adapter_sync(**kwargs: Any) -> dict[str, int]:
    """Small synchronous wrapper for operator tooling; it does not authorize execution."""
    return asyncio.run(run_freeze_bound_k8_adapter(**kwargs))
