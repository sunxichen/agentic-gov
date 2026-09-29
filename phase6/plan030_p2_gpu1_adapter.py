"""Owner-gated Plan030 P2 GPU-1 deployment adapter.

This is the narrow execution seam for the already-frozen S2.4 and S3 contracts.
It deliberately imports neither a model backend nor a simulator until both receipts,
exact checkout, frozen inputs, and idle-GPU gates have passed.  It has no provider,
training, admission, or downstream-launch path.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib
import json
import os
import re
import subprocess
import tempfile
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from phase6 import plan030_p2_s3_probe_executor as s3_executor
from phase6 import plan030_p2_s3_probe_freeze as s3_freeze
from phase6 import plan030_s24_simulator_smoke_executor as s24_executor
from phase6.plan030_s24_simulator_smoke_freeze import DEFAULT_DATA_DIR as S24_DATA_DIR

REPO_ROOT = Path(__file__).resolve().parents[1]
S24_PACKET = REPO_ROOT / "phase6/cuda-packets/PLAN030-S24-SIMULATOR-SMOKE/task_packet.md"
COMBINED_PACKET = REPO_ROOT / "phase6/cuda-packets/PLAN030-P2-GPU1-S24-S3/task_packet.md"
S24_OWNER_ENV = "PLAN030_S24_SIMULATOR_SMOKE_OWNER_APPROVAL"
OWNER_ENV = s3_executor.OWNER_ENV
CANONICAL_CHILD_MODEL_ID = "plan030_c15_served_tree"
CANONICAL_CHILD_SIMULATOR_ID = "plan030_frozen_simulator_base_plus_lora"
CANONICAL_SIMULATOR_AGGREGATE_SHA256 = "441aa1f606d0a7a9261069ecd944771d9a5d5b4ac1ac60b35866dbd0feeb3911"


class P2Gpu1AdapterError(RuntimeError):
    """An owner authorization, evidence, or deployment invariant failed."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise P2Gpu1AdapterError(message)


def _sha_file(path: Path) -> str:
    if not path.is_file() or path.is_symlink():
        raise P2Gpu1AdapterError(f"required regular file missing: {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _is_sha(value: Any) -> bool:
    return isinstance(value, str) and bool(re.fullmatch(r"[0-9a-f]{64}", value))


def _sha_fixed_interpreter_symlink(path: Path) -> str:
    """Hash only the approved resolved interpreter target, never a generic symlink."""

    _require(path.is_symlink() and path.exists(), "fixed interpreter path is missing or not a symlink")
    try:
        resolved = path.resolve(strict=True)
    except OSError as exc:
        raise P2Gpu1AdapterError("fixed interpreter symlink cannot resolve") from exc
    _require(
        str(resolved) == s3_executor.FIXED_INTERPRETER_RESOLVED_PATH,
        "fixed interpreter resolved target drift",
    )
    _require(resolved.is_file() and not resolved.is_symlink(), "fixed interpreter target is not a regular file")
    return _sha_file(resolved)


def _canonical_object(path: Path, label: str) -> dict[str, Any]:
    try:
        raw = path.read_bytes()
        value = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise P2Gpu1AdapterError(f"invalid {label}") from exc
    _require(isinstance(value, dict) and raw == s3_freeze.canonical(value), f"{label} must be canonical JSON")
    return dict(value)


def validate_child_receipt_binding(
    combined_receipt: Mapping[str, Any], *, child_receipt: Path, child_receipt_sha256: str
) -> None:
    """Bind the combined approval to the exact separate legacy S2.4 receipt."""

    _require(_is_sha(child_receipt_sha256), "S2.4 child receipt SHA is malformed")
    _require(_sha_file(child_receipt) == child_receipt_sha256, "S2.4 child receipt SHA drift")
    _require(
        combined_receipt.get("s24_approval_receipt_sha256") == child_receipt_sha256,
        "combined receipt does not bind exact S2.4 child receipt",
    )


def canonical_child_identities(combined_receipt: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    """Derive the only legal legacy child identities from frozen combined facts."""

    c15 = combined_receipt.get("c15_identity")
    simulator = combined_receipt.get("simulator_identity")
    _require(isinstance(c15, Mapping) and isinstance(simulator, Mapping), "combined frozen identities missing")
    assert isinstance(c15, Mapping) and isinstance(simulator, Mapping)
    model_sha = c15.get("served_tree_sha256")
    simulator_sha = s3_freeze.sha(s3_freeze.canonical(dict(simulator)))
    _require(_is_sha(model_sha), "combined C15 served tree identity is malformed")
    _require(simulator_sha == CANONICAL_SIMULATOR_AGGREGATE_SHA256, "combined simulator aggregate drift")
    return {
        "model_identity": {"id": CANONICAL_CHILD_MODEL_ID, "sha256": str(model_sha)},
        "simulator_identity": {"id": CANONICAL_CHILD_SIMULATOR_ID, "sha256": simulator_sha},
    }


def validate_child_receipt_identities(
    combined_receipt: Mapping[str, Any], child_receipt: Mapping[str, Any]
) -> dict[str, dict[str, str]]:
    """Reject arbitrary self-consistent child asset labels or digests."""

    expected = canonical_child_identities(combined_receipt)
    _require(
        child_receipt.get("model_identity") == expected["model_identity"],
        "S2.4 child model identity is not the canonical C15 served-tree identity",
    )
    _require(
        child_receipt.get("simulator_identity") == expected["simulator_identity"],
        "S2.4 child simulator identity is not the canonical frozen aggregate",
    )
    return expected


def trajectory_to_smoke_events(trajectory: Any) -> list[dict[str, Any]]:
    """Losslessly project actual structured turns into the S2.4 closed transcript."""

    turns = getattr(trajectory, "turns", None)
    _require(isinstance(turns, list) and bool(turns), "runtime trajectory has no turns")
    assert isinstance(turns, list)
    events: list[dict[str, Any]] = []
    assistants: list[Any] = []
    for turn in turns:
        role = getattr(turn, "role", None)
        if role == "user":
            content = getattr(turn, "content", None)
            _require(isinstance(content, str), "user turn has no visible content")
            assert isinstance(content, str)
            events.append({"type": "simulator_text", "text": content})
        elif role == "assistant":
            assistants.append(turn)
            content = getattr(turn, "content", None)
            _require(isinstance(content, str), "assistant turn has no visible content")
            assert isinstance(content, str)
            if content:
                events.append({"type": "assistant_text", "text": content})
            action = getattr(turn, "action", None)
            action_type = getattr(action, "action_type", None)
            if action_type == "Call_API":
                tool = getattr(action, "tool_name", None)
                payload = getattr(action, "tool_args", None)
                _require(isinstance(tool, str) and bool(tool), "Call_API lacks a tool name")
                _require(isinstance(payload, dict), "Call_API lacks structured arguments")
                assert isinstance(tool, str) and isinstance(payload, dict)
                events.append({"type": "tool_call", "tool": tool, "payload": payload})
        elif role == "tool":
            tool = getattr(turn, "tool_name", None)
            status = getattr(turn, "status", None)
            _require(isinstance(tool, str) and bool(tool) and isinstance(status, str) and bool(status), "tool turn malformed")
            assert isinstance(tool, str) and isinstance(status, str)
            response = getattr(turn, "response", None)
            detail = getattr(turn, "error_detail", None)
            payload = response if isinstance(response, dict) else detail if isinstance(detail, dict) else {}
            error_code = getattr(turn, "error_code", None)
            code = "OK" if status == "ok" else getattr(error_code, "value", error_code) or "UNKNOWN_ERROR"
            _require(isinstance(code, str) and bool(code), "tool result has no closed error code")
            assert isinstance(code, str)
            events.append(
                {"type": "tool_result", "tool": tool, "status": status, "code": code, "payload": payload}
            )
        else:
            raise P2Gpu1AdapterError("trajectory has unknown turn role")
    _require(bool(assistants), "trajectory lacks an assistant turn")
    final_action = getattr(assistants[-1], "action", None)
    final_terminal = getattr(final_action, "action_type", None)
    _require(
        final_terminal in {"Finish", "Escalate", "FinishWithRefusal"},
        "trajectory lacks final structured terminal",
    )
    assert isinstance(final_terminal, str)
    events.append({"type": "terminal", "terminal": final_terminal})
    return [{"sequence_index": index, **event} for index, event in enumerate(events)]


def episode_result_to_smoke_events(result: Any) -> list[dict[str, Any]]:
    """Project an EpisodeResult's trajectory; never treat the result as a trajectory."""

    trajectory = getattr(result, "trajectory", None)
    _require(trajectory is not None, "EpisodeResult lacks a trajectory")
    return trajectory_to_smoke_events(trajectory)


def derive_s3_outcome(result: Any) -> dict[str, Any]:
    """Derive every S3 outcome fact from official Reward-v3 and the trajectory."""

    breakdown = getattr(result, "reward_breakdown", None)
    _require(breakdown is not None, "official Reward-v3 breakdown was not attached")
    strict_success = getattr(breakdown, "success_strict", None)
    _require(isinstance(strict_success, bool), "official Reward-v3 strict_success is malformed")
    hard_detail_obj = getattr(breakdown, "hard_violation_detail", None)
    dump = getattr(hard_detail_obj, "model_dump", None)
    _require(callable(dump), "official hard-violation detail is missing")
    assert callable(dump)
    hard_detail = dump(mode="json")
    _require(isinstance(hard_detail, Mapping), "official hard-violation detail is malformed")
    hard_violation = hard_detail.get("hard_violation")
    format_failure = hard_detail.get("format_failure")
    _require(isinstance(hard_violation, bool) and isinstance(format_failure, bool), "official hard-violation fields are malformed")
    _require(getattr(breakdown, "hard_violation", hard_violation) == hard_violation, "official hard-violation facts disagree")
    try:
        terminal = _final_structured_terminal(getattr(result, "trajectory", None))
    except P2Gpu1AdapterError as exc:
        _require(
            str(exc)
            in {"trajectory lacks an assistant turn", "trajectory lacks final structured terminal"},
            "unexpected trajectory derivation failure",
        )
        reported_terminal = getattr(result, "terminated_by", None)
        _require(
            reported_terminal in {"max_turns", "hard_violation", "divergent"},
            "trajectory lacks a terminal and reported termination is unsupported",
        )
        assert isinstance(reported_terminal, str)
        _require(strict_success is False, "nonterminal outcome cannot be a strict success")
        _require(
            (reported_terminal == "hard_violation") == hard_violation,
            "nonterminal hard-violation facts disagree",
        )
        terminal = reported_terminal
    assert isinstance(terminal, str)
    return {
        "strict_success": strict_success,
        "hard_violation": hard_violation,
        "format_compliant": not format_failure,
        "observed_terminal": terminal,
        "external_provider_calls": 0,
        "provider_fallback": 0,
    }


def _final_structured_terminal(trajectory: Any) -> str:
    events = trajectory_to_smoke_events(trajectory)
    terminal = events[-1]["terminal"]
    _require(isinstance(terminal, str), "structured terminal is malformed")
    assert isinstance(terminal, str)
    return terminal


def _task_payloads(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Load only frozen repository task files; no backend import is involved."""

    payloads: dict[str, dict[str, Any]] = {}
    identities: dict[str, tuple[str, str, str]] = {}
    for row in rows:
        task_id, source = row.get("task_id"), row.get("source_path")
        _require(isinstance(task_id, str) and isinstance(source, str), "frozen task identity is malformed")
        assert isinstance(task_id, str) and isinstance(source, str)
        identity = (
            source,
            str(row.get("source_file_sha256")),
            str(row.get("canonical_task_sha256")),
        )
        if task_id in payloads:
            _require(identities[task_id] == identity, "repeated frozen task identity drift")
            continue
        source_path = (REPO_ROOT / source).resolve()
        try:
            source_path.relative_to(REPO_ROOT)
        except ValueError as exc:
            raise P2Gpu1AdapterError("frozen task path escapes repository") from exc
        source_sha = _sha_file(source_path)
        _require(
            source_sha == row.get("source_file_sha256") == row.get("canonical_task_sha256"),
            "frozen task source/canonical SHA drift",
        )
        payload = _canonical_object(source_path, "frozen task")
        _require(payload.get("task_id") == task_id, "frozen task identity drift")
        payloads[task_id] = payload
        identities[task_id] = identity
    return payloads


def validate_pre_model_assets(
    combined_receipt: Mapping[str, Any],
    *,
    measure: Callable[[Path], dict[str, Any]] | None = None,
    interpreter_path: Path = Path(s3_executor.FIXED_INTERPRETER_PATH),
) -> dict[str, dict[str, Any]]:
    """Measure C15 and both simulator trees after receipts but before backend import."""

    _require(
        combined_receipt.get("fixed_interpreter_path") == s3_executor.FIXED_INTERPRETER_PATH
        and combined_receipt.get("fixed_interpreter_resolved_path")
        == s3_executor.FIXED_INTERPRETER_RESOLVED_PATH
        and combined_receipt.get("fixed_interpreter_sha256") == s3_executor.FIXED_INTERPRETER_SHA256,
        "combined receipt fixed interpreter identity drift",
    )
    _require(
        str(interpreter_path) == s3_executor.FIXED_INTERPRETER_PATH
        and _sha_fixed_interpreter_symlink(interpreter_path) == s3_executor.FIXED_INTERPRETER_SHA256,
        "fixed interpreter path or SHA drift",
    )
    p1 = importlib.import_module("phase6.plan030_s1_hardval_eval_executor")
    tree_measure = measure or p1.checkpoint_tree_identity
    c15 = tree_measure(Path(str(p1.C15_PATH)))
    simulator_base = tree_measure(Path(str(p1.SIMULATOR_BASE)))
    simulator_lora = tree_measure(Path(str(p1.SIMULATOR_LORA)))
    c15_expected = combined_receipt.get("c15_identity")
    simulator_expected = combined_receipt.get("simulator_identity")
    _require(isinstance(c15_expected, Mapping) and isinstance(simulator_expected, Mapping), "combined asset identities missing")
    assert isinstance(c15_expected, Mapping) and isinstance(simulator_expected, Mapping)
    _require(
        c15.get("tree_sha256") == c15_expected.get("served_tree_sha256"),
        "C15 served tree identity drift",
    )
    _require(
        simulator_base.get("tree_sha256") == simulator_expected.get("base_tree_sha256"),
        "simulator base tree identity drift",
    )
    _require(
        simulator_lora.get("tree_sha256") == simulator_expected.get("lora_tree_sha256"),
        "simulator LoRA tree identity drift",
    )
    return {"c15": c15, "simulator_base": simulator_base, "simulator_lora": simulator_lora}


class _AsyncRuntime:
    """Keep one lazy P1-proven runtime and its request queues on one event loop."""

    def __init__(self, tasks: Mapping[str, Mapping[str, Any]], *, episode_concurrency: int) -> None:
        self._tasks = tasks
        self._episode_concurrency = episode_concurrency
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()
        self._runner: Callable[[Mapping[str, Any]], Any] | None = None
        self._closer: Callable[[], Any] | None = None

    def open(self) -> None:
        _require(self._runner is None, "runtime was opened twice")
        factory_module = importlib.import_module("phase6.plan030_s1_hardval_eval_executor")
        factory = getattr(factory_module, "_real_executor_factory", None)
        _require(callable(factory), "P1 lazy runtime factory is unavailable")
        assert callable(factory)
        future = asyncio.run_coroutine_threadsafe(
            factory(self._tasks, agent_path=Path(str(factory_module.C15_PATH)), episode_concurrency=self._episode_concurrency),
            self._loop,
        )
        self._runner, self._closer = future.result()

    def run(self, row: Mapping[str, Any]) -> Any:
        _require(self._runner is not None, "runtime was not opened")
        assert self._runner is not None
        return asyncio.run_coroutine_threadsafe(self._runner(row), self._loop).result()

    def close(self) -> None:
        try:
            if self._closer is not None:
                closer = self._closer
                asyncio.run_coroutine_threadsafe(closer(), self._loop).result()
        finally:
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join()
            self._closer = None


def _read_resume_rows(directory: Path, *, contract: Mapping[str, Any], identity: Mapping[str, Any]) -> list[dict[str, Any]]:
    if not directory.exists():
        return []
    _require(directory.is_dir() and not directory.is_symlink(), "S3 resume directory is unsafe")
    rows: list[dict[str, Any]] = []
    for path in sorted(directory.iterdir()):
        _require(path.is_file() and not path.is_symlink() and path.suffix == ".json", "S3 resume inventory is unsafe")
        row = _canonical_object(path, "S3 resume row")
        _require(path.name == f"{row.get('episode_id')}.json", "S3 resume filename identity drift")
        rows.append(row)
    s3_executor.validate_resume_rows(rows, contract=contract, identity=identity)
    return rows


def _write_resume_row(directory: Path, row: Mapping[str, Any]) -> None:
    """Persist one validated row with fsync+replace under an exclusive no-overwrite claim."""

    directory.mkdir(parents=True, exist_ok=True)
    _require(directory.is_dir() and not directory.is_symlink(), "S3 resume directory is unsafe")
    target = directory / f"{row['episode_id']}.json"
    payload = s3_freeze.canonical(dict(row))
    if target.exists():
        _require(target.is_file() and not target.is_symlink() and target.read_bytes() == payload, "S3 resume row conflicts")
        return
    claim = directory / f".{target.name}.claim"
    try:
        claim_fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise P2Gpu1AdapterError("S3 resume row has an unfinished writer claim") from exc
    os.close(claim_fd)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{target.name}.", dir=directory)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        if target.exists():
            _require(target.is_file() and target.read_bytes() == payload, "S3 resume row conflicts")
        else:
            os.replace(temporary, target)
            temporary = ""
            directory_fd = os.open(directory, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    finally:
        if temporary:
            Path(temporary).unlink(missing_ok=True)
        claim.unlink(missing_ok=True)


def execute(
    *,
    owner_receipt: Path,
    owner_receipt_sha256: str,
    s24_receipt: Path,
    s24_receipt_sha256: str,
    run_root: Path,
    implementation_commit: str,
    phase: str = "s24",
    episode_concurrency: int = 1,
    git_runner: Callable[..., Any] = subprocess.run,
    gpu_runner: Callable[..., Any] = subprocess.run,
    runtime_factory: Callable[[Mapping[str, Mapping[str, Any]], int], _AsyncRuntime] | None = None,
    asset_measure: Callable[[Path], dict[str, Any]] | None = None,
    interpreter_path: Path = Path(s3_executor.FIXED_INTERPRETER_PATH),
) -> dict[str, Any]:
    """Execute one owner-gated phase; S3 requires the retained S2.4 pass report."""

    _require(phase in {"s24", "s3"}, "phase must be s24 or s3")
    _require(os.getenv(OWNER_ENV) == "1", f"missing {OWNER_ENV}=1 environment gate")
    _require(os.getenv(S24_OWNER_ENV) == "1", f"missing {S24_OWNER_ENV}=1 environment gate")
    _require(type(episode_concurrency) is int and episode_concurrency >= 1, "episode concurrency must be >= 1")
    preflight = s3_executor.preflight(
        acknowledged=True,
        environment_approved=True,
        receipt_path=owner_receipt,
        receipt_sha256=owner_receipt_sha256,
        packet_path=COMBINED_PACKET,
        implementation_commit=implementation_commit,
        git_runner=git_runner,
        gpu_runner=gpu_runner,
    )
    receipt = preflight["receipt"]
    _require(isinstance(receipt, Mapping), "combined receipt missing")
    validate_child_receipt_binding(receipt, child_receipt=s24_receipt, child_receipt_sha256=s24_receipt_sha256)
    _require(Path(str(receipt["run_root"])).resolve() == run_root.resolve(), "run root differs from combined receipt")
    _require(not run_root.is_symlink(), "run root may not be a symlink")
    run_root.mkdir(parents=True, exist_ok=True)
    child = _canonical_object(s24_receipt, "S2.4 child receipt")
    model_identity = child.get("model_identity")
    simulator_identity = child.get("simulator_identity")
    _require(isinstance(model_identity, Mapping) and isinstance(simulator_identity, Mapping), "S2.4 child identities missing")
    assert isinstance(model_identity, Mapping) and isinstance(simulator_identity, Mapping)
    canonical_identities = validate_child_receipt_identities(receipt, child)
    _require(
        dict(model_identity) == canonical_identities["model_identity"]
        and dict(simulator_identity) == canonical_identities["simulator_identity"],
        "S2.4 child identities drift after validation",
    )
    if phase == "s3":
        s24_report = _canonical_object(run_root / "s24/strict_report.json", "S2.4 strict report")
        _require(
            s24_report.get("status") == "PASS_STRICT_S2_4_SIMULATOR_SMOKE",
            "S2.4 strict report did not pass; S3 is blocked",
        )
    validate_pre_model_assets(receipt, measure=asset_measure, interpreter_path=interpreter_path)
    make_runtime = runtime_factory or (lambda tasks, concurrency: _AsyncRuntime(tasks, episode_concurrency=concurrency))
    s24_rows: list[dict[str, Any]] = []
    if phase == "s24":
        s24_freeze = _canonical_object(S24_DATA_DIR / "smoke_freeze.json", "S2.4 freeze")
        s24_tasks = _task_payloads(s24_freeze["schedule"])
        s24_runtime = make_runtime(s24_tasks, episode_concurrency)
        try:
            s24_rows = s24_executor.run_smoke(
                freeze=s24_freeze,
                commit=implementation_commit,
                approval_receipt=s24_receipt,
                approval_receipt_sha256=s24_receipt_sha256,
                packet_path=S24_PACKET,
                model_identity=dict(model_identity),
                simulator_identity=dict(simulator_identity),
                acknowledged=True,
                environment_approved=True,
                artifact_root=run_root / "s24",
                model_loader=s24_runtime.open,
                episode_runner=lambda row: {"events": episode_result_to_smoke_events(s24_runtime.run(row))},
            )
        finally:
            s24_runtime.close()
        s24_output = run_root / "s24/episodes.jsonl"
        _require(not s24_output.exists(), "refusing to overwrite S2.4 episodes")
        s24_output.write_bytes(b"".join(s3_freeze.canonical(row) for row in s24_rows))
    if phase == "s24":
        return {"s24_episodes": len(s24_rows), "s3_episodes": 0, "external_provider_calls": 0, "provider_fallback": 0}
    contract = preflight["contract"]
    _require(isinstance(contract, Mapping), "S3 contract missing")
    identity = s3_executor._identity(preflight)
    s3_root = run_root / "s3"
    resume_dir = s3_root / "episode_rows"
    resume_rows = _read_resume_rows(resume_dir, contract=contract, identity=identity)
    s3_tasks = _task_payloads(contract["schedule"])
    s3_runtime = make_runtime(s3_tasks, episode_concurrency)
    s3_rows = s3_executor.run_s3_probe(
        preflight_result=preflight,
        output_path=s3_root / "episodes.jsonl",
        model_loader=s3_runtime.open,
        episode_runner=lambda row: derive_s3_outcome(s3_runtime.run(row)),
        resume_rows=resume_rows,
        resource_closer=s3_runtime.close,
        on_episode=lambda row: _write_resume_row(resume_dir, row),
        episode_concurrency=episode_concurrency,
    )
    return {"s24_episodes": len(s24_rows), "s3_episodes": len(s3_rows), "external_provider_calls": 0, "provider_fallback": 0}


def cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner-receipt", type=Path, required=True)
    parser.add_argument("--owner-receipt-sha256", required=True)
    parser.add_argument("--s24-receipt", type=Path, required=True)
    parser.add_argument("--s24-receipt-sha256", required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--implementation-commit", required=True)
    parser.add_argument("--phase", choices=("s24", "s3"), default="s24")
    parser.add_argument("--episode-concurrency", type=int, default=1)
    parser.add_argument("--i-have-owner-approval", action="store_true")
    args = parser.parse_args(argv)
    _require(args.i_have_owner_approval, "missing explicit owner acknowledgement")
    options = vars(args)
    options.pop("i_have_owner_approval")
    print(json.dumps(execute(**options), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
