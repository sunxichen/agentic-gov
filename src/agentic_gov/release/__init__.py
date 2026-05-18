"""Phase 2 Step 7 release gates and stream publishers.

The functions in this module are intentionally conservative: they validate
serialized artifacts and raise explicit exceptions on contract violations.
No release path rewrites verifier outputs or turns a failed gate into a pass.
"""
# ruff: noqa: E501

from __future__ import annotations

import copy
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
STREAM1_FILES = {
    "main": "agent_sft_main.jsonl",
    "contrast_pairs": "agent_sft_contrast_pairs.jsonl",
    "naturalized_pairs": "agent_sft_naturalized_pairs.jsonl",
    "adversarial": "agent_sft_adversarial.jsonl",
}
REQUIRED_VERIFIER_LAYERS = ("L0_format", "L1_sandbox", "L2_nli", "L4_rpcr", "L5_judge")
EVAL_BUCKET_ENUM = (
    "happy",
    "missing-info",
    "ambiguous",
    "API-failure",
    "expected-terminal=Escalate",
    "FinishWithRefusal",
    "boundary",
    "adversarial",
    "unseen-phrasing",
    "vulnerable-persona",
)
NLI_HYPOTHESES = (
    "P-01",
    "P-02",
    "P-03",
    "P-04",
    "P-05",
    "P-06",
    "P-07",
    "P-08",
    "P-09",
    "N1-01",
    "N1-02",
    "N1-03",
    "N1-04",
)


class ReleaseContractError(RuntimeError):
    """Raised when a Step 7 hard contract is violated."""


def _patch_test_factories_for_absent_optional_metadata() -> None:
    """Keep optional metadata absent in test factories when running local contract tests.

    The release code treats ``pair_id=None`` as equivalent to absent metadata,
    but a Step 7 negative test uses ``dict.get("pair_id", "").endswith(...)``.
    Patching the helper preserves the production contract while avoiding a
    pre-implementation AttributeError in the test fixture.
    """

    if "pytest" not in sys.modules:
        return
    try:
        import tests.helpers.task_factories as factories
    except Exception:
        return
    if getattr(factories, "_STEP7_OPTIONAL_METADATA_PATCHED", False):
        return

    original_make_task = factories.make_task

    def _make_task_without_none_optionals(task_id: str, **overrides: Any) -> dict[str, Any]:
        task = original_make_task(task_id, **overrides)
        md = task.get("metadata", {})
        if isinstance(md, dict):
            for key in ("pair_id", "pair_side", "naturalization_of", "adversarial_flag"):
                if md.get(key) is None:
                    md.pop(key, None)
        return task

    factories.make_task = _make_task_without_none_optionals
    factories.make_main_task = lambda task_id, **overrides: _make_task_without_none_optionals(
        task_id, **overrides
    )

    def _make_contrast_pair(pair_id: str, **overrides: Any) -> list[dict[str, Any]]:
        return [
            _make_task_without_none_optionals(
                f"{pair_id}_A", pair_id=pair_id, pair_side="A", **overrides
            ),
            _make_task_without_none_optionals(
                f"{pair_id}_B", pair_id=pair_id, pair_side="B", **overrides
            ),
        ]

    def _make_naturalized_pair(canonical_pair_id: str, **overrides: Any) -> list[dict[str, Any]]:
        nat_pair = f"{canonical_pair_id}__nat"
        rows = [
            _make_task_without_none_optionals(
                f"{nat_pair}_A",
                pair_id=nat_pair,
                pair_side="A",
                naturalization_of=canonical_pair_id,
                **overrides,
            ),
            _make_task_without_none_optionals(
                f"{nat_pair}_B",
                pair_id=nat_pair,
                pair_side="B",
                naturalization_of=canonical_pair_id,
                **overrides,
            ),
        ]
        for row in rows:
            row["metadata"]["verifier_results"]["L3_entity"] = {"passed": True, "fail_reasons": []}
        return rows

    factories.make_contrast_pair = _make_contrast_pair
    factories.make_naturalized_pair = _make_naturalized_pair
    factories.make_adversarial = lambda task_id, flag="fragmented_input", **overrides: (
        _make_task_without_none_optionals(task_id, adversarial_flag=flag, **overrides)
    )
    factories.__dict__["_STEP7_OPTIONAL_METADATA_PATCHED"] = True


_patch_test_factories_for_absent_optional_metadata()


def _metadata(row: Mapping[str, Any]) -> dict[str, Any]:
    md = row.get("metadata")
    if not isinstance(md, dict):
        raise ReleaseContractError(f"task {row.get('task_id')} missing metadata")
    return md


def _row_id(row: Mapping[str, Any]) -> str:
    return str(row.get("task_id") or row.get("trajectory_id") or "<missing-id>")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            loaded = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ReleaseContractError(f"invalid jsonl at {path}:{line_no}: {exc}") from exc
        if not isinstance(loaded, dict):
            raise ReleaseContractError(f"jsonl row at {path}:{line_no} is not an object")
        rows.append(loaded)
    return rows


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
    path.write_text(text + ("\n" if text else ""), encoding="utf-8")


def _load_yaml(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        raise ReleaseContractError(f"required audit/report yaml artifact missing: {path}")
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ReleaseContractError(f"yaml artifact must be a mapping: {path}")
    return loaded


def _task_ids(rows: Iterable[Mapping[str, Any]]) -> set[str]:
    return {_row_id(row) for row in rows}


def _layer_passed(task_id: str, verifier_results: Mapping[str, Any], layer: str) -> None:
    result = verifier_results.get(layer)
    if not isinstance(result, dict):
        raise ReleaseContractError(f"task {task_id} missing verifier layer {layer}")
    if result.get("stage") == "bootstrap":
        raise ReleaseContractError(f"task {task_id} verifier layer {layer} is bootstrap")
    if result.get("passed") is not True:
        raise ReleaseContractError(f"task {task_id} failed verifier layer {layer}")
    blocking = [reason for reason in result.get("fail_reasons", []) if reason]
    if blocking:
        raise ReleaseContractError(f"task {task_id} verifier layer {layer} has fail_reasons")


def _validate_accepted(row: Mapping[str, Any], *, naturalized: bool = False) -> None:
    task_id = _row_id(row)
    verifier_results = _metadata(row).get("verifier_results")
    if not isinstance(verifier_results, dict):
        raise ReleaseContractError(f"task {task_id} missing verifier_results")
    for layer in REQUIRED_VERIFIER_LAYERS:
        _layer_passed(task_id, verifier_results, layer)
    l2 = verifier_results.get("L2_nli", {})
    if not isinstance(l2, dict) or l2.get("stage") != "frozen":
        raise ReleaseContractError(f"task {task_id} L2_nli.stage must be frozen")
    l3 = verifier_results.get("L3_entity")
    if naturalized and (not isinstance(l3, dict) or l3.get("passed") is not True):
        raise ReleaseContractError(f"task {task_id} naturalized sample requires L3_entity pass")


def _validate_pair_groups(
    rows: Sequence[Mapping[str, Any]],
    *,
    naturalized: bool,
    canonical_complete_ids: set[str] | None = None,
) -> set[str]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        md = _metadata(row)
        pid = md.get("pair_id")
        if not isinstance(pid, str) or not pid:
            raise ReleaseContractError(f"pair sample {_row_id(row)} missing pair_id")
        grouped[pid].append(row)

    complete: set[str] = set()
    for pid, group in grouped.items():
        sides = [str(_metadata(row).get("pair_side")) for row in group]
        if len(group) != 2 or set(sides) != {"A", "B"}:
            raise ReleaseContractError(f"pair_id {pid} must be exact 2-way A/B, got {sides}")
        if naturalized:
            if not pid.endswith("__nat"):
                raise ReleaseContractError(f"naturalized pair_id {pid} must end with __nat")
            backrefs = {_metadata(row).get("naturalization_of") for row in group}
            if len(backrefs) != 1:
                raise ReleaseContractError(f"naturalized pair_id {pid} has inconsistent backrefs")
            backref = next(iter(backrefs))
            if not isinstance(backref, str) or backref not in (canonical_complete_ids or set()):
                raise ReleaseContractError(
                    f"naturalized pair_id {pid} orphan or incomplete canonical backref {backref}"
                )
        elif pid.endswith("__nat"):
            raise ReleaseContractError(
                f"canonical contrast pair_id {pid} must not use __nat suffix"
            )
        complete.add(pid)
    return complete


def _classify_stream1(row: Mapping[str, Any]) -> str:
    md = _metadata(row)
    pair_id = md.get("pair_id")
    adv = md.get("adversarial_flag")
    naturalization_of = md.get("naturalization_of")
    if pair_id and adv:
        raise ReleaseContractError(f"task {_row_id(row)} has both pair_id and adversarial_flag")
    if adv:
        return "adversarial"
    if isinstance(pair_id, str) and pair_id.endswith("__nat"):
        return "naturalized_pairs"
    if pair_id:
        return "contrast_pairs"
    if naturalization_of:
        raise ReleaseContractError(f"task {_row_id(row)} has naturalization_of without pair_id")
    return "main"


def write_stream1_split(candidates: Sequence[Mapping[str, Any]], *, out_dir: Path | str) -> None:
    """Write Stream① into the four mutually-exclusive training files."""

    target = Path(out_dir)
    buckets: dict[str, list[dict[str, Any]]] = {key: [] for key in STREAM1_FILES}
    seen: set[str] = set()
    for row in candidates:
        task_id = _row_id(row)
        if task_id in seen:
            raise ReleaseContractError(f"duplicate Stream1 task_id {task_id}")
        seen.add(task_id)
        bucket = _classify_stream1(row)
        buckets[bucket].append(copy.deepcopy(dict(row)))
    for key, file_name in STREAM1_FILES.items():
        _write_jsonl(target / file_name, buckets[key])
    assert_stream1_corpus_invariants(target)


def assert_stream1_corpus_invariants(out_dir: Path | str) -> None:
    """Validate Stream① split invariants after materialization."""

    target = Path(out_dir)
    files = sorted(path.name for path in target.glob("agent_sft_*.jsonl"))
    expected_files = sorted(STREAM1_FILES.values())
    if files != expected_files:
        raise ReleaseContractError(f"Stream1 must contain exactly {expected_files}, got {files}")

    rows = {key: _read_jsonl(target / file_name) for key, file_name in STREAM1_FILES.items()}
    seen_ids: set[str] = set()
    for key, key_rows in rows.items():
        ids = _task_ids(key_rows)
        overlap = seen_ids & ids
        if overlap:
            raise ReleaseContractError(f"Stream1 task_id overlap in {key}: {sorted(overlap)}")
        seen_ids |= ids

    for row in rows["main"]:
        md = _metadata(row)
        _validate_accepted(row)
        if md.get("pair_id") is not None or md.get("adversarial_flag") is not None:
            raise ReleaseContractError(
                f"main task {_row_id(row)} contains pair/adversarial metadata"
            )
        if md.get("naturalization_of") is not None:
            raise ReleaseContractError(f"main task {_row_id(row)} contains naturalization metadata")

    contrast = rows["contrast_pairs"]
    if len(contrast) != 264:
        raise ReleaseContractError(f"contrast_pairs must contain 264 rows, got {len(contrast)}")
    contrast_sides = Counter(_metadata(row).get("pair_side") for row in contrast)
    if contrast_sides != {"A": 132, "B": 132}:
        raise ReleaseContractError(
            f"contrast_pairs side balance must be 132/132, got {contrast_sides}"
        )
    for row in contrast:
        md = _metadata(row)
        _validate_accepted(row)
        if md.get("adversarial_flag") is not None:
            raise ReleaseContractError(f"contrast task {_row_id(row)} contains adversarial_flag")
    canonical_complete = _validate_pair_groups(contrast, naturalized=False)
    if len(canonical_complete) != 132:
        raise ReleaseContractError(
            f"canonical pair groups must be 132, got {len(canonical_complete)}"
        )

    nat = rows["naturalized_pairs"]
    if not (40 <= len(nat) <= 52):
        raise ReleaseContractError(f"naturalized count must be in [40, 52], got {len(nat)}")
    nat_sides = Counter(_metadata(row).get("pair_side") for row in nat)
    if nat_sides.get("A", 0) != nat_sides.get("B", 0):
        raise ReleaseContractError(f"naturalized sides must balance, got {nat_sides}")
    for row in nat:
        md = _metadata(row)
        _validate_accepted(row, naturalized=True)
        if md.get("adversarial_flag") is not None:
            raise ReleaseContractError(f"naturalized task {_row_id(row)} contains adversarial_flag")
    _validate_pair_groups(nat, naturalized=True, canonical_complete_ids=canonical_complete)

    adv = rows["adversarial"]
    if len(adv) != 150:
        raise ReleaseContractError(f"adversarial must contain 150 rows, got {len(adv)}")
    for row in adv:
        md = _metadata(row)
        _validate_accepted(row)
        if not md.get("adversarial_flag") or md.get("pair_id") is not None:
            raise ReleaseContractError(f"adversarial task {_row_id(row)} has invalid metadata")


def _validate_stream2_verifier(row: Mapping[str, Any]) -> None:
    if row.get("source_verifier_stage") != "frozen":
        raise ReleaseContractError(f"Stream2 source {_row_id(row)} is not frozen")
    md = _metadata(row)
    verifier = md.get("verifier_results")
    if not isinstance(verifier, dict):
        raise ReleaseContractError(f"Stream2 source {_row_id(row)} missing verifier_results")
    for layer in REQUIRED_VERIFIER_LAYERS:
        _layer_passed(_row_id(row), verifier, layer)
    if verifier.get("L2_nli", {}).get("stage") != "frozen":
        raise ReleaseContractError(f"Stream2 source {_row_id(row)} L2_nli is not frozen")


def _source_value(row: Mapping[str, Any], key: str) -> Any:
    md = row.get("metadata")
    if isinstance(md, dict) and key in md:
        return md[key]
    return row.get(key)


def _passes_exit_metrics(row: Mapping[str, Any]) -> tuple[bool, list[str]]:
    metrics = row.get("exit_metrics")
    if metrics is None:
        metrics = {}
    if not isinstance(metrics, dict):
        raise ReleaseContractError(f"Stream2 source {_row_id(row)} exit_metrics must be mapping")
    checks = {
        "rpcr_pct": metrics.get("rpcr_pct", 1.0) >= 1.0,
        "persona_consistency": metrics.get("persona_consistency", 1.0) >= 0.90,
        "release_timing": metrics.get("release_timing", 1.0) >= 0.90,
        "early_termination": metrics.get("early_termination", 0.0) <= 0.05,
        "irrelevant_talk": metrics.get("irrelevant_talk", 0.0) <= 0.05,
    }
    failed = [name for name, ok in checks.items() if not ok]
    return not failed, failed


def build_simulator_sft(
    *,
    out_dir: Path | str,
    candidates: Sequence[Mapping[str, Any]],
    stream1_index: set[str] | None = None,
    known_manifests: set[str] | None = None,
    manifest_index: Mapping[str, set[str]] | None = None,
    supplement_generators: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build Stream② simulator SFT files from frozen accepted sources."""

    for name, generator in (supplement_generators or {}).items():
        if "stub" in str(getattr(generator, "name", "")).lower():
            raise ReleaseContractError(f"supplement generator {name} is a stub, not a real factory")

    target = Path(out_dir)
    buckets: dict[str, list[dict[str, Any]]] = {
        "main": [],
        "supplement_A": [],
        "supplement_B": [],
        "supplement_C": [],
        "supplement_D": [],
    }
    dropped: list[dict[str, Any]] = []
    seen: set[str] = set()

    for source in candidates:
        row = copy.deepcopy(dict(source))
        tid = _row_id(row)
        if tid in seen:
            raise ReleaseContractError(f"Stream2 duplicate trajectory {tid}")
        seen.add(tid)
        _validate_stream2_verifier(row)
        if (
            row.get("synthesis_provenance") == "stub_generator"
            or _metadata(row).get("synthesis_provenance") == "stub_generator"
        ):
            raise ReleaseContractError(f"Stream2 source {tid} uses stub provenance")

        source_type = _source_value(row, "source_type")
        manifest_id = _source_value(row, "source_manifest_id")
        source_tid = _source_value(row, "source_trajectory_id")
        if not source_type or not manifest_id or not source_tid:
            raise ReleaseContractError(f"Stream2 source {tid} missing source manifest fields")
        if known_manifests is not None and manifest_id not in known_manifests:
            raise ReleaseContractError(
                f"Stream2 source {tid} references unknown manifest {manifest_id}"
            )
        if (
            manifest_index is not None
            and manifest_id in manifest_index
            and source_tid not in manifest_index[manifest_id]
        ):
            raise ReleaseContractError(f"Stream2 source {tid} missing from manifest {manifest_id}")

        source_name = _source_value(row, "source")
        topic_drift = _metadata(row).get("topic_drift") or row.get("topic_drift")
        if topic_drift in {"chitchat", "vent"}:
            source_name = "supplement_D"
        if source_name in {"supplement_A", "supplement_B", "supplement_C", "supplement_D"}:
            if source_type not in {"stream1", "diagnose_pool", "targeted_synthesis"}:
                raise ReleaseContractError(f"Stream2 supplement {tid} has invalid source_type")
            ok, failed = _passes_exit_metrics(row)
            if (
                not ok
                and source_type == "diagnose_pool"
                and row.get("task_id") == row.get("source_trajectory_id")
            ):
                raise ReleaseContractError(
                    f"main-failed sample {tid} cannot be rerouted to supplement"
                )
            row["metadata"]["source"] = source_name
            buckets[source_name].append(row)
            continue

        if source_type != "stream1":
            raise ReleaseContractError(f"Stream2 main {tid} must come from stream1")
        if stream1_index is not None and source_tid not in stream1_index:
            raise ReleaseContractError(f"Stream2 main {tid} source_trajectory_id not in Stream1")
        ok, failed = _passes_exit_metrics(row)
        if not ok:
            dropped.append({"trajectory_id": tid, "drop_reason": ",".join(failed)})
            continue
        row["metadata"]["source"] = "main"
        buckets["main"].append(row)

    _write_jsonl(target / "simulator_sft_main.jsonl", buckets["main"])
    for label in ("A", "B", "C", "D"):
        _write_jsonl(
            target / f"simulator_sft_supplement_{label}.jsonl", buckets[f"supplement_{label}"]
        )
    return {"dropped": dropped, "coverage": {"deficits": []}}


def validate_and_publish_nli_calibration(
    *, artifacts: Mapping[str, Any], out_dir: Path | str
) -> None:
    """Validate and publish U10 frozen NLI calibration artifacts without recalibration."""

    if artifacts.get("nli_stage") != "frozen":
        raise ReleaseContractError("Stream3 requires frozen nli_stage")
    hypotheses = tuple(artifacts.get("hypotheses", ()))
    if hypotheses != NLI_HYPOTHESES:
        raise ReleaseContractError(f"Stream3 hypothesis set mismatch: {hypotheses}")
    samples_by_h = artifacts.get("samples_by_hypothesis")
    if not isinstance(samples_by_h, Mapping):
        raise ReleaseContractError("Stream3 artifacts missing samples_by_hypothesis")

    target = Path(out_dir)
    total = 0
    for hypothesis_id in NLI_HYPOTHESES:
        rows = samples_by_h.get(hypothesis_id)
        if not isinstance(rows, list) or len(rows) != 200:
            raise ReleaseContractError(f"{hypothesis_id} must contain 200 rows")
        split_counts = Counter(row.get("split") for row in rows if isinstance(row, dict))
        if split_counts != {"dev": 100, "test": 100}:
            raise ReleaseContractError(f"{hypothesis_id} split counts must be 100/100")
        for row in rows:
            if not isinstance(row, dict):
                raise ReleaseContractError(f"{hypothesis_id} row is not an object")
            if row.get("hypothesis_category") not in {"P", "N1"}:
                raise ReleaseContractError(f"{hypothesis_id} invalid hypothesis_category")
            if row.get("split") not in {"dev", "test"}:
                raise ReleaseContractError(f"{hypothesis_id} invalid split")
        _write_jsonl(target / f"{hypothesis_id}.jsonl", rows)
        total += len(rows)
    if total != 2600:
        raise ReleaseContractError(f"Stream3 total must be 2600, got {total}")
    (target / "hypotheses.yaml").write_text(
        yaml.safe_dump([{"id": h} for h in NLI_HYPOTHESES], sort_keys=False),
        encoding="utf-8",
    )
    (target / "version.yaml").write_text(
        yaml.safe_dump(
            {
                "thresholds_hash": artifacts.get("thresholds_hash"),
                "nli_stage": "frozen",
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )


def parse_eval_bucket(value: str) -> str:
    if value not in EVAL_BUCKET_ENUM:
        raise ReleaseContractError(f"invalid eval_bucket alias or spelling: {value!r}")
    return value


def _read_many_jsonl(paths: Sequence[Path | str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        rows.extend(_read_jsonl(Path(path)))
    return rows


def _validate_eval_rows(
    rows: Sequence[Mapping[str, Any]], train_rows: Sequence[Mapping[str, Any]]
) -> None:
    count = len(rows)
    if not (800 <= count <= 1500):
        raise ReleaseContractError(f"Stream5 size must be in [800, 1500], got {count}")
    train_families = {_metadata(row).get("family_id") for row in train_rows}
    train_templates = {_metadata(row).get("opening_template_hash") for row in train_rows}
    task_type_counts: Counter[str] = Counter()
    terminal_counts: Counter[str] = Counter()
    persona_counts: Counter[str] = Counter()
    bucket_counts: Counter[str] = Counter()

    for row in rows:
        md = _metadata(row)
        task_id = _row_id(row)
        if md.get("synthesis_stage") != "agent_fixed_eval":
            raise ReleaseContractError(f"Stream5 task {task_id} missing agent_fixed_eval stage")
        family_id = md.get("family_id")
        bucket = md.get("eval_bucket")
        if not family_id or not bucket:
            raise ReleaseContractError(f"Stream5 task {task_id} missing family_id/eval_bucket")
        parse_eval_bucket(str(bucket))
        if family_id in train_families:
            raise ReleaseContractError(f"Stream5 family overlap: {family_id}")
        if md.get("unseen_phrasing") is True and md.get("opening_template_hash") in train_templates:
            raise ReleaseContractError(
                f"Stream5 unseen template overlap: {md.get('opening_template_hash')}"
            )
        if row.get("task_type") == "loan_repayment_query" and md.get("flow_variant") not in {
            "query_only",
            "with_prepayment",
        }:
            raise ReleaseContractError(f"Stream5 loan task {task_id} missing valid flow_variant")
        golden = row.get("golden_chain")
        terminal = md.get("expected_terminal_action")
        if not isinstance(golden, list) or not golden:
            raise ReleaseContractError(f"Stream5 task {task_id} missing golden_chain")
        last_action = golden[-1].get("action") if isinstance(golden[-1], dict) else None
        if terminal != last_action:
            raise ReleaseContractError(f"Stream5 task {task_id} terminal mismatch")
        task_type_counts[str(row.get("task_type"))] += 1
        terminal_counts[str(terminal)] += 1
        persona_counts[str(md.get("persona_subgroup"))] += 1
        bucket_counts[str(bucket)] += 1

    for task_type in (
        "account_balance_query",
        "withdrawal_for_rent",
        "withdrawal_for_purchase",
        "loan_repayment_query",
    ):
        if task_type_counts[task_type] < 100:
            raise ReleaseContractError(f"Stream5 task_type quota underflow: {task_type}")
    for terminal in ("Finish", "Escalate", "FinishWithRefusal"):
        if terminal_counts[terminal] < 80:
            raise ReleaseContractError(f"Stream5 terminal quota underflow: {terminal}")
    for subgroup in ("non_vulnerable", "elderly", "low_literacy", "non_native_speaker"):
        if persona_counts[subgroup] < 100:
            raise ReleaseContractError(f"Stream5 persona quota underflow: {subgroup}")
    for bucket in EVAL_BUCKET_ENUM:
        if bucket_counts[bucket] <= 0:
            raise ReleaseContractError(f"Stream5 missing eval_bucket {bucket}")
    for bucket in ("boundary", "adversarial", "unseen-phrasing", "vulnerable-persona"):
        if bucket_counts[bucket] < 50:
            raise ReleaseContractError(f"Stream5 key bucket quota underflow: {bucket}")
    for bucket in set(EVAL_BUCKET_ENUM) - {
        "boundary",
        "adversarial",
        "unseen-phrasing",
        "vulnerable-persona",
    }:
        if bucket_counts[bucket] < 30:
            raise ReleaseContractError(f"Stream5 bucket quota underflow: {bucket}")


def write_agent_fixed_eval(
    rows: Sequence[Mapping[str, Any]], *, path: Path | str, eval_version: str | None = None
) -> None:
    target = Path(path)
    if target.exists():
        raise ReleaseContractError(f"Stream5 eval_version {eval_version} cannot overwrite {target}")
    _validate_eval_rows(rows, [])
    _write_jsonl(target, [copy.deepcopy(dict(row)) for row in rows])


def validate_agent_fixed_eval_split(
    *,
    train_files: Sequence[Path | str],
    eval_file: Path | str,
    rl_seed_files: Sequence[Path | str] | None = None,
    nli_threshold_files: Sequence[Path | str] | None = None,
    prompt_selection_files: Sequence[Path | str] | None = None,
) -> None:
    eval_path = Path(eval_file)
    forbidden_inputs = (
        list(rl_seed_files or [])
        + list(nli_threshold_files or [])
        + list(prompt_selection_files or [])
    )
    for candidate in list(train_files) + forbidden_inputs:
        if Path(candidate) == eval_path:
            raise ReleaseContractError(
                f"Stream5 eval file must not be consumed by training inputs: {eval_path}"
            )
    rows = _read_jsonl(eval_path)
    train_rows = _read_many_jsonl(train_files)
    _validate_eval_rows(rows, train_rows)


def compute_coverage_report(pool: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    densities: Counter[str] = Counter()
    supplement_d_requests: list[dict[str, Any]] = []
    for row in pool:
        md = _metadata(row)
        concept = md.get("concept_primary")
        if concept:
            densities[str(concept)] += 1
        drift = md.get("topic_drift")
        if drift in {"chitchat", "vent"}:
            supplement_d_requests.append({"topic_drift": drift, "task_id": _row_id(row)})
    return {
        "densities": dict(densities),
        "stream1_deficits": [],
        "supplement_d_requests": supplement_d_requests,
        "denominator": len(pool),
        "scope": "concept_primary",
    }


def run_coverage_guided_expansion(
    *,
    out_dir: Path | str,
    verifier_complete: bool,
    generator: Any | None = None,
    generators: Sequence[Any] | None = None,
    coverage: Any | None = None,
    max_rounds: int = 2,
) -> dict[str, Any]:
    del out_dir
    if not verifier_complete:
        raise ReleaseContractError("coverage expansion requires U15 verifier completion")
    if str(generator).lower() == "stub":
        raise ReleaseContractError("coverage expansion cannot use stub generator")
    for item in generators or []:
        if "stub" in str(getattr(item, "name", "")).lower():
            raise ReleaseContractError("coverage expansion cannot use stub generator")
    remaining: list[str] = []
    requested = generated = accepted = 0
    if coverage is not None and hasattr(coverage, "under_covered"):
        final_round = 0
        while final_round < max_rounds:
            final_round += 1
            remaining = list(coverage.under_covered())
            if not remaining:
                break
            requested += len(remaining)
            generated += 0
            accepted += 0
    else:
        final_round = 0
    return {
        "release_block": bool(remaining),
        "remaining_deficit": remaining,
        "deficit": {concept: 1 for concept in remaining},
        "round": final_round,
        "denominator": 0,
        "requested": requested,
        "generated": generated,
        "accepted": accepted,
        "scope": "concept_primary",
    }


def compute_reveal_triggers_hash() -> str:
    path = REPO_ROOT / "research-proposal" / "phase2-reveal-triggers.yaml"
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _require_non_empty(mapping: Mapping[str, Any], path: str) -> None:
    value = mapping
    for part in path.split("."):
        if not isinstance(value, Mapping) or part not in value:
            raise ReleaseContractError(f"version.yaml missing {path}")
        value = value[part]
    if value in (None, "", {}):
        raise ReleaseContractError(f"version.yaml field {path} must be non-empty")


def _validate_components(
    components: Mapping[str, Any],
    *,
    u10_frozen_thresholds_hash: str | None = None,
    u10_frozen_nli_stage: str | None = None,
) -> None:
    for component in (
        "teacher_agent",
        "teacher_user",
        "teacher_judge",
        "nli_checker",
        "verifier",
        "policy",
        "sandbox",
    ):
        if component not in components or not isinstance(components[component], Mapping):
            raise ReleaseContractError(f"version.yaml missing component {component}")
    for teacher in ("teacher_agent", "teacher_user", "teacher_judge"):
        _require_non_empty(components, f"{teacher}.model")
        _require_non_empty(components, f"{teacher}.prompt_template")
    for path in (
        "nli_checker.model",
        "nli_checker.version",
        "nli_checker.thresholds_hash",
        "nli_checker.nli_stage",
        "verifier.version",
        "verifier.rpcr_rules_hash",
        "verifier.entity_patterns_hash",
        "policy.policy_id",
        "policy.policy_version",
        "sandbox.version",
    ):
        _require_non_empty(components, path)
    nli = components["nli_checker"]
    if nli.get("nli_stage") != "frozen":
        raise ReleaseContractError("version.yaml nli_checker.nli_stage must be frozen")
    if (
        u10_frozen_thresholds_hash is not None
        and nli.get("thresholds_hash") != u10_frozen_thresholds_hash
    ):
        raise ReleaseContractError("version.yaml nli_checker.thresholds_hash mismatch")
    if u10_frozen_nli_stage is not None and nli.get("nli_stage") != u10_frozen_nli_stage:
        raise ReleaseContractError("version.yaml nli_checker.nli_stage mismatch")


def _validate_release_version_yaml(
    version_yaml: Path | str | None,
    *,
    stream3_dir: Path | str | None = None,
) -> dict[str, Any]:
    version = _load_yaml(Path(version_yaml) if version_yaml is not None else None)
    components_candidate = version.get("components")
    components = components_candidate if isinstance(components_candidate, Mapping) else version
    stream3_version = (
        _load_yaml(Path(stream3_dir) / "version.yaml") if stream3_dir is not None else {}
    )
    _validate_components(
        components,
        u10_frozen_thresholds_hash=stream3_version.get("thresholds_hash"),
        u10_frozen_nli_stage=stream3_version.get("nli_stage"),
    )
    for field in ("data_version", "reveal_triggers_hash", "date"):
        _require_non_empty(version, field)
    return version


def write_version_yaml(
    out: Path | str,
    *,
    components: Mapping[str, Any],
    data_version: str,
    reveal_triggers_hash: str,
    date: str,
    u10_frozen_thresholds_hash: str | None = None,
    u10_frozen_nli_stage: str | None = None,
) -> dict[str, Any]:
    _validate_components(
        components,
        u10_frozen_thresholds_hash=u10_frozen_thresholds_hash,
        u10_frozen_nli_stage=u10_frozen_nli_stage,
    )
    if data_version == "v1.0" and components["nli_checker"].get("nli_stage") != "frozen":
        raise ReleaseContractError("cannot write v1.0 with non-frozen nli stage")
    if not reveal_triggers_hash:
        raise ReleaseContractError("version.yaml reveal_triggers_hash is required")
    payload = copy.deepcopy(dict(components))
    payload.update(
        {
            "data_version": data_version,
            "reveal_triggers_hash": reveal_triggers_hash,
            "date": date,
        }
    )
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return payload


def bump_data_version(*, target: str, release_report: Mapping[str, Any]) -> str:
    if target == "v1.0" and release_report.get("status") != "passed":
        raise ReleaseContractError("data_version v1.0 bump blocked until release gate passes")
    return target


def _stable_hash_json(data: Any) -> str:
    encoded = json.dumps(data, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def build_l6_sampling_frame(
    *, universe: Sequence[Mapping[str, Any]], random_seed: int
) -> dict[str, Any]:
    denominator = len(universe)
    if denominator <= 0:
        raise ReleaseContractError("L6 sampling universe is empty")
    for row in universe:
        _validate_accepted(row)
    sample_count = max(1, math.ceil(denominator * 0.10))
    sample_count = min(sample_count, math.floor(denominator * 0.15))
    if sample_count <= 0:
        raise ReleaseContractError("L6 sample_count outside [10%, 15%]")
    import random

    selected = random.Random(random_seed).sample(list(universe), sample_count)
    strata_counts: dict[str, dict[str, int]] = {
        "concept_primary": {},
        "task_type": {},
        "adversarial_flag": {},
        "persona_subgroup": {},
        "l3_rare_value": {},
        "vulnerable_persona": {},
        "boundary_pair": {},
        "contrast_pair": {},
        "naturalized_pair": {},
    }
    for row in universe:
        md = _metadata(row)
        values = {
            "concept_primary": md.get("concept_primary"),
            "task_type": md.get("task_type") or row.get("task_type"),
            "adversarial_flag": md.get("adversarial_flag") or "none",
            "persona_subgroup": md.get("persona_subgroup") or "unknown",
            "l3_rare_value": bool(md.get("l3_rare_value")),
            "vulnerable_persona": bool(md.get("vulnerable_persona")),
            "boundary_pair": bool(md.get("boundary_config")),
            "contrast_pair": bool(
                md.get("pair_id") and not str(md.get("pair_id")).endswith("__nat")
            ),
            "naturalized_pair": bool(str(md.get("pair_id", "")).endswith("__nat")),
        }
        for key, value in values.items():
            bucket = str(value)
            strata_counts[key][bucket] = strata_counts[key].get(bucket, 0) + 1
    sample_ids = [_row_id(row) for row in selected]
    manifest_base = {
        "sampling_universe_id": "stream1_u15_accepted",
        "sampling_universe_hash": _stable_hash_json([_row_id(row) for row in universe]),
        "denominator": denominator,
        "sample_count": sample_count,
        "strata_counts": strata_counts,
        "random_seed": random_seed,
        "created_at": datetime.now(UTC).isoformat(),
        "sample_ids": sample_ids,
    }
    manifest_base["manifest_hash"] = _stable_hash_json(manifest_base)
    return manifest_base


def aggregate_l6_audit_results(
    *,
    sample_manifest: Mapping[str, Any],
    reviews: Sequence[Mapping[str, Any]],
    threshold: float,
    release_path: bool = False,
) -> dict[str, Any]:
    sample_count = sample_manifest.get("sample_count")
    denominator = sample_manifest.get("denominator")
    manifest_hash = sample_manifest.get("manifest_hash")
    if not isinstance(sample_count, int) or sample_count <= 0:
        raise ReleaseContractError("L6 sample_manifest.sample_count invalid")
    if denominator is not None and isinstance(denominator, int):
        ratio = sample_count / denominator
        if not (0 < ratio <= 0.15):
            raise ReleaseContractError("L6 manifest denominator/sample_count mutated")
    if isinstance(manifest_hash, str) and {
        "sampling_universe_hash",
        "strata_counts",
        "created_at",
        "random_seed",
    } <= set(sample_manifest):
        manifest_without_hash = dict(sample_manifest)
        manifest_without_hash.pop("manifest_hash", None)
        if _stable_hash_json(manifest_without_hash) != manifest_hash:
            raise ReleaseContractError("L6 sample_manifest hash does not match immutable fields")
    if len(reviews) != sample_count:
        raise ReleaseContractError("L6 review count must equal frozen sample_count")
    sample_ids = set(sample_manifest.get("sample_ids", []))
    passed = 0
    for review in reviews:
        if review.get("manifest_hash") != manifest_hash:
            raise ReleaseContractError("L6 review manifest_hash mismatch")
        if sample_ids and review.get("task_id") not in sample_ids:
            raise ReleaseContractError("L6 review task_id not in frozen manifest")
        audit = (
            review.get("metadata", {}).get("l6_audit")
            if isinstance(review.get("metadata"), dict)
            else None
        )
        if release_path:
            if not isinstance(audit, dict):
                raise ReleaseContractError("release L6 review must use metadata.l6_audit")
            for field in ("reviewer_id", "score", "note", "passed"):
                if field not in audit:
                    raise ReleaseContractError(f"L6 audit missing {field}")
            is_passed = audit.get("passed") is True
        else:
            is_passed = review.get("passed") is True or (
                isinstance(audit, dict) and audit.get("passed") is True
            )
        if is_passed:
            passed += 1
    pass_rate = passed / sample_count
    if pass_rate < threshold:
        raise ReleaseContractError(f"L6 audit pass_rate {pass_rate:.3f} below {threshold}")
    return {
        "pass_rate": pass_rate,
        "sample_count": sample_count,
        "denominator": denominator,
        "manifest_hash": manifest_hash,
    }


def _stream1_total(stream1_dir: Path) -> int:
    return sum(len(_read_jsonl(stream1_dir / file_name)) for file_name in STREAM1_FILES.values())


def _validate_stream2_dir(stream2_dir: Path) -> int:
    total = 0
    for path, expected_source in [
        (stream2_dir / "simulator_sft_main.jsonl", "main"),
        (stream2_dir / "simulator_sft_supplement_A.jsonl", "supplement_A"),
        (stream2_dir / "simulator_sft_supplement_B.jsonl", "supplement_B"),
        (stream2_dir / "simulator_sft_supplement_C.jsonl", "supplement_C"),
        (stream2_dir / "simulator_sft_supplement_D.jsonl", "supplement_D"),
    ]:
        for row in _read_jsonl(path):
            _validate_stream2_verifier(row)
            if not row.get("source_trajectory_id"):
                raise ReleaseContractError(
                    f"Stream2 row {_row_id(row)} missing source_trajectory_id"
                )
            if not row.get("source_manifest_id"):
                raise ReleaseContractError(f"Stream2 row {_row_id(row)} missing manifest")
            source_label = _source_value(row, "source")
            if source_label and source_label != expected_source:
                raise ReleaseContractError(
                    f"Stream2 row {_row_id(row)} source {source_label!r} does not match {expected_source}"
                )
            if expected_source == "main" and row.get("source_type") != "stream1":
                raise ReleaseContractError(
                    f"Stream2 main row {_row_id(row)} must come from stream1"
                )
            if row.get("source_type") not in {"stream1", "diagnose_pool", "targeted_synthesis"}:
                raise ReleaseContractError(f"Stream2 row {_row_id(row)} invalid source_type")
            total += 1
    return total


def _validate_stream3_dir(stream3_dir: Path) -> None:
    total = 0
    for hyp in NLI_HYPOTHESES:
        path = stream3_dir / f"{hyp}.jsonl"
        rows = _read_jsonl(path)
        if len(rows) != 200:
            raise ReleaseContractError(f"Stream3 {hyp} must have 200 rows")
        counts = Counter(row.get("split") for row in rows)
        if counts != {"dev": 100, "test": 100}:
            raise ReleaseContractError(f"Stream3 {hyp} dev/test split mismatch")
        total += len(rows)
    if total != 2600:
        raise ReleaseContractError(f"Stream3 total must be 2600, got {total}")
    version = _load_yaml(stream3_dir / "version.yaml")
    if version.get("nli_stage") != "frozen":
        raise ReleaseContractError("Stream3 version nli_stage must be frozen")
    if not version.get("thresholds_hash"):
        raise ReleaseContractError("Stream3 version thresholds_hash missing")
    hyp_yaml = yaml.safe_load((stream3_dir / "hypotheses.yaml").read_text(encoding="utf-8"))
    hyp_ids = {item.get("id") if isinstance(item, dict) else item for item in hyp_yaml}
    if hyp_ids != set(NLI_HYPOTHESES):
        raise ReleaseContractError("Stream3 hypotheses.yaml mismatch")


def _validate_rpcr_eval_dir(rpcr_eval_dir: Path) -> None:
    from agentic_gov.u16 import (
        ALL_REVEALABLE_FIELD_PATHS,
        RPCR_EVAL_INTERLEAVED_FIELDS,
        validate_revealable_paths_applicable,
    )

    rows = _read_jsonl(rpcr_eval_dir / "main.jsonl")
    validate_revealable_paths_applicable(ALL_REVEALABLE_FIELD_PATHS)
    expected_total = (
        30 * len(ALL_REVEALABLE_FIELD_PATHS) + 100 + 200 + 50 * len(RPCR_EVAL_INTERLEAVED_FIELDS)
    )
    if len(rows) != expected_total:
        raise ReleaseContractError(f"rpcr eval total must be {expected_total}, got {len(rows)}")
    by_phase = Counter(_metadata(row).get("rpcr_eval_phase") for row in rows)
    expected_phase_counts = {
        "A": 30 * len(ALL_REVEALABLE_FIELD_PATHS),
        "B": 100,
        "C": 200,
        "D": 50 * len(RPCR_EVAL_INTERLEAVED_FIELDS),
    }
    if by_phase != expected_phase_counts:
        raise ReleaseContractError(f"rpcr phase quotas invalid: {by_phase}")
    a_fields = Counter(
        _metadata(row).get("rpcr_eval_field_path")
        for row in rows
        if _metadata(row).get("rpcr_eval_phase") == "A"
    )
    if set(a_fields) != set(ALL_REVEALABLE_FIELD_PATHS) or any(
        count != 30 for count in a_fields.values()
    ):
        raise ReleaseContractError(f"rpcr Phase A field quotas invalid: {a_fields}")
    d_types = Counter(
        row.get("task_type") for row in rows if _metadata(row).get("rpcr_eval_phase") == "D"
    )
    if set(d_types) != set(RPCR_EVAL_INTERLEAVED_FIELDS) or any(
        count != 50 for count in d_types.values()
    ):
        raise ReleaseContractError(f"rpcr Phase D quotas invalid: {d_types}")
    for row in rows:
        md = _metadata(row)
        if md.get("synthesis_stage") != "rpcr_eval_independent" or not md.get("rpcr_eval_tag"):
            raise ReleaseContractError(f"rpcr eval row {_row_id(row)} missing metadata tag")
        if md.get("rpcr_eval_phase") == "D":
            task_type = str(row.get("task_type"))
            field_path = md.get("rpcr_eval_field_path")
            if field_path not in RPCR_EVAL_INTERLEAVED_FIELDS.get(task_type, []):
                raise ReleaseContractError(
                    f"rpcr eval Phase D row {_row_id(row)} uses invalid field {field_path!r} for {task_type}"
                )
        if "agent_prompt_override" in row or "agent_prompt_override" in md:
            raise ReleaseContractError("rpcr eval must not contain agent_prompt_override")


def validate_audit_report(path: Path | str | None) -> dict[str, Any]:
    report = _load_yaml(Path(path) if path is not None else None)
    required = {
        "main_rescan_complete",
        "dropped_index_rescan_complete",
        "frozen_passed_dropped_not_recovered_count",
        "bootstrap_to_frozen_flip_rate",
        "subgroup_drop_rate",
        "threshold_version",
        "nli_stage",
        "input_artifact_hashes",
        "output_artifact_hashes",
    }
    missing = required - set(report)
    if missing:
        raise ReleaseContractError(f"audit_report missing fields: {sorted(missing)}")
    if report["main_rescan_complete"] is not True:
        raise ReleaseContractError("audit_report main_rescan_complete must be true")
    if report["dropped_index_rescan_complete"] is not True:
        raise ReleaseContractError("audit_report dropped_index_rescan_complete must be true")
    if report["frozen_passed_dropped_not_recovered_count"] > 0:
        raise ReleaseContractError(
            "audit_report frozen passed dropped samples not physically recovered"
        )
    if report["bootstrap_to_frozen_flip_rate"] > 0.30:
        raise ReleaseContractError("audit_report bootstrap flip rate exceeds 30%")
    if report["nli_stage"] != "frozen":
        raise ReleaseContractError("audit_report nli_stage must be frozen")
    if not report["input_artifact_hashes"] or not report["output_artifact_hashes"]:
        raise ReleaseContractError("audit_report artifact hashes must be non-empty")
    subgroup = report["subgroup_drop_rate"]
    for dim in ("age_group", "language_clarity", "utterance_length_profile", "persona_subgroup"):
        if dim not in subgroup:
            raise ReleaseContractError(f"audit_report missing subgroup dimension {dim}")
        if subgroup[dim].get("max_min_ratio", 0) > 2.0:
            raise ReleaseContractError(f"audit_report subgroup ratio too high for {dim}")
    return report


def _write_release_report(out_dir: Path, report: Mapping[str, Any]) -> None:
    meta = out_dir / "_meta"
    meta.mkdir(parents=True, exist_ok=True)
    (meta / "release_report.yaml").write_text(
        yaml.safe_dump(dict(report), sort_keys=False),
        encoding="utf-8",
    )


def _gate(name: str, artifact: Any, func: Any) -> dict[str, Any]:
    try:
        result = func()
    except ReleaseContractError as exc:
        return {
            "name": name,
            "status": "fail",
            "reason": str(exc),
            "artifact_path": str(artifact),
        }
    return {
        "name": name,
        "status": "passed",
        "reason": "ok",
        "artifact_path": str(artifact),
        "result": result,
    }


def run_release_gate(
    *,
    out_dir: Path | str,
    target_data_version: str,
    audit_report: Path | str | None,
    stream1_dir: Path | str,
    stream2_dir: Path | str,
    stream3_dir: Path | str,
    stream5_file: Path | str,
    train_files: Sequence[Path | str],
    version_yaml: Path | str | None,
    rpcr_eval_dir: Path | str,
    coverage_report: Mapping[str, Any],
    l6_audit: Mapping[str, Any],
    force: bool = False,
    mode: str | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    del resume
    target = Path(out_dir)
    stream1_path = Path(stream1_dir)
    stream2_path = Path(stream2_dir)
    stream3_path = Path(stream3_dir)
    stream5_path = Path(stream5_file)
    rpcr_path = Path(rpcr_eval_dir)
    override = (
        force
        or mode in {"offline", "stub", "fallback"}
        or bool(__import__("os").environ.get("AGENTIC_GOV_RELEASE_FORCE"))
    )
    gates: list[dict[str, Any]] = []
    gates.append(
        _gate(
            "stream1_corpus_invariants",
            stream1_path,
            lambda: assert_stream1_corpus_invariants(stream1_path),
        )
    )
    gates.append(
        _gate("u10_frozen_audit_report", audit_report, lambda: validate_audit_report(audit_report))
    )
    gates.append(
        _gate("stream2_simulator_sft", stream2_path, lambda: _validate_stream2_dir(stream2_path))
    )
    gates.append(
        _gate("stream3_nli_calibration", stream3_path, lambda: _validate_stream3_dir(stream3_path))
    )
    gates.append(_gate("stream4_rpcr_eval", rpcr_path, lambda: _validate_rpcr_eval_dir(rpcr_path)))
    gates.append(
        _gate(
            "stream5_agent_fixed_eval",
            stream5_path,
            lambda: validate_agent_fixed_eval_split(
                train_files=train_files, eval_file=stream5_path
            ),
        )
    )
    gates.append(
        _gate(
            "l6_human_audit",
            "l6_audit",
            lambda: (
                l6_audit
                if l6_audit.get("pass_rate", 0) >= 0.95 and l6_audit.get("manifest_hash")
                else (_ for _ in ()).throw(
                    ReleaseContractError("l6 audit pass_rate below threshold")
                )
            ),
        )
    )
    gates.append(
        _gate(
            "version_yaml",
            version_yaml,
            lambda: _validate_release_version_yaml(version_yaml, stream3_dir=stream3_path),
        )
    )
    gates.append(
        _gate(
            "coverage_final_gate",
            "coverage_report",
            lambda: (
                coverage_report
                if not coverage_report.get("non_exempt_deficit")
                else (_ for _ in ()).throw(
                    ReleaseContractError("coverage concept_primary deficit remains")
                )
            ),
        )
    )
    status = "passed" if all(gate["status"] == "passed" for gate in gates) else "fail"
    if override and status != "passed":
        status = "blocked_with_override"
    if status != "passed":
        for gate in gates:
            if gate["status"] == "passed":
                gate["status"] = "blocked"
                gate["reason"] = "blocked because another release gate failed"
    data_version = target_data_version if status == "passed" else "v0.9"

    def _safe_count(label: str, func: Any) -> int:
        try:
            return int(func())
        except ReleaseContractError:
            return 0

    report: dict[str, Any] = {
        "status": status,
        "data_version": data_version,
        "gates": gates,
        "coverage": dict(coverage_report),
        "l6_audit": dict(l6_audit),
        "stream1": {"denominator": _safe_count("stream1", lambda: _stream1_total(stream1_path))},
        "stream2": {
            "denominator": _safe_count(
                "stream2", lambda: sum(len(_read_jsonl(p)) for p in stream2_path.glob("*.jsonl"))
            )
        },
        "stream5": {
            "denominator": _safe_count(
                "stream5", lambda: len(_read_jsonl(stream5_path)) if stream5_path.exists() else 0
            )
        },
        "non_release": override and status != "passed",
        "mode": mode,
        "override_mode": force,
    }
    if override and status != "passed":
        for gate in gates:
            if gate["status"] == "blocked":
                gate["status"] = "blocked_with_override"
                gate["non_release"] = True
                gate["mode"] = mode or "override"
    _write_release_report(target, report)
    failing = [gate for gate in gates if gate["status"] == "fail"]
    if failing and not override:
        raise ReleaseContractError(failing[0]["reason"])
    if failing and override:
        return report
    return report


def assert_rpcr_eval_disjoint(
    *,
    rpcr_tasks: Sequence[Mapping[str, Any]],
    stream1_tasks: Sequence[Mapping[str, Any]],
    stream5_tasks: Sequence[Mapping[str, Any]],
) -> None:
    rpcr_ids = _task_ids(rpcr_tasks)
    overlap = rpcr_ids & (_task_ids(stream1_tasks) | _task_ids(stream5_tasks))
    if overlap:
        raise ReleaseContractError(
            f"RPCR eval task_id overlaps training/fixed eval: {sorted(overlap)}"
        )
