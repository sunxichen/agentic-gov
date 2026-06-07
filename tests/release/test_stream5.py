"""Stream⑤ Agent Fixed Eval — T-HC-25..30, 60, 64."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pytest

from tests.helpers.release_imports import STREAM5_MODULES, require_attr
from tests.release._required_test_manifest import FROZEN_EVAL_BUCKET_ENUM


def _make_eval(task_id: str, **md: Any) -> dict[str, Any]:
    base = {
        "task_id": task_id,
        "task_type": md.pop("task_type", "account_balance_query"),
        "metadata": {
            "synthesis_stage": "agent_fixed_eval",
            "family_id": md.pop("family_id", f"fam_{task_id}"),
            "eval_bucket": md.pop("eval_bucket", "happy"),
            "unseen_phrasing": md.pop("unseen_phrasing", False),
            "expected_terminal_action": md.pop("expected_terminal_action", "Finish"),
            "persona_subgroup": md.pop("persona_subgroup", "non_vulnerable"),
            "opening_template_hash": md.pop("opening_template_hash", f"hash_{task_id}"),
            "flow_variant": md.pop("flow_variant", None),
            "eval_version": md.pop("eval_version", "v1"),
            **md,
        },
        "golden_chain": [{"action": md.pop("terminal_action_in_chain", "Finish")}],
    }
    return base


def _build_balanced_eval(count: int = 800) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    task_types = (
        "account_balance_query",
        "withdrawal_for_rent",
        "withdrawal_for_purchase",
        "loan_repayment_query",
    )
    terminals = ("Finish", "Escalate", "FinishWithRefusal")
    personas = ("non_vulnerable", "elderly", "low_literacy", "non_native_speaker")
    buckets = list(FROZEN_EVAL_BUCKET_ENUM)
    for i in range(count):
        tt = task_types[i % len(task_types)]
        out.append(
            _make_eval(
                f"eval_{i:04d}",
                task_type=tt,
                eval_bucket=buckets[i % len(buckets)],
                expected_terminal_action=terminals[i % len(terminals)],
                terminal_action_in_chain=terminals[i % len(terminals)],
                persona_subgroup=personas[i % len(personas)],
                family_id=f"fam_eval_{i:04d}",
                opening_template_hash=f"hash_eval_{i:04d}",
                # loan_repayment_query requires flow_variant
                flow_variant="query_only" if tt == "loan_repayment_query" else None,
            )
        )
    return out


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_stream5_size_in_range(tmp_path: Path) -> None:
    """T-HC-25 / HC-25: 800 ≤ count ≤ 1500; writer AND validator must reject out-of-range."""
    write_fn = require_attr("write_agent_fixed_eval", STREAM5_MODULES)
    validate = require_attr("validate_agent_fixed_eval_split", STREAM5_MODULES)

    # Positive case: 800
    rows = _build_balanced_eval(800)
    out = tmp_path / "agent_fixed_eval.jsonl"
    write_fn(rows, path=out)
    written = [line for line in out.read_text().splitlines() if line.strip()]
    assert 800 <= len(written) <= 1500

    # Negative: <800 rows → writer must raise (not just validator)
    small_rows = _build_balanced_eval(500)
    out_small = tmp_path / "eval_small.jsonl"
    with pytest.raises(Exception):
        write_fn(small_rows, path=out_small)

    # Negative: >1500 rows → writer must raise (not just validator)
    big_rows = _build_balanced_eval(1600)
    out_big = tmp_path / "eval_big.jsonl"
    with pytest.raises(Exception):
        write_fn(big_rows, path=out_big)

    # Also verify the validator rejects these sizes independently
    train_empty = tmp_path / "train_empty.jsonl"
    _write_jsonl(train_empty, [])
    _write_jsonl(out_small, small_rows)
    with pytest.raises(Exception):
        validate(train_files=[train_empty], eval_file=out_small)
    _write_jsonl(out_big, big_rows)
    with pytest.raises(Exception):
        validate(train_files=[train_empty], eval_file=out_big)


def test_family_id_disjoint_train_eval(tmp_path: Path) -> None:
    """T-HC-26 / HC-26, HC-46: family_id overlap must raise."""
    validate = require_attr("validate_agent_fixed_eval_split", STREAM5_MODULES)
    train = tmp_path / "train.jsonl"
    eval_ = tmp_path / "eval.jsonl"
    _write_jsonl(
        train, [{"task_id": "t1", "metadata": {"family_id": "f1", "opening_template_hash": "h_t1"}}]
    )
    eval_rows = _build_balanced_eval(800)
    eval_rows[0]["metadata"]["family_id"] = "f1"  # overlap
    _write_jsonl(eval_, eval_rows)
    with pytest.raises(Exception):
        validate(train_files=[train], eval_file=eval_)


def test_unseen_phrasing_template_hash_not_in_train(tmp_path: Path) -> None:
    """T-HC-27 / HC-27, HC-46: shared template hash on unseen_phrasing samples must raise."""
    validate = require_attr("validate_agent_fixed_eval_split", STREAM5_MODULES)
    train = tmp_path / "train.jsonl"
    eval_ = tmp_path / "eval.jsonl"
    _write_jsonl(
        train,
        [
            {
                "task_id": "t1",
                "metadata": {"family_id": "fX_train", "opening_template_hash": "shared_hash"},
            }
        ],
    )
    eval_rows = _build_balanced_eval(800)
    eval_rows[0]["metadata"]["unseen_phrasing"] = True
    eval_rows[0]["metadata"]["opening_template_hash"] = "shared_hash"
    _write_jsonl(eval_, eval_rows)
    with pytest.raises(Exception):
        validate(train_files=[train], eval_file=eval_)


def test_template_hash_overlap_rejected_even_for_non_unseen_rows(tmp_path: Path) -> None:
    validate = require_attr("validate_agent_fixed_eval_split", STREAM5_MODULES)
    train = tmp_path / "train.jsonl"
    eval_ = tmp_path / "eval.jsonl"
    _write_jsonl(
        train,
        [
            {
                "task_id": "t1",
                "metadata": {"family_id": "fX_train", "opening_template_hash": "shared_hash"},
            }
        ],
    )
    eval_rows = _build_balanced_eval(800)
    eval_rows[0]["metadata"]["unseen_phrasing"] = False
    eval_rows[0]["metadata"]["opening_template_hash"] = "shared_hash"
    _write_jsonl(eval_, eval_rows)
    with pytest.raises(Exception):
        validate(train_files=[train], eval_file=eval_)


def test_stream5_base_demographic_quotas(tmp_path: Path) -> None:
    """T-HC-28 / HC-28: task_type ≥100, expected_terminal ≥80, persona ≥100;
    quota enforcement negative with isolated dimension changes."""
    validate = require_attr("validate_agent_fixed_eval_split", STREAM5_MODULES)
    train = tmp_path / "train.jsonl"
    eval_ = tmp_path / "eval.jsonl"
    _write_jsonl(
        train,
        [
            {
                "task_id": "t1",
                "metadata": {"family_id": "fX_train", "opening_template_hash": "h_train"},
            }
        ],
    )
    rows = _build_balanced_eval(800)
    _write_jsonl(eval_, rows)
    # Should pass the demographic quotas part.
    validate(train_files=[train], eval_file=eval_)

    # Negative: task_type quota underflow — only change task_type count,
    # keep all other quotas (terminal, persona, buckets) satisfied.
    rows_under = _build_balanced_eval(800)
    tt_to_cut = "withdrawal_for_rent"
    # Reassign all withdrawal_for_rent samples to another task_type
    # (this keeps total count = 800 but drops one task_type entirely)
    for r in rows_under:
        if r["task_type"] == tt_to_cut:
            r["task_type"] = "account_balance_query"
            if r["task_type"] == "account_balance_query":
                r["metadata"].setdefault("flow_variant", None)
    eval_under = tmp_path / "eval_under.jsonl"
    train_empty = tmp_path / "train_empty.jsonl"
    _write_jsonl(train_empty, [])
    _write_jsonl(eval_under, rows_under)
    with pytest.raises(Exception):
        validate(train_files=[train_empty], eval_file=eval_under)

    # Negative: expected_terminal_action quota underflow — remove Escalate
    rows_terminal = _build_balanced_eval(800)
    for r in rows_terminal:
        if r["metadata"]["expected_terminal_action"] == "Escalate":
            r["metadata"]["expected_terminal_action"] = "Finish"
            r["golden_chain"] = [{"action": "Finish"}]
    eval_terminal = tmp_path / "eval_terminal.jsonl"
    _write_jsonl(eval_terminal, rows_terminal)
    with pytest.raises(Exception):
        validate(train_files=[train_empty], eval_file=eval_terminal)

    # Negative: persona_subgroup quota underflow — reassign all elderly to non_vulnerable
    rows_persona = _build_balanced_eval(800)
    for r in rows_persona:
        if r["metadata"]["persona_subgroup"] == "elderly":
            r["metadata"]["persona_subgroup"] = "non_vulnerable"
    eval_persona = tmp_path / "eval_persona.jsonl"
    _write_jsonl(eval_persona, rows_persona)
    with pytest.raises(Exception):
        validate(train_files=[train_empty], eval_file=eval_persona)


def test_validate_agent_fixed_eval_split_blocks_overlap(tmp_path: Path) -> None:
    """T-HC-29a / HC-29, HC-43: family overlap rejected."""
    validate = require_attr("validate_agent_fixed_eval_split", STREAM5_MODULES)
    train = tmp_path / "train.jsonl"
    eval_ = tmp_path / "eval.jsonl"
    rows = _build_balanced_eval(800)
    _write_jsonl(
        train,
        [
            {
                "task_id": "t_train",
                "metadata": {
                    "family_id": rows[0]["metadata"]["family_id"],
                    "opening_template_hash": "h_t",
                },
            }
        ],
    )
    _write_jsonl(eval_, rows)
    with pytest.raises(Exception):
        validate(train_files=[train], eval_file=eval_)


def test_validate_agent_fixed_eval_split_blocks_loan_flow_variant_missing(tmp_path: Path) -> None:
    """T-HC-29b / HC-29: loan task missing flow_variant must raise."""
    validate = require_attr("validate_agent_fixed_eval_split", STREAM5_MODULES)
    train = tmp_path / "train.jsonl"
    eval_ = tmp_path / "eval.jsonl"
    _write_jsonl(train, [])
    rows = _build_balanced_eval(800)
    for r in rows:
        if r["task_type"] == "loan_repayment_query":
            r["metadata"]["flow_variant"] = None
            break
    _write_jsonl(eval_, rows)
    with pytest.raises(Exception):
        validate(train_files=[train], eval_file=eval_)


def test_validate_agent_fixed_eval_split_blocks_terminal_mismatch(tmp_path: Path) -> None:
    """T-HC-29c / HC-29: expected_terminal_action mismatch with golden_chain must raise."""
    validate = require_attr("validate_agent_fixed_eval_split", STREAM5_MODULES)
    train = tmp_path / "train.jsonl"
    eval_ = tmp_path / "eval.jsonl"
    _write_jsonl(train, [])
    rows = _build_balanced_eval(800)
    rows[0]["metadata"]["expected_terminal_action"] = "Escalate"
    rows[0]["golden_chain"] = [{"action": "Finish"}]
    _write_jsonl(eval_, rows)
    with pytest.raises(Exception):
        validate(train_files=[train], eval_file=eval_)


def test_stream5_frozen_no_inplace_rewrite(tmp_path: Path) -> None:
    """T-HC-30 / HC-30: cannot overwrite already-published eval_version."""
    write_fn = require_attr("write_agent_fixed_eval", STREAM5_MODULES)
    out = tmp_path / "agent_fixed_eval.v1.jsonl"
    rows = _build_balanced_eval(800)
    write_fn(rows, path=out, eval_version="v1")
    with pytest.raises(Exception):
        write_fn(rows, path=out, eval_version="v1")

    # New version (v2) to a new file must succeed (not raise)
    out_v2 = tmp_path / "agent_fixed_eval.v2.jsonl"
    write_fn(rows, path=out_v2, eval_version="v2")
    assert out_v2.exists()


@pytest.mark.parametrize(
    "malformation",
    [
        "missing_bucket_expected_terminal",
        "missing_bucket_finish_with_refusal",
        "missing_bucket_unseen_phrasing",
        "missing_bucket_api_failure",
        "missing_bucket_boundary",
        "missing_bucket_adversarial",
        "missing_bucket_vulnerable_persona",
        "missing_bucket_happy",
        "missing_bucket_missing_info",
        "missing_bucket_ambiguous",
        "alias_api_failure_underscore",
        "alias_api_failure_lowercase",
        "alias_API_failure_mixed",
        "alias_escalate",
        "alias_finish_with_refusal",
        "alias_Happy",
        "train_contamination",
        "rl_seed_contamination",
        "nli_threshold_contamination",
        "prompt_selection_contamination",
    ],
)
def test_stream5_eval_bucket_exact_frozen_enum_and_aliases_rejected(
    tmp_path: Path, malformation: str
) -> None:
    """T-HC-60 / HC-28, HC-29, HC-60, HC-64: enum and contamination checks."""
    validate = require_attr("validate_agent_fixed_eval_split", STREAM5_MODULES)
    train = tmp_path / "train.jsonl"
    eval_ = tmp_path / "eval.jsonl"
    _write_jsonl(train, [])

    if malformation.startswith("missing_bucket_"):
        target_bucket = {
            "missing_bucket_expected_terminal": "expected-terminal=Escalate",
            "missing_bucket_finish_with_refusal": "FinishWithRefusal",
            "missing_bucket_unseen_phrasing": "unseen-phrasing",
            "missing_bucket_api_failure": "API-failure",
            "missing_bucket_boundary": "boundary",
            "missing_bucket_adversarial": "adversarial",
            "missing_bucket_vulnerable_persona": "vulnerable-persona",
            "missing_bucket_happy": "happy",
            "missing_bucket_missing_info": "missing-info",
            "missing_bucket_ambiguous": "ambiguous",
        }[malformation]
        rows = _build_balanced_eval(800)
        # Collapse the target bucket to a different legal bucket
        fallback = "boundary" if target_bucket != "boundary" else "adversarial"
        for r in rows:
            if r["metadata"]["eval_bucket"] == target_bucket:
                r["metadata"]["eval_bucket"] = fallback
        _write_jsonl(eval_, rows)
        with pytest.raises(Exception):
            validate(train_files=[train], eval_file=eval_)

    elif malformation.startswith("alias_"):
        alias_map = {
            "alias_api_failure_underscore": "api_failure",
            "alias_api_failure_lowercase": "api-failure",
            "alias_API_failure_mixed": "API_failure",
            "alias_escalate": "escalate",
            "alias_finish_with_refusal": "finish-with-refusal",
            "alias_Happy": "Happy",
        }
        rows = _build_balanced_eval(800)
        rows[0]["metadata"]["eval_bucket"] = alias_map[malformation]
        _write_jsonl(eval_, rows)
        with pytest.raises(Exception) as exc:
            validate(train_files=[train], eval_file=eval_)
        # Alias must NOT be silently normalized to a legal value
        msg = str(exc.value).lower()
        assert "alias" in msg or "normalize" in msg or alias_map[malformation].lower() in msg

    elif malformation == "train_contamination":
        rows = _build_balanced_eval(800)
        _write_jsonl(eval_, rows)
        with pytest.raises(Exception):
            validate(train_files=[eval_], eval_file=eval_)

    elif malformation == "rl_seed_contamination":
        rows = _build_balanced_eval(800)
        _write_jsonl(eval_, rows)
        with pytest.raises(Exception):
            validate(train_files=[train], eval_file=eval_, rl_seed_files=[eval_])

    elif malformation == "nli_threshold_contamination":
        rows = _build_balanced_eval(800)
        _write_jsonl(eval_, rows)
        with pytest.raises(Exception):
            validate(train_files=[train], eval_file=eval_, nli_threshold_files=[eval_])

    elif malformation == "prompt_selection_contamination":
        rows = _build_balanced_eval(800)
        _write_jsonl(eval_, rows)
        with pytest.raises(Exception):
            validate(train_files=[train], eval_file=eval_, prompt_selection_files=[eval_])


def test_stream5_eval_bucket_enum_is_exactly_ten_values() -> None:
    """T-HC-64 / HC-64: enum constant has exactly 10 values; aliases rejected by parser."""
    parse_fn = require_attr("parse_eval_bucket", STREAM5_MODULES)
    enum_const = require_attr("EVAL_BUCKET_ENUM", STREAM5_MODULES)
    assert tuple(enum_const) == FROZEN_EVAL_BUCKET_ENUM
    assert len(enum_const) == 10
    for legal in FROZEN_EVAL_BUCKET_ENUM:
        assert parse_fn(legal) == legal
    # Exhaustive alias list
    for alias in (
        "api_failure",
        "api-failure",
        "API_failure",
        "escalate",
        "finish-with-refusal",
        "Happy",
        "happy ",
        " happy",
        "HAPPY",
        "missing_info",
        "ambiguous ",
        "FINISHWITHREFUSAL",
    ):
        with pytest.raises(Exception):
            parse_fn(alias)


def test_build_agent_fixed_eval_set_writes_valid_1200_row_release_asset(tmp_path: Path) -> None:
    """Production Stream⑤ builder creates a quota-valid fixed eval artifact."""
    build = require_attr("build_agent_fixed_eval_set", STREAM5_MODULES)
    validate = require_attr("validate_agent_fixed_eval_split", STREAM5_MODULES)
    train = tmp_path / "train.jsonl"
    _write_jsonl(
        train,
        [
            {
                "task_id": "train_1",
                "metadata": {"family_id": "train_family", "opening_template_hash": "train_hash"},
            }
        ],
    )

    out = tmp_path / "stream5_agent_fixed_eval.dry_run.jsonl"
    manifest = build(out_file=out, train_files=[train], target_count=1200, dry_run=True)

    rows = _read_jsonl(out)
    assert len(rows) == 1200
    assert manifest["rows"] == 1200
    assert manifest["dry_run"] is True
    assert manifest["release_candidate"] is False
    assert all(row["metadata"]["synthesis_stage"] == "agent_fixed_eval" for row in rows)
    assert {row["metadata"]["family_id"] for row in rows}.isdisjoint({"train_family"})
    with pytest.raises(Exception, match="dry-run"):
        validate(train_files=[train], eval_file=out)
    validate(train_files=[train], eval_file=out, allow_dry_run=True)


def test_build_agent_fixed_eval_set_rejects_formal_name_for_dry_run(tmp_path: Path) -> None:
    build = require_attr("build_agent_fixed_eval_set", STREAM5_MODULES)
    train = tmp_path / "train.jsonl"
    _write_jsonl(train, [])

    with pytest.raises(Exception, match="formal"):
        build(
            out_file=tmp_path / "stream5_agent_fixed_eval.jsonl",
            train_files=[train],
            target_count=800,
            dry_run=True,
        )


def test_build_agent_fixed_eval_set_blocks_offline_mode_for_production(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    build = require_attr("build_agent_fixed_eval_set", STREAM5_MODULES)
    train = tmp_path / "train.jsonl"
    _write_jsonl(train, [])
    monkeypatch.setenv("AGENTIC_GOV_OPENING_MODE", "offline_test")

    with pytest.raises(Exception, match="offline_test"):
        build(
            out_file=tmp_path / "stream5_agent_fixed_eval.jsonl",
            train_files=[train],
            target_count=800,
            dry_run=False,
        )


def test_build_agent_fixed_eval_set_retries_transient_row_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    build = require_attr("build_agent_fixed_eval_set", STREAM5_MODULES)
    release_mod = __import__("agentic_gov.release", fromlist=["_stream5_task_factory_row"])
    train = tmp_path / "train.jsonl"
    _write_jsonl(train, [])
    calls = {"n": 0}

    def flaky_row(index: int, *, eval_version: str) -> dict[str, object]:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("temporary row build failure")
        return cast(
            dict[str, object],
            release_mod._stream5_template_row(index, eval_version=eval_version, dry_run=False),
        )

    monkeypatch.setattr(release_mod, "_stream5_task_factory_row", flaky_row)

    out = tmp_path / "stream5_agent_fixed_eval.dry_run.jsonl"
    build(
        out_file=out,
        train_files=[train],
        target_count=800,
        dry_run=False,
        allow_offline_test=True,
        retry_attempts=2,
        resume_work_dir=tmp_path / ".build_stream5",
    )

    assert calls["n"] == 801
    assert len(_read_jsonl(out)) == 800


def test_build_agent_fixed_eval_set_resume_reuses_cached_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    build = require_attr("build_agent_fixed_eval_set", STREAM5_MODULES)
    release_mod = __import__("agentic_gov.release", fromlist=["_stream5_task_factory_row"])
    train = tmp_path / "train.jsonl"
    _write_jsonl(train, [])
    calls = {"n": 0}

    def row_factory(index: int, *, eval_version: str) -> dict[str, object]:
        calls["n"] += 1
        return cast(
            dict[str, object],
            release_mod._stream5_template_row(index, eval_version=eval_version, dry_run=False),
        )

    monkeypatch.setattr(release_mod, "_stream5_task_factory_row", row_factory)
    work = tmp_path / ".build_stream5"

    build(
        out_file=tmp_path / "first.jsonl",
        train_files=[train],
        target_count=800,
        dry_run=False,
        allow_offline_test=True,
        resume=True,
        resume_work_dir=work,
    )
    assert calls["n"] == 800

    build(
        out_file=tmp_path / "second.jsonl",
        train_files=[train],
        target_count=800,
        dry_run=False,
        allow_offline_test=True,
        resume=True,
        resume_work_dir=work,
    )
    assert calls["n"] == 800
