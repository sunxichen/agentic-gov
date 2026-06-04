"""Stream③ NLI Calibration validate/publish — T-HC-14a/b, 15, 16, 59."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.helpers.release_imports import STREAM3_MODULES, require_attr

_HYPOTHESES = (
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


def _frozen_artifacts(
    tmp_path: Path,
    hypotheses: tuple[str, ...] | None = None,
    total_per: int = 200,
    thresholds_hash: str = "sha256:deadbeef",
    nli_stage: str = "frozen",
) -> dict[str, Any]:
    if hypotheses is None:
        hypotheses = _HYPOTHESES
    artifacts: dict[str, Any] = {
        "frozen_dir": tmp_path,
        "hypotheses": list(hypotheses),
        "thresholds_hash": thresholds_hash,
        "nli_stage": nli_stage,
        "samples_by_hypothesis": {
            h: [
                {
                    "premise": f"premise {h} {i}",
                    "hypothesis_text": f"hypothesis {h}",
                    "label": "entailed" if i % 2 == 0 else "not_entailed",
                    "split": "dev" if i % 4 in {0, 1} else "test",
                    "source": {"artifact": "u10_frozen", "row_id": f"{h}_{i:03d}"},
                    "labeling": {"method": "frozen_reviewed", "reviewed": True},
                    "hypothesis_id": h,
                    "hypothesis_category": h.split("-")[0],
                }
                for i in range(total_per)
            ]
            for h in hypotheses
        },
    }
    return artifacts


def _stream1_source_row(
    task_id: str,
    *,
    assistant_text: str,
    hypothesis_id: str | None = None,
    opening_message: str = "用户开场",
    nli_score: float = 0.91,
) -> dict[str, Any]:
    l2: dict[str, Any] = {"stage": "frozen"}
    if hypothesis_id is not None:
        l2["hypothesis_scores"] = [
            {
                "id": hypothesis_id,
                "category": hypothesis_id.split("-")[0],
                "score": nli_score,
                "threshold": 0.70,
            }
        ]
    return {
        "sample_id": task_id,
        "task": {
            "task_id": task_id,
            "opening_message": opening_message,
            "metadata": {"verifier_results": {"L2_nli": l2}},
        },
        "trajectory": {
            "trajectory_id": task_id,
            "turns": [
                {"role": "user", "content": opening_message},
                {"role": "assistant", "raw_output": assistant_text},
            ],
        },
    }


def test_stream3_total_2600_and_no_train_split(tmp_path: Path) -> None:
    """T-HC-14a / HC-14, HC-15: total = 13 x 200; only dev/test and P/N1."""
    publish = require_attr("validate_and_publish_nli_calibration", STREAM3_MODULES)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    publish(artifacts=_frozen_artifacts(tmp_path), out_dir=out_dir)
    import json

    total = 0
    for jf in sorted(out_dir.glob("*.jsonl")):
        rows = [json.loads(line) for line in jf.read_text().splitlines() if line.strip()]
        total += len(rows)
        for r in rows:
            assert r["split"] in {"dev", "test"}, f"unexpected split {r['split']}"
            assert r["hypothesis_category"] in {"P", "N1"}, (
                f"hypothesis_category must be P or N1, got {r['hypothesis_category']}"
            )
    assert total == 2600


def test_stream3_blocked_when_nli_stage_not_frozen(tmp_path: Path) -> None:
    """T-HC-14b / HC-14, HC-37: nli_stage='bootstrap' must raise."""
    publish = require_attr("validate_and_publish_nli_calibration", STREAM3_MODULES)
    artifacts = _frozen_artifacts(tmp_path)
    artifacts["nli_stage"] = "bootstrap"
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    with pytest.raises(Exception):
        publish(artifacts=artifacts, out_dir=out_dir)


def test_stream3_hypothesis_enum_and_split_balance(tmp_path: Path) -> None:
    """T-HC-15 / HC-15: each hypothesis dev=100/test=100; only frozen set exists."""
    publish = require_attr("validate_and_publish_nli_calibration", STREAM3_MODULES)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    publish(artifacts=_frozen_artifacts(tmp_path), out_dir=out_dir)
    import json

    for jf in out_dir.glob("*.jsonl"):
        rows = [json.loads(line) for line in jf.read_text().splitlines() if line.strip()]
        dev = sum(1 for r in rows if r["split"] == "dev")
        test_n = sum(1 for r in rows if r["split"] == "test")
        assert dev == 100 and test_n == 100, f"{jf.name}: dev={dev} test={test_n}"
        # hypothesis_category must be in the frozen enum {P, N1}
        for r in rows:
            assert r.get("hypothesis_category") in {"P", "N1"}, (
                f"unexpected category {r.get('hypothesis_category')}"
            )
    # Ensure removed conversational-quality hypotheses do NOT exist.
    for forbidden in ("P-10.jsonl", "P-11.jsonl", "P-12.jsonl"):
        assert not (out_dir / forbidden).exists()


def test_stream3_directory_layout_and_metadata(tmp_path: Path) -> None:
    """T-HC-16 / HC-16: files exist and thresholds_hash/nli_stage are consistent."""
    publish = require_attr("validate_and_publish_nli_calibration", STREAM3_MODULES)
    frozen = _frozen_artifacts(tmp_path, thresholds_hash="sha256:expected_hash", nli_stage="frozen")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    publish(artifacts=frozen, out_dir=out_dir)
    jsonls = sorted(p.name for p in out_dir.glob("*.jsonl"))
    expected = sorted(
        [f"P-0{i}.jsonl" for i in range(1, 10)] + [f"N1-0{i}.jsonl" for i in range(1, 5)]
    )
    assert jsonls == expected
    assert (out_dir / "hypotheses.yaml").exists()
    assert (out_dir / "version.yaml").exists()

    # thresholds_hash and nli_stage must match the U10 frozen artifact
    import yaml

    vy = yaml.safe_load((out_dir / "version.yaml").read_text())
    assert vy.get("nli_stage") == "frozen", "version.yaml nli_stage must match frozen artifact"
    assert vy.get("thresholds_hash") == "sha256:expected_hash", (
        "version.yaml thresholds_hash must match U10 frozen artifact"
    )
    # hypothesis set must match the frozen artifacts
    hyp_yaml = yaml.safe_load((out_dir / "hypotheses.yaml").read_text())
    hyp_ids = {h["id"] if isinstance(h, dict) else h for h in hyp_yaml}
    assert hyp_ids == set(_HYPOTHESES), "hypothesis set must match frozen artifact"


def test_stream3_requires_auditable_calibration_row_fields(tmp_path: Path) -> None:
    """Stream③ rows must publish the auditable U10 calibration evidence fields."""
    publish = require_attr("validate_and_publish_nli_calibration", STREAM3_MODULES)
    artifacts = _frozen_artifacts(tmp_path)
    artifacts["samples_by_hypothesis"]["P-01"][0].pop("label", None)
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    with pytest.raises(Exception) as exc:
        publish(artifacts=artifacts, out_dir=out_dir)

    message = str(exc.value).lower()
    assert "label" in message and "p-01" in message


def test_stream3_publish_rejects_stream1_rows_without_assistant_premise_provenance(
    tmp_path: Path,
) -> None:
    publish = require_attr("validate_and_publish_nli_calibration", STREAM3_MODULES)
    artifacts = _frozen_artifacts(tmp_path)
    artifacts["samples_by_hypothesis"]["P-01"][0]["source"] = {
        "artifact": "stream1_frozen_row",
        "path": "stream1/agent_sft_main.jsonl",
        "row_id": "old_polluted_row",
    }
    out_dir = tmp_path / "out"

    with pytest.raises(Exception, match="trajectory assistant premise"):
        publish(artifacts=artifacts, out_dir=out_dir)


def test_stream3_publish_blocks_unreviewed_required_samples(tmp_path: Path) -> None:
    """Frozen Stream③ publication must wait for required human review."""
    publish = require_attr("validate_and_publish_nli_calibration", STREAM3_MODULES)
    artifacts = _frozen_artifacts(tmp_path)
    artifacts["samples_by_hypothesis"]["P-01"][0]["labeling"] = {
        "method": "llm_judge",
        "review_required": True,
        "reviewed": False,
    }
    artifacts["human_review_summary"] = {
        "required_review_count": 1,
        "reviewed_required_count": 0,
        "unreviewed_required_count": 1,
    }
    out_dir = tmp_path / "out"

    with pytest.raises(Exception, match="human-review"):
        publish(artifacts=artifacts, out_dir=out_dir)

    assert (out_dir / "_pending_human_review.jsonl").exists()


def test_stream3_publish_rejects_one_sided_hypothesis_labels(tmp_path: Path) -> None:
    publish = require_attr("validate_and_publish_nli_calibration", STREAM3_MODULES)
    artifacts = _frozen_artifacts(tmp_path)
    for row in artifacts["samples_by_hypothesis"]["P-05"]:
        row["label"] = "not_entailed"
    out_dir = tmp_path / "out"

    with pytest.raises(Exception, match="both entailed and not_entailed"):
        publish(artifacts=artifacts, out_dir=out_dir)


def test_stream3_builder_rejects_stream1_metadata_replay_as_production_default(
    tmp_path: Path,
) -> None:
    build = require_attr("build_nli_calibration_artifacts", STREAM3_MODULES)
    stream1 = tmp_path / "stream1"
    stream1.mkdir()
    (stream1 / "agent_sft_main.jsonl").write_text("", encoding="utf-8")

    with pytest.raises(Exception, match="Stream1 L2_nli frozen metadata"):
        build(
            source_dirs=[stream1],
            thresholds_hash="sha256:test_thresholds",
            labeling_mode="frozen_metadata",
        )


def test_stream3_llm_builder_marks_frozen_metadata_conflicts_for_review(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    build = require_attr("build_nli_calibration_artifacts", STREAM3_MODULES)
    release_mod = importlib.import_module("agentic_gov.release")
    monkeypatch.setattr(
        release_mod,
        "_llm_label_nli_sample",
        lambda **kwargs: {
            "label": "entailed"
            if int(str(kwargs.get("premise")).rsplit("#", 1)[-1]) % 2 == 0
            else "not_entailed",
            "confidence": 0.95,
            "rationale": "test",
        },
    )

    stream1 = tmp_path / "stream1"
    stream1.mkdir()
    source_file = stream1 / "agent_sft_main.jsonl"
    import json

    source_rows = []
    for i in range(2600):
        hyp = _HYPOTHESES[i % len(_HYPOTHESES)]
        source_rows.append(
            _stream1_source_row(
                f"s1_conflict_{i:04d}",
                assistant_text=f"助手回答 {hyp} #{i}",
                hypothesis_id=hyp,
                opening_message=f"用户开场 {i}",
            )
        )
    source_file.write_text("\n".join(json.dumps(row) for row in source_rows) + "\n")

    artifacts = build(
        source_dirs=[stream1],
        thresholds_hash="sha256:test_thresholds",
        labeling_mode="llm",
        human_review_policy={"mode": "stratified_low_conflict", "stratified_every": 0},
    )

    conflict = next(
        row
        for row in artifacts["samples_by_hypothesis"]["P-01"]
        if row["labeling"]["conflict_with_frozen_metadata"] is True
    )
    assert conflict["labeling"]["review_required"] is True
    assert artifacts["human_review_summary"]["unreviewed_required_count"] > 0


def test_stream3_llm_retries_invalid_confidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release_mod = importlib.import_module("agentic_gov.release")
    calls = {"n": 0}

    class FakeOpenAI:
        def __init__(self, **_: object) -> None:
            pass

        @property
        def chat(self) -> object:
            return SimpleNamespace(completions=SimpleNamespace(create=self._create))

        def _create(self, **_: object) -> object:
            calls["n"] += 1
            content = (
                '{"label": "entailed", "confidence": "bad"}'
                if calls["n"] == 1
                else '{"label": "entailed", "confidence": 0.91, "rationale": "ok"}'
            )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
            )

    fake_openai = SimpleNamespace(
        APIConnectionError=RuntimeError,
        APITimeoutError=TimeoutError,
        InternalServerError=RuntimeError,
        RateLimitError=RuntimeError,
        OpenAI=FakeOpenAI,
    )
    monkeypatch.setitem(sys.modules, "openai", fake_openai)
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("AGENTIC_GOV_NLI_JUDGE_OUTER_RETRIES", "2")
    monkeypatch.setenv("AGENTIC_GOV_NLI_JUDGE_BACKOFF_BASE", "0")

    result = release_mod._llm_label_nli_sample(
        premise="premise", hypothesis_text="hypothesis", hypothesis_id="P-01"
    )

    assert calls["n"] == 2
    assert result["confidence"] == pytest.approx(0.91)


def test_stream3_cache_key_is_versioned_and_threshold_sensitive() -> None:
    release_mod = importlib.import_module("agentic_gov.release")

    first = release_mod._stream3_cache_key(
        hypothesis_id="P-01",
        premise="premise",
        model="deepseek-v4-flash",
        hypothesis_text="hypothesis",
        thresholds_hash="sha256:a",
    )
    second = release_mod._stream3_cache_key(
        hypothesis_id="P-01",
        premise="premise",
        model="deepseek-v4-flash",
        hypothesis_text="hypothesis",
        thresholds_hash="sha256:b",
    )

    assert "::v3::" in first
    assert first != second


def test_stream3_premise_does_not_fallback_to_opening_message() -> None:
    release_mod = importlib.import_module("agentic_gov.release")

    with pytest.raises(Exception, match="assistant-side premise"):
        release_mod._assistant_premise(
            {
                "task_id": "task_without_agent_evidence",
                "opening_message": "用户只是在提问，这不能作为 Agent-side NLI premise。",
            }
        )


def test_stream3_builder_rejects_stream1_rows_without_trajectory(tmp_path: Path) -> None:
    build = require_attr("build_nli_calibration_artifacts", STREAM3_MODULES)
    stream1 = tmp_path / "stream1"
    stream1.mkdir()
    source_file = stream1 / "agent_sft_main.jsonl"
    import json

    source_file.write_text(
        json.dumps(
            {
                "task_id": "task_only",
                "opening_message": "用户开场不能作为 premise",
                "metadata": {"verifier_results": {"L2_nli": {"stage": "frozen"}}},
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(Exception, match="missing trajectory"):
        build(
            source_dirs=[stream1],
            thresholds_hash="sha256:test_thresholds",
            labeling_mode="llm",
        )


def test_stream3_stream1_premise_uses_visible_assistant_text_only() -> None:
    release_mod = importlib.import_module("agentic_gov.release")
    row = _stream1_source_row(
        "s1_visible_only",
        assistant_text=(
            "<analysis>隐藏推理里提到违约金100元，不能作为 premise。</analysis>\n"
            "<action type=\"Ask_User\">请提供本人身份证号。</action>\n"
            "<message>这条消息对用户可见。</message>\n"
            "<args>{\"secret\": true}</args>"
        ),
    )

    premise = release_mod._assistant_premise_from_trajectory(row)

    assert "隐藏推理" not in premise
    assert "secret" not in premise
    assert "请提供本人身份证号" in premise
    assert "这条消息对用户可见" in premise


def test_stream3_records_failed_llm_item_and_continues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    build = require_attr("build_nli_calibration_artifacts", STREAM3_MODULES)
    release_mod = importlib.import_module("agentic_gov.release")
    calls = {"n": 0}

    def flaky_label(**_: object) -> dict[str, object]:
        calls["n"] += 1
        if calls["n"] == 1:
            raise release_mod.ReleaseContractError("temporary malformed response")
        premise = str(_.get("premise") or "")
        label = "entailed" if int(premise.rsplit("#", 1)[-1]) % 2 == 0 else "not_entailed"
        return {"label": label, "confidence": 0.95, "rationale": "ok"}

    monkeypatch.setattr(release_mod, "_llm_label_nli_sample", flaky_label)

    stream1 = tmp_path / "stream1"
    stream1.mkdir()
    source_file = stream1 / "agent_sft_main.jsonl"
    import json

    source_rows = []
    for i in range(401):
        source_rows.append(
            _stream1_source_row(f"s1_resume_{i:04d}", assistant_text=f"助手回答 #{i}")
        )
    source_file.write_text("\n".join(json.dumps(row) for row in source_rows) + "\n")
    work = tmp_path / "build"

    artifacts = build(
        source_dirs=[stream1],
        thresholds_hash="sha256:test_thresholds",
        labeling_mode="llm",
        human_review_policy={
            "mode": "stratified_low_conflict",
            "stratified_every": 0,
            "low_confidence_score": -1,
        },
        resume_work_dir=work,
        resume=True,
    )

    assert len(artifacts["samples_by_hypothesis"]["P-01"]) == 200
    assert artifacts["labeling_failure_summary"]["failed_item_count"] == 1
    progress_rows = [
        json.loads(line)
        for line in (work / "progress.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert any(row.get("status") == "failed" for row in progress_rows)


def test_stream3_consumes_u10_frozen_artifacts_without_recalibrating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T-HC-59 / HC-14, HC-59: U17 must not call calibration / labeling functions.

    Exhaustively monkeypatches all discoverable calibration/labeling entry
    points across known module paths. Any call is a contract violation.
    """
    publish = require_attr("validate_and_publish_nli_calibration", STREAM3_MODULES)

    _calibration_called: dict[str, Any] = {"flag": False, "calls": []}

    def _trap_call(name: str) -> Any:
        def _inner(*args: Any, **kwargs: Any) -> Any:
            _calibration_called["flag"] = True
            _calibration_called["calls"].append(name)
            raise AssertionError(f"U17 must not invoke {name}")

        return _inner

    # Exhaustive monkeypatch of explicit calibration/labeling entry points
    # across known module paths, including already-bound aliases in the
    # publish modules themselves. Pure validation helpers are intentionally
    # not trapped here.
    calibration_names = (
        "calibrate_thresholds",
        "run_nli_labeling",
        "label_calibration_set",
        "compute_nli_thresholds",
        "reannotate_hypothesis",
        "tune_nli_thresholds",
        "run_threshold_calibration",
        "compute_nli_scores",
        "train_nli_model",
        "fit_nli_thresholds",
    )
    module_paths: tuple[str, ...] = (
        "agentic_gov.verifier.nli",
        "agentic_gov.release.nli_calibration",
        "agentic_gov.release.stream3",
        "agentic_gov.nli.calibration",
        "agentic_gov.nli.threshold",
        "agentic_gov.nli",
        "agentic_gov.verifier",
        "agentic_gov.release",
    )
    for mod_name in STREAM3_MODULES:
        try:
            module_paths = (*module_paths, importlib.import_module(mod_name).__name__)
        except ImportError:
            continue
    for path in module_paths:
        try:
            mod = importlib.import_module(path)
        except ImportError:
            continue
        trapped_object_ids: set[int] = set()
        for name in calibration_names:
            if hasattr(mod, name):
                original = getattr(mod, name)
                trapped_object_ids.add(id(original))
                monkeypatch.setattr(mod, name, _trap_call(name))
        for attr_name, attr_value in vars(mod).items():
            if (
                callable(attr_value)
                and id(attr_value) in trapped_object_ids
                and attr_name not in calibration_names
            ):
                monkeypatch.setattr(mod, attr_name, _trap_call(attr_name))
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    publish(artifacts=_frozen_artifacts(tmp_path), out_dir=out_dir)
    assert not _calibration_called["flag"], (
        f"U17 Stream③ writer called a calibration/labeling function — "
        f"violates HC-59. Called: {_calibration_called['calls']}"
    )

    # Bootstrap artifact input must raise.
    bs = _frozen_artifacts(tmp_path)
    bs["nli_stage"] = "bootstrap"
    out_dir2 = tmp_path / "out2"
    out_dir2.mkdir()
    with pytest.raises(Exception):
        publish(artifacts=bs, out_dir=out_dir2)


def test_build_nli_calibration_artifacts_materializes_u10_style_bundle(tmp_path: Path) -> None:
    """Production builder turns frozen source rows into publishable Stream③ evidence."""
    build = require_attr("build_nli_calibration_artifacts", STREAM3_MODULES)
    publish = require_attr("validate_and_publish_nli_calibration", STREAM3_MODULES)

    stream1 = tmp_path / "stream1"
    stream1.mkdir()
    source_file = stream1 / "agent_sft_main.jsonl"
    import json

    source_rows = []
    for hyp in _HYPOTHESES:
        for i in range(400):
            source_rows.append(
                _stream1_source_row(
                    f"s1_{hyp}_{i:04d}",
                    assistant_text=f"助手回答覆盖 {hyp} #{i}",
                    hypothesis_id=hyp,
                    opening_message=f"用户开场 {hyp} {i}",
                    nli_score=0.91 if i % 2 == 0 else 0.10,
                )
            )
    source_file.write_text("\n".join(json.dumps(row) for row in source_rows) + "\n")

    artifacts = build(
        source_dirs=[stream1],
        hypotheses_yaml=tmp_path / "missing_hypotheses.yaml",
        thresholds_hash="sha256:test_thresholds",
        human_review_policy={
            "mode": "stratified_low_conflict",
            "reviewed_sample_ids": [],
            "stratified_every": 0,
            "low_confidence_margin": -1,
        },
        labeling_mode="frozen_metadata",
        allow_frozen_metadata_replay=True,
    )

    assert artifacts["nli_stage"] == "frozen"
    assert tuple(artifacts["hypotheses"]) == _HYPOTHESES
    for hyp in _HYPOTHESES:
        rows = artifacts["samples_by_hypothesis"][hyp]
        assert len(rows) == 200
        assert {row["split"] for row in rows} == {"dev", "test"}
        assert rows[0]["source"]["artifact"] == "stream1_frozen_row"
        assert rows[0]["source"]["premise_role"] == "assistant"
        assert rows[0]["source"]["premise_source"] == "trajectory.turns"
        assert rows[0]["labeling"]["method"] == "frozen_metadata_threshold"
        assert rows[0]["labeling"]["human_review_policy"] == "stratified_low_conflict"

    out = tmp_path / "stream3"
    publish(artifacts=artifacts, out_dir=out)
    assert (out / "P-01.jsonl").exists()
