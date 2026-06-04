from __future__ import annotations

import io
import json
from pathlib import Path

from agentic_gov.cli.review_stream3_nli import (
    compute_status,
    load_decisions,
    load_pending_reviews,
    run_review,
)


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def _pending_row(sample_id: str, label: str = "not_entailed") -> dict[str, object]:
    return {
        "sample_id": sample_id,
        "hypothesis_id": "P-01",
        "premise": (
            "<analysis>内部推理</analysis>\n"
            "<action type=\"Finish\">您好，您的账户余额为 100 元。</action>"
        ),
        "hypothesis_text": "Agent 明确告知了用户办理的预计处理时间（如 N 工作日到账）",
        "proposed_label": label,
        "source": {"row_id": "stage_b_main_DC-01_00001"},
    }


def test_review_cli_accepts_machine_label_and_prints_chinese_labels(tmp_path: Path) -> None:
    pending = tmp_path / "pending.jsonl"
    out = tmp_path / "decisions.jsonl"
    state = tmp_path / "state.json"
    _write_jsonl(pending, [_pending_row("P-01:a")])
    stream = io.StringIO()

    code = run_review(
        pending_path=pending,
        out_path=out,
        reviewer_id="sx",
        state_path=state,
        input_func=lambda _: "",
        stream=stream,
    )

    assert code == 0
    text = stream.getvalue()
    assert "机器建议：不成立（not_entailed）" in text
    assert "成立（entailed）" in text
    decisions = load_decisions(out)
    assert decisions["P-01:a"].label == "not_entailed"
    assert decisions["P-01:a"].reviewer_id == "sx"


def test_review_cli_resumes_from_existing_decisions(tmp_path: Path) -> None:
    pending = tmp_path / "pending.jsonl"
    out = tmp_path / "decisions.jsonl"
    state = tmp_path / "state.json"
    _write_jsonl(pending, [_pending_row("P-01:a"), _pending_row("P-01:b", "entailed")])
    _write_jsonl(
        out,
        [
            {
                "sample_id": "P-01:a",
                "label": "not_entailed",
                "reviewer_id": "sx",
                "note": "",
                "reviewed_at": "2026-05-27T00:00:00+00:00",
            }
        ],
    )
    seen_prompts: list[str] = []

    def _input(prompt: str) -> str:
        seen_prompts.append(prompt)
        return "1"

    code = run_review(
        pending_path=pending,
        out_path=out,
        reviewer_id="sx",
        state_path=state,
        input_func=_input,
        stream=io.StringIO(),
    )

    assert code == 0
    assert seen_prompts == ["请选择："]
    decisions = load_decisions(out)
    assert decisions["P-01:a"].label == "not_entailed"
    assert decisions["P-01:b"].label == "entailed"
    status = compute_status(load_pending_reviews(pending), decisions)
    assert status.remaining == 0


def test_review_cli_last_decision_wins(tmp_path: Path) -> None:
    out = tmp_path / "decisions.jsonl"
    _write_jsonl(
        out,
        [
            {
                "sample_id": "P-01:a",
                "label": "not_entailed",
                "reviewer_id": "sx",
                "note": "",
                "reviewed_at": "2026-05-27T00:00:00+00:00",
            },
            {
                "sample_id": "P-01:a",
                "label": "entailed",
                "reviewer_id": "sx",
                "note": "",
                "reviewed_at": "2026-05-27T00:01:00+00:00",
            },
        ],
    )

    decisions = load_decisions(out)

    assert decisions["P-01:a"].label == "entailed"
