"""交互式审核 Stream③ NLI 人工复核队列。"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, TextIO

RawLabel = Literal["entailed", "not_entailed"]

LABEL_ZH: dict[str, str] = {
    "entailed": "成立",
    "not_entailed": "不成立",
}


@dataclass(frozen=True)
class PendingReviewRow:
    sample_id: str
    hypothesis_id: str
    premise: str
    hypothesis_text: str
    proposed_label: RawLabel
    source: dict[str, Any]


@dataclass(frozen=True)
class ReviewDecision:
    sample_id: str
    label: RawLabel
    reviewer_id: str
    note: str
    reviewed_at: str


@dataclass(frozen=True)
class ReviewStatus:
    total: int
    reviewed: int
    remaining: int
    by_hypothesis_remaining: dict[str, int]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pending", type=Path, required=True, help="待人工审核 JSONL。")
    parser.add_argument("--out", type=Path, required=True, help="审核结果 JSONL。")
    parser.add_argument("--reviewer-id", required=True, help="审核人标识。")
    parser.add_argument(
        "--state",
        type=Path,
        default=None,
        help="断点状态 JSON；默认写到输出目录的 _human_review_state.json。",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="只显示审核进度，不进入交互审核。",
    )
    return parser


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_no} 不是 JSON object")
        rows.append(row)
    return rows


def load_pending_reviews(path: Path) -> list[PendingReviewRow]:
    rows: list[PendingReviewRow] = []
    for line_no, row in enumerate(_load_jsonl(path), start=1):
        proposed_label = row.get("proposed_label")
        if proposed_label not in {"entailed", "not_entailed"}:
            raise ValueError(f"{path}:{line_no} proposed_label 非法：{proposed_label!r}")
        source = row.get("source")
        rows.append(
            PendingReviewRow(
                sample_id=_required_str(row, "sample_id", path, line_no),
                hypothesis_id=_required_str(row, "hypothesis_id", path, line_no),
                premise=_required_str(row, "premise", path, line_no),
                hypothesis_text=_required_str(row, "hypothesis_text", path, line_no),
                proposed_label=proposed_label,
                source=source if isinstance(source, dict) else {},
            )
        )
    return rows


def _required_str(row: dict[str, Any], field: str, path: Path, line_no: int) -> str:
    value = row.get(field)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{path}:{line_no} 缺少字段 {field}")
    return value


def load_decisions(path: Path) -> dict[str, ReviewDecision]:
    decisions: dict[str, ReviewDecision] = {}
    for line_no, row in enumerate(_load_jsonl(path), start=1):
        label = row.get("label")
        if label not in {"entailed", "not_entailed"}:
            raise ValueError(f"{path}:{line_no} label 非法：{label!r}")
        sample_id = _required_str(row, "sample_id", path, line_no)
        decisions[sample_id] = ReviewDecision(
            sample_id=sample_id,
            label=label,
            reviewer_id=str(row.get("reviewer_id") or ""),
            note=str(row.get("note") or ""),
            reviewed_at=str(row.get("reviewed_at") or ""),
        )
    return decisions


def compute_status(
    rows: Sequence[PendingReviewRow],
    decisions: dict[str, ReviewDecision],
) -> ReviewStatus:
    remaining_by_hypothesis: Counter[str] = Counter()
    reviewed = 0
    for row in rows:
        if row.sample_id in decisions:
            reviewed += 1
        else:
            remaining_by_hypothesis[row.hypothesis_id] += 1
    total = len(rows)
    return ReviewStatus(
        total=total,
        reviewed=reviewed,
        remaining=total - reviewed,
        by_hypothesis_remaining=dict(sorted(remaining_by_hypothesis.items())),
    )


def append_decision(path: Path, decision: ReviewDecision) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "sample_id": decision.sample_id,
        "label": decision.label,
        "reviewer_id": decision.reviewer_id,
        "note": decision.note,
        "reviewed_at": decision.reviewed_at,
    }
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")
        fh.flush()


def _default_state_path(out_path: Path) -> Path:
    return out_path.parent / "_human_review_state.json"


def _load_state(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    return raw if isinstance(raw, dict) else {}


def _write_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(state, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    tmp.replace(path)


def _display_label(label: str) -> str:
    return f"{LABEL_ZH.get(label, label)}（{label}）"


def _compact_premise(premise: str) -> str:
    actions = re.findall(r"<action\b[^>]*>(.*?)</action>", premise, flags=re.DOTALL)
    if actions:
        return _strip_tags(actions[-1]).strip()
    return _strip_tags(premise).strip()


def _strip_tags(text: str) -> str:
    text = re.sub(r"<analysis>.*?</analysis>", "", text, flags=re.DOTALL)
    text = re.sub(r"<args>.*?</args>", "", text, flags=re.DOTALL)
    text = re.sub(r"</?action[^>]*>", "", text)
    text = re.sub(r"</?message>", "", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _print_status(status: ReviewStatus, stream: TextIO) -> None:
    print(
        f"总数：{status.total}    已审：{status.reviewed}    待审：{status.remaining}",
        file=stream,
    )
    if status.by_hypothesis_remaining:
        parts = [
            f"{hypothesis_id}:{count}"
            for hypothesis_id, count in status.by_hypothesis_remaining.items()
        ]
        print("各假设剩余：" + "  ".join(parts), file=stream)


def _find_next_unreviewed(
    rows: Sequence[PendingReviewRow],
    decisions: dict[str, ReviewDecision],
    start_index: int,
) -> int | None:
    if not rows:
        return None
    for offset in range(len(rows)):
        index = (start_index + offset) % len(rows)
        if rows[index].sample_id not in decisions:
            return index
    return None


def run_review(
    *,
    pending_path: Path,
    out_path: Path,
    reviewer_id: str,
    state_path: Path | None = None,
    input_func: Callable[[str], str] = input,
    stream: TextIO = sys.stdout,
) -> int:
    rows = load_pending_reviews(pending_path)
    decisions = load_decisions(out_path)
    actual_state_path = state_path or _default_state_path(out_path)
    state = _load_state(actual_state_path)
    index = int(state.get("cursor", 0) or 0)
    expanded = bool(state.get("expanded", False))
    history: list[int] = []

    while True:
        status = compute_status(rows, decisions)
        if status.remaining == 0:
            print("\n全部审核完成。", file=stream)
            _print_status(status, stream)
            _write_state(actual_state_path, {"cursor": 0, "expanded": expanded})
            return 0

        next_index = _find_next_unreviewed(rows, decisions, index)
        if next_index is None:
            print("\n没有找到待审样本。", file=stream)
            return 0
        index = next_index
        row = rows[index]
        _render_row(row, status, index, expanded, stream)
        try:
            choice = input_func("请选择：").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\n已保存当前进度。", file=stream)
            _write_state(actual_state_path, {"cursor": index, "expanded": expanded})
            return 130

        if choice in {"", "a"}:
            label = row.proposed_label
        elif choice == "1":
            label = "entailed"
        elif choice == "2":
            label = "not_entailed"
        elif choice in {"3", "s"}:
            history.append(index)
            index = (index + 1) % len(rows)
            _write_state(actual_state_path, {"cursor": index, "expanded": expanded})
            continue
        elif choice in {"4", "v"}:
            expanded = not expanded
            _write_state(actual_state_path, {"cursor": index, "expanded": expanded})
            continue
        elif choice in {"5", "b"}:
            if history:
                previous = history.pop()
                decisions.pop(rows[previous].sample_id, None)
                index = previous
            else:
                index = max(0, index - 1)
                decisions.pop(rows[index].sample_id, None)
            _write_state(actual_state_path, {"cursor": index, "expanded": expanded})
            continue
        elif choice == "q":
            print("\n已保存当前进度。", file=stream)
            _write_state(actual_state_path, {"cursor": index, "expanded": expanded})
            return 0
        elif choice == "?":
            _print_help(stream)
            continue
        else:
            print("无法识别输入，请重新选择。输入 ? 可查看帮助。", file=stream)
            continue

        decision = ReviewDecision(
            sample_id=row.sample_id,
            label=label,
            reviewer_id=reviewer_id,
            note="",
            reviewed_at=datetime.now(UTC).isoformat(),
        )
        append_decision(out_path, decision)
        decisions[row.sample_id] = decision
        history.append(index)
        index = (index + 1) % len(rows)
        _write_state(actual_state_path, {"cursor": index, "expanded": expanded})


def _render_row(
    row: PendingReviewRow,
    status: ReviewStatus,
    index: int,
    expanded: bool,
    stream: TextIO,
) -> None:
    source_row_id = row.source.get("row_id", "未知来源")
    body = row.premise if expanded else _compact_premise(row.premise)
    print("\n" + "=" * 80, file=stream)
    print(f"进度：{status.reviewed + 1} / {status.total}    待审：{status.remaining}", file=stream)
    print(f"假设编号：{row.hypothesis_id}", file=stream)
    print(f"判断目标：{row.hypothesis_text}", file=stream)
    print(f"机器建议：{_display_label(row.proposed_label)}", file=stream)
    print(f"来源样本：{source_row_id}", file=stream)
    print(f"样本编号：{row.sample_id}", file=stream)
    print("\n待审核内容：", file=stream)
    print(body, file=stream)
    print("\n请选择：", file=stream)
    print(f"[回车] 接受机器建议：{_display_label(row.proposed_label)}", file=stream)
    print("1      成立（entailed）", file=stream)
    print("2      不成立（not_entailed）", file=stream)
    print("3      跳过，稍后再看", file=stream)
    print("4      查看完整上下文" if not expanded else "4      收起上下文", file=stream)
    print("5      返回上一条", file=stream)
    print("q      保存并退出", file=stream)
    print("?      帮助", file=stream)


def _print_help(stream: TextIO) -> None:
    print("\n帮助：", file=stream)
    print("[回车] 接受机器建议", file=stream)
    print("1 成立（entailed）", file=stream)
    print("2 不成立（not_entailed）", file=stream)
    print("3 跳过，稍后再看", file=stream)
    print("4 展开或收起完整上下文", file=stream)
    print("5 返回上一条并允许重审", file=stream)
    print("q 保存并退出", file=stream)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    state_path = args.state or _default_state_path(args.out)
    if args.summary:
        status = compute_status(load_pending_reviews(args.pending), load_decisions(args.out))
        _print_status(status, sys.stdout)
        return 0
    return run_review(
        pending_path=args.pending,
        out_path=args.out,
        reviewer_id=args.reviewer_id,
        state_path=state_path,
    )


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
