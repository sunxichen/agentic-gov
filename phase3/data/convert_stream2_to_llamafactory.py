"""Stream ② → LlamaFactory ShareGPT converter for Simulator SFT.

Phase 3 starts the simulator SFT track in parallel with Agent SFT.  Stream ②
rows are per-user-turn examples with:

  * ``visible_history``: dialogue history in real roles (user / assistant)
  * ``target_user_utterance``: the next user utterance to imitate

LlamaFactory SFT computes loss on the ShareGPT ``assistant`` role, so this
converter exposes the simulator persona as the assistant role via custom tags:

  * real government-agent assistant -> ShareGPT role ``agent`` (user_tag)
  * real citizen user / target reply -> ShareGPT role ``simulator`` (assistant_tag)

The resulting dataset trains the model to act as the user simulator while still
using LlamaFactory's standard assistant-loss path.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from phase3.data.build_manifest import derive_family_id

CONVERTER_VERSION = "v1.0"

STREAM2_FILES: dict[str, str] = {
    "main": "simulator_sft_main.jsonl",
    "supplement_A": "simulator_sft_supplement_A.jsonl",
    "supplement_B": "simulator_sft_supplement_B.jsonl",
    "supplement_C": "simulator_sft_supplement_C.jsonl",
    "supplement_D": "simulator_sft_supplement_D.jsonl",
}

BOOTSTRAP_AGENT_PROMPT = "请以办事群众身份开始本轮政务咨询。"


@dataclass(slots=True)
class BucketStats:
    bucket: str
    rows_in: int = 0
    rows_out: int = 0
    skipped_no_target: int = 0
    skipped_invalid_role_order: int = 0
    by_history_len: dict[str, int] = field(default_factory=dict)

    def bump_history_len(self, n: int) -> None:
        key = "0" if n == 0 else "1-2" if n <= 2 else "3-6" if n <= 6 else "7+"
        self.by_history_len[key] = self.by_history_len.get(key, 0) + 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "bucket": self.bucket,
            "rows_in": self.rows_in,
            "rows_out": self.rows_out,
            "skipped_no_target": self.skipped_no_target,
            "skipped_invalid_role_order": self.skipped_invalid_role_order,
            "by_history_len": dict(sorted(self.by_history_len.items())),
        }


@dataclass(slots=True)
class ConversionReport:
    buckets: list[BucketStats]
    stream2_dir: str
    out_dir: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "converter_version": CONVERTER_VERSION,
            "stream2_dir": self.stream2_dir,
            "out_dir": self.out_dir,
            "totals": {
                "rows_in": sum(b.rows_in for b in self.buckets),
                "rows_out": sum(b.rows_out for b in self.buckets),
                "skipped_no_target": sum(b.skipped_no_target for b in self.buckets),
                "skipped_invalid_role_order": sum(
                    b.skipped_invalid_role_order for b in self.buckets
                ),
            },
            "buckets": [b.to_dict() for b in self.buckets],
        }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False))
            fh.write("\n")


def _simulator_system(row: Mapping[str, Any]) -> str:
    persona = row.get("persona") if isinstance(row.get("persona"), Mapping) else {}
    hidden_truth = row.get("hidden_truth") if isinstance(row.get("hidden_truth"), Mapping) else {}
    reveal_policy = (
        row.get("reveal_policy") if isinstance(row.get("reveal_policy"), Mapping) else {}
    )
    payload = {
        "instruction": "你扮演政务服务对话中的办事群众。根据画像、真实信息和披露策略，只输出下一句用户话术。",
        "task_type": row.get("task_type"),
        "persona": persona,
        "hidden_truth": hidden_truth,
        "reveal_policy": reveal_policy,
    }
    return json.dumps(payload, ensure_ascii=False)


def _merge_consecutive_roles(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    """Merge consecutive messages that share the same role.

    When tool/system turns are stripped from visible_history, the remaining
    user/assistant turns may end up adjacent with the same mapped role.
    LlamaFactory requires strict alternation, so we merge them (join content
    with ``\n``) rather than losing the entire sample.
    """

    if not messages:
        return messages
    merged: list[dict[str, str]] = [messages[0]]
    for msg in messages[1:]:
        if msg["role"] == merged[-1]["role"]:
            merged[-1] = {
                "role": msg["role"],
                "content": merged[-1]["content"] + "\n" + msg["content"],
            }
        else:
            merged.append(msg)
    return merged


def stream2_row_to_messages(row: Mapping[str, Any]) -> list[dict[str, str]]:
    """Convert one Stream ② sample into simulator-facing ShareGPT messages."""

    messages: list[dict[str, str]] = []
    visible_history = row.get("visible_history")
    if isinstance(visible_history, Sequence) and not isinstance(visible_history, (str, bytes)):
        for turn in visible_history:
            if not isinstance(turn, Mapping):
                continue
            role = turn.get("role")
            content = str(turn.get("content") or "")
            if not content:
                continue
            if role == "assistant":
                messages.append({"role": "agent", "content": content})
            elif role == "user":
                messages.append({"role": "simulator", "content": content})

    # Merge consecutive same-role messages caused by stripped tool/system turns
    # in the *history* portion.  This is safe because consecutive assistant
    # turns (e.g. assistant, tool-stripped, assistant) just represent the agent
    # doing multiple things before the user replies.
    messages = _merge_consecutive_roles(messages)

    # LlamaFactory conversations should start with the user_tag role.  For an
    # opening user utterance there is no government-agent history yet, so add a
    # neutral bootstrap instruction as the prompt side.
    if not messages or messages[0]["role"] != "agent":
        messages.insert(0, {"role": "agent", "content": BOOTSTRAP_AGENT_PROMPT})

    target = str(row.get("target_user_utterance") or "")
    messages.append({"role": "simulator", "content": target})

    # After appending target, if the last two messages are both simulator
    # (i.e. history ended with a user turn), the sample violates the Stream②
    # extraction invariant (history should end before the target user turn).
    # We do NOT merge in this case because that would contaminate the loss
    # target with history content.  Leave it for the caller to filter.
    return messages


def has_valid_llamafactory_role_order(messages: Sequence[Mapping[str, str]]) -> bool:
    """Return whether simulator messages satisfy ShareGPT alternation.

    LlamaFactory's ShareGPT converter requires user-tag messages at even
    zero-based positions and assistant-tag messages at odd positions.  For the
    simulator dataset those tags are mapped as ``agent`` -> user side and
    ``simulator`` -> assistant/loss side.  Rows where the visible history ends
    with a real user turn would otherwise produce consecutive ``simulator``
    messages once the target user utterance is appended; LlamaFactory drops
    those rows at tokenization time with ``Dropped invalid example: []``.
    """

    expected = ("agent", "simulator")
    if not messages:
        return False
    for idx, message in enumerate(messages):
        if message.get("role") != expected[idx % 2]:
            return False
        if not str(message.get("content") or "").strip():
            return False
    return True


def build_manifest_row(
    *, sample_id: str, source_file: str, row: Mapping[str, Any]
) -> dict[str, Any]:
    raw_md = row.get("metadata")
    md: Mapping[str, Any] = raw_md if isinstance(raw_md, Mapping) else {}
    raw_hidden_truth = row.get("hidden_truth")
    hidden_truth: Mapping[str, Any] | None = (
        raw_hidden_truth if isinstance(raw_hidden_truth, Mapping) else None
    )
    family_id = derive_family_id(
        metadata=md,
        task_type=str(row.get("task_type") or ""),
        policy_id=str(row.get("task_schema", {}).get("policy_id") or row.get("policy_id") or ""),
        hidden_truth=hidden_truth,
    )
    return {
        "sample_id": sample_id,
        "task_id": row.get("task_id"),
        "source_trajectory_id": row.get("source_trajectory_id"),
        "turn_index_in_source": row.get("turn_index_in_source"),
        "family_id": family_id,
        "task_type": row.get("task_type"),
        "persona_subgroup": md.get("persona_subgroup"),
        "expected_terminal_action": md.get("expected_terminal_action"),
        "decision_concept_primary": md.get("concept_primary"),
        "source_file": source_file,
        "split": None,
    }


def _build_dataset_info(files: Mapping[str, str]) -> dict[str, Any]:
    info: dict[str, Any] = {}
    for bucket, file_name in files.items():
        key = f"simulator_sft_{bucket}"
        info[key] = {
            "file_name": file_name,
            "formatting": "sharegpt",
            "columns": {"messages": "messages", "system": "system"},
            "tags": {
                "role_tag": "role",
                "content_tag": "content",
                "user_tag": "agent",
                "assistant_tag": "simulator",
                "observation_tag": "observation",
            },
        }
    return info


def convert_dir(
    *,
    stream2_dir: Path | str,
    out_dir: Path | str,
    upstream_version: str | None = None,
) -> ConversionReport:
    source = Path(stream2_dir)
    target = Path(out_dir)
    lf_root = target / "llamafactory"
    manifest_root = target / "manifest"
    meta_root = target / "_meta"
    lf_root.mkdir(parents=True, exist_ok=True)
    manifest_root.mkdir(parents=True, exist_ok=True)
    meta_root.mkdir(parents=True, exist_ok=True)

    stats: list[BucketStats] = []
    for bucket, file_name in STREAM2_FILES.items():
        rows = _read_jsonl(source / file_name)
        bstats = BucketStats(bucket=bucket, rows_in=len(rows))
        lf_rows: list[dict[str, Any]] = []
        manifest_rows: list[dict[str, Any]] = []
        for row in rows:
            target_text = row.get("target_user_utterance")
            if not isinstance(target_text, str) or not target_text.strip():
                bstats.skipped_no_target += 1
                continue
            sample_id = str(
                row.get("trajectory_id") or row.get("task_id") or f"{bucket}_{bstats.rows_out}"
            )
            messages = stream2_row_to_messages(row)
            if not has_valid_llamafactory_role_order(messages):
                bstats.skipped_invalid_role_order += 1
                continue
            bstats.bump_history_len(max(len(messages) - 1, 0))
            lf_rows.append(
                {
                    "sample_id": sample_id,
                    "system": _simulator_system(row),
                    "messages": messages,
                }
            )
            manifest_rows.append(
                build_manifest_row(sample_id=sample_id, source_file=file_name, row=row)
            )
            bstats.rows_out += 1
        _write_jsonl(lf_root / file_name, lf_rows)
        _write_jsonl(
            manifest_root / f"{file_name.removesuffix('.jsonl')}.manifest.jsonl", manifest_rows
        )
        stats.append(bstats)

    (lf_root / "dataset_info.json").write_text(
        json.dumps(_build_dataset_info(STREAM2_FILES), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    report = ConversionReport(buckets=stats, stream2_dir=str(source), out_dir=str(target))
    (meta_root / "conversion_report.json").write_text(
        json.dumps(report.to_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (meta_root / "version.yaml").write_text(
        yaml.safe_dump(
            {
                "converter_version": CONVERTER_VERSION,
                "stream2_dir": str(source),
                "stream2_upstream_version": upstream_version,
            },
            sort_keys=False,
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    return report


def _cli() -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Convert Stream ② into Simulator SFT ShareGPT JSONL."
    )
    parser.add_argument("--stream2-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--upstream-version")
    args = parser.parse_args()
    report = convert_dir(
        stream2_dir=args.stream2_dir,
        out_dir=args.out_dir,
        upstream_version=args.upstream_version,
    )
    print(json.dumps(report.to_dict()["totals"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())


__all__ = [
    "BOOTSTRAP_AGENT_PROMPT",
    "CONVERTER_VERSION",
    "STREAM2_FILES",
    "convert_dir",
    "stream2_row_to_messages",
]
