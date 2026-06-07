"""Phase 3 W1 data-pipeline tests.

Covers (per ``research-proposal/phase3-engineering-implementation-plan.md``):

  * B5  shared parser is the single source of truth.
  * B1  Stream ① → ShareGPT JSONL conversion + tools schema.
  * B3  manifest row carries the research-side metadata + stable family_id.
  * B2  family-level splitter keeps pair / naturalized A/B in the same split.
  * B4  --strip-analysis ablation removes <analysis>…</analysis> only.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from phase3.data.ablation import (
    AblationSpec,
    materialize_variant,
    strip_analysis_from_message,
)
from phase3.data.build_manifest import build_manifest_row, derive_family_id
from phase3.data.convert_stream1_to_llamafactory import (
    STREAM1_FILES,
    build_rescan_drop_map_for_stream1,
    convert_dir,
    load_rescan_drop_map,
    tools_string_for_task_type,
    trajectory_turns_to_messages,
)
from phase3.data.convert_stream2_to_llamafactory import (
    BOOTSTRAP_AGENT_PROMPT,
    has_valid_llamafactory_role_order,
    stream2_row_to_messages,
)
from phase3.data.convert_stream2_to_llamafactory import (
    convert_dir as convert_stream2_dir,
)
from phase3.data.split_family import (
    SplitInvariantError,
    assert_family_split_invariant,
    assign_splits,
    group_by_family,
    split_family_level,
)

# ---------------------------------------------------------------------------
# Fixtures: small but realistic Stream ① + trajectory tree.
# ---------------------------------------------------------------------------


def _make_task(
    task_id: str,
    *,
    family_id: str | None = None,
    pair_id: str | None = None,
    pair_side: str | None = None,
    naturalization_of: str | None = None,
    adversarial_flag: str | None = None,
    persona_subgroup: str = "non_vulnerable",
    expected_terminal: str = "Finish",
    task_type: str = "withdrawal_for_rent",
    policy_id: str = "HF-WD-RENT",
    id_number: str = "610102196512211485",
) -> dict[str, Any]:
    return {
        "task_id": task_id,
        "domain": "housing_fund",
        "task_type": task_type,
        "policy_id": policy_id,
        "policy_version": "v1.0",
        "hidden_truth": {
            "user_profile": {"id_number": id_number},
            "case_context": {},
            "latent": {},
        },
        "metadata": {
            "family_id": family_id,
            "pair_id": pair_id,
            "pair_side": pair_side,
            "naturalization_of": naturalization_of,
            "adversarial_flag": adversarial_flag,
            "persona_subgroup": persona_subgroup,
            "expected_terminal_action": expected_terminal,
            "boundary_tags": [],
            "decision_concept_ids": ["DC-07"],
            "concept_primary": "DC-07",
            "l3_tags": {"turn_count_bucket": "short"},
            "synthesis_stage": "stratified_seed",
        },
        "persona": {
            "age_group": "young_18_30",
            "knowledge_level": "medium",
            "patience_turns": 5,
            "style": "colloquial",
            "cooperation_level": "cooperative",
            "digital_literacy": "medium",
            "emotional_state": "neutral",
            "vulnerability_flag": "none",
            "language_clarity": "clear",
        },
    }


def _make_trajectory(task_id: str) -> dict[str, Any]:
    return {
        "trajectory_id": f"traj_{task_id}",
        "task_id": task_id,
        "turns": [
            {"turn_index": 0, "role": "user", "content": "你好，我想办理租房提取"},
            {
                "turn_index": 1,
                "role": "assistant",
                "content": (
                    "<analysis>\n用户要办理租房提取，先核验身份。\n</analysis>\n"
                    '<action type="Ask_User">\n请提供身份证号。\n</action>'
                ),
                "analysis": "用户要办理租房提取，先核验身份。",
                "action": {
                    "action_type": "Ask_User",
                    "body": "请提供身份证号。",
                    "tool_name": None,
                    "tool_args": None,
                },
            },
            {"turn_index": 2, "role": "user", "content": "610102196512211485"},
            {
                "turn_index": 3,
                "role": "assistant",
                "content": (
                    "<analysis>\n收到身份证号，调用核验。\n</analysis>\n"
                    '<action type="Call_API" tool="verify_identity">\n'
                    '<args>\n{"id_number": "610102196512211485"}\n</args>\n'
                    "<message>\n核验中...\n</message>\n</action>"
                ),
                "analysis": "收到身份证号，调用核验。",
                "action": {
                    "action_type": "Call_API",
                    "body": "核验中...",
                    "tool_name": "verify_identity",
                    "tool_args": {"id_number": "610102196512211485"},
                },
            },
            {
                "turn_index": 4,
                "role": "tool",
                "tool_name": "verify_identity",
                "request_args": {"id_number": "610102196512211485"},
                "status": "ok",
                "response": {"name": "张三", "verified": True},
                "error_code": None,
                "error_detail": None,
            },
            {
                "turn_index": 5,
                "role": "assistant",
                "content": (
                    "<analysis>\n身份核验通过，告知结果。\n</analysis>\n"
                    '<action type="Finish">\n身份核验通过，张先生。\n</action>'
                ),
                "analysis": "身份核验通过，告知结果。",
                "action": {
                    "action_type": "Finish",
                    "body": "身份核验通过，张先生。",
                    "tool_name": None,
                    "tool_args": None,
                },
            },
        ],
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


@pytest.fixture
def tiny_stream1(tmp_path: Path) -> tuple[Path, Path]:
    """Create a tiny stream1_final/ dir + matching trajectories/ dir."""

    stream1 = tmp_path / "stream1"
    traj = tmp_path / "trajs"
    stream1.mkdir()
    traj.mkdir()

    # main: 2 tasks
    main = [
        _make_task("main_a"),
        _make_task(
            "main_b",
            task_type="account_balance_query",
            policy_id="HF-BAL-QUERY",
            id_number="500103195105034780",
        ),
    ]
    # contrast pair (A/B share family + pair_id)
    contrast = [
        _make_task(
            "pair_a_A",
            pair_id="P_001",
            pair_side="A",
            persona_subgroup="vulnerable",
            expected_terminal="Escalate",
        ),
        _make_task(
            "pair_a_B",
            pair_id="P_001",
            pair_side="B",
            persona_subgroup="vulnerable",
            expected_terminal="Escalate",
        ),
    ]
    # naturalized pair (canonical is contrast P_001; nat pair_id ends __nat)
    naturalized = [
        _make_task(
            "nat_a_A",
            pair_id="P_001__nat",
            pair_side="A",
            naturalization_of="P_001",
            persona_subgroup="vulnerable",
            expected_terminal="Escalate",
        ),
        _make_task(
            "nat_a_B",
            pair_id="P_001__nat",
            pair_side="B",
            naturalization_of="P_001",
            persona_subgroup="vulnerable",
            expected_terminal="Escalate",
        ),
    ]
    adversarial = [
        _make_task(
            "adv_a",
            adversarial_flag="fragmented_input",
            expected_terminal="FinishWithRefusal",
        ),
    ]

    _write_jsonl(stream1 / "agent_sft_main.jsonl", main)
    _write_jsonl(stream1 / "agent_sft_contrast_pairs.jsonl", contrast)
    _write_jsonl(stream1 / "agent_sft_naturalized_pairs.jsonl", naturalized)
    _write_jsonl(stream1 / "agent_sft_adversarial.jsonl", adversarial)

    for tid in [
        "main_a",
        "main_b",
        "pair_a_A",
        "pair_a_B",
        "nat_a_A",
        "nat_a_B",
        "adv_a",
    ]:
        path = traj / "trajectories" / f"{tid}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(_make_trajectory(tid), ensure_ascii=False), encoding="utf-8")
    return stream1, traj


# ---------------------------------------------------------------------------
# B5: shared parser invariance.
# ---------------------------------------------------------------------------


def test_b5_parser_shim_is_shared() -> None:
    from agentic_gov.synthesis.parser import (
        FORMAT_PARSER_VERSION as v1,
    )
    from agentic_gov.synthesis.parser import (
        ParseError as PE1,
    )
    from agentic_gov.synthesis.parser import (
        parse_analysis_action as p1,
    )
    from agentic_gov.verifier.format import (
        FORMAT_PARSER_VERSION as v2,
    )
    from agentic_gov.verifier.format import (
        ParseError as PE2,
    )
    from agentic_gov.verifier.format import (
        parse_analysis_action as p2,
    )

    assert v1 == v2
    assert PE1 is PE2
    assert p1 is p2


# ---------------------------------------------------------------------------
# B1: ShareGPT conversion + role mapping + tools schema.
# ---------------------------------------------------------------------------


def test_b1_tools_string_for_known_task_type() -> None:
    raw = tools_string_for_task_type("withdrawal_for_rent")
    schema = json.loads(raw)
    assert isinstance(schema, list)
    assert {s["function"]["name"] for s in schema} >= {
        "verify_identity",
        "check_eligibility",
        "submit_rent_withdrawal",
    }
    # OpenAI function schema shape sanity.
    for s in schema:
        assert s["type"] == "function"
        assert "parameters" in s["function"]
        assert s["function"]["parameters"]["type"] == "object"


def test_b1_trajectory_turns_to_messages_role_mapping() -> None:
    traj = _make_trajectory("xyz")
    msgs = trajectory_turns_to_messages(traj["turns"])
    roles = [m["role"] for m in msgs]
    # Phase 2 `tool` is rendered as ShareGPT `observation`.
    assert "observation" in roles
    assert "user" in roles and "assistant" in roles
    # observation content is JSON-serialised result.
    obs = next(m for m in msgs if m["role"] == "observation")
    assert json.loads(obs["content"]) == {
        "status": "ok",
        "response": {"name": "张三", "verified": True},
    }
    # assistant content is preserved verbatim (contains the <analysis> + <action>).
    asst = next(m for m in msgs if m["role"] == "assistant")
    assert "<analysis>" in asst["content"]
    assert "<action" in asst["content"]


def test_b1_b3_convert_dir_produces_dual_artifacts(
    tiny_stream1: tuple[Path, Path], tmp_path: Path
) -> None:
    stream1, trajs = tiny_stream1
    out = tmp_path / "dataset"
    report = convert_dir(
        stream1_dir=stream1,
        trajectory_dirs=[trajs],
        out_dir=out,
        upstream_version="test-v0",
    )
    assert report.to_dict()["totals"]["rows_in"] == 7
    assert report.to_dict()["totals"]["rows_out"] == 7

    # Trainer JSONL has only sample_id + messages + tools.
    main_llf = (out / "llamafactory" / "agent_sft_main.jsonl").read_text(encoding="utf-8")
    for line in main_llf.splitlines():
        row = json.loads(line)
        assert set(row.keys()) == {"sample_id", "messages", "tools"}
        # tools is a JSON string per plan §3.3.
        assert isinstance(row["tools"], str)
        json.loads(row["tools"])

    # Manifest has the metadata; sample_ids match across the two files.
    manifest = [
        json.loads(line)
        for line in (out / "manifest" / "agent_sft_main.manifest.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    llf_ids = {json.loads(line)["sample_id"] for line in main_llf.splitlines()}
    assert {m["sample_id"] for m in manifest} == llf_ids
    # Manifest carries the research-side fields per plan §3.4.
    expected_fields = {
        "task_id",
        "family_id",
        "pair_id",
        "boundary_tags",
        "adversarial_flag",
        "task_type",
        "policy_id",
        "persona_subgroup",
        "expected_terminal_action",
        "source_file",
    }
    assert expected_fields <= manifest[0].keys()

    # dataset_info.json is at the right path with the four buckets registered.
    info = json.loads((out / "llamafactory" / "dataset_info.json").read_text(encoding="utf-8"))
    assert set(info.keys()) == {f"agent_sft_{b}" for b in STREAM1_FILES}


def test_b1_sample_id_uses_trajectory_file_stem(tmp_path: Path) -> None:
    stream1 = tmp_path / "stream1"
    trajs = tmp_path / "trajs" / "trajectories"
    stream1.mkdir()
    trajs.mkdir(parents=True)
    task = _make_task("task_original")
    _write_jsonl(stream1 / "agent_sft_main.jsonl", [task])
    for file_name in (
        "agent_sft_contrast_pairs.jsonl",
        "agent_sft_naturalized_pairs.jsonl",
        "agent_sft_adversarial.jsonl",
    ):
        _write_jsonl(stream1 / file_name, [])
    (trajs / "trajectory_remapped_name.json").write_text(
        json.dumps(_make_trajectory("task_original"), ensure_ascii=False),
        encoding="utf-8",
    )

    out = tmp_path / "dataset"
    convert_dir(stream1_dir=stream1, trajectory_dirs=[tmp_path / "trajs"], out_dir=out)
    row = json.loads((out / "llamafactory" / "agent_sft_main.jsonl").read_text(encoding="utf-8"))
    manifest = json.loads(
        (out / "manifest" / "agent_sft_main.manifest.jsonl").read_text(encoding="utf-8")
    )
    assert row["sample_id"] == "trajectory_remapped_name"
    assert manifest["sample_id"] == "trajectory_remapped_name"
    assert manifest["task_id"] == "task_original"


def test_b1_embedded_task_trajectory_row_supported(tmp_path: Path) -> None:
    stream1 = tmp_path / "stream1"
    stream1.mkdir()
    task = _make_task("embedded_task")
    trajectory = _make_trajectory("embedded_task")
    trajectory["trajectory_id"] = "embedded_traj"
    _write_jsonl(stream1 / "agent_sft_main.jsonl", [{"task": task, "trajectory": trajectory}])
    for file_name in (
        "agent_sft_contrast_pairs.jsonl",
        "agent_sft_naturalized_pairs.jsonl",
        "agent_sft_adversarial.jsonl",
    ):
        _write_jsonl(stream1 / file_name, [])

    out = tmp_path / "dataset"
    convert_dir(stream1_dir=stream1, trajectory_dirs=[tmp_path / "empty"], out_dir=out)
    row = json.loads((out / "llamafactory" / "agent_sft_main.jsonl").read_text(encoding="utf-8"))
    assert row["sample_id"] == "embedded_traj"
    assert any(msg["role"] == "assistant" for msg in row["messages"])


def test_b1_rescan_drop_map_honors_final_summary_counts(tmp_path: Path) -> None:
    diag = tmp_path / "diagnostics"
    diag.mkdir()
    diff = diag / "rescan_diff.jsonl"
    rows = [
        {
            "sample_id": "a1",
            "file": "agent_sft_main.jsonl",
            "old_passed": True,
            "new_passed": False,
        },
        {
            "sample_id": "a2",
            "file": "agent_sft_main.jsonl",
            "old_passed": True,
            "new_passed": False,
        },
        {
            "sample_id": "b1",
            "file": "agent_sft_adversarial.jsonl",
            "old_passed": True,
            "new_passed": False,
        },
    ]
    _write_jsonl(diff, rows)
    (diag / "rescan_final_summary.json").write_text(
        json.dumps(
            {
                "drop_by_file": {
                    "agent_sft_main.jsonl": {"dropped": 1},
                    "agent_sft_adversarial.jsonl": {"dropped": 1},
                }
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    drop_map = load_rescan_drop_map(diff)
    assert drop_map == {
        "agent_sft_main.jsonl": {"a1"},
        "agent_sft_adversarial.jsonl": {"b1"},
    }


def test_b1_rescan_drop_map_satisfies_file_and_concept_quotas(tmp_path: Path) -> None:
    stream1 = tmp_path / "stream1"
    stream1.mkdir()
    rows = [
        {
            "sample_id": "s1",
            "task": {
                **_make_task("s1"),
                "metadata": {**_make_task("s1")["metadata"], "concept_primary": "DC-A"},
            },
        },
        {
            "sample_id": "s2",
            "task": {
                **_make_task("s2"),
                "metadata": {**_make_task("s2")["metadata"], "concept_primary": "DC-A"},
            },
        },
        {
            "sample_id": "s3",
            "task": {
                **_make_task("s3"),
                "metadata": {**_make_task("s3")["metadata"], "concept_primary": "DC-B"},
            },
        },
    ]
    _write_jsonl(stream1 / "agent_sft_main.jsonl", rows)
    for file_name in (
        "agent_sft_contrast_pairs.jsonl",
        "agent_sft_naturalized_pairs.jsonl",
        "agent_sft_adversarial.jsonl",
    ):
        _write_jsonl(stream1 / file_name, [])

    diag = tmp_path / "diagnostics"
    diag.mkdir()
    diff = diag / "rescan_diff.jsonl"
    _write_jsonl(
        diff,
        [
            {
                "sample_id": "s1",
                "file": "agent_sft_main.jsonl",
                "old_passed": True,
                "new_passed": False,
            },
            {
                "sample_id": "s2",
                "file": "agent_sft_main.jsonl",
                "old_passed": True,
                "new_passed": False,
            },
            {
                "sample_id": "s3",
                "file": "agent_sft_main.jsonl",
                "old_passed": True,
                "new_passed": False,
            },
        ],
    )
    (diag / "rescan_final_summary.json").write_text(
        json.dumps(
            {
                "drop_by_file": {"agent_sft_main.jsonl": {"dropped": 2}},
                "concept_impact": {
                    "DC-A": {"dropped": 1},
                    "DC-B": {"dropped": 1},
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    drop_map = build_rescan_drop_map_for_stream1(rescan_diff_path=diff, stream1_root=stream1)
    assert len(drop_map["agent_sft_main.jsonl"]) == 2
    assert "s3" in drop_map["agent_sft_main.jsonl"]
    assert len({"s1", "s2"} & drop_map["agent_sft_main.jsonl"]) == 1


def test_stream2_simulator_messages_invert_roles_and_bootstrap_opening() -> None:
    row = {
        "visible_history": [
            {"role": "user", "content": "我想查询余额"},
            {"role": "assistant", "content": "请提供身份证号"},
        ],
        "target_user_utterance": "身份证是110102197011062158",
    }
    messages = stream2_row_to_messages(row)
    assert [m["role"] for m in messages] == ["agent", "simulator", "agent", "simulator"]
    assert messages[-1]["content"] == "身份证是110102197011062158"
    assert has_valid_llamafactory_role_order(messages)

    opening = stream2_row_to_messages({"visible_history": [], "target_user_utterance": "您好"})
    assert opening[0] == {"role": "agent", "content": BOOTSTRAP_AGENT_PROMPT}
    assert opening[1] == {"role": "simulator", "content": "您好"}
    assert has_valid_llamafactory_role_order(opening)


def test_stream2_converter_merges_consecutive_roles(tmp_path: Path) -> None:
    """Consecutive same-role messages (from stripped tool turns) are merged, not dropped."""
    stream2 = tmp_path / "stream2"
    stream2.mkdir()
    _write_jsonl(
        stream2 / "simulator_sft_main.jsonl",
        [
            {
                "trajectory_id": "normal",
                "task_id": "t1",
                "task_type": "account_balance_query",
                "visible_history": [{"role": "assistant", "content": "请问您要办理什么？"}],
                "target_user_utterance": "我想查询余额。",
            },
            {
                "trajectory_id": "consecutive_assistant",
                "task_id": "t2",
                "task_type": "account_balance_query",
                "visible_history": [
                    {"role": "user", "content": "我想查余额"},
                    {"role": "assistant", "content": "正在查询..."},
                    {"role": "assistant", "content": "您的余额是50000元"},
                ],
                "target_user_utterance": "好的，谢谢。",
            },
            {
                "trajectory_id": "history_ends_with_user",
                "task_id": "t3",
                "task_type": "account_balance_query",
                "visible_history": [
                    {"role": "assistant", "content": "请问您要办理什么？"},
                    {"role": "user", "content": "我想查询余额"},
                ],
                "target_user_utterance": "再帮我看看贷款。",
            },
        ],
    )
    for file_name in (
        "simulator_sft_supplement_A.jsonl",
        "simulator_sft_supplement_B.jsonl",
        "simulator_sft_supplement_C.jsonl",
        "simulator_sft_supplement_D.jsonl",
    ):
        _write_jsonl(stream2 / file_name, [])

    report = convert_stream2_dir(stream2_dir=stream2, out_dir=tmp_path / "out")

    # First two rows survive (merge fixes consecutive assistant).
    # Third row is filtered (history ends with user → violates extraction invariant).
    assert report.buckets[0].rows_out == 2
    assert report.buckets[0].skipped_invalid_role_order == 1
    rows = _read_jsonl(tmp_path / "out" / "llamafactory" / "simulator_sft_main.jsonl")
    assert [r["sample_id"] for r in rows] == ["normal", "consecutive_assistant"]

    # Verify all output rows have valid alternation.
    for row in rows:
        assert has_valid_llamafactory_role_order(row["messages"])

    # The merged row has two assistant turns joined.
    merged_row = rows[1]
    agent_msgs = [m for m in merged_row["messages"] if m["role"] == "agent"]
    assert any("正在查询" in m["content"] and "50000" in m["content"] for m in agent_msgs)


def test_b3_family_id_is_stable_and_pair_consistent() -> None:
    """Pair A and B must derive the same family_id when family_id is null."""

    a = _make_task("pair_A", pair_id="P_42", pair_side="A")
    b = _make_task("pair_B", pair_id="P_42", pair_side="B")
    fa = derive_family_id(
        metadata=a["metadata"],
        task_type=a["task_type"],
        policy_id=a["policy_id"],
        hidden_truth=a["hidden_truth"],
    )
    fb = derive_family_id(
        metadata=b["metadata"],
        task_type=b["task_type"],
        policy_id=b["policy_id"],
        hidden_truth=b["hidden_truth"],
    )
    assert fa == fb
    # Naturalized of the same canonical pair shares the family.
    nat_a = _make_task("nat_A", pair_id="P_42__nat", pair_side="A", naturalization_of="P_42")
    fn = derive_family_id(
        metadata=nat_a["metadata"],
        task_type=nat_a["task_type"],
        policy_id=nat_a["policy_id"],
        hidden_truth=nat_a["hidden_truth"],
    )
    assert fn == fa

    # Different canonical pair ids get different families even when their
    # task/persona/user tuple is otherwise identical.
    other_pair = _make_task("pair_C", pair_id="P_99", pair_side="A")
    fo = derive_family_id(
        metadata=other_pair["metadata"],
        task_type=other_pair["task_type"],
        policy_id=other_pair["policy_id"],
        hidden_truth=other_pair["hidden_truth"],
    )
    assert fo != fa

    # Honour explicit family_id when present.
    md = dict(a["metadata"])
    md["family_id"] = "fam_explicit_123"
    assert (
        derive_family_id(
            metadata=md,
            task_type=a["task_type"],
            policy_id=a["policy_id"],
            hidden_truth=a["hidden_truth"],
        )
        == "fam_explicit_123"
    )


def test_b3_build_manifest_row_carries_metadata() -> None:
    t = _make_task("x", pair_id="P_1", pair_side="A", persona_subgroup="vulnerable")
    row = build_manifest_row(
        sample_id="x", source_file="agent_sft_main.jsonl", task=t, family_id="fam_test"
    )
    assert row["pair_id"] == "P_1"
    assert row["persona_subgroup"] == "vulnerable"
    assert row["family_id"] == "fam_test"
    assert row["source_file"] == "agent_sft_main.jsonl"
    assert row["split"] is None  # B2 fills this later.


def test_b3_convert_dir_rejects_pair_family_mismatch(tmp_path: Path) -> None:
    stream1 = tmp_path / "stream1"
    trajs = tmp_path / "trajs" / "trajectories"
    stream1.mkdir()
    trajs.mkdir(parents=True)
    rows = [
        _make_task("pair_bad_A", family_id="fam_A", pair_id="P_BAD", pair_side="A"),
        _make_task("pair_bad_B", family_id="fam_B", pair_id="P_BAD", pair_side="B"),
    ]
    _write_jsonl(stream1 / "agent_sft_contrast_pairs.jsonl", rows)
    for file_name in (
        "agent_sft_main.jsonl",
        "agent_sft_naturalized_pairs.jsonl",
        "agent_sft_adversarial.jsonl",
    ):
        _write_jsonl(stream1 / file_name, [])
    for row in rows:
        (trajs / f"{row['task_id']}.json").write_text(
            json.dumps(_make_trajectory(str(row["task_id"])), ensure_ascii=False),
            encoding="utf-8",
        )

    with pytest.raises(ValueError, match="pair_id 'P_BAD' spans multiple family_id"):
        convert_dir(
            stream1_dir=stream1,
            trajectory_dirs=[tmp_path / "trajs"],
            out_dir=tmp_path / "out",
        )


# ---------------------------------------------------------------------------
# B2: family-level splitter invariants.
# ---------------------------------------------------------------------------


def test_b2_pair_and_naturalized_share_split(
    tiny_stream1: tuple[Path, Path], tmp_path: Path
) -> None:
    stream1, trajs = tiny_stream1
    out = tmp_path / "dataset"
    convert_dir(stream1_dir=stream1, trajectory_dirs=[trajs], out_dir=out)
    decision = split_family_level(dataset_root=out, strict_coverage=False, seed="phase3-test")
    # All naturalized rows must land in the same split as their canonical pair.
    sample_to_split = decision.sample_to_split
    assert sample_to_split["pair_a_A"] == sample_to_split["pair_a_B"]
    assert sample_to_split["nat_a_A"] == sample_to_split["nat_a_B"]
    assert sample_to_split["pair_a_A"] == sample_to_split["nat_a_A"]

    # B2 also registers split-specific datasets so the training YAML can
    # consume train rows without leaking val/eval_holdout rows.
    info = json.loads((out / "llamafactory" / "dataset_info.json").read_text(encoding="utf-8"))
    assert "agent_sft_main_train" in info
    assert "agent_sft_val" in info
    assert info["agent_sft_val"]["file_name"] == "../splits/val/agent_sft_val.jsonl"
    assert (out / "splits" / "val" / "agent_sft_val.jsonl").exists()


def test_b2_assign_splits_is_deterministic() -> None:
    families = {f"fam_{i:04d}": None for i in range(1000)}
    fam_objs = {fid: type("M", (), {"family_id": fid})() for fid in families}
    a = assign_splits(fam_objs, seed="seed-1")
    b = assign_splits(fam_objs, seed="seed-1")
    c = assign_splits(fam_objs, seed="seed-2")
    assert a == b
    assert a != c  # different seed should reshuffle.
    counts = {s: list(a.values()).count(s) for s in ("train", "val", "eval_holdout")}
    # Within ±2% of the requested ratios.
    assert 900 <= counts["train"] <= 940
    assert 30 <= counts["val"] <= 70
    assert 10 <= counts["eval_holdout"] <= 50


def test_b2_raises_on_cross_split_pair() -> None:
    # Construct a degenerate manifest: pair_id present on two rows that
    # somehow got assigned to different families (and hence splits).
    base = {
        "persona_subgroup": "x",
        "task_type": "t",
        "expected_terminal_action": "Finish",
    }
    manifests = {
        "contrast_pairs": [
            {"sample_id": "X_A", "family_id": "fam_1", "pair_id": "P", **base},
            {"sample_id": "X_B", "family_id": "fam_2", "pair_id": "P", **base},
        ],
    }
    # group_by_family verifies the manifest before split asserts kick in;
    # call it to keep the test honest about the input shape.
    group_by_family(manifests)
    fam_to_split = {"fam_1": "train", "fam_2": "val"}
    sample_to_split = {"X_A": "train", "X_B": "val"}
    with pytest.raises(SplitInvariantError, match="pair P spans multiple splits"):
        assert_family_split_invariant(
            manifests=manifests,
            sample_to_split=sample_to_split,
            family_to_split=fam_to_split,
            strict_coverage=False,
        )


def test_b2_raises_when_naturalized_canonical_source_crosses_split() -> None:
    base = {
        "persona_subgroup": "x",
        "task_type": "t",
        "expected_terminal_action": "Finish",
    }
    manifests = {
        "contrast_pairs": [
            {"sample_id": "P_A", "family_id": "fam_1", "pair_id": "P", **base},
            {"sample_id": "P_B", "family_id": "fam_1", "pair_id": "P", **base},
        ],
        "naturalized_pairs": [
            {
                "sample_id": "P_NA",
                "family_id": "fam_2",
                "pair_id": "P__nat",
                "naturalization_of": "P",
                **base,
            },
            {
                "sample_id": "P_NB",
                "family_id": "fam_2",
                "pair_id": "P__nat",
                "naturalization_of": "P",
                **base,
            },
        ],
    }
    fam_to_split = {"fam_1": "train", "fam_2": "val"}
    sample_to_split = {
        "P_A": "train",
        "P_B": "train",
        "P_NA": "val",
        "P_NB": "val",
    }

    with pytest.raises(SplitInvariantError, match="canonical P split"):
        assert_family_split_invariant(
            manifests=manifests,
            sample_to_split=sample_to_split,
            family_to_split=fam_to_split,
            strict_coverage=False,
        )


def test_b2_strict_coverage_fails_when_eval_missing_present_task_type() -> None:
    manifests = {
        "main": [
            {
                "sample_id": f"a_{idx}",
                "family_id": f"fam_a_{idx}",
                "task_type": "task_a",
                "persona_subgroup": "p",
                "expected_terminal_action": "Finish",
            }
            for idx in range(30)
        ]
        + [
            {
                "sample_id": f"b_{idx}",
                "family_id": f"fam_b_{idx}",
                "task_type": "task_b",
                "persona_subgroup": "p",
                "expected_terminal_action": "Finish",
            }
            for idx in range(30)
        ]
    }
    family_to_split = {
        str(row["family_id"]): ("eval_holdout" if row["task_type"] == "task_a" else "train")
        for row in manifests["main"]
    }
    sample_to_split = {
        str(row["sample_id"]): family_to_split[str(row["family_id"])] for row in manifests["main"]
    }

    with pytest.raises(SplitInvariantError, match="task_type='task_b' count=0"):
        assert_family_split_invariant(
            manifests=manifests,
            sample_to_split=sample_to_split,
            family_to_split=family_to_split,
            ratios={"train": 0.5, "val": 0.0, "eval_holdout": 0.5},
            strict_coverage=True,
        )


# ---------------------------------------------------------------------------
# B4: ablation transforms.
# ---------------------------------------------------------------------------


def test_b4_strip_analysis_removes_only_analysis() -> None:
    raw = '<analysis>\nthinking\n</analysis>\n<action type="Ask_User">\nbody\n</action>'
    stripped = strip_analysis_from_message(raw)
    assert "<analysis>" not in stripped
    assert "<action " in stripped
    assert "body" in stripped


def test_b4_materialize_variant_excludes_bucket(
    tiny_stream1: tuple[Path, Path], tmp_path: Path
) -> None:
    stream1, trajs = tiny_stream1
    parent = tmp_path / "parent"
    convert_dir(stream1_dir=stream1, trajectory_dirs=[trajs], out_dir=parent)
    split_family_level(dataset_root=parent, strict_coverage=False, seed="phase3-test")

    variant = tmp_path / "main_only"
    spec = AblationSpec(
        name="main_only_no_analysis",
        strip_analysis=True,
        exclude_buckets=frozenset({"contrast_pairs", "naturalized_pairs", "adversarial"}),
    )
    summary = materialize_variant(parent_root=parent, out_root=variant, spec=spec)

    # Only main bucket is populated.
    assert summary["buckets"]["main"]["included"] == 2
    assert summary["buckets"]["contrast_pairs"]["excluded_bucket"] is True
    assert summary["buckets"]["naturalized_pairs"]["excluded_bucket"] is True
    assert summary["buckets"]["adversarial"]["excluded_bucket"] is True

    # <analysis> blocks stripped.
    main = (variant / "llamafactory" / "agent_sft_main.jsonl").read_text(encoding="utf-8")
    for line in main.splitlines():
        row = json.loads(line)
        for m in row["messages"]:
            if m["role"] == "assistant":
                assert "<analysis>" not in m["content"]
                assert "<action" in m["content"]

    # Empty excluded buckets exist with zero rows.
    contrast_path = variant / "llamafactory" / "agent_sft_contrast_pairs.jsonl"
    assert contrast_path.read_text(encoding="utf-8") == ""
