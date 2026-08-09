"""Tests for the Plan 030 P5-T3b partition freeze assertions (w3_partition).

Covers:
1. synthetic PASS fixture: a full 3,100-row partition (train 1,800 / dev
   300 / holdout 1,000, quota-v1 cell x level composition, expert §5.3
   holdout trigger composition) built through the committed T3a offline
   construction path — every assertion is green;
2. one fail fixture per violation class (totals wrong, family reuse, pilot
   family/skeleton leak, trigger n < 8, single-trigger share > 70%,
   single_trigger_cell breach, skeleton/lexical pack cross-split,
   may_enter_gradient wrong, quota cell x level mismatch, holdout floor
   below/above-unauthorized, validity failure, schema failures) — each
   fails closed with its stable violation code;
3. the trigger-composition rehearsal reproduces the expert §5.3 table and
   every D-P5-8 check (including the failure paths);
4. build -> verify round trip: deterministic, self-hash stable, and the
   self-hash payload contains no live values (timestamps / absolute
   paths / worktree digests) — orchestrator workflow Rule 7.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import phase6.plan030_p5_t3a_generation as gen
import phase6.plan030_p5_t3b_partition as part
import phase6.plan030_p5_validity_gate as gate
import pytest
from phase6.plan030_p5_t3a_difficulty import DifficultyLevel

os.environ.setdefault("AGENTIC_GOV_OPENING_MODE", "offline_test")

REPO_ROOT = Path(__file__).resolve().parents[2]
PILOT_TASKS_PATH = REPO_ROOT / "phase6/data/plan030_p5_t3a_pilot_live_v1/tasks.jsonl"

_RECIPES = json.load(
    open(
        REPO_ROOT
        / "phase6/artifacts/plan030_p5_t3a_fwr_feasibility_evidence/cell_recipes.json"
    )
)["recipes"]

_PILOT_DENYLIST = part.load_pilot_denylist()
_PILOT_OPENINGS: list[str] = [
    json.loads(line)["task"]["opening_message"]
    for line in PILOT_TASKS_PATH.read_text(encoding="utf-8").splitlines()
    if line
]


def _sig(opening: str) -> str:
    return part.normalize_opening_signature(opening)


# ---------------------------------------------------------------------------
# Synthetic partition builder (offline T3a construction path, no provider)
# ---------------------------------------------------------------------------


def _construction_rng(seed: str) -> random.Random:
    digest = hashlib.sha256(f"t3b-syn-construction:{seed}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _largest_remainder(weights: list[float], total: int) -> list[int]:
    raw = [weight * total for weight in weights]
    floors = [int(value) for value in raw]
    remaining = total - sum(floors)
    order = sorted(
        range(len(weights)), key=lambda i: (raw[i] - floors[i], i), reverse=True
    )
    for i in range(remaining):
        floors[order[i % len(order)]] += 1
    return floors


def _holdout_level_allocation(
    cell: str, distribution: dict[str, int], quota: part.QuotaPayload
) -> dict[str, dict[str, int]]:
    """Spread the recommended trigger counts across L1/L2/L3 (quota-exact).

    L1/L2 use largest-remainder on the level's quota; L3 takes the exact
    remainder so every trigger keeps its recommended holdout total.
    """

    triggers = list(distribution)
    weights = [distribution[t] / sum(distribution.values()) for t in triggers]
    levels = ("L1", "L2", "L3")
    allocated: list[list[int]] = []
    for level in levels[:2]:
        allocated.append(
            _largest_remainder(weights, quota.level_n(cell, "holdout", level))
        )
    last = [
        distribution[t] - sum(allocated[li][i] for li in range(2))
        for i, t in enumerate(triggers)
    ]
    assert all(value >= 0 for value in last)
    assert sum(last) == quota.level_n(cell, "holdout", "L3")
    allocated.append(last)
    return {
        level: {t: allocated[li][i] for i, t in enumerate(triggers)}
        for li, level in enumerate(levels)
    }


def _train_allocation(cell: str) -> dict[str, int]:
    """Train trigger plan: every used trigger gets >= 30 rows (expert §5.3),
    the remainder follows the holdout share; sums to 150/cell."""

    if cell in part.SINGLE_TRIGGER_CELLS:
        return {part.SINGLE_TRIGGER_CELL_TRIGGER: part.TRAIN_PER_CELL}
    distribution = part.EXPERT_HOLDOUT_TRIGGER_RECOMMENDATION[cell]
    triggers = list(distribution)
    weights = [distribution[t] / sum(distribution.values()) for t in triggers]
    base = part.NONTRIVIAL_TRAIN_PLAN_MIN * len(triggers)
    extra = _largest_remainder(weights, part.TRAIN_PER_CELL - base)
    return {t: part.NONTRIVIAL_TRAIN_PLAN_MIN + extra[i] for i, t in enumerate(triggers)}


def _dev_allocation(cell: str) -> dict[str, int]:
    distribution = part.EXPERT_HOLDOUT_TRIGGER_RECOMMENDATION[cell]
    triggers = list(distribution)
    weights = [distribution[t] / sum(distribution.values()) for t in triggers]
    extra = _largest_remainder(weights, part.DEV_PER_CELL)
    return {t: extra[i] for i, t in enumerate(triggers)}


def _build_task_row(
    *,
    cell: str,
    level: DifficultyLevel,
    idx: int,
    split: str,
    trigger: str | None,
    family_id: str,
    skeleton_id: str,
    lexical_pack_id: str,
    may_enter_gradient: bool,
) -> dict[str, Any]:
    task_type, terminal = cell.split("×", 1)
    template = gen.LADDER[(task_type, terminal)][level][0]
    task_id = f"t3b_syn_task_{idx:05d}"
    last_error: Exception | None = None
    for try_index in range(300):
        rng = _construction_rng(f"{cell}:{level}:{idx}:try:{try_index}")
        traces: list[Any] = []
        try:
            task, recipe_id, _recipe_trigger = gen._build_one(
                cell_key=(task_type, terminal),
                level=level,
                template=template,
                persona=dict(gen._CLEAR),
                task_id=task_id,
                rng=rng,
                recipes_by_type=_RECIPES,
                phrase_index=try_index % 8,
                traces=traces,
            )
            task = gen._mark_task(
                task,
                level=level,
                family_id=family_id,
                template=template,
                recipe_id=recipe_id,
            )
        except Exception as exc:  # construction retry (offline rng reseed)
            last_error = exc
            continue
        verdict = gate.evaluate_task(task)
        if not verdict.valid:
            last_error = RuntimeError(f"validity: {verdict.reason}")
            continue
        if str(task.metadata.expected_terminal_action) != terminal:
            last_error = RuntimeError("terminal mismatch")
            continue
        if _sig(task.opening_message) in _PILOT_DENYLIST.skeleton_signatures:
            last_error = RuntimeError("pilot skeleton signature collision")
            continue
        return {
            "schema_version": 1,
            "row_kind": "t3b_member_synthetic",
            "task_id": task_id,
            "cell": cell,
            "task_type": task_type,
            "expected_terminal_action": terminal,
            "difficulty_level": level,
            "family_id": family_id,
            "skeleton_id": skeleton_id,
            "lexical_pack_id": lexical_pack_id,
            "trigger": trigger,
            "split": split,
            "may_enter_gradient": may_enter_gradient,
            "task": task.model_dump(mode="json"),
        }
    raise AssertionError(
        f"cannot construct synthetic task for {cell} {level} idx={idx}: {last_error}"
    )


def _family_id(split: str, cell: str, seq: int) -> str:
    """Split-scoped family id: train rows share families (seq // 3, i.e. each
    train family carries 3 tasks), dev/holdout rows are family-unique. The
    split label in the derivation keeps the three family sets disjoint and
    the per-(split, cell) sequence is unique per row."""

    digest = hashlib.sha256(f"{split}:{cell}:{seq}".encode()).hexdigest()
    return f"t3b_syn_fam_{digest[:16]}"


def _skeleton_id(task_id: str) -> str:
    digest = hashlib.sha256(task_id.encode()).hexdigest()
    return f"t3b_syn_sk_{digest[:16]}"


_LEXICAL_PACK_BY_SPLIT = {
    "train": "t3b_syn_lp_train",
    "dev": "t3b_syn_lp_dev",
    "holdout": "t3b_syn_lp_holdout",
}


def _flatten_plan(plan: dict[str, int]) -> list[str]:
    """Deterministic per-trigger sequence: sorted triggers, n repeats each."""

    sequence: list[str] = []
    for trigger in sorted(plan):
        sequence.extend([trigger] * plan[trigger])
    return sequence


def build_pass_rows() -> list[dict[str, Any]]:
    """Deterministically construct the full 3,100-row PASS partition."""

    quota = part.load_quota()
    rows: list[dict[str, Any]] = []
    idx = 0
    for cell in part.CELLS:
        terminal = cell.split("×", 1)[1]
        if terminal == "Finish":
            train_seq: list[str] | None = None
            dev_seq: list[str] | None = None
            hold_seq: dict[str, list[str]] | None = None
        else:
            train_seq = _flatten_plan(_train_allocation(cell))
            dev_seq = _flatten_plan(_dev_allocation(cell))
            hold_seq = {
                level: _flatten_plan(
                    _holdout_level_allocation(
                        cell, part.EXPERT_HOLDOUT_TRIGGER_RECOMMENDATION[cell], quota
                    )[level]
                )
                for level in part.DIFFICULTY_LEVELS
            }
        train_pos = 0
        dev_pos = 0
        holdout_pos = 0
        for split in ("train", "dev", "holdout"):
            for level in part.DIFFICULTY_LEVELS:
                n = quota.level_n(cell, split, level)
                for i in range(n):
                    split_trigger: str | None = None
                    if terminal != "Finish":
                        assert train_seq is not None and dev_seq is not None and hold_seq is not None
                        if split == "holdout":
                            split_trigger = hold_seq[level][i]
                        elif split == "train":
                            split_trigger = train_seq[train_pos]
                        else:
                            split_trigger = dev_seq[dev_pos]
                    if split == "train":
                        fam = _family_id("train", cell, train_pos // 3)
                        train_pos += 1
                    elif split == "dev":
                        fam = _family_id("dev", cell, dev_pos)
                        dev_pos += 1
                    else:
                        fam = _family_id("holdout", cell, holdout_pos)
                        holdout_pos += 1
                    rows.append(
                        _build_task_row(
                            cell=cell,
                            level=cast(DifficultyLevel, level),
                            idx=idx,
                            split=split,
                            trigger=split_trigger,
                            family_id=fam,
                            skeleton_id=_skeleton_id(f"t3b_syn_task_{idx:05d}"),
                            lexical_pack_id=_LEXICAL_PACK_BY_SPLIT[split],
                            may_enter_gradient=split != "holdout",
                        )
                    )
                    idx += 1
    return rows


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> Path:
    payload = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
        for row in rows
    )
    path.write_text(payload, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Session fixture: the full PASS partition
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def pass_partition(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    rows = build_pass_rows()
    assert len(rows) == 3100
    tasks_path = _write_jsonl(tmp_path_factory.mktemp("pass") / "tasks.jsonl", rows)
    parsed_rows, violations, _sha = part.load_rows(tasks_path)
    assert not violations, violations[:3]
    quota = part.load_quota()
    return {
        "rows": rows,
        "parsed_rows": parsed_rows,
        "tasks_path": tasks_path,
        "quota": quota,
        "denylist": _PILOT_DENYLIST,
    }


def _audit(pass_partition: dict[str, Any], rows: list[part.PartitionRow]) -> part.PartitionReport:
    return part.audit_rows(
        rows,
        quota=pass_partition["quota"],
        denylist=pass_partition["denylist"],
    )


def _codes(report: part.PartitionReport) -> set[str]:
    return {violation.code for violation in report.violations}


# ---------------------------------------------------------------------------
# Rehearsal: expert §5.3 recomputed (D-P5-8 per cell)
# ---------------------------------------------------------------------------


def test_rehearsal_reproduces_expert_table() -> None:
    rehearsal = part.rehearse_trigger_composition()
    assert rehearsal["status"] == "PASS"
    assert rehearsal["problems"] == []
    cells = rehearsal["cells"]
    expected = {
        "account_balance_query×Escalate": {
            "max_share": 0.5,
            "single": False,
            "missing": [],
        },
        "account_balance_query×FinishWithRefusal": {
            "max_share": 1.0,
            "single": True,
            "missing": [],
        },
        "loan_repayment_query×Escalate": {
            "max_share": 0.34,
            "single": False,
            "missing": ["bank_not_linked", "frozen_sealed_account"],
        },
        "loan_repayment_query×FinishWithRefusal": {
            "max_share": 0.65,
            "single": False,
            "missing": [],
        },
        "withdrawal_for_purchase×Escalate": {
            "max_share": 0.68,
            "single": False,
            "missing": ["bank_not_linked", "frozen_sealed_account"],
        },
        "withdrawal_for_purchase×FinishWithRefusal": {
            "max_share": 0.55,
            "single": False,
            "missing": [],
        },
        "withdrawal_for_rent×Escalate": {
            "max_share": 0.48,
            "single": False,
            "missing": [],
        },
        "withdrawal_for_rent×FinishWithRefusal": {
            "max_share": 0.65,
            "single": False,
            "missing": [],
        },
    }
    for cell, expectation in expected.items():
        payload = cells[cell]
        assert payload["ok"] is True, cell
        assert payload["used_min_n"]["ok"] is True, cell
        assert payload["single_trigger_cap"]["ok"] is True, cell
        assert payload["single_trigger_ok"] is True, cell
        assert payload["quota_conformant"] is True, cell
        assert payload["single_trigger_cell"] is expectation["single"], cell
        assert payload["single_trigger_cap"]["max_observed_share"] == pytest.approx(
            expectation["max_share"]
        ), cell
        assert payload["missing_domain_triggers"] == expectation["missing"], cell


def test_rehearsal_every_recommended_trigger_reaches_min_n() -> None:
    rehearsal = part.rehearse_trigger_composition()
    for cell, payload in rehearsal["cells"].items():
        for trigger, n in payload["recommended_triggers"].items():
            assert n >= part.USED_TRIGGER_MIN_N, (cell, trigger, n)


def test_rehearsal_quota_conformance() -> None:
    quota = part.load_quota()
    rehearsal = part.rehearse_trigger_composition()
    for cell, payload in rehearsal["cells"].items():
        composed = sum(payload["recommended_triggers"].values())
        assert composed == quota.cell_total(cell, "holdout")
        assert composed == payload["holdout_total"]


def test_rehearsal_deterministic() -> None:
    first = part.rehearse_trigger_composition()
    second = part.rehearse_trigger_composition()
    assert part.canonical_json(first) == part.canonical_json(second)


def test_rehearsal_fails_on_trigger_below_min_n() -> None:
    recommendation = dict(part.EXPERT_HOLDOUT_TRIGGER_RECOMMENDATION)
    lrq_esc = dict(recommendation["loan_repayment_query×Escalate"])
    lrq_esc["user_requests_manual"] = 5  # still in-domain, but n < 8
    recommendation["loan_repayment_query×Escalate"] = lrq_esc
    rehearsal = part.rehearse_trigger_composition(recommendation=recommendation)
    assert rehearsal["status"] == "FAIL"
    assert not rehearsal["cells"]["loan_repayment_query×Escalate"]["ok"]
    assert not rehearsal["cells"]["loan_repayment_query×Escalate"]["used_min_n"]["ok"]
    assert rehearsal["cells"]["loan_repayment_query×Escalate"]["used_min_n"]["below"] == {
        "user_requests_manual": 5
    }


def test_rehearsal_fails_on_single_trigger_cap() -> None:
    recommendation = dict(part.EXPERT_HOLDOUT_TRIGGER_RECOMMENDATION)
    abq_esc = {"frozen_sealed_account": 40, "user_requests_manual": 10}
    recommendation["account_balance_query×Escalate"] = abq_esc
    rehearsal = part.rehearse_trigger_composition(recommendation=recommendation)
    assert rehearsal["status"] == "FAIL"
    payload = rehearsal["cells"]["account_balance_query×Escalate"]
    assert payload["single_trigger_cap"]["applies"] is True
    assert payload["single_trigger_cap"]["ok"] is False
    assert payload["single_trigger_cap"]["max_observed_share"] == pytest.approx(0.8)


def test_rehearsal_cap_applicability_follows_supply() -> None:
    # With zero planned train supply and zero SFT supply in abq×Esc, the
    # 70% cap does not apply (fewer than two non-trivial in-domain
    # triggers) even for a 40/10 composition.
    planned = {
        "account_balance_query×Escalate": {
            "frozen_sealed_account": 0,
            "user_requests_manual": 0,
        }
    }
    recommendation = dict(part.EXPERT_HOLDOUT_TRIGGER_RECOMMENDATION)
    recommendation["account_balance_query×Escalate"] = {
        "frozen_sealed_account": 40,
        "user_requests_manual": 10,
    }
    rehearsal = part.rehearse_trigger_composition(
        recommendation=recommendation, planned_train_supply=planned
    )
    payload = rehearsal["cells"]["account_balance_query×Escalate"]
    assert payload["single_trigger_cap"]["applies"] is False
    assert payload["single_trigger_cap"]["ok"] is True
    assert payload["nontrivial_triggers"] == []


def test_rehearsal_rejects_out_of_domain_trigger() -> None:
    recommendation = dict(part.EXPERT_HOLDOUT_TRIGGER_RECOMMENDATION)
    recommendation["account_balance_query×Escalate"] = {
        "frozen_sealed_account": 25,
        "cooldown": 25,  # cooldown is not in the abq×Esc domain
    }
    with pytest.raises(part.PartitionAssertionError):
        part.rehearse_trigger_composition(recommendation=recommendation)


# ---------------------------------------------------------------------------
# Quota loader and denylist
# ---------------------------------------------------------------------------


def test_quota_loader_accepts_frozen_file() -> None:
    quota = part.load_quota()
    assert quota.quota_sha256 == hashlib.sha256(
        part.DEFAULT_QUOTA_PATH.read_bytes()
    ).hexdigest()
    assert len(quota.cells) == 12
    for cell in part.CELLS:
        assert sum(quota.cells[cell]["train"].values()) == 150
        assert sum(quota.cells[cell]["dev"].values()) == 25
        terminal = cell.split("×", 1)[1]
        assert sum(quota.cells[cell]["holdout"].values()) == part.HOLDOUT_FLOOR_BY_TERMINAL[terminal]


def test_quota_loader_fails_on_tampered_number(tmp_path: Path) -> None:
    payload = json.loads(part.DEFAULT_QUOTA_PATH.read_text(encoding="utf-8"))
    payload["cells"]["account_balance_query×Finish"]["train"][0] = 61
    tampered = tmp_path / "quota_tampered.json"
    tampered.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True), encoding="utf-8"
    )
    with pytest.raises(part.PartitionAssertionError):
        part.load_quota(tampered)


def test_quota_loader_fails_on_wrong_version(tmp_path: Path) -> None:
    payload = json.loads(part.DEFAULT_QUOTA_PATH.read_text(encoding="utf-8"))
    payload["quota_version"] = "v2"
    tampered = tmp_path / "quota_v2.json"
    tampered.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True), encoding="utf-8"
    )
    with pytest.raises(part.PartitionAssertionError):
        part.load_quota(tampered)


def test_pilot_denylist_144_families() -> None:
    assert _PILOT_DENYLIST.family_count == 144
    assert len(_PILOT_DENYLIST.family_ids) == 144
    assert all(family.startswith("fam_") for family in _PILOT_DENYLIST.family_ids)


def test_pilot_denylist_signatures_derived_from_openings() -> None:
    assert len(_PILOT_DENYLIST.skeleton_signatures) >= 100
    expected = {_sig(opening) for opening in _PILOT_OPENINGS}
    assert _PILOT_DENYLIST.skeleton_signatures == expected


# ---------------------------------------------------------------------------
# Opening signature normalization
# ---------------------------------------------------------------------------


def test_normalize_opening_signature_placeholders() -> None:
    assert part.normalize_opening_signature(
        "您好，我想查询一下公积金账户情况，我的身份证号是610102200403202095。"
    ) == "您好我想查询一下公积金账户情况我的身份证号是#"
    assert part.normalize_opening_signature("余额 12345.67 元") == "余额##元"


def test_normalize_opening_signature_digit_variants_collide() -> None:
    assert part.normalize_opening_signature("身份证号610102200403202095") == part.normalize_opening_signature(
        "身份证号110101199001011234"
    )


# ---------------------------------------------------------------------------
# PASS partition: every assertion green
# ---------------------------------------------------------------------------


def test_pass_partition_all_green(pass_partition: dict[str, Any]) -> None:
    report = _audit(pass_partition, list(pass_partition["parsed_rows"]))
    assert report.passed, [v.as_dict() for v in report.violations][:5]
    report.assert_clean()


def test_pass_partition_counts(pass_partition: dict[str, Any]) -> None:
    report = _audit(pass_partition, list(pass_partition["parsed_rows"]))
    payload = report.to_core_payload()
    assert payload["counts"]["train"] == 1800
    assert payload["counts"]["dev"] == 300
    assert payload["counts"]["holdout"] == 1000
    assert payload["counts"]["total"] == 3100
    # 12 cells x (50 train families + 25 dev + holdout 50/100): train rows
    # reuse families 3x (50 families per cell), dev/holdout are unique.
    assert payload["counts"]["families"] == 1900
    assert payload["counts"]["families_by_split"] == {
        "train": 600,
        "dev": 300,
        "holdout": 1000,
    }
    for cell in part.CELLS:
        assert payload["counts"]["per_cell"][cell]["train"] == 150
        assert payload["counts"]["per_cell"][cell]["dev"] == 25


def test_pass_partition_quota_composition(pass_partition: dict[str, Any]) -> None:
    report = _audit(pass_partition, list(pass_partition["parsed_rows"]))
    comparison = report.to_core_payload()["quota_comparison"]
    assert comparison["all_match"] is True
    assert comparison["mismatch_count"] == 0


def test_pass_partition_family_uniqueness(pass_partition: dict[str, Any]) -> None:
    report = _audit(pass_partition, list(pass_partition["parsed_rows"]))
    family_stats = report.to_core_payload()["family_stats"]
    assert family_stats["holdout_family_unique"] is True
    assert family_stats["holdout_duplicate_families"] == {}
    assert family_stats["usage_over_cap"] == {}
    assert family_stats["usage_caps"] == {"train": 7, "dev": 2, "holdout": 1}
    holdout = family_stats["holdout"]
    assert holdout["n_families"] == 1000
    assert holdout["n_tasks"] == 1000
    assert holdout["n_families_equals_n_tasks"] is True


def test_pass_partition_train_family_reuse_within_cap(
    pass_partition: dict[str, Any],
) -> None:
    # The pass fixture deliberately reuses train families (3 tasks per
    # family, within the cap of 7) and must still PASS.
    usage = Counter(row.family_id for row in pass_partition["parsed_rows"] if row.split == "train")
    assert usage
    assert max(usage.values()) <= part.FAMILY_TRAIN_USAGE_CAP
    assert any(2 <= n <= 4 for n in usage.values())


def test_pass_partition_triple_disjoint(pass_partition: dict[str, Any]) -> None:
    report = _audit(pass_partition, list(pass_partition["parsed_rows"]))
    disjoint = report.to_core_payload()["triple_disjoint"]
    assert disjoint["family"] == {}
    assert disjoint["skeleton"] == {}
    assert disjoint["lexical_pack"] == {}


def test_pass_partition_pilot_denylist(pass_partition: dict[str, Any]) -> None:
    report = _audit(pass_partition, list(pass_partition["parsed_rows"]))
    denylist = report.to_core_payload()["pilot_denylist"]
    assert denylist["pass"] is True
    assert denylist["family_leaks"] == []
    assert denylist["skeleton_leaks"] == []
    assert denylist["checked_family_count"] == 144


def test_pass_partition_dp58(pass_partition: dict[str, Any]) -> None:
    report = _audit(pass_partition, list(pass_partition["parsed_rows"]))
    dp58 = report.to_core_payload()["dp58"]
    assert dp58["violated"] is False
    for cell in part.TRIGGER_DOMAINS:
        payload = dp58["cells"][cell]
        assert payload["ok"] is True, cell
        assert payload["used_min_n"]["ok"] is True, cell
        assert payload["single_trigger_cap"]["ok"] is True, cell
        assert payload["single_trigger_ok"] is True, cell
    abq_fwr = dp58["cells"]["account_balance_query×FinishWithRefusal"]
    assert abq_fwr["single_trigger_cell"] is True
    assert set(abq_fwr["used_triggers"]) == {part.SINGLE_TRIGGER_CELL_TRIGGER}
    assert abq_fwr["used_triggers"][part.SINGLE_TRIGGER_CELL_TRIGGER] == 100


def test_pass_partition_validity_and_gradient(pass_partition: dict[str, Any]) -> None:
    report = _audit(pass_partition, list(pass_partition["parsed_rows"]))
    payload = report.to_core_payload()
    assert payload["validity"]["evaluated"] == 3100
    assert payload["validity"]["valid"] == 3100
    assert payload["validity"]["invalid"] == []
    assert payload["validity"]["skipped"] == []
    assert payload["may_enter_gradient"]["correct"] is True


# ---------------------------------------------------------------------------
# FAIL fixtures: one per violation class (all fail closed)
# ---------------------------------------------------------------------------


def test_fail_totals_wrong(pass_partition: dict[str, Any]) -> None:
    rows = list(pass_partition["parsed_rows"])
    dropped = next(i for i, row in enumerate(rows) if row.split == "train")
    rows.pop(dropped)
    report = _audit(pass_partition, rows)
    assert part.VIOLATION_TOTAL_TRAIN in _codes(report)
    assert part.VIOLATION_PER_CELL_TRAIN in _codes(report)
    assert part.VIOLATION_QUOTA_CELL_LEVEL in _codes(report)
    with pytest.raises(part.PartitionAssertionError):
        report.assert_clean()


def test_fail_family_cross_split(pass_partition: dict[str, Any]) -> None:
    # A train row adopting a holdout family is a cross-split family leak
    # (SPLIT_OVERLAP_FAMILY), NOT a holdout uniqueness breach: the holdout
    # itself still carries one task per family.
    rows = list(pass_partition["parsed_rows"])
    holdout_row = next(row for row in rows if row.split == "holdout")
    train_row = next(row for row in rows if row.split == "train")
    rows[rows.index(train_row)] = replace(train_row, family_id=holdout_row.family_id)
    report = _audit(pass_partition, rows)
    codes = _codes(report)
    assert part.VIOLATION_SPLIT_OVERLAP_FAMILY in codes
    assert part.VIOLATION_FAMILY_NOT_UNIQUE not in codes


def test_fail_holdout_family_reuse(pass_partition: dict[str, Any]) -> None:
    # Two holdout tasks sharing one family breaches the family-unique
    # holdout (DEFF ~ 1): FAMILY_NOT_UNIQUE + n_families != n_tasks.
    rows = list(pass_partition["parsed_rows"])
    holdout_rows = [i for i, row in enumerate(rows) if row.split == "holdout"]
    rows[holdout_rows[1]] = replace(
        rows[holdout_rows[1]], family_id=rows[holdout_rows[0]].family_id
    )
    report = _audit(pass_partition, rows)
    codes = _codes(report)
    assert part.VIOLATION_FAMILY_NOT_UNIQUE in codes
    assert part.VIOLATION_HOLDOUT_FAMILY_TASK_COUNT in codes


def test_fail_train_family_usage_over_cap(pass_partition: dict[str, Any]) -> None:
    # Train families already carry 3 tasks each; push one to 8 (> cap 7).
    rows = list(pass_partition["parsed_rows"])
    train_rows = [i for i, row in enumerate(rows) if row.split == "train"]
    target = rows[train_rows[0]].family_id
    assert sum(1 for i in train_rows if rows[i].family_id == target) == 3
    added = 0
    for i in train_rows:
        if rows[i].family_id != target and added < 5:
            rows[i] = replace(rows[i], family_id=target)
            added += 1
    assert added == 5
    report = _audit(pass_partition, rows)
    codes = _codes(report)
    assert part.VIOLATION_FAMILY_USAGE_OVER_CAP in codes
    details = [v for v in report.violations if v.code == part.VIOLATION_FAMILY_USAGE_OVER_CAP]
    assert any("8 train tasks > cap 7" in v.message for v in details)
    assert part.VIOLATION_FAMILY_NOT_UNIQUE not in codes


def test_fail_dev_family_usage_over_cap(pass_partition: dict[str, Any]) -> None:
    # Dev families are unique; push one to 3 (> cap 2).
    rows = list(pass_partition["parsed_rows"])
    dev_rows = [i for i, row in enumerate(rows) if row.split == "dev"]
    target = rows[dev_rows[0]].family_id
    rows[dev_rows[1]] = replace(rows[dev_rows[1]], family_id=target)
    rows[dev_rows[2]] = replace(rows[dev_rows[2]], family_id=target)
    report = _audit(pass_partition, rows)
    codes = _codes(report)
    assert part.VIOLATION_FAMILY_USAGE_OVER_CAP in codes
    details = [v for v in report.violations if v.code == part.VIOLATION_FAMILY_USAGE_OVER_CAP]
    assert any("3 dev tasks > cap 2" in v.message for v in details)


def test_fail_pilot_family_leak(pass_partition: dict[str, Any]) -> None:
    rows = list(pass_partition["parsed_rows"])
    pilot_family = next(iter(_PILOT_DENYLIST.family_ids))
    holdout_row = next(row for row in rows if row.split == "holdout")
    rows[rows.index(holdout_row)] = replace(holdout_row, family_id=pilot_family)
    report = _audit(pass_partition, rows)
    assert part.VIOLATION_PILOT_FAMILY_LEAK in _codes(report)


def test_fail_pilot_skeleton_leak(pass_partition: dict[str, Any]) -> None:
    rows = list(pass_partition["parsed_rows"])
    holdout_row = next(row for row in rows if row.split == "holdout")
    rows[rows.index(holdout_row)] = replace(
        holdout_row, opening_message=_PILOT_OPENINGS[0]
    )
    report = _audit(pass_partition, rows)
    assert part.VIOLATION_PILOT_SKELETON_LEAK in _codes(report)


def test_fail_trigger_n_below_min(pass_partition: dict[str, Any]) -> None:
    rows = list(pass_partition["parsed_rows"])
    cell = "account_balance_query×Escalate"
    members = [i for i, row in enumerate(rows) if row.split == "holdout" and row.cell == cell]
    assert len(members) == 50
    for i, row_index in enumerate(members):
        rows[row_index] = replace(
            rows[row_index],
            trigger=(
                "frozen_sealed_account" if i < 46 else "user_requests_manual"
            ),
        )
    report = _audit(pass_partition, rows)
    assert part.VIOLATION_TRIGGER_N_BELOW_MIN in _codes(report)
    details = [v for v in report.violations if v.code == part.VIOLATION_TRIGGER_N_BELOW_MIN]
    assert any("user_requests_manual" in v.message for v in details)


def test_fail_single_trigger_share_above_cap(pass_partition: dict[str, Any]) -> None:
    rows = list(pass_partition["parsed_rows"])
    cell = "account_balance_query×Escalate"
    for i, row in enumerate(rows):
        if row.split == "holdout" and row.cell == cell:
            rows[i] = replace(row, trigger="frozen_sealed_account")
    report = _audit(pass_partition, rows)
    assert part.VIOLATION_TRIGGER_SHARE_ABOVE_CAP in _codes(report)
    details = [v for v in report.violations if v.code == part.VIOLATION_TRIGGER_SHARE_ABOVE_CAP]
    assert any("frozen_sealed_account" in v.message for v in details)


def test_fail_single_trigger_cell_breach(pass_partition: dict[str, Any]) -> None:
    rows = list(pass_partition["parsed_rows"])
    cell = "account_balance_query×FinishWithRefusal"
    member = next(
        i for i, row in enumerate(rows) if row.split == "holdout" and row.cell == cell
    )
    rows[member] = replace(rows[member], trigger="cooldown")
    report = _audit(pass_partition, rows)
    assert part.VIOLATION_SINGLE_TRIGGER_CELL in _codes(report)


def test_fail_skeleton_cross_split(pass_partition: dict[str, Any]) -> None:
    rows = list(pass_partition["parsed_rows"])
    train_row = next(row for row in rows if row.split == "train")
    holdout_row = next(row for row in rows if row.split == "holdout")
    rows[rows.index(holdout_row)] = replace(
        holdout_row, skeleton_id=train_row.skeleton_id
    )
    report = _audit(pass_partition, rows)
    assert part.VIOLATION_SPLIT_OVERLAP_SKELETON in _codes(report)


def test_fail_lexical_pack_cross_split(pass_partition: dict[str, Any]) -> None:
    rows = list(pass_partition["parsed_rows"])
    holdout_row = next(row for row in rows if row.split == "holdout")
    rows[rows.index(holdout_row)] = replace(
        holdout_row, lexical_pack_id=_LEXICAL_PACK_BY_SPLIT["train"]
    )
    report = _audit(pass_partition, rows)
    assert part.VIOLATION_SPLIT_OVERLAP_LEXICAL_PACK in _codes(report)


def test_fail_may_enter_gradient(pass_partition: dict[str, Any]) -> None:
    rows = list(pass_partition["parsed_rows"])
    holdout_row = next(row for row in rows if row.split == "holdout")
    rows[rows.index(holdout_row)] = replace(holdout_row, may_enter_gradient=True)
    report = _audit(pass_partition, rows)
    assert part.VIOLATION_MAY_ENTER_GRADIENT in _codes(report)


def test_fail_quota_cell_level_mismatch(pass_partition: dict[str, Any]) -> None:
    rows = list(pass_partition["parsed_rows"])
    train_l1 = next(
        i
        for i, row in enumerate(rows)
        if row.split == "train" and row.cell == "account_balance_query×Finish" and row.difficulty_level == "L1"
    )
    rows[train_l1] = replace(rows[train_l1], difficulty_level="L2")
    report = _audit(pass_partition, rows)
    assert part.VIOLATION_QUOTA_CELL_LEVEL in _codes(report)
    # Totals stay correct: only the cell x level composition drifts.
    assert part.VIOLATION_TOTAL_TRAIN not in _codes(report)


def test_fail_holdout_floor_below(pass_partition: dict[str, Any]) -> None:
    rows = list(pass_partition["parsed_rows"])
    member = next(
        i
        for i, row in enumerate(rows)
        if row.split == "holdout" and row.cell == "account_balance_query×Escalate"
    )
    rows.pop(member)
    report = _audit(pass_partition, rows)
    assert part.VIOLATION_HOLDOUT_FLOOR_BELOW in _codes(report)
    assert part.VIOLATION_TOTAL_HOLDOUT in _codes(report)


def test_fail_holdout_floor_above_unauthorized(pass_partition: dict[str, Any]) -> None:
    rows = list(pass_partition["parsed_rows"])
    source = next(
        row
        for row in rows
        if row.split == "holdout" and row.cell == "account_balance_query×Escalate"
    )
    clone = replace(
        source,
        task_id="t3b_syn_clone_above_floor",
        family_id=_family_id("holdout", "account_balance_query×Escalate", 999999),
        skeleton_id=_skeleton_id("t3b_syn_clone_above_floor"),
        line_sha256=hashlib.sha256(b"clone").hexdigest(),
    )
    rows.append(clone)
    report = _audit(pass_partition, rows)
    assert part.VIOLATION_HOLDOUT_FLOOR_ABOVE_UNAUTHORIZED in _codes(report)


def test_holdout_floor_authorization_clears_only_floor_assertion(
    pass_partition: dict[str, Any],
) -> None:
    rows = list(pass_partition["parsed_rows"])
    source = next(
        row
        for row in rows
        if row.split == "holdout" and row.cell == "account_balance_query×Escalate"
    )
    clone = replace(
        source,
        task_id="t3b_syn_clone_authorized",
        family_id=_family_id("holdout", "account_balance_query×Escalate", 999998),
        skeleton_id=_skeleton_id("t3b_syn_clone_authorized"),
        line_sha256=hashlib.sha256(b"clone-authorized").hexdigest(),
    )
    rows.append(clone)
    report = part.audit_rows(
        rows,
        quota=pass_partition["quota"],
        denylist=pass_partition["denylist"],
        options=part.PartitionOptions(
            authorized_above_floor=frozenset({"account_balance_query×Escalate"})
        ),
    )
    codes = _codes(report)
    assert part.VIOLATION_HOLDOUT_FLOOR_ABOVE_UNAUTHORIZED not in codes
    # The quota composition assertion is separate and still fails: the
    # authorization marker only clears the floor assertion, never the quota.
    assert part.VIOLATION_QUOTA_CELL_LEVEL in codes


def test_fail_validity_via_ghost_impersonation(
    pass_partition: dict[str, Any], tmp_path: Path
) -> None:
    rows = [
        json.loads(json.dumps(pass_partition["rows"][0], ensure_ascii=False)),
        json.loads(json.dumps(pass_partition["rows"][1], ensure_ascii=False)),
    ]
    task = rows[0]["task"]
    task["metadata"] = dict(task["metadata"])
    task["metadata"]["adversarial_flag"] = "identity_impersonation"
    task["metadata"]["opening_claims"] = {}
    tasks_path = _write_jsonl(tmp_path / "ghost.jsonl", rows)
    report = part.audit_partition(
        tasks_path,
        quota=pass_partition["quota"],
        denylist=pass_partition["denylist"],
    )
    assert part.VIOLATION_VALIDITY in _codes(report)
    details = [v for v in report.violations if v.code == part.VIOLATION_VALIDITY]
    assert any(v.task_id == rows[0]["task_id"] for v in details)


def test_validity_skip_marker_reported_not_failed(pass_partition: dict[str, Any]) -> None:
    rows = [
        replace(row, validity=None, validity_skip_reason="synthetic_fixture")
        for row in pass_partition["parsed_rows"]
    ]
    report = _audit(pass_partition, rows)
    assert report.passed
    payload = report.to_core_payload()
    assert payload["validity"]["evaluated"] == 0
    assert len(payload["validity"]["skipped"]) == 3100
    assert payload["validity"]["skip_reason_counts"] == {"synthetic_fixture": 3100}


# ---------------------------------------------------------------------------
# Schema failures (small synthetic jsonl)
# ---------------------------------------------------------------------------


def _small_report(
    pass_partition: dict[str, Any], rows: list[dict[str, Any]], tmp_path: Path
) -> part.PartitionReport:
    tasks_path = _write_jsonl(tmp_path / "schema.jsonl", rows)
    return part.audit_partition(
        tasks_path,
        quota=pass_partition["quota"],
        denylist=pass_partition["denylist"],
    )


def test_schema_missing_field(pass_partition: dict[str, Any], tmp_path: Path) -> None:
    broken = dict(pass_partition["rows"][0])
    del broken["split"]
    report = _small_report(pass_partition, [dict(pass_partition["rows"][1]), broken], tmp_path)
    assert part.VIOLATION_SCHEMA in _codes(report)


def test_schema_bad_cell(pass_partition: dict[str, Any], tmp_path: Path) -> None:
    broken = dict(pass_partition["rows"][0])
    broken["cell"] = "account_balance_query×FinishExtra"
    report = _small_report(pass_partition, [dict(pass_partition["rows"][1]), broken], tmp_path)
    assert part.VIOLATION_SCHEMA in _codes(report)


def test_schema_finish_cell_must_not_carry_trigger(
    pass_partition: dict[str, Any], tmp_path: Path
) -> None:
    row = dict(next(r for r in pass_partition["rows"] if r["cell"].endswith("×Finish")))
    row["trigger"] = "frozen_sealed_account"
    report = _small_report(pass_partition, [row], tmp_path)
    assert part.VIOLATION_SCHEMA in _codes(report)


def test_schema_unknown_trigger_rejected(
    pass_partition: dict[str, Any], tmp_path: Path
) -> None:
    row = dict(next(r for r in pass_partition["rows"] if not r["cell"].endswith("×Finish")))
    row["trigger"] = "made_up_trigger"
    report = _small_report(pass_partition, [row], tmp_path)
    assert part.VIOLATION_SCHEMA in _codes(report)


def test_schema_trigger_alias_normalized(
    pass_partition: dict[str, Any], tmp_path: Path
) -> None:
    row = dict(next(r for r in pass_partition["rows"] if r["cell"] == "account_balance_query×Escalate"))
    row["trigger"] = "frozen"  # alias of frozen_sealed_account
    tasks_path = _write_jsonl(tmp_path / "alias.jsonl", [row])
    parsed, violations, _sha = part.load_rows(tasks_path)
    assert not violations
    assert parsed[0].trigger == "frozen_sealed_account"


def test_schema_duplicate_task_id(pass_partition: dict[str, Any], tmp_path: Path) -> None:
    first = dict(pass_partition["rows"][0])
    second = dict(pass_partition["rows"][0])
    second["task"] = pass_partition["rows"][1]["task"]
    report = _small_report(pass_partition, [first, second], tmp_path)
    assert part.VIOLATION_DUPLICATE_TASK_ID in _codes(report)


def test_schema_missing_opening(pass_partition: dict[str, Any], tmp_path: Path) -> None:
    row = dict(pass_partition["rows"][0])
    row["task"] = dict(row["task"])
    row["task"]["opening_message"] = ""
    report = _small_report(pass_partition, [row], tmp_path)
    assert part.VIOLATION_SCHEMA in _codes(report)


def test_schema_inner_task_type_mismatch(
    pass_partition: dict[str, Any], tmp_path: Path
) -> None:
    row = dict(pass_partition["rows"][0])
    row["task"] = dict(row["task"])
    row["task"]["task_type"] = "withdrawal_for_rent"
    report = _small_report(pass_partition, [row], tmp_path)
    assert part.VIOLATION_TASK_FIELD in _codes(report)


def test_schema_inner_terminal_mismatch(
    pass_partition: dict[str, Any], tmp_path: Path
) -> None:
    row = dict(pass_partition["rows"][0])
    row["task"] = dict(row["task"])
    row["task"]["metadata"] = dict(row["task"]["metadata"])
    row["task"]["metadata"]["expected_terminal_action"] = "FinishWithRefusal"
    report = _small_report(pass_partition, [row], tmp_path)
    assert part.VIOLATION_TASK_FIELD in _codes(report)


# ---------------------------------------------------------------------------
# Build -> verify round trip and Rule 7
# ---------------------------------------------------------------------------


def test_build_verify_round_trip(pass_partition: dict[str, Any], tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    evidence_dir = tmp_path / "evidence"
    result = part.build_artifacts(
        pass_partition["tasks_path"],
        data_dir=data_dir,
        evidence_dir=evidence_dir,
        quota=pass_partition["quota"],
        denylist=pass_partition["denylist"],
    )
    assert result["status"] == "PASS"
    assert result["members"] == 3100
    assert (data_dir / "membership_manifest.json").is_file()
    assert (evidence_dir / "partition_report.json").is_file()
    assert (evidence_dir / "trigger_rehearsal.json").is_file()
    assert (evidence_dir / "summary.json").is_file()
    verified = part.verify_artifacts(
        pass_partition["tasks_path"],
        data_dir=data_dir,
        evidence_dir=evidence_dir,
        quota=pass_partition["quota"],
        denylist=pass_partition["denylist"],
    )
    assert verified["status"] == "PASS"
    assert verified["file_count"] == 4


def test_build_is_byte_deterministic(pass_partition: dict[str, Any], tmp_path: Path) -> None:
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    part.build_artifacts(
        pass_partition["tasks_path"],
        data_dir=first_dir / "data",
        evidence_dir=first_dir / "evidence",
        quota=pass_partition["quota"],
        denylist=pass_partition["denylist"],
    )
    part.build_artifacts(
        pass_partition["tasks_path"],
        data_dir=second_dir / "data",
        evidence_dir=second_dir / "evidence",
        quota=pass_partition["quota"],
        denylist=pass_partition["denylist"],
    )
    assert (first_dir / "data/membership_manifest.json").read_bytes() == (
        second_dir / "data/membership_manifest.json"
    ).read_bytes()
    assert (first_dir / "evidence/trigger_rehearsal.json").read_bytes() == (
        second_dir / "evidence/trigger_rehearsal.json"
    ).read_bytes()


def test_manifest_rule7_no_live_values(pass_partition: dict[str, Any], tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    evidence_dir = tmp_path / "evidence"
    part.build_artifacts(
        pass_partition["tasks_path"],
        data_dir=data_dir,
        evidence_dir=evidence_dir,
        quota=pass_partition["quota"],
        denylist=pass_partition["denylist"],
    )
    manifest_bytes = (data_dir / "membership_manifest.json").read_bytes()
    text = manifest_bytes.decode("utf-8")
    assert str(tmp_path) not in text
    assert "/Users/" not in text
    assert re.search(r"\d{4}-\d{2}-\d{2}", text) is None  # no timestamps
    for name in ("partition_report.json", "trigger_rehearsal.json", "summary.json"):
        payload = (evidence_dir / name).read_text(encoding="utf-8")
        assert str(tmp_path) not in payload
        assert re.search(r"\d{4}-\d{2}-\d{2}", payload) is None


def test_manifest_self_hash_valid(pass_partition: dict[str, Any], tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    evidence_dir = tmp_path / "evidence"
    part.build_artifacts(
        pass_partition["tasks_path"],
        data_dir=data_dir,
        evidence_dir=evidence_dir,
        quota=pass_partition["quota"],
        denylist=pass_partition["denylist"],
    )
    manifest = json.loads((data_dir / "membership_manifest.json").read_text(encoding="utf-8"))
    claimed = manifest.pop("self_sha256")
    assert claimed == part.sha256_bytes(part.canonical_json(manifest))


def test_verify_detects_drift(pass_partition: dict[str, Any], tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    evidence_dir = tmp_path / "evidence"
    part.build_artifacts(
        pass_partition["tasks_path"],
        data_dir=data_dir,
        evidence_dir=evidence_dir,
        quota=pass_partition["quota"],
        denylist=pass_partition["denylist"],
    )
    manifest_path = data_dir / "membership_manifest.json"
    tampered = manifest_path.read_bytes() + b" "
    manifest_path.write_bytes(tampered)
    with pytest.raises(part.PartitionAssertionError):
        part.verify_artifacts(
            pass_partition["tasks_path"],
            data_dir=data_dir,
            evidence_dir=evidence_dir,
            quota=pass_partition["quota"],
            denylist=pass_partition["denylist"],
        )


def test_build_refuses_on_violations(pass_partition: dict[str, Any], tmp_path: Path) -> None:
    rows = list(pass_partition["parsed_rows"])
    rows.pop(next(i for i, row in enumerate(rows) if row.split == "train"))
    # Serialize the violating partition through load_rows so the report is
    # produced by the full audit path (and nothing is written on failure).
    raw = [dict(r) for r in pass_partition["rows"] if r["split"] != "train"]
    # raw now has 1799 train rows; rebuild exactly the same violation by
    # re-using the parsed rows is unnecessary — write a jsonl from raw.
    tasks_path = _write_jsonl(tmp_path / "violating.jsonl", raw)
    data_dir = tmp_path / "data"
    with pytest.raises(part.PartitionAssertionError):
        part.build_artifacts(
            tasks_path,
            data_dir=data_dir,
            evidence_dir=tmp_path / "evidence",
            quota=pass_partition["quota"],
            denylist=pass_partition["denylist"],
        )
    assert not data_dir.exists()
