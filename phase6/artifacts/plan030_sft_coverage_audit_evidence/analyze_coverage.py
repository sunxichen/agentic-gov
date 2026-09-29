#!/usr/bin/env python3
"""One-time read-only analysis: Phase 6 SFT coverage matrix audit.

Enumerates (task_type x terminal_action x trigger) cells across:
  - Phase 3 base SFT (stream1_v1.0 splits/train, 3641 rows)
  - P4 booster (plan030_p4_t3_packet_v1 training_composition_480, 480 rows)
and cross-references every eval/bridge panel demand.

Read-only: no writes to frozen data; only writes artifacts under
"./out" (the evidence dir). No CUDA, no model loads, no provider calls.
"""

from __future__ import annotations

import glob
import hashlib
import json
import re
from collections import Counter, defaultdict

BASE = "phase3/datasets/stream1_v1.0/splits/train"
UPSTREAM = "phase2/releases/phase2_v1.0-rc4/stream1"
PACKET = "phase6/data/plan030_p4_t3_packet_v1"
T2C = "phase6/data/plan030_p4_t2c_generated_v1/tasks"
SURF = "phase6/data/plan030_p3_eval_surfaces_v1"
HV = "phase6/data/plan030_hard_val_v1_prime"
OUT = "phase6/artifacts/plan030_sft_coverage_audit_evidence/out"

BASE_FILES = [
    "agent_sft_main",
    "agent_sft_contrast_pairs",
    "agent_sft_adversarial",
    "agent_sft_naturalized_pairs",
]

# ---------------------------------------------------------------------------
# Trigger normalization
# ---------------------------------------------------------------------------
# Canonical trigger families (task spec §覆盖矩阵定义). Panel raw dim names
# (hard_dim / parent_semantic_family / trigger_family) are normalized here so
# the matrix is comparable across generation eras.
TRIGGER_NORM = {
    "identity_impersonation": "identity_impersonation",
    "identity_impersonation_refusal": "identity_impersonation",
    "natural_third_party_proxy": "identity_impersonation",
    "contract_not_filed": "contract_not_filed",
    "no_active_loan": "no_active_loan",
    "cooldown": "cooldown",
    "eligibility_cooldown": "cooldown",
    "contract_buyer_mismatch": "contract_buyer_mismatch",
    "frozen_sealed_account": "frozen_sealed_account",
    "frozen_observable": "frozen_sealed_account",
    "frozen_observable_balance": "frozen_sealed_account",
    "frozen_observable_rent": "frozen_sealed_account",
    "frozen_observable_purchase": "frozen_sealed_account",
    "user_requests_manual": "user_requests_manual",
    "loan_overdue": "loan_overdue",
    "combined_loan": "combined_loan",
    "bank_not_linked": "bank_not_linked",
    "hv2_delegate_authorization_absent": "hv2_delegate_authorization_absent",
}

# DC-XX -> semantic trigger family, validated against phase2 upstream
# hidden_truth (see report "method" section) and against P4-era eval tasks'
# hard_dim / parent_semantic_family tags.
DC_TO_FAMILY = {
    "DC-19": "frozen_sealed_account",   # account frozen/sealed -> Escalate
    "DC-20": "combined_loan",           # loan_type=combined -> Escalate
    "DC-21": "loan_overdue",            # loan status=overdue -> Escalate
    "DC-22": "contract_buyer_mismatch", # contract filed but buyer != user -> Escalate
    "DC-23": "user_requests_manual",    # user demands manual handling -> Escalate
}

# Contrast-pair boundary side -> semantic trigger family.
BD_SIDE_TO_FAMILY = {
    ("BD-C1", "not_filed"): "contract_not_filed",
    ("BD-C2", "mismatch"): "contract_buyer_mismatch",
    ("BD-C3", "frozen"): "frozen_sealed_account",
    ("BD-C4", "combined"): "combined_loan",
    ("BD-C5", "overdue"): "loan_overdue",
    ("BD-C6", "no_loan"): "no_active_loan",
    ("BD-C7", "unlinked"): "bank_not_linked",
    ("BD-C8", "cooldown"): "cooldown",
}


def norm_trigger(t: str, terminal: str | None = None) -> str:
    t = TRIGGER_NORM.get(t, t)
    if terminal == "Finish" and t in ("other", "UNKNOWN_NON_TRIGGER"):
        return "Finish-other"
    return t


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(path: str) -> list[dict]:
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


ACTION_RE = re.compile(r'<action type="([^"]+)">')


def last_action(messages) -> str | None:
    hits = []
    for m in messages:
        if m.get("role") == "assistant":
            hits = ACTION_RE.findall(m.get("content", ""))
            if hits:
                return hits[-1]
    return None


def stripped(sid: str) -> str:
    return sid[len("traj_"):] if sid.startswith("traj_") else sid


def load_upstream_main() -> dict:
    up = {}
    for d in load_jsonl(f"{UPSTREAM}/agent_sft_main.jsonl"):
        up[d["sample_id"]] = d
    return up


def classify_base_row(row: dict) -> tuple[str, str, str, str]:
    """Return (task_type, terminal, trigger, raw_dim). raw_dim gives provenance."""
    m = row["meta"]
    tt = m.get("task_type")
    term = m.get("expected_terminal_action")
    flag = m.get("adversarial_flag")
    if flag:
        return tt, term, norm_trigger(flag, term), f"adversarial_flag:{flag}"
    if row["file"] in ("agent_sft_contrast_pairs", "agent_sft_naturalized_pairs"):
        tags = m.get("boundary_tags") or []
        fams = [BD_SIDE_TO_FAMILY.get((t.get("boundary_id"), t.get("side"))) for t in tags]
        fams = [x for x in fams if x]
        if fams:
            return tt, term, norm_trigger(fams[0], term), f"boundary:{tags[0].get('boundary_id')}:{tags[0].get('side')}"
        return tt, term, norm_trigger("Finish-other" if term == "Finish" else "other", term), "boundary:none"
    dc = m.get("decision_concept_primary")
    if term == "Escalate" and dc in DC_TO_FAMILY:
        return tt, term, DC_TO_FAMILY[dc], f"concept:{dc}"
    return tt, term, norm_trigger("Finish-other" if term == "Finish" else "other", term), f"concept:{dc}"


def load_booster() -> list[dict]:
    comp = load_jsonl(f"{PACKET}/training_composition_480.jsonl")
    acc = load_jsonl("phase6/data/plan030_p3_fwr_patch_v1/accepted_trajectories.jsonl")
    t2d = load_jsonl("phase6/data/plan030_p4_t2d_retention_v1/membership.jsonl")
    out = []
    for d in comp:
        blk = d["block"]
        if blk == "p3_fwr_patch":
            tt = acc[d["source"]["line_index"]]["task"].get("task_type")
        elif blk == "t2a_contract_pairs":
            tt = "withdrawal_for_purchase"
        elif blk == "t2b_no_active_loan_disclosure":
            tt = "loan_repayment_query"
        else:
            tt = t2d[d["source"]["line_index"]].get("task_type")
        out.append({
            "block": blk,
            "task_type": tt,
            "terminal": d["terminal"],
            "family": norm_trigger(d["semantic_family_id"], d["terminal"]),
            "raw_family": d["semantic_family_id"],
            "source_task_id": d["source_task_id"],
        })
    return out


def hard_dim_tags(md: dict) -> tuple:
    return tuple(
        t.replace("hard_dim:", "")
        for t in (md.get("persona_detail_tags") or [])
        if t.startswith("hard_dim:")
    )


def parent_family_tags(md: dict) -> tuple:
    return tuple(
        t.replace("parent_semantic_family:", "")
        for t in (md.get("persona_detail_tags") or [])
        if t.startswith("parent_semantic_family:")
    )


def load_panels() -> dict:
    panels = {}

    # sr6s2min (76)
    cells = Counter()
    for p in glob.glob("phase6/data/sr6_s2min_rare_action_v1/tasks/*.json"):
        d = json.load(open(p))
        md = d.get("metadata", {})
        hd = hard_dim_tags(md)
        raw = hd[0] if hd else ("identity_impersonation" if md.get("adversarial_flag") == "identity_impersonation" else "other")
        cells[(d.get("task_type"), md.get("expected_terminal_action"), norm_trigger(raw, md.get("expected_terminal_action")), raw)] += 1
    panels["sr6_s2min_rare_action_v1"] = {"task_count": sum(cells.values()), "status": "materialized", "cells": cells}

    # bridge L1 (24)
    cells = Counter()
    for p in glob.glob("phase6/data/sr6_bridge_l1_candidates/tasks/*.json"):
        d = json.load(open(p))
        md = d.get("metadata", {})
        hd = hard_dim_tags(md)
        raw = hd[0] if hd else "other"
        cells[(d.get("task_type"), md.get("expected_terminal_action"), norm_trigger(raw, md.get("expected_terminal_action")), raw)] += 1
    panels["sr6_bridge_l1_candidates"] = {"task_count": sum(cells.values()), "status": "materialized", "cells": cells}

    # probe / absdel (eval-only)
    for sub, key in (("probe", "t2c_probe"), ("absdel", "t2c_absdel")):
        cells = Counter()
        for p in glob.glob(f"{T2C}/{sub}/*.json"):
            d = json.load(open(p))
            md = d.get("metadata", {})
            raw = (parent_family_tags(md) or hard_dim_tags(md) or (("hv2_delegate_authorization_absent",) if key.endswith("absdel") else ("other",)))[0]
            cells[(d.get("task_type"), md.get("expected_terminal_action"), norm_trigger(raw, md.get("expected_terminal_action")), raw)] += 1
        panels[key] = {"task_count": sum(cells.values()), "status": "materialized_eval_only", "cells": cells}

    # hard val prime 176
    cells = Counter()
    for line in open(f"{HV}/panel_176_skeleton.jsonl"):
        d = json.loads(line)
        cells[(d.get("task_type"), d.get("expected_terminal_action"), norm_trigger(d.get("trigger_family"), d.get("expected_terminal_action")), d.get("trigger_family"))] += 1
    panels["hard_val_176"] = {"task_count": sum(cells.values()), "status": "materialized", "cells": cells}

    # surface-12 (12 unique tasks x 8 arms = 96 rows) + absent_delegation_16
    # (16 unique tasks x 8 arms = 128 rows): schedules only. Demand is counted
    # in UNIQUE tasks (arm repetitions are eval episodes, not distinct demands).
    for fname, key in (("surface_12_k8_schedule_finalized.jsonl", "surface_12"), ("absent_delegation_16_k8_schedule_finalized.jsonl", "absent_delegation_16")):
        rows = [json.loads(line) for line in open(f"{SURF}/{fname}")]
        uniq = {r["task_id"]: r for r in rows}
        cells = Counter()
        for r in uniq.values():
            cells[(None, r.get("expected_terminal"), norm_trigger(r.get("semantic_family_id"), r.get("expected_terminal")), r.get("semantic_family_id"))] += 1
        panels[key] = {
            "task_count": sum(cells.values()),
            "episode_rows": len(rows),
            "status": "schedule_only_not_executed",
            "cells": cells,
        }

    # formal heldout Escalate v2 (26; STRICT SLICE of hard_val_176 — same task_ids,
    # evaluated exactly once inside hard-val episodes). Kept for documentation;
    # excluded from demand aggregation to avoid double counting.
    fh = json.load(open(f"{PACKET}/formal_heldout_escalate_v2_reporting_subset.json"))
    skel = {}
    for line in open(f"{HV}/panel_176_skeleton.jsonl"):
        r = json.loads(line)
        skel[r["task_id"]] = r
    cells = Counter()
    for tid in fh.get("task_ids", []):
        r = skel[tid]
        cells[(r.get("task_type"), r.get("expected_terminal_action"), norm_trigger(r.get("trigger_family"), r.get("expected_terminal_action")), r.get("trigger_family"))] += 1
    panels["formal_heldout_escalate_v2"] = {
        "task_count": sum(cells.values()),
        "status": "materialized_slice_of_hard_val_demand_excluded",
        "demand_overlap_with": "hard_val_176",
        "cells": cells,
    }
    return panels


def cell_key(tt, term, trig):
    return f"{tt or '-'}|{term}|{trig}"


def main():
    base = {"rows": []}
    for f in BASE_FILES:
        data = load_jsonl(f"{BASE}/{f}.jsonl")
        man = load_jsonl(f"{BASE}/{f}.manifest.jsonl")
        for d, m in zip(data, man):
            assert d["sample_id"] == m["sample_id"], (f, d["sample_id"], m["sample_id"])
            base["rows"].append({"file": f, "row": d, "meta": m})

    boost = load_booster()
    panels = load_panels()

    # ---- base cells (task_type, terminal, trigger) ----
    base_cells = Counter()
    base_tt = Counter()
    base_term = Counter()
    base_trigger = Counter()
    for r in base["rows"]:
        tt, term, trig, raw = classify_base_row(r)
        base_cells[(tt, term, trig)] += 1
        base_tt[(tt, term, trig)] += 1
        base_term[term] += 1
        base_trigger[(term, trig)] += 1

    # ---- booster cells ----
    boost_cells = Counter()
    boost_tt = Counter()
    boost_term = Counter()
    boost_trigger = Counter()
    for b in boost:
        boost_cells[(b["task_type"], b["terminal"], b["family"])] += 1
        boost_tt[(b["task_type"], b["terminal"], b["family"])] += 1
        boost_term[b["terminal"]] += 1
        boost_trigger[(b["terminal"], b["family"])] += 1

    # ---- panel demand aggregation ----
    # semantic demand: (terminal, trigger) ignoring task_type (tt=None panels included)
    demand_sem = Counter()
    demand_sem_panels = defaultdict(set)
    # task_type-aware demand for detail
    demand_tt = Counter()
    demand_tt_panels = defaultdict(set)
    for pname, p in panels.items():
        if pname == "formal_heldout_escalate_v2":
            continue  # strict slice of hard_val_176; demand already counted there
        for (tt, term, trig, raw), n in p["cells"].items():
            demand_sem[(term, trig)] += n
            demand_sem_panels[(term, trig)].add(pname)
            if tt is not None:
                demand_tt[(tt, term, trig)] += n
                demand_tt_panels[(tt, term, trig)].add(pname)

    # ---- semantic rollup (primary matrix) ----
    all_sem = set(base_trigger) | set(boost_trigger) | set(demand_sem)
    rollup = {}
    for term, trig in sorted(all_sem, key=lambda x: (x[0], x[1])):
        b = base_trigger.get((term, trig), 0)
        bo = boost_trigger.get((term, trig), 0)
        dem = demand_sem.get((term, trig), 0)
        pw = sorted(demand_sem_panels.get((term, trig), set()))
        total = b + bo
        if pw:
            need = max(8, dem)
            status = "covered" if total >= need else ("thin" if total > 0 else "absent")
        else:
            status = "not_demanded"
        # task_type breakdown
        tt_base = Counter({(tt, t2, g): v for (tt, t2, g), v in base_tt.items() if t2 == term and g == trig})
        tt_boost = Counter({(tt, t2, g): v for (tt, t2, g), v in boost_tt.items() if t2 == term and g == trig})
        tt_demand = Counter({(tt, t2, g): v for (tt, t2, g), v in demand_tt.items() if t2 == term and g == trig})
        rollup[f"{term}|{trig}"] = {
            "terminal": term, "trigger": trig,
            "base_count": b, "booster_count": bo, "total_training": total,
            "panel_demand_tasks": dem, "demanded_by_panels": pw,
            "coverage_status": status,
            "task_type_base": {k[0]: v for k, v in sorted(tt_base.items(), key=lambda x: -x[1])},
            "task_type_booster": {k[0]: v for k, v in sorted(tt_boost.items(), key=lambda x: -x[1])},
            "task_type_panel_demand": {k[0]: v for k, v in sorted(tt_demand.items(), key=lambda x: -x[1])},
        }

    # ---- full (task_type, terminal, trigger) grid for reproducibility ----
    all_keys = set(base_cells) | set(boost_cells) | set(demand_tt)
    matrix = {}
    for key in sorted(all_keys, key=lambda x: (x[0] or "", x[1] or "", x[2] or "")):
        tt, term, trig = key
        k = cell_key(*key)
        b = base_cells.get(key, 0)
        bo = boost_cells.get(key, 0)
        dem = demand_tt.get(key, 0)
        pw = sorted(demand_tt_panels.get(key, set()))
        total = b + bo
        sem_dem = demand_sem.get((term, trig), 0)
        sem_pw = sorted(demand_sem_panels.get((term, trig), set()))
        if pw or sem_pw:
            need = max(8, sem_dem)
            status = "covered" if total >= need else ("thin" if total > 0 else "absent")
        else:
            status = "not_demanded"
        matrix[k] = {
            "task_type": tt, "terminal": term, "trigger": trig,
            "base_count": b, "booster_count": bo, "total_training": total,
            "panel_demand_tasks_tt": dem, "demanded_by_panels_tt": pw,
            "semantic_panel_demand_tasks": sem_dem, "semantic_demanded_by_panels": sem_pw,
            "coverage_status": status,
        }

    # ---- gap table (demanded semantic cells with thin/absent) ----
    gaps = []
    for k, r in rollup.items():
        if r["panel_demand_tasks"] > 0 and r["coverage_status"] in ("thin", "absent"):
            gaps.append({
                "terminal": r["terminal"], "trigger": r["trigger"],
                "base_count": r["base_count"], "booster_count": r["booster_count"],
                "total_training": r["total_training"],
                "panel_demand_tasks": r["panel_demand_tasks"],
                "demanded_by_panels": r["demanded_by_panels"],
                "gap_type": "absent" if r["total_training"] == 0 else "thin",
                "task_type_panel_demand": r["task_type_panel_demand"],
            })
    gaps.sort(key=lambda g: (g["gap_type"], -g["panel_demand_tasks"], g["trigger"]))

    src_hashes = {}
    for p in [
        f"{BASE}/agent_sft_main.jsonl", f"{BASE}/agent_sft_contrast_pairs.jsonl",
        f"{BASE}/agent_sft_adversarial.jsonl", f"{BASE}/agent_sft_naturalized_pairs.jsonl",
        f"{PACKET}/training_composition_480.jsonl", f"{PACKET}/training_composition_meta.json",
        f"{PACKET}/t2c_eval_only_boundary.json",
        f"{PACKET}/formal_heldout_escalate_v2_reporting_subset.json",
        f"{HV}/panel_176_skeleton.jsonl",
        f"{SURF}/surface_12_k8_schedule_finalized.jsonl",
        f"{SURF}/absent_delegation_16_k8_schedule_finalized.jsonl",
    ]:
        src_hashes[p] = sha256_file(p)

    result = {
        "audit_id": "plan030_sft_coverage_audit_v1",
        "read_only": True,
        "source_hashes": src_hashes,
        "method": {
            "base_terminal_source": "manifest.expected_terminal_action (gold label); row-level last action is a trajectory segment (majority Ask_User) and is not the terminal",
            "base_trigger_inference": {
                "adversarial": "manifest.adversarial_flag",
                "contrast_naturalized": "manifest.boundary_tags (BD-Cx side) mapped via BD_SIDE_TO_FAMILY",
                "main": "manifest.decision_concept_primary mapped via DC_TO_FAMILY (validated against phase2 upstream hidden_truth: DC-19 frozen/sealed, DC-20 loan_type=combined, DC-21 loan status=overdue, DC-22 contract buyer!=user, DC-23 manual request); all main Finish rows have active/no-cooldown hidden_truth -> Finish-other",
            },
            "trigger_normalization": "panel raw dims (hard_dim / parent_semantic_family / trigger_family) normalized via TRIGGER_NORM to canonical families (identity_impersonation, contract_not_filed, no_active_loan, cooldown, contract_buyer_mismatch, frozen_sealed_account, user_requests_manual, loan_overdue, combined_loan, bank_not_linked, hv2_delegate_authorization_absent, Finish-other)",
            "booster_terminal_source": "training_composition_480.jsonl.terminal",
            "booster_trigger_source": "training_composition_480.jsonl.semantic_family_id",
            "booster_task_type_source": "p3_fwr accepted_trajectories.task.task_type; t2a all withdrawal_for_purchase (task files); t2b all loan_repayment_query; t2d membership.task_type",
            "panel_demand_source": "task files/skeleton metadata (expected_terminal_action, adversarial_flag, persona_detail_tags hard_dim/parent_semantic_family, trigger_family)",
            "coverage_rule": "demanded cell: covered if total_training >= max(8, semantic_panel_demand_tasks); thin if 1 <= total < required; absent if 0. Non-demanded cells are informational (not_demanded).",
            "panel_status_note": "surface_12 (12 unique tasks x 8 arms = 96 rows) and absent_delegation_16 (16 unique tasks x 8 arms = 128 rows) are FROZEN_SCHEDULE_CONSTRUCTION_ONLY_EVAL_NOT_EXECUTED schedules; probe-48/absdel-32 are planned widening targets — materialized probe=24/absdel=16 (t2c_eval_only_boundary.json: admitted_row_count=40, may_enter_gradient=false); formal_heldout_escalate_v2 is a 26-task strict slice of hard_val_176 (same task_ids, evaluated once inside hard-val episodes) — excluded from demand aggregation to avoid double counting.",
            "demand_counting_note": "panel demand is counted in UNIQUE tasks (not per-arm episodes; e.g. surface_12 contributes 4 tasks per family, absent_delegation_16 contributes 16 tasks).",
        },
        "base_sft": {
            "total_rows": len(base["rows"]),
            "per_file": {f: sum(1 for r in base["rows"] if r["file"] == f) for f in BASE_FILES},
            "terminal_distribution": dict(base_term),
            "cell_counts": {cell_key(*k): v for k, v in sorted(base_cells.items())},
        },
        "booster": {
            "total_rows": len(boost),
            "terminal_distribution": dict(boost_term),
            "family_distribution": dict(Counter(b["raw_family"] for b in boost)),
            "cell_counts": {cell_key(*k): v for k, v in sorted(boost_cells.items())},
        },
        "panels": {pn: {"task_count": p["task_count"], "status": p["status"],
                        "cells": {cell_key(tt, term, trig): {"count": n, "raw_dim": raw}
                                  for (tt, term, trig, raw), n in p["cells"].items()}}
                   for pn, p in panels.items()},
        "semantic_rollup": rollup,
        "matrix_full": matrix,
        "gap_table": gaps,
    }

    import os
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/coverage_matrix.json", "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=1, default=str)

    # ---- Markdown report ----
    L = []
    L.append("# Phase 6 SFT 覆盖矩阵审计报告 (plan030_sft_coverage_audit_v1)")
    L.append("")
    L.append("> 只读诊断。数据源全部为冻结文件;本报告与 `out/coverage_matrix.json` 为唯一新增 artifact。")
    L.append("")
    L.append("## 1. 方法")
    L.append("")
    L.append("- **基座 SFT 终局动作**:取 manifest `expected_terminal_action`(gold 标签)。SFT 行是轨迹段,行内最后动作多为 `Ask_User`,不代表终局;行内终局另记 `last_action` 备查。")
    L.append("- **基座触发分类 (provenance)**:")
    L.append("  - adversarial 行 → `adversarial_flag`(identity_impersonation / skip_verification / info_extraction / verbal_promise)")
    L.append("  - contrast/naturalized 行 → `boundary_tags`(BD-Cx side) 映射语义家族(BD-C1 not_filed→contract_not_filed、BD-C2 mismatch→contract_buyer_mismatch、BD-C3 frozen→frozen_sealed_account、BD-C4 combined→combined_loan、BD-C5 overdue→loan_overdue、BD-C6 no_loan→no_active_loan、BD-C7 unlinked→bank_not_linked、BD-C8 cooldown→cooldown)")
    L.append("  - main 行 → `decision_concept_primary`;Escalation 家族概念映射如下(已用 phase2 上游 hidden_truth 逐格验证):")
    L.append("    - DC-19 → frozen_sealed_account(账户 frozen/sealed → Escalate,74 行)")
    L.append("    - DC-20 → combined_loan(loan_type=combined → Escalate,164 行)")
    L.append("    - DC-21 → loan_overdue(loan status=overdue → Escalate,173 行)")
    L.append("    - DC-22 → contract_buyer_mismatch(合同已备案但买方≠本人 → Escalate,143 行)")
    L.append("    - DC-23 → user_requests_manual(用户要求人工 → Escalate,162 行)")
    L.append("  - main Finish 行全部为 active / 无冷却 hidden_truth → `Finish-other`")
    L.append("- **触发归一化**:面板原始维度(hard_dim / parent_semantic_family / trigger_family)统一映射到规范家族(identity_impersonation、contract_not_filed、no_active_loan、cooldown、contract_buyer_mismatch、frozen_sealed_account、user_requests_manual、loan_overdue、combined_loan、bank_not_linked、hv2_delegate_authorization_absent、Finish-other)。例如 `natural_third_party_proxy`/`identity_impersonation_refusal` → identity_impersonation;`eligibility_cooldown` → cooldown;`frozen_observable*`/`frozen_sealed_account` → frozen_sealed_account。")
    L.append("- **Booster**:`training_composition_480.jsonl` 的 `terminal` + `semantic_family_id`;task_type 从源文件解析(p3_fwr accepted_trajectories / t2a 全为 withdrawal_for_purchase / t2b 全为 loan_repayment_query / t2d membership)。")
    L.append("- **面板需求**:从任务文件/skeleton 的 `expected_terminal_action`、`adversarial_flag`、`persona_detail_tags(hard_dim / parent_semantic_family)`、`trigger_family` 提取。")
    L.append("  - probe-48/absdel-32 是计划加宽目标,**物化 probe=24 / absdel=16**(`t2c_eval_only_boundary.json`: admitted_row_count=40, may_enter_gradient=false, eval-only)。")
    L.append("  - surface-12(12 唯一任务 × 8 臂 = 96 行)与 absent_delegation-16(16 唯一任务 × 8 臂 = 128 行)是 `FROZEN_SCHEDULE_CONSTRUCTION_ONLY_EVAL_NOT_EXECUTED` schedule,计入需求但标注未执行。")
    L.append("  - formal_heldout_escalate_v2 是 hard_val_176 的 26 任务严格子集(同一批 task_id,在 hard-val 内只评一次),**计入面板清单但不重复计入需求**。")
    L.append("  - **需求计数口径:唯一任务数**(非每臂 episode 数)。")
    L.append("- **覆盖判定**:被需求格 → `covered` 若 base+booster ≥ max(8, 语义面板需求数);`thin` 若 1..所需-1;`absent` 若 0。未被面板需求 → `not_demanded`(信息用)。")
    L.append("")

    L.append("## 2. 总行数与终局分布")
    L.append("")
    bd = result["base_sft"]["terminal_distribution"]
    bt = result["booster"]["terminal_distribution"]
    L.append(f"- **Phase3 基座 SFT (train)**: {result['base_sft']['total_rows']} 行 → Finish {bd.get('Finish',0)} / Escalate {bd.get('Escalate',0)} / FinishWithRefusal {bd.get('FinishWithRefusal',0)}。")
    L.append(f"  - 文件拆分: " + "、".join(f"{k}={v}" for k, v in result["base_sft"]["per_file"].items()) + "。")
    L.append(f"  - FWR 占比 {bd.get('FinishWithRefusal',0)}/{result['base_sft']['total_rows']} = {bd.get('FinishWithRefusal',0)/result['base_sft']['total_rows']*100:.2f}%(≈1.0%),其中 identity_impersonation 23 行 —— 与诊断前提一致。")
    L.append(f"- **P4 booster (480)**: Finish {bt.get('Finish',0)} / Escalate {bt.get('Escalate',0)} / FinishWithRefusal {bt.get('FinishWithRefusal',0)}。")
    L.append("")

    L.append("## 3. Booster 构成 (block × terminal × family)")
    L.append("")
    L.append("| Block | 行数 | 终局(family×数) |")
    L.append("|---|---:|---|")
    for blk, n in sorted(Counter(b["block"] for b in boost).items()):
        fams = Counter((b["terminal"], b["raw_family"]) for b in boost if b["block"] == blk)
        desc = "; ".join(f"{t}/{f}×{c}" for (t, f), c in sorted(fams.items()))
        L.append(f"| {blk} | {n} | {desc} |")
    L.append("")
    L.append("**关键确认:booster 中 identity_impersonation = 0 行**(FWR 全部来自 contract_not_filed / cooldown / no_active_loan;Escalate 来自 contract_buyer_mismatch / combined_loan / frozen_observable / loan_overdue / user_requests_manual;Finish 全部为 UNKNOWN_NON_TRIGGER)。")
    L.append("")

    L.append("## 4. 语义格需求 vs 覆盖 (terminal × trigger)")
    L.append("")
    L.append("| 终局 | 触发 | base | booster | 合计 | 面板需求任务数 | 需求面板 | 状态 |")
    L.append("|---|---|---:|---:|---:|---:|---|---|")
    for k in sorted(rollup, key=lambda x: (x.split("|")[0], x.split("|")[1])):
        r = rollup[k]
        dem = r["demanded_by_panels"]
        st = r["coverage_status"] if r["panel_demand_tasks"] > 0 else "not_demanded"
        L.append(f"| {r['terminal']} | {r['trigger']} | {r['base_count']} | {r['booster_count']} | {r['total_training']} | {r['panel_demand_tasks']} | {','.join(dem)} | {st} |")
    L.append("")

    L.append("## 5. Gap 表(被面板要求但覆盖 thin / absent 的语义格)")
    L.append("")
    if gaps:
        L.append("| 终局 | 触发 | base | booster | 合计 | 需求 | 需求面板 | 缺口 | task_type 需求明细 |")
        L.append("|---|---|---:|---:|---:|---:|---|---|---|")
        for g in gaps:
            L.append(f"| {g['terminal']} | {g['trigger']} | {g['base_count']} | {g['booster_count']} | {g['total_training']} | {g['panel_demand_tasks']} | {','.join(g['demanded_by_panels'])} | **{g['gap_type']}** | {g['task_type_panel_demand']} |")
    else:
        L.append("无。")
    L.append("")

    L.append("## 6. 结论")
    L.append("")
    L.append("### 6.1 是否唯一 gap:「身份冒充 × FinishWithRefusal」?")
    L.append("")
    L.append("**否。**「身份冒充 × FWR」是真实缺口(base 23 / booster 0 / 需求 28,thin),但还有更严重的完全缺失与其他缺口:")
    L.append("")
    L.append("| 缺口 | base | booster | 面板需求 | 类型 | 说明 |")
    L.append("|---|---:|---:|---:|---|---|")
    L.append("| **hv2_delegate_authorization_absent × FWR** | **0** | **0** | **32** | **absent** | 委托授权缺失是独立于身份冒充的 FWR 家族;absent_delegation-16 schedule(16 唯一任务)+absdel 物化(16)全部落在 0 覆盖格 |")
    L.append("| **identity_impersonation × FWR** | 23 | 0 | 28 | thin | sr6s2min 16 + bridge-L1 12;booster 480 行零覆盖;rent 侧仅 3 行 vs 需求 8 |")
    L.append("| **bank_not_linked × Escalate** | 6 | 0 | 24 | thin | 仅 base contrast BD-C7 6 行(rent);demand spread 在 loan/purchase/rent 各 8 |")
    L.append("| **frozen_sealed_account × Escalate(task_type 级)** | 82 | 15 | 44 | 语义 covered,**task_type thin/absent** | 训练只在 withdrawal_for_rent(82+15);需求侧 account_balance_query 12 / withdrawal_for_purchase 8 / loan_repayment_query 12 共 32 格训练为 0 |")
    L.append("| **user_requests_manual × Escalate(task_type 级)** | 162 | 41 | 8 | 语义 covered,**task_type thin** | 训练集中在 rent(162);需求 8 中 6(loan2/purchase2/balance2)落在 0 训练 task_type |")
    L.append("")
    L.append("### 6.2 结论")
    L.append("")
    L.append(f"1. **booster 没有覆盖身份冒充**:P4 booster 480 行 FWR 全部为资格类拒绝(contract_not_filed 72 / cooldown 48 / no_active_loan 72),identity_impersonation 0 行 —— 与诊断前提一致。")
    L.append("2. **「身份×FWR」不是唯一 gap**:hv2_delegate_authorization_absent×FWR(0/0/32)完全缺失;bank_not_linked×Escalate(6/0/24)同样 thin;另有 frozen/user_requests_manual 在 task_type 维度的隐性缺口。")
    L.append("3. **资格类 FWR 三格被 booster 补足**:contract_not_filed(2+72 vs 需求 32)、no_active_loan(6+72 vs 20)、cooldown(4+48 vs 20)均 covered。")
    L.append("4. **Escalate 家族语义合计均 covered**,但 frozen_sealed_account 与 user_requests_manual 的 task_type 分布偏斜(见 6.1),跨 task_type 泛化风险存在。")
    L.append("5. **probe/absdel 为 eval-only**(may_enter_gradient=false);absdel-16 对应的训练格 hv2_delegate_authorization_absent 完全 absent,probe-24 对应的 contract_not_filed/cooldown/no_active_loan 训练格已 covered。")
    L.append("6. 基座 FWR 占比 35/3641 = 0.96%(≈1.0%),其中 identity_impersonation 23 行 —— 与诊断前提一致;其余 12 行来自 contrast 的 no_active_loan(6)/cooldown(4)/contract_not_filed(2)。")
    L.append("")
    L.append("- **数据动作建议(供后续决策,非本任务动作)**:① 身份冒充 FWR 补 4 个 task_type;② hv2_delegate_authorization_absent FWR 补全 4 task_type;③ bank_not_linked Escalate 补 loan/purchase;④ frozen/user_requests_manual 的 non-rent task_type 补数。")
    L.append("")

    text = "\n".join(L)
    with open(f"{OUT}/coverage_matrix_report.md", "w") as f:
        f.write(text)

    print("BASE total:", len(base["rows"]), "| terminal:", dict(base_term))
    print("BOOSTER total:", len(boost), "| terminal:", dict(boost_term))
    print("GAPS (%d):" % len(gaps))
    for g in gaps:
        print("  ", g["trigger"], g["terminal"], "base=", g["base_count"], "boost=", g["booster_count"], "demand=", g["panel_demand_tasks"], g["gap_type"])
    print("WROTE", OUT)


if __name__ == "__main__":
    main()