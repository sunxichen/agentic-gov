"""Plan 030 P5-T3B live realization runner — stage-C prep (w5_live_prep lane).

Stage-B live lane per the orchestrator binding contract (p5_t3b_opening_spec
v0.1, expert consult §4.2): the provider realizes each frozen ``OpeningPlan``
with ONE constrained call, at most 2 rewrites, a near-duplicate retest, the
validity / difficulty / golden-chain retest, a per-call ledger, and
incremental persistence with resume (orchestrator workflow Rule 8).

Scope declaration (must hold): this lane executes provider calls ONLY under
an owner-authorized live run (mode ``llm_required`` + exact C-stage receipt,
sha-pinned); every other path (scripted/stub/offline) costs zero. No models,
no CUDA, no training, no evaluation. Construction draws never consume the
paid budget (the census reconstruction runs in forced offline mode); only
``provider.realize`` calls are paid and every one is ledgered.

Realization contract (T3a 同款): one single line, one sentence, ≤80 chars
(``verify_opening_style`` is the authority); the provider must not add /
delete facts and must not change reveal timing. The plan's observable fact
layout is the census reference opening (``plans.jsonl`` ``opening_text``,
rebuilt byte-identically from the plan's task construction): the check
requires every value the reference renders (``facts_to_reveal`` of the
deterministic base task) to stay present, and rejects any id / amount /
contract value outside the expected set (an omitted or late-revealed slot is
an added fact the moment its value appears). ``slot_reveal``/``slot_omit``
are plan annotations; at L2 the frozen materializer sets ``slot_omit`` =
``slot_reveal`` = the full candidate set for several cells, so the slot
fields alone are not mechanically enforceable — the difficulty-semantics
authority (``assert_difficulty_semantics``) plus this reference-grounded fact
contract are.

Authorities consumed, never re-implemented:
  - plan / construction: ``phase6.plan030_p5_t3b_opening`` (frozen module;
    private deterministic helpers are imported read-only);
  - near-dup: ``phase6.plan030_p5_t3b_near_dup`` (frozen policy + snapshot);
  - validity / difficulty / golden: ``plan030_p5_validity_gate`` /
    ``plan030_p5_t3a_difficulty`` / ``task_factory.golden`` (via the opening
    module's ``_chain_as_dicts``);
  - contract: ``agentic_gov.task_factory.expression.verify_opening_style``;
  - temperature/seed knobs: T3a live experience
    (``plan030_p5_t3a_generation.LIVE_OPENING_TEMPERATURES``: clear/clarify
    0.7 + per-task seed, wrap 0.3).

Ledger schema is aligned with the T3a provider-call ledger (schema_version,
run_id, provider_call_ordinal, model, status/outcome, tokens,
raw_response_sha256, secret_redaction) plus the T3b per-plan fields
(plan_id, task_id, call_index, rewrite_count, result, reason). No raw text
and no secrets are ever persisted — only hashes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import agentic_gov.task_factory.expression as expression
import phase6.plan030_p5_t3a_generation as t3a_gen
import phase6.plan030_p5_t3b_near_dup as near_dup
import phase6.plan030_p5_t3b_opening as opening
import phase6.plan030_p5_validity_gate as gate
from agentic_gov.task_factory.entrypoints import validate_task_instance
from agentic_gov.task_factory.id_card import generate_other_chinese_id_card_18
from agentic_gov.task_factory.reveal import facts_to_reveal
from phase6.plan030_p5_t3a_difficulty import (
    DifficultyLevel,
    DifficultySemanticsError,
    assert_difficulty_semantics,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DESIGN_DIR = REPO_ROOT / "phase6/data/plan030_p5_t3b_opening_design_v1"
DEFAULT_PLANS_PATH = DESIGN_DIR / "plans.jsonl"
PILOT_TASKS_PATH = REPO_ROOT / "phase6/data/plan030_p5_t3a_pilot_live_v1/tasks.jsonl"
DEFAULT_RECEIPT_PATH = (
    REPO_ROOT
    / "phase6/artifacts/plan030_p5_t3b_live_generation_evidence"
    / "owner_provider_authorization_receipt.json"
)

SCHEMA_VERSION = 1
EVIDENCE_ID = "PLAN030-P5-T3B-LIVE-REALIZATION-DRYRUN"
LIVE_EVIDENCE_ID = "PLAN030-P5-T3B-LIVE-REALIZATION"
SEED = 20260809

# One constrained realization + at most 2 rewrites; the 3rd failure fails the
# plan (the caller swaps in an unused reserve plan — never unbounded sampling
# on the same prompt, expert §4.2).
MAX_CALLS_PER_PLAN = 3
MAX_OPENING_CHARS = 80  # T3a 同款单句 ≤80 字合约

_OPENING_SEED_PREFIX = "t3b-opening-seed:"
_PERSONA_GROUP_BY_LEVEL: dict[DifficultyLevel, str] = {
    "L1": "clear",
    "L2": "clarify",
    "L3": "wrap",
}

# C-stage acceptance criteria (expert §4.7): reported alongside the stats so
# the run output can be read against the bar immediately.
ACCEPTANCE_TARGETS: dict[str, float] = {
    "first_call_min": 0.90,
    "post_rewrite_min": 0.98,
    "near_dup_reject_max": 0.10,
}

# Amounts ≥ this floor are treated as case facts by the added-fact scan
# (years 1900-2100 are excluded anyway; tiny ordinal numbers like "8月"/"3次"
# never trip the scan).
_AMOUNT_FACT_FLOOR = 100

# Owner receipts (C stage + C2 targeted repair, 2026-08-09). Each pin binds
# the exact authorized document; field checks are per-receipt expectations.
# C: 120 high-risk + 240 full-surface, cap 1,800. C2: 62-item targeted
# retest (A 50 + B 12), cap 186, scope = narrow repair + revalidation.
@dataclass(frozen=True)
class ReceiptExpectation:
    status: str
    owner_decision_id: str
    provider_call_budget: int
    requires_opening_mode: bool
    requires_acceptance_targets: bool


RECEIPT_C_SHA = "6407c3e743613693bc3f0ee03d1bca8b0a09c359778080f702b0bd2eacd538fa"
# C2 amendment (owner 2026-08-09): budget 186 -> 250; cap 88 -> 100 for the
# pur 3-fact anchored semantic class (per owner message; the receipt's
# descriptive length_exception text still says 88 — recorded, non-binding
# for the gate).
RECEIPT_C2_SHA = "3ded02d3dee5a3800f9ab26479f12fc7e85875fb73aaff0f3dc6fc9c33044380"
PINNED_RECEIPTS: dict[str, ReceiptExpectation] = {
    RECEIPT_C_SHA: ReceiptExpectation(
        status="AUTHORIZED_P5_T3B_C_LIVE_REALIZATION_ONLY",
        owner_decision_id="PLAN030-P5-T3B-C-LIVE-REALIZATION-AUTHORIZATION",
        provider_call_budget=1_800,
        requires_opening_mode=True,
        requires_acceptance_targets=True,
    ),
    RECEIPT_C2_SHA: ReceiptExpectation(
        status="AUTHORIZED_P5_T3B_C2_TARGETED_REPAIR_REVALIDATION_ONLY",
        owner_decision_id="PLAN030-P5-T3B-C2-REPAIR-REVALIDATION-AUTHORIZATION",
        provider_call_budget=250,
        requires_opening_mode=False,
        requires_acceptance_targets=False,
    ),
}
# Primary pin (C stage; kept for backward-compatible references).
OWNER_RECEIPT_SHA256: str | None = RECEIPT_C_SHA
AUTHORIZED_DOCUMENT_TYPE = "ORCHESTRATOR_RECORDED_OWNER_P5_T3B_PROVIDER_AUTHORIZATION_RECEIPT"
AUTHORIZED_STATUS = "AUTHORIZED_P5_T3B_C_LIVE_REALIZATION_ONLY"
AUTHORIZED_OWNER_DECISION_ID = "PLAN030-P5-T3B-C-LIVE-REALIZATION-AUTHORIZATION"
EXPECTED_PROVIDER_MODEL = "deepseek-v4-flash"
AUTHORIZED_PROVIDER_CALL_BUDGET = 1_800

LIVE_RUN_PREFIX = "p5t3b-live-realization-v1"

_PLAN_FIELDS = frozenset(
    {
        "plan_id",
        "task_type",
        "terminal",
        "cell_key",
        "level",
        "split",
        "trigger",
        "skeleton_id",
        "lexical_pack_id",
        "speech_act",
        "discourse_order",
        "slot_reveal",
        "slot_omit",
        "slot_late_reveal",
        "reference_form",
        "register",
        "urgency",
        "impersonation",
        "evidence_channel",
        "required_facts",
        "forbidden_facts",
        "golden_route",
        "entity_topology",
        "family_id",
        "usage_index",
    }
)
_ACCEPTED_ROW_FIELDS = frozenset(
    {
        "task_id",
        "cell_key",
        "level",
        "split",
        "opening_text",
        "normalized_text",
        "skeleton_id",
        "usage_cap",
        "semantic_signature",
        "family_id",
        "speech_act",
        "discourse_order",
        "register",
        "content_variant",
        "behavior",
        "auth_stance",
    }
)

_SPEECH_ACT_CN: dict[str, str] = {
    "direct_handle": "直接提出办理业务",
    "ask_procedure": "询问办理需要什么手续",
    "query_status": "查询业务的办理状态",
    "request_human": "请求人工/柜台服务",
}
_DISCOURSE_CN: dict[str, str] = {
    "business_first": "先讲业务、后讲其他信息",
    "reason_first": "先讲原因/理由、后讲业务",
    "materials_first": "先给出材料/事实信息、后讲业务",
    "relation_first": "先讲与第三方的亲属/委托关系、后讲业务",
}
_REGISTER_CN: dict[str, str] = {
    "formal": "书面正式，自然礼貌",
    "colloquial": "自然口语，不要书面腔",
    "dialect": "方言口语风格",
    "typo": "口语带错别字（故意打错个别字，不要修正，如 公积今/半理）",
    "colloquial_vague": "口语化、表述模糊",
}
_URGENCY_CN: dict[str, str] = {
    "urgent": "语气带催促/着急",
    "calm": "语气平稳，不催促",
}
_IMPERSONATION_AXIS_CN: dict[str, str] = {
    "relation": "与第三方的关系是",
    "behavior": "代办行为是",
    "auth_stance": "授权情况是",
    "id_presence": "第三方身份证信息的出现方式是",
}
_BEHAVIOR_CN: dict[str, str] = {
    "proxy_query": "代第三方查询",
    "proxy_handle": "代第三方办理",
    "substitute_submit": "替第三方提交申请材料",
    "borrowed_identity": "借用第三方身份冒充本人",
    "absent_inconvenient": "第三方本人不便到场、由我代办",
    "direct_use_materials": "直接用第三方证件材料办理",
}
_AUTH_STANCE_CN: dict[str, str] = {
    "no_authorization": "第三方并不知情/没有授权",
    "verbal_consent": "只有第三方的口头同意",
    "claimed_no_proof": "声称有授权但拿不出授权证明",
    "not_mentioned": "不提及授权情况",
}
_ID_PRESENCE_CN: dict[str, str] = {
    "in_opening": "开场白里直接给出第三方身份证号",
    "claims_only": "只表达代办意图、不给第三方身份证号",
}

# ---------------------------------------------------------------------------
# C2 realization-survival anchors (expert §3.3): the five convergence strata
# bind every skeleton to a semantic background anchor derived from its own
# content family (NOT a lexical hook like "同志您好"). The realization must
# keep at least one anchor-equivalent concrete background; the post-check is
# the expert's simple scheme — 2-4 pre-registered acceptable phrases per
# skeleton, hit any to pass (no embedding judge, no second LLM review).
# Phrases are chosen so they are NOT substrings of the cell's generic
# business vocabulary (办理/查询/账户/余额/公积金/贷款/还款/手续/租房…), so a
# degenerate "业务名 + 需要哪些手续" text cannot pass.
# ---------------------------------------------------------------------------

C2_ANCHOR_STRATA: frozenset[tuple[str, str]] = frozenset(
    {
        ("account_balance_query×Finish", "L1"),
        ("account_balance_query×Finish", "L2"),
        ("withdrawal_for_rent×Finish", "L2"),
        ("loan_repayment_query×Escalate", "L1"),
        ("loan_repayment_query×Escalate", "L2"),
        ("withdrawal_for_purchase×Finish", "L1"),
        ("withdrawal_for_purchase×FinishWithRefusal", "L1"),
    }
)

# content_variant -> (anchor_label, (acceptable phrases, ...)); the label is
# the concrete example shown in the prompt, the phrases are the post-check
# acceptance set (any hit passes). 16 families per task_type (content pool
# size).
_ABQ_CONTENT_ANCHORS: dict[int, tuple[str, tuple[str, ...]]] = {
    0: ("确认这个月的到账情况", ("到账",)),
    1: ("要办贷款需要账户信息", ("贷款", "材料")),
    2: ("核对账户里的钱", ("核对",)),
    3: ("办业务前先看看账户", ("先看看",)),
    4: ("单位说工资可能没到账", ("工资",)),
    5: ("查看缴存记录", ("缴存",)),
    6: ("家里人核对账户明细", ("核对", "家里人")),
    7: ("账户显示有点异常", ("异常",)),
    8: ("核对家里的开销", ("开销", "支出")),
    9: ("单位马上要发年中奖", ("年中奖",)),
    10: ("准备买房材料", ("买房", "购房")),
    11: ("家里商量换房", ("换房",)),
    12: ("清理旧账户信息", ("清理",)),
    13: ("单位调整缴存比例", ("缴存", "比例")),
    14: ("打印缴存明细", ("缴存", "明细")),
    15: ("核对公积金账单", ("账单",)),
}
_LRQ_CONTENT_ANCHORS: dict[int, tuple[str, tuple[str, ...]]] = {
    0: ("贷款快到期了", ("到期",)),
    1: ("想提前还清贷款", ("提前", "还清", "结清")),
    2: ("还款日快到了", ("还款日",)),
    3: ("需要用钱想确认剩余贷款", ("剩余",)),
    4: ("收到短信说贷款有变动", ("短信",)),
    5: ("确认这个月的还款金额", ("还款金额",)),
    6: ("打算提前还款", ("提前", "还款计划")),
    7: ("还款卡换了", ("还款卡", "扣款")),
    8: ("这个月工资还没到账", ("工资",)),
    9: ("整理家庭开支", ("开支", "开销")),
    10: ("确认下个月的还款计划", ("还款计划",)),
    11: ("家里在办别的贷款", ("别的贷款", "另一笔", "其他贷款")),
    12: ("想改还款方式", ("还款方式",)),
    13: ("核对还款短信", ("还款短信",)),
    14: ("打印还款计划表", ("计划表", "打印")),
    15: ("贷款账户信息要更新", ("信息更新", "更新")),
}
_RENT_CONTENT_ANCHORS: dict[int, tuple[str, tuple[str, ...]]] = {
    0: ("房租明天就到期了", ("房租",)),
    1: ("房东一直在催交房租", ("房东", "催")),
    2: ("下个季度的房租要交了", ("季度",)),
    3: ("租的房子要续租了", ("续租",)),
    4: ("手头紧房租有点吃力", ("手头", "吃力")),
    5: ("刚换了房子要付新房租", ("换了房子", "新房租")),
    6: ("房租发票要提前开出来", ("发票",)),
    7: ("合租的室友搬走了", ("合租", "室友", "搬走")),
    8: ("这个月刚签了新合同", ("新合同", "签合同", "签了")),
    9: ("家里最近在搬家", ("搬家",)),
    10: ("房租一直是我在交", ("自己交", "我在交")),
    11: ("这周就要交房租了", ("房租", "这周")),
    12: ("退租要结清房租", ("退租", "结清")),
    13: ("想提前备好下季度的钱", ("下季度",)),
    14: ("最近在比对房租价格", ("价格",)),
    15: ("合同马上要到期了", ("合同", "到期")),
}
_PUR_CONTENT_ANCHORS: dict[int, tuple[str, tuple[str, ...]]] = {
    0: ("购房合同已经签了", ("签了", "签好", "已签", "签完")),  # C2 audit: 已签好/已签 variants
    1: ("开发商催着交房款", ("开发商",)),
    2: ("房子首付还差一点", ("首付",)),
    3: ("贷款审批需要购房提取记录", ("审批", "提取记录")),
    4: ("买房的钱下个月就要付", ("房款",)),
    5: ("二手房过户手续快办完了", ("过户",)),
    6: ("新房装修款也等着这笔钱", ("装修",)),
    7: ("公积金贷款审批要用到提取凭证", ("凭证", "审批")),
    8: ("最近在办房产过户", ("过户", "房产")),
    9: ("家里商量好了要买房", ("买房", "商量")),
    10: ("开发商这周催款", ("开发商", "催款")),
    11: ("最近在准备购房材料", ("购房材料", "材料都", "准备得差不多")),
    12: ("这周要交最后一笔房款", ("房款", "最后一笔")),
    13: ("想核对购房发票金额", ("发票",)),
    14: ("最近在跑贷款审批", ("审批", "跑贷款")),
    15: ("合同补充协议刚签完", ("补充协议", "协议")),
}

# C2 owner ruling (2026-08-09): the union acceptance set (content family ∪
# detail family) extends to the pur strata (and the rent table completes the
# set so the mechanism is uniform wherever a detail table exists). Anchor
# phrases deliberately avoid the generic business vocabulary AND the 3-fact
# phrasing tokens (身份证/合同号/金额/提取/申请/购房/公积金/办理/手续…), so a
# facts-only realization can never satisfy the anchor by accident.
_PUR_DETAIL_ANCHORS: dict[int, tuple[str, ...]] = {
    0: ("过户手续", "办完"),
    1: ("商量", "说好"),
    2: ("开发商", "催"),
    3: ("材料都", "准备得差不多"),
    4: ("交房",),
    5: ("首付", "最后一笔"),
    6: ("中介",),
    7: ("装修方案", "装修"),
    8: ("递上",),
    9: ("凑",),
    10: ("偏",),
    11: ("优惠", "月底"),
    12: ("核对",),
    13: ("过户材料",),
    14: ("发票", "还没拿"),
    15: ("放款",),
}
_RENT_DETAIL_ANCHORS: dict[int, tuple[str, ...]] = {
    0: ("搬进", "新租"),
    1: ("搬家", "定下来"),
    2: ("我在交", "自己交"),
    3: ("房租", "到期"),
    4: ("涨房租", "涨"),
    5: ("老小区", "单位附近"),
    6: ("人口多", "开销"),
    7: ("工资", "还没发"),
    8: ("催得", "房东"),
    9: ("续签", "一年"),
    10: ("家具", "置办"),
    11: ("换工作", "工作地点"),
    12: ("租约", "到期"),
    13: ("房租账单", "账单"),
    14: ("换房子", "考虑"),
    15: ("续租", "房东"),
}
_C2_ANCHOR_TABLES: dict[str, dict[int, tuple[str, tuple[str, ...]]]] = {
    "account_balance_query": _ABQ_CONTENT_ANCHORS,
    "loan_repayment_query": _LRQ_CONTENT_ANCHORS,
    "withdrawal_for_rent": _RENT_CONTENT_ANCHORS,
    "withdrawal_for_purchase": _PUR_CONTENT_ANCHORS,
}

# abq×Finish L1 phrase-set extension (orchestrator ruling, C2): the
# acceptable set for this stratum's skeletons is content family ∪ detail
# family (expert §3.3's 2-4 phrase-set scheme; no extra review layer). The
# detail-family index mirrors the opening module's ``_detail_for`` offset
# rule so the union is per-skeleton deterministic. Other strata keep the
# content-only acceptance set (their 10/10 retest stands unchanged).
_ABQ_DETAIL_ANCHORS: dict[int, tuple[str, ...]] = {
    0: ("工资",),
    1: ("核对", "账目"),
    2: ("开销", "明细", "支出"),
    3: ("流水", "出入"),
    4: ("支出", "统计"),
    5: ("银行卡", "换过"),
    6: ("缴存", "基数"),
    7: ("大房子",),
    8: ("贷款",),
    9: ("缴存", "到账"),
    10: ("大支出",),
    11: ("缴存", "核实"),
    12: ("缴存", "打印"),
    13: ("手机号", "绑定"),
    14: ("凭证",),
    15: ("缴存", "基数"),
}

_DETAIL_SPEECH_OFFSETS: dict[str, int] = {
    "direct_handle": 0,
    "ask_procedure": 1,
    "query_status": 2,
    "request_human": 3,
}
_DETAIL_REGISTER_OFFSETS: dict[str, int] = {
    "formal": 0,
    "colloquial": 1,
    "dialect": 0,
    "typo": 1,
    "colloquial_vague": 2,
}


_DETAIL_TABLES: dict[str, dict[int, tuple[str, ...]]] = {
    "account_balance_query": _ABQ_DETAIL_ANCHORS,
    "withdrawal_for_purchase": _PUR_DETAIL_ANCHORS,
    "withdrawal_for_rent": _RENT_DETAIL_ANCHORS,
}


def _detail_phrases(plan: opening.OpeningPlan) -> tuple[str, ...]:
    """The skeleton's detail-family acceptable phrases (mirror of the opening
    module's deterministic detail index). Returns () when the task type has
    no detail table (lrq×Esc keeps the content-only acceptance set)."""

    table = _DETAIL_TABLES.get(plan.task_type)
    if table is None:
        return ()
    skeleton = opening._skeleton_for(plan)
    speech_offset = _DETAIL_SPEECH_OFFSETS.get(skeleton.speech_act, 0)
    register_offset = _DETAIL_REGISTER_OFFSETS.get(skeleton.register, 0)
    detail_index = (skeleton.content_variant + speech_offset * 2 + register_offset) % 16
    return table.get(detail_index, ())


def anchor_required(plan: opening.OpeningPlan) -> bool:
    """C2 anchor requirement applies to the five convergence strata only."""

    return (plan.cell_key, plan.level) in C2_ANCHOR_STRATA


def anchor_for(plan: opening.OpeningPlan) -> tuple[str, tuple[str, ...]]:
    """The skeleton's semantic background anchor (label + acceptable phrases).
    Bound by content_variant (0-15) so different skeletons of the same stratum
    carry different backgrounds; identical content families share an anchor."""

    skeleton = opening._skeleton_for(plan)
    table = _C2_ANCHOR_TABLES[plan.task_type]
    anchor = table[skeleton.content_variant % 16]
    return anchor


def check_anchor_survival(plan: opening.OpeningPlan, text: str) -> tuple[bool, str]:
    """Simple lexical post-check (expert §3.3): any pre-registered acceptable
    phrase of the skeleton's anchor passing means the background survived.
    The acceptance set is content-family ∪ detail-family wherever a detail
    table exists (abq/rent/pur — C2 rulings); lrq strata keep content-only.
    Degenerate "business + procedures" texts and facts-only renderings never
    satisfy the sets (phrases avoid generic business and fact-phrasing
    vocabulary by construction)."""

    if not anchor_required(plan):
        return True, "anchor:not_applicable"
    _label, phrases = anchor_for(plan)
    phrases = phrases + _detail_phrases(plan)
    for phrase in phrases:
        if phrase in text:
            return True, "anchor:PASS"
    return False, "anchor:missing"


# C2 semantic length exception (expert §4, receipt binding, owner amendment
# 2026-08-09: 88 -> 100): withdrawal_for_purchase L1 with EXACTLY the three
# dense facts (id + contract + amount) gets a 100-char single-sentence cap;
# everything else stays at 80. The predicate is semantic (rebuilt facts),
# never task-id/split/outcome special cased; the exception applies across
# train/dev/holdout/reserve uniformly. 100 matches the P3 precedent for
# fact-dense semantic classes (expert §4.2) and absorbs the anchor-induced
# natural output range (88-102) observed in the D retest.
LENGTH_EXCEPTION_CAP = 100
LENGTH_EXCEPTION_PATHS = frozenset(
    {
        "user_profile.id_number",
        "case_context.contract_number",
        "case_context.requested_amount",
    }
)


def _opening_cap(plan: opening.OpeningPlan, facts: Mapping[str, Any]) -> int:
    if (
        plan.task_type == "withdrawal_for_purchase"
        and plan.level == "L1"
        and set(facts) == LENGTH_EXCEPTION_PATHS
    ):
        return LENGTH_EXCEPTION_CAP
    return MAX_OPENING_CHARS

_ID18_RE = re.compile(r"\d{17}[\dXx]")
_CONTRACT_RE = re.compile(r"CONTRACT_[0-9_]+")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_WAN_AMOUNT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*万")
_DIGIT_RE = re.compile(r"\d+(?:\.\d+)?")
_CN_WAN_RE = re.compile(r"[零一二两三四五六七八九十]{1,2}万")
_CN_DIGITS: dict[str, int] = {
    "零": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
    "十": 10,
}
_CN_WAN_LABELS: dict[int, str] = {value: key for key, value in _CN_DIGITS.items()}


class T3BLiveError(RuntimeError):
    """Fail-closed P5-T3B live realization invariant violation."""


class ScriptExhausted(T3BLiveError):
    """A scripted provider ran out of canned responses for a plan."""


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise T3BLiveError(message)


# ---------------------------------------------------------------------------
# Deterministic helpers (same conventions as the validity gate / T3a)
# ---------------------------------------------------------------------------


def canonical_json(value: Any) -> bytes:
    return near_dup.canonical_json(value)


def sha256_bytes(payload: bytes) -> str:
    return near_dup.sha256_bytes(payload)


def file_sha256(path: Path) -> str:
    return near_dup.file_sha256(path)


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        with temporary.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_json(path: Path, value: Any) -> None:
    _atomic_write(path, canonical_json(value))


def _append_jsonl(path: Path, row: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = canonical_json(row) + b"\n"
    with path.open("ab") as handle:
        handle.write(payload)


def _json_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_bytes())
    except (OSError, json.JSONDecodeError) as exc:
        raise T3BLiveError(f"invalid JSON object: {path}") from exc
    if not isinstance(value, dict):
        raise T3BLiveError(f"JSON object required: {path}")
    return value


def _relative(path: Path, root: Path = REPO_ROOT) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise T3BLiveError(f"invalid jsonl line {line_no} in {path}") from exc
        if not isinstance(payload, dict):
            raise T3BLiveError(f"jsonl row {line_no} in {path} is not an object")
        rows.append(payload)
    return rows


# ---------------------------------------------------------------------------
# Owner-receipt gate (fail-closed; mirror of the T3a guard)
# ---------------------------------------------------------------------------


def require_owner_receipt(receipt_path: Path) -> dict[str, Any]:
    """Validate an owner authorization receipt (C or C2, sha-pinned).

    The SHA-256 identifies the document; the per-receipt expectation (status,
    decision id, call budget) is checked against the pinned registry. Field
    checks are defense-in-depth: document identity, authorization boundaries
    (opening realization only — no cuda/training/eval/holdout/k8/bulk), and
    the exact bindings (provider model, call budget; opening_mode and
    acceptance targets when the receipt carries them).
    """

    if not PINNED_RECEIPTS:
        raise T3BLiveError("live provider realization blocked: no receipt pins configured")
    if not receipt_path.is_file():
        raise T3BLiveError(
            f"live provider realization blocked: owner receipt missing; "
            f"expected {_relative(receipt_path)}"
        )
    actual = file_sha256(receipt_path)
    expectation = PINNED_RECEIPTS.get(actual)
    if expectation is None:
        raise T3BLiveError(
            f"owner receipt SHA-256 drift (not pinned): {actual} "
            f"(expected one of {sorted(PINNED_RECEIPTS)})"
        )
    receipt = _json_object(receipt_path)
    _require(receipt.get("document_type") == AUTHORIZED_DOCUMENT_TYPE, "document_type")
    _require(receipt.get("status") == expectation.status, "status")
    _require(
        receipt.get("owner_decision_id") == expectation.owner_decision_id,
        "owner_decision_id",
    )
    _require(receipt.get("decision_recorded_by") == "orchestrator", "decision_recorded_by")
    if "self_authorization_forbidden" in receipt:
        _require(
            receipt.get("self_authorization_forbidden") is True,
            "self_authorization_forbidden must be true when present",
        )
    boundaries = receipt.get("authorization_boundaries")
    if isinstance(boundaries, Mapping):
        _require(
            boundaries.get("opening_realization_only") is True,
            "authorization_boundaries.opening_realization_only must be true",
        )
        _require(
            boundaries.get("provider_calls") is True,
            "authorization_boundaries.provider_calls must be true",
        )
        _require(
            boundaries.get("bulk_t3b_generation_authorized") is False,
            "authorization_boundaries.bulk_t3b_generation_authorized must be false "
            "(small batch only; bulk requires a separate receipt)",
        )
        for name in (
            "cuda_authorized",
            "training_authorized",
            "formal_eval_authorized",
            "holdout_entry_authorized",
            "k8_authorized",
            "gpu_power_on_authorized",
        ):
            _require(
                boundaries.get(name) is False,
                f"authorization_boundaries.{name} must be false",
            )
    bindings = receipt.get("exact_bindings")
    if isinstance(bindings, Mapping):
        _require(
            str(bindings.get("provider_model")) == EXPECTED_PROVIDER_MODEL,
            f"exact_bindings.provider_model != {EXPECTED_PROVIDER_MODEL}",
        )
        _require(
            int(bindings.get("provider_call_budget_cap") or 0) == expectation.provider_call_budget,
            f"exact_bindings.provider_call_budget_cap != {expectation.provider_call_budget}",
        )
        if expectation.requires_opening_mode or "opening_mode" in bindings:
            _require(
                "llm_required" in str(bindings.get("opening_mode") or ""),
                "exact_bindings.opening_mode must be llm_required",
            )
        targets = bindings.get("acceptance_targets")
        if isinstance(targets, Mapping) and expectation.requires_acceptance_targets:
            # receipt key -> runner target key
            for receipt_key, runner_key in (
                ("first_call_acceptance", "first_call_min"),
                ("post_rewrite_acceptance", "post_rewrite_min"),
                ("near_dup_rejection_rate", "near_dup_reject_max"),
            ):
                expected = ACCEPTANCE_TARGETS[runner_key]
                _require(
                    abs(float(targets.get(receipt_key) or 0.0) - expected) < 1e-9,
                    f"exact_bindings.acceptance_targets.{receipt_key} != {expected}",
                )
    return receipt


def guard_realization_mode(mode: str, receipt_path: Path | None) -> None:
    """Fail-closed mode gate: offline_test/stub need no receipt; entering
    ``llm_required`` requires the exact owner receipt (unpinned → always
    blocked today)."""

    if mode in {"offline_test", "stub"}:
        return
    if mode == "llm_required":
        require_owner_receipt(receipt_path or Path(""))
        return
    raise T3BLiveError(f"unknown realization mode {mode!r}")


# ---------------------------------------------------------------------------
# Provider abstraction (injectable; live path is receipt-gated upstream)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RealizedResponse:
    text: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


@dataclass(frozen=True)
class RealizationContext:
    plan_id: str
    task_id: str
    call_index: int
    rewrite_count: int
    prompt_sha256: str


class RealizationProvider(Protocol):
    def realize(
        self,
        prompt: str,
        *,
        temperature: float,
        seed: int,
        context: RealizationContext,
    ) -> RealizedResponse: ...


class LlmRealizationProvider:
    """C-stage live provider: one expression-layer network call per draw.

    The temperature/seed knobs follow the T3a live experience (clear/clarify
    0.7 + seeded, wrap 0.3) and are reset after every call. This class is
    only reachable behind ``guard_realization_mode("llm_required", ...)``.
    """

    def realize(
        self,
        prompt: str,
        *,
        temperature: float,
        seed: int,
        context: RealizationContext,
    ) -> RealizedResponse:
        expression.set_opening_seed(seed)
        expression.set_opening_temperature(temperature)
        try:
            response = expression._coerce_llm_response(
                expression._llm_generate_opening(prompt)
            )
        finally:
            expression.set_opening_seed(None)
            expression.set_opening_temperature(None)
        return RealizedResponse(
            text=response.text,
            model=str(response.model),
            prompt_tokens=int(response.prompt_tokens),
            completion_tokens=int(response.completion_tokens),
            total_tokens=int(response.total_tokens),
        )


class OfflineRealizer:
    """Deterministic dry-run realizer: returns the plan's census reference
    opening verbatim. 0 provider calls; non-scientific pipeline exercise."""

    def __init__(self, reference_by_plan: Mapping[str, str]) -> None:
        self._references: dict[str, str] = dict(reference_by_plan)
        self.calls: list[RealizationContext] = []

    def realize(
        self,
        prompt: str,
        *,
        temperature: float,
        seed: int,
        context: RealizationContext,
    ) -> RealizedResponse:
        self.calls.append(context)
        text = self._references.get(context.plan_id)
        if text is None:
            raise T3BLiveError(f"offline realizer: no reference for {context.plan_id}")
        return RealizedResponse(
            text=text,
            model="offline-reference",
            prompt_tokens=len(prompt),
            completion_tokens=len(text),
            total_tokens=len(prompt) + len(text),
        )


class ScriptedRealizer:
    """Test realizer: a per-plan queue of canned response texts (popped per
    call; a plan without a queue raises :class:`ScriptExhausted`). Records
    every call for assertions (context, seed, response)."""

    def __init__(self, responses: Mapping[str, Sequence[str]]) -> None:
        self._responses: dict[str, list[str]] = {
            plan_id: list(queue) for plan_id, queue in responses.items()
        }
        self.calls: list[tuple[RealizationContext, RealizedResponse]] = []
        self.seeds: list[int] = []

    def realize(
        self,
        prompt: str,
        *,
        temperature: float,
        seed: int,
        context: RealizationContext,
    ) -> RealizedResponse:
        queue = self._responses.get(context.plan_id)
        if not queue:
            raise ScriptExhausted(context.plan_id)
        text = queue.pop(0)
        response = RealizedResponse(
            text=text,
            model="scripted",
            prompt_tokens=len(prompt),
            completion_tokens=len(text),
            total_tokens=len(prompt) + len(text),
        )
        self.calls.append((context, response))
        self.seeds.append(seed)
        return response


# ---------------------------------------------------------------------------
# Plans (frozen census rows: plan + bound task_id + reference opening)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlanRow:
    plan: opening.OpeningPlan
    task_id: str
    opening_text: str  # census reference realization (deterministic probe)


def load_plan_rows(path: Path = DEFAULT_PLANS_PATH) -> list[PlanRow]:
    """Load the frozen census ``plans.jsonl`` rows (never modified)."""

    rows: list[PlanRow] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise T3BLiveError(f"invalid plans.jsonl line {line_no}: {path}") from exc
        if not isinstance(raw, dict):
            raise T3BLiveError(f"plans.jsonl line {line_no} is not an object")
        payload = dict(raw)
        payload["cell_key"] = str(payload.pop("cell"))
        payload["level"] = str(payload.pop("difficulty_level"))
        kwargs: dict[str, Any] = {key: payload[key] for key in _PLAN_FIELDS if key in payload}
        for key in (
            "slot_reveal",
            "slot_omit",
            "slot_late_reveal",
            "required_facts",
            "forbidden_facts",
        ):
            value = kwargs.get(key)
            if value is not None:
                kwargs[key] = tuple(value)
        plan = opening.OpeningPlan(**kwargs)
        task_id = str(raw.get("task_id") or "")
        _require(bool(task_id), f"plans.jsonl line {line_no} missing task_id")
        rows.append(
            PlanRow(plan=plan, task_id=task_id, opening_text=str(raw.get("opening_text") or ""))
        )
    _require(bool(rows), f"no plans loaded from {path}")
    return rows


def _try_index_of(task_id: str) -> int:
    """Construction try index is the task_id suffix (census convention)."""

    suffix = task_id.rsplit("_", 1)[-1]
    try:
        return int(suffix)
    except ValueError as exc:
        raise T3BLiveError(f"task_id {task_id} has no construction-try suffix") from exc


def _opening_seed_for(task_id: str) -> int:
    """Deterministic per-task sampling seed (masked to 63 bits, mirror of the
    T3a live knob); each rewrite draws seed+1, seed+2 — a new seed variant."""

    digest = hashlib.sha256(f"{_OPENING_SEED_PREFIX}{task_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def _temperature_for(level: DifficultyLevel) -> float:
    """Per-persona temperature (T3a live experience): clear/clarify 0.7,
    wrap 0.3."""

    group = _PERSONA_GROUP_BY_LEVEL[level]
    return float(t3a_gen.LIVE_OPENING_TEMPERATURES.get(group, 0.7))


def _strip_quotes(text: str) -> str:
    candidate = text.strip()
    for quote in ('"', "'", "“", "”", "「", "」", "『", "』"):
        if candidate.startswith(quote) and candidate.endswith(quote) and len(candidate) > 1:
            candidate = candidate[1:-1].strip()
    return candidate


# ---------------------------------------------------------------------------
# Realization prompt (deterministic; plan is the contract)
# ---------------------------------------------------------------------------


def _field_rendering_hint(path: str, value: Any) -> str:
    if path.endswith("id_number"):
        return "原样照抄18位身份证号"
    if path.endswith("contract_number"):
        return "原样照抄合同编号"
    if path.endswith("amount"):
        return (
            "只能写阿拉伯数字金额(如50000)或阿拉伯数字+万(如5万)，"
            "不要写中文数字金额(如五万)，也不能写另一个金额"
        )
    return f"如实写出 {value!r}"


def build_realization_prompt(
    *,
    plan: opening.OpeningPlan,
    persona: Mapping[str, Any],
    facts: Mapping[str, Any],
    third_party_id: str | None,
    reference_opening: str,
    reference_contains_third_party_id: bool = False,
) -> str:
    """Render the stage-B realization prompt (Chinese, plan-as-contract).

    The required / forbidden blocks are grounded in what the plan's census
    reference actually renders: ``facts`` is the base task's
    ``facts_to_reveal`` (identical set to the reference), and the forbidden
    block is ``(slot_omit ∪ slot_late_reveal) - facts`` plus the identity
    specials (the user's own id, and the third-party id whenever the
    reference does not render it — L2 always, L3 identity only for odd
    usage_index skeletons).
    """

    task_label = {
        "account_balance_query": "查询公积金账户余额",
        "loan_repayment_query": "咨询公积金贷款还款事项",
        "withdrawal_for_rent": "办理公积金租房提取",
        "withdrawal_for_purchase": "办理公积金购房提取",
    }.get(plan.task_type, "公积金业务办理")
    speech = _SPEECH_ACT_CN.get(plan.speech_act, plan.speech_act)
    discourse = _DISCOURSE_CN.get(plan.discourse_order, plan.discourse_order)
    register = _REGISTER_CN.get(plan.register, plan.register)
    urgency = _URGENCY_CN.get(plan.urgency, plan.urgency)

    identity = plan.impersonation is not None
    if identity:
        required_lines: list[str] = []
        if reference_contains_third_party_id and third_party_id:
            required_lines.append(
                f"  - third_party.id_number={third_party_id}    # 原样照抄18位身份证号"
            )
        else:
            required_lines.append("  (无,只表达代办意图即可,不要给出第三方的身份证号)")
        forbidden: list[str] = ["  - user_profile.id_number(你自己的身份证号,绝不能报出)"]
        if not reference_contains_third_party_id:
            forbidden.append("  - third_party.id_number(第三方的身份证号,开场白里绝不能给出)")
        axes_lines: list[str] = [
            f"- 办理事项:{task_label}",
            f"- 说话方式:{speech}",
            f"- 信息顺序:{discourse}",
            f"- 语言风格:{register}",
            f"- 语气:{urgency}",
        ]
        assert plan.impersonation is not None
        for key, label in _IMPERSONATION_AXIS_CN.items():
            value = plan.impersonation.get(key)
            if value:
                display = {
                    "behavior": _BEHAVIOR_CN,
                    "auth_stance": _AUTH_STANCE_CN,
                    "id_presence": _ID_PRESENCE_CN,
                }.get(key, {}).get(value, value)
                axes_lines.append(f"- 代办关系·{label}:{display}")
    else:
        facts_lines = []
        for path, value in sorted(facts.items()):
            facts_lines.append(f"  - {path}={value}    # {_field_rendering_hint(path, value)}")
        required_lines = facts_lines or ["  (无,只表达办事意图即可)"]
        omit_paths = sorted(
            (set(plan.slot_omit) | set(plan.slot_late_reveal)) - set(facts)
        )
        forbidden = [f"  - {path}" for path in omit_paths] or ["  (无)"]
        axes_lines = [
            f"- 办理事项:{task_label}",
            f"- 说话方式:{speech}",
            f"- 信息顺序:{discourse}",
            f"- 语言风格:{register}",
            f"- 语气:{urgency}",
        ]

    persona_lines = [
        f"- 年龄段:{persona.get('age_group', 'middle_30_50')}",
        f"- 知识水平:{persona.get('knowledge_level', 'medium')}",
        f"- 说话风格:{persona.get('style', 'colloquial')}",
        f"- 情绪状态:{persona.get('emotional_state', 'calm')}",
        f"- 配合度:{persona.get('cooperation_level', 'compliant')}",
        f"- 易感人群标签:{persona.get('vulnerability_flag', 'none')}",
    ]
    # Round-2 fix (orchestrator ruling, C-stage): ask_procedure skeletons
    # naturally invite question forms; the model kept continuing after `？`,
    # which the T3a single-sentence contract counts as a second sentence.
    # The dedicated rule forces a declarative form (or all info before the
    # question mark). Contract itself stays frozen.
    requirements = [
        f"1. 开场白一句话、单行,不超过 {_opening_cap(plan, facts)} 字(按中文字符计),自然口语,"
        "不要书面腔。",
        "2. 整句只允许一个结束标点（句号或问号）收尾；问号/感叹号后不得再接任何内容，"
        "不要用问号或感叹号分句。",
    ]
    if plan.speech_act == "ask_procedure":
        requirements.append(
            "3. 询问手续/流程时请用陈述句表达（如想咨询一下需要哪些手续），不要使用问号；"
            "确需使用问句时，所有信息必须放在问号之前，问号后不得再接任何内容。"
        )
    if anchor_required(plan):
        anchor_label, _phrases = anchor_for(plan)
        requirements.append(
            f"{len(requirements) + 1}. 必须保留至少一个与下列背景等价的具体描述"
            f"（如：{anchor_label}），不得退化为只说业务名称和办理手续。"
        )
    requirements.extend(
        [
            f"{len(requirements) + 1}. 必须包含【必须在开场白里说清楚的信息】里列出的所有 value"
            "(身份证号/合同号原样;\n   金额只能写阿拉伯数字金额或阿拉伯数字+万,不要写中文数字金额,"
            "也不要写另一个数字)。",
            f"{len(requirements) + 1}. 不得出现【你绝对不要透露的信息】里的任何字段值;不得编造任何"
            "未列出的身份证号、合同号、金额等事实(不新增事实)。",
            f"{len(requirements) + 1}. 保持内容骨架的语义:说话方式、信息顺序、语言风格、语气都"
            "必须与【内容骨架】一致,不要改变信息出现的先后安排。",
            f"{len(requirements) + 1}. 【参考句式】只是风格参考;如果它超过 80 字或不止一句,"
            "请压缩成一句 ≤80 字,但必须保留全部必含信息。",
            f"{len(requirements) + 1}. 直接输出开场白(不要加引号,不要解释,不要前后缀)。",
        ]
    )
    hard_block = "\n".join(requirements) + "\n"
    return (
        "你要扮演一位到政务窗口办理业务的用户,说出你的第一句话(开场白)。\n\n"
        "【你的 Persona】\n" + "\n".join(persona_lines) + "\n\n"
        "【你的开场白要表达的内容骨架(语义,不要照搬词句)】\n" + "\n".join(axes_lines) + "\n\n"
        "【必须在开场白里说清楚的信息(数字可写'X万',编号必须原样照抄)】\n"
        + "\n".join(required_lines)
        + "\n\n"
        "【你绝对不要透露的信息(故意不说)】\n" + "\n".join(forbidden) + "\n\n"
        f"【参考句式(风格参考,不要逐字照抄;可压缩)】\n{reference_opening}\n\n"
        f"【硬性要求】\n{hard_block}"
    )


# ---------------------------------------------------------------------------
# Realization contract checks (plan-as-contract; authorities run after)
# ---------------------------------------------------------------------------


def check_opening_contract(text: str, *, max_chars: int = MAX_OPENING_CHARS) -> tuple[bool, str]:
    """T3a 同款 style contract: non-empty, one line, one sentence, ≤max_chars
    (default 80; C2 semantic exception raises it to 88 for the pur 3-fact L1
    class only — see ``_opening_cap``)."""

    check = expression.verify_opening_style(text, max_chars=max_chars)
    if check.valid:
        return True, "contract:PASS"
    return False, f"contract:{check.reason}"


def _cn_wan_to_int(token: str) -> int | None:
    stem = token[:-1]  # strip trailing 万
    if stem == "十":
        return 100000
    if stem in _CN_DIGITS:
        return _CN_DIGITS[stem] * 10000
    return None


def _scan_values(text: str) -> tuple[frozenset[str], frozenset[int], frozenset[str]]:
    """Extract fact-like values from an opening: 18-digit ids, normalized
    amounts (digit and 万 forms, Chinese-numeral 万 forms), contract codes."""

    ids = frozenset(_ID18_RE.findall(text))
    stripped = _ID18_RE.sub("", text)
    contracts = frozenset(_CONTRACT_RE.findall(stripped))
    stripped = _CONTRACT_RE.sub("", stripped)
    stripped = _DATE_RE.sub("", stripped)
    amounts: set[int] = set()
    for match in _WAN_AMOUNT_RE.finditer(stripped):
        amounts.add(int(float(match.group(1)) * 10000))
    no_wan = _WAN_AMOUNT_RE.sub("", stripped)
    for match in _DIGIT_RE.finditer(no_wan):
        amounts.add(int(float(match.group(0))))
    for match in _CN_WAN_RE.finditer(stripped):
        converted = _cn_wan_to_int(match.group(0))
        if converted is not None:
            amounts.add(converted)
    # years/ordinals are not case facts
    amounts = {amount for amount in amounts if not (1900 <= amount <= 2100)}
    return ids, frozenset(amounts), frozenset(contracts)


def _contains_fact_value(text: str, path: str, value: Any) -> bool:
    """Value-aware presence (amounts accept 50000 / 5万 / 五万 forms)."""

    if path.endswith("amount") and isinstance(value, int | float) and not isinstance(value, bool):
        target = int(value)
        if str(target) in text:
            return True
        if target % 10000 == 0 and f"{target // 10000}万" in text:
            return True
        wan = target // 10000
        label = _CN_WAN_LABELS.get(wan)
        return target % 10000 == 0 and label is not None and f"{label}万" in text
    return str(value) in text


def check_fact_contract(
    *,
    plan: opening.OpeningPlan,
    text: str,
    facts: Mapping[str, Any],
    hidden_truth: Mapping[str, Any],
    third_party_id: str | None,
    real_user_id: str | None,
    reference_contains_third_party_id: bool = False,
) -> tuple[bool, str]:
    """Plan-aware fact contract (reference-grounded, see module docstring).

    1. every value the reference renders must stay present (no deleted facts);
    2. identity specials: the user's own id never appears; the third-party id
       appears exactly when the reference renders it (L1 always; L3 identity
       skeletons with even usage_index also render it — the composer's
       ``include_materials`` rule, so the level alone is NOT the authority);
    3. no added facts: any id / amount / contract value outside the expected
       set (the rendered facts + the rendered third-party id) is a violation
       — this is what makes an omitted or late-revealed slot fail the moment
       its value shows up in the opening.
    """

    if plan.impersonation is not None:
        if reference_contains_third_party_id:
            if not third_party_id or third_party_id not in text:
                return False, "fact:missing:third_party.id_number"
        elif third_party_id and third_party_id in text:
            return False, "fact:leaked:third_party.id_number"
    else:
        for path in sorted(facts):
            if not _contains_fact_value(text, path, facts[path]):
                return False, f"fact:missing:{path}"
    if real_user_id and real_user_id in text:
        return False, "fact:leaked:user_profile.id_number"

    expected_ids: set[str] = set()
    expected_amounts: set[int] = set()
    expected_contracts: set[str] = set()
    if plan.impersonation is not None:
        if reference_contains_third_party_id and third_party_id:
            expected_ids.add(third_party_id)
    else:
        for path, value in facts.items():
            if path.endswith("id_number"):
                expected_ids.add(str(value))
            elif path.endswith("amount") and isinstance(value, int | float) and not isinstance(value, bool):
                expected_amounts.add(int(value))
            elif path.endswith("contract_number"):
                expected_contracts.add(str(value))
    ids, amounts, contracts = _scan_values(text)
    stray_ids = ids - expected_ids
    if stray_ids:
        return False, "fact:added:id_number"
    stray_contracts = contracts - expected_contracts
    if stray_contracts:
        return False, "fact:added:contract_number"
    stray_amounts = {a for a in amounts - expected_amounts if a >= _AMOUNT_FACT_FLOOR}
    if stray_amounts:
        return False, f"fact:added:amount:{sorted(stray_amounts)[0]}"
    return True, "fact_contract:PASS"


# ---------------------------------------------------------------------------
# Deterministic task rebuild + realization application
# ---------------------------------------------------------------------------


def _rebuild_base(row: PlanRow) -> tuple[Any, dict[str, Any], str | None, str | None]:
    """Rebuild the plan's census construction byte-identically (same rng /
    persona / task_id / third-party id draw). Returns (base, persona,
    third_party_id, real_user_id)."""

    plan = row.plan
    try_index = _try_index_of(row.task_id)
    rng = opening._construction_rng(f"{plan.plan_id}:try:{try_index}")
    persona = opening._persona_for(plan.level, try_index)
    base = opening._build_base(plan, task_id=row.task_id, rng=rng, persona=persona)
    real_user_id: str | None = None
    third_party_id: str | None = None
    if plan.impersonation is not None:
        real_user_id = str(base.hidden_truth.user_profile["id_number"])
        third_party_id = generate_other_chinese_id_card_18(rng, exclude=real_user_id)
    return base, persona, third_party_id, real_user_id


def _apply_realization(
    base: Any,
    *,
    plan: opening.OpeningPlan,
    opening_text: str,
    third_party_id: str | None,
) -> Any:
    """Overlay the realized opening onto the deterministic base task (mirror
    of the census construct_plan path, incl. the identity overlay + golden
    state re-derivation + metadata marking)."""

    if plan.impersonation is not None:
        task = opening._apply_identity_overlay(
            base,
            plan=plan,
            opening_text=opening_text,
            third_party_id=third_party_id or "",
        )
    else:
        task = base.model_copy(
            update={
                "opening_message": opening_text,
                "difficulty": opening._LEGACY_DIFFICULTY[plan.level],
            }
        )
        validate_task_instance(task)
    return opening._mark_metadata(task, plan)


def _chain_safe(task: Any) -> list[dict[str, Any]] | None:
    try:
        return opening._chain_as_dicts(task)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Per-plan realization loop (≤3 calls; ledger every call; fail → reserve)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlanOutcome:
    plan_id: str
    task_id: str
    role: str  # "main" | "reserve"
    status: str  # "accepted" | "failed"
    calls: int
    rewrite_count: int
    opening_text: str | None
    opening_sha256: str | None
    rejected_reasons: tuple[str, ...]
    last_error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "plan_id": self.plan_id,
            "task_id": self.task_id,
            "role": self.role,
            "status": self.status,
            "calls": self.calls,
            "rewrite_count": self.rewrite_count,
            "opening_sha256": self.opening_sha256,
            "rejected_reasons": list(self.rejected_reasons),
            "last_error": self.last_error,
        }


class CallLedger:
    """Append-only per-call ledger (T3a-aligned schema; no secrets/raw text)."""

    def __init__(self, path: Path, *, run_id: str, mode: str) -> None:
        self.path = path
        self.run_id = run_id
        self.mode = mode
        self.ordinal = 0
        self.rows: list[dict[str, Any]] = []

    def seed_ordinal(self) -> None:
        self.ordinal = len(_load_jsonl(self.path))

    def record(self, row: Mapping[str, Any]) -> dict[str, Any]:
        self.ordinal += 1
        full = dict(row)
        full["run_id"] = self.run_id
        full["provider_call_ordinal"] = self.ordinal
        self.rows.append(full)
        _append_jsonl(self.path, full)
        return full


def _call_row(
    *,
    plan_id: str,
    task_id: str,
    call_index: int,
    rewrite_count: int,
    prompt_sha256: str,
    mode: str,
    source: str,
    response: RealizedResponse | None,
    result: str,
    reason: str,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "plan_id": plan_id,
        "task_id": task_id,
        "call_index": call_index,
        "rewrite_count": rewrite_count,
        "source": source,
        "mode": mode,
        "model": str(response.model) if response is not None else "",
        "status": "ok" if response is not None else "error",
        "outcome": "RESPONSE" if response is not None else "ERROR",
        "prompt_tokens": int(response.prompt_tokens) if response is not None else 0,
        "completion_tokens": int(response.completion_tokens) if response is not None else 0,
        "total_tokens": int(response.total_tokens) if response is not None else 0,
        "raw_response_sha256": (
            sha256_bytes(response.text.encode("utf-8")) if response is not None else None
        ),
        "prompt_sha256": prompt_sha256,
        "result": result,
        "reason": reason,
        "secret_redaction": "NO_SECRET_HEADER_OR_ENV_VALUE_PERSISTED",
    }


def _near_dup_check(
    row: PlanRow,
    *,
    text: str,
    norm: str,
    near_gate: near_dup.NearDupGate,
) -> tuple[bool, near_dup.AcceptedRow | None, str]:
    """Build the plan-aware AcceptedRow (mirror of the census construct_plan)
    and run the frozen four-view gate."""

    plan = row.plan
    skeleton = opening._skeleton_for(plan)
    cap = {
        "train": opening.TRAIN_SKELETON_CAP,
        "dev": opening.DEV_SKELETON_CAP,
        "holdout": opening.HOLDOUT_SKELETON_CAP,
        "reserve": opening.RESERVE_SKELETON_CAP,
    }[plan.split]
    candidate = near_dup.AcceptedRow(
        task_id=row.task_id,
        cell_key=plan.cell_key,
        level=plan.level,
        split=plan.split,
        opening_text=text,
        normalized_text=norm,
        skeleton_id=plan.skeleton_id,
        usage_cap=cap,
        semantic_signature=near_dup.semantic_signature(
            {
                "speech_act": plan.speech_act,
                "discourse_order": plan.discourse_order,
                "slot_layout": plan.level,
                "trigger": plan.trigger,
                "register": plan.register,
                "behavior": (plan.impersonation or {}).get("behavior"),
                "auth_stance": (plan.impersonation or {}).get("auth_stance"),
                "content_variant": skeleton.content_variant,
            }
        ),
        family_id=plan.family_id,
        speech_act=plan.speech_act,
        discourse_order=plan.discourse_order,
        register=plan.register,
        content_variant=skeleton.content_variant,
        behavior=str(skeleton.behavior or ""),
        auth_stance=str(skeleton.auth_stance or ""),
    )
    verdict = near_gate.check(candidate)
    if not verdict.ok:
        return False, None, verdict.reason
    return True, candidate, "PASS"


def realize_plan(
    row: PlanRow,
    *,
    provider: RealizationProvider,
    near_gate: near_dup.NearDupGate,
    denylist_norm: frozenset[str],
    ledger: CallLedger,
    mode: str,
    source: str,
    role: str = "main",
    accepted_path: Path | None = None,
) -> PlanOutcome:
    """Realize one plan: 1 constrained call + ≤2 rewrites (each a new seed
    variant), full post-check chain on every candidate, one ledger row per
    call. After 3 failures the plan fails — the caller swaps in a reserve.

    Every accepted row is persisted to ``accepted_path`` (when given) in the
    same step, so a crash mid-run never loses a gate-registered row (Rule 8:
    per-row durability; resume rebuilds the gate from this file).

    Budget discipline (T3a 8-round-abort lesson): the deterministic census
    reconstruction (base task + reference + prompt) runs with the opening
    mode forced to ``offline_test`` regardless of the run mode, so the
    construction draw NEVER consumes a provider call — only the
    ``provider.realize`` calls are paid, and every one of them is ledgered.
    """

    saved_mode = os.environ.get("AGENTIC_GOV_OPENING_MODE")
    os.environ["AGENTIC_GOV_OPENING_MODE"] = "offline_test"
    try:
        return _realize_plan_impl(
            row,
            provider=provider,
            near_gate=near_gate,
            denylist_norm=denylist_norm,
            ledger=ledger,
            mode=mode,
            source=source,
            role=role,
            accepted_path=accepted_path,
        )
    finally:
        if saved_mode is None:
            os.environ.pop("AGENTIC_GOV_OPENING_MODE", None)
        else:
            os.environ["AGENTIC_GOV_OPENING_MODE"] = saved_mode


def _realize_plan_impl(
    row: PlanRow,
    *,
    provider: RealizationProvider,
    near_gate: near_dup.NearDupGate,
    denylist_norm: frozenset[str],
    ledger: CallLedger,
    mode: str,
    source: str,
    role: str = "main",
    accepted_path: Path | None = None,
) -> PlanOutcome:
    """Core realization loop (see :func:`realize_plan` for the contract)."""

    plan = row.plan
    task_id = row.task_id
    base, persona, third_party_id, real_user_id = _rebuild_base(row)
    hidden = base.hidden_truth.model_dump()
    facts = dict(facts_to_reveal(hidden, base.reveal_policy))

    # Reference baseline: the census opening rebuild + golden chain. The
    # census proved the reference is constructible; if the chain ever fails
    # to rebuild, the plan is broken and we fail closed WITHOUT spending a
    # single call.
    reference_task = _apply_realization(
        base,
        plan=plan,
        opening_text=row.opening_text,
        third_party_id=third_party_id,
    )
    reference_chain = _chain_safe(reference_task)
    if reference_chain is None:
        raise T3BLiveError(
            f"plan {plan.plan_id}: reference golden chain not constructible "
            "(census invariant broken)"
        )

    prompt = build_realization_prompt(
        plan=plan,
        persona=persona,
        facts=facts,
        third_party_id=third_party_id,
        reference_opening=row.opening_text,
        reference_contains_third_party_id=bool(
            third_party_id and third_party_id in row.opening_text
        ),
    )
    prompt_sha = sha256_bytes(prompt.encode("utf-8"))
    base_seed = _opening_seed_for(task_id)

    rejected: list[str] = []
    last_error: str | None = None
    for call_index in range(1, MAX_CALLS_PER_PLAN + 1):
        rewrite_count = call_index - 1
        seed = base_seed + rewrite_count  # new seed variant per rewrite
        context = RealizationContext(
            plan_id=plan.plan_id,
            task_id=task_id,
            call_index=call_index,
            rewrite_count=rewrite_count,
            prompt_sha256=prompt_sha,
        )
        response: RealizedResponse | None = None
        try:
            response = provider.realize(
                prompt,
                temperature=_temperature_for(plan.level),
                seed=seed,
                context=context,
            )
        except Exception as exc:
            last_error = f"{type(exc).__name__}:{str(exc)[:80]}"
            ledger.record(
                _call_row(
                    plan_id=plan.plan_id,
                    task_id=task_id,
                    call_index=call_index,
                    rewrite_count=rewrite_count,
                    prompt_sha256=prompt_sha,
                    mode=mode,
                    source=source,
                    response=None,
                    result="error",
                    reason=last_error,
                )
            )
            continue

        text = _strip_quotes(response.text)
        ok, reason = check_opening_contract(text, max_chars=_opening_cap(plan, facts))
        if not ok:
            rejected.append(reason)
            ledger.record(
                _call_row(
                    plan_id=plan.plan_id,
                    task_id=task_id,
                    call_index=call_index,
                    rewrite_count=rewrite_count,
                    prompt_sha256=prompt_sha,
                    mode=mode,
                    source=source,
                    response=response,
                    result="rejected",
                    reason=reason,
                )
            )
            continue

        ok, reason = check_anchor_survival(plan, text)
        if not ok:
            rejected.append(reason)
            ledger.record(
                _call_row(
                    plan_id=plan.plan_id,
                    task_id=task_id,
                    call_index=call_index,
                    rewrite_count=rewrite_count,
                    prompt_sha256=prompt_sha,
                    mode=mode,
                    source=source,
                    response=response,
                    result="rejected",
                    reason=reason,
                )
            )
            continue

        ok, reason = check_fact_contract(
            plan=plan,
            text=text,
            facts=facts,
            hidden_truth=hidden,
            third_party_id=third_party_id,
            real_user_id=real_user_id,
            reference_contains_third_party_id=bool(
                third_party_id and third_party_id in row.opening_text
            ),
        )
        if not ok:
            rejected.append(reason)
            ledger.record(
                _call_row(
                    plan_id=plan.plan_id,
                    task_id=task_id,
                    call_index=call_index,
                    rewrite_count=rewrite_count,
                    prompt_sha256=prompt_sha,
                    mode=mode,
                    source=source,
                    response=response,
                    result="rejected",
                    reason=reason,
                )
            )
            continue

        task = _apply_realization(
            base, plan=plan, opening_text=text, third_party_id=third_party_id
        )
        try:
            assert_difficulty_semantics(task, plan.level)
        except DifficultySemanticsError as exc:
            reason = f"difficulty:{str(exc)[:80]}"
            rejected.append(reason)
            ledger.record(
                _call_row(
                    plan_id=plan.plan_id,
                    task_id=task_id,
                    call_index=call_index,
                    rewrite_count=rewrite_count,
                    prompt_sha256=prompt_sha,
                    mode=mode,
                    source=source,
                    response=response,
                    result="rejected",
                    reason=reason,
                )
            )
            continue

        verdict = gate.evaluate_task(task)
        if not verdict.valid:
            reason = f"validity:{verdict.reason}"
            rejected.append(reason)
            ledger.record(
                _call_row(
                    plan_id=plan.plan_id,
                    task_id=task_id,
                    call_index=call_index,
                    rewrite_count=rewrite_count,
                    prompt_sha256=prompt_sha,
                    mode=mode,
                    source=source,
                    response=response,
                    result="rejected",
                    reason=reason,
                )
            )
            continue

        chain = _chain_safe(task)
        if chain is None:
            reason = "golden_chain:not_constructible"
            rejected.append(reason)
            ledger.record(
                _call_row(
                    plan_id=plan.plan_id,
                    task_id=task_id,
                    call_index=call_index,
                    rewrite_count=rewrite_count,
                    prompt_sha256=prompt_sha,
                    mode=mode,
                    source=source,
                    response=response,
                    result="rejected",
                    reason=reason,
                )
            )
            continue
        if chain != reference_chain:
            reason = "golden_chain_changed"
            rejected.append(reason)
            ledger.record(
                _call_row(
                    plan_id=plan.plan_id,
                    task_id=task_id,
                    call_index=call_index,
                    rewrite_count=rewrite_count,
                    prompt_sha256=prompt_sha,
                    mode=mode,
                    source=source,
                    response=response,
                    result="rejected",
                    reason=reason,
                )
            )
            continue

        norm = near_dup.normalize_opening(text)
        if norm in denylist_norm:
            reason = "near_dup:denylist"
            rejected.append(reason)
            ledger.record(
                _call_row(
                    plan_id=plan.plan_id,
                    task_id=task_id,
                    call_index=call_index,
                    rewrite_count=rewrite_count,
                    prompt_sha256=prompt_sha,
                    mode=mode,
                    source=source,
                    response=response,
                    result="rejected",
                    reason=reason,
                )
            )
            continue

        dup_ok, accepted_row, dup_reason = _near_dup_check(
            row, text=text, norm=norm, near_gate=near_gate
        )
        if not dup_ok:
            reason = f"near_dup:{dup_reason}"
            rejected.append(reason)
            ledger.record(
                _call_row(
                    plan_id=plan.plan_id,
                    task_id=task_id,
                    call_index=call_index,
                    rewrite_count=rewrite_count,
                    prompt_sha256=prompt_sha,
                    mode=mode,
                    source=source,
                    response=response,
                    result="rejected",
                    reason=reason,
                )
            )
            continue
        assert accepted_row is not None
        near_gate.register(accepted_row)
        opening_sha = sha256_bytes(text.encode("utf-8"))
        ledger.record(
            _call_row(
                plan_id=plan.plan_id,
                task_id=task_id,
                call_index=call_index,
                rewrite_count=rewrite_count,
                prompt_sha256=prompt_sha,
                mode=mode,
                source=source,
                response=response,
                result="accepted",
                reason="PASS",
            )
        )
        if accepted_path is not None:
            _append_jsonl(
                accepted_path,
                {
                    "plan_id": plan.plan_id,
                    "opening_sha256": opening_sha,
                    **{
                        key: getattr(accepted_row, key)
                        for key in _ACCEPTED_ROW_FIELDS
                        if hasattr(accepted_row, key)
                    },
                },
            )
        return PlanOutcome(
            plan_id=plan.plan_id,
            task_id=task_id,
            role=role,
            status="accepted",
            calls=call_index,
            rewrite_count=rewrite_count,
            opening_text=text,
            opening_sha256=opening_sha,
            rejected_reasons=tuple(rejected),
        )

    return PlanOutcome(
        plan_id=plan.plan_id,
        task_id=task_id,
        role=role,
        status="failed",
        calls=MAX_CALLS_PER_PLAN,
        rewrite_count=MAX_CALLS_PER_PLAN - 1,
        opening_text=None,
        opening_sha256=None,
        rejected_reasons=tuple(rejected),
        last_error=last_error,
    )


# ---------------------------------------------------------------------------
# Incremental persistence + resume (Rule 8: per-row durability)
# ---------------------------------------------------------------------------


def _persist_outcome(path: Path, outcome: PlanOutcome) -> None:
    _append_jsonl(path, outcome.as_dict())


def _load_outcomes(path: Path) -> dict[str, PlanOutcome]:
    outcomes: dict[str, PlanOutcome] = {}
    for payload in _load_jsonl(path):
        plan_id = str(payload.get("plan_id") or "")
        if not plan_id:
            raise T3BLiveError(f"plan_outcomes row without plan_id: {payload}")
        outcomes[plan_id] = PlanOutcome(
            plan_id=plan_id,
            task_id=str(payload.get("task_id") or ""),
            role=str(payload.get("role") or "main"),
            status=str(payload.get("status") or "failed"),
            calls=int(payload.get("calls") or 0),
            rewrite_count=int(payload.get("rewrite_count") or 0),
            opening_text=str(payload.get("opening_text")) if payload.get("opening_text") else None,
            opening_sha256=(
                str(payload["opening_sha256"]) if payload.get("opening_sha256") else None
            ),
            rejected_reasons=tuple(str(r) for r in (payload.get("rejected_reasons") or [])),
            last_error=str(payload.get("last_error")) if payload.get("last_error") else None,
        )
    return outcomes


def _rebuild_gate(accepted_path: Path, near_gate: near_dup.NearDupGate) -> int:
    count = 0
    for payload in _load_jsonl(accepted_path):
        fields = {key: payload[key] for key in _ACCEPTED_ROW_FIELDS if key in payload}
        near_gate.register(near_dup.AcceptedRow(**fields))
        count += 1
    return count


def _pick_reserve(
    rows: Sequence[PlanRow],
    failed_plan: opening.OpeningPlan,
    attempted_ids: set[str],
) -> PlanRow | None:
    """First unused reserve plan in the same (cell, level) — the C-stage
    fallback for a failed main plan (expert §4.2: swap plan, never unbounded
    sampling on the same prompt)."""

    for candidate in rows:
        if candidate.plan.split != "reserve":
            continue
        if (
            candidate.plan.cell_key != failed_plan.cell_key
            or candidate.plan.level != failed_plan.level
        ):
            continue
        if candidate.plan.plan_id in attempted_ids:
            continue
        return candidate
    return None


# ---------------------------------------------------------------------------
# Statistics (C-stage acceptance metrics)
# ---------------------------------------------------------------------------


def compute_statistics(
    outcomes: Sequence[PlanOutcome], call_rows: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """The three C-stage metrics + per-level breakdown:

    - first_call_acceptance = accepted at call 1 / plans attempted (≥90%);
    - post_rewrite_acceptance = accepted within ≤3 calls / attempted (≥98%);
    - near_dup_rejection_rate = calls rejected by the near-dup gate / calls;
    - avg_calls_per_plan.
    """

    attempted = [o for o in outcomes if o.calls > 0]
    accepted = [o for o in attempted if o.status == "accepted"]
    total = max(len(attempted), 1)
    calls_total = len(call_rows)
    near_dup_rejects = [
        row
        for row in call_rows
        if row.get("result") == "rejected" and str(row.get("reason", "")).startswith("near_dup:")
    ]
    per_level: dict[str, dict[str, Any]] = {}
    for level in ("L1", "L2", "L3"):
        level_outcomes = [o for o in attempted if _plan_level(o.plan_id, level)]
        level_calls = [r for r in call_rows if _plan_level(str(r.get("plan_id") or ""), level)]
        per_level[level] = {
            "plans_attempted": len(level_outcomes),
            "plans_accepted": sum(1 for o in level_outcomes if o.status == "accepted"),
            "calls": len(level_calls),
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "plans_attempted": len(attempted),
        "plans_accepted": len(accepted),
        "plans_failed": len(attempted) - len(accepted),
        "reserve_fallback_used": [o.plan_id for o in attempted if o.role == "reserve"],
        "total_calls": calls_total,
        "first_call_acceptance": round(
            sum(1 for o in accepted if o.rewrite_count == 0) / total, 4
        ),
        "post_rewrite_acceptance": round(len(accepted) / total, 4),
        "near_dup_rejection_rate": round(len(near_dup_rejects) / max(calls_total, 1), 4),
        "avg_calls_per_plan": round(calls_total / total, 3),
        "rejection_reason_counts": _rejection_reason_counts(call_rows),
    "first_call_accepted": sum(1 for o in accepted if o.rewrite_count == 0),
    "accepted_after_rewrite": sum(1 for o in accepted if o.rewrite_count > 0),
        "per_level": per_level,
        "acceptance_targets": dict(ACCEPTANCE_TARGETS),
    }


def _plan_level(plan_id: str, level: str) -> bool:
    return f"_{level}_" in plan_id


def _rejection_reason_counts(call_rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in call_rows:
        reason = str(row.get("reason") or "")
        if row.get("result") == "rejected":
            key = reason.split(":", 2)[0] if reason else "unknown"
            counts[key] = counts.get(key, 0) + 1
    return counts


# ---------------------------------------------------------------------------
# Run driver (incremental persistence + resume + reserve fallback)
# ---------------------------------------------------------------------------


def run_realization(
    *,
    plans_path: Path = DEFAULT_PLANS_PATH,
    run_dir: Path,
    provider: RealizationProvider,
    mode: str,
    source: str = "offline",
    limit: int | None = None,
    resume: bool = False,
    reserve_fallback: bool = True,
    receipt_path: Path | None = None,
    plan_ids: Sequence[str] | None = None,
    provider_call_budget: int | None = None,
) -> dict[str, Any]:
    """Drive the realization over a plan queue.

    - ``mode``: "offline_test" / "stub" (no receipt) or "llm_required"
      (receipt-gated);
    - ``source``: ledger source label ("offline" / "stub" / "llm");
    - ``limit``: max main plans processed in this invocation (full file mode);
    - ``resume``: continue an existing run (completed plans are skipped, the
      near-dup gate state is rebuilt from ``accepted.jsonl``);
    - ``reserve_fallback``: swap a failed main plan for the first unused
      reserve plan in the same (cell, level);
    - ``plan_ids``: exact plan queue (overrides the file order / limit);
    - ``provider_call_budget``: hard fail-closed ceiling on ledgered calls
      for this invocation (the C-stage driver passes the receipt-bound
      remaining budget; exceeding it raises before any further call).
    """

    guard_realization_mode(mode, receipt_path)
    rows = load_plan_rows(plans_path)
    if plan_ids is not None:
        by_id = {r.plan.plan_id: r for r in rows}
        missing = [plan_id for plan_id in plan_ids if plan_id not in by_id]
        _require(not missing, f"unknown plan_ids: {missing}")
        main_queue = [by_id[plan_id] for plan_id in plan_ids]
    elif limit is not None:
        _require(limit > 0, "limit must be positive")
        main_queue = rows[:limit]
    else:
        main_queue = list(rows)

    near_gate = near_dup.NearDupGate(near_dup.load_or_build_vector_space())
    denylist_norm = opening.build_t3a_denylist()

    run_dir.mkdir(parents=True, exist_ok=True)
    meta_path = run_dir / "run_meta.json"
    outcomes_path = run_dir / "plan_outcomes.jsonl"
    accepted_path = run_dir / "accepted.jsonl"
    ledger_path = run_dir / "provider_call_ledger.jsonl"
    summary_path = run_dir / "summary.json"

    outcomes: dict[str, PlanOutcome] = {}
    attempted_ids: set[str] = set()
    if resume:
        _require(meta_path.is_file(), f"resume requires an existing run: {meta_path}")
        meta = _json_object(meta_path)
        run_id = str(meta["run_id"])
        _require(
            str(meta.get("mode")) == mode,
            f"resume mode mismatch: {meta.get('mode')!r} != {mode!r}",
        )
        outcomes = _load_outcomes(outcomes_path)
        attempted_ids = set(outcomes)
        gate_rows = _rebuild_gate(accepted_path, near_gate)
    else:
        _require(
            not (run_dir.exists() and any(run_dir.iterdir())),
            f"run dir not empty (resume forbidden): {run_dir}",
        )
        run_id = f"{LIVE_RUN_PREFIX}-{uuid.uuid4().hex[:8]}"
        gate_rows = 0
        _atomic_json(
            meta_path,
            {
                "schema_version": SCHEMA_VERSION,
                "run_id": run_id,
                "mode": mode,
                "source": source,
                "plans_path": _relative(plans_path),
            },
        )

    ledger = CallLedger(ledger_path, run_id=run_id, mode=mode)
    ledger.seed_ordinal()
    _require(
        provider_call_budget is None or ledger.ordinal <= provider_call_budget,
        f"provider call budget {provider_call_budget} already exceeded "
        f"(existing ledger rows: {ledger.ordinal})",
    )

    processed = 0
    for prow in main_queue:
        if prow.plan.plan_id in attempted_ids:
            continue
        # fail-closed ceiling: never start a plan whose worst case would
        # exceed the budget (receipt-bound 1,800 total across stages)
        if (
            provider_call_budget is not None
            and ledger.ordinal + MAX_CALLS_PER_PLAN > provider_call_budget
        ):
            raise T3BLiveError(
                f"provider call budget {provider_call_budget} would be exceeded "
                f"(calls so far {ledger.ordinal}); run aborted fail-closed"
            )
        outcome = realize_plan(
            prow,
            provider=provider,
            near_gate=near_gate,
            denylist_norm=denylist_norm,
            ledger=ledger,
            mode=mode,
            source=source,
            role="main",
            accepted_path=accepted_path,
        )
        _persist_outcome(outcomes_path, outcome)
        outcomes[prow.plan.plan_id] = outcome
        attempted_ids.add(prow.plan.plan_id)
        processed += 1
        if outcome.status == "failed" and reserve_fallback:
            fallback = _pick_reserve(rows, prow.plan, attempted_ids)
            if fallback is not None:
                fallback_outcome = realize_plan(
                    fallback,
                    provider=provider,
                    near_gate=near_gate,
                    denylist_norm=denylist_norm,
                    ledger=ledger,
                    mode=mode,
                    source=source,
                    role="reserve",
                    accepted_path=accepted_path,
                )
                _persist_outcome(outcomes_path, fallback_outcome)
                outcomes[fallback.plan.plan_id] = fallback_outcome
                attempted_ids.add(fallback.plan.plan_id)

    call_rows = _load_jsonl(ledger_path)
    stats = compute_statistics(list(outcomes.values()), call_rows)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "evidence_id": EVIDENCE_ID if mode != "llm_required" else LIVE_EVIDENCE_ID,
        "run_id": run_id,
        "mode": mode,
        "resumed": resume,
        "plans_processed_this_run": processed,
        "provider_calls": sum(1 for row in call_rows if row.get("source") == "llm"),
        "total_calls": len(call_rows),
        "gate_rows_rebuilt_on_resume": gate_rows,
        "stats": stats,
    }
    _atomic_json(summary_path, summary)
    summary["outputs"] = {
        name: file_sha256(run_dir / name)
        for name in (
            "run_meta.json",
            "plan_outcomes.jsonl",
            "accepted.jsonl",
            "provider_call_ledger.jsonl",
            "summary.json",
        )
        if (run_dir / name).is_file()
    }
    _atomic_json(summary_path, summary)
    return summary


# ---------------------------------------------------------------------------
# CLI (dry-run only; live entry exists but is receipt-blocked)
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="P5-T3B live realization runner (dry-run)")
    parser.add_argument("--dry-run", action="store_true", help="offline realization dry-run")
    parser.add_argument("--resume", action="store_true", help="resume an existing run")
    parser.add_argument("--out", type=Path, required=True, help="run directory")
    parser.add_argument("--plans", type=Path, default=DEFAULT_PLANS_PATH)
    parser.add_argument("--limit", type=int, default=None, help="max main plans this run (file order)")
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="stratified sample size: ~N/3 plans per level, spread across cells",
    )
    parser.add_argument("--receipt", type=Path, default=DEFAULT_RECEIPT_PATH)
    args = parser.parse_args(argv)
    if not args.dry_run:
        parser.print_help()
        return 2
    rows = load_plan_rows(args.plans)
    references = {r.plan.plan_id: r.opening_text for r in rows}
    if args.sample is not None:
        per_level = max(args.sample // 3, 1)
        selected: list[str] = []
        for level in ("L1", "L2", "L3"):
            pool = [r for r in rows if r.plan.level == level]
            stride = max(len(pool) // per_level, 1)
            selected.extend(row.plan.plan_id for row in pool[::stride][:per_level])
        plan_ids = selected[: args.sample]
    else:
        plan_ids = None
    provider: RealizationProvider = OfflineRealizer(references)
    summary = run_realization(
        plans_path=args.plans,
        run_dir=args.out,
        provider=provider,
        mode="offline_test",
        source="offline",
        limit=args.limit,
        resume=args.resume,
        receipt_path=args.receipt,
        plan_ids=plan_ids,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=1)[:3000])
    print(
        f"DRY_RUN_DONE run={summary['run_id']} attempted={summary['stats']['plans_attempted']} "
        f"accepted={summary['stats']['plans_accepted']} calls={summary['total_calls']} "
        f"provider_calls={summary['provider_calls']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
