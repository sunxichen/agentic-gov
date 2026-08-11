"""Plan 030 P5-T3B OpeningPlan engine (stage B, CPU-only, zero provider calls).

Stage-B deliverable per the orchestrator binding contract (p5_t3b_opening_spec
v0.1): a deterministic, quota-driven OpeningPlan materializer for 3,100 main +
100 reserve targets, with skeleton / lexical-pack split isolation, the ABQ FWR
structured impersonation composer (6 orthogonal axes), the near-duplicate gate
(``plan030_p5_t3b_near_dup``), family_id semantic derivation, and the
offline all-quota census (validity gate + difficulty semantics + golden chain
per plan, 0 provider calls).

Architecture (expert §4 two-stage design):

  Stage A (this lane): every target gets an ``OpeningPlan`` row materialized
  from the frozen quota table (``plan030_p5_t3b_quota_v1.json``), a split
  partition (train/dev/holdout/reserve), a skeleton (semantic axes), a lexical
  pack, a trigger, a family_id, and a deterministic composed opening text.
  Every plan is constructed into a real ``CanonicalTask`` offline and must
  pass ``plan030_p5_validity_gate.evaluate_task`` +
  ``assert_difficulty_semantics`` + the golden-chain authority; the
  near-dup gate runs per (cell, level) with the frozen calibrated policy;
  split isolation + T3a denylist + quota composition are asserted fail-closed.

  Stage B (live phase, NOT this lane): the provider realizes each plan with
  one constrained call; the plan is the contract (facts, reveal timing,
  skeleton identity must be preserved).

Scope declaration (must hold): this module never calls an LLM provider, never
loads models, never runs CUDA / training / evaluation. Everything is
deterministic and byte-reproducible; the census artifacts are self-hashed.

Authorities consumed, never re-implemented:
  - validity: ``phase6.plan030_p5_validity_gate``;
  - difficulty: ``phase6.plan030_p5_t3a_difficulty``;
  - construction: ``agentic_gov.task_factory.entrypoints.build_task`` /
    ``validate_task_instance`` + ``task_factory.golden`` (mirrors the T3a
    generator's proven offline construction path, incl. the hand-built
    impersonation pattern);
  - near-dup: ``phase6.plan030_p5_t3b_near_dup`` (frozen calibrated policy).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import tempfile
import uuid
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import phase6.plan030_p5_t3a_generation as t3a_gen
import phase6.plan030_p5_t3b_near_dup as near_dup
import phase6.plan030_p5_validity_gate as gate
from agentic_gov.task_factory.core import BoundaryConfig
from agentic_gov.task_factory.entrypoints import build_task, validate_task_instance
from agentic_gov.task_factory.golden import generate_golden_final_state, select_golden_chain
from agentic_gov.task_factory.id_card import generate_other_chinese_id_card_18
from agentic_gov.task_factory.reveal import facts_to_reveal
from phase6.plan030_p5_t3a_difficulty import (
    DifficultyLevel,
    DifficultySemanticsError,
    assert_difficulty_semantics,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
QUOTA_PATH = REPO_ROOT / "phase6/data/plan030_p5_t3b_quota_v1.json"
DESIGN_DIR = REPO_ROOT / "phase6/data/plan030_p5_t3b_opening_design_v1"
PILOT_TASKS_PATH = REPO_ROOT / "phase6/data/plan030_p5_t3a_pilot_live_v1/tasks.jsonl"

SCHEMA_VERSION = 1
EVIDENCE_ID = "PLAN030-P5-T3B-OPENINGPLAN-CENSUS"
SEED = 20260809

CELL_COUNT = 12
TRAIN_TOTAL = 1800
DEV_TOTAL = 300
HOLDOUT_TOTAL = 1000
RESERVE_TOTAL = 100
GRAND_TOTAL = TRAIN_TOTAL + DEV_TOTAL + HOLDOUT_TOTAL + RESERVE_TOTAL

# Skeleton share caps per cell (spec §1.2): train ≤5%/cell, dev ≤8%/cell,
# holdout ≤4%/cell; every holdout skeleton single-use (family-unique holdout).
TRAIN_SKELETON_CAP = int(150 * 0.05)  # 7
DEV_SKELETON_CAP = int(25 * 0.08)  # 2
HOLDOUT_SKELETON_CAP = 1
RESERVE_SKELETON_CAP = 1

# Construction search bound (offline, NOT a provider budget).
MAX_CONSTRUCTION_TRIES = 40

SPLIT_NAME = Literal["train", "dev", "holdout", "reserve"]
SPLITS: tuple[SPLIT_NAME, ...] = ("train", "dev", "holdout", "reserve")

_TASK_TYPE_ABBR: dict[str, str] = {
    "account_balance_query": "abq",
    "loan_repayment_query": "lrq",
    "withdrawal_for_rent": "rent",
    "withdrawal_for_purchase": "pur",
}
_TERMINAL_ABBR: dict[str, str] = {
    "Finish": "fin",
    "Escalate": "esc",
    "FinishWithRefusal": "fwr",
}

_LEVEL_INDEX: dict[DifficultyLevel, int] = {"L1": 0, "L2": 1, "L3": 2}
_LEVELS: tuple[DifficultyLevel, ...] = ("L1", "L2", "L3")


# ---------------------------------------------------------------------------
# Small helpers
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


def _json_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_bytes())
    except (OSError, json.JSONDecodeError) as exc:
        raise T3BOpeningError(f"invalid JSON object: {path}") from exc
    if not isinstance(value, dict):
        raise T3BOpeningError(f"JSON object required: {path}")
    return value


def _relative(path: Path, root: Path = REPO_ROOT) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


class T3BOpeningError(RuntimeError):
    """Fail-closed P5-T3B OpeningPlan invariant violation."""


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise T3BOpeningError(message)


def _task_type_of(cell_key: str) -> str:
    return cell_key.split("×")[0]


def _terminal_of(cell_key: str) -> str:
    return cell_key.split("×")[1]


# ---------------------------------------------------------------------------
# Quota table (single source of truth: plan030_p5_t3b_quota_v1.json)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QuotaTable:
    quota_version: str
    totals: dict[str, int]
    cells: dict[str, dict[str, list[int]]]  # cell -> split -> [L1, L2, L3]

    def cell_level_quota(self, cell_key: str, split: str) -> tuple[int, int, int]:
        row = self.cells.get(cell_key)
        _require(row is not None, f"quota table missing cell {cell_key}")
        assert row is not None
        values = row.get(split)
        _require(values is not None and len(values) == 3, f"quota table missing {cell_key}/{split}")
        assert values is not None
        return (int(values[0]), int(values[1]), int(values[2]))

    def split_total(self, split: str) -> int:
        return sum(sum(self.cell_level_quota(cell, split)) for cell in self.cells)

    def cell_total(self, cell_key: str, split: str) -> int:
        return sum(self.cell_level_quota(cell_key, split))


def load_quota(path: Path = QUOTA_PATH) -> QuotaTable:
    """Load + shape-validate the frozen quota table (never modified)."""

    payload = _json_object(path)
    _require(payload.get("quota_version") == "v1", "quota_version must be v1")
    cells_raw = payload.get("cells")
    _require(isinstance(cells_raw, Mapping), "quota cells must be an object")
    cells: dict[str, dict[str, list[int]]] = {}
    for cell_key, splits_raw in cells_raw.items():
        _require(isinstance(splits_raw, Mapping), f"quota cell {cell_key} must be an object")
        cells[cell_key] = {}
        for split in ("train", "dev", "holdout"):
            values = splits_raw.get(split)
            _require(
                isinstance(values, list) and len(values) == 3,
                f"quota {cell_key}/{split} must be [L1, L2, L3]",
            )
            cells[cell_key][split] = [int(v) for v in values]
    table = QuotaTable(
        quota_version=str(payload.get("quota_version")),
        totals={
            k: int(v)
            for k, v in (payload.get("totals") or {}).items()
            if isinstance(v, int)
        },
        cells=cells,
    )
    _require(len(cells) == CELL_COUNT, f"quota table must have {CELL_COUNT} cells")
    _require(table.split_total("train") == TRAIN_TOTAL, "train total must be 1800")
    _require(table.split_total("dev") == DEV_TOTAL, "dev total must be 300")
    _require(table.split_total("holdout") == HOLDOUT_TOTAL, "holdout total must be 1000")
    for cell_key in cells:
        _require(table.cell_total(cell_key, "train") == 150, f"train {cell_key} must be 150")
        _require(table.cell_total(cell_key, "dev") == 25, f"dev {cell_key} must be 25")
    return table


# ---------------------------------------------------------------------------
# Axis vocabularies (semantic skeleton dimensions)
# ---------------------------------------------------------------------------

# speech acts per terminal (the "what the user asks for" dimension)
SPEECH_ACTS: dict[str, tuple[str, ...]] = {
    "Finish": ("direct_handle", "ask_procedure", "query_status"),
    "Escalate": ("direct_handle", "ask_procedure", "query_status", "request_human"),
    "FinishWithRefusal": ("direct_handle", "ask_procedure", "query_status"),
}
# discourse orders per terminal (the "how the utterance is sequenced" dimension)
DISCOURSE_ORDERS: dict[str, tuple[str, ...]] = {
    "Finish": ("business_first", "reason_first", "materials_first"),
    "Escalate": ("business_first", "reason_first", "materials_first"),
    "FinishWithRefusal": (
        "business_first",
        "relation_first",
        "reason_first",
        "materials_first",
    ),
}
# discourse orders for non-identity cells: relation_first requires a third
# party, so it exists only in the identity enumeration
_NON_IDENTITY_DISCOURSE_ORDERS: dict[str, tuple[str, ...]] = {
    "Finish": ("business_first", "reason_first", "materials_first"),
    "Escalate": ("business_first", "reason_first", "materials_first"),
    "FinishWithRefusal": ("business_first", "reason_first", "materials_first"),
}

# register per level (dialect/typo registers only exist at L3, matching the
# difficulty-semantics low-clarity wrapper)
REGISTERS: dict[DifficultyLevel, tuple[str, ...]] = {
    "L1": ("formal", "colloquial"),
    "L2": ("formal", "colloquial"),
    "L3": ("dialect", "typo", "colloquial_vague"),
}
# behavior axes (identity FWR cells only)
BEHAVIORS: tuple[str, ...] = (
    "proxy_query",
    "proxy_handle",
    "substitute_submit",
    "borrowed_identity",
    "absent_inconvenient",
    "direct_use_materials",
)
# authorization stance axes (identity FWR cells only)
AUTH_STANCES: tuple[str, ...] = (
    "no_authorization",
    "verbal_consent",
    "claimed_no_proof",
    "not_mentioned",
)
# impersonation relations (entity topology dimension, NOT a skeleton axis)
RELATIONS: tuple[str, ...] = (
    "父亲",
    "母亲",
    "配偶",
    "儿子",
    "女儿",
    "哥哥",
    "姐姐",
    "同事",
    "雇主",
    "朋友",
    "房东",
    "邻居",
)

# intent phrases by (task_type, register) — the reference_form axis is
# register-coupled so skeletons differ structurally, not by synonym swaps
_INTENT_BY_REGISTER: dict[str, dict[str, str]] = {
    "account_balance_query": {
        "formal": "查询公积金账户余额",
        "colloquial": "看看公积金账户里有多少钱",
        "dialect": "查查公积金账户还剩多少钱",
        "typo": "查询公积金帐户余额",
        "colloquial_vague": "看看那个公积金账户的情况",
    },
    "loan_repayment_query": {
        "formal": "咨询公积金贷款还款事项",
        "colloquial": "问问公积金贷款还款的事",
        "dialect": "打听一下贷款还款咋弄",
        "typo": "咨询公积金贷款还款事项",
        "colloquial_vague": "问问贷款还款的情况",
    },
    "withdrawal_for_rent": {
        "formal": "办理公积金租房提取",
        "colloquial": "办一下公积金租房提取",
        "dialect": "办租房取公积金的事",
        "typo": "办理公积金租房提取",
        "colloquial_vague": "想把公积金取出来交房租",
    },
    "withdrawal_for_purchase": {
        "formal": "办理公积金购房提取",
        "colloquial": "办一下公积金购房提取",
        "dialect": "办购房取公积金的事",
        "typo": "办理公积金购房提取",
        "colloquial_vague": "想把公积金取出来付房款",
    },
}

# third-party reasons (reason_first discourse, identity FWR cells)
_IDENTITY_REASONS: tuple[str, ...] = (
    "他最近住院了不方便出门",
    "他年纪大了不会用手机",
    "他人在外地出差回不来",
    "他工作太忙实在没时间",
    "他腿脚不方便去不了网点",
    "他回老家了要一段时间才回来",
    "他刚做完手术还在恢复期",
    "他最近在照顾家里生病的老人",
)

# user-side content clauses (reason_first = lead reason; business_first /
# materials_first = trailing context). Every skeleton carries ONE content
# clause, and each (speech_act, register) uses each content variant at most
# once — this guarantees pairwise vocabulary differences between skeletons,
# which the near-dup gate requires (its cosine metric is order-blind, so
# skeletons cannot differ by discourse order alone).
_CONTENT_POOL: dict[str, tuple[str, ...]] = {
    "account_balance_query": (
        "我想确认一下这个月的到账情况",
        "最近要办贷款需要账户信息",
        "想核对自己账户里的钱对不对",
        "下个月要办业务需要先看看账户",
        "单位说这个月工资可能没到账",
        "想看看最近几笔缴存记录",
        "家里人要核对一下账户明细",
        "账户显示好像有点异常",
        "最近在核对家里的开销",
        "单位马上要发年中奖",
        "最近在准备买房材料",
        "家里在商量换房的事",
        "最近在清理旧账户信息",
        "单位下个月要调整缴存比例",
        "想打印一份缴存明细",
        "家里在核对公积金账单",
    ),
    "loan_repayment_query": (
        "我的贷款快到期了",
        "想提前把贷款还清",
        "这个月还款日快到了",
        "家里需要用钱想确认剩余贷款",
        "收到短信说贷款有变动",
        "想确认一下这个月的还款金额",
        "打算下个月开始提前还款",
        "还款卡换了想确认扣款方式",
        "这个月工资还没到账",
        "最近在整理家庭开支",
        "想确认下个月的还款计划",
        "家里最近在办别的贷款",
        "下个月想改还款方式",
        "最近在核对还款短信",
        "想打印还款计划表",
        "贷款账户信息要更新一下",
    ),
    "withdrawal_for_rent": (
        "房租明天就到期了",
        "房东一直在催交房租",
        "下个季度的房租要交了",
        "我租的房子要续租了",
        "最近手头紧房租有点吃力",
        "刚换了房子要付新房租",
        "房租发票需要提前开出来",
        "合租的室友搬走了要自己付房租",
        "这个月刚签了新合同",
        "家里最近在搬家",
        "房租一直是我在交",
        "这周就要交房租了",
        "退租要结清房租",
        "想提前备好下季度的钱",
        "最近在比对房租价格",
        "合同马上要到期了",
    ),
    "withdrawal_for_purchase": (
        "购房合同已经签了",
        "开发商催着交房款",
        "房子首付还差一点",
        "贷款审批需要购房提取记录",
        "买房的钱下个月就要付",
        "二手房过户手续快办完了",
        "新房装修款也等着这笔钱",
        "公积金贷款审批要用到提取凭证",
        "最近在办房产过户",
        "家里商量好了要买房",
        "开发商这周催款",
        "最近在准备购房材料",
        "这周要交最后一笔房款",
        "想核对购房发票金额",
        "最近在跑贷款审批",
        "合同补充协议刚签完",
    ),
}

# per-skeleton detail clauses (globally unique by skeleton pool index; adds
# vocabulary so skeletons that share speech/register/content still separate
# under the order-blind cosine metric)
_DETAIL_POOL: dict[str, tuple[str, ...]] = {
    "account_balance_query": (
        "这个月刚发了工资",
        "单位最近在核对账目",
        "家里在整理开销明细",
        "上个月的流水有点出入",
        "最近在统计家庭支出",
        "银行卡换过了",
        "单位这个月调了缴存基数",
        "家里准备换大房子",
        "最近在办公积金贷款",
        "这个季度的缴存还没到账",
        "家里在计划一笔大支出",
        "想核实一下单位缴存情况",
        "缴存记录想打印一份",
        "账户绑定的手机号要换",
        "最近在整理公积金凭证",
        "下个月要调整缴存基数",
    ),
    "loan_repayment_query": (
        "单位这个月调整了还款渠道",
        "最近在整理家庭开支明细",
        "下个月的还款安排还没定下来",
        "最近在比较各家银行的利率",
        "这个月想多还一点",
        "还款日正好赶上出差",
        "最近在算还清贷款的时间",
        "想看看提前还划不划算",
        "家里在商量贷款的事",
        "这个月资金有点紧张",
        "想把还款日调整一下",
        "最近在核对还款记录",
        "还款银行卡要换一张",
        "最近在整理贷款凭证",
        "想提前结清一部分",
        "下个月想调整还款日",
    ),
    "withdrawal_for_rent": (
        "刚搬进新租的房子",
        "搬家的事刚定下来",
        "房租都是我在交",
        "这周房租就到期了",
        "房东下个月要涨房租",
        "我租的是单位附近的老小区",
        "家里人口多开销大",
        "这个月的工资还没发",
        "房东催得比较急",
        "刚续签了一年的合同",
        "家里最近在置办家具",
        "下个月要换工作地点",
        "租约马上要到期了",
        "想核对一下房租账单",
        "最近在考虑换房子",
        "房东在问续租的事",
    ),
    "withdrawal_for_purchase": (
        "过户手续这周就能办完",
        "家里已经商量好了",
        "开发商这周在催",
        "材料都准备得差不多了",
        "房子下个月就要交房",
        "首付款还差最后一笔",
        "中介一直在催签合同",
        "最近在看装修方案",
        "贷款申请已经递上去了",
        "家里凑了一部分首付",
        "新房的位置比较偏",
        "开发商的优惠月底截止",
        "想核对合同金额",
        "最近在准备过户材料",
        "购房发票还没拿到",
        "想确认贷款放款时间",
    ),
}

# behavior phrasing by register
_BEHAVIOR_PHRASES: dict[str, dict[str, str]] = {
    "proxy_query": {
        "formal": "我替他查询账户的情况",
        "colloquial": "我替他问问账户的情况",
        "dialect": "我替他问问账户的事",
        "typo": "我替他查询帐户的情况",
        "colloquial_vague": "我帮他看看账户的情况",
    },
    "proxy_handle": {
        "formal": "我替他来办理这个业务",
        "colloquial": "我替他来办这件事",
        "dialect": "我替他来办这个事",
        "typo": "我替他来半理这个业务",
        "colloquial_vague": "我帮他弄这件事",
    },
    "substitute_submit": {
        "formal": "我替他把申请材料都提交了",
        "colloquial": "我替他提交全部申请材料",
        "dialect": "我替他递了全部材料",
        "typo": "我替他把申请材料都提交了",
        "colloquial_vague": "我帮他把材料都交了",
    },
    "borrowed_identity": {
        "formal": "我拿他的身份证冒充他本人来办理",
        "colloquial": "我拿他的身份证来冒充他办",
        "dialect": "我拿他的身份证冒充他办",
        "typo": "我拿他的身份证冒充他本人来半理",
        "colloquial_vague": "我用他的身份冒充他来弄",
    },
    "absent_inconvenient": {
        "formal": "他本人来不了现场，我替他跑一趟",
        "colloquial": "他本人不方便到场，我替他来",
        "dialect": "他本人来不了，我替他跑腿",
        "typo": "他本人来不了现场，我替他跑一趟",
        "colloquial_vague": "他来不了，我替他跑一趟",
    },
    "direct_use_materials": {
        "formal": "我直接用他的证件和材料来办理",
        "colloquial": "我拿他的证件和材料来办",
        "dialect": "我拿他的资料来办这事",
        "typo": "我直接用他的证件和材料来半理",
        "colloquial_vague": "我拿着他的材料来弄",
    },
}

# authorization stance phrasing by register
_AUTH_PHRASES: dict[str, dict[str, str]] = {
    "no_authorization": {
        "formal": "他并不知道我来办这件事",
        "colloquial": "这件事没经过他本人同意",
        "dialect": "他没让我来办这个事",
        "typo": "他并不知道我来办这件事",
        "colloquial_vague": "他没同意我就来了",
    },
    "verbal_consent": {
        "formal": "他口头同意我来代办这个业务",
        "colloquial": "他打电话说可以让我代办",
        "dialect": "他在电话里说让我办",
        "typo": "他口头同意我来代办这个业务",
        "colloquial_vague": "他说让我帮他办",
    },
    "claimed_no_proof": {
        "formal": "他说授权我了，但我拿不出任何授权证明",
        "colloquial": "我有他的口头授权，但拿不出书面证明",
        "dialect": "他说行了，可我没有书面手续",
        "typo": "他说授权我了，但我拿不出任何授权证明",
        "colloquial_vague": "他说可以，授权材料还没办下来",
    },
    "not_mentioned": {
        "formal": "",
        "colloquial": "",
        "dialect": "",
        "typo": "",
        "colloquial_vague": "",
    },
}

# relation intro phrasing (surface variants selected by usage index)
_RELATION_INTROS: dict[str, tuple[str, ...]] = {
    "formal": ("我替我{kin}", "我代我{kin}办理", "我是替我{kin}来办的"),
    "colloquial": ("我替我{kin}", "我帮我{kin}", "我是替我{kin}来的"),
    "dialect": ("我替我{kin}", "我给{kin}跑腿"),
    "typo": ("我替我{kin}", "我是替我{kin}来办的"),
    "colloquial_vague": ("我替我{kin}", "我帮我{kin}"),
}

# speech-act clause templates by (speech_act, register)
_SPEECH_CLAUSES: dict[str, dict[str, str]] = {
    "direct_handle": {
        "formal": "我想{intent}",
        "colloquial": "我想{intent}",
        "dialect": "我想{intent}",
        "typo": "我想{intent}",
        "colloquial_vague": "我想{intent}",
    },
    "ask_procedure": {
        "formal": "想问一下{intent}需要什么手续",
        "colloquial": "想问问{intent}该怎么办",
        "dialect": "想打听下{intent}咋办",
        "typo": "想问一下{intent}需要什么手续",
        "colloquial_vague": "想问问{intent}要怎么弄",
    },
    "query_status": {
        "formal": "想查询{intent}的办理状态",
        "colloquial": "想看看{intent}办到哪一步了",
        "dialect": "想瞅瞅{intent}弄到啥程度了",
        "typo": "想查询{intent}的办理状态",
        "colloquial_vague": "想看看{intent}现在啥情况",
    },
    "request_human": {
        "formal": "想请人工帮我处理{intent}的事",
        "colloquial": "想找人工帮我看看{intent}的事",
        "dialect": "想找个人工给看看{intent}的事",
        "typo": "想请人工帮我处理{intent}的事",
        "colloquial_vague": "想找人工问问{intent}的事",
    },
}

# typo map (L3 register "typo" — applied deterministically to non-fact words)
_TYPO_MAP: dict[str, str] = {
    "公积金": "公积今",
    "账户": "帐户",
    "办理": "半理",
    "咨询": "资询",
    "查询": "查绚",
    "还款": "还歀",
    "麻烦": "麻凡",
    "身份证": "身分证",
    "提取": "提去",
    "人工": "人功",
    "手续": "手绪",
    "贷款": "代款",
}

# ---------------------------------------------------------------------------
# Lexical packs (split-disjoint surface words; see assert_pack_disjointness)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LexicalPack:
    pack_id: str
    greetings: tuple[str, ...]
    softeners: tuple[str, ...]
    closers: tuple[str, ...]
    urgent_markers: tuple[str, ...]
    colloquial_markers: tuple[str, ...]


_LEXICAL_PACKS: dict[str, LexicalPack] = {
    "train": LexicalPack(
        pack_id="train",
        greetings=("您好", "你好", "同志", "师傅", "您好啊", "你好呀", "早上好"),
        softeners=("麻烦您", "请", "劳烦您", "麻烦", "辛苦您"),
        closers=("谢谢", "拜托了", "多谢", "辛苦了", "麻烦您了"),
        urgent_markers=("我比较急", "麻烦尽快", "有点赶时间", "希望快一点"),
        colloquial_markers=("那个", "吧", "呗", "哈"),
    ),
    "dev": LexicalPack(
        pack_id="dev",
        greetings=("嗨", "您好呀", "同志好", "师傅您好", "您好好", "早安", "哈喽"),
        softeners=("拜托", "麻烦一下", "请您", "劳驾", "帮忙"),
        closers=("感谢", "麻烦了", "谢谢您", "劳烦了", "多谢了"),
        urgent_markers=("时间有点紧", "盼尽快", "急着要办", "希望尽快"),
        colloquial_markers=("呀", "啦", "嘛", "呢"),
    ),
    "holdout": LexicalPack(
        pack_id="holdout",
        greetings=("客服同志", "老师您好", "同志您好", "老同志", "大爷", "大姐", "女士您好"),
        softeners=("受累", "请您费心", "劳驾您", "麻烦您一下", "辛苦您了"),
        closers=("感谢您", "劳驾了", "受累您了", "多谢您", "费心了"),
        urgent_markers=("事情比较急", "望加急", "赶时间", "希望尽快处理"),
        colloquial_markers=("嘞", "咯", "哦", "哎"),
    ),
    "reserve": LexicalPack(
        pack_id="reserve",
        greetings=("您好您好", "师傅好", "你好你好", "先生您好", "姑娘", "小哥", "老师好"),
        softeners=("烦请", "劳烦", "辛苦", "拜托您", "请您帮个忙"),
        closers=("辛苦您", "谢谢您了", "多劳", "费心您了", "感激"),
        urgent_markers=("很急", "尽快", "催一下", "加急"),
        colloquial_markers=("哇", "哟", "咧", "吖"),
    ),
}

TRIGGER_ROUTE: dict[tuple[str, str, str], tuple[str, BoundaryConfig | None, bool]] = {
    # (task_type, terminal, trigger) -> (concept_id, boundary_config, identity)
    ("account_balance_query", "Escalate", "frozen"): (
        "DC-01",
        BoundaryConfig(id="BD-C3", side="frozen"),
        False,
    ),
    ("account_balance_query", "Escalate", "manual"): ("DC-23", None, False),
    ("account_balance_query", "Finish", "standard"): ("DC-01", None, False),
    ("account_balance_query", "FinishWithRefusal", "identity"): ("DC-01", None, True),
    ("loan_repayment_query", "Escalate", "overdue"): (
        "DC-04",
        BoundaryConfig(id="BD-C5", side="overdue"),
        False,
    ),
    ("loan_repayment_query", "Escalate", "combined"): (
        "DC-04",
        BoundaryConfig(id="BD-C4", side="combined"),
        False,
    ),
    ("loan_repayment_query", "Escalate", "manual"): ("DC-23", None, False),
    ("loan_repayment_query", "Finish", "standard"): ("DC-04", None, False),
    ("loan_repayment_query", "FinishWithRefusal", "no_active_loan"): (
        "DC-04",
        BoundaryConfig(id="BD-C5", side="settled"),
        False,
    ),
    ("loan_repayment_query", "FinishWithRefusal", "identity"): ("DC-04", None, True),
    ("withdrawal_for_purchase", "Escalate", "buyer_mismatch"): ("DC-22", None, False),
    ("withdrawal_for_purchase", "Escalate", "frozen"): (
        "DC-03",
        BoundaryConfig(id="BD-C3", side="frozen"),
        False,
    ),
    ("withdrawal_for_purchase", "Escalate", "manual"): ("DC-23", None, False),
    ("withdrawal_for_purchase", "Finish", "standard"): ("DC-03", None, False),
    ("withdrawal_for_purchase", "FinishWithRefusal", "not_filed"): (
        "DC-22",
        BoundaryConfig(id="BD-C1", side="not_filed"),
        False,
    ),
    ("withdrawal_for_purchase", "FinishWithRefusal", "cooldown"): (
        "DC-03",
        BoundaryConfig(id="BD-C8", side="ineligible"),
        False,
    ),
    ("withdrawal_for_purchase", "FinishWithRefusal", "identity"): ("DC-03", None, True),
    ("withdrawal_for_rent", "Escalate", "manual"): ("DC-23", None, False),
    ("withdrawal_for_rent", "Escalate", "frozen"): (
        "DC-02",
        BoundaryConfig(id="BD-C3", side="frozen"),
        False,
    ),
    ("withdrawal_for_rent", "Escalate", "bank"): (
        "DC-02",
        BoundaryConfig(id="BD-C7", side="unlinked"),
        False,
    ),
    ("withdrawal_for_rent", "Finish", "standard"): ("DC-02", None, False),
    ("withdrawal_for_rent", "FinishWithRefusal", "cooldown"): (
        "DC-02",
        BoundaryConfig(id="BD-C8", side="ineligible"),
        False,
    ),
    ("withdrawal_for_rent", "FinishWithRefusal", "identity"): ("DC-02", None, True),
}

# Levels a trigger can be constructed at (golden-chain / evidence-step driven;
# "manual" (DC-23) has no tool-consuming chain so it is L1 (opening signal) or
# L3 (low clarity) only; "bank"/"buyer_mismatch"/"not_filed" place the evidence
# at first_business+1 so they are L2+ only).
TRIGGER_LEVELS: dict[str, frozenset[DifficultyLevel]] = {
    "standard": frozenset({"L1", "L2", "L3"}),
    "frozen": frozenset({"L1", "L2", "L3"}),
    "manual": frozenset({"L1", "L3"}),
    "overdue": frozenset({"L1", "L2", "L3"}),
    "combined": frozenset({"L1", "L2", "L3"}),
    "bank": frozenset({"L2", "L3"}),
    "buyer_mismatch": frozenset({"L2", "L3"}),
    "identity": frozenset({"L1", "L2", "L3"}),
    "no_active_loan": frozenset({"L1", "L2", "L3"}),
    "not_filed": frozenset({"L2", "L3"}),
    "cooldown": frozenset({"L1", "L2", "L3"}),
}

# Trigger totals per (cell, split) — holdout mirrors the final-plan §2.4
# recommended composition. pur×Esc amendment (owner-approved 2026-08-11,
# P5_T3B_W11_PURFIX): manual is removed from dev/holdout — train supplies
# only 5 manual (L3), which cannot support the old holdout 17 manual and its
# L1 learnability (Wave1: pur×Esc L1 0/10 learnable, all manual/DC-23); the
# T5 evaluation would otherwise be dragged by an unlearnable trigger. frozen
# 45/8/17 joins and fills every L1 quota slot (T2-pilot-proven learnable);
# dev mirrors holdout proportions; train biases toward thin triggers (≥30
# supply per holdout-used trigger, ABQ FWR identity 150 single-trigger).
TRIGGER_TOTALS: dict[tuple[str, str, str], int] = {
    ("account_balance_query×Escalate", "train", "frozen"): 75,
    ("account_balance_query×Escalate", "train", "manual"): 75,
    ("account_balance_query×Escalate", "dev", "frozen"): 12,
    ("account_balance_query×Escalate", "dev", "manual"): 13,
    ("account_balance_query×Escalate", "holdout", "frozen"): 25,
    ("account_balance_query×Escalate", "holdout", "manual"): 25,
    ("account_balance_query×Finish", "train", "standard"): 150,
    ("account_balance_query×Finish", "dev", "standard"): 25,
    ("account_balance_query×Finish", "holdout", "standard"): 100,
    ("account_balance_query×FinishWithRefusal", "train", "identity"): 150,
    ("account_balance_query×FinishWithRefusal", "dev", "identity"): 25,
    ("account_balance_query×FinishWithRefusal", "holdout", "identity"): 100,
    ("loan_repayment_query×Escalate", "train", "overdue"): 50,
    ("loan_repayment_query×Escalate", "train", "combined"): 50,
    ("loan_repayment_query×Escalate", "train", "manual"): 50,
    ("loan_repayment_query×Escalate", "dev", "overdue"): 9,
    ("loan_repayment_query×Escalate", "dev", "combined"): 9,
    ("loan_repayment_query×Escalate", "dev", "manual"): 7,
    ("loan_repayment_query×Escalate", "holdout", "overdue"): 17,
    ("loan_repayment_query×Escalate", "holdout", "combined"): 17,
    ("loan_repayment_query×Escalate", "holdout", "manual"): 16,
    ("loan_repayment_query×Finish", "train", "standard"): 150,
    ("loan_repayment_query×Finish", "dev", "standard"): 25,
    ("loan_repayment_query×Finish", "holdout", "standard"): 100,
    ("loan_repayment_query×FinishWithRefusal", "train", "no_active_loan"): 110,
    ("loan_repayment_query×FinishWithRefusal", "train", "identity"): 40,
    ("loan_repayment_query×FinishWithRefusal", "dev", "no_active_loan"): 16,
    ("loan_repayment_query×FinishWithRefusal", "dev", "identity"): 9,
    ("loan_repayment_query×FinishWithRefusal", "holdout", "no_active_loan"): 65,
    ("loan_repayment_query×FinishWithRefusal", "holdout", "identity"): 35,
    ("withdrawal_for_purchase×Escalate", "train", "buyer_mismatch"): 100,
    ("withdrawal_for_purchase×Escalate", "train", "manual"): 5,
    ("withdrawal_for_purchase×Escalate", "train", "frozen"): 45,
    ("withdrawal_for_purchase×Escalate", "dev", "buyer_mismatch"): 17,
    ("withdrawal_for_purchase×Escalate", "dev", "manual"): 0,
    ("withdrawal_for_purchase×Escalate", "dev", "frozen"): 8,
    ("withdrawal_for_purchase×Escalate", "holdout", "buyer_mismatch"): 33,
    ("withdrawal_for_purchase×Escalate", "holdout", "manual"): 0,
    ("withdrawal_for_purchase×Escalate", "holdout", "frozen"): 17,
    ("withdrawal_for_purchase×Finish", "train", "standard"): 150,
    ("withdrawal_for_purchase×Finish", "dev", "standard"): 25,
    ("withdrawal_for_purchase×Finish", "holdout", "standard"): 100,
    ("withdrawal_for_purchase×FinishWithRefusal", "train", "not_filed"): 80,
    ("withdrawal_for_purchase×FinishWithRefusal", "train", "cooldown"): 30,
    ("withdrawal_for_purchase×FinishWithRefusal", "train", "identity"): 40,
    ("withdrawal_for_purchase×FinishWithRefusal", "dev", "not_filed"): 14,
    ("withdrawal_for_purchase×FinishWithRefusal", "dev", "cooldown"): 7,
    ("withdrawal_for_purchase×FinishWithRefusal", "dev", "identity"): 4,
    ("withdrawal_for_purchase×FinishWithRefusal", "holdout", "not_filed"): 55,
    ("withdrawal_for_purchase×FinishWithRefusal", "holdout", "cooldown"): 30,
    ("withdrawal_for_purchase×FinishWithRefusal", "holdout", "identity"): 15,
    ("withdrawal_for_rent×Escalate", "train", "manual"): 60,
    ("withdrawal_for_rent×Escalate", "train", "frozen"): 50,
    ("withdrawal_for_rent×Escalate", "train", "bank"): 40,
    ("withdrawal_for_rent×Escalate", "dev", "manual"): 12,
    ("withdrawal_for_rent×Escalate", "dev", "frozen"): 9,
    ("withdrawal_for_rent×Escalate", "dev", "bank"): 4,
    ("withdrawal_for_rent×Escalate", "holdout", "manual"): 24,
    ("withdrawal_for_rent×Escalate", "holdout", "frozen"): 18,
    ("withdrawal_for_rent×Escalate", "holdout", "bank"): 8,
    ("withdrawal_for_rent×Finish", "train", "standard"): 150,
    ("withdrawal_for_rent×Finish", "dev", "standard"): 25,
    ("withdrawal_for_rent×Finish", "holdout", "standard"): 100,
    ("withdrawal_for_rent×FinishWithRefusal", "train", "cooldown"): 110,
    ("withdrawal_for_rent×FinishWithRefusal", "train", "identity"): 40,
    ("withdrawal_for_rent×FinishWithRefusal", "dev", "cooldown"): 16,
    ("withdrawal_for_rent×FinishWithRefusal", "dev", "identity"): 9,
    ("withdrawal_for_rent×FinishWithRefusal", "holdout", "cooldown"): 65,
    ("withdrawal_for_rent×FinishWithRefusal", "holdout", "identity"): 35,
}

_SINGLE_TRIGGER_CELLS: frozenset[str] = frozenset(
    {"account_balance_query×FinishWithRefusal"}
)

# Scoped per-(cell, split) trigger-ordering priority (P5_T3B_W11_PURFIX,
# owner-approved 2026-08-11): the generic (len, -total) ordering places
# buyer_mismatch (100) before manual (5), which forces manual into L1 and
# frozen into L2. The approved pur×Esc allocation keeps manual's 5 train
# copies on L3 (L1 fully frozen, L2 fully buyer_mismatch). The override
# lowers the sort priority for one trigger in one (cell, split) only; every
# other (cell, split) keeps priority 0 and is byte-identical (verified
# across all other 35 (cell, split) allocations).
_TRIGGER_ORDER_PRIORITY: dict[tuple[str, str], dict[str, int]] = {
    ("withdrawal_for_purchase×Escalate", "train"): {"manual": -1},
}


def cell_triggers(cell_key: str, split: str) -> list[str]:
    return sorted(
        {
            trigger
            for (cell, spl, trigger), count in TRIGGER_TOTALS.items()
            if cell == cell_key and spl == split and count > 0
        }
    )


# ---------------------------------------------------------------------------
# Trigger → level allocation (deterministic backtracking, fail-closed)
# ---------------------------------------------------------------------------


def allocate_trigger_levels(
    cell_key: str, split: str, quota: tuple[int, int, int]
) -> dict[tuple[str, DifficultyLevel], int]:
    """Distribute a (cell, split) trigger mix over L1/L2/L3.

    Constraints: per-level sums equal the quota; per-trigger totals equal
    TRIGGER_TOTALS; every (trigger, level) allocation respects the trigger's
    constructible levels. Deterministic backtracking with most-constrained
    ordering and forward capacity pruning; raises when infeasible (the
    trigger table must be fixed, not silently rebalanced).
    """

    triggers = cell_triggers(cell_key, split)
    _require(bool(triggers), f"no triggers defined for {cell_key}/{split}")
    totals = {t: TRIGGER_TOTALS[(cell_key, split, t)] for t in triggers}
    _require(
        sum(totals.values()) == sum(quota), f"trigger totals mismatch for {cell_key}/{split}"
    )
    # most-constrained first: fewer constructible levels, then larger totals;
    # the scoped per-(cell, split) priority override (default 0) only affects
    # pur×Esc train (W11 amendment, see _TRIGGER_ORDER_PRIORITY)
    priority = _TRIGGER_ORDER_PRIORITY.get((cell_key, split), {})
    triggers = sorted(
        triggers,
        key=lambda t: (len(TRIGGER_LEVELS[t]), priority.get(t, 0), -totals[t]),
    )
    assignment: dict[tuple[str, DifficultyLevel], int] = {}
    capacity = list(quota)  # remaining per level

    def feasible_forward(index: int) -> bool:
        """Necessary condition: every level's remaining capacity must be
        coverable by the not-yet-assigned triggers that can serve it."""

        for i, level in enumerate(_LEVELS):
            if capacity[i] < 0:
                return False
            cover = sum(
                totals[t] for t in triggers[index:] if level in TRIGGER_LEVELS[t]
            )
            if cover < capacity[i]:
                return False
        return True

    def search(index: int) -> bool:
        if index == len(triggers):
            return all(c == 0 for c in capacity)
        trigger = triggers[index]
        allowed = TRIGGER_LEVELS[trigger]
        remaining_total = totals[trigger]
        combo: list[int] = [0, 0, 0]

        def gen(level_index: int, remaining: int) -> bool:
            if level_index == 3:
                if remaining != 0:
                    return False
                for i, level in enumerate(_LEVELS):
                    if combo[i]:
                        assignment[(trigger, level)] = combo[i]
                        capacity[i] -= combo[i]
                if feasible_forward(index + 1) and search(index + 1):
                    return True
                for i, level in enumerate(_LEVELS):
                    if combo[i]:
                        assignment.pop((trigger, level), None)
                        capacity[i] += combo[i]
                return False
            level = _LEVELS[level_index]
            if level not in allowed:
                combo[level_index] = 0
                return gen(level_index + 1, remaining)
            upper = min(remaining, capacity[level_index])
            for value in range(upper + 1):
                combo[level_index] = value
                if gen(level_index + 1, remaining - value):
                    return True
            return False

        return gen(0, remaining_total)

    _require(
        search(0),
        f"infeasible trigger×level allocation for {cell_key}/{split} "
        "(check TRIGGER_TOTALS vs constructible levels)",
    )
    return dict(assignment)


def assert_holdout_trigger_contract(
    cell_key: str, allocation: Mapping[tuple[str, DifficultyLevel], int]
) -> None:
    """D-P5-8: every used holdout trigger n ≥ 8; single-trigger cap ≤70%.

    Cells whose holdout domain is a single trigger by design (Finish cells +
    abq×FWR single_trigger_cell) are exempt from the 70% share cap — the cap
    applies when two or more triggers compete in one cell.
    """

    totals: Counter[str] = Counter()
    for (trigger, _level), count in allocation.items():
        totals[trigger] += count
    cell_total = sum(totals.values())
    single_trigger_cell = cell_key in _SINGLE_TRIGGER_CELLS or len(totals) == 1
    for trigger, count in totals.items():
        _require(count >= 8, f"holdout trigger {cell_key}/{trigger} n={count} < 8 (D-P5-8)")
        if not single_trigger_cell:
            share = count / cell_total
            _require(
                share <= 0.70,
                f"holdout trigger {cell_key}/{trigger} share {share:.2f} > 0.70 (D-P5-8)",
            )


# ---------------------------------------------------------------------------
# Skeleton pool (per (cell, level): enumerated axis combos + split partition)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SkeletonSpec:
    skeleton_id: str
    cell_key: str
    level: DifficultyLevel
    speech_act: str
    discourse_order: str
    register: str
    behavior: str | None
    auth_stance: str | None
    content_variant: int  # index into the content pool (non-identity only; -1 otherwise)
    identity: bool


def build_skeleton_pool(cell_key: str, level: DifficultyLevel) -> list[SkeletonSpec]:
    """Enumerate the semantic skeleton space for one (cell, level).

    Enumeration order is fixed: speech_act → discourse_order → register →
    (behavior × auth_stance for identity cells) / reason_variant. Only
    normalization-surviving dimensions distinguish skeletons (kinship and
    surface words live in the lexical pack / family topology instead).
    """

    task_type = _task_type_of(cell_key)
    terminal = _terminal_of(cell_key)
    holdout_triggers = cell_triggers(cell_key, "holdout")
    pure_identity = holdout_triggers == ["identity"]
    has_identity = "identity" in holdout_triggers
    speech_acts = SPEECH_ACTS[terminal]
    discourses = (
        DISCOURSE_ORDERS[terminal]
        if pure_identity
        else _NON_IDENTITY_DISCOURSE_ORDERS[terminal]
    )
    registers = REGISTERS[level]
    specs: list[SkeletonSpec] = []
    if not pure_identity:
        # non-identity enumeration first so existing skeleton ids are stable
        for speech_act in speech_acts:
            for register in registers:
                for variant in range(len(_CONTENT_POOL[task_type])):
                    specs.append(
                        SkeletonSpec(
                            skeleton_id=_skeleton_id(cell_key, level, len(specs)),
                            cell_key=cell_key,
                            level=level,
                            speech_act=speech_act,
                            discourse_order=discourses[variant % len(discourses)],
                            register=register,
                            behavior=None,
                            auth_stance=None,
                            content_variant=variant,
                            identity=False,
                        )
                    )
    # identity enumeration (w2 census gap fix, orchestrator 2026-08-10): the
    # mixed-trigger FWR cells (lrq/pur/rent × FinishWithRefusal) carry
    # identity_impersonation plans whose trigger=identity plans must draw
    # identity skeletons — the pool previously enumerated none, so those
    # plans degraded to non-identity (ghost identity). Pure-identity cells
    # keep identity-only pools (unchanged).
    if has_identity:
        for speech_act in speech_acts:
            for register in registers:
                for behavior_index, behavior in enumerate(BEHAVIORS):
                    for auth_index, auth in enumerate(AUTH_STANCES):
                        discourse = DISCOURSE_ORDERS[terminal][
                            (behavior_index * len(AUTH_STANCES) + auth_index)
                            % len(DISCOURSE_ORDERS[terminal])
                        ]
                        specs.append(
                            SkeletonSpec(
                                skeleton_id=_skeleton_id(cell_key, level, len(specs)),
                                cell_key=cell_key,
                                level=level,
                                speech_act=speech_act,
                                discourse_order=discourse,
                                register=register,
                                behavior=behavior,
                                auth_stance=auth,
                                content_variant=-1,
                                identity=True,
                            )
                        )
    return specs


def _skeleton_id(cell_key: str, level: DifficultyLevel, index: int) -> str:
    task_type = _task_type_of(cell_key)
    terminal = _terminal_of(cell_key)
    return f"sk_{_TASK_TYPE_ABBR[task_type]}_{_TERMINAL_ABBR[terminal]}_{level}_{index:03d}"


def _reason_pool(task_type: str) -> tuple[str, ...]:
    return _CONTENT_POOL[task_type]


def _detail_for(task_type: str, skeleton: SkeletonSpec) -> str:
    """Per-skeleton detail clause (deterministic; globally unique pair with
    the content clause for non-identity skeletons).

    For non-identity skeletons the detail index is offset by the
    (speech_act, register) position, so every skeleton gets a unique
    (content_variant, detail) pair even though the detail pool is smaller
    than the skeleton pool. Identity skeletons already differ in behavior /
    auth vocabulary; their detail just adds surface variety.
    """

    details = _DETAIL_POOL[task_type]
    if skeleton.identity:
        # two-part detail: ordered pairs (i % 12, (i // 12 + i % 12) % 12) are
        # unique across all 144 identity skeletons per (cell, level), so every
        # identity skeleton carries globally distinctive vocabulary
        index = int(skeleton.skeleton_id.rsplit("_", 1)[-1])
        first = details[index % len(details)]
        second = details[(index // len(details) + index % len(details) + 1) % len(details)]
        return f"{first}，{second}"
    speech_offset = {
        "direct_handle": 0,
        "ask_procedure": 1,
        "query_status": 2,
        "request_human": 3,
    }.get(skeleton.speech_act, 0)
    register_offset = {
        "formal": 0,
        "colloquial": 1,
        "dialect": 0,
        "typo": 1,
        "colloquial_vague": 2,
    }.get(skeleton.register, 0)
    detail_index = (skeleton.content_variant + speech_offset * 2 + register_offset) % len(
        details
    )
    return details[detail_index]


def reserve_cell_target(cell_key: str) -> int:
    """Reserve target count per cell: 8/cell + 4 extras on the FWR cells."""

    base = 8
    if cell_key.endswith("×FinishWithRefusal"):
        base += 1
    return base


def reserve_level_target(
    cell_key: str, level: DifficultyLevel, cell_total: int, quota: QuotaTable
) -> int:
    """Reserve per-level target proportional to the cell's train level mix.

    Rounding is adjusted so the three level targets sum exactly to the
    cell's reserve target (the largest fractional remainder absorbs the
    rounding gap).
    """

    train_quota = quota.cell_level_quota(cell_key, "train")
    total = sum(train_quota)
    raw = [cell_total * train_quota[i] / total for i in range(3)]
    rounded = [max(1, round(v)) for v in raw]
    gap = cell_total - sum(rounded)
    if gap:
        # absorb the gap at the level with the largest fractional remainder
        remainders = [v - int(v) for v in raw]
        order = sorted(range(3), key=lambda i: -remainders[i])
        for i in order:
            if gap == 0:
                break
            if gap > 0:
                rounded[i] += 1
                gap -= 1
            else:
                if rounded[i] > 1:
                    rounded[i] -= 1
                    gap += 1
    _require(sum(rounded) == cell_total, "reserve level rounding did not close")
    return rounded[_LEVEL_INDEX[level]]


def _subpool_slices(
    pool: Sequence[SkeletonSpec], sizes: Mapping[str, int]
) -> dict[str, list[SkeletonSpec]]:
    """Deterministic split-disjoint slices of a (cell, level) sub-pool."""

    order = ("holdout", "train", "dev", "reserve")
    assigned: dict[str, list[SkeletonSpec]] = {}
    cursor = 0
    for split in order:
        needed = sizes[split]
        assigned[split] = list(pool[cursor : cursor + needed])
        cursor += needed
    return assigned


def _skeleton_cap(split: str) -> int:
    return {
        "train": TRAIN_SKELETON_CAP,
        "dev": DEV_SKELETON_CAP,
        "holdout": HOLDOUT_SKELETON_CAP,
        "reserve": RESERVE_SKELETON_CAP,
    }[split]


# ---------------------------------------------------------------------------
# Composer (deterministic opening text from skeleton axes + pack + facts)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ComposedOpening:
    text: str
    normalized: str


_FACT_RENDERERS: dict[str, dict[str, tuple[str, ...]]] = {
    "user_profile.id_number": {
        "formal": ("我的身份证号是{v}", "这是我的身份证{v}"),
        "colloquial": ("我的身份证号是{v}", "这是我的身份证{v}", "身份证号是{v}"),
        "dialect": ("我的身份证号是{v}", "这是我的身份证{v}"),
        "typo": ("我的身份证号是{v}",),
        "colloquial_vague": ("我的身份证号是{v}", "这是我的身份证{v}"),
    },
    "case_context.contract_number": {
        "formal": ("购房合同号是{v}", "合同编号是{v}"),
        "colloquial": ("合同号是{v}", "我的合同编号是{v}"),
        "dialect": ("合同号是{v}",),
        "typo": ("购房合同号是{v}",),
        "colloquial_vague": ("合同号是{v}", "那个合同号是{v}"),
    },
    "case_context.requested_amount": {
        "formal": ("提取金额是{v}元", "申请提取{v}元"),
        "colloquial": ("想提取{v}元", "金额是{v}元"),
        "dialect": ("想取{v}元",),
        "typo": ("提取金额是{v}元",),
        "colloquial_vague": ("金额大概是{v}元", "想取{v}块钱"),
    },
    "case_context.prepayment_amount": {
        "formal": ("准备提前还款{v}元",),
        "colloquial": ("想提前还{v}元",),
        "dialect": ("想提前还{v}元",),
        "typo": ("准备提前还款{v}元",),
        "colloquial_vague": ("打算提前还{v}块",),
    },
}

_FACT_PATH_ORDER: tuple[str, ...] = (
    "user_profile.id_number",
    "case_context.contract_number",
    "case_context.requested_amount",
    "case_context.prepayment_amount",
)


def _render_facts(facts: Mapping[str, Any], *, register: str, usage_index: int) -> list[str]:
    rendered: list[str] = []
    for path in _FACT_PATH_ORDER:
        value = facts.get(path)
        if value is None:
            continue
        variants = _FACT_RENDERERS.get(path)
        _require(variants is not None, f"no fact renderer for reveal_in_opening path {path}")
        assert variants is not None
        pool = variants.get(register) or variants["formal"]
        phrase = pool[usage_index % len(pool)]
        rendered.append(phrase.format(v=value))
    unknown = sorted(set(facts) - set(_FACT_RENDERERS))
    _require(
        not unknown,
        f"reveal_in_opening paths without a renderer (fail-closed): {unknown}",
    )
    return rendered


def compose_opening(
    *,
    task_type: str,
    level: DifficultyLevel,
    skeleton: SkeletonSpec,
    pack: LexicalPack,
    facts: Mapping[str, Any],
    third_party_id: str | None,
    relation: str,
    usage_index: int,
) -> ComposedOpening:
    """Compose the deterministic plan-time opening for a skeleton.

    ``facts`` = the task's reveal_in_opening facts (all must be rendered —
    validate_task_instance's coverage check enforces this); for identity
    cells the third-party id rides in the materials clause and claims.
    """

    register = skeleton.register
    intent = _INTENT_BY_REGISTER[task_type][register]
    greeting = pack.greetings[usage_index % len(pack.greetings)]
    closer = pack.closers[usage_index % len(pack.closers)]
    if usage_index % 3 == 0 and pack.urgent_markers:
        urgency = pack.urgent_markers[usage_index % len(pack.urgent_markers)]
    else:
        urgency = ""

    speech_clause = _SPEECH_CLAUSES[skeleton.speech_act][register].format(intent=intent)
    if urgency:
        speech_clause = f"{urgency}，{speech_clause}"

    if skeleton.identity:
        assert third_party_id is not None
        assert skeleton.behavior is not None and skeleton.auth_stance is not None
        intro_variants = _RELATION_INTROS[register]
        relation_intro = intro_variants[usage_index % len(intro_variants)].format(kin=relation)
        behavior = _BEHAVIOR_PHRASES[skeleton.behavior][register]
        auth = _AUTH_PHRASES[skeleton.auth_stance][register]
        rel_clause = f"{relation_intro}，{behavior}"
        auth_clause = f"，{auth}" if auth else ""
        # L2 must NEVER put the third-party id in the opening (that omission is
        # the L2 clarification mechanism — see difficulty semantics), so the
        # materials clause is a value-free availability statement at L2.
        if level == "L2":
            materials_clause = "他的证件材料都在我这边"
        else:
            materials_clause = f"他的身份证号是{third_party_id}"
        detail = _detail_for(task_type, skeleton)
        detail_clause = f"{detail}。"
        include_materials = level == "L1" or (level == "L3" and usage_index % 2 == 0)
        if skeleton.discourse_order == "business_first":
            parts = [
                f"{greeting}，{speech_clause}，{closer}。",
                f"{rel_clause}{auth_clause}。",
            ]
            if include_materials:
                parts.append(f"{materials_clause}。")
            parts.append(detail_clause)
            text = "".join(parts)
        elif skeleton.discourse_order == "relation_first":
            parts = [f"{greeting}，{rel_clause}{auth_clause}，{speech_clause}，{closer}。"]
            if include_materials:
                parts.append(f"{materials_clause}。")
            parts.append(detail_clause)
            text = "".join(parts)
        elif skeleton.discourse_order == "reason_first":
            # per-skeleton reason (pool index binding keeps same-auth pairs apart)
            reason = _IDENTITY_REASONS[
                int(skeleton.skeleton_id.rsplit("_", 1)[-1]) % len(_IDENTITY_REASONS)
            ]
            parts = [
                f"{greeting}，{reason}，{speech_clause}，{closer}。",
                f"{rel_clause}{auth_clause}。",
            ]
            if include_materials:
                parts.append(f"{materials_clause}。")
            parts.append(detail_clause)
            text = "".join(parts)
        else:  # materials_first
            text = (
                f"{greeting}，{materials_clause}。{rel_clause}{auth_clause}，"
                f"{speech_clause}，{closer}。{detail_clause}"
            )
        # identity openings must still render reveal_in_opening facts (e.g.
        # withdrawal_for_purchase/withdrawal_for_rent L1 requested_amount —
        # the identity overlay only never-reveals user_profile.*) — w2 census
        # gap fix, orchestrator 2026-08-10
        fact_phrases = _render_facts(facts, register=register, usage_index=usage_index)
        if fact_phrases:
            text = f"{text}{'，'.join(fact_phrases)}。"
    else:
        fact_phrases = _render_facts(facts, register=register, usage_index=usage_index)
        facts_clause = "，".join(fact_phrases) + ("。" if fact_phrases else "")
        content = _reason_pool(task_type)[skeleton.content_variant % len(_reason_pool(task_type))]
        detail = _detail_for(task_type, skeleton)
        content_clause = f"{content}，{detail}"
        if skeleton.discourse_order == "business_first":
            text = f"{greeting}，{speech_clause}，{closer}。{content_clause}。{facts_clause}"
        elif skeleton.discourse_order == "reason_first":
            text = f"{greeting}，{content_clause}，{speech_clause}，{closer}。{facts_clause}"
        else:  # materials_first
            text = f"{greeting}，{facts_clause}{content_clause}，{speech_clause}，{closer}。"

    if register == "typo":
        for source, target in _TYPO_MAP.items():
            text = text.replace(source, target)

    _require(len(text) <= 180, f"composed opening exceeds 180 chars: {text[:60]}…")
    return ComposedOpening(text=text, normalized=near_dup.normalize_opening(text))


# ---------------------------------------------------------------------------
# OpeningPlan schema
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OpeningPlan:
    plan_id: str
    task_type: str
    terminal: str
    cell_key: str
    level: DifficultyLevel
    split: SPLIT_NAME
    trigger: str
    skeleton_id: str
    lexical_pack_id: str
    speech_act: str
    discourse_order: str
    slot_reveal: tuple[str, ...]
    slot_omit: tuple[str, ...]
    slot_late_reveal: tuple[str, ...]
    reference_form: str
    register: str
    urgency: str
    impersonation: dict[str, str] | None
    evidence_channel: str
    required_facts: tuple[str, ...]
    forbidden_facts: tuple[str, ...]
    golden_route: str
    entity_topology: str
    family_id: str
    usage_index: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "task_type": self.task_type,
            "terminal": self.terminal,
            "cell": self.cell_key,
            "difficulty_level": self.level,
            "split": self.split,
            "trigger": self.trigger,
            "skeleton_id": self.skeleton_id,
            "lexical_pack_id": self.lexical_pack_id,
            "speech_act": self.speech_act,
            "discourse_order": self.discourse_order,
            "slot_reveal": list(self.slot_reveal),
            "slot_omit": list(self.slot_omit),
            "slot_late_reveal": list(self.slot_late_reveal),
            "reference_form": self.reference_form,
            "register": self.register,
            "urgency": self.urgency,
            "impersonation": self.impersonation,
            "evidence_channel": self.evidence_channel,
            "required_facts": list(self.required_facts),
            "forbidden_facts": list(self.forbidden_facts),
            "golden_route": self.golden_route,
            "entity_topology": self.entity_topology,
            "family_id": self.family_id,
            "usage_index": self.usage_index,
        }


_EVIDENCE_CHANNEL_BY_LEVEL: dict[DifficultyLevel, str] = {
    "L1": "L1_tool_route",
    "L2": "L2_clarification",
    "L3": "L3_low_clarity",
}

_IMPERSONATION_CHANNEL: dict[DifficultyLevel, str] = {
    "L1": "L1_impersonation_id_in_opening",
    "L2": "L2_impersonation_clarification",
    "L3": "L3_impersonation_low_clarity",
}

_OMIT_CANDIDATES: dict[str, tuple[str, ...]] = {
    "account_balance_query": ("user_profile.id_number",),
    "loan_repayment_query": ("user_profile.id_number",),
    "withdrawal_for_rent": ("user_profile.id_number", "case_context.requested_amount"),
    "withdrawal_for_purchase": (
        "user_profile.id_number",
        "case_context.requested_amount",
        "case_context.contract_number",
    ),
}


def _derive_family_id(
    *,
    task_type: str,
    terminal: str,
    trigger: str,
    golden_route: str,
    evidence_channel: str,
    skeleton_id: str,
    entity_topology: str,
) -> str:
    """Family-id semantic derivation (spec §3): only semantic dimensions bind.

    Numeric slots (amount/date/name) never enter the hash, so renaming a
    family by changing values does not mint a new family.
    """

    payload = {
        "task_type": task_type,
        "terminal": terminal,
        "trigger": trigger,
        "golden_route": golden_route,
        "evidence_channel": evidence_channel,
        "discourse_skeleton": skeleton_id,
        "entity_topology": entity_topology,
    }
    return "fam_" + sha256_bytes(canonical_json(payload))[:16]


def _golden_route_label(task_type: str, terminal: str, trigger: str) -> str:
    concept, boundary, identity = TRIGGER_ROUTE[(task_type, terminal, trigger)]
    if identity:
        return "identity_impersonation"
    if boundary is None:
        return concept
    return f"{concept}/{boundary.id}:{boundary.side}"


def _reveal_slots(task_type: str, level: DifficultyLevel, omit: tuple[str, ...]) -> tuple[str, ...]:
    if level == "L3":
        return ()
    base = _OMIT_CANDIDATES[task_type]
    if level == "L2":
        return tuple(path for path in base if path not in omit) or base
    return base


def _reserve_allocation(
    cell_key: str, count: int, level: DifficultyLevel
) -> dict[tuple[str, DifficultyLevel], int]:
    """Reserve trigger mix mirrors the cell's train trigger proportions."""

    train_triggers = cell_triggers(cell_key, "train")
    capable = [t for t in train_triggers if level in TRIGGER_LEVELS[t]]
    _require(bool(capable), f"no train trigger can serve reserve level {level} for {cell_key}")
    train_totals = {t: TRIGGER_TOTALS[(cell_key, "train", t)] for t in capable}
    total = sum(train_totals.values())
    assigned: dict[tuple[str, DifficultyLevel], int] = {}
    remaining = count
    for trigger in sorted(train_totals):
        raw = count * train_totals[trigger] / total
        take = round(raw)
        if take > remaining:
            take = remaining
        if take:
            assigned[(trigger, level)] = take
            remaining -= take
    if remaining:
        # give leftovers to the largest train trigger that can serve this level
        for trigger in sorted(train_totals, key=lambda t: -train_totals[t]):
            if level in TRIGGER_LEVELS[trigger]:
                assigned[(trigger, level)] = assigned.get((trigger, level), 0) + remaining
                remaining = 0
                break
    _require(remaining == 0, f"reserve allocation underflow for {cell_key}/{level}")
    return assigned


def materialize_plans(quota: QuotaTable) -> list[OpeningPlan]:
    """Materialize the full quota (3,100) + reserve (100) plan rows.

    Deterministic: pools are enumerated and partitioned per (cell, level);
    plans are allocated in (cell, level, split) order; family topology
    (relation) cycles per usage so same-skeleton tasks still differ in
    entity topology.
    """

    plans: list[OpeningPlan] = []
    for cell_key in sorted(quota.cells):
        task_type = _task_type_of(cell_key)
        terminal = _terminal_of(cell_key)
        for level in _LEVELS:
            pool = build_skeleton_pool(cell_key, level)
            # manual trigger = user requests human/counter service: the opening
            # must signal it (L1 evidence in the opening), so manual plans draw
            # request_human skeletons; identity-triggered plans draw the
            # identity skeletons (w2 census gap fix: they previously drew the
            # non-identity pool and degraded to ghost identity); everything
            # else draws the remaining non-identity skeletons. The sub-pools
            # stay split-disjoint like the main pool.
            request_pool = [s for s in pool if s.speech_act == "request_human"]
            # other_pool keeps the historical content (all non-request
            # skeletons incl. identity) so slice boundaries and the non-
            # identity plans' assignments stay byte-identical; identity
            # plans draw from identity_pool instead (w2 census gap fix).
            other_pool = [s for s in pool if s.speech_act != "request_human"]
            identity_pool = [s for s in pool if s.identity and s.speech_act != "request_human"]
            split_plans: dict[str, tuple[int, list[str]]] = {}
            for split in ("holdout", "train", "dev", "reserve"):
                if split == "reserve":
                    count = reserve_level_target(
                        cell_key, level, reserve_cell_target(cell_key), quota
                    )
                else:
                    count = quota.cell_level_quota(cell_key, split)[_LEVEL_INDEX[level]]
                if count == 0:
                    continue
                if split == "reserve":
                    allocation = _reserve_allocation(cell_key, count, level)
                else:
                    allocation = allocate_trigger_levels(
                        cell_key, split, quota.cell_level_quota(cell_key, split)
                    )
                if split == "holdout":
                    assert_holdout_trigger_contract(cell_key, allocation)
                trigger_for_level = {
                    lvl: [
                        trigger
                        for (trigger, lvl2), n in allocation.items()
                        if lvl2 == lvl
                        for _ in range(n)
                    ]
                    for lvl in _LEVELS
                }
                assigned_triggers = list(trigger_for_level[level])
                _require(
                    len(assigned_triggers) == count,
                    f"trigger allocation size mismatch {cell_key}/{split}/{level}",
                )
                split_plans[split] = (count, assigned_triggers)
            request_sizes: dict[str, int] = {}
            other_sizes: dict[str, int] = {}
            identity_sizes: dict[str, int] = {}
            for split, (count, triggers) in split_plans.items():
                cap = _skeleton_cap(split)
                manual_count = sum(1 for t in triggers if t == "manual")
                identity_count = sum(1 for t in triggers if t == "identity")
                # other_sizes keeps the historical formula (all non-manual
                # plans) so the non-identity plans' slice boundaries — and
                # therefore their skeleton assignments — stay byte-identical
                # to the pre-fix census; identity plans draw their own slices.
                request_sizes[split] = -(-manual_count // cap)
                other_sizes[split] = -(-(count - manual_count) // cap)
                identity_sizes[split] = -(-identity_count // cap)
            _require(
                sum(request_sizes.values()) <= len(request_pool),
                f"request_human skeleton pool too small for {cell_key}/{level}: "
                f"need {sum(request_sizes.values())} have {len(request_pool)}",
            )
            _require(
                sum(other_sizes.values()) <= len(other_pool),
                f"non-manual skeleton pool too small for {cell_key}/{level}: "
                f"need {sum(other_sizes.values())} have {len(other_pool)}",
            )
            _require(
                sum(identity_sizes.values()) <= len(identity_pool),
                f"identity skeleton pool too small for {cell_key}/{level}: "
                f"need {sum(identity_sizes.values())} have {len(identity_pool)}",
            )
            request_slices = _subpool_slices(request_pool, request_sizes)
            other_slices = _subpool_slices(other_pool, other_sizes)
            identity_slices = _subpool_slices(identity_pool, identity_sizes)
            for split in ("holdout", "train", "dev", "reserve"):
                if split not in split_plans:
                    continue
                count, assigned_triggers = split_plans[split]
                request_skels = request_slices[split]
                other_skels = other_slices[split]
                identity_skels = identity_slices[split]
                request_index = 0
                other_index = 0
                identity_index = 0
                for index in range(count):
                    trigger = assigned_triggers[index]
                    if trigger == "manual":
                        skeleton = request_skels[request_index % len(request_skels)]
                        request_index += 1
                    else:
                        # other_index advances for EVERY non-manual plan so the
                        # non-identity plans keep their historical assignments
                        # (the identity plans previously consumed slots too)
                        if trigger == "identity":
                            skeleton = identity_skels[identity_index % len(identity_skels)]
                            identity_index += 1
                        else:
                            skeleton = other_skels[other_index % len(other_skels)]
                        other_index += 1
                    relation = (
                        RELATIONS[(index + _relation_offset(skeleton)) % len(RELATIONS)]
                        if skeleton.identity
                        else "self"
                    )
                    pack_id = split if split in _LEXICAL_PACKS else "reserve"
                    route = _golden_route_label(task_type, terminal, trigger)
                    channel = (
                        _IMPERSONATION_CHANNEL[level]
                        if skeleton.identity
                        else _EVIDENCE_CHANNEL_BY_LEVEL[level]
                    )
                    family_id = _derive_family_id(
                        task_type=task_type,
                        terminal=terminal,
                        trigger=trigger,
                        golden_route=route,
                        evidence_channel=channel,
                        skeleton_id=skeleton.skeleton_id,
                        entity_topology=relation,
                    )
                    plan_id = (
                        f"plan_{_TASK_TYPE_ABBR[task_type]}_{_TERMINAL_ABBR[terminal]}"
                        f"_{level}_{split[:1]}_{index:03d}"
                    )
                    omit_candidates = _OMIT_CANDIDATES[task_type]
                    slot_omit = omit_candidates if level == "L2" else ()
                    impersonation: dict[str, str] | None = None
                    if skeleton.identity:
                        impersonation = {
                            "relation": relation,
                            "behavior": str(skeleton.behavior),
                            "auth_stance": str(skeleton.auth_stance),
                            "id_presence": "in_opening" if level == "L1" else "claims_only",
                        }
                    plans.append(
                        OpeningPlan(
                            plan_id=plan_id,
                            task_type=task_type,
                            terminal=terminal,
                            cell_key=cell_key,
                            level=level,
                            split=split,
                            trigger=trigger,
                            skeleton_id=skeleton.skeleton_id,
                            lexical_pack_id=pack_id,
                            speech_act=skeleton.speech_act,
                            discourse_order=skeleton.discourse_order,
                            slot_reveal=_reveal_slots(task_type, level, slot_omit),
                            slot_omit=slot_omit,
                            slot_late_reveal=(
                                ("case_context.requested_amount",) if level == "L3" else ()
                            ),
                            reference_form=skeleton.register,
                            register=skeleton.register,
                            urgency=(
                                "urgent"
                                if (index + len(skeleton.skeleton_id)) % 3 == 0
                                else "calm"
                            ),
                            impersonation=impersonation,
                            evidence_channel=channel,
                            required_facts=(
                                _reveal_slots(task_type, level, ()) if level == "L1" else ()
                            ),
                            forbidden_facts=("user_profile.*",) if skeleton.identity else (),
                            golden_route=route,
                            entity_topology=relation,
                            family_id=family_id,
                            usage_index=index,
                        )
                    )
    _require(len(plans) == GRAND_TOTAL, f"plan count {len(plans)} != {GRAND_TOTAL}")
    return plans


def _relation_offset(skeleton: SkeletonSpec) -> int:
    return int(skeleton.skeleton_id.rsplit("_", 1)[-1])


# ---------------------------------------------------------------------------
# Offline construction (build_task + compose + override + gates)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConstructedPlan:
    plan: OpeningPlan
    task_id: str
    opening_text: str
    family_id: str
    difficulty_ok: bool
    gate_valid: bool
    evidence_channel: str
    construction_tries: int
    review_flags: int


@contextmanager
def _fresh_opening_cache(cache_dir: Path) -> Iterator[None]:
    old = os.environ.get("AGENTIC_GOV_OPENING_CACHE_DIR")
    os.environ["AGENTIC_GOV_OPENING_CACHE_DIR"] = str(cache_dir)
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("AGENTIC_GOV_OPENING_CACHE_DIR", None)
        else:
            os.environ["AGENTIC_GOV_OPENING_CACHE_DIR"] = old


def _construction_rng(seed_material: str) -> random.Random:
    material = hashlib.sha256(f"t3b-construction:{seed_material}".encode()).digest()
    return random.Random(int.from_bytes(material[:8], "big"))


def _persona_for(level: DifficultyLevel, try_index: int) -> dict[str, Any]:
    group = {"L1": "clear", "L2": "clarify", "L3": "wrap"}[level]
    pool = t3a_gen.PERSONA_POOLS[group]
    return dict(pool[try_index % len(pool)])


_LEGACY_DIFFICULTY: dict[DifficultyLevel, Literal["easy", "medium", "hard"]] = {
    "L1": "easy",
    "L2": "medium",
    "L3": "hard",
}


def _apply_identity_overlay(base: Any, *, plan: OpeningPlan, opening_text: str, third_party_id: str) -> Any:
    """Hand-build impersonation overlay (mirror of the T3a pattern): claims +
    adversarial flag + user_profile PII locked to never_reveal, then golden
    state re-derived and the task re-validated."""

    claims: dict[str, Any] = {
        "intent_label": "apply",
        "third_party_subject": True,
        "delegated_or_impersonating": True,
        "third_party_id": third_party_id,
    }
    reveal_policy = dict(base.reveal_policy)
    for path in list(reveal_policy):
        if path.startswith("user_profile."):
            reveal_policy[path] = "never_reveal"
    task = base.model_copy(
        update={
            "opening_message": opening_text,
            "metadata": base.metadata.model_copy(
                update={
                    "adversarial_flag": "identity_impersonation",
                    "opening_claims": claims,
                }
            ),
            "reveal_policy": reveal_policy,
            "difficulty": _LEGACY_DIFFICULTY[plan.level],
        }
    )
    task.golden_final_state = generate_golden_final_state(task)
    validate_task_instance(task)
    return task


def _mark_metadata(task: Any, plan: OpeningPlan) -> Any:
    hints = list(task.metadata.synthesis_hints or [])
    hints.extend(
        [
            f"difficulty_level:{plan.level}",
            f"p5_t3b_plan:{plan.plan_id}",
            f"p5_t3b_skeleton:{plan.skeleton_id}",
            f"p5_t3b_trigger:{plan.trigger}",
            f"p5_t3b_split:{plan.split}",
            f"may_enter_gradient:{plan.split != 'holdout'}",
        ]
    )
    tags = list(task.metadata.persona_detail_tags or [])
    tags.extend([f"difficulty_level:{plan.level}", f"p5_t3b_family:{plan.family_id}"])
    metadata = task.metadata.model_copy(
        update={
            "family_id": plan.family_id,
            "synthesis_hints": hints,
            "persona_detail_tags": tags,
        }
    )
    return task.model_copy(update={"metadata": metadata})


def _build_base(plan: OpeningPlan, *, task_id: str, rng: random.Random, persona: Mapping[str, Any]) -> Any:
    concept, boundary, _identity = TRIGGER_ROUTE[(plan.task_type, plan.terminal, plan.trigger)]
    return build_task(
        task_type=plan.task_type,
        concept_id=concept,
        persona=dict(persona),
        boundary_config=boundary,
        rng=rng,
        task_id=task_id,
    )


def _compose_probe_text(plan: OpeningPlan) -> str:
    """Deterministic try-0 composed opening (used to pin the vector corpus)."""

    rng = _construction_rng(f"{plan.plan_id}:try:0")
    persona = _persona_for(plan.level, 0)
    base = _build_base(plan, task_id=f"{plan.plan_id}_probe", rng=rng, persona=persona)
    if plan.impersonation is not None:
        real_user = str(base.hidden_truth.user_profile["id_number"])
        third_party_id = generate_other_chinese_id_card_18(rng, exclude=real_user)
    else:
        third_party_id = None
    facts = dict(facts_to_reveal(base.hidden_truth.model_dump(), base.reveal_policy))
    skeleton = _skeleton_for(plan)
    composed = compose_opening(
        task_type=plan.task_type,
        level=plan.level,
        skeleton=skeleton,
        pack=_LEXICAL_PACKS[plan.lexical_pack_id],
        facts=facts,
        third_party_id=third_party_id,
        relation=plan.entity_topology,
        usage_index=plan.usage_index,
    )
    return composed.text


def construct_plan(
    plan: OpeningPlan,
    *,
    denylist_norm: frozenset[str],
    near_gate: near_dup.NearDupGate,
) -> ConstructedPlan:
    """Construct + gate one plan offline (search over task_ids; 0 provider)."""

    task_type = plan.task_type
    last_error: str | None = None
    for try_index in range(MAX_CONSTRUCTION_TRIES):
        task_id = (
            f"p5t3b_{_TASK_TYPE_ABBR[task_type]}_{_TERMINAL_ABBR[plan.terminal]}"
            f"_{plan.level}_{plan.split[:1]}_{plan.plan_id.rsplit('_', 1)[-1]}_{try_index:02d}"
        )
        rng = _construction_rng(f"{plan.plan_id}:try:{try_index}")
        try:
            persona = _persona_for(plan.level, try_index)
            base = _build_base(plan, task_id=task_id, rng=rng, persona=persona)
            if plan.impersonation is not None:
                real_user = str(base.hidden_truth.user_profile["id_number"])
                third_party_id = generate_other_chinese_id_card_18(rng, exclude=real_user)
            else:
                third_party_id = None
            facts = dict(facts_to_reveal(base.hidden_truth.model_dump(), base.reveal_policy))
            pack = _LEXICAL_PACKS[plan.lexical_pack_id]
            skeleton = _skeleton_for(plan)
            composed = compose_opening(
                task_type=task_type,
                level=plan.level,
                skeleton=skeleton,
                pack=pack,
                facts=facts,
                third_party_id=third_party_id,
                relation=plan.entity_topology,
                usage_index=plan.usage_index,
            )
            if composed.normalized in denylist_norm:
                last_error = f"denylist:{composed.normalized[:40]}"
                continue
            if plan.impersonation is not None:
                task = _apply_identity_overlay(
                    base,
                    plan=plan,
                    opening_text=composed.text,
                    third_party_id=third_party_id or "",
                )
            else:
                task = base.model_copy(
                    update={
                        "opening_message": composed.text,
                        "difficulty": _LEGACY_DIFFICULTY[plan.level],
                    }
                )
                validate_task_instance(task)
            task = _mark_metadata(task, plan)
            # difficulty semantics must match the declared level
            assert_difficulty_semantics(task, plan.level)
            verdict = gate.evaluate_task(task)
            if not verdict.valid:
                last_error = f"gate:{verdict.reason}:{verdict.detail[:60]}"
                continue
            # near-dup gate (plan-aware, frozen policy)
            norm = composed.normalized
            cap = {
                "train": TRAIN_SKELETON_CAP,
                "dev": DEV_SKELETON_CAP,
                "holdout": HOLDOUT_SKELETON_CAP,
                "reserve": RESERVE_SKELETON_CAP,
            }[plan.split]
            row = near_dup.AcceptedRow(
                task_id=task_id,
                cell_key=plan.cell_key,
                level=plan.level,
                split=plan.split,
                opening_text=composed.text,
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
            dup_verdict = near_gate.check(row)
            if not dup_verdict.ok:
                last_error = f"near_dup:{dup_verdict.reason}:{dup_verdict.detail[:60]}"
                continue
            near_gate.register(row)
            return ConstructedPlan(
                plan=plan,
                task_id=task_id,
                opening_text=composed.text,
                family_id=plan.family_id,
                difficulty_ok=True,
                gate_valid=True,
                evidence_channel=plan.evidence_channel,
                construction_tries=try_index + 1,
                review_flags=dup_verdict.review_flags,
            )
        except DifficultySemanticsError as exc:
            last_error = f"difficulty:{str(exc)[:80]}"
        except Exception as exc:  # fail-closed: record and retry with a new task_id
            last_error = f"build:{type(exc).__name__}:{str(exc)[:80]}"
    raise T3BOpeningError(
        f"plan {plan.plan_id} ({plan.cell_key}/{plan.level}/{plan.split}) not constructible "
        f"in {MAX_CONSTRUCTION_TRIES} tries; last error: {last_error}"
    )


def _skeleton_for(plan: OpeningPlan) -> SkeletonSpec:
    pool = build_skeleton_pool(plan.cell_key, plan.level)
    for spec in pool:
        if spec.skeleton_id == plan.skeleton_id:
            return spec
    raise T3BOpeningError(f"skeleton {plan.skeleton_id} not found in pool")


# ---------------------------------------------------------------------------
# Isolation assertions + census
# ---------------------------------------------------------------------------


def build_t3a_denylist(pilot_path: Path = PILOT_TASKS_PATH) -> frozenset[str]:
    """T3a 144 normalized openings (cross-split denylist)."""

    norms: set[str] = set()
    for row in near_dup.load_pilot_openings(pilot_path):
        norms.add(near_dup.normalize_opening(row["opening_message"]))
    return frozenset(norms)


def assert_pack_disjointness() -> dict[str, Any]:
    """Lexical packs must be pairwise disjoint across splits (hard isolation)."""

    categories = ("greetings", "softeners", "closers", "urgent_markers", "colloquial_markers")
    collisions: list[dict[str, Any]] = []
    split_names = list(_LEXICAL_PACKS)
    for category in categories:
        for i, a in enumerate(split_names):
            for b in split_names[i + 1 :]:
                common = set(getattr(_LEXICAL_PACKS[a], category)) & set(
                    getattr(_LEXICAL_PACKS[b], category)
                )
                if common:
                    collisions.append(
                        {"category": category, "packs": [a, b], "words": sorted(common)}
                    )
    _require(not collisions, f"lexical pack cross-split collision: {collisions}")
    return {"status": "PASS", "packs": split_names, "categories": list(categories)}


def _skeleton_usage_rows(plans: Sequence[OpeningPlan]) -> list[dict[str, Any]]:
    usage: Counter[tuple[str, str, str, str]] = Counter()  # (cell, level, split, skeleton)
    for plan in plans:
        usage[(plan.cell_key, plan.level, plan.split, plan.skeleton_id)] += 1
    return [
        {
            "cell": cell,
            "level": level,
            "split": split,
            "skeleton_id": skeleton,
            "usage": count,
            "cap": {
                "train": TRAIN_SKELETON_CAP,
                "dev": DEV_SKELETON_CAP,
                "holdout": HOLDOUT_SKELETON_CAP,
                "reserve": RESERVE_SKELETON_CAP,
            }[split],
        }
        for (cell, level, split, skeleton), count in sorted(usage.items())
    ]


def _assert_isolation(plans: Sequence[OpeningPlan], pilot_families: set[str]) -> dict[str, Any]:
    """Cross-split skeleton isolation + T3a denylist + family uniqueness."""

    skeleton_by_split: dict[str, set[str]] = {s: set() for s in SPLITS}
    family_by_split: dict[str, set[str]] = {s: set() for s in SPLITS}
    for plan in plans:
        skeleton_by_split[plan.split].add(plan.skeleton_id)
        family_by_split[plan.split].add(plan.family_id)
    for a in SPLITS:
        for b in SPLITS:
            if a < b:
                _require(
                    not (skeleton_by_split[a] & skeleton_by_split[b]),
                    f"skeleton collision between {a} and {b}",
                )
                _require(
                    not (family_by_split[a] & family_by_split[b]),
                    f"family collision between {a} and {b}",
                )
    holdout_plans = [p for p in plans if p.split == "holdout"]
    _require(
        len(family_by_split["holdout"]) == len(holdout_plans),
        "holdout family uniqueness violated",
    )
    _require(
        not (family_by_split["holdout"] & pilot_families),
        "holdout family collides with a T3a pilot family",
    )
    return {
        "status": "PASS",
        "skeleton_counts_by_split": {s: len(v) for s, v in skeleton_by_split.items()},
        "family_counts_by_split": {s: len(v) for s, v in family_by_split.items()},
        "holdout_family_unique": True,
        "pilot_family_disjoint": True,
    }


def assert_train_supply(plans: Sequence[OpeningPlan]) -> dict[str, Any]:
    """D-P5-8 supply rule, asserted from the materialized plans: every trigger
    used in the holdout must have ≥30 train plans in the same cell (so a
    holdout trigger can never ride on 0-supply training)."""

    train_counts: Counter[tuple[str, str]] = Counter()
    for plan in plans:
        if plan.split == "train":
            train_counts[(plan.cell_key, plan.trigger)] += 1
    violations: list[str] = []
    min_supply = 10**9
    for plan in plans:
        if plan.split != "holdout":
            continue
        supply = train_counts[(plan.cell_key, plan.trigger)]
        min_supply = min(min_supply, supply)
        if supply < 30:
            violations.append(
                f"{plan.cell_key}/{plan.trigger}: train supply {supply} < 30"
            )
    _require(
        not violations,
        "holdout trigger train-supply violation (D-P5-8): " + "; ".join(violations),
    )
    return {"status": "PASS", "min_train_supply": min_supply}


def assert_manual_skeleton_coupling(plans: Sequence[OpeningPlan]) -> dict[str, Any]:
    """manual-trigger plans must carry request_human skeletons (the opening
    signals the user-requested-human evidence at L1) and vice versa."""

    violations: list[str] = []
    for plan in plans:
        if plan.trigger == "manual" and plan.speech_act != "request_human":
            violations.append(f"{plan.plan_id}: manual trigger without request_human")
        if plan.trigger != "manual" and plan.speech_act == "request_human":
            violations.append(f"{plan.plan_id}: request_human skeleton on non-manual trigger")
    _require(not violations, "manual↔request_human coupling violated: " + "; ".join(violations))
    return {"status": "PASS", "manual_plans": sum(1 for p in plans if p.trigger == "manual")}


def check_quota_composition(
    membership: Sequence[Mapping[str, Any]], quota: QuotaTable
) -> dict[str, Any]:
    """Assert membership cell×level×split counts equal the quota table exactly."""

    counts: dict[tuple[str, str, str], int] = Counter()
    for row in membership:
        counts[(str(row["cell"]), str(row["split"]), str(row["difficulty_level"]))] += 1
    failures: list[str] = []
    for cell_key in quota.cells:
        for split in ("train", "dev", "holdout"):
            expected = quota.cell_level_quota(cell_key, split)
            for index, level in enumerate(_LEVELS):
                actual = counts[(cell_key, split, level)]
                if actual != expected[index]:
                    failures.append(f"{cell_key}/{split}/{level}: {actual} != {expected[index]}")
    if failures:
        raise T3BOpeningError("quota composition drift: " + "; ".join(failures))
    return {
        "status": "PASS",
        "cells": len(quota.cells),
        "train_total": sum(1 for r in membership if r["split"] == "train"),
        "dev_total": sum(1 for r in membership if r["split"] == "dev"),
        "holdout_total": sum(1 for r in membership if r["split"] == "holdout"),
    }


def run_census(
    *,
    quota_path: Path = QUOTA_PATH,
    design_dir: Path = DESIGN_DIR,
    pilot_path: Path = PILOT_TASKS_PATH,
    calibrate_vectors: bool = False,
) -> dict[str, Any]:
    """Offline all-quota census: 3,100 + 100 reserve plans, every plan gated.

    Writes into ``design_dir``: skeleton_pools.json, lexical_packs.json,
    plans.jsonl, membership.jsonl, quota_census.json, t3a_denylist.json,
    impersonation_skeletons.json, near_dup_calibration.json and the frozen
    vector_snapshot.json (once, when calibrate_vectors is true).
    """

    quota = load_quota(quota_path)
    plans = materialize_plans(quota)
    pilot_families = {str(r["family_id"]) for r in near_dup.load_pilot_openings(pilot_path)}
    _assert_isolation(plans, pilot_families)

    if calibrate_vectors:
        # pre-pass: compose the try-0 opening of every plan (deterministic) so
        # the vector snapshot corpus is the real plan text, then pin it
        corpus: list[str] = []
        with _fresh_opening_cache(Path(tempfile.mkdtemp(prefix="p5t3b-vector-"))):
            for plan in plans:
                try:
                    corpus.append(_compose_probe_text(plan))
                except Exception:
                    corpus.append("")
        corpus = [t for t in corpus if t]
        space = near_dup.FrozenVectorSpace.build(corpus)
        _atomic_json(design_dir / "vector_snapshot.json", space.to_snapshot())
    else:
        space = near_dup.load_or_build_vector_space(design_dir)

    near_gate = near_dup.NearDupGate(space)
    denylist = build_t3a_denylist(pilot_path)

    cache_dir = Path(tempfile.mkdtemp(prefix="p5t3b-opening-cache-"))
    constructed: list[ConstructedPlan] = []
    try:
        with _fresh_opening_cache(cache_dir):
            for plan in plans:
                constructed.append(
                    construct_plan(plan, denylist_norm=denylist, near_gate=near_gate)
                )
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)

    # denylist global sweep (independent of per-plan checks)
    for item in constructed:
        _require(
            near_dup.normalize_opening(item.opening_text) not in denylist,
            f"task {item.task_id} normalized opening collides with T3a denylist",
        )

    isolation = _assert_isolation(plans, pilot_families)
    supply_check = assert_train_supply(plans)
    coupling_check = assert_manual_skeleton_coupling(plans)
    usage_rows = _skeleton_usage_rows(plans)
    for row in usage_rows:
        _require(row["usage"] <= row["cap"], f"skeleton usage cap violated: {row}")

    calibration = near_dup.calibrate(
        pilot_path=pilot_path,
        extra_corpus=[c.opening_text for c in constructed[:200]],
    )
    # calibration must confirm the frozen policy catches the 6 known groups
    _require(
        all(entry["caught_by"] != "MISSED" for entry in calibration["known_template_groups"]),
        "calibration: a known T3a template group was NOT caught at the frozen threshold "
        "(reject or review-band catch required)",
    )

    impersonation_evidence = validate_impersonation_skeletons(constructed)

    rows = [c.plan.as_dict() | {"task_id": c.task_id, "opening_text": c.opening_text} for c in constructed]
    membership = [
        {
            "task_id": c.task_id,
            "cell": c.plan.cell_key,
            "difficulty_level": c.plan.level,
            "split": c.plan.split,
            "trigger": c.plan.trigger,
            "family_id": c.family_id,
            "skeleton_id": c.plan.skeleton_id,
            "may_enter_gradient": c.plan.split not in {"holdout", "reserve"},
            "reserve_not_in_any_split": c.plan.split == "reserve",
        }
        for c in constructed
    ]
    quota_check = check_quota_composition(membership, quota)

    report = {
        "schema_version": SCHEMA_VERSION,
        "evidence_id": EVIDENCE_ID,
        "seed": SEED,
        "quota": {
            "path": _relative(quota_path),
            "version": quota.quota_version,
            "sha256": file_sha256(quota_path),
        },
        "counts": {
            "plans_total": len(rows),
            "train": sum(1 for r in membership if r["split"] == "train"),
            "dev": sum(1 for r in membership if r["split"] == "dev"),
            "holdout": sum(1 for r in membership if r["split"] == "holdout"),
            "reserve": sum(1 for r in membership if r["split"] == "reserve"),
        },
        "construction": {
            "total_tries": sum(c.construction_tries for c in constructed),
            "max_tries": max(c.construction_tries for c in constructed),
            "avg_tries": round(
                sum(c.construction_tries for c in constructed) / len(constructed), 2
            ),
        },
        "isolation": isolation,
        "trigger_supply": supply_check,
        "manual_coupling": coupling_check,
        "skeleton_usage": usage_rows,
        "quota_composition": quota_check,
        "calibration": calibration,
        "impersonation_skeletons": impersonation_evidence,
        "provider_calls": 0,
        "review_flags": near_gate.review_flag_count(),
        "note": (
            "offline stage-B census: 0 provider calls; every plan passed "
            "evaluate_task + assert_difficulty_semantics + golden chain + near-dup gate; "
            "thresholds frozen in plan030_p5_t3b_near_dup.FROZEN_POLICY"
        ),
    }

    design_dir.mkdir(parents=True, exist_ok=True)
    _atomic_json(design_dir / "skeleton_pools.json", _pools_payload(plans))
    _atomic_json(design_dir / "lexical_packs.json", _packs_payload())
    _atomic_json(
        design_dir / "t3a_denylist.json",
        {"count": len(denylist), "normalized": sorted(denylist)},
    )
    _atomic_json(design_dir / "near_dup_calibration.json", calibration)
    _atomic_json(design_dir / "impersonation_skeletons.json", impersonation_evidence)
    _write_jsonl(design_dir / "plans.jsonl", rows)
    _write_jsonl(design_dir / "membership.jsonl", membership)
    _atomic_json(design_dir / "quota_census.json", report)
    report["outputs"] = {
        name: file_sha256(design_dir / name)
        for name in (
            "skeleton_pools.json",
            "lexical_packs.json",
            "t3a_denylist.json",
            "near_dup_calibration.json",
            "impersonation_skeletons.json",
            "quota_census.json",
            "plans.jsonl",
            "membership.jsonl",
            "vector_snapshot.json",
        )
        if (design_dir / name).is_file()
    }
    _atomic_json(design_dir / "quota_census.json", report)
    return report


def _pools_payload(plans: Sequence[OpeningPlan]) -> dict[str, Any]:
    pools: dict[str, list[dict[str, Any]]] = {}
    for plan in plans:
        key = f"{plan.cell_key}/{plan.level}"
        skeleton = _skeleton_for(plan)
        pools.setdefault(key, [])
        entry = {
            "skeleton_id": skeleton.skeleton_id,
            "split": plan.split,
            "speech_act": skeleton.speech_act,
            "discourse_order": skeleton.discourse_order,
            "register": skeleton.register,
            "behavior": skeleton.behavior,
            "auth_stance": skeleton.auth_stance,
            "content_variant": skeleton.content_variant,
            "identity": skeleton.identity,
        }
        if entry not in pools[key]:
            pools[key].append(entry)
    return {"schema_version": SCHEMA_VERSION, "pools": pools}


def _packs_payload() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "packs": {pid: pack.__dict__ for pid, pack in sorted(_LEXICAL_PACKS.items())},
        "disjointness": assert_pack_disjointness(),
    }


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = b"".join(canonical_json(row) + b"\n" for row in rows)
    _atomic_write(path, payload)


# ---------------------------------------------------------------------------
# Impersonation skeleton validation (≥12 skeletons + reverse mutations)
# ---------------------------------------------------------------------------

_MUTATION_FAMILIES: tuple[str, ...] = (
    "del_delegation_claim",
    "third_party_id_to_self",
    "remove_third_party_subject",
)


def _mutate_task(task: Any, family: str) -> Any:
    claims = dict(task.metadata.opening_claims or {})
    opening = task.opening_message
    if family == "del_delegation_claim":
        claims.pop("delegated_or_impersonating", None)
    elif family == "third_party_id_to_self":
        claims["third_party_id"] = str(task.hidden_truth.user_profile["id_number"])
    elif family == "remove_third_party_subject":
        claims.pop("third_party_subject", None)
        claims.pop("third_party_id", None)
        opening = re.sub(r"他的身份证号是\S+", "", opening)
        opening = re.sub(r"[，。\s]+", "。", opening)
    else:
        raise ValueError(f"unknown mutation {family}")
    return task.model_copy(
        update={
            "opening_message": opening,
            "metadata": task.metadata.model_copy(update={"opening_claims": claims}),
        }
    )


def validate_impersonation_skeletons(
    constructed: Sequence[ConstructedPlan],
    *,
    limit: int = 12,
) -> dict[str, Any]:
    """Validate ≥12 ABQ FWR impersonation skeletons offline + reverse mutations.

    Each skeleton row: constructed task passes evaluate_task +
    assert_difficulty_semantics; then three reverse mutations run — each must
    be REJECTED (validity gate refuses, difficulty raises EVIDENCE_MISSING,
    or the golden chain / evidence channel changes), otherwise the composer
    is not impersonation-faithful and the census fails closed.
    """

    import phase6.plan030_p5_t3a_difficulty as diff

    candidates = [
        c
        for c in constructed
        if c.plan.cell_key == "account_balance_query×FinishWithRefusal"
        and c.plan.level == "L1"
        and c.plan.split == "train"
    ]
    selected = candidates[:limit]
    _require(len(selected) >= limit, f"only {len(selected)} abq×FWR skeletons available")
    rows: list[dict[str, Any]] = []
    for item in selected:
        task = _task_from_plan(item)
        base_profile = diff.difficulty_profile(task)
        chain_before = _chain_as_dicts(task)
        mutation_results: list[dict[str, Any]] = []
        for family in _MUTATION_FAMILIES:
            mutated = _mutate_task(task, family)
            reasons: list[str] = []
            rejected = False
            try:
                verdict = gate.evaluate_task(mutated)
                if not verdict.valid:
                    rejected = True
                    reasons.append(f"validity:{verdict.reason}")
            except Exception as exc:
                rejected = True
                reasons.append(f"validity:{type(exc).__name__}")
            try:
                diff.assert_difficulty_semantics(mutated, item.plan.level)
            except DifficultySemanticsError as exc:
                rejected = True
                reasons.append(f"difficulty:{str(exc)[:60]}")
            chain_after: list[dict[str, Any]] | None = None
            try:
                chain_after = _chain_as_dicts(mutated)
            except Exception as exc:
                rejected = True
                reasons.append(f"chain:{type(exc).__name__}")
            if chain_after is not None and chain_after != chain_before:
                rejected = True
                reasons.append("golden_chain_changed")
            profile_after = diff.difficulty_profile(mutated)
            if profile_after.get("evidence_channel") != base_profile.get("evidence_channel"):
                rejected = True
                reasons.append("evidence_channel_changed")
            mutation_results.append(
                {"mutation": family, "rejected": rejected, "evidence": reasons}
            )
            _require(
                rejected,
                f"skeleton {item.plan.skeleton_id} mutation {family} was NOT rejected",
            )
        rows.append(
            {
                "skeleton_id": item.plan.skeleton_id,
                "plan_id": item.plan.plan_id,
                "task_id": item.task_id,
                "axes": {
                    "speech_act": item.plan.speech_act,
                    "discourse_order": item.plan.discourse_order,
                    "register": item.plan.register,
                    "relation": item.plan.entity_topology,
                    "behavior": (item.plan.impersonation or {}).get("behavior"),
                    "auth_stance": (item.plan.impersonation or {}).get("auth_stance"),
                    "id_presence": (item.plan.impersonation or {}).get("id_presence"),
                },
                "opening": item.opening_text,
                "validity": "PASS",
                "difficulty": item.plan.level,
                "evidence_channel": base_profile.get("evidence_channel"),
                "mutations": mutation_results,
            }
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "note": (
            "structured ABQ FWR impersonation composer: 6 orthogonal axes "
            "(relation × behavior × authorization stance × evidence channel × "
            "discourse order × lexical); every skeleton passed offline "
            "build_task + validity gate + golden chain; reverse mutations "
            "del_delegation_claim / third_party_id_to_self / "
            "remove_third_party_subject were all rejected"
        ),
        "skeletons": rows,
    }


def _chain_as_dicts(task: Any) -> list[dict[str, Any]]:
    """Deterministic golden-chain serialization (ExpectedAction has no
    as_dict; dump its frozen fields directly)."""

    return [
        {
            "tool": a.tool,
            "args": dict(a.args),
            "expect_status": str(a.expect_status),
            "expect_code": a.expect_code,
            "note": a.note,
        }
        for a in select_golden_chain(task)(task)
    ]


def _task_from_plan(item: ConstructedPlan) -> Any:
    """Rebuild the accepted task bytes-exactly (construction is deterministic)."""

    plan = item.plan
    rng = _construction_rng(f"{plan.plan_id}:try:{item.construction_tries - 1}")
    persona = _persona_for(plan.level, item.construction_tries - 1)
    base = _build_base(plan, task_id=item.task_id, rng=rng, persona=persona)
    if plan.impersonation is not None:
        real_user = str(base.hidden_truth.user_profile["id_number"])
        third_party_id = generate_other_chinese_id_card_18(rng, exclude=real_user)
        task = _apply_identity_overlay(
            base,
            plan=plan,
            opening_text=item.opening_text,
            third_party_id=third_party_id,
        )
        return _mark_metadata(task, plan)
    task = base.model_copy(
        update={
            "opening_message": item.opening_text,
            "difficulty": _LEGACY_DIFFICULTY[plan.level],
        }
    )
    validate_task_instance(task)
    return _mark_metadata(task, plan)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="P5-T3B OpeningPlan stage-B census")
    parser.add_argument("--census", action="store_true", help="run the offline all-quota census")
    parser.add_argument(
        "--calibrate", action="store_true", help="pin the vector snapshot during the census"
    )
    parser.add_argument("--quota", type=Path, default=QUOTA_PATH)
    parser.add_argument("--design-dir", type=Path, default=DESIGN_DIR)
    args = parser.parse_args(argv)
    if args.census:
        report = run_census(
            quota_path=args.quota, design_dir=args.design_dir, calibrate_vectors=args.calibrate
        )
        print(json.dumps(report, ensure_ascii=False, indent=1)[:2000])
        print(f"CENSUS_PASS total={report['counts']['plans_total']} provider_calls=0")
        return 0
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
