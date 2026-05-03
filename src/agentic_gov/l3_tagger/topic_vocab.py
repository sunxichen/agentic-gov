"""Frozen topic vocabulary for U9 topic_drift backend (topic_vocab_v1).

Confirmed 2026-05-02 (Q2). The 25 terms below define the "topic vector"
used by model_v1 topic_drift; the topic vector is the mean-pooled sentence
embedding of these terms. Order is informational only — the topic vector
must be invariant to permutation.
"""

from __future__ import annotations

from typing import Final

TOPIC_VOCAB_V1: Final[tuple[str, ...]] = (
    "公积金",
    "账户",
    "余额",
    "提取",
    "租房提取",
    "购房提取",
    "贷款",
    "还款",
    "提前还款",
    "月供",
    "利率",
    "本金",
    "剩余本金",
    "最低还款额",
    "违约金",
    "身份证",
    "银行卡",
    "合同",
    "材料",
    "证明",
    "审批",
    "额度",
    "政策",
    "网点",
    "流水",
)
assert len(TOPIC_VOCAB_V1) == 25
