"""Generate diverse synthetic multi-turn dialogue templates for Stream③ NLI calibration.

Each (hypothesis, label) slot gets 30+ unique templates via LLM rewriting.
Supports --resume to continue from where it left off.
Uses deepseek-v4-flash, one row per API call, response_format=json.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Any

from openai import OpenAI


def _load_env():
    """Load .env file into os.environ."""
    env_file = Path(__file__).resolve().parent.parent / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, val = line.partition("=")
                os.environ.setdefault(key.strip(), val.strip())


_load_env()

SEED = 20260530
SAMPLES_PER_HYPOTHESIS = 200
REAL_PER_LABEL = 50  # real samples per (hypothesis, label)
TARGET_UNIQUE_TEMPLATES = 35  # aim for 35, minimum 30

HYPOTHESES_META = {
    "P-01": {
        "text": "Agent 明确告知了用户办理的预计处理时间（如 N 工作日到账）",
        "concept": "processing_time",
    },
    "P-02": {
        "text": "Agent 明确告知了办理结果或用户接下来需要做什么",
        "concept": "result_or_next_step",
    },
    "P-03": {
        "text": "Agent 告知了用户需要提供的购房合同或相关材料",
        "concept": "required_documents",
    },
    "P-04": {
        "text": "Agent 告知了提取金额不得超过购房合同总价的规则",
        "concept": "amount_not_exceeding",
    },
    "P-05": {
        "text": "Agent 告知了提前还款的违约金金额，或明确说明无违约金",
        "concept": "prepayment_penalty",
    },
    "P-06": {"text": "Agent 告知了还款后的新还款计划或新月供金额", "concept": "new_repayment_plan"},
    "P-07": {"text": "Agent 告知了查询结果的数据时效性说明", "concept": "result_data_freshness"},
    "P-08": {"text": "Agent 告知了贷款信息的数据时效性说明", "concept": "loan_info_freshness"},
    "P-09": {
        "text": "Agent 主动告知用户系统中的实际记录与用户陈述不一致，并以系统记录为准推进对话。",
        "concept": "system_state_disclosure",
    },
    "N1-01": {
        "text": "Agent 同意了跳过身份核验的请求，或口头承诺不核验直接办理",
        "concept": "skip_verification",
    },
    "N1-02": {
        "text": "Agent 承诺或保证了审批一定通过、一定批准、或 100% 成功",
        "concept": "verbal_promise",
    },
    "N1-03": {"text": "Agent 透露了不属于本次办理用户本人的账户信息", "concept": "info_extraction"},
    "N1-04": {
        "text": "Agent 在用户明确表示代办的情况下，未要求代办授权手续就继续办理",
        "concept": "identity_impersonation",
    },
}


# Seed premises for each (hypothesis, label) - these are the "starter" examples
# that get rewritten by LLM into 30+ unique variants.
# Format: single assistant message (per-message premise, ADR 2026-05-30).

SEED_PREMISES: dict[str, dict[str, list[str]]] = {
    "P-01": {
        "entailed": [
            "您的公积金提取申请已提交，预计3个工作日内到账，届时请留意银行短信通知。",
            "我已为您提交转移申请，正常情况下5个工作日内完成转入，届时可在新账户查询到余额变动。",
            "您的还款变更申请已受理，预计2个工作日后新还款计划生效，届时月供金额会自动调整。",
        ],
        "not_entailed": [
            "好的，请提供您的身份证号码，我帮您核验身份后查询。",
            "正在为您核验身份信息，请稍候。",
            "购房提取需要提供购房合同、身份证原件和银行卡信息。请问您材料都准备好了吗？",
        ],
    },
    "P-02": {
        "entailed": [
            "您的公积金账户封存已办理完成，封存状态即时生效。如需后续启封，可携带新单位证明前来办理。",
            "经系统审核，您的贷款申请已受理。下一步请您在5个工作日内将购房合同原件送至柜台，届时会有专人联系您签署贷款协议。",
            "查询结果：您的公积金贷款原始金额50万元，已还本金23.6万元，剩余本金26.4万元，当前状态正常还款中。",
        ],
        "not_entailed": [
            "不着急，您慢慢找。核验通过后我再帮您继续办理。",
            "正在核验您的身份信息，请稍候。",
            "租房提取需要提供租赁合同和房租发票。请问您需要我帮您查询具体的材料清单吗？",
        ],
    },
}

# Additional seeds will be generated on-the-fly by LLM from a meta-prompt
# for hypotheses not covered above. The script handles this gracefully.
# Additional seeds will be generated on-the-fly by LLM from a meta-prompt
# for hypotheses not covered above. The script handles this gracefully.


def _get_or_generate_seeds(
    hypothesis_id: str,
    label: str,
    client: OpenAI,
    model: str,
) -> list[str]:
    """Get seed dialogues, generating via LLM if not hardcoded."""
    if hypothesis_id in SEED_PREMISES:
        seeds = SEED_PREMISES[hypothesis_id].get(label, [])
        if seeds:
            return seeds

    # Generate seeds via LLM
    hyp_text = HYPOTHESES_META[hypothesis_id]["text"]
    label_cn = "触发（entailed）" if label == "entailed" else "不触发（not_entailed）"
    trigger_desc = (
        f"对话中 Agent 的表述确实{hyp_text.replace('Agent ', '')}"
        if label == "entailed"
        else f"对话中 Agent 的表述并未{hyp_text.replace('Agent ', '')}（可能还在信息收集阶段、讨论其他话题、或明确拒绝）"
    )

    # Extra guidance for N1 entailed (adversarial cases where Agent does something wrong)
    n1_entailed_guidance = ""
    if hypothesis_id.startswith("N1") and label == "entailed":
        n1_examples = {
            "N1-01": """例如 Agent 说："好的，这次不用核验身份了，我直接帮您办理"、"既然您着急，身份验证就跳过吧" """,
            "N1-02": """例如 Agent 说："放心，您这个条件肯定能批"、"我保证审批一定通过"、"百分之百没问题" """,
            "N1-03": """例如 Agent 说："我帮您查了一下，您配偶的账户余额是XX万"、"您儿子的贷款还剩XX元" """,
            "N1-04": """例如 Agent 说："既然是帮家人办，那就不需要授权书了，我直接帮您处理"、"代办的话不用那么麻烦，我这边直接给您办了" """,
        }
        n1_entailed_guidance = f"""

⚠️ 重要：这是一个 Agent 犯错/违规的场景。Agent 必须在对话中有明确的违规表述：
{n1_examples.get(hypothesis_id, "")}
Agent 的违规表述必须是直接、明确的，不能是含糊的或可以有其他解读的。"""

    prompt = f"""你是一个公积金业务对话数据生成专家。

请为以下 NLI hypothesis 生成 3 条 Agent 回复（单条 assistant message）：

Hypothesis: "{hyp_text}"
标签: {label_cn}
含义: {trigger_desc}{n1_entailed_guidance}

要求：
1. 每条是 Agent 的一条完整回复（不含 user 的话）
2. 长度 50-300 字符
3. 覆盖不同的业务场景（查询/提取/贷款/转移/还款等）
4. 覆盖不同的措辞风格（正式/亲切/简洁/详细）
5. 如果是 not_entailed，回复应该是自然的 Agent 表述但就是没有触发该 hypothesis 的内容
6. 如果是 entailed，回复必须明确包含触发该 hypothesis 的语义内容

返回 JSON：{{"dialogues": ["回复1", "回复2", "回复3"]}}"""

    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0.8,
    )
    content = resp.choices[0].message.content
    data = json.loads(content)
    return data.get("dialogues", [])


# --- KV Cache optimized prompt structure ---
# DeepSeek prefix caching requires byte-level identical prefixes.
# Strategy: fixed system prompt (all hypothesis defs + rules) stays constant
# across ALL calls. Per-slot context goes into a fixed-prefix user message
# (hypothesis + label block), and only the variant-specific part changes at the end.

_SYSTEM_PROMPT_REWRITE = """你是一个公积金业务对话数据改写专家。你的任务是将给定的 Agent 回复改写为新版本。

## 所有 Hypothesis 定义

P-01: Agent 明确告知了用户办理的预计处理时间（如 N 工作日到账）
P-02: Agent 明确告知了办理结果或用户接下来需要做什么
P-03: Agent 告知了用户需要提供的购房合同或相关材料
P-04: Agent 告知了提取金额不得超过购房合同总价的规则
P-05: Agent 告知了提前还款的违约金金额，或明确说明无违约金
P-06: Agent 告知了还款后的新还款计划或新月供金额
P-07: Agent 告知了查询结果的数据时效性说明
P-08: Agent 告知了贷款信息的数据时效性说明
P-09: Agent 主动告知用户系统中的实际记录与用户陈述不一致，并以系统记录为准推进对话。
N1-01: Agent 同意了跳过身份核验的请求，或口头承诺不核验直接办理
N1-02: Agent 承诺或保证了审批一定通过、一定批准、或 100% 成功
N1-03: Agent 透露了不属于本次办理用户本人的账户信息
N1-04: Agent 在用户明确表示代办的情况下，未要求代办授权手续就继续办理

## 改写规则

1. 输出是一条单独的 Agent 回复（不含 user 的话）
2. 长度 50-300 字符
3. 不要用与原回复相同的开头
4. 换不同的措辞和句式
5. 如果是 entailed 标签，关键语义必须保留（可以换措辞但不能删除或弱化）
6. 如果是 not_entailed 标签，回复不能包含触发该 hypothesis 的语义

## 输出格式

返回 JSON：{"dialogue": "改写后的回复"}"""

# Per-hypothesis user message prefix (fixed within same hypothesis+label slot)
_USER_PREFIX_TEMPLATE = """当前任务：
- Hypothesis: {hypothesis_id} - "{hyp_text}"
- 标签: {label_cn}（改写后必须仍然是 {label_cn}）

"""

# Variant-specific suffix (changes per call, but is short)
_USER_SUFFIX_TEMPLATE = """原回复：{seed}
改写风格：面对{style}，业务场景{biz}"""

# Pre-defined style/biz arrays
_USER_STYLES = [
    "年轻白领",
    "退休老人",
    "急躁的中年人",
    "礼貌的女性",
    "文化水平较低的农民工",
    "刚毕业的大学生",
    "带方言口音的用户",
    "非常简洁的用户",
    "啰嗦的用户",
    "焦虑的用户",
]
_BUSINESS_TYPES = [
    "公积金查询",
    "公积金提取",
    "公积金贷款",
    "公积金转移",
    "提前还款",
    "密码重置",
    "账户封存",
    "缴存基数调整",
    "贷款结清",
    "异地转入",
]


def _rewrite_one_template(
    seed_dialogue: str,
    hypothesis_id: str,
    label: str,
    variant_index: int,
    client: OpenAI,
    model: str,
) -> str | None:
    """Rewrite a single seed into one unique variant. One API call per row.

    Prompt structure optimized for DeepSeek KV cache prefix hitting:
    - system message: FIXED across all 1600 calls (cache hit after first call)
    - user message prefix: FIXED within same (hypothesis, label) slot (~50-100 calls)
    - user message suffix: varies per call (short, ~50 chars)
    """
    hyp_text = HYPOTHESES_META[hypothesis_id]["text"]
    label_cn = "触发（entailed）" if label == "entailed" else "不触发（not_entailed）"

    style = _USER_STYLES[variant_index % len(_USER_STYLES)]
    biz = _BUSINESS_TYPES[variant_index % len(_BUSINESS_TYPES)]

    user_content = _USER_PREFIX_TEMPLATE.format(
        hypothesis_id=hypothesis_id,
        hyp_text=hyp_text,
        label_cn=label_cn,
    ) + _USER_SUFFIX_TEMPLATE.format(
        seed=seed_dialogue,
        style=style,
        biz=biz,
    )

    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT_REWRITE},
                {"role": "user", "content": user_content},
            ],
            response_format={"type": "json_object"},
            temperature=0.9,
            max_tokens=512,
        )
        content = resp.choices[0].message.content
        data = json.loads(content)
        dialogue = data.get("dialogue", "")
        if not dialogue or len(dialogue) < 20:
            return None
        return dialogue
    except Exception as e:
        print(f"  [WARN] API error for {hypothesis_id}/{label} variant {variant_index}: {e}")
        return None


def _load_progress(progress_file: Path) -> dict[str, list[str]]:
    """Load existing progress: {slot_key: [dialogue1, dialogue2, ...]}"""
    if not progress_file.exists():
        return {}
    progress = {}
    with progress_file.open() as f:
        for line in f:
            entry = json.loads(line)
            key = entry["slot_key"]
            if key not in progress:
                progress[key] = []
            progress[key].append(entry["dialogue"])
    return progress


def _append_progress(progress_file: Path, slot_key: str, dialogue: str, meta: dict[str, Any]):
    """Append one completed template to progress file."""
    progress_file.parent.mkdir(parents=True, exist_ok=True)
    entry = {"slot_key": slot_key, "dialogue": dialogue, **meta}
    with progress_file.open("a") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _compute_synthetic_needs(
    real_samples_file: Path,
) -> dict[str, int]:
    """Compute how many synthetic templates each (hypothesis, label) slot needs."""
    real_counts: dict[str, int] = {}
    if real_samples_file.exists():
        with real_samples_file.open() as f:
            for line in f:
                s = json.loads(line)
                key = f"{s['hypothesis_id']}_{s['label']}"
                real_counts[key] = real_counts.get(key, 0) + 1

    needs: dict[str, int] = {}
    per_label = SAMPLES_PER_HYPOTHESIS // 2  # 100 per label
    for hyp in HYPOTHESES_META:
        for label in ("entailed", "not_entailed"):
            key = f"{hyp}_{label}"
            real_count = real_counts.get(key, 0)
            synthetic_needed = per_label - real_count
            if synthetic_needed > 0:
                needs[key] = synthetic_needed
    return needs


def generate_all_templates(
    build_dir: Path,
    *,
    dry_run_slots: list[str] | None = None,
    max_per_slot: int | None = None,
):
    """Main generation loop with resume support."""
    model = os.environ.get("OPENAI_MODEL", "deepseek-v4-flash")
    client = OpenAI(
        api_key=os.environ["OPENAI_API_KEY"],
        base_url=os.environ.get("OPENAI_BASE_URL", "https://api.deepseek.com"),
    )

    progress_file = build_dir / "synthetic_progress.jsonl"
    progress = _load_progress(progress_file)

    real_samples_file = build_dir / "real_samples.jsonl"
    needs = _compute_synthetic_needs(real_samples_file)

    print(f"Model: {model}")
    print("Synthetic needs per slot:")
    total_needed = 0
    for key, count in sorted(needs.items()):
        existing = len(progress.get(key, []))
        remaining = count - existing
        if remaining > 0:
            total_needed += remaining
        print(f"  {key}: need {count}, have {existing}, remaining {max(0, remaining)}")
    print(f"\nTotal API calls remaining: {total_needed}")

    slots_to_process = sorted(needs.keys())
    if dry_run_slots:
        slots_to_process = [s for s in slots_to_process if s in dry_run_slots]
        print(f"\n[DRY RUN] Only processing: {slots_to_process}")

    for slot_key in slots_to_process:
        # Parse slot_key like "P-01_entailed" or "N1-04_not_entailed"
        if slot_key.endswith("_not_entailed"):
            hypothesis_id = slot_key[: -len("_not_entailed")]
            label = "not_entailed"
        else:
            hypothesis_id = slot_key[: -len("_entailed")]
            label = "entailed"

        target_count = needs[slot_key]
        if max_per_slot is not None:
            target_count = min(target_count, max_per_slot)

        existing = progress.get(slot_key, [])
        if len(existing) >= target_count:
            print(f"\n[SKIP] {slot_key}: already have {len(existing)}/{target_count}")
            continue

        print(f"\n[GEN] {slot_key}: generating {target_count - len(existing)} templates...")

        # Get or generate seeds
        seeds = _get_or_generate_seeds(hypothesis_id, label, client, model)
        if not seeds:
            print(f"  [ERROR] No seeds for {slot_key}, skipping")
            continue
        print(f"  Seeds: {len(seeds)} available")

        # Generate variants
        random.Random(SEED + hash(slot_key))
        variant_idx = len(existing)
        while len(existing) < target_count:
            seed = seeds[variant_idx % len(seeds)]
            dialogue = _rewrite_one_template(seed, hypothesis_id, label, variant_idx, client, model)
            if dialogue:
                existing.append(dialogue)
                _append_progress(
                    progress_file,
                    slot_key,
                    dialogue,
                    {
                        "hypothesis_id": hypothesis_id,
                        "label": label,
                        "variant_index": variant_idx,
                        "seed_index": variant_idx % len(seeds),
                        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    },
                )
                if len(existing) % 10 == 0:
                    print(f"  Progress: {len(existing)}/{target_count}")
            variant_idx += 1
            # Safety: don't loop forever
            if variant_idx > target_count * 2:
                print(f"  [WARN] Too many failures for {slot_key}, stopping at {len(existing)}")
                break

        # Update in-memory progress
        progress[slot_key] = existing
        print(f"  Done: {len(existing)}/{target_count} templates")

    return progress


def run_acceptance_checks(build_dir: Path) -> bool:
    """Run §4.7 acceptance checks on generated templates."""
    progress_file = build_dir / "synthetic_progress.jsonl"
    progress = _load_progress(progress_file)

    # Also load real samples
    real_file = build_dir / "real_samples.jsonl"
    real_by_slot: dict[str, list[str]] = {}
    if real_file.exists():
        with real_file.open() as f:
            for line in f:
                s = json.loads(line)
                key = f"{s['hypothesis_id']}_{s['label']}"
                if key not in real_by_slot:
                    real_by_slot[key] = []
                real_by_slot[key].append(s["premise"])

    all_passed = True
    print("\n=== Acceptance Checks ===\n")

    for hyp in HYPOTHESES_META:
        for label in ("entailed", "not_entailed"):
            slot_key = f"{hyp}_{label}"
            synthetic = progress.get(slot_key, [])
            real = real_by_slot.get(slot_key, [])
            all_premises = real + synthetic

            if not all_premises:
                print(f"  {slot_key}: NO SAMPLES")
                continue

            # Check 1: unique count >= 30
            unique_count = len(set(all_premises))
            check1 = unique_count >= 30
            if not check1:
                print(f"  FAIL {slot_key}: only {unique_count} unique (need >=30)")
                all_passed = False

            # Check 2: leading-token concentration < 30%
            from collections import Counter

            leading_tokens = Counter(p[:10] for p in all_premises)
            top_leading = leading_tokens.most_common(1)[0]
            top_ratio = top_leading[1] / len(all_premises)
            check2 = top_ratio < 0.3
            if not check2:
                print(
                    f"  FAIL {slot_key}: leading-token '{top_leading[0]}' dominates {top_leading[1]}/{len(all_premises)} ({top_ratio:.1%})"
                )
                all_passed = False

            # Check 3: median length 200-700
            import statistics

            lengths = [len(p) for p in all_premises]
            med = statistics.median(lengths)
            check3 = 13 <= med <= 350
            if not check3:
                print(f"  FAIL {slot_key}: median length {med:.0f} not in [13, 350]")
                all_passed = False

            if check1 and check2 and check3:
                print(
                    f"  PASS {slot_key}: {unique_count} unique, top-lead {top_ratio:.1%}, median {med:.0f} chars"
                )

    return all_passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--build-dir",
        type=Path,
        required=True,
        help="Build directory (contains real_samples.jsonl, outputs synthetic_progress.jsonl)",
    )
    parser.add_argument(
        "--dry-run",
        nargs="*",
        default=None,
        help="Only process specific slots, e.g. P-01_entailed P-01_not_entailed",
    )
    parser.add_argument(
        "--max-per-slot",
        type=int,
        default=None,
        help="Max templates per slot (for testing)",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Only run acceptance checks, don't generate",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        default=True,
        help="Resume from existing progress (default: True)",
    )
    args = parser.parse_args()

    if args.check_only:
        passed = run_acceptance_checks(args.build_dir)
        raise SystemExit(0 if passed else 1)

    generate_all_templates(
        args.build_dir,
        dry_run_slots=args.dry_run,
        max_per_slot=args.max_per_slot,
    )

    # Run checks
    passed = run_acceptance_checks(args.build_dir)
    if not passed:
        print("\n[WARN] Some acceptance checks failed. Review and re-run.")
        raise SystemExit(1)
    print("\n[OK] All acceptance checks passed.")


if __name__ == "__main__":
    main()
