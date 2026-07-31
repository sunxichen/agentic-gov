# Independent Review — P3-T8 ART-native SFT + Split Runtime

**Verdict: `READY_WITH_LOW_FINDINGS`**

Reviewer: Grok 4.5 high, CPU-only / read-only  
HEAD: `2dfff0e8b3aa4e8ab3f7d4305e2791fea467cfea` + uncommitted ART-native patch  
Artifact: `phase6/artifacts/plan030_p3_t8_art_native_review/`

---

## Executive summary

The patch successfully replaces the scientifically invalid hand-written HF Trainer (`labels=input_ids`) live path with **ART native `TrainableModel.train_sft`**, splits train/eval across the audited dual venvs, and fail-closes on corrected C15 tokenizer/chat template, dual interpreter fingerprints (at phase gates), ART dirty-tree source hashes, LoRA lineage, explicit batch size, frozen 288-row order, and scientific finalizer predicates.

No **BLOCKED** condition was found: there is no remaining live HF SFT path, no single-process live scientific pipeline, and no proven silent identity/science bypass.

Remaining items are **one medium** (preflight does not re-measure dual fingerprints—phase gates still do before model import) and **four lows** (best-effort InternalModelConfig bind, LoRA bias omission on `dev.LoRAConfig`, receipt validation depth, measured tokenizer constant symmetry).

---

## Critical checklist

| # | Item | Result |
|---|------|--------|
| 1 | HF `labels=input_ids` live path removed/unreachable | **PASS** |
| 2 | ART lazy call: one `train_sft`, LR=5e-6, receipt batch int, 288 order, no shuffle helpers | **PASS** |
| 3 | Trajectory adapter preserves content; no reward/GRPO; assistant mask via ART pin | **PASS** |
| 4 | LoRA r128/a64/d0.05/bias none/7 targets/4bit false; ART under RUN_ROOT | **PASS** (+low bias note) |
| 5 | Host asset gate: C15 tree/tokenizer/chat + simulator trees | **PASS** (`CORRECTED_C15_TOKENIZER_CHAT_TEMPLATE_GATED`) |
| 6 | ART identity dirty-safe (HEAD + critical file hashes) | **PASS** |
| 7 | Dual venv identity (path+binary+pyvenv+pkg FP); legacy fails | **PASS** (+medium: measure at phase gate, not cpu-preflight) |
| 8 | Split shell order + timeouts 1.5h/4h/5.5h; fail stops eval; residual trap | **PASS** |
| 9 | Finalizer: `sft_executed` & `k8_executed`, 3520, no C15 probe | **PASS** |
| 10 | 14 digests + tests/ruff/mypy | **PASS** (67 focused tests) |
| 11 | Batch size recommendation | **2** (owner pin required) |
| 12 | Proportionality | **PASS** |

---

## Findings

### F-ART-01 — medium — cpu-preflight does not live-measure dual interpreter fingerprints

`cpu_preflight` requires dual identity blocks and checks path pins + SHA shape only. Live `measure_interpreter_identity` / package fingerprint runs in `gate_runtime_before_phase` for train and eval **before** model/backend import.

**Science impact:** Not a silent bypass. **Remediation:** optionally measure both venvs inside cpu-preflight when paths exist so drift fails before launch approval is spent.

### F-ART-02 — low — InternalModelConfig bind is best-effort

Chat template and `load_in_4bit=False` use try/except and setattr without read-back assert. Mitigated by C15 `base_model` path, receipt pin, and host chat-template SHA gate.

**Remediation:** assert post-construction `load_in_4bit is False` and chat template bound.

### F-ART-03 — low — `dev.LoRAConfig` omits `bias='none'`

Dict path includes `bias=none`; LoRAConfig path does not. **Remediation:** pass `bias` when accepted.

### F-ART-04 — low — receipt validate thinner than train gate

`target_modules` and full ART source hash map enforced at train gate, not fully in `validate_owner_receipt`. **Remediation:** mirror train-gate checks into validate.

### F-ART-05 — low — measured tokenizer aggregate constant soft-path

Chat template hard-pinned on measure; tokenizer aggregate relies on receipt pin + receipt comparison. **Remediation:** hard-pin measured tokenizer to `bfeb2cd7…` under `require_constants`.

---

## Verdict labels (required)

| Label | Value |
|-------|--------|
| **Overall** | `READY_WITH_LOW_FINDINGS` |
| Corrected tokenizer gate | `PASS_CORRECTED_C15_TOKENIZER_AND_CHAT_TEMPLATE_GATED` |
| ART identity | `PASS_DIRTY_TREE_HASH_BOUND_NO_SOURCE_MUTATION` |
| Dual runtime | `PASS_SPLIT_ART_TRAIN_VLLM_EVAL_WITH_PHASE_GATES` |
| Batch size recommendation | **`2`** (explicit receipt int; no silent default) |

---

## Checks & hashes

- Frozen **14** packet digests: **MATCH** (composition `6aeb5299…`)
- Packet bundle SHA: `06dfef40d24a4ce4ffb1915ca37e35314e6c3be57b595b70dc30034c2d500abf`
- Focused tests: **67 passed** (`test_plan030_p3_t8_art_native`, `test_plan030_p3_t8_driver`, `test_plan030_p3_t6_packet`)
- Ruff: PASS on patched modules
- Scoped mypy: no errors in patched T8 modules
- Train timeout 5400s / eval 14400s / total 19800s
- ART HEAD pin: `e7606bf92e109981d9793c6e592d2c261253f11e`
- Corrected C15 chat template: `72b15a81c6358691d5af5ace9fbe845b5aa33cca921c2449d5f6a83c4ab3f4ee`
- Corrected C15 tokenizer: `bfeb2cd71b29cf06c381c988347a432f56bbae668d8bf8e2b58dec0f4345ae5f`

Module file SHAs match worker evidence `hashes.json` (see `review_report.json`).

---

## Exact owner-gate items

1. **OG-01** — Pin `training.batch_size` = **2** (recommended) or another explicit positive int on the receipt.  
2. **OG-02** — Live-measure `train_interpreter_identity` under ART `.venv` (path + binary + pyvenv.cfg + package fingerprint).  
3. **OG-03** — Live-measure `eval_interpreter_identity` under `vllm_runtime/.venv` the same way.  
4. **OG-04** — Confirm ART dirty-tree critical source hashes still match audit pins; **do not** edit ART.  
5. **OG-05** — Confirm host C15/simulator trees still match corrected pins.  
6. **OG-06** — New empty absolute `RUN_ROOT` + exact receipt SHA; clean implementation commit when ready to execute.  
7. **OG-07** — Separate `OWNER_APPROVAL` then `LAUNCH_APPROVAL`; no CUDA/SFT/K8 until then.  
8. **OG-08** (optional ack) — batch=2 ⇒ 144 ART steps vs historical LF effective-batch-16 dynamics.

---

## Governance

Review wrote **only** this additive artifact. No code edits, remote mutation, receipt approval, CUDA/model/SFT/K8/provider, commit, or push.

Governance red lines (fail-closed, owner-gated compute, git owner-confirm/no push, additive docs, generalization floor, same-policy comparison, bounded recovery) observed for this review boundary.
