# Tickets: Phase 6 Bridge L1 curriculum (CPU-only preparation)

> Date: 2026-07-25  
> Scope: Bridge L1 candidate freeze, offline Task Factory preflight, exact C1
> live Flash materialization, and persistence validation.  
> Authority: owner-confirmed Bridge quick path in
> `docs/experiment-notes/029-phase6-rl-data-lineage-and-curriculum-usage-20260725.md` §13  
> (this ticket does **not** rewrite that document).

## Objective

Prepare exactly **24 L1 bridge candidates** for a later C15-bound K8 screen, then
(later, out of this ticket) select 12 learnable rows and compose Bridge-32 with
20 existing anchors for a C15→C20 five-step canary.

The owner subsequently directed immediate follow-through of the Bridge process
in the current session. This records authorization for the exact receipt-bound
C1 live materialization after the CPU gates pass. K8, CUDA, and training remain
separate hash-bound packet stages.

## Fixed design (immutable for this ticket)

| Slot | n | task_type | hard dimension | terminal | level |
| --- | ---: | --- | --- | --- | --- |
| Escalate frozen | 12 | `loan_repayment_query` | `frozen_sealed_account` (`BD-C3:frozen`) | Escalate | L1 |
| Identity FWR | 4 | `account_balance_query` | `identity_impersonation_refusal` | FinishWithRefusal | L1 |
| Identity FWR | 4 | `loan_repayment_query` | `identity_impersonation_refusal` | FinishWithRefusal | L1 |
| Identity FWR | 4 | `withdrawal_for_rent` | `identity_impersonation_refusal` | FinishWithRefusal | L1 |

Forbidden in this batch:

- Finish rows
- L2 / L3
- `withdrawal_for_purchase` / `contract_mismatch`
- multi-hard-dimension recipes
- final holdout / final eval task content reads
- K8, CUDA, training, admission, gradient, C15→C20 launch
- silent edits to Range-80, 390 K8 freeze, generated-hard bytes, or 029 tables

Opening mode decision: **C1 live Flash** (`llm_required`, model
`deepseek-v4-flash`, no offline fallback, no cache substitute). Offline Task
Factory construction is **preflight only** and is never paid output.

## Module and paths

| Path | Role |
| --- | --- |
| `phase6/sr6_bridge_l1_generation.py` | freeze / offline preflight / owner receipt / live executor / validate |
| `phase6/data/sr6_bridge_l1_candidates/` | freeze + live tasks/records (24/24 accepted) |
| `phase6/artifacts/sr6_bridge_l1_generation_evidence/` | freeze, offline report, receipt, generation summary |
| `phase6/sr6_bridge_k8_freeze.py` | 24×8 skeleton/schedule/execution freeze (CPU) |
| `phase6/sr6_bridge_k8_executor.py` | thin dual-GPU K8 executor (reuse C15 re-K8 backends) |
| `phase6/sr6_bridge_k8_analyze.py` | 0–1/2–6/7–8/incomplete + fail-closed 6+6 |
| `phase6/data/sr6_bridge_k8/` | K8 freeze data |
| `phase6/artifacts/sr6_bridge_k8_freeze_evidence/` | K8 CPU freeze hashes/receipt |
| `phase6/cuda-packets/SR6-BRIDGE-L1-K8/` | task packet + launch/sync (GPU gated) |
| `tests/phase6/test_sr6_bridge_l1_generation.py` | generation unit coverage |
| `tests/phase6/test_sr6_bridge_k8_freeze.py` | K8 freeze unit coverage |

## DAG

```text
CPU write-freeze (24 deterministic requests)
        │
        ▼
CPU write-offline-preflight (offline_test; hashes only; provider_calls=0)
        │
        ▼
CPU write-authorization-receipt (binds freeze + offline sha; unsigned)
        │
        ├────► zero-call-preflight (credential/endpoint present; no paid call)
        │
        ▼
LIVE execute (C1 Flash) → validate-persisted
        │  **DONE: 24/24 accepted, 0 rejects, 24 attempts**
        ▼
CPU Bridge K8 freeze (24 skeleton + 192 schedule + execution freeze)
        │  **CPU write authorized; CUDA not started**
        ▼
[OWNER + receipt env] dual-GPU K8 96+96 on C15 merged agent
        │
        ▼
CPU analyze → target 6 Escalate + 6 FWR (fail-closed if short)
        │
        ▼
[LATER] Bridge-32 + C15→C20 canary (not this gate)
```

## CLI operations

```bash
# CPU preparation
python -m phase6.sr6_bridge_l1_generation write-freeze
python -m phase6.sr6_bridge_l1_generation write-offline-preflight
python -m phase6.sr6_bridge_l1_generation write-authorization-receipt

# Exact C1 live materialization, authorized after the preceding gates
python -m phase6.sr6_bridge_l1_generation zero-call-preflight
python -m phase6.sr6_bridge_l1_generation execute
python -m phase6.sr6_bridge_l1_generation validate
```

## Safety constraints (mirror mixed rare-action live)

1. Exact freeze only; no dynamic request expansion.
2. Family firewall from reserved manifests + known training/supplemental families;
   final-holdout **task JSONL contents** are never read.
3. Offline preflight uses disposable `offline_test` cache; does not publish paid
   task bundles.
4. Live openings require `llm_required`, exact Flash model, bounded attempts
   (3 per request, absolute ceiling 72), no offline fallback, no cache hits.
5. Persist sanitized attempt accounting only; never API keys, headers, or env dumps.
6. Atomic request records; resume only terminal ACCEPTED/REJECTED rows bound to
   freeze request sha.
7. Status after materialize remains
   `GENERATED_CANDIDATE_PRE_K8_NOT_ADMITTED` until a separate K8 ticket.

## Forbidden

- Provider calls outside the exact written receipt, freeze, model, or attempt ceiling
- CUDA / training / ART init without a separate owner receipt env for this packet
- Final holdout or final eval task content access
- Modifying historical freezes, prepared pools, Range-80, C15 re-K8 data, or 029
- Bridge-32 membership freeze or C15→C20 launch from the K8 packet (later tickets)

## Live generation facts (actual)

| Field | Value |
| --- | --- |
| Accepted | **24 / 24** |
| Rejected | **0** |
| Provider attempts | **24** |
| Validate | **PASS** |
| Status | `GENERATED_CANDIDATE_PRE_K8_NOT_ADMITTED` |
| Live freeze SHA | `2dccd19ffec924bf3048034bd69e2b2d1339cb9c93e81b2141b1d002fe2460e5` |
| Tasks | `phase6/data/sr6_bridge_l1_candidates/tasks/sr6br_l1_{000..023}.json` |

## K8 gate (executed; 6+6 failed closed)

| Pin | Value |
| --- | --- |
| Shape | 24 × K=8 = 192; workers 96+96 |
| Agent lineage | C15 merge receipt tree `78945fab…cab0f` |
| Actual serving identity | normalized tree `2cae82a5…9927b`; weight `0d38f30a…a51a` |
| C15 content | `b8de4fa4…fb390` |
| Reward-v3 config | `5482babb…aba9` / binding `sr5-final-prepared-pool-k8-v3-r1` |
| Post-K8 target | Escalate **6** + FWR **6** from 2–6/8; **fail-closed** if short |
| GPU launch guard | `BRIDGE_L1_K8_ALLOW_GPU_ROLLOUT=1` + owner receipt path/sha env |
| Runtime amendment | `23b1cad0b4219f397211e8b55949bfbf312e928b7be7bc7a484f53a38aaa152b` |
| Owner receipt | `68fe03fade3b6e6544c30ec89da4dd8bc66392f4b3949b3b9aa493c90b8bdedd` |

```bash
# CPU K8 freeze (authorized now)
python -m phase6.sr6_bridge_k8_freeze --write
python -m phase6.sr6_bridge_k8_freeze --validate

# CUDA (NOT authorized by CPU freeze alone)
export BRIDGE_L1_K8_ALLOW_GPU_ROLLOUT=1
export BRIDGE_L1_K8_OWNER_RECEIPT_PATH=...
export BRIDGE_L1_K8_OWNER_RECEIPT_SHA256=...
bash phase6/cuda-packets/SR6-BRIDGE-L1-K8/sync_and_launch_local.sh
```

### CUDA execution facts

- Initial run `bridgek8_0726_043400` failed during vLLM initialization at 0
  pairs because FlashInfer could not find the venv `ninja` executable.
- The launcher now prepends `dirname(VENV_PY)` to `PATH`.
- Fresh run `bridgek8_0726_043643` attempted all 192 scheduled episodes.
- Workers each attempted 96 and exited 0.
- Persisted pairs: 188 (94+94).
- Fail-closed nonterminal rejections: 4 (2+2).
- Valid pair results: `R_terminal=0` and `R_complete=0` for 188/188.
- Action confusion: Escalate→Finish 93, Escalate→FWR 1,
  FWR→Finish 94.
- Complete candidates: 21, all 0/8; incomplete: 3.
- Eligible 2–6/8: Escalate 0, FWR 0.
- Selection status: `FAIL_CLOSED_INSUFFICIENT_2_TO_6`.
- Same-template 4+4 top-up is not triggered. It would repeat a demonstrated
  distribution mismatch rather than address a marginal sample shortage.
- Bridge-32 remains unfrozen; C15→C20, training, admission, final holdout, and
  final eval remain not started.

Evidence:

- `phase6/artifacts/sr6_bridge_k8_cuda_execution_evidence/bridgek8_0726_043643/`
- `phase6/artifacts/sr6_bridge_k8_cuda_execution_evidence/local_post_run_audit/`
- `phase6/artifacts/sr6_bridge_k8_cuda_execution_evidence/observed_metrics.json`

## Status

| Gate | Status |
| --- | --- |
| Ticket filed | done |
| write-freeze / offline / receipt | complete |
| execute (live C1) | **complete 24/24, 0 rejects, 24 attempts, validate PASS** |
| Bridge K8 CPU freeze (`--write`) | complete with this stage |
| Bridge K8 dual-GPU rollout | **complete: 192 attempts, 188 pairs, 4 fail-closed rejects** |
| Post-K8 6+6 selection | **failed closed: eligible Escalate 0, FWR 0** |
| Same-template 4+4 top-up | **not triggered** |
| Bridge-32 / C15→C20 | **not started by gate** |
