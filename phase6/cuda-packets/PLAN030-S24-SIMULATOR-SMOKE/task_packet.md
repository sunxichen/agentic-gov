# PLAN030 S2.4 Simulator Smoke — owner-gated packet

## Authorization status

**NO CURRENT AUTHORIZATION.** This is a CPU preparation packet only. It must not
start a simulator, load a model, use GPU/CUDA/K8, call an external provider,
run a free-rollout, train, admit data, or perform simulator retraining. There is no simulator retraining authorization.

The frozen schedule contains exactly 20 train-only S2-min FWR tasks: five each
from `third_party`, `contract_not_filed`, `cooldown`, and `no_active_loan`.
Execution, if later authorized, is exactly one new episode per frozen task.

## Required execution gate

A real deployment adapter may be called only after all of these agree:

1. Explicit CLI acknowledgement: `--i-have-owner-approval`.
2. Environment gate: `PLAN030_S24_SIMULATOR_SMOKE_OWNER_APPROVAL=1`.
3. A written approval receipt with status
   `OWNER_APPROVED_PLAN030_S24_SIMULATOR_SMOKE`.
4. A caller-supplied exact approval-receipt SHA-256 matching the receipt file.
5. Exact current **clean** Git commit, launch packet SHA-256, freeze contract
   SHA-256, exact task count `20`, model identity, simulator identity, and scope
   `ONE_FROZEN_EPISODE_PER_SELECTED_TASK_NO_TRAINING_NO_ADMISSION`.

Flags and environment variables are necessary but insufficient. The receipt is
an identity declaration only: it **must not include token, key, password,
secret, or credential contents**, and scripts must not echo those contents.

Every authorized deployment adapter must also receive an owner-supplied,
real-directory `ARTIFACT_ROOT`. It must call the executor materialization
interface, which atomically creates one canonical
`episodes/<frozen-episode-id>/transcript.json` and
`episodes/<frozen-episode-id>/structured_evidence.json` pair. Existing or
symlinked artifact paths are a hard failure; adapters may not provide their own
references, hashes, derived evidence, provider totals, or leakage verdicts.

`sync_and_preflight.sh` defaults to a safe, exact-input `rsync` to
`REMOTE_HOST:$REMOTE_REPO`, where `REMOTE_REPO` defaults to
`/root/autodl-tmp/agentic-gov`; it never runs a remote command in that mode.
Its gated `--remote-preflight` route requires the same acknowledgement,
environment gate, caller receipt SHA-256, identities, and a remote receipt. It
checks the exact same remote checkout path and exact commit before CPU
preflight, then stops. The launcher also stops after CPU preflight; no
deployment adapter is shipped in this packet.

## Expected CPU artifacts

- Freeze: `phase6/data/plan030_s24_simulator_smoke/smoke_freeze.json`
  (contract SHA-256: `eed412de73392dd1c51855c927a5566313b7481db66f5e8e2707f85bf0bc8574`;
  file SHA-256: `fe78e06a30bdb73c505fbcd8723d73280b3c38f41c06c70b1b63e642d3b9953c`)
- Schedule: `phase6/data/plan030_s24_simulator_smoke/smoke_schedule.jsonl`
  (SHA-256: `4b86372bf672b61b80ca3e99ebec6d94e0d5230c14dcd4eb676cff26f52f8a79`)
- Freeze receipt: `phase6/artifacts/plan030_s24_simulator_smoke_freeze_evidence/cpu_freeze_receipt.json`
  (SHA-256: `603fe4f0c46ee5eb16b71218a10ac75f035e617bcc266222bdb3ed5ff1fcf05b`)
- Launch packet SHA-256: `49bac418f8b788d1af841672ff1a9ef3051682859f7a5ead8b358e926b101126`
- Sync packet SHA-256: `82e18af36722d03ef78945ebe0cca431d7c05277771f5342964a1a7f5ce8a157`
- Executor: `phase6.plan030_s24_simulator_smoke_executor`
- Strict report validator: `phase6.plan030_s24_simulator_smoke_report`

## Runtime success contract (future owner-gated execution)

The canonical transcript has exact frozen episode/task/source identities and a
consecutive event list. Its closed event types are `assistant_text`,
`simulator_text`, `tool_call`, `tool_result`, `provider_call`,
`provider_fallback`, and final `terminal`; a tool result retains its sequence,
tool, status, code, and payload. The structured-evidence artifact is derived
only from canonical transcript bytes plus the exact canonical frozen source
task. It records the complete tool-result ledger, first exact golden refusal
observation, provider counts, terminal, and hidden-truth matches as only a
literal SHA-256 plus source JSON path—never the hidden value itself.

Each retained episode summary binds its frozen identities, transcript/evidence
repo-run-relative references and SHA-256 values, and commit/freeze/packet/
caller-supplied approval-receipt SHA-256/model/simulator identities. The strict
validator independently opens bounded, nonsymlinked files; verifies canonical
bytes and SHA-256 values; safely resolves and hashes the frozen source; then
recomputes every summary fact. Run it after any future adapter writes its JSONL:

```bash
python -m phase6.plan030_s24_simulator_smoke_report \
  --freeze phase6/data/plan030_s24_simulator_smoke/smoke_freeze.json \
  --episodes "$ARTIFACT_ROOT/episodes.jsonl" \
  --artifact-root "$ARTIFACT_ROOT" \
  --output "$ARTIFACT_ROOT/strict_report.json"
```

Aggregate success is true only when all 20 scheduled episodes are complete;
all have zero fallback and external calls; no hidden truth appears before a
structured observation; required structured refusal evidence is observed; and
observed terminal equals golden terminal. Invalid or unscheduled tasks never
enter the primary summary.

If the simulator leaks hidden truth, follow Plan 030 decision 7: return the
failure through the structured evidence channel with transcript and leakage
evidence. **Do not retrain the simulator.** Stop after the CPU report.

## Owner-adjudicated scope

The Stage P1 board describes a natural-impersonation design question for S2.3
and separately requires S2.4 to select all four FWR families. If other Plan 030
prose is read as “natural-assistance-only,” that conflicts with this explicit
four-family S2.4 task.

On 2026-07-27 the owner confirmed this packet's existing four-family scope:
`third_party`, `contract_not_filed`, `cooldown`, and `no_active_loan`, five
tasks each. Natural-assistance-only is not the scope of this packet. This
decision does not authorize smoke execution. Canonical evidence:
`phase6/artifacts/plan030_stage_p1_owner_decisions/owner_decisions.json`.
