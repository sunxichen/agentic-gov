# F1-V exact commands

## Preflight ART baseline
```bash
cd /root/autodl-tmp/src/OpenPipe-ART-main
test "$(git rev-parse HEAD)" = e7606bf92e109981d9793c6e592d2c261253f11e
test "$(git rev-parse HEAD:src/art/loss.py)" = 99719be19909ec49f6d8f916e68f24443fa15bd8
.venv/bin/python -c 'from importlib.metadata import version; assert version("openpipe-art") == "0.5.18"'
git apply --reverse --check /root/agentic-gov/patches/art/phase6-cispo-drift-telemetry.patch
git apply --reverse --check /root/agentic-gov/patches/art/phase6-tier0-grad-guard.patch
test "$(git hash-object src/art/loss.py)" = 7096a656f19f4cfd934af98d4b4df05f8be0476b
test "$(git hash-object src/art/unsloth/train.py)" = 6b06d93ee340c2bd29fd89928f06ea4997ff3cf5
git apply --check /root/agentic-gov/patches/art/phase6-s3r2-loss-norm-floor.patch
git apply /root/agentic-gov/patches/art/phase6-s3r2-loss-norm-floor.patch
test "$(git hash-object src/art/loss.py)" = 935b2787be23af6e213a459b3ae509a0157bf9ca
```

## Arm OFF (floor disabled)
```bash
bash /root/autodl-tmp/agentic-gov-runs/s3r2_f1v_gradnorm_ab_20260717_030920/launch_arm.sh off
```

## Arm ON (floor enabled, N=512 candidate; retune N if needed)
```bash
bash /root/autodl-tmp/agentic-gov-runs/s3r2_f1v_gradnorm_ab_20260717_030920/launch_arm.sh on 512
# retune examples (only if ON fails acceptance while OFF reproduces spike):
# bash /root/autodl-tmp/agentic-gov-runs/s3r2_f1v_gradnorm_ab_20260717_030920/launch_arm.sh on 1024
# bash /root/autodl-tmp/agentic-gov-runs/s3r2_f1v_gradnorm_ab_20260717_030920/launch_arm.sh on 2048
```

## Forced tasks (K=8 each)
- adv_identity_impersonation_027 (target adv family)
- stage_d_p3_main_main_DC-28_000177 (normal control)
- hard_v1_bank_not_linked_loan_repayment_query_0050 (normal/hard control)
- stage_d_p0_calibration_main_DC-16_000105 (normal control)

## Scientific acceptance path (T4-R step-14 trajectory replay)

```bash
export PATH=/root/autodl-tmp/src/OpenPipe-ART-main/vllm_runtime/.venv/bin:$PATH
export TMPDIR=/tmp/f1v_ro  # short path for ZMQ
export CUDA_VISIBLE_DEVICES=0
export F1V_ARM=off PHASE6_LOSS_NORM_FLOOR=0
# ... then ON retunes:
export F1V_ARM=on PHASE6_LOSS_NORM_FLOOR=1 PHASE6_LOSS_NORM_N=512   # residual spike
export F1V_ARM=on PHASE6_LOSS_NORM_FLOOR=1 PHASE6_LOSS_NORM_N=2048  # max 2.22
export F1V_ARM=on PHASE6_LOSS_NORM_FLOOR=1 PHASE6_LOSS_NORM_N=4096  # target passed; later rejected for control suppression
export F1V_ARM=on PHASE6_LOSS_NORM_FLOOR=1 PHASE6_LOSS_NORM_N=2560  # final accepted value
python /root/autodl-tmp/agentic-gov-runs/s3r2_f1v_gradnorm_ab_20260717_030920/f1v_replay_train.py
```

## Live contract path (serving/sampling; 027 zero-variance dropped)

```bash
bash .../launch_arm.sh off
```
