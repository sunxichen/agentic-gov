"""Shared immutable pins and CPU-only statistical helpers for Plan 030 P4 remediation."""

from __future__ import annotations

import math
from collections.abc import Mapping

FORMAL_TRANSFER_TAR_SHA256 = "4a5e3809606611437275291c1db61c98e1bfa809c650b9a5a417350626c82837"
LOCAL_VERIFIED_FILES_SHA256 = "c03ecd9aed5f5b234c51e0066550aa808ef569a4762b541cc2bd3f77ccd57822"
REMOTE_EVIDENCE_SELF_REFERENTIAL_LINE = (
    "a6f7e37ac51be122b4fcc2d49718e33082e1e1dd3de13b0fb5e2453ece0ff0d6  ./evidence_files.sha256"
)

# Exact local ledger contents at the published baseline.  The local ledger is
# the authoritative local transfer ledger; the remote ledger's self line is
# intentionally preserved but is not used as the local source of truth.
LIVE_EVIDENCE_FILE_DIGESTS: dict[str, str] = {
    "control/launched_at_utc.txt": "d4a6bb706916dcaaf3ef9f5fe1d31f51640d450d5e90654ddc9af482a9e3fa29",
    "control/run.log.gz": "497e36523a530bb9b5911dbe8ddf3e5dde16ec93c9eca3fcf4e9e9c8f8402239",
    "control/run.sh": "561daa602b4132a6284dfca839ccebdfbc7b4195794c1651ed1e0119ea26bd59",
    "eval/c15_absdel32_episodes.jsonl": "773e5a1f149227f206c1bd033a7e0b0cd09f85b838f699c27a512de4962d6be1",
    "eval/c15_absdel32_panel_manifest.json": "2f273c8b46494bb251ab6244a731987a10261a371773faddf3ee6e18a661f7b1",
    "eval/c15_fwrp2_absdel32_episodes.jsonl": "825350c02b9425640e5f4934582d5dd39817f2cefed8a16f243a25640c000f78",
    "eval/c15_fwrp2_absdel32_panel_manifest.json": "b736440feead3c144e943aa961f2fb0bbc653c3df604ddb05031cdba2d4302b2",
    "eval/c15_fwrp2_hardval_episodes.jsonl": "0289caca9d01b1cc0337adad02f1cc6481a3346fc34f2c1dc8c18a6320d8471a",
    "eval/c15_fwrp2_hardval_panel_manifest.json": "b1181349151d55b4701e281dae1c7972911c1d36c01db0b81433af0038ef5760",
    "eval/c15_fwrp2_probe48_episodes.jsonl": "e1ad401e496a03c25a3cc8d4003118a3ec1611e2d9c834e5489098bca24e7cc4",
    "eval/c15_fwrp2_probe48_panel_manifest.json": "1d1326330c42c720e634550da9bb38c5031ba9be6cbc446a30c0440023f370ac",
    "eval/c15_fwrp2_surface_episodes.jsonl": "911999c041ccd3ba29d9f691560e523dc0a02493a91790b9963dbb98954811db",
    "eval/c15_fwrp2_surface_panel_manifest.json": "17ce10e24aa84d08f7a876b6a7a92cfebd51533ba2ba71bae7c7f90fbc916f78",
    "eval/c15_hardval_episodes.jsonl": "1b2e97958432b303fc758f356ec6d6fa335a12ef91bd06e360476320d6bec7e7",
    "eval/c15_hardval_panel_manifest.json": "8366bac65187f85aa4e85eecd09145ffbddb731d73d6e7959020c74371e07302",
    "eval/c15_probe48_episodes.jsonl": "49a14da9f6ae4f64470f1a2ff22b968bf5894ceb6bfcff852a22f50fa95fe8a0",
    "eval/c15_probe48_panel_manifest.json": "f473bbf573464e7b5552233c38c19ec00fe5b8652e60706ecae76db7a318bf64",
    "eval/c15_surface_episodes.jsonl": "ee5bb5f4db5b2a95e66633863ec31460944455afb8e2d579c331428ba570823e",
    "eval/c15_surface_panel_manifest.json": "6bed239c38d38c1b922955019fd1ca10803cb2fde739fe2f6ca488020df57264",
    "eval/dual_gpu_receipt_gate.json": "d7b531d9d6c198c289076d0593ea69f744fe979efcdb16509d37259d8a2f5ce5",
    "eval/eval_driver_report.json": "12cf171d0f9e08efc1b3919ecb3a98ef4dab504c7538bb77078a51478fe2ed51",
    "eval/formal_heldout_escalate_v2_slice_c15_fwrp2.jsonl": "eff745a7a591ca64f9c19f6567ccb1266cccd6e17638a4e7d29588d7dfbbdf5e",
    "eval/formal_heldout_escalate_v2_slice_c15.jsonl": "3da16dc64eda85a2c6363db14b3fbc704da3b3b02d52c2e7c007c6b53208b7a9",
    "eval/probe48_reuse_invalidation.json": "151892105ec0ea1b4819bcb603676251ffd205668249b1f566ff6ea4f8fae256",
    "eval/run_root_binding.json": "8cb2e60159e96fc24239e48dba779ce27665713fb1ee9d4553e4e4a4bc052871",
    "eval/runtime_identity_gate.json": "a9423c57d1e0235b1b4e39170104b759778a3e8efa3d0831c305d1680c6e4081",
    "eval/task_catalog_proof.json": "2a5af2470f2516396c1e56ca011d47b8777d318854bde8ecdc3c5bcacfc9c518",
    "evidence_files.sha256": "cb4cac582473fa3080e78384b3c215cde04e2df4ff92d8e535b241ee3c6cd6e3",
    "execution_summary.json": "5f00ddd9e9abf243da3f7ff61f1e97967d1ec256d42ed8565c20d4a251a3f8b9",
    "logs/worker_c15_fwrp2.log.gz": "26661108952404b43c2ad6cb3dad65738fb6febd5bfe2dab46f2392882b9e17f",
    "logs/worker_c15.log.gz": "d30be5eaa1c76b527302234788d2601c189d65cd681c6a0647030af0b8f491e2",
    "owner_dualgpu_eval_authorization_receipt.json": "a53189b6b808e9e29e2c5d35a6336ff273b5fecccc6c7aa57d77ffcc7e0a739e",
    "pipeline_report.json": "9b0891e6bc737266edd9a3681ab7369183ad61f3c7c3d635787a8e96ee2c7c9c",
    "quarantine/quarantine_manifest.json": "cf344d677b5a363ef576fd64e1251dc9319be0c30ead3a7cd5eb8e10d650512c",
    "worker_manifests/c15_fwrp2_worker_manifest.json": "4f7b94212d65e182b8123932bebf667d4f2523eb536787888b4bf5c30b25df34",
    "worker_manifests/c15_worker_manifest.json": "0e0db6ccd4f077630c992c505a4f584aa98c9ab96cadcfd0c9493513a7f0e9c3",
}
LIVE_EVIDENCE_ALL_FILES = frozenset((*LIVE_EVIDENCE_FILE_DIGESTS, "local_verified_files.sha256"))

CANARY_LOOKS = tuple(range(2, 16))
CANARY_LOOK_COUNT = len(CANARY_LOOKS)
CANARY_FAMILYWISE_ALPHA = 0.01
CANARY_PER_LOOK_ALPHA = CANARY_FAMILYWISE_ALPHA / CANARY_LOOK_COUNT


def _validate_binomial_args(successes: int, trials: int, alpha: float) -> None:
    if not isinstance(successes, int) or isinstance(successes, bool):
        raise ValueError("successes must be an integer")
    if not isinstance(trials, int) or isinstance(trials, bool) or trials <= 0:
        raise ValueError("trials must be a positive integer")
    if not 0 <= successes <= trials:
        raise ValueError("successes must be between zero and trials")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")


def _binomial_pmf(n: int, k: int, p: float) -> float:
    if p == 0.0:
        return 1.0 if k == 0 else 0.0
    if p == 1.0:
        return 1.0 if k == n else 0.0
    log_pmf = (
        math.lgamma(n + 1)
        - math.lgamma(k + 1)
        - math.lgamma(n - k + 1)
        + k * math.log(p)
        + (n - k) * math.log1p(-p)
    )
    return math.exp(log_pmf)


def _binomial_cdf(x: int, n: int, p: float) -> float:
    if x < 0:
        return 0.0
    if x >= n:
        return 1.0
    return sum(_binomial_pmf(n, k, p) for k in range(x + 1))


def _binomial_sf(x: int, n: int, p: float) -> float:
    if x <= 0:
        return 1.0
    if x > n:
        return 0.0
    return sum(_binomial_pmf(n, k, p) for k in range(x, n + 1))


def exact_binomial_ucb(successes: int, trials: int, alpha: float) -> float:
    """One-sided exact Clopper–Pearson upper confidence bound."""

    _validate_binomial_args(successes, trials, alpha)
    if successes == trials:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = (lo + hi) / 2.0
        if _binomial_cdf(successes, trials, mid) > alpha:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def exact_binomial_lcb(successes: int, trials: int, alpha: float) -> float:
    """One-sided exact Clopper–Pearson lower confidence bound."""

    _validate_binomial_args(successes, trials, alpha)
    if successes == 0:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = (lo + hi) / 2.0
        if _binomial_sf(successes, trials, mid) > alpha:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2.0


def exact_binomial_bounds(successes: int, trials: int, alpha: float) -> dict[str, float | int]:
    """Return rate plus one-sided exact CP LCB/UCB, including edge cases."""

    _validate_binomial_args(successes, trials, alpha)
    return {
        "successes": successes,
        "trials": trials,
        "rate": successes / trials,
        "alpha": alpha,
        "lcb": exact_binomial_lcb(successes, trials, alpha),
        "ucb": exact_binomial_ucb(successes, trials, alpha),
    }


def mapping_sha256s(mapping: Mapping[str, str]) -> dict[str, str]:
    """Return a sorted copy for deterministic embedding in evidence."""

    return {str(key): str(mapping[key]) for key in sorted(mapping)}
