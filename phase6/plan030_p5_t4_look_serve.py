"""P5-T4 W3 look-serve: 0100 ART adapter → dense merge lineage (CPU-only).

Freeze how the E1 ART checkpoint ``0100`` (a LoRA adapter tree, *not* a dense
HF checkpoint) becomes the dense weights served on GPU1 (dense vLLM only):

    ART adapter tree (0100)
        → measure adapter tree sha (GPU window; unmeasured here)
        → offline PEFT merge into the *exact* dense base ckpt720
        → measure dense tree sha
        → lineage receipt bound back to 0100 (freeze id + E1 receipt)

This lane is a pure CPU derivative.  It plans, gates, and receipts the merge;
it never runs a real merge, never loads the 4B model, never enables CUDA, and
never silently falls back to ckpt720.  Any path that would serve ckpt720 in
place of the merged derivative raises
``P5T4LookServeError("REFUSES_SILENT_FALLBACK_TO_CKPT720")``.

``atomic_hash_bound`` defaults to ``false`` and flips to ``true`` only after
all three real tree hashes (adapter / base / dense) are measured on the GPU
window and bound via :func:`bind_measured_hashes` (brief §2.4).

Scope guards: no W1 freeze files are touched; ``phase_look.py`` / launchers
belong to W2 and are not created here; no commit / push.

CLI::

    python -m phase6.plan030_p5_t4_look_serve plan
    python -m phase6.plan030_p5_t4_look_serve verify --receipt-path receipt.json
    python -m phase6.plan030_p5_t4_look_serve execute --allow-real-weights

Exit codes: 0 = pass; 1 = fail-closed refusal / invalid plan / verify failure.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from phase6.plan030_p3_t6_common import is_sha256

SCHEMA_VERSION = 1
PLAN_ID = "plan030_p5_t4_look_serve_merge_v1"
RECEIPT_ID = "plan030_p5_t4_look_serve_lineage_v1"
TASK_ID = "P5-T4"

# W1 freeze identity the lineage receipt must bind (brief §2.5).
FREEZE_ID = "p5-t4-e1-step100-devlook-v1"
FREEZE_SHA = "59c08f963d2f7c7c528a67a99346e67f9d1c139b6a869c546388067b3d70d7f8"

# E1 run facts (brief §2.1 / handoff 2026-08-13).
E1_RECEIPT = "2e3d16996f383831917f49fd863ddf5ccb122922a4b76413e009afd3999a5836"
E1_RUN_ROOT = "/root/autodl-tmp/agentic-gov-runs/p5-t4/2e3d16996f38-20260812T161331Z"
E1_RUN_ID = "2e3d16996f38-20260812T161331Z"
E1_RUN_NAME = f"agent-grpo-p5t4e1-{E1_RUN_ID}"
E1_CHECKPOINT = "0100"
# ART checkpoint layout follows the historical C15 pattern
# (.art/<package>/models/<run-name>/checkpoints/<ckpt>).  The package leaf is
# best-evidence and must be re-confirmed against the host at measurement time
# (the host is offline now, so the default is a plan path, not a measured pin).
ART_PACKAGE = "agentic-gov-phase6-grpo"
DEFAULT_ADAPTER_PATH = (
    f"{E1_RUN_ROOT}/.art/{ART_PACKAGE}/models/{E1_RUN_NAME}/checkpoints/{E1_CHECKPOINT}"
)
# Exact dense base (brief §2.2); C15-FWRP2 and live --enable-lora are not used.
DEFAULT_BASE_PATH = (
    "/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720"
)
DEFAULT_OUT_PATH = (
    "/root/autodl-tmp/checkpoints/agent_p5t4e1_merged/"
    f"{E1_RUN_ID}_ckpt{E1_CHECKPOINT}_merged_dense"
)

ENV_MERGE_EXECUTE = "PLAN030_P5_T4_LOOK_MERGE_EXECUTE"

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EVIDENCE_DIR = REPO_ROOT / "phase6/artifacts/plan030_p5_t4_look_evidence"
EVIDENCE_PLAN_FILENAME = "look_serve_cpu_plan.json"

REFUSES_SILENT_FALLBACK = "REFUSES_SILENT_FALLBACK_TO_CKPT720"
FAKE_DENSE_MARKER = "FAKE_DENSE_MERGE_CPU_LINEAGE_SMOKE"

# merge_api descriptions (brief §3.1): the receipt must describe the hook that
# actually ran.  fake_merge_dense keeps the CPU-smoke sentence (tests rely on
# it to state "no 4B load"); peft_merge_dense gets the real PEFT description.
FAKE_MERGE_API = (
    "fake_merge_dense (CPU lineage smoke; fake dense marker; never loads 4B)"
)
REAL_MERGE_API = (
    "peft.PeftModel.merge_and_unload (safe_serialization=True); "
    "offline; exact base ckpt720"
)

# Receipt fields required by brief §3.1 plus the fail-closed flags the receipt
# must carry.  Missing any of these makes verify_lineage fail closed.
REQUIRED_RECEIPT_FIELDS: tuple[str, ...] = (
    "schema_version",
    "receipt_id",
    "task_id",
    "purpose",
    "source_adapter_path",
    "source_adapter_tree_sha256",
    "base_ckpt720_path",
    "base_tree_sha256",
    "dense_out_path",
    "dense_tree_sha256",
    "freeze_id",
    "e1_receipt",
    "atomic_hash_bound",
    "fallback_to_ckpt720",
    "derivative_only",
    "not_a_trained_checkpoint",
    "enable_lora_serving_default",
    "merge_api",
    "measured_at_utc",
)


class P5T4LookServeError(RuntimeError):
    """Fail-closed plan / gate / lineage error for the 0100 merge-to-dense lane."""


def _utc() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _require_sha256(value: str, label: str) -> None:
    if not is_sha256(value):
        raise P5T4LookServeError(f"{label} must be 64-hex sha256, got {value!r}")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def tree_sha256(path: Path | str) -> str:
    """Stable directory content digest: sorted ``relpath\\0file-sha256\\n`` stream.

    The stream format matches ``plan030_p3_t6_common.tree_sha256`` and the sr6
    ``_sha256_tree_v1`` merge helper so GPU-window measurements stay consistent
    across the repo.  Missing, symlinked, non-directory, or empty trees raise
    (fail closed).
    """
    root = Path(path)
    if not root.exists() or root.is_symlink():
        raise P5T4LookServeError(f"tree root missing or symlink: {root}")
    if not root.is_dir():
        raise P5T4LookServeError(f"tree root must be a directory: {root}")
    records: list[tuple[str, str]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        for name in dirnames:
            candidate = Path(dirpath) / name
            if candidate.is_symlink():
                raise P5T4LookServeError(f"symlink forbidden in tree: {candidate}")
        for name in sorted(filenames):
            if name.startswith("."):
                continue
            full = Path(dirpath) / name
            if full.is_symlink():
                raise P5T4LookServeError(f"symlink forbidden in tree: {full}")
            if not full.is_file():
                continue
            rel = full.relative_to(root).as_posix()
            records.append((rel, _file_sha256(full)))
    if not records:
        raise P5T4LookServeError(f"empty tree refuses hashing: {root}")
    records.sort(key=lambda record: record[0])
    stream = b"".join(f"{rel}\0{digest}\n".encode() for rel, digest in records)
    return hashlib.sha256(stream).hexdigest()


def assert_not_ckpt720(path: Path | str, ckpt720_path: Path | str) -> None:
    """Fail closed when a merge/serving path normalizes onto the dense base."""
    if Path(path).resolve() == Path(ckpt720_path).resolve():
        raise P5T4LookServeError(REFUSES_SILENT_FALLBACK)


def _atomic_hash_bound(*hashes: str | None) -> bool:
    return all(h is not None for h in hashes)


def plan_merge(
    adapter_dir: Path | str,
    base_dir: Path | str,
    out_dir: Path | str,
    *,
    adapter_tree_sha256: str | None = None,
    base_tree_sha256: str | None = None,
    dense_tree_sha256: str | None = None,
    freeze_id: str = FREEZE_ID,
    e1_receipt: str = E1_RECEIPT,
) -> dict[str, Any]:
    """Pure planning for the 0100 → dense derivative; never runs a merge.

    Records the three paths, the expected merge API (peft ``merge_and_unload``
    or the repo's read-only helper), ``derivative_only=true`` and
    ``not_a_trained_checkpoint=true``.  Tree hashes are only filled when the
    caller has measured them (GPU window); defaults stay ``null`` and
    ``atomic_hash_bound=false``.
    """
    assert_not_ckpt720(out_dir, base_dir)
    assert_not_ckpt720(adapter_dir, base_dir)
    for label, value in (
        ("adapter_tree_sha256", adapter_tree_sha256),
        ("base_tree_sha256", base_tree_sha256),
        ("dense_tree_sha256", dense_tree_sha256),
    ):
        if value is not None:
            _require_sha256(value, label)
    return {
        "schema_version": SCHEMA_VERSION,
        "plan_id": PLAN_ID,
        "task_id": TASK_ID,
        "purpose": "0100 ART adapter tree → dense merge derivative for GPU1 dense vLLM serving",
        "derivative_only": True,
        "not_a_trained_checkpoint": True,
        "serving_topology": "GPU1_dense_vLLM_only",
        "enable_lora_serving_default": False,
        "adapter_dir": str(adapter_dir),
        "base_dir": str(base_dir),
        "dense_out_dir": str(out_dir),
        "source_adapter_tree_sha256": adapter_tree_sha256,
        "base_tree_sha256": base_tree_sha256,
        "dense_tree_sha256": dense_tree_sha256,
        "atomic_hash_bound": _atomic_hash_bound(
            adapter_tree_sha256, base_tree_sha256, dense_tree_sha256
        ),
        "fallback_to_ckpt720": False,
        "e1_receipt": e1_receipt,
        "freeze_id": freeze_id,
        "expected_merge_api": {
            "api": "peft.PeftModel.merge_and_unload",
            "safe_serialization": True,
            "offline": True,
            "repo_reference": (
                "phase6/sr6_c15_rek8_merge_checkpoint.py::merge "
                "(read-only CPU reference; historical C15 pair gate, not reused for P5-T4)"
            ),
            "enable_lora_serving": False,
            "cpu_lane_implementation": "fake_merge_dense (fake dirs / mock only, never loads 4B)",
        },
        "expected_command_hint": (
            "GPU window: measure tree shas → PEFT merge_and_unload into exact "
            "base ckpt720 (no fallback) → safe_serialization save → measure "
            "dense tree → bind_measured_hashes + write_lineage_receipt"
        ),
    }


def fake_merge_dense(adapter_dir: Path | str, base_dir: Path | str, out_dir: Path | str) -> None:
    """Deterministic CPU mock of the offline merge (never loads weights).

    Writes a fake dense marker tree into ``out_dir``: ``adapter_config.json``
    (copied from the adapter when present), ``config.json`` (copied from the
    base when present), a fake weight file, and ``fake_dense_marker.json``.
    Content is fully deterministic so repeated runs hash identically.  Refuses
    to overwrite an existing out dir (mirrors the sr6 merge helper).
    """
    adapter = Path(adapter_dir)
    base = Path(base_dir)
    out = Path(out_dir)
    if out.exists():
        raise P5T4LookServeError(f"refusing to overwrite existing dense out dir: {out}")
    out.mkdir(parents=True, exist_ok=False)
    cfg_src = adapter / "adapter_config.json"
    if cfg_src.is_file() and not cfg_src.is_symlink():
        (out / "adapter_config.json").write_bytes(cfg_src.read_bytes())
    else:
        (out / "adapter_config.json").write_text(
            json.dumps(
                {"fake": True, "peft_version": "cpu-lineage-smoke", "r": 128},
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
    base_cfg = base / "config.json"
    if base_cfg.is_file() and not base_cfg.is_symlink():
        (out / "config.json").write_bytes(base_cfg.read_bytes())
    (out / "model.safetensors").write_bytes(
        b"fake dense weights for CPU lineage smoke - never served\n"
    )
    (out / "fake_dense_marker.json").write_text(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "fake_dense_merge": True,
                "marker": FAKE_DENSE_MARKER,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def peft_merge_dense(adapter_dir: Path | str, base_dir: Path | str, out_dir: Path | str) -> None:
    """Host-side PEFT merge of the 0100 adapter into exact ckpt720 (GPU window).

    No C15 pair-gate.  Refuses to overwrite ``out_dir``.  Never writes into
    the ckpt720 tree.
    """
    import tempfile

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    adapter = Path(adapter_dir)
    base = Path(base_dir)
    out = Path(out_dir)
    assert_not_ckpt720(out, base)
    assert_not_ckpt720(adapter, base)
    if out.exists():
        raise P5T4LookServeError(f"refusing to overwrite existing dense out dir: {out}")
    if not (adapter / "adapter_model.safetensors").is_file():
        raise P5T4LookServeError("adapter_model.safetensors missing")
    staging_parent = Path("/root/autodl-tmp/vt")
    staging_parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix="p5t4_look_merge_", dir=str(staging_parent)))
    try:
        model = AutoModelForCausalLM.from_pretrained(
            str(base),
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            low_cpu_mem_usage=True,
        )
        peft_model = PeftModel.from_pretrained(model, str(adapter))
        merged = peft_model.merge_and_unload()
        for name, param in merged.named_parameters():
            if not torch.isfinite(param.detach()).all():
                raise P5T4LookServeError(f"non-finite weights in {name}")
        merged.save_pretrained(str(stage), safe_serialization=True)
        for name in (
            "chat_template.jinja",
            "generation_config.json",
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "added_tokens.json",
            "vocab.json",
            "merges.txt",
        ):
            src = base / name
            if src.is_file() and not src.is_symlink():
                (stage / name).write_bytes(src.read_bytes())
        out.parent.mkdir(parents=True, exist_ok=True)
        stage.rename(out)
    except Exception:
        if stage.exists():
            import shutil

            shutil.rmtree(stage, ignore_errors=True)
        raise


def write_lineage_receipt(
    *,
    adapter_dir: Path | str,
    base_dir: Path | str,
    dense_out_dir: Path | str,
    adapter_tree_sha256: str | None = None,
    base_tree_sha256: str | None = None,
    dense_tree_sha256: str | None = None,
    freeze_id: str = FREEZE_ID,
    e1_receipt: str = E1_RECEIPT,
    merge_api: str = REAL_MERGE_API,
    receipt_path: Path | str | None = None,
    measured_at_utc: str | None = None,
) -> dict[str, Any]:
    """Build (and optionally persist) the 0100 → dense lineage receipt.

    Unmeasured tree hashes stay ``null`` and ``atomic_hash_bound`` stays
    ``false``; the GPU window later binds measured hashes via
    :func:`bind_measured_hashes`.  Writing is permissive — enforcement lives
    in :func:`verify_lineage`.
    """
    for label, value in (
        ("adapter_tree_sha256", adapter_tree_sha256),
        ("base_tree_sha256", base_tree_sha256),
        ("dense_tree_sha256", dense_tree_sha256),
    ):
        if value is not None:
            _require_sha256(value, label)
    receipt: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "receipt_id": RECEIPT_ID,
        "task_id": TASK_ID,
        "purpose": "0100 ART adapter → dense merge derivative lineage (GPU1 dense vLLM serving)",
        "source_adapter_path": str(adapter_dir),
        "source_adapter_tree_sha256": adapter_tree_sha256,
        "base_ckpt720_path": str(base_dir),
        "base_tree_sha256": base_tree_sha256,
        "dense_out_path": str(dense_out_dir),
        "dense_tree_sha256": dense_tree_sha256,
        "freeze_id": freeze_id,
        "e1_receipt": e1_receipt,
        "atomic_hash_bound": _atomic_hash_bound(
            adapter_tree_sha256, base_tree_sha256, dense_tree_sha256
        ),
        "fallback_to_ckpt720": False,
        "derivative_only": True,
        "not_a_trained_checkpoint": True,
        "enable_lora_serving_default": False,
        "merge_api": merge_api,
        "measured_at_utc": measured_at_utc or _utc(),
    }
    if receipt_path is not None:
        path = Path(receipt_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(receipt, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return receipt


def bind_measured_hashes(
    receipt: Mapping[str, Any],
    *,
    source_adapter_tree_sha256: str | None = None,
    base_tree_sha256: str | None = None,
    dense_tree_sha256: str | None = None,
    measured_at_utc: str | None = None,
) -> dict[str, Any]:
    """Return a new receipt with GPU-window measured tree hashes bound.

    ``atomic_hash_bound`` flips to ``true`` only once all three hashes are
    present (brief §2.4); missing shas keep it ``false``.
    """
    for label, value in (
        ("source_adapter_tree_sha256", source_adapter_tree_sha256),
        ("base_tree_sha256", base_tree_sha256),
        ("dense_tree_sha256", dense_tree_sha256),
    ):
        if value is not None:
            _require_sha256(value, label)
    updated = dict(receipt)
    updated["source_adapter_tree_sha256"] = source_adapter_tree_sha256
    updated["base_tree_sha256"] = base_tree_sha256
    updated["dense_tree_sha256"] = dense_tree_sha256
    updated["atomic_hash_bound"] = _atomic_hash_bound(
        source_adapter_tree_sha256, base_tree_sha256, dense_tree_sha256
    )
    if measured_at_utc is not None:
        updated["measured_at_utc"] = measured_at_utc
    return updated


def _merge_api_for_hook(hook: Callable[[Path, Path, Path], None]) -> str:
    """Return the ``merge_api`` description matching the hook that ran (brief §3.1).

    ``fake_merge_dense`` keeps the CPU-smoke sentence (tests rely on it to
    state that the 4B model was never loaded); ``peft_merge_dense`` gets the
    real PEFT description; a caller-supplied hook is matched by identity and
    by ``__name__`` (so aliased/wrapped stand-ins are recognized), and any
    other hook is described by its own ``__name__`` — never blanket-labelled
    fake.
    """
    if hook is fake_merge_dense:
        return FAKE_MERGE_API
    if hook is peft_merge_dense:
        return REAL_MERGE_API
    name = getattr(hook, "__name__", None)
    if name == "fake_merge_dense":
        return FAKE_MERGE_API
    if name == "peft_merge_dense":
        return REAL_MERGE_API
    return f"{name or '<anonymous>'} (custom merge hook)"


def execute_merge(
    adapter_dir: Path | str,
    base_dir: Path | str,
    out_dir: Path | str,
    *,
    allow_real_weights: bool = False,
    merge_hook: Callable[[Path, Path, Path], None] | None = None,
    merge_execute_env: str | int | None = None,
    receipt_path: Path | str | None = None,
) -> dict[str, Any]:
    """Gated fake/mock merge for the CPU lane (brief §3.1).

    Refuses unless ``PLAN030_P5_T4_LOOK_MERGE_EXECUTE=1`` **and**
    ``allow_real_weights=True``.  Without an explicit ``merge_hook`` the
    deterministic :func:`fake_merge_dense` runs (fake dense marker; never loads
    the 4B model).  Real 4B merges belong to the GPU window and are not
    implemented here — the default host paths do not exist on this CPU machine,
    so CLI execution fails closed locally.

    The returned receipt's ``merge_api`` describes the hook that actually ran:
    :func:`fake_merge_dense` keeps the CPU-smoke sentence,
    :func:`peft_merge_dense` / ``PLAN030_P5_T4_LOOK_REAL_MERGE=1`` get the real
    PEFT description, and a caller-supplied hook is described by its own name
    (brief §3.1).
    """
    env_value = (
        str(merge_execute_env)
        if merge_execute_env is not None
        else os.environ.get(ENV_MERGE_EXECUTE, "0")
    )
    if env_value != "1":
        raise P5T4LookServeError(
            f"REFUSES_MERGE_EXECUTE: {ENV_MERGE_EXECUTE} != 1 (got {env_value!r})"
        )
    if not allow_real_weights:
        raise P5T4LookServeError("REFUSES_MERGE_EXECUTE: allow_real_weights=False")
    adapter = Path(adapter_dir)
    base = Path(base_dir)
    out = Path(out_dir)
    assert_not_ckpt720(out, base)
    assert_not_ckpt720(adapter, base)
    if not (adapter.is_dir() and not adapter.is_symlink()):
        raise P5T4LookServeError(f"adapter dir missing or symlink: {adapter}")
    if not (base.is_dir() and not base.is_symlink()):
        raise P5T4LookServeError(f"base dir missing or symlink: {base}")
    if merge_hook is not None:
        hook = merge_hook
    elif os.environ.get("PLAN030_P5_T4_LOOK_REAL_MERGE", "0") == "1":
        hook = peft_merge_dense
    else:
        hook = fake_merge_dense
    hook(adapter, base, out)
    adapter_sha = tree_sha256(adapter)
    base_sha = tree_sha256(base)
    dense_sha = tree_sha256(out)
    return write_lineage_receipt(
        adapter_dir=adapter,
        base_dir=base,
        dense_out_dir=out,
        adapter_tree_sha256=adapter_sha,
        base_tree_sha256=base_sha,
        dense_tree_sha256=dense_sha,
        receipt_path=receipt_path,
        merge_api=_merge_api_for_hook(hook),
    )


def verify_lineage(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Fail-closed lineage verification (brief §3.1).

    Refuses when: a required field is missing; ``freeze_id`` does not match the
    W1 freeze identity; the E1 receipt does not match; ``fallback_to_ckpt720``
    is not ``false``; ``derivative_only`` is not ``true``; the dense out path
    or the source adapter path normalizes onto ckpt720; a present hash is not
    64-hex; or ``atomic_hash_bound=true`` while any tree hash is unmeasured.
    """
    missing = sorted(set(REQUIRED_RECEIPT_FIELDS) - set(receipt))
    if missing:
        raise P5T4LookServeError(f"lineage receipt missing fields: {missing}")
    if receipt["freeze_id"] != FREEZE_ID:
        raise P5T4LookServeError(
            f"freeze_id mismatch: got {receipt['freeze_id']!r}, want {FREEZE_ID!r}"
        )
    if receipt["e1_receipt"] != E1_RECEIPT:
        raise P5T4LookServeError("e1_receipt mismatch vs E1 run receipt")
    if receipt["fallback_to_ckpt720"] is not False:
        raise P5T4LookServeError("fallback_to_ckpt720 must be false")
    if receipt["derivative_only"] is not True:
        raise P5T4LookServeError("derivative_only must be true")
    if receipt["not_a_trained_checkpoint"] is not True:
        raise P5T4LookServeError("not_a_trained_checkpoint must be true")
    assert_not_ckpt720(str(receipt["dense_out_path"]), str(receipt["base_ckpt720_path"]))
    assert_not_ckpt720(str(receipt["source_adapter_path"]), str(receipt["base_ckpt720_path"]))
    hashes: list[tuple[str, Any]] = [
        ("source_adapter_tree_sha256", receipt["source_adapter_tree_sha256"]),
        ("base_tree_sha256", receipt["base_tree_sha256"]),
        ("dense_tree_sha256", receipt["dense_tree_sha256"]),
    ]
    missing_hashes = [label for label, value in hashes if value is None]
    for label, value in hashes:
        if value is not None and (not isinstance(value, str) or not is_sha256(value)):
            raise P5T4LookServeError(f"{label} must be 64-hex sha256, got {value!r}")
    atomic_bound = receipt["atomic_hash_bound"]
    if not isinstance(atomic_bound, bool):
        raise P5T4LookServeError("atomic_hash_bound must be a bool")
    if missing_hashes and atomic_bound is True:
        raise P5T4LookServeError(
            f"atomic_hash_bound=true but hashes unmeasured: {missing_hashes}"
        )
    return {
        "status": "PASS",
        "check": "plan030_p5_t4_look_serve_verify_lineage",
        "freeze_id": receipt["freeze_id"],
        "atomic_hash_bound": atomic_bound,
        "fallback_to_ckpt720": False,
        "derivative_only": True,
        "dense_out_path": str(receipt["dense_out_path"]),
    }


def write_plan_evidence(
    plan: Mapping[str, Any],
    receipt: Mapping[str, Any],
    verify_result: Mapping[str, Any],
    evidence_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Persist the CPU plan + unmeasured receipt draft + verify PASS evidence."""
    evidence_dir = Path(evidence_dir) if evidence_dir is not None else DEFAULT_EVIDENCE_DIR
    evidence_dir.mkdir(parents=True, exist_ok=True)
    doc: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "evidence_id": "plan030_p5_t4_look_serve_cpu_plan",
        "generated_by": "phase6.plan030_p5_t4_look_serve.py (CLI plan)",
        "generated_at_utc": _utc(),
        "plan": dict(plan),
        "lineage_receipt_draft": dict(receipt),
        "verify_lineage": dict(verify_result),
        "note": (
            "CPU-only plan; real tree hashes are unmeasured until the GPU window, "
            "so atomic_hash_bound=false. Nothing was served and no real merge ran."
        ),
    }
    path = evidence_dir / EVIDENCE_PLAN_FILENAME
    path.write_text(
        json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return {**doc, "path": str(path)}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="P5-T4 W3 look-serve: 0100 ART adapter → dense merge lineage (CPU-only)"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_plan = sub.add_parser("plan", help="print/write the CPU merge plan (no merge)")
    p_plan.add_argument("--adapter-dir", default=DEFAULT_ADAPTER_PATH)
    p_plan.add_argument("--base-dir", default=DEFAULT_BASE_PATH)
    p_plan.add_argument("--out-dir", default=DEFAULT_OUT_PATH)
    p_plan.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)

    p_verify = sub.add_parser("verify", help="verify a lineage receipt JSON file")
    p_verify.add_argument("--receipt-path", type=Path, required=True)

    p_exec = sub.add_parser("execute", help="gated fake/mock merge (CPU lane)")
    p_exec.add_argument("--adapter-dir", default=DEFAULT_ADAPTER_PATH)
    p_exec.add_argument("--base-dir", default=DEFAULT_BASE_PATH)
    p_exec.add_argument("--out-dir", default=DEFAULT_OUT_PATH)
    p_exec.add_argument("--allow-real-weights", action="store_true")
    p_exec.add_argument("--receipt-path", type=Path, default=None)

    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.cmd == "plan":
            plan = plan_merge(args.adapter_dir, args.base_dir, args.out_dir)
            receipt = write_lineage_receipt(
                adapter_dir=args.adapter_dir,
                base_dir=args.base_dir,
                dense_out_dir=args.out_dir,
            )
            verified = verify_lineage(receipt)
            out = {
                "plan": plan,
                "lineage_receipt_draft": receipt,
                "verify_lineage": verified,
            }
            print(json.dumps(out, indent=2, sort_keys=True))
            evidence_dir = Path(args.evidence_dir) if args.evidence_dir is not None else DEFAULT_EVIDENCE_DIR
            evidence = write_plan_evidence(plan, receipt, verified, evidence_dir)
            print(f"evidence written: {evidence['path']}")
            return 0
        if args.cmd == "verify":
            path = args.receipt_path
            assert path is not None
            if not (path.is_file() and not path.is_symlink()):
                raise P5T4LookServeError(f"missing receipt: {path}")
            doc = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(doc, dict):
                raise P5T4LookServeError("receipt must be a JSON object")
            verified = verify_lineage(doc)
            print(json.dumps(verified, indent=2, sort_keys=True))
            return 0
        # execute (gated)
        result = execute_merge(
            args.adapter_dir,
            args.base_dir,
            args.out_dir,
            allow_real_weights=bool(args.allow_real_weights),
            receipt_path=args.receipt_path,
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    except P5T4LookServeError as exc:
        print(f"FAIL: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
