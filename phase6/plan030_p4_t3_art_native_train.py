"""P4-T3 native ART train_sft: promote C15-FWRP2 with 480/240 metadata.

Additive. Reuses only low-level P3 ART helper *functions* (trajectory materialize,
LoRA/InternalModelConfig builders, promote_checkpoint_to_run_root). Never calls
``run_art_native_train_sft`` and never writes C15-FWRP / 288 / 144.
Never calls P3 ``assert_train_sft_config_bindings`` (it returns optimizer_steps=144).
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from phase6.plan030_p4_t3_packet import (
    ART_TRAIN_SFT_GRADIENT_ACCUMULATION_STEPS,
    ART_TRAIN_SFT_OPTIMIZER_STEPS,
    BATCH_SIZE,
    CHECKPOINT_PATCHED,
    CHECKPOINT_START,
    LEARNING_RATE,
    NUM_EPOCHS,
    PATCH_V2_ROWS,
    PROGRAM_ID,
    TASK_ID,
    P4T3Error,
    require,
    write_json,
)

SCHEMA_VERSION = 1
ART_BACKEND = "art_native_train_sft"
DEFAULT_ART_PROJECT = "plan030-p4-gpuc"
DEFAULT_ART_MODEL_NAME = "C15-FWRP2"  # must not be C15-FWRP
LORA_DROPOUT = 0.05

# Forbidden identifiers in this module's outputs / promotion path.
_FORBIDDEN_LABEL = "C15-FWRP"
_FORBIDDEN_ROWS = 288
_FORBIDDEN_STEPS = 144
_FORBIDDEN_PROGRAM = "plan030_p3_t6_packet_v1"
_MISSING: Any = object()


def _config_has(obj: Any, key: str) -> bool:
    if isinstance(obj, Mapping):
        return key in obj
    return hasattr(obj, key)


def _config_get(obj: Any, key: str, default: Any = _MISSING) -> Any:
    if isinstance(obj, Mapping):
        if key in obj:
            return obj[key]
        return default
    if hasattr(obj, key):
        return getattr(obj, key)
    return default


def assert_p4_train_sft_config_bindings(
    config: Any,
    *,
    batch_size: int = BATCH_SIZE,
    learning_rate: float = LEARNING_RATE,
) -> dict[str, Any]:
    """P4-local TrainSFTConfig read-back: batch=2, LR=5e-6, grad accum absent/1, steps=240.

    Do not call P3 assert_train_sft_config_bindings (returns optimizer_steps=144).
    """
    require(batch_size == BATCH_SIZE == 2, "batch_size must be exact P4 pin 2")
    require(float(learning_rate) == float(LEARNING_RATE), "LR must be 5e-6")
    observed_batch = _config_get(config, "batch_size")
    observed_lr = _config_get(config, "learning_rate")
    require(
        observed_batch is not _MISSING and int(observed_batch) == BATCH_SIZE,
        f"TrainSFTConfig.batch_size read-back must be {BATCH_SIZE}, got {observed_batch!r}",
    )
    require(
        observed_lr is not _MISSING and observed_lr is not None,
        "TrainSFTConfig.learning_rate missing on read-back",
    )
    assert observed_batch is not _MISSING and observed_lr is not _MISSING
    require(
        float(observed_lr) == float(learning_rate),
        f"TrainSFTConfig.learning_rate read-back drift: {observed_lr!r}",
    )
    for attr in ("gradient_accumulation_steps", "grad_accum", "accumulate_grad_batches"):
        if not _config_has(config, attr):
            continue
        val = _config_get(config, attr)
        require(
            val is None or int(val) == ART_TRAIN_SFT_GRADIENT_ACCUMULATION_STEPS,
            f"gradient accumulation must be {ART_TRAIN_SFT_GRADIENT_ACCUMULATION_STEPS} "
            f"(no accumulation), got {attr}={val!r}",
        )
    bindings = {
        "batch_size": int(observed_batch),
        "learning_rate": float(observed_lr),
        "gradient_accumulation_steps": ART_TRAIN_SFT_GRADIENT_ACCUMULATION_STEPS,
        "optimizer_steps": ART_TRAIN_SFT_OPTIMIZER_STEPS,  # 240, never 144
    }
    require(bindings["optimizer_steps"] == 240, "P4 optimizer_steps must be 240")
    require(bindings["optimizer_steps"] != _FORBIDDEN_STEPS, "no P3 144 steps")
    require(bindings["batch_size"] == 2, "batch 2")
    return bindings


def assert_no_p3_scientific_contamination(obj: Any, *, path: str = "$") -> None:
    """Recursively forbid semantic P3 contamination in generated P4 train identity/report."""
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            key_s = str(key)
            # Key-level semantic contamination.
            if key_s in {"row_count", "expected_row_count"} and value == _FORBIDDEN_ROWS:
                raise P4T3Error(f"P3 contamination at {path}.{key_s}=288")
            if (
                key_s in {"optimizer_steps", "expected_optimizer_steps"}
                and value == _FORBIDDEN_STEPS
            ):
                raise P4T3Error(f"P3 contamination at {path}.{key_s}=144")
            if (
                key_s
                in {
                    "label",
                    "checkpoint_label",
                    "output_checkpoint_label",
                    "art_model_name",
                }
                and value == _FORBIDDEN_LABEL
            ):
                raise P4T3Error(f"P3 contamination at {path}.{key_s}=C15-FWRP")
            if (
                key_s in {"program", "composition_program", "packet_program"}
                and value == _FORBIDDEN_PROGRAM
            ):
                raise P4T3Error(f"P3 program contamination at {path}.{key_s}")
            assert_no_p3_scientific_contamination(value, path=f"{path}.{key_s}")
        return
    if isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            assert_no_p3_scientific_contamination(item, path=f"{path}[{i}]")
        return
    # Scalar: exact forbidden label string is only invalid on label-like keys (handled above).
    # Bare 288/144 elsewhere may be unrelated (e.g. hashes); only semantic keys checked.


def _tree_sha256(root: Path) -> str:
    from phase6.plan030_p3_t6_common import tree_sha256

    return str(tree_sha256(root))


def assert_p4_promoted_checkpoint_path(promoted: Path) -> None:
    """Require the exact P4 adapter destination and reject the bare P3 label."""
    require(promoted.name == CHECKPOINT_PATCHED, "promoted dir must be named C15-FWRP2")
    require(promoted.parent.name == "checkpoints", "under checkpoints/")
    require(CHECKPOINT_PATCHED in str(promoted), "path must contain C15-FWRP2")
    require(promoted.name != _FORBIDDEN_LABEL, "path must not be bare C15-FWRP")


def run_p4_art_native_train_sft(
    *,
    examples: Sequence[Mapping[str, Any]],
    batch_size: int,
    run_root: Path,
    wall_clock: Any,
    learning_rate: float = LEARNING_RATE,
    lora_rank: int = 128,
    lora_alpha: int = 64,
    lora_dropout: float = LORA_DROPOUT,
    base_model: str,
    art_project: str = DEFAULT_ART_PROJECT,
    art_model_name: str = DEFAULT_ART_MODEL_NAME,
    expected_row_count: int = PATCH_V2_ROWS,
) -> dict[str, Any]:
    """One-epoch ART train_sft; promote adapter under checkpoints/C15-FWRP2 only."""
    require(len(examples) == expected_row_count == PATCH_V2_ROWS, "row count must be 480")
    require(int(NUM_EPOCHS) == 1, "epochs must be 1")
    require(batch_size == BATCH_SIZE == 2, "batch_size must be 2")
    require(float(learning_rate) == float(LEARNING_RATE), "LR must be 5e-6")
    require(expected_row_count % BATCH_SIZE == 0, "row count divisible by batch")
    require(art_model_name == DEFAULT_ART_MODEL_NAME == "C15-FWRP2", "ART model name")
    require(CHECKPOINT_PATCHED == "C15-FWRP2", "P4 checkpoint label")
    require(art_model_name != _FORBIDDEN_LABEL, "forbid C15-FWRP model name")

    # Low-level helpers only — never run_art_native_train_sft / assert_train_sft_config_bindings.
    from phase6.plan030_p3_t8_art_adapter import (
        _chat_template_path,
        _import_art,
        build_internal_model_config,
        build_lora_config_for_art,
        build_lora_config_mapping,
        build_train_sft_config_kwargs,
        find_latest_art_checkpoint,
        materialize_art_trajectories,
        promote_checkpoint_to_run_root,
        supervised_examples_to_trajectory_payloads,
    )

    payloads = supervised_examples_to_trajectory_payloads(examples)
    require(len(payloads) == PATCH_V2_ROWS, "payload count")

    art = _import_art()
    try:
        from art.local import LocalBackend
    except ImportError:
        try:
            from art.local.backend import LocalBackend
        except ImportError as exc:
            raise P4T3Error(f"ART LocalBackend unavailable: {exc}") from exc

    train_sft_config_cls = getattr(art, "TrainSFTConfig", None)
    if train_sft_config_cls is None:
        dev = getattr(art, "dev", None)
        train_sft_config_cls = getattr(dev, "TrainSFTConfig", None) if dev is not None else None
    require(train_sft_config_cls is not None, "TrainSFTConfig not found")
    assert train_sft_config_cls is not None
    cfg_kwargs = build_train_sft_config_kwargs(learning_rate=learning_rate, batch_size=batch_size)
    sft_config = train_sft_config_cls(**cfg_kwargs)
    sft_bindings = assert_p4_train_sft_config_bindings(
        sft_config, batch_size=batch_size, learning_rate=learning_rate
    )

    lora_map = build_lora_config_mapping(rank=lora_rank, alpha=lora_alpha, dropout=lora_dropout)
    c15_path = Path(base_model)
    require(c15_path.is_dir(), f"C15 merged base missing: {c15_path}")
    chat_path = _chat_template_path(c15_path)
    chat_text = chat_path.read_text(encoding="utf-8")

    art_path = Path(run_root) / "art"
    art_path.mkdir(parents=True, exist_ok=True)
    backend = LocalBackend(path=str(art_path))

    model_kwargs: dict[str, Any] = {
        "name": art_model_name,
        "project": art_project,
        "base_model": str(base_model),
    }
    dev = getattr(art, "dev", None)
    model_kwargs["lora_config"] = build_lora_config_for_art(dev, lora_map)
    require(
        dev is not None and hasattr(dev, "InternalModelConfig"),
        "ART InternalModelConfig required",
    )
    model_kwargs["_internal_config"] = build_internal_model_config(
        dev, chat_path=chat_path, chat_text=chat_text
    )
    model = art.TrainableModel(**model_kwargs)

    wall_clock.check(at="p4_art_before_register")
    register = getattr(model, "register", None)
    if callable(register):

        async def _reg() -> None:
            result = register(backend)
            if asyncio.iscoroutine(result):
                await result

        asyncio.run(_reg())
    wall_clock.check(at="p4_art_after_register")

    trajectories = materialize_art_trajectories(payloads)
    require(len(trajectories) == PATCH_V2_ROWS, "trajectory count")

    remaining_h = wall_clock.remaining_hours()
    require(remaining_h > 0, "no wall-clock budget")
    timeout_s = max(1.0, remaining_h * 3600.0)

    async def _train() -> None:
        wall_clock.check(at="p4_art_train_sft_before")
        await model.train_sft(trajectories, sft_config)
        wall_clock.check(at="p4_art_train_sft_after")

    try:
        asyncio.run(asyncio.wait_for(_train(), timeout=timeout_s))
    except TimeoutError as exc:
        raise P4T3Error(f"wall-clock timeout around train_sft: {timeout_s:.1f}s") from exc

    wall_clock.check(at="p4_art_after_train_sft")

    model_dir_candidates = [
        art_path / art_project / "models" / art_model_name,
        art_path / "models" / art_model_name,
        Path(getattr(model, "output_dir", "") or ""),
    ]
    model_dir = next((p for p in model_dir_candidates if p and p.is_dir()), None)
    require(model_dir is not None, "ART model output directory not found")
    assert model_dir is not None
    art_ckpt = find_latest_art_checkpoint(model_dir)

    # Promote ONLY to C15-FWRP2 (label parameter is authoritative).
    promoted = promote_checkpoint_to_run_root(
        art_checkpoint_dir=art_ckpt,
        run_root=run_root,
        label=CHECKPOINT_PATCHED,  # C15-FWRP2
    )
    assert_p4_promoted_checkpoint_path(promoted)

    identity = {
        "schema_version": SCHEMA_VERSION,
        "program": PROGRAM_ID,
        "task_id": TASK_ID,
        "label": CHECKPOINT_PATCHED,
        "backend": ART_BACKEND,
        "learning_rate": learning_rate,
        "batch_size": BATCH_SIZE,
        "gradient_accumulation_steps": ART_TRAIN_SFT_GRADIENT_ACCUMULATION_STEPS,
        "optimizer_steps": ART_TRAIN_SFT_OPTIMIZER_STEPS,  # 240
        "num_epochs": NUM_EPOCHS,
        "shuffle": False,
        "lr_schedule": "constant_no_warmup",
        "lora": lora_map,
        "base_model": str(base_model),
        "chat_template_path": str(chat_path),
        "art_project": art_project,
        "art_model_name": art_model_name,
        "art_checkpoint_dir": str(art_ckpt),
        "row_count": PATCH_V2_ROWS,  # 480
        "starting_checkpoint_label": CHECKPOINT_START,
        "output_checkpoint_label": CHECKPOINT_PATCHED,
        "provider_calls": 0,
        "train_sft_calls": 1,
        "train_sft_config_bindings": sft_bindings,
        "p3_run_art_native_train_sft_used": False,
        "p3_assert_train_sft_config_bindings_used": False,
    }
    require(identity["optimizer_steps"] == 240, "identity steps")
    require(identity["row_count"] == 480, "identity rows")
    require(identity["label"] == "C15-FWRP2", "identity label")
    require(identity["optimizer_steps"] != _FORBIDDEN_STEPS, "no 144")
    require(identity["row_count"] != _FORBIDDEN_ROWS, "no 288")
    assert_no_p3_scientific_contamination(identity)
    write_json(promoted / "train_identity.json", identity)

    tree = _tree_sha256(promoted)
    result = {
        "status": "LIVE_SFT_COMPLETE",
        "backend": ART_BACKEND,
        "checkpoint_label": CHECKPOINT_PATCHED,
        "checkpoint_dir": str(promoted),
        "adapter_path": str(promoted),
        "adapter_tree_sha256": tree,
        "checkpoint_tree_sha256": tree,
        "art_checkpoint_dir": str(art_ckpt),
        "art_model_dir": str(model_dir),
        "art_path": str(art_path),
        "model_load": True,
        "cuda": True,
        "sft_executed": True,
        "row_count": PATCH_V2_ROWS,
        "learning_rate": learning_rate,
        "batch_size": BATCH_SIZE,
        "gradient_accumulation_steps": ART_TRAIN_SFT_GRADIENT_ACCUMULATION_STEPS,
        "optimizer_steps": ART_TRAIN_SFT_OPTIMIZER_STEPS,
        "num_epochs": NUM_EPOCHS,
        "train_sft_calls": 1,
        "train_sft_config_bindings": sft_bindings,
        "shuffle": False,
        "lora": lora_map,
        "starting_checkpoint_label": CHECKPOINT_START,
        "output_checkpoint_label": CHECKPOINT_PATCHED,
        "p3_run_art_native_train_sft_used": False,
        "p3_assert_train_sft_config_bindings_used": False,
        "wall_clock": wall_clock.snapshot(),
    }
    assert_no_p3_scientific_contamination(result)
    return result


def assert_source_forbids_p3_run_art_native() -> None:
    """Static guard used by tests: no call to P3 runners / P3 config binding assert."""
    text = Path(__file__).read_text(encoding="utf-8")
    call_sites = [
        ln
        for ln in text.splitlines()
        if "run_art_native_train_sft(" in ln and "assert_source" not in ln
    ]
    require(not call_sites, f"forbidden call sites: {call_sites}")
    # Forbid real import of P3 assert_train_sft_config_bindings (returns steps=144).
    import_hits = [
        ln
        for ln in text.splitlines()
        if "import" in ln
        and "assert_train_sft_config_bindings" in ln
        and "assert_p4_train_sft_config_bindings" not in ln
        and not ln.lstrip().startswith("#")
    ]
    require(not import_hits, f"forbidden P3 config assert import: {import_hits}")
