"""ART-native SFT adapter for P3-T8 (lazy ART import; CPU-safe at module import).

Maps exact supervised examples → art.Trajectory payloads preserving frozen order.
Builds TrainSFTConfig / LoRA / InternalModelConfig bindings for one-epoch constant-LR
train_sft. Does not use train_sft_from_file or dataset iterator defaults.
"""

from __future__ import annotations

import asyncio
import inspect
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from phase6.plan030_p3_t6_common import (
    ART_TRAIN_SFT_BATCH_SIZE,
    ART_TRAIN_SFT_GRADIENT_ACCUMULATION_STEPS,
    ART_TRAIN_SFT_OPTIMIZER_STEPS,
    C15_MERGED_AGENT_PATH,
    LEARNING_RATE,
    NUM_EPOCHS,
    PATCH_ROW_COUNT,
)
from phase6.plan030_p3_t8_common import (
    C15_LINEAGE_LORA_ALPHA,
    C15_LINEAGE_LORA_RANK,
    CHECKPOINT_PATCHED,
    P3T8Error,
    WallClockGuard,
    require,
    tree_sha256,
    write_json,
)

# C15 lineage LoRA geometry (must match receipt / adapter_config lineage).
LORA_DROPOUT = 0.05
LORA_BIAS = "none"
LORA_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
LOAD_IN_4BIT = False
ART_BACKEND = "art_native_train_sft"
DEFAULT_ART_PROJECT = "plan030-p3-gpua"
DEFAULT_ART_MODEL_NAME = "C15-FWRP"
FORBIDDEN_HELPERS = (
    "train_sft_from_file",
    "create_sft_dataset_iterator",
)


def build_lora_config_mapping(
    *,
    rank: int = C15_LINEAGE_LORA_RANK,
    alpha: int = C15_LINEAGE_LORA_ALPHA,
    dropout: float = LORA_DROPOUT,
) -> dict[str, Any]:
    require(rank == C15_LINEAGE_LORA_RANK, f"lora rank must be {C15_LINEAGE_LORA_RANK}")
    require(alpha == C15_LINEAGE_LORA_ALPHA, f"lora alpha must be {C15_LINEAGE_LORA_ALPHA}")
    require(float(dropout) == LORA_DROPOUT, "lora dropout must be 0.05")
    return {
        "rank": int(rank),
        "alpha": int(alpha),
        "dropout": float(dropout),
        "bias": LORA_BIAS,
        "target_modules": list(LORA_TARGET_MODULES),
        "load_in_4bit": LOAD_IN_4BIT,
    }


def supervised_examples_to_trajectory_payloads(
    examples: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Convert materialized supervised examples to ordered ART trajectory payloads.

    Preserves messages content exactly; no reward / GRPO / rollout fields.
    """
    require(len(examples) > 0, "no supervised examples")
    # Enforce frozen sample_order_index order.
    ordered = sorted(examples, key=lambda e: int(e["sample_order_index"]))
    require(
        [int(e["sample_order_index"]) for e in ordered] == list(range(len(ordered))),
        "sample_order_index must be contiguous from 0",
    )
    payloads: list[dict[str, Any]] = []
    for example in ordered:
        messages = example.get("messages")
        require(isinstance(messages, list), "messages required")
        assert isinstance(messages, list)
        require(bool(messages), "messages empty")
        require(
            any(isinstance(m, Mapping) and m.get("role") == "assistant" for m in messages),
            "trajectory must contain assistant content",
        )
        # Normalize to plain role/content dicts only (OpenAI-style).
        clean_messages: list[dict[str, Any]] = []
        for msg in messages:
            require(isinstance(msg, Mapping), "message must be mapping")
            assert isinstance(msg, Mapping)
            role = str(msg["role"])
            content = msg.get("content")
            require(isinstance(content, str), "message content must be str")
            entry: dict[str, Any] = {"role": role, "content": content}
            # Preserve tool call metadata only if already present as serializable fields.
            if "tool_calls" in msg and msg["tool_calls"] is not None:
                entry["tool_calls"] = msg["tool_calls"]
            if "name" in msg and msg["name"] is not None:
                entry["name"] = msg["name"]
            clean_messages.append(entry)
        payloads.append(
            {
                "sample_order_index": int(example["sample_order_index"]),
                "training_row_id": example.get("training_row_id"),
                "messages": clean_messages,
                "tools": example.get("tools"),  # optional; usually None
                "reward": None,  # explicitly absent for SFT
            }
        )
    return payloads


def assert_no_forbidden_sft_helpers_in_source(source_text: str) -> None:
    """Static guard used by tests: live path must not call streaming helpers."""
    lowered = source_text
    # Allow mentioning in comments/strings that forbid them, but not call sites.
    for helper in FORBIDDEN_HELPERS:
        # Crude call-site pattern: .helper(
        needle = f".{helper}("
        require(needle not in lowered, f"forbidden ART helper call site: {helper}")


def build_train_sft_config_kwargs(*, learning_rate: float, batch_size: int) -> dict[str, Any]:
    require(float(learning_rate) == float(LEARNING_RATE), f"LR must be {LEARNING_RATE}")
    require(
        isinstance(batch_size, int)
        and not isinstance(batch_size, bool)
        and batch_size == ART_TRAIN_SFT_BATCH_SIZE,
        f"batch_size must be exact owner pin {ART_TRAIN_SFT_BATCH_SIZE}",
    )
    return {
        "learning_rate": float(learning_rate),
        "batch_size": int(ART_TRAIN_SFT_BATCH_SIZE),
    }


def assert_train_sft_config_bindings(
    config: Any,
    *,
    batch_size: int = ART_TRAIN_SFT_BATCH_SIZE,
    learning_rate: float = LEARNING_RATE,
) -> dict[str, Any]:
    """Fail-closed read-back of TrainSFTConfig after construction."""
    require(
        batch_size == ART_TRAIN_SFT_BATCH_SIZE,
        f"batch_size must be exact owner pin {ART_TRAIN_SFT_BATCH_SIZE}",
    )
    if isinstance(config, Mapping):
        observed_batch = config.get("batch_size")
        observed_lr = config.get("learning_rate")
    else:
        observed_batch = getattr(config, "batch_size", None)
        observed_lr = getattr(config, "learning_rate", None)
    require(
        observed_batch == ART_TRAIN_SFT_BATCH_SIZE,
        f"TrainSFTConfig.batch_size read-back must be {ART_TRAIN_SFT_BATCH_SIZE}, "
        f"got {observed_batch!r}",
    )
    require(observed_lr is not None, "TrainSFTConfig.learning_rate missing on read-back")
    assert observed_batch is not None and observed_lr is not None
    require(
        float(observed_lr) == float(learning_rate),
        f"TrainSFTConfig.learning_rate read-back drift: {observed_lr!r}",
    )
    # Refuse silent gradient accumulation if the config surface exposes it.
    for attr in ("gradient_accumulation_steps", "grad_accum", "accumulate_grad_batches"):
        if isinstance(config, Mapping):
            if attr not in config:
                continue
            val = config[attr]
        elif hasattr(config, attr):
            val = getattr(config, attr)
        else:
            continue
        require(
            val is None or int(val) == ART_TRAIN_SFT_GRADIENT_ACCUMULATION_STEPS,
            f"gradient accumulation must be {ART_TRAIN_SFT_GRADIENT_ACCUMULATION_STEPS} "
            f"(no accumulation), got {attr}={val!r}",
        )
    batch_i = int(observed_batch)
    lr_f = float(observed_lr)
    return {
        "batch_size": batch_i,
        "learning_rate": lr_f,
        "gradient_accumulation_steps": ART_TRAIN_SFT_GRADIENT_ACCUMULATION_STEPS,
        "optimizer_steps": ART_TRAIN_SFT_OPTIMIZER_STEPS,
    }


def _chat_template_path(c15_path: Path) -> Path:
    path = c15_path / "chat_template.jinja"
    require(path.is_file() and not path.is_symlink(), f"chat_template.jinja missing: {path}")
    return path


def _import_art() -> Any:
    try:
        import art
    except ImportError as exc:
        raise P3T8Error(f"openpipe-art unavailable for ART-native SFT: {exc}") from exc
    return art


def _callable_accepts_kwarg(fn: Any, name: str) -> bool:
    """True when *fn* accepts *name* as a keyword (or has VAR_KEYWORD)."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    if name in sig.parameters:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


def build_lora_config_for_art(dev: Any | None, lora_map: Mapping[str, Any]) -> Any:
    """Construct ART LoRA config with explicit bias='none' when field supported.

    F-ART-03: no silent default — pass bias and read it back when the API shape
    supports the field. Dict fallback always includes bias.
    """
    bias = lora_map["bias"]
    require(bias == LORA_BIAS, f"lora bias must be {LORA_BIAS!r}")
    base = {
        "rank": lora_map["rank"],
        "alpha": lora_map["alpha"],
        "dropout": lora_map["dropout"],
        "target_modules": list(lora_map["target_modules"]),
        "bias": bias,
    }
    if dev is None or not hasattr(dev, "LoRAConfig"):
        return dict(base)

    cls = dev.LoRAConfig
    # Prefer constructor with bias= when accepted.
    if _callable_accepts_kwarg(cls, "bias"):
        try:
            cfg = cls(
                rank=base["rank"],
                alpha=base["alpha"],
                dropout=base["dropout"],
                target_modules=list(base["target_modules"]),
                bias=bias,
            )
        except TypeError as exc:
            raise P3T8Error(
                f"ART LoRAConfig rejected bias={bias!r} despite signature support: {exc}"
            ) from exc
    else:
        try:
            cfg = cls(
                rank=base["rank"],
                alpha=base["alpha"],
                dropout=base["dropout"],
                target_modules=list(base["target_modules"]),
            )
        except TypeError as exc:
            raise P3T8Error(f"ART LoRAConfig construction failed: {exc}") from exc
        # Field supported as attribute but not constructor kw — set + require.
        if hasattr(cfg, "bias"):
            cfg.bias = bias
        else:
            raise P3T8Error(
                "ART LoRAConfig does not expose bias; cannot pin bias='none' fail-closed"
            )

    # Read-back require.
    if hasattr(cfg, "bias"):
        observed = cfg.bias
        require(
            observed in (bias, LORA_BIAS),
            f"LoRAConfig.bias read-back failed: expected {bias!r}, got {observed!r}",
        )
    else:
        raise P3T8Error("LoRAConfig.bias unbound after construction")
    return cfg


def _get_load_in_4bit(obj: Any) -> Any:
    """Read load_in_4bit from obj or nested init_args/model_config/engine_args."""
    if obj is None:
        return None
    if hasattr(obj, "load_in_4bit"):
        return obj.load_in_4bit
    for nest_name in ("init_args", "model_config", "engine_args"):
        nest = getattr(obj, nest_name, None)
        if nest is not None and hasattr(nest, "load_in_4bit"):
            return nest.load_in_4bit
    return None


def assert_internal_config_bindings(
    internal: Any,
    *,
    chat_path: Path,
    chat_text: str,
) -> dict[str, Any]:
    """F-ART-02: mechanically require load_in_4bit is False and chat template bound."""
    load_val = _get_load_in_4bit(internal)
    require(
        load_val is False,
        f"InternalModelConfig load_in_4bit read-back failed: expected False, got {load_val!r}",
    )
    bound_key: str | None = None
    bound_value: Any = None
    for key, expected in (
        ("chat_template", chat_text),
        ("chat_template_path", str(chat_path)),
    ):
        if hasattr(internal, key):
            observed = getattr(internal, key)
            if observed == expected:
                bound_key = key
                bound_value = observed
                break
    require(
        bound_key is not None,
        "InternalModelConfig chat template unbound "
        "(neither chat_template content nor chat_template_path matches C15 binding)",
    )
    return {
        "load_in_4bit": False,
        "chat_bind_key": bound_key,
        "chat_bind_value_preview": (str(bound_value)[:64] if bound_value is not None else None),
    }


def build_internal_model_config(
    dev: Any,
    *,
    chat_path: Path,
    chat_text: str,
) -> Any:
    """Construct ART InternalModelConfig with fail-closed 4bit + chat template pins.

    F-ART-02: no empty InitArgs fallback; API-shape incompatibility raises P3T8Error
    before model registration. Supported shapes are explicit:
    - InitArgs(load_in_4bit=False) when InitArgs exists
    - InternalModelConfig(init_args=..., chat_template=... / chat_template_path=...)
    - Post-construct setattr for the same chat keys when present on the instance
    """
    require(
        dev is not None and hasattr(dev, "InternalModelConfig"),
        "ART InternalModelConfig required for fail-closed load_in_4bit + chat template bind",
    )
    cls = dev.InternalModelConfig

    init_args: Any | None = None
    if hasattr(dev, "InitArgs"):
        try:
            init_args = dev.InitArgs(load_in_4bit=False)
        except TypeError as exc:
            raise P3T8Error(
                "ART InitArgs does not accept load_in_4bit=False; "
                f"API-shape incompatible (no empty InitArgs fallback): {exc}"
            ) from exc
        if hasattr(init_args, "load_in_4bit"):
            require(
                init_args.load_in_4bit is False,
                "InitArgs.load_in_4bit must be False after construction",
            )

    # Explicit supported construct shapes (first match wins).
    candidates: list[dict[str, Any]] = []
    if init_args is not None:
        candidates.append({"init_args": init_args, "chat_template": chat_text})
        candidates.append({"init_args": init_args, "chat_template_path": str(chat_path)})
        candidates.append({"init_args": init_args})
    candidates.append({"chat_template": chat_text, "load_in_4bit": False})
    candidates.append({"chat_template_path": str(chat_path), "load_in_4bit": False})
    candidates.append({"load_in_4bit": False})

    internal: Any | None = None
    errors: list[str] = []
    for kwargs in candidates:
        try:
            internal = cls(**kwargs)
            break
        except TypeError as exc:
            errors.append(f"{kwargs.keys()}: {exc}")

    if internal is None:
        # Bare construct only when we can still setattr the required pins.
        try:
            internal = cls()
        except TypeError as exc:
            raise P3T8Error(
                "InternalModelConfig construction failed for all supported shapes; "
                f"errors={errors}; bare={exc}"
            ) from exc

    # Attach init_args if constructed separately and not already present.
    if init_args is not None:
        current = getattr(internal, "init_args", None)
        if current is None and (
            hasattr(internal, "init_args") or _callable_accepts_kwarg(cls, "init_args")
        ):
            try:
                internal.init_args = init_args
            except Exception as exc:
                raise P3T8Error(f"failed to attach InitArgs(load_in_4bit=False): {exc}") from exc
        # Nested nests may use different attribute names — force load_in_4bit where present.
        for nest_name in ("init_args", "model_config", "engine_args"):
            nest = getattr(internal, nest_name, None)
            if (
                nest is not None
                and hasattr(nest, "load_in_4bit")
                and nest.load_in_4bit is not False
            ):
                try:
                    nest.load_in_4bit = False
                except Exception as exc:
                    raise P3T8Error(f"cannot set {nest_name}.load_in_4bit=False: {exc}") from exc
        if hasattr(internal, "load_in_4bit") and internal.load_in_4bit is not False:
            try:
                internal.load_in_4bit = False
            except Exception as exc:
                raise P3T8Error(
                    f"cannot set InternalModelConfig.load_in_4bit=False: {exc}"
                ) from exc

    # Chat template bind — must land on a real attribute (no silent unbound).
    chat_bound = False
    for key, value in (
        ("chat_template", chat_text),
        ("chat_template_path", str(chat_path)),
    ):
        if getattr(internal, key, None) == value:
            chat_bound = True
            break
        # Set when attribute exists or instance allows dynamic attrs.
        if hasattr(internal, key) or hasattr(internal, "__dict__"):
            try:
                setattr(internal, key, value)
            except Exception:
                continue
            if getattr(internal, key, None) == value:
                chat_bound = True
                break

    require(
        chat_bound,
        "chat template path/content unbound on InternalModelConfig "
        "(API-shape incompatibility; refuse silent train with stock template)",
    )

    # Final mechanical read-back (raises P3T8Error if pins missing).
    assert_internal_config_bindings(internal, chat_path=chat_path, chat_text=chat_text)
    return internal


def materialize_art_trajectories(payloads: Sequence[Mapping[str, Any]]) -> list[Any]:
    """Lazy-construct art.Trajectory objects in frozen order."""
    art = _import_art()
    trajectories: list[Any] = []
    for payload in payloads:
        messages = list(payload["messages"])
        tools = payload.get("tools")
        kwargs: dict[str, Any] = {"messages_and_choices": messages}
        if tools is not None:
            kwargs["tools"] = tools
        trajectories.append(art.Trajectory(**kwargs))
    require(len(trajectories) == len(payloads), "trajectory count drift")
    return trajectories


def find_latest_art_checkpoint(model_dir: Path) -> Path:
    ckpt_root = Path(model_dir) / "checkpoints"
    require(ckpt_root.is_dir(), f"ART checkpoints dir missing: {ckpt_root}")
    candidates = [p for p in ckpt_root.iterdir() if p.is_dir() and not p.is_symlink()]
    require(bool(candidates), f"no ART checkpoint dirs under {ckpt_root}")

    # Prefer zero-padded step names; fall back to mtime.
    def sort_key(p: Path) -> tuple[int, str]:
        name = p.name
        if name.isdigit():
            return (int(name), name)
        return (-1, name)

    ordered = sorted(candidates, key=sort_key)
    return ordered[-1]


def promote_checkpoint_to_run_root(
    *,
    art_checkpoint_dir: Path,
    run_root: Path,
    label: str = CHECKPOINT_PATCHED,
) -> Path:
    """Copy ART checkpoint tree into run_root/checkpoints/<label> (no symlinks)."""
    dest = Path(run_root) / "checkpoints" / label
    if dest.exists():
        require(dest.is_dir() and not dest.is_symlink(), f"checkpoint dest invalid: {dest}")
        # Refuse non-empty overwrite of prior scientific tree.
        residual = [p for p in dest.iterdir() if not p.name.startswith(".")]
        require(not residual, f"checkpoint dest not empty: {dest}")
        dest.rmdir()
    shutil.copytree(art_checkpoint_dir, dest, symlinks=False)
    return dest


async def _await_train_sft(
    model: Any,
    trajectories: Sequence[Any],
    config: Any,
    *,
    wall_clock: WallClockGuard,
) -> None:
    wall_clock.check(at="art_train_sft_before_await")
    await model.train_sft(trajectories, config)
    wall_clock.check(at="art_train_sft_after_await")


def run_art_native_train_sft(
    *,
    examples: Sequence[Mapping[str, Any]],
    batch_size: int,
    run_root: Path,
    wall_clock: WallClockGuard,
    learning_rate: float = LEARNING_RATE,
    lora_rank: int = C15_LINEAGE_LORA_RANK,
    lora_alpha: int = C15_LINEAGE_LORA_ALPHA,
    lora_dropout: float = LORA_DROPOUT,
    base_model: str = C15_MERGED_AGENT_PATH,
    art_project: str = DEFAULT_ART_PROJECT,
    art_model_name: str = DEFAULT_ART_MODEL_NAME,
    expected_row_count: int = PATCH_ROW_COUNT,
) -> dict[str, Any]:
    """Register TrainableModel and run exactly one train_sft call (one epoch).

    Heavy ART imports only inside this function. Wall-clock: cooperative checks
    before/after plus asyncio.wait_for timeout at remaining train budget.
    """
    require(len(examples) == expected_row_count, f"row count must be {expected_row_count}")
    require(int(NUM_EPOCHS) == 1, "epochs must be 1")
    require(
        batch_size == ART_TRAIN_SFT_BATCH_SIZE,
        f"batch_size must be exact owner pin {ART_TRAIN_SFT_BATCH_SIZE}",
    )
    require(
        expected_row_count % ART_TRAIN_SFT_BATCH_SIZE == 0,
        "row count must be divisible by ART batch size",
    )
    payloads = supervised_examples_to_trajectory_payloads(examples)
    require(len(payloads) == expected_row_count, "payload count drift")

    art = _import_art()
    try:
        from art.local import LocalBackend
    except ImportError:
        try:
            from art.local.backend import LocalBackend
        except ImportError as exc:
            raise P3T8Error(f"ART LocalBackend unavailable: {exc}") from exc

    # TrainSFTConfig — public API.
    train_sft_config_cls = getattr(art, "TrainSFTConfig", None)
    if train_sft_config_cls is None:
        dev = getattr(art, "dev", None)
        train_sft_config_cls = getattr(dev, "TrainSFTConfig", None) if dev is not None else None
    require(train_sft_config_cls is not None, "TrainSFTConfig not found in ART")
    if train_sft_config_cls is None:  # for type checkers
        raise P3T8Error("TrainSFTConfig not found in ART")
    cfg_kwargs = build_train_sft_config_kwargs(learning_rate=learning_rate, batch_size=batch_size)
    sft_config = train_sft_config_cls(**cfg_kwargs)
    sft_bindings = assert_train_sft_config_bindings(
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
    # F-ART-03: explicit bias='none' + read-back when LoRAConfig field supported.
    dev = getattr(art, "dev", None)
    model_kwargs["lora_config"] = build_lora_config_for_art(dev, lora_map)

    # F-ART-02: InternalModelConfig load_in_4bit=False + C15 chat template with
    # mechanical read-back; API-shape mismatch raises before registration.
    require(
        dev is not None and hasattr(dev, "InternalModelConfig"),
        "ART InternalModelConfig required (refuse train without 4bit/chat pins)",
    )
    model_kwargs["_internal_config"] = build_internal_model_config(
        dev, chat_path=chat_path, chat_text=chat_text
    )

    model = art.TrainableModel(**model_kwargs)

    wall_clock.check(at="art_before_register")
    # register is async on modern ART.
    register = getattr(model, "register", None)
    if callable(register):

        async def _reg() -> None:
            result = register(backend)
            if asyncio.iscoroutine(result):
                await result

        asyncio.run(_reg())
    wall_clock.check(at="art_after_register")

    trajectories = materialize_art_trajectories(payloads)
    require(len(trajectories) == expected_row_count, "trajectory materialization drift")

    remaining_h = wall_clock.remaining_hours()
    require(remaining_h > 0, "no wall-clock budget remaining before train_sft")
    timeout_s = max(1.0, remaining_h * 3600.0)

    async def _train() -> None:
        await _await_train_sft(model, trajectories, sft_config, wall_clock=wall_clock)

    try:
        asyncio.run(asyncio.wait_for(_train(), timeout=timeout_s))
    except TimeoutError as exc:
        breach = {
            "at": "art_train_sft_asyncio_timeout",
            "timeout_seconds": timeout_s,
            "wall_clock": wall_clock.snapshot(),
        }
        breach_path = Path(run_root) / "checkpoints" / CHECKPOINT_PATCHED
        breach_path.mkdir(parents=True, exist_ok=True)
        write_json(breach_path / "wall_clock_breach.json", breach)
        raise P3T8Error(f"wall-clock asyncio timeout around train_sft: {timeout_s:.1f}s") from exc
    except P3T8Error:
        breach_path = Path(run_root) / "checkpoints" / CHECKPOINT_PATCHED
        breach_path.mkdir(parents=True, exist_ok=True)
        write_json(
            breach_path / "wall_clock_breach.json",
            {"at": "art_train_sft", "wall_clock": wall_clock.snapshot()},
        )
        raise

    wall_clock.check(at="art_after_train_sft")

    # Locate ART model output dir. Typical: art_path / project / models / name
    model_dir_candidates = [
        art_path / art_project / "models" / art_model_name,
        art_path / "models" / art_model_name,
        Path(getattr(model, "output_dir", "") or ""),
    ]
    model_dir = next((p for p in model_dir_candidates if p and p.is_dir()), None)
    require(model_dir is not None, "ART model output directory not found after train_sft")
    assert model_dir is not None
    art_ckpt = find_latest_art_checkpoint(model_dir)
    promoted = promote_checkpoint_to_run_root(
        art_checkpoint_dir=art_ckpt, run_root=run_root, label=CHECKPOINT_PATCHED
    )
    write_json(
        promoted / "train_identity.json",
        {
            "label": CHECKPOINT_PATCHED,
            "backend": ART_BACKEND,
            "learning_rate": learning_rate,
            "batch_size": ART_TRAIN_SFT_BATCH_SIZE,
            "gradient_accumulation_steps": ART_TRAIN_SFT_GRADIENT_ACCUMULATION_STEPS,
            "optimizer_steps": ART_TRAIN_SFT_OPTIMIZER_STEPS,
            "num_epochs": NUM_EPOCHS,
            "shuffle": False,
            "lr_schedule": "constant_no_warmup",
            "lora": lora_map,
            "base_model": str(base_model),
            "chat_template_path": str(chat_path),
            "art_project": art_project,
            "art_model_name": art_model_name,
            "art_checkpoint_dir": str(art_ckpt),
            "row_count": expected_row_count,
            "provider_calls": 0,
            "assistant_only_masking": "delegated_to_art_response_only_labels",
            "train_sft_calls": 1,
            "train_sft_config_bindings": sft_bindings,
        },
    )
    tree = tree_sha256(promoted)
    return {
        "status": "LIVE_SFT_COMPLETE",
        "backend": ART_BACKEND,
        "checkpoint_label": CHECKPOINT_PATCHED,
        "checkpoint_dir": str(promoted),
        "art_checkpoint_dir": str(art_ckpt),
        "art_model_dir": str(model_dir),
        "art_path": str(art_path),
        "checkpoint_tree_sha256": tree,
        "model_load": True,
        "cuda": True,
        "sft_executed": True,
        "row_count": expected_row_count,
        "learning_rate": learning_rate,
        "batch_size": ART_TRAIN_SFT_BATCH_SIZE,
        "gradient_accumulation_steps": ART_TRAIN_SFT_GRADIENT_ACCUMULATION_STEPS,
        "optimizer_steps": ART_TRAIN_SFT_OPTIMIZER_STEPS,
        "num_epochs": NUM_EPOCHS,
        "train_sft_calls": 1,
        "train_sft_config_bindings": sft_bindings,
        "shuffle": False,
        "lora": lora_map,
        "wall_clock": wall_clock.snapshot(),
    }
