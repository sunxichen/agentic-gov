"""ART TrainableModel / LocalBackend factories for Phase 6.

All ART imports are delayed so this module remains importable on the Mac/CPU
client environment.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
import types
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_LORA_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


@dataclass(frozen=True, slots=True)
class Phase6ModelConfig:
    name: str = "agent-grpo"
    project: str = "agentic-gov-phase6"
    base_model: str = "Qwen/Qwen3-8B"
    lora_rank: int = 128
    lora_alpha: int = 64
    target_modules: tuple[str, ...] = DEFAULT_LORA_TARGET_MODULES
    include_lora_config: bool = True
    max_seq_length: int = 8192
    max_lora_rank: int = 128
    rollout_weights_mode: str | None = None
    trainer_gpu_ids: tuple[int, ...] | None = (0,)
    inference_gpu_ids: tuple[int, ...] | None = (1,)
    extra_init_args: dict[str, Any] = field(default_factory=dict)
    # Keep ART's get_model_config default of report_to="none". The HF Trainer's
    # WandbCallback crashes here (wandb.config.update before an active run exists
    # in the dedicated unsloth train context); ART already logs all step metrics
    # via model.log(), so the HF wandb integration is redundant.
    extra_trainer_args: dict[str, Any] = field(
        default_factory=lambda: {
            "report_to": "none",
        }
    )


@dataclass(frozen=True, slots=True)
class Phase6BackendConfig:
    path: Path = Path(".art")


def _install_art_optional_import_stubs() -> None:
    """Install minimal stubs for ART optional imports when explicitly enabled.

    ART 0.5.x imports its full Megatron model-support registry while preparing
    ``LocalBackend``.  Some releases import Qwen3.5/GDN symbols at module import
    time even when the requested model is plain Qwen3.  For the A4 seed check we
    only need ART's vLLM serving path for a merged Qwen3 model, not Megatron
    Qwen3.5 training.  Avoid making this smoke test depend on a bleeding-edge
    Megatron build that merely satisfies an unused registry import.

    This is deliberately opt-in so production GRPO training cannot silently run
    with fake Megatron symbols.  Enable only for seed verification with
    ``ART_ALLOW_OPTIONAL_IMPORT_SHIMS=1``.
    """

    if os.environ.get("ART_ALLOW_OPTIONAL_IMPORT_SHIMS") != "1":
        return

    # Avoid ART importing the full Megatron registry just to infer ordinary
    # Qwen dense LoRA targets.  ``art.dev.get_model_config`` only needs this
    # one function at import time; using our explicit Phase 6 defaults prevents
    # unrelated Qwen3.5/VL/Megatron-Bridge imports from blocking seed verify.
    art_model_support_name = "art.megatron.model_support"
    if art_model_support_name not in sys.modules:
        art_model_support = types.ModuleType(art_model_support_name)

        def default_target_modules_for_model(
            *args: Any, **kwargs: Any
        ) -> list[str]:  # pragma: no cover
            del args, kwargs
            return list(DEFAULT_LORA_TARGET_MODULES)

        target_modules_attr = "default_target_modules_for_model"
        setattr(art_model_support, target_modules_attr, default_target_modules_for_model)
        sys.modules[art_model_support_name] = art_model_support

    module_name = "megatron.core.ssm.gated_delta_net"
    try:
        importlib.import_module(module_name)
        return
    except ModuleNotFoundError as exc:
        # In the ART 0.5.17 backend environment Megatron is intentionally not
        # installed.  The ``art.megatron.model_support`` stub above is enough
        # for Qwen3/Unsloth seed verification, so do not fail merely because
        # the optional Megatron package hierarchy is absent.
        if exc.name in {"megatron", "megatron.core"}:
            return
        if exc.name not in {module_name, "megatron.core.ssm"}:
            raise

    try:
        megatron_core = importlib.import_module("megatron.core")
    except ModuleNotFoundError:
        return

    ssm_pkg_name = "megatron.core.ssm"
    ssm_pkg = sys.modules.get(ssm_pkg_name)
    if ssm_pkg is None:
        ssm_pkg = types.ModuleType(ssm_pkg_name)
        path_attr = "__path__"
        setattr(ssm_pkg, path_attr, [])
        sys.modules[ssm_pkg_name] = ssm_pkg
        ssm_attr = "ssm"
        setattr(megatron_core, ssm_attr, ssm_pkg)

    gated_delta_net = types.ModuleType(module_name)

    class GatedDeltaNet:  # pragma: no cover - server-only import shim
        pass

    class GatedDeltaNetSubmodules:  # pragma: no cover - server-only import shim
        pass

    def torch_chunk_gated_delta_rule(*args: Any, **kwargs: Any) -> Any:  # pragma: no cover
        raise RuntimeError("GatedDeltaNet stub should not be executed for Qwen3 seed verification")

    gated_delta_net_attr = "GatedDeltaNet"
    gated_delta_net_submodules_attr = "GatedDeltaNetSubmodules"
    gated_delta_rule_attr = "torch_chunk_gated_delta_rule"
    setattr(gated_delta_net, gated_delta_net_attr, GatedDeltaNet)
    setattr(gated_delta_net, gated_delta_net_submodules_attr, GatedDeltaNetSubmodules)
    setattr(gated_delta_net, gated_delta_rule_attr, torch_chunk_gated_delta_rule)
    sys.modules[module_name] = gated_delta_net
    gated_delta_net_module_attr = "gated_delta_net"
    setattr(ssm_pkg, gated_delta_net_module_attr, gated_delta_net)


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


def _env_json_dict(name: str) -> dict[str, Any]:
    value = os.getenv(name)
    if value is None or value == "":
        return {}
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{name} must be valid JSON object syntax: {exc.msg}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{name} must decode to a JSON object, got {type(parsed).__name__}")
    return parsed


def _env_rollout_weights_mode() -> str | None:
    value = os.getenv("ART_ROLLOUT_WEIGHTS_MODE")
    if value is None or value.strip() == "":
        return None
    mode = value.strip().lower()
    if mode not in {"lora", "merged"}:
        raise ValueError("ART_ROLLOUT_WEIGHTS_MODE must be one of: lora, merged")
    return mode


def _agent_vllm_engine_args(config: Phase6ModelConfig) -> dict[str, Any]:
    """Explicit agent vLLM batching knobs for 64-rollout Phase 6 waves."""

    args = {
        "max_lora_rank": config.max_lora_rank,
        "enable_prefix_caching": _env_bool("AGENT_VLLM_ENABLE_PREFIX_CACHING", True),
        "max_num_seqs": _env_int("AGENT_VLLM_MAX_NUM_SEQS", 64),
        "max_num_batched_tokens": _env_int("AGENT_VLLM_MAX_NUM_BATCHED_TOKENS", 32768),
    }
    args.update(_env_json_dict("AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON"))
    return args


def _install_vllm_trl_compat_shim() -> None:
    """Bridge TRL 0.20's old vLLM guided-decoding import on newer vLLM.

    ART 0.5.18 pins TRL 0.20, whose GRPOTrainer imports
    ``vllm.sampling_params.GuidedDecodingParams``.  Newer vLLM versions renamed
    that type to ``StructuredOutputsParams``.  We do not use guided decoding in
    Phase 6, but importing ART's UnslothService imports GRPOTrainer.  Providing
    the backwards-compatible alias keeps the official ART/TRL stack importable
    with the vLLM version installed by the backend environment.
    """

    try:
        sampling_params = importlib.import_module("vllm.sampling_params")
    except ImportError:
        return
    if hasattr(sampling_params, "GuidedDecodingParams"):
        return
    structured_outputs = getattr(sampling_params, "StructuredOutputsParams", None)
    if structured_outputs is not None:
        guided_decoding_attr = "GuidedDecodingParams"
        setattr(sampling_params, guided_decoding_attr, structured_outputs)


def create_trainable_model(config: Phase6ModelConfig) -> Any:
    """Create ``art.TrainableModel`` with Qwen LoRA defaults when supported.

    ART's public API has moved across releases.  Older/local versions exposed
    ``art.dev.LoRAConfig`` and ``InternalModelConfig``; newer releases rely on
    backend defaults and accept a much smaller ``TrainableModel`` constructor.
    Keep this factory version-tolerant so the CUDA server can run the A4 seed
    verification before we pin the final ART release.
    """

    _install_art_optional_import_stubs()
    _install_vllm_trl_compat_shim()
    try:
        import art  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - server-only dependency
        raise RuntimeError(
            "create_trainable_model requires openpipe-art in the server venv"
        ) from exc

    kwargs: dict[str, Any] = {
        "name": config.name,
        "project": config.project,
        "base_model": config.base_model,
    }
    dev = getattr(art, "dev", None)
    if config.include_lora_config and dev is not None and hasattr(dev, "LoRAConfig"):
        kwargs["lora_config"] = dev.LoRAConfig(
            rank=config.lora_rank,
            alpha=config.lora_alpha,
            target_modules=list(config.target_modules),
        )
    if dev is not None and hasattr(dev, "InitArgs") and hasattr(dev, "InternalModelConfig"):
        init_kwargs = {
            "max_seq_length": config.max_seq_length,
            "max_lora_rank": config.max_lora_rank,
            **config.extra_init_args,
        }
        internal_kwargs: dict[str, Any] = {"init_args": dev.InitArgs(**init_kwargs)}
        rollout_weights_mode = config.rollout_weights_mode or _env_rollout_weights_mode()
        if rollout_weights_mode is not None:
            internal_kwargs["rollout_weights_mode"] = rollout_weights_mode
        if config.trainer_gpu_ids is not None and config.inference_gpu_ids is not None:
            internal_kwargs["trainer_gpu_ids"] = list(config.trainer_gpu_ids)
            internal_kwargs["inference_gpu_ids"] = list(config.inference_gpu_ids)
        if config.extra_trainer_args:
            internal_kwargs["trainer_args"] = dict(config.extra_trainer_args)
        kwargs["_internal_config"] = dev.InternalModelConfig(**internal_kwargs)

    return art.TrainableModel(**kwargs)


def create_local_backend(config: Phase6BackendConfig | None = None) -> Any:
    """Create ART ``LocalBackend`` for CUDA server training."""

    cfg = config or Phase6BackendConfig()
    _install_art_optional_import_stubs()
    _install_vllm_trl_compat_shim()
    _install_agent_vllm_log_alias_patch()
    try:
        local_module = importlib.import_module("art.local")
    except ImportError:
        try:
            local_module = importlib.import_module("art.local.backend")
        except ImportError as exc:  # pragma: no cover - server-only dependency
            raise RuntimeError("create_local_backend requires openpipe-art[backend]") from exc
    local_backend_attr = "LocalBackend"
    LocalBackend = getattr(local_module, local_backend_attr)
    return LocalBackend(path=str(cfg.path))


def _agent_vllm_log_path() -> Path | None:
    explicit = os.getenv("AGENT_VLLM_LOG_PATH")
    if explicit:
        return Path(explicit)
    run_dir = os.getenv("RUN_DIR")
    if run_dir:
        return Path(run_dir) / "logs" / "agent_vllm_server.log"
    output_path = os.getenv("OUTPUT_PATH")
    if output_path:
        return Path(output_path).parent / "logs" / "agent_vllm_server.log"
    return None


def _install_agent_vllm_log_alias_patch() -> None:
    """Expose ART's managed agent vLLM stdout/stderr log at the run-dir path.

    ART already redirects the dedicated vLLM runtime subprocess to
    ``<model-output-dir>/logs/vllm-runtime.log``.  Phase 6 needs a stable,
    launcher-visible path under ``$RUN_DIR/logs`` for Role B.  Rather than
    changing the served model or process lifecycle, patch the runtime start hook
    to create a live symlink (hardlink/copy fallback) named
    ``agent_vllm_server.log`` after ART opens the real file.
    """

    try:
        runtime_module = importlib.import_module("art.vllm_runtime")
    except ImportError:  # pragma: no cover - ART not installed on dev machines
        return
    runtime_cls = getattr(runtime_module, "ManagedVllmRuntime", None)
    if runtime_cls is None or getattr(runtime_cls, "_phase6_agent_log_patch", False):
        return
    original_start = getattr(runtime_cls, "start", None)
    if not callable(original_start):
        return

    async def patched_start(
        self: Any, *args: Any, **kwargs: Any
    ) -> Any:  # pragma: no cover - server integration
        result = await original_start(self, *args, **kwargs)
        src = getattr(self, "log_path", None)
        dst = _agent_vllm_log_path()
        if src and dst is not None:
            _alias_log_file(Path(src), dst)
        return result

    runtime_cls.start = patched_start
    runtime_cls._phase6_agent_log_patch = True


def _alias_log_file(src: Path, dst: Path) -> None:
    try:
        src_abs = src.resolve()
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() or dst.is_symlink():
            try:
                if dst.resolve() == src_abs:
                    print(f"[phase6] agent vLLM server log: {dst} -> {src_abs}", flush=True)
                    return
            except OSError:
                pass
            dst.unlink()
        try:
            dst.symlink_to(src_abs)
        except OSError:
            try:
                os.link(src_abs, dst)
            except OSError:
                import shutil

                shutil.copy2(src_abs, dst)
        print(f"[phase6] agent vLLM server log: {dst} -> {src_abs}", flush=True)
    except Exception as exc:  # pragma: no cover - diagnostics must not break training
        print(f"[phase6] failed to alias agent vLLM server log {dst}: {exc}", flush=True)


async def register_model_with_backend(
    model_config: Phase6ModelConfig, backend_config: Phase6BackendConfig | None = None
) -> tuple[Any, Any]:
    """Create backend/model and register the model."""

    backend = create_local_backend(backend_config)
    model = create_trainable_model(model_config)
    openai_server_config = {
        "server_args": {
            # ART 0.5.17's readiness probe builds its client URL from the
            # configured server host.  If host is omitted, it probes
            # http://0.0.0.0:<port>/v1, which can fail even when uvicorn is
            # listening correctly.  Bind and probe localhost explicitly.
            "host": "127.0.0.1",
        },
        # The split vLLM runtime serves the agent LoRA through a dedicated
        # subprocess whose default max_lora_rank is 16.  InitArgs.max_lora_rank
        # only sizes the trainer, so the inference server must be told the LoRA
        # rank explicitly or it rejects rank-128 adapters at load time.
        "engine_args": _agent_vllm_engine_args(model_config),
    }
    try:
        await model.register(backend, _openai_client_config=openai_server_config)
    except TypeError as exc:
        if not _env_bool("ALLOW_AGENT_VLLM_CONFIG_FALLBACK", False):
            raise RuntimeError(
                "ART model.register does not accept _openai_client_config, so required "
                "Phase 6 agent vLLM batching args would be dropped. Upgrade ART or set "
                "ALLOW_AGENT_VLLM_CONFIG_FALLBACK=1 only for explicit local/dev fallback."
            ) from exc
        await model.register(backend)
    return model, backend


async def close_backend(backend: Any) -> None:
    """Best-effort shutdown of an ART backend (kills its vLLM subprocess).

    Without this, the backend's vLLM monitor thread stays blocked in
    ``subprocess.wait()`` and deadlocks ``asyncio.run()``'s loop teardown, which
    also leaks the inference GPU between runs.

    Merged-mode NCCL ``destroy_comm`` can hang forever; bound the await with
    ``PHASE6_ART_CLOSE_TIMEOUT_SECS`` (default 60) so failure cleanup cannot
    mask the original training/rollout exception indefinitely.
    """

    if backend is None:
        return
    close = getattr(backend, "close", None)
    if close is None:
        return

    import asyncio

    timeout_raw = os.getenv("PHASE6_ART_CLOSE_TIMEOUT_SECS", "60")
    try:
        timeout = float(timeout_raw)
    except ValueError:
        timeout = 60.0

    async def _close() -> None:
        with suppress(Exception):
            await close()

    if timeout <= 0:
        await _close()
        return

    try:
        await asyncio.wait_for(_close(), timeout=timeout)
    except TimeoutError:
        print(
            f"[phase6] ART backend.close timed out after {timeout:.0f}s; "
            "abandoning close to preserve failure diagnostics / avoid hang",
            flush=True,
        )


__all__ = [
    "DEFAULT_LORA_TARGET_MODULES",
    "Phase6BackendConfig",
    "Phase6ModelConfig",
    "create_local_backend",
    "create_trainable_model",
    "register_model_with_backend",
]
