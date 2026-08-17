"""Phase 6 A2/A5 minimal closed-loop launcher.

Server-only entrypoint.  Keep it in-repo so ART multiprocessing can safely
re-import the main module and so `/tmp` cleanup does not lose the launcher.
"""

# ruff: noqa: E402

from __future__ import annotations

import os

# Disable Unsloth's HF telemetry/statistics download, which hard-fails in
# offline/air-gapped environments (SSL EOF) during model load.  Must be set
# before unsloth is imported transitively via the ART backend below.
os.environ.setdefault("UNSLOTH_DISABLE_STATISTICS", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

# FlashInfer JIT-compiles its sampling kernel with `ninja` inside the vLLM
# runtime subprocess (which inherits this process's PATH).  The ninja binary
# ships in the vLLM runtime venv but its bin dir is not on PATH, so expose it.
_art_src = os.getenv("ART_SRC")
if _art_src:
    _vllm_bin = os.path.join(_art_src, "vllm_runtime", ".venv", "bin")
    if os.path.isdir(_vllm_bin) and _vllm_bin not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = _vllm_bin + os.pathsep + os.environ.get("PATH", "")

import asyncio
import json
import multiprocessing as mp
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from agentic_gov.reward import RewardConfig, frozen_v2_bundle_sha256
from agentic_gov.reward.adjudicator_limiter import LimitedAdjudicator
from agentic_gov.reward.cache import CachedAdjudicator
from agentic_gov.reward.schemas import RewardV3ConfigBinding
from agentic_gov.reward.v3_config_binding import build_v3_config_binding
from agentic_gov.runtime.frozen_simulator_backend import (
    FrozenSimulatorBackend,
    SimulatorGenerationConfig,
)
from agentic_gov.runtime.http_simulator_backend import HttpSimulatorBackend
from agentic_gov.runtime.tokenizer_config import normalize_tokenizer_dirs
from agentic_gov.verifier.adjudicator import OpenAIAdjudicator
from agentic_gov.verifier.nli import HttpNliChecker, LocalTransformersNliChecker
from phase6.art.adjudicator_telemetry import adjudicator_metrics_from_stats
from phase6.art.model_config import (
    Phase6BackendConfig,
    Phase6ModelConfig,
    close_backend,
    register_model_with_backend,
)
from phase6.art.rl_task_pool import load_rl_task_pool
from phase6.art.rollout import RewardClients, RolloutConfig, rollout_spec
from phase6.art.scenario_sampler import BucketKey, parse_bucket_list, parse_bucket_weights
from phase6.art.sim_server import SimServerHandle, start_sim_server
from phase6.art.tier0_stability import GradGuardConfig, TrainFuseConfig, normalize_lr_schedule
from phase6.art.train_grpo import GRPOTrainConfig, should_skip_art_close_on_success, train_grpo
from phase6.sr6_c0_range80_manifest_loader import (
    EXPECTED_BINDING_ID,
    EXPECTED_CONFIG_SHA256,
    EXPECTED_FREEZE_SHA256,
    EXPECTED_MANIFEST_SHA256,
    EXPECTED_SCHEDULE_SHA256,
)

V3_REWARD_FORMULA_VERSION = "phase6_reward_v3_terminal_gated_outcome"
SR6_V3_RUNTIME_TOKEN = "sr6-c0-range80-10step-mechanical-smoke-v1"
FORMAL_C0_C15_V3_RUNTIME_TOKEN = "formal-range80-c0-c15-v1"


def _assert_v3_runtime_gate() -> tuple[RewardV3ConfigBinding | None, str | None]:
    """Authorize Reward-v3 for hash-bound Range-80 smoke or formal C0→C15 only.

    Arbitrary env digests or booleans are not accepted.  The exact frozen
    binding_id + config_sha256 + freeze_sha256 + manifest_sha256 must match,
    and an owner-authorized runtime token must be present.
    """

    formula = os.getenv("REWARD_FORMULA_VERSION", "phase5_reward_v1")
    if formula != V3_REWARD_FORMULA_VERSION:
        return None, None

    token = os.getenv("PHASE6_REWARD_V3_RUNTIME_AUTHORIZATION", "")
    binding_id = os.getenv("REWARD_V3_BINDING_ID", "")
    config_sha = os.getenv("REWARD_V3_CONFIG_SHA256", "")
    freeze_sha = os.getenv("REWARD_V3_FREEZE_SHA256", "")
    manifest_sha = os.getenv("EXACT_CANDIDATE_MANIFEST_SHA256", "")
    manifest_path = os.getenv("EXACT_CANDIDATE_MANIFEST_PATH", "")
    mode = os.getenv("EXACT_MANIFEST_MODE", "smoke").strip() or "smoke"
    schedule_sha = os.getenv("EXACT_FORMAL_SCHEDULE_SHA256", "")
    schedule_path = os.getenv("EXACT_FORMAL_SCHEDULE_PATH", "")

    base_ok = (
        binding_id == EXPECTED_BINDING_ID
        and config_sha == EXPECTED_CONFIG_SHA256
        and freeze_sha == EXPECTED_FREEZE_SHA256
        and manifest_sha == EXPECTED_MANIFEST_SHA256
        and bool(manifest_path.strip())
    )
    if mode == "t4_phase_d":
        # P5-T4 Phase D (disposable 10-step smoke): same reward binding/config
        # as SR6, but the exact task surface is the frozen T4 schedule prefix
        # (phase_d adapter), not the Range-80 pool.  Freeze/manifest/schedule
        # pins come from phase6.plan030_p5_t4_phase_d; the token is T4-only so
        # an SR6 token can never authorize a T4 surface or vice versa.
        from phase6.plan030_p5_t4_phase_d import (
            PHASE_D_MANIFEST_SHA256,
            PHASE_D_SCHEDULE_SHA256,
            T4_PHASE_D_V3_RUNTIME_TOKEN,
        )

        base_ok = (
            binding_id == EXPECTED_BINDING_ID
            and config_sha == EXPECTED_CONFIG_SHA256
            and manifest_sha == PHASE_D_MANIFEST_SHA256
            and bool(manifest_path.strip())
        )
        token_ok = token == T4_PHASE_D_V3_RUNTIME_TOKEN
        schedule_ok = schedule_sha == PHASE_D_SCHEDULE_SHA256
    elif mode == "t4_phase_e1":
        # P5-T4 Phase E1 (formal wave steps 1–100 / 6400 base rollouts).
        from phase6.plan030_p5_t4_phase_e1 import (
            PHASE_E1_MANIFEST_SHA256,
            PHASE_E1_SCHEDULE_SHA256,
            T4_PHASE_E1_V3_RUNTIME_TOKEN,
        )

        base_ok = (
            binding_id == EXPECTED_BINDING_ID
            and config_sha == EXPECTED_CONFIG_SHA256
            and manifest_sha == PHASE_E1_MANIFEST_SHA256
            and bool(manifest_path.strip())
        )
        token_ok = token == T4_PHASE_E1_V3_RUNTIME_TOKEN
        schedule_ok = schedule_sha == PHASE_E1_SCHEDULE_SHA256
    elif mode == "t4_phase_e2":
        from phase6.plan030_p5_t4_phase_e2 import (
            PHASE_E2_MANIFEST_SHA256,
            PHASE_E2_SCHEDULE_SHA256,
            T4_PHASE_E2_V3_RUNTIME_TOKEN,
        )

        base_ok = (
            binding_id == EXPECTED_BINDING_ID
            and config_sha == EXPECTED_CONFIG_SHA256
            and manifest_sha == PHASE_E2_MANIFEST_SHA256
            and bool(manifest_path.strip())
        )
        token_ok = token == T4_PHASE_E2_V3_RUNTIME_TOKEN
        schedule_ok = schedule_sha == PHASE_E2_SCHEDULE_SHA256
    elif mode == "t4_phase_e3":
        from phase6.plan030_p5_t4_phase_e3 import (
            PHASE_E3_MANIFEST_SHA256,
            PHASE_E3_SCHEDULE_SHA256,
            T4_PHASE_E3_V3_RUNTIME_TOKEN,
        )

        base_ok = (
            binding_id == EXPECTED_BINDING_ID
            and config_sha == EXPECTED_CONFIG_SHA256
            and manifest_sha == PHASE_E3_MANIFEST_SHA256
            and bool(manifest_path.strip())
        )
        token_ok = token == T4_PHASE_E3_V3_RUNTIME_TOKEN
        schedule_ok = schedule_sha == PHASE_E3_SCHEDULE_SHA256
    elif mode == "t4_phase_e4":
        from phase6.plan030_p5_t4_phase_e4 import (
            PHASE_E4_MANIFEST_SHA256,
            PHASE_E4_SCHEDULE_SHA256,
            T4_PHASE_E4_V3_RUNTIME_TOKEN,
        )

        base_ok = (
            binding_id == EXPECTED_BINDING_ID
            and config_sha == EXPECTED_CONFIG_SHA256
            and manifest_sha == PHASE_E4_MANIFEST_SHA256
            and bool(manifest_path.strip())
        )
        token_ok = token == T4_PHASE_E4_V3_RUNTIME_TOKEN
        schedule_ok = schedule_sha == PHASE_E4_SCHEDULE_SHA256
    elif mode == "t4_phase_e5":
        from phase6.plan030_p5_t4_phase_e5 import (
            PHASE_E5_MANIFEST_SHA256,
            PHASE_E5_SCHEDULE_SHA256,
            T4_PHASE_E5_V3_RUNTIME_TOKEN,
        )

        base_ok = (
            binding_id == EXPECTED_BINDING_ID
            and config_sha == EXPECTED_CONFIG_SHA256
            and manifest_sha == PHASE_E5_MANIFEST_SHA256
            and bool(manifest_path.strip())
        )
        token_ok = token == T4_PHASE_E5_V3_RUNTIME_TOKEN
        schedule_ok = schedule_sha == PHASE_E5_SCHEDULE_SHA256
    elif mode == "formal_c0_c15":
        token_ok = token == FORMAL_C0_C15_V3_RUNTIME_TOKEN
        schedule_ok = (
            schedule_sha == EXPECTED_SCHEDULE_SHA256 and bool(schedule_path.strip())
        )
    else:
        token_ok = token == SR6_V3_RUNTIME_TOKEN
        schedule_ok = True
    if not (base_ok and token_ok and schedule_ok):
        surface = (
            "T4 Phase-D schedule-prefix surface"
            if mode == "t4_phase_d"
            else "T4 Phase-E2 schedule-prefix surface"
            if mode == "t4_phase_e2"
            else "T4 Phase-E3 schedule-prefix surface"
            if mode == "t4_phase_e3"
            else "T4 Phase-E4 schedule-prefix surface"
            if mode == "t4_phase_e4"
            else "T4 Phase-E5 schedule-prefix surface"
            if mode == "t4_phase_e5"
            else "T4 Phase-E1 schedule-prefix surface"
            if mode == "t4_phase_e1"
            else "Range-80 surface"
        )
        raise RuntimeError(
            "Reward v3 runtime refused: missing or mismatched hash-bound "
            f"{surface} (mode={mode}; binding/config/"
            "freeze/manifest/token[/schedule]). Silent v1 fallback is forbidden "
            "when REWARD_FORMULA_VERSION=v3."
        )

    config = RewardConfig(
        reward_formula_version=V3_REWARD_FORMULA_VERSION,
        nli_bundle_sha256=frozen_v2_bundle_sha256(),
    )
    binding = build_v3_config_binding(config, binding_id=EXPECTED_BINDING_ID)
    if binding.config_sha256 != EXPECTED_CONFIG_SHA256:
        raise RuntimeError(
            f"Reward v3 live config_sha256 drifted: {binding.config_sha256} "
            f"!= {EXPECTED_CONFIG_SHA256}"
        )
    print(
        f"[phase6] Reward-v3 runtime authorized: mode={mode} binding={EXPECTED_BINDING_ID} "
        f"config_sha={EXPECTED_CONFIG_SHA256} "
        + (
            f"manifest_sha={manifest_sha} schedule_sha={schedule_sha}"
            if mode
            in {
                "t4_phase_d",
                "t4_phase_e1",
                "t4_phase_e2",
                "t4_phase_e3",
                "t4_phase_e4",
                "t4_phase_e5",
            }
            else f"freeze_sha={EXPECTED_FREEZE_SHA256}"
        ),
        flush=True,
    )
    return binding, EXPECTED_BINDING_ID


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


def _env_optional_int(name: str, default: int | None = None) -> int | None:
    value = os.getenv(name)
    if value is None:
        return default
    value = value.strip()
    if value == "" or value.lower() in {"none", "null", "all"}:
        return None
    return int(value)


def _env_float(name: str, default: float) -> float:
    return float(os.getenv(name, str(default)))


def _env_optional_float(name: str, default: float | None = None) -> float | None:
    value = os.getenv(name)
    if value is None:
        return default
    value = value.strip()
    if value == "" or value.lower() in {"none", "null"}:
        return None
    return float(value)


def _env_optional_path(name: str) -> Path | None:
    value = os.getenv(name)
    if value is None:
        return None
    value = value.strip()
    if value == "" or value.lower() in {"none", "null"}:
        return None
    return Path(value)


def _env_optional_bucket_weights(name: str) -> dict[BucketKey, float] | None:
    value = os.getenv(name)
    if value is None or not value.strip():
        return None
    return parse_bucket_weights(value)


def _train_fuse_config() -> TrainFuseConfig:
    # Deprecation warnings for old env names that silently changed defaults
    if os.getenv("PHASE6_FUSE_ENTROPY_MULTIPLIER") is not None:
        print(
            "[phase6] PHASE6_FUSE_ENTROPY_MULTIPLIER is explicitly set; "
            "note that the tiered default changed from 2.0 to 2.5 "
            "(B-class relative threshold, never stops directly)",
            flush=True,
        )
    if os.getenv("PHASE6_FUSE_GRAD_NORM_THRESHOLD") is not None:
        print(
            "[phase6] DEPRECATED: PHASE6_FUSE_GRAD_NORM_THRESHOLD is no longer used "
            "for direct stop. Use PHASE6_FUSE_GRAD_NORM_MULTIPLIER and "
            "PHASE6_FUSE_GRAD_NORM_ABS_FLOOR for B-class relative threshold.",
            flush=True,
        )
    if os.getenv("PHASE6_FUSE_QUALITY_HARD_MIN_STEP") is not None:
        print(
            "[phase6] DEPRECATED: PHASE6_FUSE_QUALITY_HARD_MIN_STEP is no longer used. "
            "A-class is always online in the tiered fuse mechanism.",
            flush=True,
        )
    return TrainFuseConfig(
        enabled=_env_bool("PHASE6_TRAIN_FUSE_ENABLED", False),
        # A-class: quality signals
        format_failure_threshold=_env_float("PHASE6_FUSE_FORMAT_FAILURE_THRESHOLD", 0.05),
        hard_violation_threshold=_env_float("PHASE6_FUSE_HARD_VIOLATION_THRESHOLD", 0.05),
        quality_consecutive_steps=_env_int("PHASE6_FUSE_QUALITY_CONSECUTIVE_STEPS", 2),
        # A-class probe (confirm-before-kill)
        probe_enabled=_env_bool("PHASE6_FUSE_PROBE_ENABLED", True),
        probe_task_count=_env_int("PHASE6_FUSE_PROBE_TASK_COUNT", 50),
        probe_cooldown_steps=_env_int("PHASE6_FUSE_PROBE_COOLDOWN_STEPS", 3),
        probe_format_failure_threshold=_env_float(
            "PHASE6_FUSE_PROBE_FORMAT_FAILURE_THRESHOLD", 0.05
        ),
        probe_hard_violation_threshold=_env_float(
            "PHASE6_FUSE_PROBE_HARD_VIOLATION_THRESHOLD", 0.05
        ),
        # B-class: grad_norm (relative threshold, never stops directly)
        grad_norm_multiplier=_env_float("PHASE6_FUSE_GRAD_NORM_MULTIPLIER", 7.0),
        grad_norm_rolling_window=_env_int("PHASE6_FUSE_GRAD_NORM_ROLLING_WINDOW", 20),
        grad_norm_abs_floor=_env_float("PHASE6_FUSE_GRAD_NORM_ABS_FLOOR", 2.0),
        grad_norm_consecutive_steps=_env_int("PHASE6_FUSE_GRAD_NORM_CONSECUTIVE_STEPS", 2),
        grad_norm_min_history=_env_int("PHASE6_FUSE_GRAD_NORM_MIN_HISTORY", 5),
        # B-class: entropy (relative threshold, never stops directly)
        # Default 2.5: entropy healthy relative multiplier is 2-3x (not 6-8x like grad_norm)
        entropy_multiplier=_env_float("PHASE6_FUSE_ENTROPY_MULTIPLIER", 2.5),
        entropy_rolling_window=_env_int("PHASE6_FUSE_ENTROPY_ROLLING_WINDOW", 20),
        entropy_abs_floor=_env_float("PHASE6_FUSE_ENTROPY_ABS_FLOOR", 0.8),
        entropy_consecutive_steps=_env_int("PHASE6_FUSE_ENTROPY_CONSECUTIVE_STEPS", 2),
        entropy_min_history=_env_int("PHASE6_FUSE_ENTROPY_MIN_HISTORY", 5),
        # C-class: drift / numerical (hard fuse, unchanged)
        prob_ratio_max_threshold=_env_float("PHASE6_FUSE_PROB_RATIO_MAX_THRESHOLD", 4.0),
        clip_frac_high_threshold=_env_float("PHASE6_FUSE_CLIP_FRAC_HIGH_THRESHOLD", 1e-3),
        clip_frac_high_hard_stop=_env_bool("PHASE6_FUSE_CLIP_FRAC_HIGH_HARD_STOP", False),
        # D-class: calibration protocol
        calibration_steps=_env_int("PHASE6_FUSE_CALIBRATION_STEPS", 10),
        calibration_enabled=_env_bool("PHASE6_FUSE_CALIBRATION_ENABLED", False),
        # Grad guard skip telemetry
        grad_guard_skip_warn_window=_env_int("PHASE6_GRAD_GUARD_SKIP_WARN_WINDOW", 20),
        grad_guard_skip_warn_threshold=_env_int("PHASE6_GRAD_GUARD_SKIP_WARN_THRESHOLD", 3),
        # Deprecated (kept for backward-compat env parsing, no longer used)
        grad_norm_threshold=_env_float("PHASE6_FUSE_GRAD_NORM_THRESHOLD", 2.0),
        quality_hard_min_step=_env_int("PHASE6_FUSE_QUALITY_HARD_MIN_STEP", 0),
    )


def _grad_guard_config() -> GradGuardConfig:
    return GradGuardConfig(
        enabled=_env_bool("PHASE6_GRAD_GUARD_ENABLED", False),
        rolling_window=_env_int("PHASE6_GRAD_GUARD_ROLLING_WINDOW", 20),
        multiplier=_env_float("PHASE6_GRAD_GUARD_MULTIPLIER", 10.0),
        abs_floor=_env_float("PHASE6_GRAD_GUARD_ABS_FLOOR", 2.0),
    )


def _env_lr_schedule() -> str:
    return normalize_lr_schedule(os.getenv("LR_SCHEDULE", "constant"))


def _env_task_type_filter() -> set[str] | None:
    value = os.getenv("TASK_TYPE", "account_balance_query").strip()
    if value == "" or value.lower() in {"all", "none", "null"}:
        return None
    out = {part.strip() for part in value.split(",") if part.strip()}
    return out or None


def make_nli() -> Any:
    endpoint = os.getenv("NLI_ENDPOINT")
    if endpoint:
        if _env_bool("NLI_ENDPOINT_HEALTH_CHECK", os.getenv("MODE", "smoke").lower() == "train"):
            _check_nli_endpoint(endpoint)
        return HttpNliChecker(endpoint)
    require_endpoint = _env_bool(
        "REQUIRE_NLI_ENDPOINT",
        os.getenv("MODE", "smoke").lower() == "train",
    )
    if require_endpoint:
        raise RuntimeError(
            "NLI_ENDPOINT is required for Phase 6 throughput training; "
            "start the batched NLI service or set REQUIRE_NLI_ENDPOINT=0 for explicit local/dev fallback"
        )
    return LocalTransformersNliChecker(device=os.getenv("NLI_DEVICE", "cpu"))


def _check_nli_endpoint(endpoint: str) -> None:
    health_url = endpoint.rstrip("/") + "/health"
    try:
        with urllib.request.urlopen(
            health_url, timeout=_env_float("NLI_HEALTH_TIMEOUT", 10.0)
        ) as resp:
            if resp.status == 200:
                return
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(f"NLI_ENDPOINT health check failed for {health_url}: {exc}") from exc
    raise RuntimeError(f"NLI_ENDPOINT health check failed for {health_url}")


def make_adjudicator() -> Any | None:
    """Build the optional Phase 5 hybrid LLM adjudicator from env only."""

    if not _env_bool("USE_ADJUDICATOR", False):
        return None
    cache_env = os.getenv("ADJUDICATOR_CACHE_PATH")
    if cache_env is not None and cache_env.strip().lower() in {"", "none", "null", "off"}:
        cache_path = None
    elif cache_env:
        cache_path = Path(cache_env)
    else:
        art_dir = os.getenv("ART_DIR")
        cache_path = Path(art_dir) / "adjudicator_cache.json" if art_dir else None

    inner: Any = OpenAIAdjudicator(
        model_id=(
            os.getenv("AGENTIC_GOV_ADJUDICATOR_MODEL")
            or os.getenv("ADJUDICATOR_MODEL")
            or "deepseek-v4-flash"
        ),
        base_url=os.getenv("OPENAI_BASE_URL"),
        enable_thinking=_env_bool("ADJUDICATOR_ENABLE_THINKING", False),
        timeout=_env_float("ADJUDICATOR_TIMEOUT", 30.0),
        max_tokens=_env_int("ADJUDICATOR_MAX_TOKENS", 800),
        empty_response_retries=_env_int("ADJUDICATOR_EMPTY_RESPONSE_RETRIES", 2),
        request_retries=_env_int("ADJUDICATOR_REQUEST_RETRIES", 3),
        retry_delay_seconds=_env_float("ADJUDICATOR_RETRY_DELAY_SECONDS", 0.5),
    )
    adjudicator_limit = _env_int("ADJUDICATOR_MAX_CONCURRENCY", 0)
    if adjudicator_limit > 0:
        inner = LimitedAdjudicator(inner, adjudicator_limit)
    return CachedAdjudicator(
        inner,
        cache_path=cache_path,
        # Default to exit-time flush: reward calls are mostly cache misses during RL,
        # so rewriting the whole JSON file on every miss becomes pure barrier overhead.
        flush_every=_env_int("ADJUDICATOR_CACHE_FLUSH_EVERY", 0),
    )


def reward_config() -> RewardConfig:
    formula = os.getenv("REWARD_FORMULA_VERSION", "phase5_reward_v1")
    return RewardConfig(
        reward_formula_version=formula,
        nli_bundle_sha256=frozen_v2_bundle_sha256(),
    )


def _reward_clients(
    *,
    nli_checker: Any,
    adjudicator: Any,
    v3_binding: RewardV3ConfigBinding | None,
    expected_binding_id: str | None,
) -> RewardClients:
    return RewardClients(
        nli_checker=nli_checker,
        adjudicator=adjudicator,
        reward_config=reward_config(),
        v3_config_binding=v3_binding,
        expected_v3_config_binding_id=expected_binding_id,
    )


def _sim_generation_config() -> SimulatorGenerationConfig:
    return SimulatorGenerationConfig(
        temperature=_env_float("SIM_TEMP", 0.6),
        top_p=_env_float("SIM_TOP_P", 0.9),
        max_tokens=_env_int("SIM_MAX_TOKENS", 512),
    )


def _sim_server_log_path() -> str:
    base = os.getenv("OUTPUT_PATH")
    log_dir = Path(base).parent if base else Path(os.environ.get("ART_DIR", "."))
    return str(log_dir / "sim_vllm_server.log")


def build_simulator() -> tuple[Any, SimServerHandle | None]:
    """Return ``(simulator_backend, sim_server_handle_or_None)``.

    ``SIM_BACKEND=inprocess`` keeps the legacy in-process vLLM simulator (only
    works when ``vllm`` is importable in the launcher venv).  The default
    ``http`` backend serves the simulator out-of-process via ``vllm_runtime``.
    """

    normalize_tokenizer_dirs([os.environ["SIM_TOKENIZER"], os.environ["SIM_BASE"]])
    backend = os.getenv("SIM_BACKEND", "http").lower()

    if backend == "inprocess":
        simulator: Any = FrozenSimulatorBackend(
            model_name_or_path=os.environ["SIM_BASE"],
            lora_path=os.environ["SIM_LORA"],
            tokenizer_name_or_path=os.environ["SIM_TOKENIZER"],
            generation_config=_sim_generation_config(),
            llm_kwargs={
                "gpu_memory_utilization": _env_float("SIM_GPU_UTIL", 0.25),
                "max_model_len": _env_int("SIM_MAX_MODEL_LEN", 4096),
            },
        )
        return simulator, None

    endpoint = os.getenv("SIM_ENDPOINT")
    if endpoint:
        simulator = HttpSimulatorBackend(
            base_url=endpoint,
            served_model_name=os.getenv("SIM_SERVED_MODEL_NAME", "simulator_sft"),
            tokenizer_name_or_path=os.environ["SIM_TOKENIZER"],
            generation_config=_sim_generation_config(),
        )
        return simulator, None

    art_src = os.environ["ART_SRC"]
    handle = start_sim_server(
        vllm_python=os.path.join(art_src, "vllm_runtime", ".venv", "bin", "python"),
        model=os.environ["SIM_BASE"],
        log_path=_sim_server_log_path(),
        lora_path=os.environ["SIM_LORA"],
        lora_name=os.getenv("SIM_SERVED_MODEL_NAME", "simulator_sft"),
        tokenizer=os.environ["SIM_TOKENIZER"],
        gpu_id=os.getenv("SIM_GPU_ID", "0"),
        gpu_util=_env_float("SIM_GPU_UTIL", 0.25),
        max_model_len=_env_int("SIM_MAX_MODEL_LEN", 4096),
        max_lora_rank=_env_int("SIM_MAX_LORA_RANK", 64),
        enable_prefix_caching=_env_bool("SIM_VLLM_ENABLE_PREFIX_CACHING", True),
        max_num_seqs=_env_int("SIM_VLLM_MAX_NUM_SEQS", 64),
        max_num_batched_tokens=_env_int("SIM_VLLM_MAX_NUM_BATCHED_TOKENS", 32768),
        ready_timeout=_env_float("SIM_SERVER_READY_TIMEOUT", 600.0),
    )
    simulator = HttpSimulatorBackend(
        base_url=handle.base_url,
        served_model_name=handle.served_model_name,
        tokenizer_name_or_path=os.environ["SIM_TOKENIZER"],
        generation_config=_sim_generation_config(),
    )
    return simulator, handle


def model_config() -> Phase6ModelConfig:
    mode = os.getenv("MODE", "smoke")
    dedicated = _env_bool("DEDICATED", False)
    default_include_lora = mode == "train"
    normalize_tokenizer_dirs([os.environ["MERGED_AGENT"]])
    return Phase6ModelConfig(
        name=os.getenv("ART_MODEL_NAME", f"agent-grpo-minloop-{mode}"),
        project=os.getenv("ART_PROJECT", "agentic-gov-phase6-minloop"),
        base_model=os.environ["MERGED_AGENT"],
        include_lora_config=_env_bool("INCLUDE_LORA_CONFIG", default_include_lora),
        lora_rank=_env_int("LORA_RANK", 128),
        lora_alpha=_env_int("LORA_ALPHA", 64),
        trainer_gpu_ids=(0,) if dedicated else None,
        inference_gpu_ids=(1,) if dedicated else None,
        max_seq_length=_env_int("MAX_SEQ_LENGTH", 8192),
        max_lora_rank=_env_int("MAX_LORA_RANK", 128),
        extra_init_args={"load_in_4bit": _env_bool("ART_LOAD_IN_4BIT", False)},
    )


def backend_config() -> Phase6BackendConfig:
    return Phase6BackendConfig(path=Path(os.environ["ART_DIR"]))


def rollout_config() -> RolloutConfig:
    # ADJUDICATOR_MAX_CONCURRENCY is applied inside make_adjudicator() at the
    # live LLM-judge boundary only.  A whole-reward cap must be opt-in and
    # separately named so NLI/deterministic reward work is not throttled by the
    # adjudicator setting.
    reward_limit = _env_int("REWARD_MAX_CONCURRENCY", 0)
    return RolloutConfig(
        max_turns=_env_int("MAX_TURNS", 8),
        temperature=_env_float("AGENT_TEMP", 1.0),
        top_p=_env_float("AGENT_TOP_P", 0.95),
        max_completion_tokens=_env_int("AGENT_MAX_TOKENS", 1024),
        reward_limiter=asyncio.Semaphore(reward_limit) if reward_limit > 0 else None,
    )


def scenarios() -> list[Any]:
    out = load_rl_task_pool(
        dataset_root=Path(os.getenv("STREAM1", "phase3/datasets/stream1_v1.0")),
        split=os.getenv("SPLIT", "train"),
        task_type_filter=_env_task_type_filter(),
        max_tasks=_env_optional_int("MAX_TRAIN_TASKS", 1),
    )
    if not out:
        raise RuntimeError("no scenario loaded")
    return out


async def smoke() -> dict[str, Any]:
    v3_binding, expected_binding_id = _assert_v3_runtime_gate()
    model, backend = await register_model_with_backend(model_config(), backend_config())
    simulator, sim_server = build_simulator()
    try:
        artifacts = await rollout_spec(
            model,
            scenarios()[0],
            simulator=simulator,
            reward_clients=_reward_clients(
                nli_checker=make_nli(),
                adjudicator=make_adjudicator(),
                v3_binding=v3_binding,
                expected_binding_id=expected_binding_id,
            ),
            config=rollout_config(),
        )
    finally:
        if sim_server is not None:
            sim_server.terminate()
        await close_backend(backend)

    roles = [
        item.get("role") for item in artifacts.spec.messages_and_choices if isinstance(item, dict)
    ]
    tool_contents = [
        item.get("content", "")
        for item in artifacts.spec.messages_and_choices
        if isinstance(item, dict) and item.get("role") == "tool"
    ]
    summary = {
        "task_id": artifacts.task.task_id,
        "terminated_by": artifacts.episode_result.terminated_by,
        "reward": artifacts.spec.reward,
        "roles": roles,
        "tool_turn_count": len(tool_contents),
        "first_tool_content": tool_contents[0] if tool_contents else None,
        "metrics": artifacts.spec.metrics,
    }

    if "observation" in roles:
        raise RuntimeError("BAD: ART trajectory still contains observation role")
    if any('"data"' in content or "runtime_flags_delta" in content for content in tool_contents):
        raise RuntimeError("BAD: tool observation not compact SFT shape")
    return summary


async def train() -> dict[str, Any]:
    v3_binding, expected_binding_id = _assert_v3_runtime_gate()
    exact_manifest = _env_optional_path("EXACT_CANDIDATE_MANIFEST_PATH")
    exact_stream1 = _env_optional_path("EXACT_MANIFEST_STREAM1_TASK_DIR") or _env_optional_path(
        "STREAM1_TASK_DIR"
    )
    exact_ledger = _env_optional_path("EXACT_EXPOSURE_LEDGER_PATH")
    exact_mode = (os.getenv("EXACT_MANIFEST_MODE") or "smoke").strip() or "smoke"
    exact_schedule = _env_optional_path("EXACT_FORMAL_SCHEDULE_PATH")
    if exact_manifest is not None:
        if _env_bool("LEARNABILITY_POOL_ENABLED", False) or _env_bool(
            "VARIANCE_AWARE_SAMPLING", False
        ):
            raise RuntimeError(
                "exact candidate manifest forbids learnability pool and variance-aware sampling"
            )
        # T4 Phase-D/E1 manifests embed full canonical task payloads (frozen
        # membership), so no stream1 task-dir join is required; the SR6
        # Range-80 skeleton does need it.
        if (
            exact_mode
            not in {
                "t4_phase_d",
                "t4_phase_e1",
                "t4_phase_e2",
                "t4_phase_e3",
                "t4_phase_e4",
                "t4_phase_e5",
            }
            and exact_stream1 is None
        ):
            raise RuntimeError(
                "EXACT_CANDIDATE_MANIFEST_PATH requires EXACT_MANIFEST_STREAM1_TASK_DIR "
                "or STREAM1_TASK_DIR"
            )
        if os.getenv("REWARD_FORMULA_VERSION") != V3_REWARD_FORMULA_VERSION:
            raise RuntimeError(
                "exact Range-80 path requires Reward-v3 "
                f"({V3_REWARD_FORMULA_VERSION}); silent v1 fallback forbidden"
            )
        if exact_mode == "formal_c0_c15" and exact_schedule is None:
            raise RuntimeError(
                "formal_c0_c15 requires EXACT_FORMAL_SCHEDULE_PATH for audit schedule binding"
            )
        if (
            exact_mode
            in {
                "t4_phase_d",
                "t4_phase_e1",
                "t4_phase_e2",
                "t4_phase_e3",
                "t4_phase_e4",
                "t4_phase_e5",
            }
            and exact_schedule is None
        ):
            raise RuntimeError(
                f"{exact_mode} requires EXACT_FORMAL_SCHEDULE_PATH for T4 schedule audit binding"
            )
    simulator, sim_server = build_simulator()
    adjudicator = make_adjudicator()
    try:
        run_metadata = await train_grpo(
            model_config=model_config(),
            backend_config=backend_config(),
            train_config=GRPOTrainConfig(
                dataset_root=Path(os.getenv("STREAM1", "phase3/datasets/stream1_v1.0")),
                split=os.getenv("SPLIT", "train"),
                train_steps=_env_int("TRAIN_STEPS", 2),
                groups_per_step=_env_int("GROUPS_PER_STEP", 1),
                group_size_k=_env_int("GROUP_SIZE_K", 4),
                learning_rate=_env_float("LR", 1e-5),
                lr_schedule=_env_lr_schedule(),
                lr_start=_env_optional_float("LR_START"),
                lr_end=_env_optional_float("LR_END"),
                max_train_tasks=_env_optional_int("MAX_TRAIN_TASKS", 1),
                max_val_tasks=_env_optional_int("MAX_VAL_TASKS"),
                val_interval_steps=_env_int("VAL_INTERVAL_STEPS", 1),
                val_groups_per_step=_env_int("VAL_GROUPS_PER_STEP", 4),
                seed=_env_int("SEED", 20260609),
                loan_escalate_min_fraction=_env_float("LOAN_ESCALATE_MIN_FRACTION", 0.0),
                task_type_filter=_env_task_type_filter(),
                checkpoint_cleanup_interval_steps=_env_int("CHECKPOINT_CLEANUP_INTERVAL_STEPS", 1),
                checkpoint_cleanup_metric=os.getenv(
                    "CHECKPOINT_CLEANUP_METRIC", "val/strict_success"
                ),
                kl_penalty_coef=_env_float("KL_PENALTY_COEF", 0.04),
                variance_aware_sampling=_env_bool("VARIANCE_AWARE_SAMPLING", False),
                variance_aware_target_fraction=_env_float("VARIANCE_AWARE_TARGET_FRACTION", 0.0),
                variance_aware_baseline_mode=os.getenv("VARIANCE_AWARE_BASELINE_MODE", "natural"),
                variance_aware_bucket_weights=_env_optional_bucket_weights(
                    "VARIANCE_AWARE_BUCKET_WEIGHTS"
                ),
                variance_aware_baseline_excluded_buckets=frozenset(
                    parse_bucket_list(os.getenv("VARIANCE_AWARE_BASELINE_EXCLUDED_BUCKETS"))
                ),
                variance_aware_boundary_canary_interval_steps=_env_int(
                    "VARIANCE_AWARE_BOUNDARY_CANARY_INTERVAL_STEPS", 0
                ),
                variance_aware_boundary_canary_buckets=parse_bucket_list(
                    os.getenv("VARIANCE_AWARE_BOUNDARY_CANARY_BUCKETS")
                ),
                train_fuse=_train_fuse_config(),
                grad_guard=_grad_guard_config(),
                learnability_pool_enabled=_env_bool("LEARNABILITY_POOL_ENABLED", False),
                learnability_sidecar_path=(
                    Path(os.environ["LEARNABILITY_SIDECAR_PATH"])
                    if os.getenv("LEARNABILITY_SIDECAR_PATH")
                    else None
                ),
                learnability_learnable_fraction=_env_float("LEARNABILITY_LEARNABLE_FRACTION", 0.8),
                learnability_easy_canary_fraction=_env_float(
                    "LEARNABILITY_EASY_CANARY_FRACTION", 0.1
                ),
                learnability_curriculum_bridge_fraction=_env_float(
                    "LEARNABILITY_CURRICULUM_BRIDGE_FRACTION", 0.1
                ),
                learnability_require_full_coverage=_env_bool(
                    "LEARNABILITY_REQUIRE_FULL_COVERAGE", True
                ),
                learnability_allow_legacy_fallback=_env_bool(
                    "LEARNABILITY_ALLOW_LEGACY_FALLBACK", False
                ),
                learnability_v2_route_path=_env_optional_path("LEARNABILITY_V2_ROUTE_PATH"),
                learnability_selection_audit_path=_env_optional_path(
                    "LEARNABILITY_SELECTION_AUDIT_PATH"
                ),
                learnability_outcome_audit_path=_env_optional_path(
                    "LEARNABILITY_OUTCOME_AUDIT_PATH"
                ),
                learnability_v2_t7_task_path=Path(
                    os.getenv(
                        "LEARNABILITY_V2_T7_TASK_PATH",
                        "phase6/data/hard_instances_v1/hard_tasks_v1.jsonl",
                    )
                ),
                learnability_v2_t7_manifest_path=Path(
                    os.getenv(
                        "LEARNABILITY_V2_T7_MANIFEST_PATH",
                        "phase6/runs/s3_control/cuda-t7-hard-probe/evidence/"
                        "classification/training_manifest.jsonl",
                    )
                ),
                # S3-R2 F2: default off; T4-R2 packet sets PHASE6_F2_DESAT_SURFACE=1
                f2_desat_surface_enabled=_env_bool("PHASE6_F2_DESAT_SURFACE", False),
                a4_residual_accounting_enabled=_env_bool("PHASE6_A4_RESIDUAL_ACCOUNTING", False),
                exact_candidate_manifest_path=exact_manifest,
                exact_manifest_stream1_task_dir=exact_stream1,
                exact_exposure_ledger_path=exact_ledger,
                exact_manifest_mode=exact_mode,
                exact_formal_schedule_path=exact_schedule,
            ),
            simulator=simulator,
            reward_clients=_reward_clients(
                nli_checker=make_nli(),
                adjudicator=adjudicator,
                v3_binding=v3_binding,
                expected_binding_id=expected_binding_id,
            ),
            rollout_config=rollout_config(),
        )
    finally:
        if isinstance(adjudicator, CachedAdjudicator):
            adjudicator.flush()
        if sim_server is not None:
            sim_server.terminate()
    summary: dict[str, Any] = {"status": "train_completed"}
    if run_metadata:
        summary.update(run_metadata)
    if should_skip_art_close_on_success():
        summary.update(
            {
                "rollout_weights_mode": os.getenv("ART_ROLLOUT_WEIGHTS_MODE", "unspecified"),
                "cleanup_status": "art_close_skipped",
                "cleanup_mode": "skip_art_close_then_hard_exit",
                "art_close_skipped": True,
                "cleanup_reason": "ART merged NCCL destroy_comm can hang after successful training",
            }
        )
    if isinstance(adjudicator, CachedAdjudicator):
        stats = adjudicator.stats()
        metrics = adjudicator_metrics_from_stats(stats)
        summary["adjudicator"] = stats
        summary["adjudicator_metrics"] = metrics
        _log_adjudicator_metrics(metrics)
    return summary


def _log_adjudicator_metrics(metrics: dict[str, float]) -> None:
    try:
        import wandb
    except ImportError:
        return
    if getattr(wandb, "run", None) is None:  # pragma: no cover - server optional
        return
    try:  # pragma: no cover - server optional
        define_metric = getattr(wandb, "define_metric", None)
        if callable(define_metric):
            define_metric("adjudicator/*")
        log = getattr(wandb, "log", None)
        if callable(log):
            log(metrics)
    except Exception:
        return


async def async_main() -> int:
    import sys
    import traceback

    # Reward-v3 gate is evaluated inside smoke()/train() so binding can be
    # threaded into RewardClients without silent v1 fallback.
    mode = os.getenv("MODE", "smoke")
    try:
        if mode == "smoke":
            summary = await smoke()
        elif mode == "train":
            summary = await train()
        else:
            raise ValueError(f"unsupported MODE={mode!r}")
    except BaseException:
        # asyncio.run()'s loop teardown can deadlock on a worker thread stuck in
        # subprocess.wait(), which would otherwise hide this traceback.  Print it
        # eagerly (flushed) so the real failure is visible in the run log.
        print("=== async_main FAILED ===", flush=True)
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        raise

    text = json.dumps(summary, ensure_ascii=False, indent=2)
    print(text, flush=True)
    output_path = os.getenv("OUTPUT_PATH")
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_text(text + "\n", encoding="utf-8")
    if _should_hard_exit_after_successful_summary(mode, summary):
        _hard_exit_after_summary(0)
    return 0


def _should_hard_exit_after_successful_summary(mode: str, summary: dict[str, Any]) -> bool:
    return (
        mode == "train"
        and summary.get("status") == "train_completed"
        and bool(summary.get("art_close_skipped"))
        and should_skip_art_close_on_success()
    )


def _hard_exit_after_summary(code: int) -> None:
    """Terminate after summary is durable, bypassing ART/vLLM thread joins.

    In merged rollout mode ART can hang while cleaning up NCCL weight-transfer
    communicators after training has already completed.  Once ``summary.json``
    is written, exit immediately and let the shell launcher reap run-owned
    subprocesses.
    """

    import sys

    print(
        "[phase6] hard-exiting after summary write; launcher will clean up subprocesses", flush=True
    )
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


def _enable_hang_diagnostics() -> None:
    import faulthandler
    import sys

    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(line_buffering=True)

    faulthandler.enable()
    secs = _env_int("HANG_DUMP_SECS", 300)
    if secs > 0:
        faulthandler.dump_traceback_later(secs, repeat=True)


def main() -> int:
    mp.freeze_support()
    _enable_hang_diagnostics()
    return asyncio.run(async_main())


if __name__ == "__main__":
    raise SystemExit(main())
