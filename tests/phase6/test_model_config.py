from __future__ import annotations

import sys
import types
from typing import Any

import pytest
from phase6.art import model_config as phase6_model_config

_ENGINE_ENV_NAMES = (
    "AGENT_VLLM_ENABLE_PREFIX_CACHING",
    "AGENT_VLLM_MAX_NUM_SEQS",
    "AGENT_VLLM_MAX_NUM_BATCHED_TOKENS",
    "AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON",
)


class _FakeInitArgs:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


class _FakeInternalModelConfig:
    last_kwargs: dict[str, Any] | None = None

    def __init__(self, **kwargs: Any) -> None:
        type(self).last_kwargs = kwargs
        self.kwargs = kwargs


class _FakeLoRAConfig:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


class _FakeTrainableModel:
    last_kwargs: dict[str, Any] | None = None

    def __init__(self, **kwargs: Any) -> None:
        type(self).last_kwargs = kwargs
        self.kwargs = kwargs


@pytest.fixture
def fake_art_module(monkeypatch: pytest.MonkeyPatch) -> None:
    _FakeInternalModelConfig.last_kwargs = None
    _FakeTrainableModel.last_kwargs = None
    fake_art = types.SimpleNamespace(
        dev=types.SimpleNamespace(
            InitArgs=_FakeInitArgs,
            InternalModelConfig=_FakeInternalModelConfig,
            LoRAConfig=_FakeLoRAConfig,
        ),
        TrainableModel=_FakeTrainableModel,
    )
    monkeypatch.setitem(sys.modules, "art", fake_art)


def _clear_agent_vllm_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _ENGINE_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)


def test_agent_vllm_extra_engine_args_absent_or_empty_keeps_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_agent_vllm_env(monkeypatch)
    config = phase6_model_config.Phase6ModelConfig(max_lora_rank=256)
    expected = {
        "max_lora_rank": 256,
        "enable_prefix_caching": True,
        "max_num_seqs": 64,
        "max_num_batched_tokens": 32768,
    }

    assert phase6_model_config._agent_vllm_engine_args(config) == expected

    monkeypatch.setenv("AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON", "")

    assert phase6_model_config._agent_vllm_engine_args(config) == expected


def test_agent_vllm_extra_engine_args_valid_object_is_merged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_agent_vllm_env(monkeypatch)
    monkeypatch.setenv(
        "AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON",
        '{"enforce_eager": true, "compilation_config": {"cudagraph_specialize_lora": false}}',
    )

    args = phase6_model_config._agent_vllm_engine_args(phase6_model_config.Phase6ModelConfig())

    assert args == {
        "max_lora_rank": 128,
        "enable_prefix_caching": True,
        "max_num_seqs": 64,
        "max_num_batched_tokens": 32768,
        "enforce_eager": True,
        "compilation_config": {"cudagraph_specialize_lora": False},
    }


def test_agent_vllm_extra_engine_args_override_existing_keys_only_when_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_agent_vllm_env(monkeypatch)
    monkeypatch.setenv("AGENT_VLLM_ENABLE_PREFIX_CACHING", "false")
    monkeypatch.setenv("AGENT_VLLM_MAX_NUM_SEQS", "32")
    monkeypatch.setenv(
        "AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON",
        '{"max_num_seqs": 16, "max_num_batched_tokens": 65536}',
    )

    args = phase6_model_config._agent_vllm_engine_args(phase6_model_config.Phase6ModelConfig())

    assert args == {
        "max_lora_rank": 128,
        "enable_prefix_caching": False,
        "max_num_seqs": 16,
        "max_num_batched_tokens": 65536,
    }


@pytest.mark.parametrize("value", ["{", "not-json"])
def test_agent_vllm_extra_engine_args_invalid_json_fails_fast(
    monkeypatch: pytest.MonkeyPatch,
    value: str,
) -> None:
    _clear_agent_vllm_env(monkeypatch)
    monkeypatch.setenv("AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON", value)

    with pytest.raises(ValueError, match=r"AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON.*valid JSON"):
        phase6_model_config._agent_vllm_engine_args(phase6_model_config.Phase6ModelConfig())


@pytest.mark.parametrize("value", ["[]", '"string"', "null"])
def test_agent_vllm_extra_engine_args_non_object_json_fails_fast(
    monkeypatch: pytest.MonkeyPatch,
    value: str,
) -> None:
    _clear_agent_vllm_env(monkeypatch)
    monkeypatch.setenv("AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON", value)

    with pytest.raises(ValueError, match=r"AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON.*JSON object"):
        phase6_model_config._agent_vllm_engine_args(phase6_model_config.Phase6ModelConfig())


def test_rollout_weights_mode_env_unset_keeps_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ART_ROLLOUT_WEIGHTS_MODE", raising=False)

    assert phase6_model_config._env_rollout_weights_mode() is None


@pytest.mark.parametrize("value", ["merged", " MERGED ", "lora"])
def test_rollout_weights_mode_env_accepts_supported_modes(
    monkeypatch: pytest.MonkeyPatch,
    value: str,
) -> None:
    monkeypatch.setenv("ART_ROLLOUT_WEIGHTS_MODE", value)

    assert phase6_model_config._env_rollout_weights_mode() == value.strip().lower()


def test_rollout_weights_mode_env_rejects_unknown_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ART_ROLLOUT_WEIGHTS_MODE", "full")

    with pytest.raises(ValueError, match="ART_ROLLOUT_WEIGHTS_MODE"):
        phase6_model_config._env_rollout_weights_mode()


def test_create_trainable_model_omits_rollout_weights_mode_by_default(
    fake_art_module: None,
) -> None:
    phase6_model_config.create_trainable_model(phase6_model_config.Phase6ModelConfig())

    assert _FakeInternalModelConfig.last_kwargs is not None
    assert "rollout_weights_mode" not in _FakeInternalModelConfig.last_kwargs


def test_create_trainable_model_passes_rollout_weights_mode_when_set(fake_art_module: None) -> None:
    phase6_model_config.create_trainable_model(
        phase6_model_config.Phase6ModelConfig(rollout_weights_mode="merged")
    )

    assert _FakeInternalModelConfig.last_kwargs is not None
    assert _FakeInternalModelConfig.last_kwargs["rollout_weights_mode"] == "merged"


def test_create_trainable_model_reads_rollout_weights_mode_env(
    fake_art_module: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ART_ROLLOUT_WEIGHTS_MODE", "merged")

    phase6_model_config.create_trainable_model(phase6_model_config.Phase6ModelConfig())

    assert _FakeInternalModelConfig.last_kwargs is not None
    assert _FakeInternalModelConfig.last_kwargs["rollout_weights_mode"] == "merged"
