"""version.yaml snapshot — T-HC-35..38, 65."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest

from tests.helpers.release_imports import VERSION_MODULES, require_attr


def _full_components() -> dict[str, Any]:
    return {
        "teacher_agent": {"model": "gpt-x", "prompt_template": "tpl_a"},
        "teacher_user": {"model": "gpt-y", "prompt_template": "tpl_u"},
        "teacher_judge": {"model": "judge-1", "prompt_template": "tpl_j"},
        "nli_checker": {
            "model": "mDeBERTa-v3",
            "version": "v1",
            "thresholds_hash": "sha256:nli_th",
            "nli_stage": "frozen",
        },
        "verifier": {
            "version": "v1",
            "rpcr_rules_hash": "sha256:rpcr",
            "entity_patterns_hash": "sha256:ent",
        },
        "policy": {"policy_id": "HF-BAL-QUERY", "policy_version": "v1.0"},
        "sandbox": {"version": "v1"},
    }


def _write_version(
    out: Path,
    components: dict[str, Any] | None = None,
    data_version: str = "v0.9",
    reveal_triggers_hash: str = "sha256:rt",
    date: str = "2026-05-06",
    u10_frozen_thresholds_hash: str | None = None,
    u10_frozen_nli_stage: str | None = None,
) -> Any:
    write_fn = require_attr("write_version_yaml", VERSION_MODULES)
    kwargs: dict[str, Any] = {
        "components": components or _full_components(),
        "data_version": data_version,
        "reveal_triggers_hash": reveal_triggers_hash,
        "date": date,
    }
    if u10_frozen_thresholds_hash is not None:
        kwargs["u10_frozen_thresholds_hash"] = u10_frozen_thresholds_hash
    if u10_frozen_nli_stage is not None:
        kwargs["u10_frozen_nli_stage"] = u10_frozen_nli_stage
    return write_fn(out, **kwargs)


@pytest.mark.parametrize(
    "missing_field",
    [
        "teacher_agent",
        "teacher_user",
        "teacher_judge",
        "nli_checker",
        "verifier",
        "policy",
        "sandbox",
    ],
)
def test_version_yaml_full_snapshot_required(tmp_path: Path, missing_field: str) -> None:
    """T-HC-35 / HC-35, HC-65: missing top-level component must raise."""
    out = tmp_path / "version.yaml"
    bad = _full_components()
    bad.pop(missing_field)
    with pytest.raises(Exception):
        _write_version(out, components=bad)


@pytest.mark.parametrize(
    "component,subfield,bad_value",
    [
        ("teacher_user", "model", None),
        ("teacher_user", "model", ""),
        ("teacher_judge", "prompt_template", None),
        ("teacher_judge", "prompt_template", ""),
        ("teacher_agent", "model", None),
        ("teacher_agent", "prompt_template", ""),
        ("teacher_agent", "all", {}),  # empty dict
        ("teacher_user", "all", {}),
        ("teacher_judge", "all", {}),
        ("nli_checker", "thresholds_hash", "sha256:WRONG"),
        ("nli_checker", "nli_stage", "bootstrap"),
        ("nli_checker", "model", None),
        ("nli_checker", "version", None),
        ("verifier", "rpcr_rules_hash", ""),
        ("verifier", "entity_patterns_hash", None),
        ("policy", "policy_id", ""),
        ("policy", "policy_version", None),
        ("sandbox", "version", ""),
    ],
)
def test_version_yaml_field_validation(
    tmp_path: Path, component: str, subfield: str, bad_value: Any
) -> None:
    """T-HC-35 / HC-35, HC-65: per-field component validation."""
    out = tmp_path / "version.yaml"
    comps = _full_components()
    if subfield == "all":
        comps[component] = bad_value  # empty dict
    else:
        comps[component][subfield] = bad_value
    kwargs: dict[str, Any] = {}
    if component == "nli_checker" and subfield == "thresholds_hash":
        kwargs["u10_frozen_thresholds_hash"] = "sha256:nli_th"
    with pytest.raises(Exception):
        _write_version(out, components=comps, **kwargs)


def test_reveal_triggers_hash_computed_from_canonical_path(tmp_path: Path) -> None:
    """T-HC-36 / HC-36: hash must be sha256 of the canonical reveal_triggers yaml bytes."""
    compute = require_attr("compute_reveal_triggers_hash", VERSION_MODULES)
    repo_root = Path(__file__).resolve().parents[2]
    canonical = repo_root / "research-proposal" / "phase2-reveal-triggers.yaml"
    expected = "sha256:" + hashlib.sha256(canonical.read_bytes()).hexdigest()
    actual = compute()
    assert actual == expected


def test_v1_0_blocked_when_nli_stage_bootstrap(tmp_path: Path) -> None:
    """T-HC-37 / HC-37, HC-14b: writing v1.0 with nli_stage='bootstrap' must raise."""
    out = tmp_path / "version.yaml"
    components = _full_components()
    components["nli_checker"]["nli_stage"] = "bootstrap"
    with pytest.raises(Exception):
        _write_version(out, components=components, data_version="v1.0")


def test_data_version_bump_blocked_until_release_gate_passes(tmp_path: Path) -> None:
    """T-HC-38 / HC-38, HC-42: corpus invariants failure must block v1.0 bump."""
    bump_fn = require_attr("bump_data_version", VERSION_MODULES)
    with pytest.raises(Exception):
        bump_fn(
            target="v1.0",
            release_report={
                "status": "fail",
                "gates": [{"name": "corpus_invariants", "status": "fail"}],
            },
        )


def test_version_yaml_teacher_components_require_model_and_prompt_template(tmp_path: Path) -> None:
    """T-HC-65 / HC-35, HC-65: teacher_* components require non-empty model + prompt_template;
    nli_checker thresholds_hash must match U10 frozen artifact."""
    out = tmp_path / "version.yaml"

    for component_name in ("teacher_agent", "teacher_user", "teacher_judge"):
        for missing in ("model", "prompt_template"):
            comps = _full_components()
            comps[component_name].pop(missing)
            with pytest.raises(Exception):
                _write_version(out, components=comps)
            comps2 = _full_components()
            comps2[component_name][missing] = ""
            with pytest.raises(Exception):
                _write_version(out, components=comps2)
            comps3 = _full_components()
            comps3[component_name][missing] = None
            with pytest.raises(Exception):
                _write_version(out, components=comps3)
        # empty dict
        comps_empty = _full_components()
        comps_empty[component_name] = {}
        with pytest.raises(Exception):
            _write_version(out, components=comps_empty)

    # thresholds_hash mismatch with U10 frozen artifact
    bad_th = _full_components()
    bad_th["nli_checker"]["thresholds_hash"] = "sha256:WRONG"
    with pytest.raises(Exception):
        _write_version(out, components=bad_th, u10_frozen_thresholds_hash="sha256:nli_th")

    # nli_stage mismatch with U10 frozen artifact
    bad_stage = _full_components()
    bad_stage["nli_checker"]["nli_stage"] = "bootstrap"
    with pytest.raises(Exception):
        _write_version(
            out, components=bad_stage, data_version="v1.0", u10_frozen_nli_stage="frozen"
        )
