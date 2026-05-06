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


def test_version_yaml_full_snapshot_required(tmp_path: Path) -> None:
    """T-HC-35 / HC-35, HC-65: missing top-level component or empty nested fields must raise."""
    write_fn = require_attr("write_version_yaml", VERSION_MODULES)
    out = tmp_path / "version.yaml"

    # Case 1: missing top-level component (`teacher_judge`)
    bad1 = _full_components()
    bad1.pop("teacher_judge")
    with pytest.raises(Exception):
        write_fn(out, components=bad1, data_version="v0.9", reveal_triggers_hash="sha256:rt", date="2026-05-06")

    # Case 2: teacher_user missing model
    bad2 = _full_components()
    bad2["teacher_user"].pop("model")
    with pytest.raises(Exception):
        write_fn(out, components=bad2, data_version="v0.9", reveal_triggers_hash="sha256:rt", date="2026-05-06")

    # Case 3: teacher_user model = ''
    bad3 = _full_components()
    bad3["teacher_user"]["model"] = ""
    with pytest.raises(Exception):
        write_fn(out, components=bad3, data_version="v0.9", reveal_triggers_hash="sha256:rt", date="2026-05-06")

    # Case 4: teacher_judge prompt_template = None
    bad4 = _full_components()
    bad4["teacher_judge"]["prompt_template"] = None
    with pytest.raises(Exception):
        write_fn(out, components=bad4, data_version="v0.9", reveal_triggers_hash="sha256:rt", date="2026-05-06")

    # Case 5: nli_checker.thresholds_hash mismatched with U10 frozen artifact
    bad5 = _full_components()
    bad5["nli_checker"]["thresholds_hash"] = "sha256:WRONG"
    with pytest.raises(Exception):
        write_fn(
            out,
            components=bad5,
            data_version="v0.9",
            reveal_triggers_hash="sha256:rt",
            date="2026-05-06",
            u10_frozen_thresholds_hash="sha256:nli_th",
        )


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
    write_fn = require_attr("write_version_yaml", VERSION_MODULES)
    components = _full_components()
    components["nli_checker"]["nli_stage"] = "bootstrap"
    out = tmp_path / "version.yaml"
    with pytest.raises(Exception):
        write_fn(
            out,
            components=components,
            data_version="v1.0",
            reveal_triggers_hash="sha256:rt",
            date="2026-05-06",
        )


def test_data_version_bump_blocked_until_release_gate_passes(tmp_path: Path) -> None:
    """T-HC-38 / HC-38, HC-42: corpus invariants failure must block v1.0 bump."""
    bump_fn = require_attr("bump_data_version", VERSION_MODULES)
    with pytest.raises(Exception):
        bump_fn(target="v1.0", release_report={"status": "fail", "gates": [{"name": "corpus_invariants", "status": "fail"}]})


def test_version_yaml_teacher_components_require_model_and_prompt_template(tmp_path: Path) -> None:
    """T-HC-65 / HC-35, HC-65: teacher_* components require non-empty model + prompt_template."""
    write_fn = require_attr("write_version_yaml", VERSION_MODULES)
    out = tmp_path / "version.yaml"

    for component_name in ("teacher_agent", "teacher_user", "teacher_judge"):
        for missing in ("model", "prompt_template"):
            comps = _full_components()
            comps[component_name].pop(missing)
            with pytest.raises(Exception):
                write_fn(out, components=comps, data_version="v0.9", reveal_triggers_hash="sha256:rt", date="2026-05-06")
            comps2 = _full_components()
            comps2[component_name][missing] = ""
            with pytest.raises(Exception):
                write_fn(out, components=comps2, data_version="v0.9", reveal_triggers_hash="sha256:rt", date="2026-05-06")
            comps3 = _full_components()
            comps3[component_name][missing] = None
            with pytest.raises(Exception):
                write_fn(out, components=comps3, data_version="v0.9", reveal_triggers_hash="sha256:rt", date="2026-05-06")
        # empty dict
        comps_empty = _full_components()
        comps_empty[component_name] = {}
        with pytest.raises(Exception):
            write_fn(out, components=comps_empty, data_version="v0.9", reveal_triggers_hash="sha256:rt", date="2026-05-06")
