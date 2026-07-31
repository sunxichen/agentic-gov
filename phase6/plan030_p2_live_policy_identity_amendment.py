"""Additive P2 live-policy identity amendment generations (Option C).

Keeps the historical pin ``fea82a0b…`` intact and adds an accepted amendment
generation for per-request seed plumbing that changed exactly two
``RUNTIME_SOURCES`` entries. Gates remain fail-closed: unknown identities are
rejected; rendering/post-processing function digests must stay invariant for
the amendment path.

CPU-only. Does not modify frozen ``phase6/data/**`` packet bytes.
"""

from __future__ import annotations

import ast
import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from phase6.plan030_p2_corrected_identity import (
    POLICY_SOURCES,
    REPO_ROOT,
    RUNTIME_SOURCES,
    CorrectedIdentityError,
    _require,
    collect_policy_identity,
)
from phase6.plan030_p2_corrected_membership import canonical, file_sha256
from phase6.plan030_p3_t6_common import P2_CORRECTED_LIVE_POLICY_IDENTITY, sha256_bytes

# ---------------------------------------------------------------------------
# Generation pins
# ---------------------------------------------------------------------------

ORIGINAL_GENERATION_ID = "P2_CORRECTED_LIVE_POLICY_IDENTITY_V1_ORIGINAL"
ORIGINAL_POLICY_IDENTITY_HASH = P2_CORRECTED_LIVE_POLICY_IDENTITY  # fea82a0b…

AMENDMENT_G1_ID = "P2_CORRECTED_LIVE_POLICY_IDENTITY_V2_PER_REQUEST_SEED"
AMENDMENT_G1_POLICY_IDENTITY_HASH = (
    "91619783e1c47b00cffdd75752bd7c01eda8d43ad91b24a22eb6260977f9c178"
)
AMENDMENT_G1_ACCEPTED_UTC = "2026-07-31T10:36:42Z"

# Exactly two RUNTIME_SOURCES digests transition under amendment G1.
RUNTIME_DIGEST_TRANSITIONS_G1: dict[str, dict[str, str]] = {
    "vllm_prompt_renderer": {
        "path": "src/agentic_gov/runtime/vllm_backend.py",
        "old_sha256": "794a88d9127a2002bd11b9ae1948fc3e06c2520848ec29f505b1944177019414",
        "new_sha256": "963f725ca57124ecd446f975781b22fc662200dcdb616aae88156d460d5f2176",
        "runtime_source_key": "vllm_prompt_renderer",
    },
    "frozen_simulator_runtime": {
        "path": "src/agentic_gov/runtime/frozen_simulator_backend.py",
        "old_sha256": "c8b8fa1c7471526310c51092a5a09e29d47fd216f3681412ae01977c7d82d5bf",
        "new_sha256": "bbe079f5af91d45930dab29f8bac0b88af716d429df7e2537fec66e14717dde0",
        "runtime_source_key": "frozen_simulator_runtime",
    },
}

# Mechanical invariants: prompt rendering / reply post-processing bodies must
# be byte-identical across the amendment (seed plumbing only).
FUNCTION_INVARIANTS_G1: dict[str, dict[str, str]] = {
    "VllmAgentBackend.render_prompt": {
        "path": "src/agentic_gov/runtime/vllm_backend.py",
        "function_name": "render_prompt",
        "source_sha256": "f3c74686ff5a765be3e5fc4c20eeef20eb4ab7d29925c2edef4d0513baa3581d",
    },
    "FrozenSimulatorBackend._clean_user_reply": {
        "path": "src/agentic_gov/runtime/frozen_simulator_backend.py",
        "function_name": "_clean_user_reply",
        "source_sha256": "7dd15394f77486864820dc91c59c0db2da3b3428155dc5938a600a98a2e133df",
    },
}

DEFAULT_AMENDMENT_EVIDENCE_DIR = (
    REPO_ROOT / "phase6/artifacts/plan030_p2_live_policy_identity_amendment"
)


def function_source_sha256(path: Path, function_name: str) -> str:
    """SHA-256 of a top-level or class-nested function's exact source segment."""
    _require(path.is_file() and not path.is_symlink(), f"source missing: {path}")
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == function_name:
            segment = ast.get_source_segment(src, node)
            _require(segment is not None, f"cannot extract source for {function_name} in {path}")
            assert segment is not None
            return hashlib.sha256(segment.encode("utf-8")).hexdigest()
    raise CorrectedIdentityError(f"function {function_name} not found in {path}")


def assert_function_invariants(
    invariants: Mapping[str, Mapping[str, str]] = FUNCTION_INVARIANTS_G1,
    *,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Fail closed if rendering/post-processing function bodies drift."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    results: dict[str, Any] = {}
    for label, spec in invariants.items():
        path = root / str(spec["path"])
        name = str(spec["function_name"])
        expected = str(spec["source_sha256"])
        actual = function_source_sha256(path, name)
        _require(
            actual == expected,
            (
                f"amendment invariant violated for {label}: "
                f"function body digest {actual} != pinned {expected}"
            ),
        )
        results[label] = {
            "path": spec["path"],
            "function_name": name,
            "source_sha256": actual,
            "status": "INVARIANT_MATCH",
        }
    return results


def assert_runtime_digest_transitions(
    transitions: Mapping[str, Mapping[str, str]] = RUNTIME_DIGEST_TRANSITIONS_G1,
    *,
    repo_root: Path | None = None,
    expect_new: bool = True,
) -> dict[str, Any]:
    """Verify live file digests match the amendment's new (or old) pins."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    out: dict[str, Any] = {}
    for key, spec in transitions.items():
        path = root / str(spec["path"])
        actual = file_sha256(path)
        expected = str(spec["new_sha256"] if expect_new else spec["old_sha256"])
        _require(
            actual == expected,
            (
                f"runtime digest for {key} is {actual}, "
                f"expected {'new' if expect_new else 'old'} pin {expected}"
            ),
        )
        out[key] = {
            "path": spec["path"],
            "sha256": actual,
            "matched": "new_sha256" if expect_new else "old_sha256",
        }
    return out


def assert_only_declared_runtime_sources_changed(
    policy: Mapping[str, Any],
    *,
    transitions: Mapping[str, Mapping[str, str]] = RUNTIME_DIGEST_TRANSITIONS_G1,
) -> None:
    """POLICY_SOURCES must be unchanged; only declared RUNTIME keys may differ from old pins."""
    runtime = policy.get("runtime_sources")
    policy_src = policy.get("policy_sources")
    _require(isinstance(runtime, Mapping) and isinstance(policy_src, Mapping), "policy identity sources missing")
    assert isinstance(runtime, Mapping) and isinstance(policy_src, Mapping)
    for key in transitions:
        _require(key in RUNTIME_SOURCES, f"transition key not in RUNTIME_SOURCES: {key}")
        _require(key in runtime, f"live identity missing runtime key: {key}")
        live = runtime[key]
        _require(isinstance(live, Mapping), f"runtime source entry malformed: {key}")
        assert isinstance(live, Mapping)
        _require(live.get("sha256") == transitions[key]["new_sha256"], f"live digest not at new pin: {key}")
        _require(live.get("path") == transitions[key]["path"], f"path drift for {key}")
    # No POLICY_SOURCES key may appear in transitions.
    for key in transitions:
        _require(key not in POLICY_SOURCES, f"transition illegally targets POLICY_SOURCES key: {key}")


def accepted_generations() -> dict[str, dict[str, Any]]:
    """Map policy_identity_hash → generation metadata."""
    return {
        ORIGINAL_POLICY_IDENTITY_HASH: {
            "generation_id": ORIGINAL_GENERATION_ID,
            "policy_identity_hash": ORIGINAL_POLICY_IDENTITY_HASH,
            "kind": "ORIGINAL_PIN",
            "amends": None,
            "status": "HISTORICAL_ACCEPTED",
        },
        AMENDMENT_G1_POLICY_IDENTITY_HASH: {
            "generation_id": AMENDMENT_G1_ID,
            "policy_identity_hash": AMENDMENT_G1_POLICY_IDENTITY_HASH,
            "kind": "AMENDMENT",
            "amends": ORIGINAL_POLICY_IDENTITY_HASH,
            "accepted_utc": AMENDMENT_G1_ACCEPTED_UTC,
            "status": "ACCEPTED_AMENDMENT",
            "runtime_source_digest_transitions": RUNTIME_DIGEST_TRANSITIONS_G1,
            "function_invariants": FUNCTION_INVARIANTS_G1,
        },
    }


def resolve_live_policy_identity_generation(
    current_hash: str,
    *,
    policy: Mapping[str, Any] | None = None,
    repo_root: Path | None = None,
    verify_amendment_invariants: bool = True,
) -> dict[str, Any]:
    """Accept original pin or accepted amendment; fail closed otherwise.

    For the amendment generation, mechanically verify:
    - live whole-file digests equal the amendment new pins for both transitioned sources
    - render_prompt / _clean_user_reply function bodies match invariant digests
    - transitions only touch declared RUNTIME_SOURCES keys (not POLICY_SOURCES)
    """
    generations = accepted_generations()
    if current_hash not in generations:
        raise CorrectedIdentityError(
            "current corrected-probe policy identity drifted from P2 pin "
            f"and is not an accepted amendment generation: {current_hash}"
        )
    generation = dict(generations[current_hash])
    if generation["kind"] == "ORIGINAL_PIN":
        generation["verification"] = {"status": "ORIGINAL_PIN_MATCH", "invariants_checked": False}
        return generation

    # Amendment path: require live bytes match the amendment contract.
    live_policy = policy if policy is not None else collect_policy_identity()
    live_hash = str(live_policy.get("policy_identity_hash"))
    _require(
        live_hash == current_hash,
        f"policy hash mismatch during amendment resolve: {live_hash} vs {current_hash}",
    )
    transitions = generation.get("runtime_source_digest_transitions") or RUNTIME_DIGEST_TRANSITIONS_G1
    assert_only_declared_runtime_sources_changed(live_policy, transitions=transitions)
    digest_check = assert_runtime_digest_transitions(
        transitions, repo_root=repo_root, expect_new=True
    )
    invariants_check: dict[str, Any] = {}
    if verify_amendment_invariants:
        invariants = generation.get("function_invariants") or FUNCTION_INVARIANTS_G1
        invariants_check = assert_function_invariants(invariants, repo_root=repo_root)
    generation["verification"] = {
        "status": "AMENDMENT_CONTRACT_MATCH",
        "invariants_checked": verify_amendment_invariants,
        "runtime_digests": digest_check,
        "function_invariants": invariants_check,
    }
    return generation


def build_amendment_evidence_record() -> dict[str, Any]:
    """Structured amendment record for additive evidence (not frozen packet data)."""
    live = collect_policy_identity()
    generation = resolve_live_policy_identity_generation(
        str(live["policy_identity_hash"]),
        policy=live,
        verify_amendment_invariants=True,
    )
    justification = {
        "kind": "per_request_seed_plumbing_only",
        "summary": (
            "Per-request seeding added to vLLM agent and frozen-simulator backends "
            "via contextvars seed, optional generate config seed, optional "
            "generate_batch seeds parameter, and per-prompt SamplingParams. "
            "Prompt rendering and reply post-processing are unchanged; with no seed "
            "supplied, SamplingParams construction remains equivalent to the prior call."
        ),
        "claims": [
            {
                "claim_id": "C1_CONTEXTVARS_SEED",
                "text": "contextvars-based per-request seed plumbing added",
                "mechanically_supported": True,
                "support": "whole-file digest transition only on the two RUNTIME_SOURCES backends",
            },
            {
                "claim_id": "C2_OPTIONAL_SEED_ON_CONFIG",
                "text": "optional seed field on generation config",
                "mechanically_supported": True,
                "support": "same file-level transition; no POLICY_SOURCES change",
            },
            {
                "claim_id": "C3_OPTIONAL_SEEDS_ON_GENERATE_BATCH",
                "text": "optional seeds parameter on generate_batch",
                "mechanically_supported": True,
                "support": "same file-level transition",
            },
            {
                "claim_id": "C4_PER_PROMPT_SAMPLING_PARAMS",
                "text": "per-prompt SamplingParams seed wiring",
                "mechanically_supported": True,
                "support": "same file-level transition",
            },
            {
                "claim_id": "C5_RENDER_PROMPT_UNCHANGED",
                "text": "VllmAgentBackend.render_prompt source bytes unchanged across amendment",
                "mechanically_supported": True,
                "support": "function source_sha256 invariant",
                "invariant_key": "VllmAgentBackend.render_prompt",
            },
            {
                "claim_id": "C6_CLEAN_USER_REPLY_UNCHANGED",
                "text": "FrozenSimulatorBackend._clean_user_reply source bytes unchanged",
                "mechanically_supported": True,
                "support": "function source_sha256 invariant",
                "invariant_key": "FrozenSimulatorBackend._clean_user_reply",
            },
            {
                "claim_id": "C7_NO_POLICY_SOURCE_CHANGE",
                "text": "No POLICY_SOURCES entry digest changed under this amendment",
                "mechanically_supported": True,
                "support": "transitions map keys ⊆ RUNTIME_SOURCES and disjoint from POLICY_SOURCES",
            },
        ],
        "function_invariants": FUNCTION_INVARIANTS_G1,
        "assertions_executed": generation.get("verification"),
    }
    record = {
        "schema_version": 1,
        "record_id": "PLAN030-P2-LIVE-POLICY-IDENTITY-AMENDMENT-G1",
        "option": "C",
        "part": 1,
        "original_generation": accepted_generations()[ORIGINAL_POLICY_IDENTITY_HASH],
        "accepted_amendment_generation": {
            "generation_id": AMENDMENT_G1_ID,
            "policy_identity_hash": AMENDMENT_G1_POLICY_IDENTITY_HASH,
            "amends": ORIGINAL_POLICY_IDENTITY_HASH,
            "accepted_utc": AMENDMENT_G1_ACCEPTED_UTC,
            "runtime_source_digest_transitions": RUNTIME_DIGEST_TRANSITIONS_G1,
            "policy_sources_changed": [],
            "justification": justification,
        },
        "live_measurement": {
            "policy_identity_hash": live["policy_identity_hash"],
            "resolved_generation_id": generation["generation_id"],
            "verification": generation.get("verification"),
        },
        "reuse_claim_scope": {
            "formal_comparison": (
                "C15-FWRP versus same-policy C15 refresh, both executed on the "
                "same amended runtime generation"
            ),
            "reused_corrected_probe_c15_evidence": {
                "corrected_probe_role": "diagnostic_fwr",
                "measurement_label": "CAPABILITY_BRIDGE_DIAGNOSTIC",
                "is_formal_baseline": False,
                "note": (
                    "Reused corrected-probe C15 evidence is diagnostic capability "
                    "bridge only; it is not the formal same-policy baseline for "
                    "the C15 refresh comparison."
                ),
            },
        },
        "not_modified": [
            "phase6/data/**",
            "historical pin fea82a0b… meaning",
            "POLICY_SOURCES",
        ],
    }
    record["record_sha256"] = sha256_bytes(canonical(record))
    return record


def write_amendment_evidence(
    *,
    evidence_dir: Path = DEFAULT_AMENDMENT_EVIDENCE_DIR,
) -> dict[str, Any]:
    """Write additive amendment record + hashes.json index."""
    evidence_dir = Path(evidence_dir)
    evidence_dir.mkdir(parents=True, exist_ok=True)
    record = build_amendment_evidence_record()
    record_path = evidence_dir / "amendment_g1_record.json"
    payload = canonical(record)
    record_path.write_bytes(payload)
    files_index: dict[str, str] = {
        "amendment_g1_record.json": hashlib.sha256(payload).hexdigest(),
    }
    hashes: dict[str, Any] = {
        "schema_version": 1,
        "evidence_dir": "phase6/artifacts/plan030_p2_live_policy_identity_amendment",
        "files": files_index,
        "original_policy_identity_hash": ORIGINAL_POLICY_IDENTITY_HASH,
        "amendment_g1_policy_identity_hash": AMENDMENT_G1_POLICY_IDENTITY_HASH,
        "amendment_g1_id": AMENDMENT_G1_ID,
    }
    hashes_path = evidence_dir / "hashes.json"
    hashes_payload = canonical(hashes)
    hashes_path.write_bytes(hashes_payload)
    files_index["hashes.json"] = hashlib.sha256(hashes_payload).hexdigest()
    # rewrite hashes with self entry for completeness
    hashes_payload = canonical(hashes)
    hashes_path.write_bytes(hashes_payload)
    return {
        "evidence_dir": str(evidence_dir),
        "record_sha256": record["record_sha256"],
        "amendment_policy_identity_hash": AMENDMENT_G1_POLICY_IDENTITY_HASH,
        "files": {
            "amendment_g1_record.json": file_sha256(record_path),
            "hashes.json": file_sha256(hashes_path),
        },
    }


def reuse_audit_compatible_with_frozen(
    frozen: Mapping[str, Any],
    rebuilt: Mapping[str, Any],
) -> None:
    """Allow rebuild of reuse_audit when only accepted policy-identity generation advanced.

    Frozen packet data under phase6/data/** stays byte-immutable. When the working
    tree is on an accepted amendment generation, rebuilt audits may differ only in
    the live policy identity generation fields while preserving D-P3-5 panel
    verdicts and episode ceilings.
    """
    if canonical(dict(frozen)) == canonical(dict(rebuilt)):
        return

    for key in (
        "schema_version",
        "contract",
        "task_id",
        "program",
        "style_policy_identity_t5c",
        "p2_corrected_live_policy_identity_pin",
    ):
        _require(frozen.get(key) == rebuilt.get(key), f"reuse_audit field drift: {key}")

    _require(
        frozen.get("p2_corrected_live_policy_identity_pin") == ORIGINAL_POLICY_IDENTITY_HASH,
        "frozen pin must remain the original generation",
    )
    _require(
        rebuilt.get("p2_corrected_live_policy_identity_pin") == ORIGINAL_POLICY_IDENTITY_HASH,
        "rebuilt pin must still record the original historical pin",
    )

    # Episode ceiling decision must match (scientific budget).
    _require(
        frozen.get("episode_ceiling_decision") == rebuilt.get("episode_ceiling_decision"),
        "episode_ceiling_decision drift under amendment",
    )

    frozen_panels = frozen.get("panels")
    rebuilt_panels = rebuilt.get("panels")
    _require(isinstance(frozen_panels, Mapping) and isinstance(rebuilt_panels, Mapping), "panels missing")
    assert isinstance(frozen_panels, Mapping) and isinstance(rebuilt_panels, Mapping)
    _require(set(frozen_panels) == set(rebuilt_panels), "panel key set drift")
    for panel_name, frozen_panel in frozen_panels.items():
        rebuilt_panel = rebuilt_panels[panel_name]
        _require(isinstance(frozen_panel, Mapping) and isinstance(rebuilt_panel, Mapping), "panel malformed")
        assert isinstance(frozen_panel, Mapping) and isinstance(rebuilt_panel, Mapping)
        for field in ("panel", "verdict", "new_episodes_for_c15_arm"):
            _require(
                frozen_panel.get(field) == rebuilt_panel.get(field),
                f"panel {panel_name} field {field} drift",
            )

    # Both current identities must be accepted generations.
    for label, audit in (("frozen", frozen), ("rebuilt", rebuilt)):
        current = str(audit.get("current_corrected_probe_policy_identity"))
        _require(
            current in accepted_generations(),
            f"{label} current identity not an accepted generation: {current}",
        )

    rebuilt_gen = rebuilt.get("live_policy_identity_generation")
    _require(isinstance(rebuilt_gen, Mapping), "rebuilt audit missing live_policy_identity_generation")
    assert isinstance(rebuilt_gen, Mapping)
    _require(
        rebuilt_gen.get("generation_id") in {ORIGINAL_GENERATION_ID, AMENDMENT_G1_ID},
        "rebuilt generation_id not recognized",
    )
