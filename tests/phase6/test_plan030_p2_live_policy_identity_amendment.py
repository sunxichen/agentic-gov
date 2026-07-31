"""CPU-only tests for P2 live-policy identity amendment (Option C)."""

from __future__ import annotations

from pathlib import Path

import pytest
from phase6.plan030_p2_corrected_identity import CorrectedIdentityError
from phase6.plan030_p2_live_policy_identity_amendment import (
    AMENDMENT_G1_ID,
    AMENDMENT_G1_POLICY_IDENTITY_HASH,
    FUNCTION_INVARIANTS_G1,
    ORIGINAL_GENERATION_ID,
    ORIGINAL_POLICY_IDENTITY_HASH,
    assert_function_invariants,
    resolve_live_policy_identity_generation,
)
from phase6.plan030_p3_t6_common import P2_CORRECTED_LIVE_POLICY_IDENTITY
from phase6.plan030_p3_t6_freeze import build_reuse_audit


def test_original_pin_constant_preserved() -> None:
    assert ORIGINAL_POLICY_IDENTITY_HASH == P2_CORRECTED_LIVE_POLICY_IDENTITY
    assert ORIGINAL_POLICY_IDENTITY_HASH.startswith("fea82a0b")


def test_original_pin_accepted_without_amendment_invariants() -> None:
    gen = resolve_live_policy_identity_generation(
        ORIGINAL_POLICY_IDENTITY_HASH,
        policy={"policy_identity_hash": ORIGINAL_POLICY_IDENTITY_HASH},
        verify_amendment_invariants=False,
    )
    assert gen["generation_id"] == ORIGINAL_GENERATION_ID
    assert gen["kind"] == "ORIGINAL_PIN"
    assert gen["verification"]["status"] == "ORIGINAL_PIN_MATCH"


def test_accepted_amendment_accepted_and_reported() -> None:
    gen = resolve_live_policy_identity_generation(
        AMENDMENT_G1_POLICY_IDENTITY_HASH,
        verify_amendment_invariants=True,
    )
    assert gen["generation_id"] == AMENDMENT_G1_ID
    assert gen["kind"] == "AMENDMENT"
    assert gen["amends"] == ORIGINAL_POLICY_IDENTITY_HASH
    assert gen["verification"]["status"] == "AMENDMENT_CONTRACT_MATCH"
    assert gen["verification"]["invariants_checked"] is True

    audit = build_reuse_audit()
    assert audit["current_corrected_probe_policy_identity"] == AMENDMENT_G1_POLICY_IDENTITY_HASH
    assert audit["p2_corrected_live_policy_identity_pin"] == ORIGINAL_POLICY_IDENTITY_HASH
    gen_block = audit["live_policy_identity_generation"]
    assert gen_block["generation_id"] == AMENDMENT_G1_ID
    assert gen_block["kind"] == "AMENDMENT"
    assert gen_block["amends"] == ORIGINAL_POLICY_IDENTITY_HASH
    scope = audit["reuse_claim_scope"]["reused_corrected_probe_c15_evidence"]
    assert scope["corrected_probe_role"] == "diagnostic_fwr"
    assert scope["measurement_label"] == "CAPABILITY_BRIDGE_DIAGNOSTIC"
    assert scope["is_formal_baseline"] is False
    assert audit["panels"]["corrected_capability_probe"]["verdict"] == "REUSE"
    assert audit["episode_ceiling_decision"]["new_episode_ceiling"] == 3520


def test_unknown_identity_fails_closed() -> None:
    with pytest.raises(CorrectedIdentityError, match="not an accepted amendment"):
        resolve_live_policy_identity_generation("0" * 64)


def test_function_invariant_digest_change_rejected(tmp_path: Path) -> None:
    """A rendering/post-processing body change must not ride the amendment path."""
    # Craft a fake tree where function body digests do not match invariants.
    vllm = tmp_path / "src/agentic_gov/runtime/vllm_backend.py"
    sim = tmp_path / "src/agentic_gov/runtime/frozen_simulator_backend.py"
    vllm.parent.mkdir(parents=True)
    # Deliberately different function bodies than the pinned invariants.
    vllm.write_text(
        "class VllmAgentBackend:\n"
        "    def render_prompt(self, x):\n"
        "        return 'TAMPERED_RENDER'\n",
        encoding="utf-8",
    )
    sim.write_text(
        "class FrozenSimulatorBackend:\n"
        "    def _clean_user_reply(self, x):\n"
        "        return 'TAMPERED_CLEAN'\n",
        encoding="utf-8",
    )
    with pytest.raises(CorrectedIdentityError, match="amendment invariant violated"):
        assert_function_invariants(FUNCTION_INVARIANTS_G1, repo_root=tmp_path)


def test_live_function_invariants_hold_on_working_tree() -> None:
    results = assert_function_invariants()
    assert results["VllmAgentBackend.render_prompt"]["status"] == "INVARIANT_MATCH"
    assert results["FrozenSimulatorBackend._clean_user_reply"]["status"] == "INVARIANT_MATCH"
