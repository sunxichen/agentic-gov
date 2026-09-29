"""CPU-only tests for P2 live-policy identity amendment (Option C).

After Option C part 2 the live tree is restored to the original pin; amendment
G1 remains an accepted historical generation for runs that already executed it.
"""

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
    RUNTIME_DIGEST_TRANSITIONS_G1,
    accepted_generations,
    assert_function_invariants,
    assert_runtime_digest_transitions,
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


def test_live_tree_restored_to_original_pin() -> None:
    """Option C part 2: live identity is the original pin again."""
    gen = resolve_live_policy_identity_generation(
        ORIGINAL_POLICY_IDENTITY_HASH,
        verify_amendment_invariants=True,
    )
    assert gen["generation_id"] == ORIGINAL_GENERATION_ID
    assert gen["kind"] == "ORIGINAL_PIN"
    digests = assert_runtime_digest_transitions(expect_new=False)
    assert digests["vllm_prompt_renderer"]["matched"] == "old_sha256"
    assert digests["frozen_simulator_runtime"]["matched"] == "old_sha256"
    assert (
        digests["vllm_prompt_renderer"]["sha256"]
        == (RUNTIME_DIGEST_TRANSITIONS_G1["vllm_prompt_renderer"]["old_sha256"])
    )
    assert (
        digests["frozen_simulator_runtime"]["sha256"]
        == (RUNTIME_DIGEST_TRANSITIONS_G1["frozen_simulator_runtime"]["old_sha256"])
    )

    audit = build_reuse_audit()
    assert audit["current_corrected_probe_policy_identity"] == ORIGINAL_POLICY_IDENTITY_HASH
    assert audit["p2_corrected_live_policy_identity_pin"] == ORIGINAL_POLICY_IDENTITY_HASH
    gen_block = audit["live_policy_identity_generation"]
    assert gen_block["generation_id"] == ORIGINAL_GENERATION_ID
    assert gen_block["kind"] == "ORIGINAL_PIN"
    assert audit["panels"]["corrected_capability_probe"]["verdict"] == "REUSE"
    assert audit["episode_ceiling_decision"]["new_episode_ceiling"] == 3520


def test_amendment_generation_still_catalogued_as_historical() -> None:
    """Amendment G1 remains accepted history; live tree is not on it."""
    gens = accepted_generations()
    assert AMENDMENT_G1_POLICY_IDENTITY_HASH in gens
    assert gens[AMENDMENT_G1_POLICY_IDENTITY_HASH]["generation_id"] == AMENDMENT_G1_ID
    assert gens[AMENDMENT_G1_POLICY_IDENTITY_HASH]["kind"] == "AMENDMENT"
    assert gens[AMENDMENT_G1_POLICY_IDENTITY_HASH]["amends"] == ORIGINAL_POLICY_IDENTITY_HASH
    assert gens[AMENDMENT_G1_POLICY_IDENTITY_HASH]["status"] == "ACCEPTED_AMENDMENT"

    # Live digests are at the original (old) pins, so full amendment live-contract
    # resolve fails closed — history is not reclaimed as current.
    with pytest.raises(CorrectedIdentityError):
        resolve_live_policy_identity_generation(
            AMENDMENT_G1_POLICY_IDENTITY_HASH,
            verify_amendment_invariants=True,
        )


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
