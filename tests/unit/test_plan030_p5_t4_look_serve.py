"""CPU-only tests for P5-T4 W3 look-serve: 0100 ART adapter → dense merge
lineage (brief §3.2).  Fake directories only.

No CUDA, no 4B model load, no real merge, no provider, no W1 freeze file
touches, no ``phase_look.py`` creation.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import phase6.plan030_p5_t4_look_serve as look_serve
import pytest
from phase6.plan030_p5_t4_look_serve import (
    E1_RECEIPT,
    FREEZE_ID,
    P5T4LookServeError,
    assert_not_ckpt720,
    bind_measured_hashes,
    execute_merge,
    plan_merge,
    tree_sha256,
    verify_lineage,
    write_lineage_receipt,
)


def _fake_adapter(root: Path) -> Path:
    adapter = root / "adapter_0100"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text(
        json.dumps({"peft_config": True, "r": 128, "checkpoint": "0100"}, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    (adapter / "adapter_model.safetensors").write_bytes(b"fake adapter weights 0100\n")
    return adapter


def _fake_base(root: Path) -> Path:
    base = root / "merged_4b_ckpt720"
    base.mkdir(parents=True)
    (base / "config.json").write_text(
        json.dumps({"architectures": ["Qwen3ForCausalLM"]}, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (base / "model.safetensors").write_bytes(b"fake base weights ckpt720\n")
    return base


# ---------------------------------------------------------------------------
# 1. Fake adapter/base/out dirs: plan OK, receipt atomic_hash_bound=false
# ---------------------------------------------------------------------------


def test_plan_ok_and_receipt_unbound_verifies(tmp_path: Path) -> None:
    root = tmp_path / "t1"
    adapter = _fake_adapter(root)
    base = _fake_base(root)
    out = root / "merged_dense"

    plan = plan_merge(adapter, base, out)
    assert plan["derivative_only"] is True
    assert plan["not_a_trained_checkpoint"] is True
    assert plan["fallback_to_ckpt720"] is False
    assert plan["atomic_hash_bound"] is False
    assert plan["source_adapter_tree_sha256"] is None
    assert plan["base_tree_sha256"] is None
    assert plan["dense_tree_sha256"] is None
    assert plan["expected_merge_api"]["api"] == "peft.PeftModel.merge_and_unload"
    assert plan["enable_lora_serving_default"] is False

    receipt = write_lineage_receipt(adapter_dir=adapter, base_dir=base, dense_out_dir=out)
    assert receipt["atomic_hash_bound"] is False
    for field in ("source_adapter_tree_sha256", "base_tree_sha256", "dense_tree_sha256"):
        assert receipt[field] is None
    assert receipt["fallback_to_ckpt720"] is False
    assert receipt["derivative_only"] is True
    assert receipt["e1_receipt"] == E1_RECEIPT

    verified = verify_lineage(receipt)
    assert verified["status"] == "PASS"
    assert verified["freeze_id"] == FREEZE_ID
    assert verified["atomic_hash_bound"] is False


# ---------------------------------------------------------------------------
# 2. assert_not_ckpt720 positive and negative
# ---------------------------------------------------------------------------


def test_assert_not_ckpt720_positive_and_negative(tmp_path: Path) -> None:
    root = tmp_path / "t2"
    base = _fake_base(root)
    other = root / "other_dense"
    other.mkdir()

    # negative: different paths never raise
    assert_not_ckpt720(other, base)
    assert_not_ckpt720(root, base)

    # positive: identical path refuses with the exact marker
    with pytest.raises(P5T4LookServeError) as exc:
        assert_not_ckpt720(base, base)
    assert "REFUSES_SILENT_FALLBACK_TO_CKPT720" in str(exc.value)

    # normalization: same directory via different spelling still refuses
    with pytest.raises(P5T4LookServeError):
        assert_not_ckpt720(Path(f"{base}/."), base)


# ---------------------------------------------------------------------------
# 3. execute refuses without env / without allow_real_weights
# ---------------------------------------------------------------------------


def test_execute_refuses_without_env_and_without_allow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "t3"
    adapter = _fake_adapter(root)
    base = _fake_base(root)
    out = root / "merged_dense"

    monkeypatch.delenv(look_serve.ENV_MERGE_EXECUTE, raising=False)
    with pytest.raises(P5T4LookServeError) as exc:
        execute_merge(adapter, base, out, allow_real_weights=True)
    assert "REFUSES_MERGE_EXECUTE" in str(exc.value)

    monkeypatch.setenv(look_serve.ENV_MERGE_EXECUTE, "1")
    with pytest.raises(P5T4LookServeError) as exc:
        execute_merge(adapter, base, out, allow_real_weights=False)
    assert "allow_real_weights=False" in str(exc.value)


# ---------------------------------------------------------------------------
# 4. mock execute: reproducible tree sha, receipt verifies
# ---------------------------------------------------------------------------


def test_mock_execute_reproducible_sha_and_verify(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "t4"
    adapter = _fake_adapter(root)
    base = _fake_base(root)
    out1 = root / "merged_dense_1"
    out2 = root / "merged_dense_2"

    monkeypatch.setenv(look_serve.ENV_MERGE_EXECUTE, "1")
    receipt1 = execute_merge(adapter, base, out1, allow_real_weights=True)
    receipt2 = execute_merge(adapter, base, out2, allow_real_weights=True)

    # deterministic fake merge ⇒ identical dense tree sha across runs
    assert receipt1["dense_tree_sha256"] == receipt2["dense_tree_sha256"]
    assert tree_sha256(out1) == receipt1["dense_tree_sha256"]
    assert receipt1["source_adapter_tree_sha256"] == tree_sha256(adapter)
    assert receipt1["base_tree_sha256"] == tree_sha256(base)
    assert receipt1["atomic_hash_bound"] is True
    assert receipt1["fallback_to_ckpt720"] is False

    verified = verify_lineage(receipt1)
    assert verified["status"] == "PASS"
    assert verified["atomic_hash_bound"] is True

    # bind_measured_hashes on the unbound draft flips the bound flag
    draft = write_lineage_receipt(adapter_dir=adapter, base_dir=base, dense_out_dir=out1)
    assert draft["atomic_hash_bound"] is False
    bound = bind_measured_hashes(
        draft,
        source_adapter_tree_sha256=receipt1["source_adapter_tree_sha256"],
        base_tree_sha256=receipt1["base_tree_sha256"],
        dense_tree_sha256=receipt1["dense_tree_sha256"],
    )
    assert bound["atomic_hash_bound"] is True
    assert verify_lineage(bound)["status"] == "PASS"


# ---------------------------------------------------------------------------
# 5. dense_out pointed at base ⇒ verify fails
# ---------------------------------------------------------------------------


def test_dense_out_pointing_at_base_fails_verify(tmp_path: Path) -> None:
    root = tmp_path / "t5"
    adapter = _fake_adapter(root)
    base = _fake_base(root)
    bad = write_lineage_receipt(adapter_dir=adapter, base_dir=base, dense_out_dir=base)
    with pytest.raises(P5T4LookServeError) as exc:
        verify_lineage(bad)
    assert "REFUSES_SILENT_FALLBACK_TO_CKPT720" in str(exc.value)


# ---------------------------------------------------------------------------
# 6. tampered freeze_id ⇒ verify fails
# ---------------------------------------------------------------------------


def test_tampered_freeze_id_fails_verify(tmp_path: Path) -> None:
    root = tmp_path / "t6"
    adapter = _fake_adapter(root)
    base = _fake_base(root)
    out = root / "merged_dense"
    receipt = write_lineage_receipt(adapter_dir=adapter, base_dir=base, dense_out_dir=out)
    assert receipt["freeze_id"] == FREEZE_ID
    receipt["freeze_id"] = "p5-t4-e1-step100-devlook-v2"
    with pytest.raises(P5T4LookServeError) as exc:
        verify_lineage(receipt)
    assert "freeze_id mismatch" in str(exc.value)


# ---------------------------------------------------------------------------
# 7. no train_grpo import / no W1 data touch
# ---------------------------------------------------------------------------


def test_no_train_grpo_import_and_no_w1_data_touch() -> None:
    source = Path(look_serve.__file__).read_text(encoding="utf-8")
    # no ART training imports anywhere in the module (import statements only)
    assert "train_grpo" not in source
    assert "phase6.art" not in source
    # W2's phase_look launcher is never imported or referenced as a module
    assert "import phase_look" not in source
    assert "phase6.plan030_p5_t4_phase_look" not in source
    # W1 freeze data dir is never touched
    assert "plan030_p5_t4_look_v1" not in source
    assert "phase6/data/plan030_p5_t4_look_v1" not in source


# ---------------------------------------------------------------------------
# Extra fail-closed coverage
# ---------------------------------------------------------------------------


def test_tree_sha256_fail_closed(tmp_path: Path) -> None:
    with pytest.raises(P5T4LookServeError):
        tree_sha256(tmp_path / "missing")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(P5T4LookServeError):
        tree_sha256(empty)


def test_tree_sha256_reproducible(tmp_path: Path) -> None:
    root = tmp_path / "tree"
    root.mkdir()
    (root / "b.txt").write_text("b", encoding="utf-8")
    (root / "a.txt").write_text("a", encoding="utf-8")
    (root / "sub").mkdir()
    (root / "sub" / "c.txt").write_text("c", encoding="utf-8")
    assert tree_sha256(root) == tree_sha256(root)
    assert len(tree_sha256(root)) == 64


def test_bound_true_with_missing_shas_fails(tmp_path: Path) -> None:
    root = tmp_path / "tb"
    adapter = _fake_adapter(root)
    base = _fake_base(root)
    receipt = write_lineage_receipt(adapter_dir=adapter, base_dir=base, dense_out_dir=root / "out")
    assert receipt["atomic_hash_bound"] is False
    receipt["atomic_hash_bound"] = True
    with pytest.raises(P5T4LookServeError) as exc:
        verify_lineage(receipt)
    assert "atomic_hash_bound=true but hashes unmeasured" in str(exc.value)


def test_plan_refuses_out_equals_base(tmp_path: Path) -> None:
    root = tmp_path / "tc"
    adapter = _fake_adapter(root)
    base = _fake_base(root)
    with pytest.raises(P5T4LookServeError) as exc:
        plan_merge(adapter, base, base)
    assert "REFUSES_SILENT_FALLBACK_TO_CKPT720" in str(exc.value)


def test_receipt_rejects_bad_sha_format(tmp_path: Path) -> None:
    root = tmp_path / "td"
    adapter = _fake_adapter(root)
    base = _fake_base(root)
    with pytest.raises(P5T4LookServeError):
        write_lineage_receipt(
            adapter_dir=adapter,
            base_dir=base,
            dense_out_dir=root / "out",
            adapter_tree_sha256="not-a-sha",
        )


def test_written_receipt_round_trips(tmp_path: Path) -> None:
    root = tmp_path / "te"
    adapter = _fake_adapter(root)
    base = _fake_base(root)
    out = root / "merged_dense"
    path = root / "lineage_receipt.json"
    receipt = write_lineage_receipt(
        adapter_dir=adapter, base_dir=base, dense_out_dir=out, receipt_path=path
    )
    assert path.is_file()
    loaded: Any = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    assert loaded["receipt_id"] == receipt["receipt_id"]
    assert verify_lineage(loaded)["status"] == "PASS"


# ---------------------------------------------------------------------------
# W6: merge_api must reflect the hook that actually ran (brief §3.1)
# ---------------------------------------------------------------------------


def _real_merge_sim(
    adapter_dir: Path | str, base_dir: Path | str, out_dir: Path | str
) -> None:
    """CPU-safe stand-in for ``peft_merge_dense``: deterministic dense tree with
    a PEFT-merge marker.  Never loads the 4B model."""
    adapter = Path(adapter_dir)
    base = Path(base_dir)
    out = Path(out_dir)
    if out.exists():
        raise look_serve.P5T4LookServeError(
            f"refusing to overwrite existing dense out dir: {out}"
        )
    out.mkdir(parents=True, exist_ok=False)
    cfg = adapter / "adapter_config.json"
    (out / "adapter_config.json").write_bytes(cfg.read_bytes() if cfg.is_file() else b"{}")
    base_cfg = base / "config.json"
    if base_cfg.is_file():
        (out / "config.json").write_bytes(base_cfg.read_bytes())
    (out / "model.safetensors").write_bytes(b"peft-merged dense weights (CPU sim)\n")
    (out / "real_merge_marker.json").write_text(
        json.dumps(
            {"schema_version": 1, "peft_merge_and_unload": True, "simulated": True},
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def test_merge_api_reflects_fake_hook_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "t_api_fake"
    adapter = _fake_adapter(root)
    base = _fake_base(root)
    out = root / "merged_dense"
    monkeypatch.setenv(look_serve.ENV_MERGE_EXECUTE, "1")
    receipt = execute_merge(adapter, base, out, allow_real_weights=True)
    # default hook is fake_merge_dense ⇒ smoke sentence is preserved (brief §3.1)
    assert "fake_merge_dense" in receipt["merge_api"]
    assert "never loads 4B" in receipt["merge_api"]


def test_merge_api_reflects_peft_hook_via_merge_hook_param(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "t_api_peft_hook"
    adapter = _fake_adapter(root)
    base = _fake_base(root)
    out = root / "merged_dense"
    monkeypatch.setenv(look_serve.ENV_MERGE_EXECUTE, "1")
    monkeypatch.setattr(look_serve, "peft_merge_dense", _real_merge_sim)
    receipt = execute_merge(
        adapter,
        base,
        out,
        allow_real_weights=True,
        merge_hook=look_serve.peft_merge_dense,
    )
    assert "fake_merge_dense" not in receipt["merge_api"]
    assert "never loads 4B" not in receipt["merge_api"]
    assert "merge_and_unload" in receipt["merge_api"] or "PEFT" in receipt["merge_api"]


def test_merge_api_reflects_peft_hook_via_real_merge_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "t_api_env"
    adapter = _fake_adapter(root)
    base = _fake_base(root)
    out = root / "merged_dense"
    monkeypatch.setenv(look_serve.ENV_MERGE_EXECUTE, "1")
    monkeypatch.setenv("PLAN030_P5_T4_LOOK_REAL_MERGE", "1")
    monkeypatch.setattr(look_serve, "peft_merge_dense", _real_merge_sim)
    receipt = execute_merge(adapter, base, out, allow_real_weights=True)
    assert "fake_merge_dense" not in receipt["merge_api"]
    assert "never loads 4B" not in receipt["merge_api"]
    assert "merge_and_unload" in receipt["merge_api"] or "PEFT" in receipt["merge_api"]


def test_merge_api_reflects_custom_hook_recognized_by_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "t_api_custom"
    adapter = _fake_adapter(root)
    base = _fake_base(root)
    out = root / "merged_dense"
    monkeypatch.setenv(look_serve.ENV_MERGE_EXECUTE, "1")

    def peft_merge_dense(adapter_dir: Path | str, base_dir: Path | str, out_dir: Path | str) -> None:
        # named stand-in for the real merge hook; never loads the 4B model
        _real_merge_sim(adapter_dir, base_dir, out_dir)

    receipt = execute_merge(adapter, base, out, allow_real_weights=True, merge_hook=peft_merge_dense)
    assert "fake_merge_dense" not in receipt["merge_api"]
    assert "never loads 4B" not in receipt["merge_api"]
    assert "merge_and_unload" in receipt["merge_api"] or "PEFT" in receipt["merge_api"]


def test_merge_api_reflects_arbitrary_hook_by_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "t_api_arb"
    adapter = _fake_adapter(root)
    base = _fake_base(root)
    out = root / "merged_dense"
    monkeypatch.setenv(look_serve.ENV_MERGE_EXECUTE, "1")

    def my_merge_provider(adapter_dir: Path | str, base_dir: Path | str, out_dir: Path | str) -> None:
        _real_merge_sim(adapter_dir, base_dir, out_dir)

    receipt = execute_merge(
        adapter, base, out, allow_real_weights=True, merge_hook=my_merge_provider
    )
    # never blanket-labelled fake (brief §3.1); described by its own name
    assert "fake_merge_dense" not in receipt["merge_api"]
    assert "never loads 4B" not in receipt["merge_api"]
    assert "my_merge_provider" in receipt["merge_api"]


# ---------------------------------------------------------------------------
# W6: additive attestation for the published 0100_lineage.json (brief §3.2)
# ---------------------------------------------------------------------------


LIVE_LINEAGE_SHA256 = "1f8d4649dfa69712c281fdd8e5c9d44ecf34ca5f2493553d557a4f3066136db1"


def _live_lineage_and_attestation() -> tuple[dict[str, Any], dict[str, Any], str]:
    live_dir = (
        Path(look_serve.__file__).resolve().parents[1]
        / "phase6/artifacts/plan030_p5_t4_look_step100_live"
    )
    lineage_path = live_dir / "0100_lineage.json"
    attestation_path = live_dir / "0100_lineage_merge_api_attestation.json"
    assert lineage_path.is_file(), f"published lineage missing: {lineage_path}"
    assert attestation_path.is_file(), f"attestation missing: {attestation_path}"
    lineage: Any = json.loads(lineage_path.read_text(encoding="utf-8"))
    attestation: Any = json.loads(attestation_path.read_text(encoding="utf-8"))
    lineage_sha = hashlib.sha256(lineage_path.read_bytes()).hexdigest()
    return lineage, attestation, lineage_sha


def test_published_lineage_sha_is_pinned() -> None:
    lineage, _, lineage_sha = _live_lineage_and_attestation()
    assert lineage_sha == LIVE_LINEAGE_SHA256
    assert lineage["merge_api"] == "fake_merge_dense (CPU lineage smoke; fake dense marker; never loads 4B)"


def test_lineage_merge_api_attestation_consistent_with_published_file() -> None:
    lineage, attestation, lineage_sha = _live_lineage_and_attestation()
    # document identity
    assert attestation["document_type"] == "P5_T4_LINEAGE_MERGE_API_ATTESTATION"
    assert attestation["amends_field"] == "merge_api"
    assert attestation["amended_document"]["sha256"] == lineage_sha
    assert attestation["amended_document"]["sha256"] == LIVE_LINEAGE_SHA256
    # original string quoted verbatim; attested string is the real PEFT description
    assert attestation["original_merge_api"] == lineage["merge_api"]
    attested = attestation["attested_merge_api"]
    assert "fake_merge_dense" not in attested
    assert "never loads 4B" not in attested
    assert "merge_and_unload" in attested or "PEFT" in attested
    # three tree shas rebound verbatim from the original file
    for field in ("source_adapter_tree_sha256", "base_tree_sha256", "dense_tree_sha256"):
        assert attestation["bound_tree_shas"][field] == lineage[field]
    # measurement fields are declared unchanged; eval-derivative flags hold
    assert attestation["not_a_trained_checkpoint"] is True
    assert attestation["derivative_only"] is True
    for field in (
        "source_adapter_tree_sha256",
        "base_tree_sha256",
        "dense_tree_sha256",
        "atomic_hash_bound",
        "freeze_id",
        "e1_receipt",
    ):
        assert field in attestation["does_not_change"]
