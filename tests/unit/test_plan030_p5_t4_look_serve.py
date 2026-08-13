"""CPU-only tests for P5-T4 W3 look-serve: 0100 ART adapter → dense merge
lineage (brief §3.2).  Fake directories only.

No CUDA, no 4B model load, no real merge, no provider, no W1 freeze file
touches, no ``phase_look.py`` creation.
"""

from __future__ import annotations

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
