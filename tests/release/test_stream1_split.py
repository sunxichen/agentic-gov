"""Stream① four-file split & corpus invariants — T-HC-1..7, 51, 52a/b/c."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tests.helpers.release_imports import STREAM1_MODULES, require_attr
from tests.helpers.task_factories import (
    build_adversarial_pool,
    build_canonical_pool,
    build_main_pool,
    build_naturalized_pool,
    make_main_task,
    make_task,
)


def _write_split(out_dir: Path, candidates: list[dict[str, Any]]) -> None:
    """Invoke the implementation's Stream① splitter."""
    write_split = require_attr("write_stream1_split", STREAM1_MODULES)
    write_split(candidates, out_dir=out_dir)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _full_pool() -> list[dict[str, Any]]:
    return [
        *build_main_pool(5),
        *build_canonical_pool(132),
        *build_naturalized_pool(24),
        *build_adversarial_pool(150),
    ]


def test_stream1_outputs_exactly_four_files(tmp_path: Path) -> None:
    """T-HC-1a / HC-1: exactly four agent_sft_*.jsonl files."""
    _write_split(tmp_path, _full_pool())
    files = sorted(p.name for p in tmp_path.glob("agent_sft_*.jsonl"))
    assert files == [
        "agent_sft_adversarial.jsonl",
        "agent_sft_contrast_pairs.jsonl",
        "agent_sft_main.jsonl",
        "agent_sft_naturalized_pairs.jsonl",
    ]


def test_stream1_no_overlap_across_files(tmp_path: Path) -> None:
    """T-HC-1b / HC-1: pairwise task_id intersection is empty."""
    _write_split(tmp_path, _full_pool())
    sets = {
        name: {t["task_id"] for t in _load_jsonl(tmp_path / f"agent_sft_{name}.jsonl")}
        for name in ("main", "contrast_pairs", "naturalized_pairs", "adversarial")
    }
    keys = list(sets)
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            inter = sets[keys[i]] & sets[keys[j]]
            assert inter == set(), f"overlap between {keys[i]} and {keys[j]}: {inter}"


def test_main_rejects_pair_or_adversarial(tmp_path: Path) -> None:
    """T-HC-2 / HC-2, HC-45: main writer must raise on pair / adversarial / naturalized samples."""
    bad_main = make_main_task("bad_main_001", pair_id="pair_999", pair_side="A")
    candidates = [bad_main, *build_main_pool(2)]
    with pytest.raises(Exception) as exc:
        _write_split(tmp_path, candidates)
    assert "bad_main_001" in str(exc.value) or "pair_id" in str(exc.value).lower()


def test_contrast_pair_count_and_balance(tmp_path: Path) -> None:
    """T-HC-3a / HC-3: 264 entries, 132 A / 132 B, no __nat suffix."""
    _write_split(tmp_path, _full_pool())
    rows = _load_jsonl(tmp_path / "agent_sft_contrast_pairs.jsonl")
    assert len(rows) == 264
    sides = [r["metadata"]["pair_side"] for r in rows]
    assert sides.count("A") == 132 and sides.count("B") == 132
    assert all(not r["metadata"]["pair_id"].endswith("__nat") for r in rows)


def test_contrast_pair_rejects_naturalized_suffix(tmp_path: Path) -> None:
    """T-HC-3b / HC-3, HC-45: __nat-suffixed pair_id may not enter contrast file."""
    pool = _full_pool()
    pool.append(
        make_task(
            "fake_canonical_A",
            pair_id="pair_999__nat",
            pair_side="A",
        )
    )
    pool.append(
        make_task(
            "fake_canonical_B",
            pair_id="pair_999__nat",
            pair_side="B",
        )
    )
    with pytest.raises(Exception):
        _write_split(tmp_path, pool)


def test_naturalized_ab_balance_and_back_reference(tmp_path: Path) -> None:
    """T-HC-4a / HC-4: A==B count; naturalization_of points to canonical pair_id."""
    _write_split(tmp_path, _full_pool())
    nat_rows = _load_jsonl(tmp_path / "agent_sft_naturalized_pairs.jsonl")
    canonical_ids = {
        r["metadata"]["pair_id"]
        for r in _load_jsonl(tmp_path / "agent_sft_contrast_pairs.jsonl")
    }
    sides = [r["metadata"]["pair_side"] for r in nat_rows]
    assert sides.count("A") == sides.count("B") and sides.count("A") > 0
    for r in nat_rows:
        nat_of = r["metadata"]["naturalization_of"]
        assert nat_of in canonical_ids, f"orphan back-ref {nat_of}"
        assert r["metadata"]["pair_id"].endswith("__nat")


def test_naturalized_orphan_back_reference_raises(tmp_path: Path) -> None:
    """T-HC-4b / HC-4: orphan naturalization_of must raise."""
    pool = _full_pool()
    orphan = make_task(
        "orphan__nat_A",
        pair_id="orphan_pair__nat",
        pair_side="A",
        naturalization_of="pair_does_not_exist",
    )
    other = make_task(
        "orphan__nat_B",
        pair_id="orphan_pair__nat",
        pair_side="B",
        naturalization_of="pair_does_not_exist",
    )
    pool.extend([orphan, other])
    with pytest.raises(Exception):
        _write_split(tmp_path, pool)


def test_adversarial_count_150_and_flag_required(tmp_path: Path) -> None:
    """T-HC-5a / HC-5: 150 entries, flag non-empty, pair_id None."""
    _write_split(tmp_path, _full_pool())
    rows = _load_jsonl(tmp_path / "agent_sft_adversarial.jsonl")
    assert len(rows) == 150
    for r in rows:
        assert r["metadata"]["adversarial_flag"]
        assert r["metadata"].get("pair_id") is None


def test_adversarial_with_pair_id_raises(tmp_path: Path) -> None:
    """T-HC-5b / HC-5: pair_id + adversarial_flag must raise."""
    pool = _full_pool()
    pool.append(make_task("bad_adv", pair_id="pair_999", pair_side="A", adversarial_flag="fragmented_input"))
    with pytest.raises(Exception):
        _write_split(tmp_path, pool)


def test_assert_stream1_corpus_invariants_called_after_write(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """T-HC-6 / HC-6, HC-43, HC-45: invariants helper must be invoked after write."""
    invariants_fn = require_attr("assert_stream1_corpus_invariants", STREAM1_MODULES)
    write_split = require_attr("write_stream1_split", STREAM1_MODULES)

    called: list[Path] = []
    real = invariants_fn

    def _spy(out_dir: Any, *args: Any, **kwargs: Any) -> Any:
        called.append(Path(out_dir))
        return real(out_dir, *args, **kwargs)

    # The implementation must import the helper from the same module that
    # exposes it; monkeypatch by attribute on each candidate module.
    for mod_name in STREAM1_MODULES:
        try:
            import importlib

            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        if hasattr(mod, "assert_stream1_corpus_invariants"):
            monkeypatch.setattr(mod, "assert_stream1_corpus_invariants", _spy)

    write_split(_full_pool(), out_dir=tmp_path)
    assert called, "assert_stream1_corpus_invariants was not invoked after write"


def test_stream1_rejects_bootstrap_stage(tmp_path: Path) -> None:
    """T-HC-7 / HC-7, HC-8, HC-48: L2_nli.stage='bootstrap' must raise."""
    pool = _full_pool()
    bs = make_main_task("bootstrap_main")
    bs["metadata"]["verifier_results"]["L2_nli"]["stage"] = "bootstrap"
    pool.append(bs)
    with pytest.raises(Exception) as exc:
        _write_split(tmp_path, pool)
    assert "bootstrap" in str(exc.value).lower() or "bootstrap_main" in str(exc.value)


def test_stream1_rejects_unpassed_verifier_layer(tmp_path: Path) -> None:
    """T-HC-51 / HC-7, HC-51: any required layer passed=False must raise with task_id+layer."""
    pool = _full_pool()
    bad = make_main_task("layer_fail_001")
    bad["metadata"]["verifier_results"]["L4_rpcr"] = {"passed": False, "fail_reasons": ["leak"]}
    pool.append(bad)
    with pytest.raises(Exception) as exc:
        _write_split(tmp_path, pool)
    msg = str(exc.value)
    assert "layer_fail_001" in msg
    assert "L4_rpcr" in msg or "rpcr" in msg.lower()


def test_contrast_pair_each_pair_id_exactly_two_sides(tmp_path: Path) -> None:
    """T-HC-52a / HC-3, HC-52: per-pair invariant — each pair_id exactly 2 entries {A,B}."""
    pool = [*build_main_pool(2), *build_naturalized_pool(24), *build_adversarial_pool(150)]
    canonical = build_canonical_pool(132)
    # Force a malformed group: two A's for pair_000, missing A for pair_001
    canonical[1]["metadata"]["pair_side"] = "A"  # pair_000 second slot now A
    pool.extend(canonical)
    # global counter is still 132/132 only if we also flip one B to A elsewhere — adjust:
    # Re-balance: change pair_001 A → B so global count stays 132/132 but per-pair breaks.
    canonical[2]["metadata"]["pair_side"] = "B"
    with pytest.raises(Exception):
        _write_split(tmp_path, pool)


def test_naturalized_nonzero_count_and_exact_two_way_groups(tmp_path: Path) -> None:
    """T-HC-52b / HC-4, HC-52: nonzero + exact 2-way groups + valid back-ref."""
    # case 1: empty naturalized pool → must raise
    pool_empty = [*build_main_pool(2), *build_canonical_pool(132), *build_adversarial_pool(150)]
    with pytest.raises(Exception):
        _write_split(tmp_path, pool_empty)

    # case 2: naturalization_of points to incomplete canonical group
    incomplete_canonical = build_canonical_pool(132)
    incomplete_canonical = [t for t in incomplete_canonical if t["task_id"] != "pair_000_B"]
    pool_incomplete = [
        *build_main_pool(2),
        *incomplete_canonical,
        *build_naturalized_pool(24),  # references pair_000 which is now incomplete
        *build_adversarial_pool(150),
    ]
    out2 = tmp_path / "case2"
    out2.mkdir()
    with pytest.raises(Exception):
        _write_split(out2, pool_incomplete)


def test_stream1_rejects_conflicting_pair_and_adversarial_metadata(tmp_path: Path) -> None:
    """T-HC-52c / HC-3, HC-4, HC-5, HC-52: pair_id + adversarial_flag together must raise."""
    pool = _full_pool()
    bad = make_task(
        "conflict_001",
        pair_id="pair_999",
        pair_side="A",
        adversarial_flag="fragmented_input",
    )
    pool.append(bad)
    with pytest.raises(Exception):
        _write_split(tmp_path, pool)
