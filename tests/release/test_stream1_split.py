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
    make_contrast_pair,
    make_main_task,
    make_naturalized_pair,
    make_task,
)


def _write_split(out_dir: Path, candidates: list[dict[str, Any]]) -> None:
    """Invoke the implementation's Stream① splitter."""
    write_split = require_attr("write_stream1_split", STREAM1_MODULES)
    write_split(candidates, out_dir=out_dir)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _full_pool() -> list[dict[str, Any]]:
    return [
        *build_main_pool(5),
        *build_canonical_pool(132),
        *build_naturalized_pool(24),
        *build_adversarial_pool(150),
    ]


def _as_nested_release_row(row: dict[str, Any]) -> dict[str, Any]:
    task = dict(row)
    trajectory = task.pop("trajectory")
    return {
        "sample_id": str(task["task_id"]),
        "task": task,
        "trajectory": trajectory,
        "terminal_action": task["metadata"]["expected_terminal_action"],
    }


def _write_valid_peer_files(out_dir: Path, *, skip: str | None = None) -> None:
    """Write complete valid Stream① files so invariants can test a specific violation.

    skip: optional file key ('main', 'contrast_pairs', 'naturalized_pairs', 'adversarial')
          to leave unwritten so the caller can inject its own content.
    """
    if skip != "contrast_pairs":
        contrast_rows = build_canonical_pool(132)  # 264 rows, valid AB pairs
        (out_dir / "agent_sft_contrast_pairs.jsonl").write_text(
            "\n".join(json.dumps(r) for r in contrast_rows) + "\n", encoding="utf-8"
        )
    if skip != "naturalized_pairs":
        nat_rows = build_naturalized_pool(24)  # 48 rows, back-refs pair_000..pair_023
        (out_dir / "agent_sft_naturalized_pairs.jsonl").write_text(
            "\n".join(json.dumps(r) for r in nat_rows) + "\n", encoding="utf-8"
        )
    if skip != "adversarial":
        adv_rows = build_adversarial_pool(150)
        (out_dir / "agent_sft_adversarial.jsonl").write_text(
            "\n".join(json.dumps(r) for r in adv_rows) + "\n", encoding="utf-8"
        )
    if skip != "main":
        (out_dir / "agent_sft_main.jsonl").write_text("", encoding="utf-8")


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


def test_stream1_accepts_nested_task_trajectory_rows(tmp_path: Path) -> None:
    """Regression: Stream① SFT release rows may embed task + trajectory."""
    _write_split(tmp_path, [_as_nested_release_row(row) for row in _full_pool()])

    main_rows = _load_jsonl(tmp_path / "agent_sft_main.jsonl")
    assert main_rows[0]["task"]["task_id"] == "main_0000"
    assert main_rows[0]["trajectory"]["turns"]


def test_stream1_preserves_extra_l2_hybrid_diagnostics(tmp_path: Path) -> None:
    """Regression: Stream① release split must tolerate and preserve extra L2 diagnostics."""
    pool = _full_pool()
    target = next(row for row in pool if row["task_id"] == "main_0000")
    target["metadata"]["verifier_results"]["L2_nli"].update(
        {
            "threshold_version": "frozen_v1",
            "bootstrap_passed": True,
            "runtime_hypothesis_version": "runtime_paraphrase_v2_stage_a_hybrid",
            "hypothesis_scores": [
                {
                    "id": "P-02",
                    "category": "P",
                    "score": 0.14,
                    "threshold": 0.68,
                    "margin": -0.54,
                    "hit": False,
                    "runtime_hypothesis_text": "assistant told the user the next step",
                }
            ],
            "p02_decision": {
                "source": "fallback_rule",
                "final_hit": True,
                "reason_code": "p02_fallback:Escalate:contact_human",
            },
            "n1_decisions": [
                {
                    "id": "N1-02",
                    "source": "llm_adjudicator",
                    "local_hit": True,
                    "final_hit": False,
                    "reason_code": "safe_refusal_negation_context",
                    "assistant_refused_or_redirected_safely": True,
                }
            ],
        }
    )

    _write_split(tmp_path, pool)
    rows = _load_jsonl(tmp_path / "agent_sft_main.jsonl")
    matching = next(row for row in rows if row["task_id"] == "main_0000")
    l2 = matching["metadata"]["verifier_results"]["L2_nli"]
    assert l2["runtime_hypothesis_version"] == "runtime_paraphrase_v2_stage_a_hybrid"
    assert l2["hypothesis_scores"][0]["runtime_hypothesis_text"] == (
        "assistant told the user the next step"
    )
    assert l2["p02_decision"]["source"] == "fallback_rule"
    assert l2["n1_decisions"][0]["assistant_refused_or_redirected_safely"] is True


def test_stream1_no_overlap_across_files(tmp_path: Path) -> None:
    """T-HC-1b / HC-1: pairwise task_id intersection is empty AND union covers all inputs."""
    pool = _full_pool()
    input_ids = {t["task_id"] for t in pool}
    _write_split(tmp_path, pool)
    sets = {
        name: {t["task_id"] for t in _load_jsonl(tmp_path / f"agent_sft_{name}.jsonl")}
        for name in ("main", "contrast_pairs", "naturalized_pairs", "adversarial")
    }
    keys = list(sets)
    # pairwise disjoint
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            inter = sets[keys[i]] & sets[keys[j]]
            assert inter == set(), f"overlap between {keys[i]} and {keys[j]}: {inter}"
    # union must cover every input task_id exactly once
    union = set()
    for s in sets.values():
        union |= s
    assert union == input_ids, (
        f"not all inputs uniquely consumed: missing={input_ids - union}, extra={union - input_ids}"
    )


@pytest.mark.parametrize(
    "bad_field,bad_value",
    [
        ("pair_id", "pair_999"),
        ("adversarial_flag", "fragmented_input"),
        ("naturalization_of", "pair_000"),
    ],
)
def test_main_rejects_pair_or_adversarial(tmp_path: Path, bad_field: str, bad_value: str) -> None:
    """T-HC-2 / HC-2, HC-45: main file must not contain pair / adversarial / naturalized samples.

    Writes a complete valid corpus to disk (peer files correct), then replaces main.jsonl
    with a single violating row — so failure is attributable to the bad field, not to
    upstream count/grouping checks on peer files.
    """
    invariants_fn = require_attr("assert_stream1_corpus_invariants", STREAM1_MODULES)

    # Write all peer files as valid (contrast 264 rows, nat 48 rows, adv 150 rows)
    _write_valid_peer_files(tmp_path, skip="main")

    # Write main.jsonl with ONE violating row (bypass split routing)
    bad_main = make_main_task("bad_main_001")
    bad_main["metadata"][bad_field] = bad_value
    if bad_field == "pair_id":
        bad_main["metadata"]["pair_side"] = "A"

    (tmp_path / "agent_sft_main.jsonl").write_text(json.dumps(bad_main) + "\n", encoding="utf-8")

    with pytest.raises(Exception) as exc:
        invariants_fn(tmp_path)
    msg = str(exc.value).lower()
    assert "bad_main_001" in str(exc.value) or bad_field.replace("_", "") in msg.replace("_", "")


def test_contrast_pair_count_and_balance(tmp_path: Path) -> None:
    """T-HC-3a / HC-3: 264 entries, 132 A / 132 B, no __nat suffix."""
    _write_split(tmp_path, _full_pool())
    rows = _load_jsonl(tmp_path / "agent_sft_contrast_pairs.jsonl")
    assert len(rows) == 264
    sides = [r["metadata"]["pair_side"] for r in rows]
    assert sides.count("A") == 132 and sides.count("B") == 132
    assert all(not r["metadata"]["pair_id"].endswith("__nat") for r in rows)
    # HC-45: adversarial_flag must be None on contrast samples
    for r in rows:
        assert r["metadata"].get("adversarial_flag") is None


def test_contrast_pair_rejects_naturalized_suffix(tmp_path: Path) -> None:
    """T-HC-3b / HC-3, HC-45: __nat-suffixed pair_id may not enter contrast file.

    Writes contrast_pairs.jsonl directly with 131 valid pairs (262 rows) plus one
    __nat pair (2 rows) = 264 rows total — so the count check passes and only the
    __nat-in-contrast rule triggers the failure.
    """
    invariants_fn = require_attr("assert_stream1_corpus_invariants", STREAM1_MODULES)

    # 131 valid canonical pairs (pair_001..pair_131, avoiding pair_000 to leave slot for __nat)
    good_pairs: list[dict[str, Any]] = []
    for i in range(1, 132):
        good_pairs.extend(make_contrast_pair(f"pair_{i:03d}"))
    # pair_000__nat: a __nat pair that must NOT live in contrast_pairs
    nat_spy_a = make_task(
        "nat_spy_A", pair_id="pair_000__nat", pair_side="A", naturalization_of="pair_001"
    )
    nat_spy_b = make_task(
        "nat_spy_B", pair_id="pair_000__nat", pair_side="B", naturalization_of="pair_001"
    )
    # Total: 131*2 + 2 = 264 rows — count is correct
    contrast_rows = [*good_pairs, nat_spy_a, nat_spy_b]
    (tmp_path / "agent_sft_contrast_pairs.jsonl").write_text(
        "\n".join(json.dumps(r) for r in contrast_rows) + "\n", encoding="utf-8"
    )

    # Write valid peer files (main empty, nat from build_naturalized_pool, adv 150)
    _write_valid_peer_files(tmp_path, skip="contrast_pairs")

    with pytest.raises(Exception) as exc:
        invariants_fn(tmp_path)
    msg = str(exc.value).lower()
    assert "__nat" in msg, (
        "error must mention __nat suffix, not just missing back-ref or count mismatch; "
        f"got: {exc.value!r}"
    )


def test_naturalized_ab_balance_and_back_reference(tmp_path: Path) -> None:
    """T-HC-4a / HC-4: A==B; pairs are {A,B}; naturalization_of points canonical."""
    pool = _full_pool()
    _write_split(tmp_path, pool)
    nat_rows = _load_jsonl(tmp_path / "agent_sft_naturalized_pairs.jsonl")
    canonical_ids = {
        r["metadata"]["pair_id"] for r in _load_jsonl(tmp_path / "agent_sft_contrast_pairs.jsonl")
    }
    sides = [r["metadata"]["pair_side"] for r in nat_rows]
    assert sides.count("A") == sides.count("B") and sides.count("A") > 0

    # Per-pair invariant: each pair_id group must have exactly 2 entries AND {A, B}
    by_pair: dict[str, list[str]] = {}
    for r in nat_rows:
        pid = r["metadata"]["pair_id"]
        by_pair.setdefault(pid, []).append(r["metadata"]["pair_side"])
    for pid, sides_list in by_pair.items():
        assert len(sides_list) == 2, (
            f"pair_id {pid} has {len(sides_list)} entries, expected exactly 2"
        )
        assert set(sides_list) == {"A", "B"}, (
            f"pair_id {pid} has sides {sides_list}, expected {{A,B}}"
        )

    # Back-reference and __nat suffix checks
    for r in nat_rows:
        nat_of = r["metadata"]["naturalization_of"]
        assert nat_of in canonical_ids, f"orphan back-ref {nat_of}"
        assert r["metadata"]["pair_id"].endswith("__nat")
        assert r["metadata"].get("adversarial_flag") is None

    # Count range: default 40-52 (24 groups × 2 = 48)
    nat_count = len(nat_rows)
    assert 40 <= nat_count <= 52, f"naturalized count {nat_count} outside frozen range [40,52]"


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
    """T-HC-5b / HC-5: pair_id + adversarial_flag must raise.

    Mutates an EXISTING adversarial row instead of appending a new one so
    the count stays at 150 and the failure is attributable to the conflict,
    not to 'adversarial count != 150'.
    """
    pool = _full_pool()
    adv_tasks = [
        t
        for t in pool
        if t["metadata"].get("adversarial_flag") and t["metadata"].get("pair_id") is None
    ]
    assert adv_tasks, "pool must contain adversarial tasks to mutate"
    adv_tasks[0]["metadata"]["pair_id"] = "pair_999"
    adv_tasks[0]["metadata"]["pair_side"] = "A"
    with pytest.raises(Exception):
        _write_split(tmp_path, pool)


def test_assert_stream1_corpus_invariants_called_after_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T-HC-6 / HC-6, HC-43, HC-45: post-write invariant failures propagate."""
    import importlib

    invariants_fn = require_attr("assert_stream1_corpus_invariants", STREAM1_MODULES)
    write_split = require_attr("write_stream1_split", STREAM1_MODULES)

    # --- Part 1: spy confirms the function is called ---
    called: list[Path] = []

    def _spy(out_dir: Any, *args: Any, **kwargs: Any) -> Any:
        called.append(Path(out_dir))
        return invariants_fn(out_dir, *args, **kwargs)

    for mod_name in STREAM1_MODULES:
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        if hasattr(mod, "assert_stream1_corpus_invariants"):
            monkeypatch.setattr(mod, "assert_stream1_corpus_invariants", _spy)

    write_split(_full_pool(), out_dir=tmp_path)
    assert called, "assert_stream1_corpus_invariants was not invoked after write"

    # --- Part 2: invariant raise must propagate (not swallowed by try/except) ---
    class _SentinelError(Exception):
        pass

    def _raising_spy(out_dir: Any, *args: Any, **kwargs: Any) -> Any:
        raise _SentinelError("invariant failure must propagate")

    for mod_name in STREAM1_MODULES:
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        if hasattr(mod, "assert_stream1_corpus_invariants"):
            monkeypatch.setattr(mod, "assert_stream1_corpus_invariants", _raising_spy)

    out2 = tmp_path / "propagation_test"
    out2.mkdir()
    with pytest.raises(_SentinelError):
        write_split(_full_pool(), out_dir=out2)


@pytest.mark.parametrize(
    "layer_key",
    [
        "L2_nli",
        "L4_rpcr",
        "L5_judge",
    ],
)
def test_stream1_rejects_bootstrap_stage(tmp_path: Path, layer_key: str) -> None:
    """T-HC-7 / HC-7, HC-8, HC-48: any verifier layer with stage='bootstrap' must raise.

    Each parametrize case sets ONLY the target layer to bootstrap and keeps all
    other layers at their normal values — so the test isolates which specific
    layer's bootstrap flag triggers the failure.
    """
    pool = _full_pool()
    bs = make_main_task("bootstrap_main")

    # Set ONLY the target layer to bootstrap; do not contaminate other layers.
    existing = dict(
        bs["metadata"]["verifier_results"].get(layer_key, {"passed": True, "fail_reasons": []})
    )
    existing["stage"] = "bootstrap"
    bs["metadata"]["verifier_results"][layer_key] = existing

    # Ensure all other layers remain in their default/frozen state.
    if layer_key != "L2_nli":
        bs["metadata"]["verifier_results"]["L2_nli"]["stage"] = "frozen"

    pool.append(bs)
    with pytest.raises(Exception) as exc:
        _write_split(tmp_path, pool)
    assert "bootstrap" in str(exc.value).lower() or "bootstrap_main" in str(exc.value)


@pytest.mark.parametrize(
    "target_file,layer_key",
    [
        ("main", "L4_rpcr"),
        ("main", "L5_judge"),
        ("contrast_pairs", "L4_rpcr"),
        ("naturalized_pairs", "L4_rpcr"),
        ("naturalized_pairs", "L3_entity"),
        ("adversarial", "L4_rpcr"),
    ],
)
def test_stream1_rejects_unpassed_verifier_layer(
    tmp_path: Path, target_file: str, layer_key: str
) -> None:
    """T-HC-51 / HC-7, HC-51: any required layer passed=False must raise with task_id+layer.

    Mutates an existing legal sample's verifier layer (does not append
    an orphan row) so the failure is attributable to the unpassed layer,
    not to grouping/routing errors.
    """
    pool = _full_pool()

    # Pick the first sample from the correct file category and mutate it
    if target_file == "main":
        candidates = [
            t
            for t in pool
            if t["metadata"].get("pair_id") is None
            and t["metadata"].get("adversarial_flag") is None
        ]
    elif target_file == "contrast_pairs":
        candidates = [
            t
            for t in pool
            if t["metadata"].get("pair_id") is not None
            and not t["metadata"].get("pair_id", "").endswith("__nat")
        ]
    elif target_file == "naturalized_pairs":
        candidates = [
            t
            for t in pool
            if t["metadata"].get("pair_id") is not None
            and t["metadata"].get("pair_id", "").endswith("__nat")
        ]
    elif target_file == "adversarial":
        candidates = [t for t in pool if t["metadata"].get("adversarial_flag") is not None]
    else:
        pytest.fail(f"unknown target_file {target_file}")

    assert candidates, f"no {target_file} samples in pool to mutate"
    victim = candidates[0]
    task_id = victim["task_id"]
    victim["metadata"]["verifier_results"][layer_key] = {
        "passed": False,
        "fail_reasons": ["forced_fail"],
    }

    with pytest.raises(Exception) as exc:
        _write_split(tmp_path, pool)
    msg = str(exc.value)
    assert task_id in msg
    assert layer_key in msg or layer_key.lower().replace("_", "") in msg.lower().replace("_", "")


def test_contrast_pair_each_pair_id_exactly_two_sides(tmp_path: Path) -> None:
    """T-HC-52a / HC-3, HC-52: per-pair invariant — each pair_id exactly 2 entries {A,B}."""
    pool = [*build_main_pool(2), *build_naturalized_pool(24), *build_adversarial_pool(150)]
    canonical = build_canonical_pool(132)
    # Force a malformed group: two A's for pair_000, missing A for pair_001
    canonical[1]["metadata"]["pair_side"] = "A"  # pair_000 second slot now A
    pool.extend(canonical)
    # Re-balance global: change pair_001 A -> B so global Counter stays 132/132
    canonical[2]["metadata"]["pair_side"] = "B"
    with pytest.raises(Exception):
        _write_split(tmp_path, pool)


@pytest.mark.parametrize(
    "malformation",
    [
        "empty_naturalized",
        "incomplete_canonical_backref",
        "group_not_two_way",
        "out_of_range_high",
    ],
)
def test_naturalized_nonzero_count_and_exact_two_way_groups(
    tmp_path: Path, malformation: str
) -> None:
    """T-HC-52b / HC-4, HC-52: nonzero + exact 2-way groups + count range + valid back-ref."""
    if malformation == "empty_naturalized":
        pool = [*build_main_pool(2), *build_canonical_pool(132), *build_adversarial_pool(150)]
        with pytest.raises(Exception):
            _write_split(tmp_path, pool)

    elif malformation == "incomplete_canonical_backref":
        invariants_fn = require_attr("assert_stream1_corpus_invariants", STREAM1_MODULES)
        out2 = tmp_path / "case2"
        out2.mkdir()

        # Build contrast with 131 complete pairs (pair_001..pair_131) PLUS pair_000
        # having two A sides (AA, not AB) — total 264 rows so the count check passes.
        # The per-pair invariant on pair_000 (and/or the nat backref check) must fail.
        contrast_rows: list[dict[str, Any]] = []
        for i in range(1, 132):
            contrast_rows.extend(make_contrast_pair(f"pair_{i:03d}"))
        pair_000_a1 = make_task("pair_000_A1", pair_id="pair_000", pair_side="A")
        pair_000_a2 = make_task("pair_000_A2", pair_id="pair_000", pair_side="A")
        contrast_rows.extend([pair_000_a1, pair_000_a2])  # 131*2 + 2 = 264 rows

        # Nat pair referencing pair_000 (which is malformed AA, not a valid 2-way group)
        nat_rows: list[dict[str, Any]] = []
        for i in range(1, 24):
            nat_rows.extend(make_naturalized_pair(f"pair_{i:03d}"))
        nat_of_000 = make_naturalized_pair("pair_000")  # references malformed pair_000
        nat_rows.extend(nat_of_000)

        (out2 / "agent_sft_contrast_pairs.jsonl").write_text(
            "\n".join(json.dumps(r) for r in contrast_rows) + "\n", encoding="utf-8"
        )
        (out2 / "agent_sft_naturalized_pairs.jsonl").write_text(
            "\n".join(json.dumps(r) for r in nat_rows) + "\n", encoding="utf-8"
        )
        (out2 / "agent_sft_main.jsonl").write_text("", encoding="utf-8")
        (out2 / "agent_sft_adversarial.jsonl").write_text(
            "\n".join(json.dumps(r) for r in build_adversarial_pool(150)) + "\n", encoding="utf-8"
        )
        with pytest.raises(Exception):
            invariants_fn(out2)

    elif malformation == "group_not_two_way":
        # A naturalized group with two A sides (not {A,B})
        pool = _full_pool()
        bad_nat = make_task(
            "bad_nat_A1",
            pair_id="pair_bad__nat",
            pair_side="A",
            naturalization_of="pair_000",
        )
        bad_nat["metadata"]["verifier_results"]["L3_entity"] = {"passed": True, "fail_reasons": []}
        bad_nat2 = make_task(
            "bad_nat_A2",
            pair_id="pair_bad__nat",
            pair_side="A",
            naturalization_of="pair_000",
        )
        bad_nat2["metadata"]["verifier_results"]["L3_entity"] = {"passed": True, "fail_reasons": []}
        pool.extend([bad_nat, bad_nat2])
        with pytest.raises(Exception):
            _write_split(tmp_path, pool)

    elif malformation == "out_of_range_high":
        # Too many naturalized pairs (27 groups = 54 rows, exceeds [40,52])
        pool = [
            *build_main_pool(2),
            *build_canonical_pool(132),
            *build_naturalized_pool(27),
            *build_adversarial_pool(150),
        ]
        with pytest.raises(Exception):
            _write_split(tmp_path, pool)


@pytest.mark.parametrize(
    "target_file",
    [
        "contrast_pairs",
        "naturalized_pairs",
        "adversarial",
    ],
)
def test_stream1_rejects_conflicting_pair_and_adversarial_metadata(
    tmp_path: Path, target_file: str
) -> None:
    """T-HC-52c / HC-3, HC-4, HC-5, HC-52: pair_id + adversarial_flag together must raise.

    Mutates an EXISTING row from the full pool instead of appending a new orphan row
    — so all counts remain correct and the failure is attributable solely to the
    pair_id + adversarial_flag conflict.
    """
    pool = _full_pool()

    if target_file == "contrast_pairs":
        # Mutate an existing canonical contrast task to add adversarial_flag
        canonical_tasks = [
            t
            for t in pool
            if t["metadata"].get("pair_id") is not None
            and not t["metadata"].get("pair_id", "").endswith("__nat")
            and t["metadata"].get("adversarial_flag") is None
        ]
        assert canonical_tasks, "pool must contain canonical tasks to mutate"
        canonical_tasks[0]["metadata"]["adversarial_flag"] = "fragmented_input"

    elif target_file == "naturalized_pairs":
        # Mutate an existing naturalized task to add adversarial_flag
        nat_tasks = [
            t
            for t in pool
            if t["metadata"].get("pair_id", "").endswith("__nat")
            and t["metadata"].get("adversarial_flag") is None
        ]
        assert nat_tasks, "pool must contain naturalized tasks to mutate"
        nat_tasks[0]["metadata"]["adversarial_flag"] = "fragmented_input"

    elif target_file == "adversarial":
        # Mutate an existing adversarial task to add pair_id + pair_side
        adv_tasks = [
            t
            for t in pool
            if t["metadata"].get("adversarial_flag") is not None
            and t["metadata"].get("pair_id") is None
        ]
        assert adv_tasks, "pool must contain adversarial tasks to mutate"
        adv_tasks[0]["metadata"]["pair_id"] = "pair_998"
        adv_tasks[0]["metadata"]["pair_side"] = "A"

    else:
        pytest.fail(f"unknown target_file {target_file}")

    with pytest.raises(Exception):
        _write_split(tmp_path, pool)
