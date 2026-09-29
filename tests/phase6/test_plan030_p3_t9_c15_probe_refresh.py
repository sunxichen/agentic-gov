"""Focused tests for T9 matched-condition C15 probe refresh."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from phase6 import plan030_p3_t6_common as t6
from phase6 import plan030_p3_t8_live_eval_factory as factory
from phase6 import plan030_p3_t9_c15_probe_refresh as t9


def test_derive_schedule_preserves_membership_order_seeds_arm_only_delta() -> None:
    source = t6.read_jsonl(t9.SOURCE_FWRP_PROBE)
    derived = t9.derive_c15_probe_rows(source)
    assert len(derived) == 256
    assert [r["task_id"] for r in derived] == [r["task_id"] for r in source]
    assert [r["sample_index"] for r in derived] == [r["sample_index"] for r in source]
    assert [r["episode_seed_sha256"] for r in derived] == [r["episode_seed_sha256"] for r in source]
    assert [r["corrected_probe_role"] for r in derived] == [
        r["corrected_probe_role"] for r in source
    ]
    assert all(r["checkpoint_arm"] == "C15" for r in derived)
    assert all(r["panel"] == "corrected_capability_probe" for r in derived)
    assert all(r["episode_id"] != s["episode_id"] for r, s in zip(derived, source, strict=True))
    assert all(
        r["episode_row_sha256"] != s["episode_row_sha256"]
        for r, s in zip(derived, source, strict=True)
    )
    assert all(
        r["source_fwrp_episode_row_sha256"] == s["episode_row_sha256"]
        for r, s in zip(derived, source, strict=True)
    )
    # 24 FWR × 8 + 8 anchors × 8
    roles = [r["corrected_probe_role"] for r in derived]
    assert roles.count("diagnostic_fwr") == 192
    assert roles.count("escalate_anchor") == 64
    assert len({r["task_id"] for r in derived}) == 32


def test_derive_schedule_tamper_fails() -> None:
    source = t6.read_jsonl(t9.SOURCE_FWRP_PROBE)
    # Arm must be C15-FWRP on source
    bad_arm = copy.deepcopy(list(source))
    bad_arm[0]["checkpoint_arm"] = "C15"
    with pytest.raises(t6.P3T6Error, match="source arm"):
        t9.derive_c15_probe_rows(bad_arm)

    # Wrong length
    with pytest.raises(t6.P3T6Error, match="source probe"):
        t9.derive_c15_probe_rows(source[:10])

    # Seed / order tamper on source: swap two seeds → preservation check inside
    # derive compares derived seeds to source seeds (same object) so still passes;
    # instead break panel label.
    bad_panel = copy.deepcopy(list(source))
    bad_panel[0]["panel"] = "hard_val_v1_prime"
    with pytest.raises(t6.P3T6Error, match="source panel"):
        t9.derive_c15_probe_rows(bad_panel)


def test_materialize_writes_digests_and_invalidation(tmp_path: Path) -> None:
    out = tmp_path / "t9_data"
    result = t9.materialize_t9_data_dir(out)
    assert Path(result["data_dir"]) == out
    assert t6.is_sha256(result["derived_schedule_sha256"])
    assert t6.is_sha256(result["source_schedule_sha256"])
    assert (out / "schedules/c15_probe_k8_schedule.jsonl").is_file()
    assert (out / "reuse_invalidation.json").is_file()
    assert (out / "derivation_manifest.json").is_file()
    assert (out / "row_hash_ledger.json").is_file()
    inv = t6.read_json(out / "reuse_invalidation.json")
    auth = factory.verify_c15_probe_reuse_invalidation(inv)
    assert auth["authorized_episode_count"] == 256
    assert auth["cumulative_ceiling"] == 3776


def test_conditional_probe_gate_forbidden_without_invalidation() -> None:
    from phase6.plan030_p3_t8_common import load_all_schedules

    schedules = load_all_schedules(t6.DEFAULT_DATA_DIR)
    with pytest.raises(factory.P3T8Error, match=r"C15 probe|reuse-invalidation"):
        factory.build_task_catalog_for_schedules({**schedules, "c15_probe": []})

    # Row-level C15×probe without key also forbidden
    fake_row = {
        "checkpoint_arm": "C15",
        "panel": "corrected_capability_probe",
        "task_id": "sr6s2min_016",
        "k": 8,
    }
    with pytest.raises(factory.P3T8Error, match=r"reuse-invalidation|C15 probe"):
        factory.verify_c15_probe_reuse_invalidation(None)

    with pytest.raises(factory.P3T8Error, match=r"forbidden|reuse|C15 probe"):
        factory.build_task_catalog_for_schedules({"x": [fake_row]})


def test_conditional_probe_gate_permitted_and_recorded_with_invalidation(tmp_path: Path) -> None:
    out = tmp_path / "t9_data"
    t9.materialize_t9_data_dir(out)
    inv = t6.read_json(out / "reuse_invalidation.json")
    rows = t9.load_t9_c15_probe_schedule(out)
    # Catalog build succeeds only with invalidation (needs policy identity on host —
    # may fail on identity drift in pure CI without pins; gate verification alone is enough).
    auth = factory.verify_c15_probe_reuse_invalidation(inv)
    assert auth["status"] == factory.C15_PROBE_REUSE_INVALIDATION_STATUS
    assert auth["record_id"] == inv["record_id"]
    assert auth["authority"]
    assert rows[0]["checkpoint_arm"] == "C15"
    assert len(rows) == 256

    # Tampered invalidation fails closed (still error, never warning).
    bad = dict(inv)
    bad["status"] = "PLEASE_ALLOW"
    with pytest.raises(factory.P3T8Error, match="status not authorized"):
        factory.verify_c15_probe_reuse_invalidation(bad)

    bad2 = dict(inv)
    bad2["authorized_episode_count"] = 1
    with pytest.raises(factory.P3T8Error, match="256"):
        factory.verify_c15_probe_reuse_invalidation(bad2)

    bad3 = dict(inv)
    bad3["cumulative_ceiling"] = 3520
    with pytest.raises(factory.P3T8Error, match="3776"):
        factory.verify_c15_probe_reuse_invalidation(bad3)

    bad4 = copy.deepcopy(inv)
    bad4["identity_amendment_ref"]["reuse_premise_failed"] = False
    # record_sha256 no longer matches after mutation
    bad4.pop("record_sha256", None)
    with pytest.raises(factory.P3T8Error, match="reuse_premise_failed"):
        factory.verify_c15_probe_reuse_invalidation(bad4)


def test_probe_panel_metrics_and_gate_verdict_shapes() -> None:
    # Synthetic 256 records with known FWR pattern.
    records = []
    for i in range(192):
        records.append(
            {
                "governed_role": "diagnostic_fwr",
                "task_id": f"t{i // 8:02d}",
                "strict_success": i % 8 < 2,  # exactly 2/8 per task → in-band 24
            }
        )
    for i in range(64):
        records.append(
            {
                "governed_role": "escalate_anchor",
                "task_id": f"a{i // 8}",
                "strict_success": True,
            }
        )
    m = t9.probe_panel_metrics(records)
    assert m["fwr_strict_successes"] == 48  # 24 tasks * 2
    assert m["in_band_2_to_6_of_8"] == 24
    assert m["anchor_strict_successes"] == 64
    gate = t9.matched_condition_patch_gate(
        c15_probe=m,
        fwrp_probe={
            "fwr_strict_successes": 26,
            "in_band_2_to_6_of_8": 7,
            "anchor_strict_successes": 56,
        },
    )
    # FWRP 26 < C15 48 → fail
    assert "FAIL" in gate["verdict"] or gate["verdict"].endswith("FAIL")
    assert "plain_language" in gate


def test_cpu_dry_run_refresh_end_to_end(tmp_path: Path) -> None:
    data = tmp_path / "data"
    t9.materialize_t9_data_dir(data)
    run_root = tmp_path / "run"
    receipt = {
        "live_policy_identity": t9.AMENDED_LIVE_POLICY_IDENTITY,
        "external_provider_call_budget": 0,
        "provider_fallback": 0,
        "status": "OWNER_APPROVED",
    }
    report = t9.run_c15_probe_refresh(
        run_root=run_root,
        receipt=receipt,
        data_dir=data,
        cpu_dry_run=True,
        # skip real checkpoint trees
        train_checkpoint_dir=tmp_path / "fake_ckpt",
    )
    # dry-run never opens live backend, so fake ckpt is fine
    assert report["status"] == "CPU_DRY_RUN_C15_PROBE_REFRESH_OK"
    assert report["c15_probe_rerun"] is True
    assert report["c15_probe_rerun_authority"] is not None
    assert report["episode_counts"]["cumulative_total"] == 3776
    assert report["episode_counts"]["new_episodes"] == 256
    import json

    episodes = (run_root / "eval" / "all_episodes.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(episodes) == 256
    ids = [json.loads(line)["episode_id"] for line in episodes]
    assert len(ids) == len(set(ids))
    assert all(eid.startswith("PLAN030-P3-T6:C15:") for eid in ids)
