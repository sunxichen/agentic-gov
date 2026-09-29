"""S3-R2 F1 — policy-only loss floor (default-off), patch behavior, diagnostics."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest
from phase6.art.loss_norm_floor import (
    DEFAULT_LOSS_NORM_N,
    N_NORM_RATIONALE,
    diagnose_skip_batch_scales,
    effective_denominator,
    entropy_scale_factor,
    loss_norm_floor_enabled,
    loss_scale_factor,
    policy_denominator,
    stock_denominator,
)

REPO = Path(__file__).resolve().parents[2]
PATCH = REPO / "patches/art/phase6-s3r2-loss-norm-floor.patch"
ART_LOSS = Path("/Users/sunxichen/Projects/ART/src/art/loss.py")
ART_ROOT = ART_LOSS.parents[2] if ART_LOSS.exists() else None
T4R_REPORT = REPO / "phase6/runs/s3_control/cuda-t4r-b1r/evidence/b1r_report.json"
F1_SCRIPT = REPO / "scripts/phase6_s3r2_f1_loss_norm_diagnostic.py"
CUDA_ART_COMMIT = "e7606bf92e109981d9793c6e592d2c261253f11e"
CUDA_ART_LOSS_BLOB = "99719be19909ec49f6d8f916e68f24443fa15bd8"


def test_floor_default_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PHASE6_LOSS_NORM_FLOOR", raising=False)
    assert loss_norm_floor_enabled() is False
    assert stock_denominator(160.0) == pytest.approx(160.0 + 1e-18)
    assert policy_denominator(160.0) == pytest.approx(160.0 + 1e-18)
    assert entropy_scale_factor(160.0) == 1.0


def test_policy_floor_enabled_short_mask(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PHASE6_LOSS_NORM_FLOOR", "1")
    monkeypatch.setenv("PHASE6_LOSS_NORM_N", "512")
    assert loss_norm_floor_enabled() is True
    assert policy_denominator(160.0) == pytest.approx(512.0 + 1e-18)
    assert stock_denominator(160.0) == pytest.approx(160.0 + 1e-18)
    # Entropy path is never floored.
    assert entropy_scale_factor(160.0, enabled=True, n_norm=512.0) == 1.0
    assert policy_denominator(800.0) == pytest.approx(800.0 + 1e-18)


def test_sum_reduction_unaffected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PHASE6_LOSS_NORM_FLOOR", "1")
    assert policy_denominator(10.0, reduction="sum") == 1.0
    assert stock_denominator(10.0, reduction="sum") == 1.0


def test_loss_scale_factor_matches_ratio(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PHASE6_LOSS_NORM_FLOOR", "1")
    monkeypatch.setenv("PHASE6_LOSS_NORM_N", "512")
    assert loss_scale_factor(160.0) == pytest.approx(160.0 / 512.0)
    assert loss_scale_factor(900.0) == pytest.approx(1.0)


def test_effective_denominator_is_policy_alias(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PHASE6_LOSS_NORM_FLOOR", "1")
    assert effective_denominator(100.0, enabled=True, n_norm=256.0) == pytest.approx(256.0 + 1e-18)


def test_n_norm_rationale_is_f1v_candidate_not_p50() -> None:
    assert "F1-V candidate" in N_NORM_RATIONALE
    assert "P50" in N_NORM_RATIONALE
    assert "16.4" in N_NORM_RATIONALE
    assert DEFAULT_LOSS_NORM_N == 512.0


def test_diagnose_skip_batch_scales_from_t4r_evidence() -> None:
    assert T4R_REPORT.exists()
    report = json.loads(T4R_REPORT.read_text(encoding="utf-8"))

    def walk(obj: object) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        if isinstance(obj, dict):
            if obj.get("event") == "phase6_grad_guard_skip":
                out.append(obj)
            for value in obj.values():
                out.extend(walk(value))
        elif isinstance(obj, list):
            for value in obj:
                out.extend(walk(value))
        return out

    skips = walk(report)
    assert len(skips) == 8
    assistant = [float(s["batch_metadata"]["assistant_tokens"]) for s in skips]
    assert all(float(s["batch_metadata"]["seq_len"]) == 4096.0 for s in skips)
    assert all(float(s["batch_metadata"]["batch_size"]) == 1.0 for s in skips)

    rows = diagnose_skip_batch_scales(assistant, n_norm=DEFAULT_LOSS_NORM_N)
    assert len(rows) == 8
    for row in rows:
        assert 0.0 < row["policy_loss_scale_factor"] <= 1.0
        assert row["entropy_scale_factor"] == 1.0
        assert row["floored_denominator"] >= row["stock_denominator"]
        # 16.4-class projection still above guard when N~212 and N_norm=512
        # is an F1-V matter, not asserted as fixed here.


def test_patch_documents_policy_only_and_f1v_n_norm() -> None:
    text = PATCH.read_text(encoding="utf-8")
    assert CUDA_ART_COMMIT in text
    assert CUDA_ART_LOSS_BLOB in text
    assert "openpipe-art==0.5.18" in text
    assert "PHASE6_LOSS_NORM_FLOOR" in text
    assert "policy" in text.lower()
    assert "entropy" in text.lower()
    assert "pad width" in text
    assert "default off" in text.lower()
    assert "_phase6_policy_denominator" in text
    assert "F1-V candidate" in text or "F1-V" in text
    # Must not claim flooring shared AlignedLossInputs.denominator for entropy.
    assert "floor only the policy-loss" in text or "POLICY-ONLY" in text


@pytest.mark.skipif(ART_ROOT is None or not ART_LOSS.exists(), reason="local ART missing")
def test_git_apply_check_on_local_art() -> None:
    result = subprocess.run(
        ["git", "apply", "--check", str(PATCH)],
        cwd=ART_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr or result.stdout


@pytest.mark.skipif(ART_ROOT is None or not ART_LOSS.exists(), reason="local ART missing")
def test_patched_art_copy_floors_policy_not_entropy(tmp_path: Path) -> None:
    """Apply patch to a temporary ART tree and assert policy-only floor behavior."""

    art_tmp = tmp_path / "ART"
    loss_dir = art_tmp / "src" / "art"
    loss_dir.mkdir(parents=True)
    shutil.copy2(ART_LOSS, loss_dir / "loss.py")
    (loss_dir / "__init__.py").write_text("", encoding="utf-8")
    utils = loss_dir / "utils"
    utils.mkdir(parents=True)
    (utils / "__init__.py").write_text("", encoding="utf-8")
    (utils / "group_aggregate.py").write_text(
        "def group_aggregate(*args, **kwargs):\n    raise NotImplementedError\n",
        encoding="utf-8",
    )
    (loss_dir / "dev.py").write_text("TrainConfig = dict\n", encoding="utf-8")

    # Strip prose header; apply pure unified diff only.
    patch_text = PATCH.read_text(encoding="utf-8")
    marker = "--- a/src/art/loss.py"
    assert marker in patch_text
    pure_patch = tmp_path / "pure.patch"
    pure_patch.write_text(patch_text[patch_text.index(marker) :], encoding="utf-8")

    apply = subprocess.run(
        ["patch", "-p1", "--forward", "--batch", "-i", str(pure_patch)],
        cwd=art_tmp,
        capture_output=True,
        text=True,
        check=False,
    )
    assert apply.returncode == 0, apply.stderr or apply.stdout

    patched = (loss_dir / "loss.py").read_text(encoding="utf-8")
    assert "_phase6_policy_denominator" in patched
    assert "policy_denominator = _phase6_policy_denominator" in patched
    assert "entropy = (aligned_entropies * weights * assistant_mask).sum() / denominator" in patched
    # Stock denominator method must remain unfloored.
    assert "return mask.sum() + 1e-18" in patched

    env = os.environ.copy()
    env["PHASE6_LOSS_NORM_FLOOR"] = "1"
    env["PHASE6_LOSS_NORM_N"] = "512"
    probe = textwrap.dedent(
        f"""
        import torch
        from typing import Literal
        ns = {{
            "torch": torch,
            "os": __import__("os"),
            "Literal": Literal,
            "__name__": "art.loss",
        }}
        src = open({str(loss_dir / "loss.py")!r}, encoding="utf-8").read()
        start = src.index("def _phase6_loss_norm_floor_enabled")
        # Stop before any TYPE_CHECKING / class Loss trailing content.
        end = src.index("if TYPE_CHECKING", start)
        exec(compile(src[start:end], "loss_helpers.py", "exec"), ns)
        stock = torch.tensor(160.0) + 1e-18
        pol = ns["_phase6_policy_denominator"](stock, "mean")
        assert float(pol) >= 512.0
        import os as _os
        _os.environ["PHASE6_LOSS_NORM_FLOOR"] = "0"
        pol_off = ns["_phase6_policy_denominator"](stock, "mean")
        assert abs(float(pol_off) - float(stock)) < 1e-9
        print("PATCH_BEHAVIOR_OK", float(pol), float(pol_off))
        """
    )
    py = REPO / ".venv" / "bin" / "python"
    python = str(py) if py.exists() else sys.executable
    result = subprocess.run(
        [python, "-c", probe],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr or result.stdout
    assert "PATCH_BEHAVIOR_OK" in result.stdout


def test_f1_script_runs_under_plain_python3() -> None:
    result = subprocess.run(
        [sys.executable, str(F1_SCRIPT)],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr or result.stdout
    assert "policy" in result.stdout.lower() or "N_norm" in result.stdout
