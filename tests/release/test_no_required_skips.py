"""Meta-tests: HC-63 / HC-66 — required tests must be active and complete.

These run at collection time (T-HC-63a) and via subprocess
``pytest --collect-only`` (T-HC-63b) so we do not silently lose required
coverage to ``skip`` / ``xfail`` markers or missing test functions.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

from tests.release._required_test_manifest import REQUIRED_TESTS

REPO_ROOT = Path(__file__).resolve().parents[2]
TARGET_DIRS = ("tests/release", "tests/u16")


def test_required_tests_are_not_skipped_or_xfailed(pytestconfig: pytest.Config) -> None:
    """T-HC-63a: collection-level meta gate — no skip/xfail markers on required tests."""

    forbidden_markers = {"skip", "skipif", "xfail"}
    forbidden_hits: list[str] = []

    collector_args = [str(REPO_ROOT / d) for d in TARGET_DIRS]
    plugin_collected: list[pytest.Item] = []

    class _Collector:
        def pytest_collection_modifyitems(self, items: list[pytest.Item]) -> None:
            plugin_collected.extend(items)

    rc = pytest.main(
        ["--collect-only", "-q", "--no-header", *collector_args],
        plugins=[_Collector()],
    )
    # ExitCode 0 = ok, 5 = no tests collected.
    # ExitCode 2 = collection error — this is a hard fail, not acceptable.
    if rc == 2:
        pytest.fail(
            "pytest collection sub-invocation failed with exit code 2 "
            "(collection error). This indicates import/syntax errors in "
            "test modules that must be fixed before the meta-test can pass."
        )
    if rc not in (0, 5):
        pytest.fail(f"pytest collection sub-invocation failed with exit code {rc}")

    required_test_names = set(REQUIRED_TESTS.values())
    for item in plugin_collected:
        # Only enforce on canonical required tests (avoid blocking helper tests
        # that intentionally use markers).
        if item.name not in required_test_names:
            # Sub-parameter ids: strip param suffix
            base_name = re.sub(r"\[.*\]$", "", item.name)
            if base_name not in required_test_names:
                continue
        markers = {m.name for m in item.iter_markers()}
        offending = markers & forbidden_markers
        if offending:
            forbidden_hits.append(f"{item.nodeid} -> {sorted(offending)}")

    if forbidden_hits:
        raise AssertionError(
            "Required tests must not be skipped/xfailed. Offenders:\n  "
            + "\n  ".join(forbidden_hits)
        )


def test_canonical_required_test_manifest_contains_every_t_hc_name() -> None:
    """T-HC-63b: subprocess ``--collect-only`` must list every canonical T-HC test.

    Non-zero return code from collection is a hard failure (collection error
    or no tests collected), not a soft pass.
    """

    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "--collect-only",
        "-q",
        "--no-header",
        *(str(REPO_ROOT / d) for d in TARGET_DIRS),
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=180,
    )
    # Return code must be 0 for successful collection.
    # rc=1 = some collection issues; rc=2 = collection error; rc=5 = no tests collected.
    # All non-zero codes indicate a problem that must be caught.
    if proc.returncode != 0:
        raise AssertionError(
            f"pytest --collect-only returned non-zero exit code {proc.returncode}. "
            f"This indicates collection problems. "
            f"stdout=\n{proc.stdout}\nstderr=\n{proc.stderr}"
        )

    stdout = proc.stdout
    # nodeids look like ``tests/release/test_x.py::test_name`` or with params.
    collected_names: set[str] = set()
    for line in stdout.splitlines():
        line = line.strip()
        if "::" not in line:
            continue
        node = line.split(" ")[0]
        if "::" not in node:
            continue
        last = node.split("::")[-1]
        last = re.sub(r"\[.*\]$", "", last)
        collected_names.add(last)

    if not collected_names:
        raise AssertionError(
            "Subprocess pytest --collect-only produced no test nodeids. "
            f"stdout=\n{stdout}\nstderr=\n{proc.stderr}"
        )

    missing: list[str] = []
    for hc_id, test_name in REQUIRED_TESTS.items():
        if test_name not in collected_names:
            missing.append(f"{hc_id}: {test_name}")

    if missing:
        raise AssertionError(
            "Canonical required-test manifest items are not collected by "
            "`pytest tests/release tests/u16 --collect-only`:\n  "
            + "\n  ".join(missing)
        )
