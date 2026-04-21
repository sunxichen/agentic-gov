"""Unit tests for `sandbox.runtime_flags.RuntimeFlags` (v1.5 scoped API)."""

from __future__ import annotations

import pytest

from agentic_gov.sandbox.runtime_flags import FlagScopeMismatch, RuntimeFlags


def test_defaults_are_empty():
    rf = RuntimeFlags()
    assert rf.has("identity_verified") is False
    assert rf.all() == {}


def test_global_flag_set_and_has():
    rf = RuntimeFlags()
    assert rf.set("loan_info_retrieved") is True
    assert rf.set("loan_info_retrieved") is False  # idempotent
    assert rf.has("loan_info_retrieved") is True
    assert rf.all() == {"loan_info_retrieved": True}


def test_scoped_flag_tracks_each_subject_independently():
    rf = RuntimeFlags()
    assert rf.set("identity_verified", ("A",)) is True
    assert rf.set("identity_verified", ("B",)) is True
    assert rf.set("identity_verified", ("A",)) is False  # dupe
    assert rf.has("identity_verified", ("A",)) is True
    assert rf.has("identity_verified", ("B",)) is True
    assert rf.has("identity_verified", ("C",)) is False


def test_scope_mismatch_raises_when_flag_switches_from_global_to_scoped():
    rf = RuntimeFlags()
    rf.set("f")
    with pytest.raises(FlagScopeMismatch):
        rf.set("f", ("A",))
    with pytest.raises(FlagScopeMismatch):
        rf.has("f", ("A",))


def test_scope_mismatch_raises_when_flag_switches_from_scoped_to_global():
    rf = RuntimeFlags()
    rf.set("f", ("A",))
    with pytest.raises(FlagScopeMismatch):
        rf.set("f")
    with pytest.raises(FlagScopeMismatch):
        rf.has("f")


def test_all_reports_scoped_subjects_as_lists():
    rf = RuntimeFlags()
    rf.set("identity_verified", ("B",))
    rf.set("identity_verified", ("A",))
    snap = rf.all()
    assert snap == {"identity_verified": [["A"], ["B"]]}


def test_scoped_flags_are_monotonic_within_episode():
    rf = RuntimeFlags()
    rf.set("identity_verified", ("A",))
    rf.set("identity_verified", ("B",))
    # v1.3 contract: flags only go forward. Neither subject is evicted.
    assert rf.has("identity_verified", ("A",))
    assert rf.has("identity_verified", ("B",))
