"""Scaffold smoke test: keeps pytest exit code green until real tests land."""

from agentic_gov import __version__


def test_version_is_set() -> None:
    assert __version__ == "0.1.0"
