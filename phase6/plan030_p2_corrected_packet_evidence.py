"""Deterministically materialize CPU-readiness declarations without execution."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from phase6.plan030_p2_corrected_identity import collect_policy_identity
from phase6.plan030_p2_corrected_membership import canonical
from phase6.plan030_p2_corrected_receipt import build_execution_freeze, build_owner_receipt_template

DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[1] / "phase6/artifacts/plan030_p2_corrected_packet_evidence_r2"
)


def _payload(value: Any) -> bytes:
    return bytes(canonical(value))


def build() -> dict[str, bytes]:
    identity = collect_policy_identity()
    freeze = build_execution_freeze()
    template = build_owner_receipt_template()
    data = {
        "policy_identity.json": _payload(identity),
        "execution_freeze.json": _payload(freeze),
        "owner_receipt_template.json": _payload(template),
    }
    hashes = {
        "schema_version": 1,
        **{name: hashlib.sha256(value).hexdigest() for name, value in data.items()},
    }
    return {**data, "hashes.json": _payload(hashes)}


def write_or_verify(output: Path = DEFAULT_OUTPUT) -> dict[str, str]:
    expected = build()
    output.mkdir(parents=True, exist_ok=True)
    for name, payload in expected.items():
        path = output / name
        if path.exists() and path.read_bytes() != payload:
            raise RuntimeError(f"refusing evidence overwrite drift: {path}")
        if not path.exists():
            path.write_bytes(payload)
    observed = {path.name for path in output.iterdir()}
    if observed != set(expected):
        raise RuntimeError("packet evidence inventory drift")
    return {name: hashlib.sha256(payload).hexdigest() for name, payload in expected.items()}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(write_or_verify(args.output), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
