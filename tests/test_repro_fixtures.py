"""The laptop references used by .github/workflows/repro.yml must match the spec and tool version in this repo.

The fingerprint covers the spec's exact text and the tool version. In October 2026 comments were added to
example_spec.yaml without updating the references, and the weekly cross-machine check failed for two months even
though every verdict and value still matched. This test fails in the same commit instead.
"""

import hashlib
import json
from pathlib import Path

import pytest

from handoff import __version__
from handoff.spec import load_spec

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", ["repro_demo", "repro_hour"])
def test_reference_matches_current_spec_and_version(name):
    ref = json.loads((ROOT / "tests" / "fixtures" / f"{name}.json").read_text(encoding="utf-8"))
    h = hashlib.sha256()
    h.update(load_spec(ROOT / ref["spec"]).sha256.encode())
    h.update(__version__.encode())
    h.update(b"not_run:\n")
    for clip in sorted(ref["verdicts"]):
        failed = ",".join(sorted(k for k, v in ref["checks"][clip].items() if v["passed"] is False))
        h.update(f"{clip}|{ref['verdicts'][clip]}|{failed}\n".encode())
    assert h.hexdigest() == ref["fingerprint"], "spec text or tool version changed: re-record tests/fixtures/repro_*.json"
