"""Opt-in scoring report on the frozen baseline (Commit 7.6C-2).

Skipped unless ``FOUNDERLENS_REAL_CORPUS=1`` and the git-ignored records of
``live-20261124T045739024562Z-8665d379`` exist locally. Read-only. Run locally::

    $env:FOUNDERLENS_REAL_CORPUS = "1"
    python -m pytest tests/test_evaluation_scoring_report_real.py -q
"""

from __future__ import annotations

import json

import pytest

from founderlens.config import load_settings
from founderlens.evaluation import annotation as an
from founderlens.evaluation import scoring_report as sr
from tests.test_evaluation_partition_real import (
    RUN,
    _digests,
    guarded,  # noqa: F401  (fixture)
    pytestmark,  # noqa: F401  (the same opt-in condition)
)


def test_calibration_report_without_judge_records_claims_nothing(
    guarded: list[str],  # noqa: F811
    capsys: pytest.CaptureFixture[str],
) -> None:
    paths = an.annotation_paths(load_settings(), RUN)
    before = (_digests(paths), paths.ledger.read_bytes() if paths.ledger.exists() else None)
    outputs = []
    for _ in range(2):
        assert sr.main(["report", "--run", RUN, "--partition", "calibration"]) == 0
        outputs.append(capsys.readouterr().out)
    assert outputs[0] == outputs[1]
    report = json.loads(outputs[0])
    assert report["identity"]["allocation_manifest_id"] == "d3b06dedd4f0"
    part = report["partitions"]["calibration"]
    rows = part["dimensions"]
    # 164 planned jobs, plus the values the checker settles, are all planned units
    settled = sum(r["settled_without_judge"] for r in rows.values())
    missing = sum(sum(r["missing_units"]["judge_label"].values()) for r in rows.values())
    excluded = sum(len(u) for r in rows.values() for u in r["excluded_units"].values())
    assert missing + excluded + settled == sum(r["planned_units"] for r in rows.values())
    assert part["judge_run"] is None
    headline = part["comparisons"]["judge_versus_independent_reference"]
    assert (headline["status"], headline["dimensions"]) == ("unavailable", {})
    after = (_digests(paths), paths.ledger.read_bytes() if paths.ledger.exists() else None)
    assert after == before
    assert "questions.test.jsonl" not in guarded
