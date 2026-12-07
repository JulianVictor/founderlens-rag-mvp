"""Opt-in scoring-policy check on the frozen baseline (Commit 7.6C-1).

Skipped unless ``FOUNDERLENS_REAL_CORPUS=1`` and the git-ignored records of
``live-20261124T045739024562Z-8665d379`` exist locally. Read-only: no worksheet, ledger,
judge record or provider is created. Run locally::

    $env:FOUNDERLENS_REAL_CORPUS = "1"
    python -m pytest tests/test_evaluation_scoring_real.py -q
"""

from __future__ import annotations

from founderlens.config import load_settings
from founderlens.evaluation import annotation as an
from founderlens.evaluation import judge as jd
from founderlens.evaluation import partition as pt
from founderlens.evaluation import provenance as pv
from founderlens.evaluation import scoring as sc
from founderlens.evaluation.judgments import Dimension, Role
from tests.test_evaluation_partition_real import (
    RUN,
    _digests,
    guarded,  # noqa: F401  (fixture)
    pytestmark,  # noqa: F401  (the same opt-in condition)
)


def test_policy_gives_the_approved_populations_on_the_frozen_run(
    guarded: list[str],  # noqa: F811
) -> None:
    settings = load_settings()
    paths = an.annotation_paths(settings, RUN)
    before = (_digests(paths), paths.ledger.read_bytes() if paths.ledger.exists() else None)
    ctx = an.load_context(settings, RUN)
    allocation = pt.load_manifest(settings, ctx)
    provenance = pv.load_manifest(settings, ctx, allocation)
    ledger = an.load_ledger(paths.ledger)
    report = sc.account(ctx, ledger, allocation, provenance)
    rows = {role: part["dimensions"] for role, part in report["partitions"].items()}
    assert {
        (role, d): (rows[role][d]["eligible_units"], rows[role][d]["planned_units"])
        for role in rows
        for d in ("answer_completeness", "answer_relevance")
    } == {
        ("calibration", "answer_completeness"): (8, 11),
        ("calibration", "answer_relevance"): (7, 11),
        ("evaluation", "answer_completeness"): (10, 11),
        ("evaluation", "answer_relevance"): (9, 11),
    }

    def excluded(role: str, dimension: str) -> dict[str, list[str]]:
        units = rows[role][dimension]["excluded_units"]
        return {reason: [pv.question_of(u) for u in keys] for reason, keys in units.items()}

    assert excluded("calibration", "answer_completeness") == {
        "no_required_facts": ["dev-020", "dev-023", "dev-024"]
    }
    assert excluded("calibration", "answer_relevance") == {
        "system_abstained": ["dev-005", "dev-020", "dev-023"],
        "answered_unanswerable": ["dev-024"],
    }
    assert excluded("evaluation", "answer_completeness") == {"no_required_facts": ["dev-022"]}
    assert excluded("evaluation", "answer_relevance") == {
        "system_abstained": ["dev-006", "dev-022"]
    }
    # every pilot label is disclosed as assisted; none is an independent reference
    for e in ledger.active("judgment"):
        if (e.question_id, e.annotator_id) in {
            (r.question_id, r.annotator_id) for r in provenance.records
        }:
            assert provenance.classify(e.unit_key, e.annotator_id) is pv.Classification.ASSISTED
    # the three values settled with pilot reference facts are disclosed as assisted
    pilot_facts = {e.question_id for e in ledger.active("reference_fact")}
    if pilot_facts == {"dev-001", "dev-017"}:
        settled = report["partitions"]["calibration"]["deterministic_values"]
        assert {k: len(v) for k, v in settled.items()} == {"assisted_provenance": 3}
    # the frozen judge still plans every completeness and relevance unit
    for role in Role:
        plan = jd.plan_jobs(ctx, ledger, role, manifest=allocation)
        for d in (Dimension.ANSWER_COMPLETENESS, Dimension.ANSWER_RELEVANCE):
            assert sum(j.dimension is d for j in plan.jobs) == 11
    after = (_digests(paths), paths.ledger.read_bytes() if paths.ledger.exists() else None)
    assert after == before
    assert "questions.test.jsonl" not in guarded
