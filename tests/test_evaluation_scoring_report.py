"""Eligibility-aware agreement reports (Commit 7.6C-2), offline and synthetic.

The synthetic run is described in ``test_evaluation_scoring``. Judge runs come from the
frozen executor with a fake provider; ``mode="live"`` only names the files, because mock
runs are refused as evidence. Nothing here reaches a provider.
"""

from __future__ import annotations

import inspect
import json
import pathlib
from collections.abc import Callable
from typing import Any

import pytest

from founderlens.evaluation import agreement as ag
from founderlens.evaluation import annotation as an
from founderlens.evaluation import judge as jd
from founderlens.evaluation import partition as pt
from founderlens.evaluation import provenance as pv
from founderlens.evaluation import scoring as sc
from founderlens.evaluation import scoring_report as sr
from founderlens.evaluation.judgments import Dimension, Role
from founderlens.evaluation.provenance import Classification as C
from founderlens.generation import errors as gerr
from tests.heldout_guard import GUARD
from tests.test_evaluation_agreement import label
from tests.test_evaluation_annotation import (
    Q3,
    commit,
    ctx,  # noqa: F401  (fixture)
    inputs,  # noqa: F401  (fixture)
    manifest,
    offline,  # noqa: F401  (fixture)
    only,
    private_texts,
    sheet,
    span,
)
from tests.test_evaluation_judge import NOW, FakeJudge, default_results
from tests.test_evaluation_judging_input import CLEAN
from tests.test_evaluation_scoring import (
    VALUE1,
    answer_labels,
    claims_ledger,
    fact_ledger,
    provenance,
    record,
    relevance_ledger,
)

Policy = Callable[[dict[str, Any], int], list[dict[str, Any]]]
HEADLINE = "judge_versus_independent_reference"
DIAGNOSTIC = "judge_versus_assisted_reference"
ASSISTANCE = "assisted_versus_blind_reviewer"
HUMANS = "independent_human_versus_human"


def judge_run(
    ctx: an.AnnotationContext,  # noqa: F811
    ledger: an.Ledger,
    out: pathlib.Path,
    policy: Policy | None = None,
    role: Role = Role.CALIBRATION,
    mode: Any = "live",
    max_requests: int = 60,
    errors: dict[int, BaseException] | None = None,
) -> jd.RunOutputs:
    plan = jd.plan_jobs(ctx, ledger, role, manifest=manifest(ctx))
    provider = FakeJudge(policy, errors)
    return jd.run_judge(ctx, plan, lambda: provider, out, mode=mode, max_requests=max_requests,
                        git=CLEAN, manifest=manifest(ctx), ledger=ledger,
                        now=lambda: NOW)  # fmt: skip


def loaded(
    ctx: an.AnnotationContext,  # noqa: F811
    ledger: an.Ledger,
    outputs: jd.RunOutputs,
) -> sr.JudgeRun:
    return sr.load_judge_run(ctx, ledger, manifest(ctx), outputs.records_path)


def judge_says(**labels: str) -> Policy:
    """The default judge, with one evidence-free label per named dimension."""

    def policy(payload: dict[str, Any], call: int) -> list[dict[str, Any]]:
        results = default_results(payload)
        for r, unit in zip(results, payload["units"], strict=True):
            if unit["dimension"] in labels:
                r.update(label=labels[unit["dimension"]], evidence=[])
        return results

    return policy


def part_of(
    ctx: an.AnnotationContext,  # noqa: F811
    ledger: an.Ledger,
    prov: pv.ProvenanceManifest,
    *runs: sr.JudgeRun,
    role: Role = Role.CALIBRATION,
) -> dict[str, Any]:
    report = sr.build_report(ctx, ledger, manifest(ctx), prov, runs, [role])
    assert list(report["partitions"]) == [role.value]
    part: dict[str, Any] = report["partitions"][role.value]
    reconcile(part)
    return part


def reconcile(part: dict[str, Any]) -> None:
    for row in part["dimensions"].values():
        excluded = sum(map(len, row["excluded_units"].values()))
        unscored = sum(row["unscored_labeled_units"].values())
        missing = row["missing_units"]
        judged = row["judge_labeled_units"] - row["judge_labeled_excluded_units"]
        unjudged = row["settled_without_judge"] + sum(missing["judge_label"].values())
        assert row["planned_units"] == row["eligible_units"] + excluded
        assert row["eligible_units"] == judged + unjudged
        assert row["eligible_units"] == missing["human_label"] + unscored + row["scored_units"]
        assert row["valid_paired_units"] <= min(judged, row["independent_reference_units"])


# --- reference selection ----------------------------------------------------------------------


@pytest.mark.parametrize("assisted", ["directly_answers", "off_topic"])
@pytest.mark.parametrize("judge", ["directly_answers", "off_topic"])
def test_headline_uses_the_blind_reference_whatever_the_labels_say(
    ctx: an.AnnotationContext,  # noqa: F811
    tmp_path: pathlib.Path,
    assisted: str,
    judge: str,
) -> None:
    ledger = relevance_ledger(ctx, a1=assisted, b2="directly_answers")
    prov = provenance(
        ctx, record("dev-003", "ann-a1", C.ASSISTED), record("dev-003", "ann-b2", C.BLIND)
    )
    run = loaded(ctx, ledger, judge_run(ctx, ledger, tmp_path, judge_says(answer_relevance=judge)))
    part = part_of(ctx, ledger, prov, run)
    row = part["dimensions"]["answer_relevance"]
    assert (row["valid_paired_units"], row["scored_units"]) == (1, 1)
    headline = part["comparisons"][HEADLINE]
    assert (headline["use"], headline["status"]) == ("headline", "available")
    raw = headline["dimensions"]["answer_relevance"]["raw"]
    assert raw["agree"] == int(judge == "directly_answers")  # against the blind label only
    diagnostic = part["comparisons"][DIAGNOSTIC]
    assert diagnostic["use"] == "diagnostic_only"
    (population,) = diagnostic["populations"].values()
    assert population["dimensions"]["answer_relevance"]["raw"]["agree"] == int(judge == assisted)


def test_assisted_and_blind_disagreement_is_its_own_comparison(
    ctx: an.AnnotationContext,  # noqa: F811
) -> None:
    tables = []
    for blind, assisted in (("a1", "b2"), ("b2", "a1")):  # either pseudonym may sort first
        ledger = relevance_ledger(ctx, **{blind: "directly_answers", assisted: "off_topic"})
        prov = provenance(
            ctx,
            record("dev-003", f"ann-{blind}", C.BLIND),
            record("dev-003", f"ann-{assisted}", C.ASSISTED),
        )
        part = part_of(ctx, ledger, prov)
        assert part["comparisons"][HUMANS]["status"] == "unavailable"
        (population,) = part["comparisons"][ASSISTANCE]["populations"].values()
        relevance = population["dimensions"]["answer_relevance"]
        assert relevance["raw"] == {"pairs": 1, "agree": 0, "disagree": 1, "rate": 0.0}
        assert population["dimensions"]["answer_completeness"]["raw"]["agree"] == 1
        tables.append(relevance["confusion"])
    assert tables[0] == tables[1]  # the assisted label always comes first


def test_assisted_labels_never_stand_in_for_a_missing_reference(
    ctx: an.AnnotationContext,  # noqa: F811
    tmp_path: pathlib.Path,
) -> None:
    ledger = relevance_ledger(ctx, a1="directly_answers")
    prov = provenance(ctx, record("dev-003", "ann-a1", C.ASSISTED))
    run = loaded(ctx, ledger, judge_run(ctx, ledger, tmp_path))
    part = part_of(ctx, ledger, prov, run)
    headline = part["comparisons"][HEADLINE]
    assert (headline["status"], headline["eligible_pairs"]) == ("unavailable", 0)
    assert "no_independent_reference" in headline["unavailable_reasons"]
    assert headline["dimensions"] == {}
    for row in part["dimensions"].values():
        assert row["headline"]["status"] == "unavailable"
    assert part["comparisons"][DIAGNOSTIC]["status"] == "available"


def test_assisted_reviewers_who_differ_are_compared_one_by_one(
    ctx: an.AnnotationContext,  # noqa: F811
    tmp_path: pathlib.Path,
) -> None:
    ledger = relevance_ledger(ctx, a1="directly_answers", b2="off_topic")
    prov = provenance(ctx, *(record("dev-003", a, C.ASSISTED) for a in ("ann-a1", "ann-b2")))
    run = loaded(ctx, ledger, judge_run(ctx, ledger, tmp_path))
    part = part_of(ctx, ledger, prov, run)
    populations = part["comparisons"][DIAGNOSTIC]["populations"].values()
    # pooled, the disputed unit would vanish and only agreement would remain
    agreed = sorted(p["dimensions"]["answer_relevance"]["raw"]["agree"] for p in populations)
    assert agreed == [0, 1]
    assert part["other_human_pairs"] == {"assisted_versus_assisted": 2}


@pytest.mark.parametrize("second", ["directly_answers", "off_topic"])
def test_several_blind_reviewers_without_an_order_give_no_headline(
    ctx: an.AnnotationContext,  # noqa: F811
    tmp_path: pathlib.Path,
    second: str,
) -> None:
    assert sc.SCORING_POLICY["reference_selection"]["reviewer_order"] == []
    ledger = relevance_ledger(ctx, b2="directly_answers", c3=second)
    prov = provenance(ctx, *(record("dev-003", a, C.BLIND) for a in ("ann-b2", "ann-c3")))
    run = loaded(ctx, ledger, judge_run(ctx, ledger, tmp_path))
    part = part_of(ctx, ledger, prov, run)
    row = part["dimensions"]["answer_relevance"]
    assert row["headline"]["status"] == "unavailable"
    assert row["unscored_labeled_units"] == {"reviewer_selection_required": 1}
    assert part["comparisons"][HEADLINE]["status"] == "unavailable"
    humans = part["comparisons"][HUMANS]  # still independent human-human agreement
    (population,) = humans["populations"].values()
    agreed = population["dimensions"]["answer_relevance"]["raw"]["agree"]
    assert agreed == int(second == "directly_answers")


# --- eligibility and warnings -----------------------------------------------------------------


def test_not_assessable_exclusions_are_disclosed_with_their_warning(
    ctx: an.AnnotationContext,  # noqa: F811
    tmp_path: pathlib.Path,
) -> None:
    role, ledger = Role.EVALUATION, an.Ledger()
    values = {"dev-002": "assessable", "dev-004": "not_assessable", "dev-006": "not_assessable"}
    for qid, value in values.items():
        relevance = "directly_answers" if value == "assessable" else value
        completeness = "complete" if value == "assessable" else value
        ws = sheet(ctx, qid, "ann-b2", role)
        entries = [
            label(ws, "answer_completeness", completeness),
            label(ws, "answer_relevance", relevance),
        ]
        ledger = commit(ctx, ledger, only(ws, *entries))
    prov = provenance(ctx, *(record(q, "ann-b2", C.BLIND) for q in values))
    run = loaded(ctx, ledger, judge_run(ctx, ledger, tmp_path, role=role))
    part = part_of(ctx, ledger, prov, run, role=role)
    row = part["dimensions"]["answer_relevance"]
    assert {k: len(v) for k, v in row["excluded_units"].items()} == {
        "answered_unanswerable": 1,
        "system_abstained": 2,
    }
    assert (row["planned_units"], row["eligible_units"], row["valid_paired_units"]) == (4, 1, 1)
    assert (row["judge_labeled_units"], row["judge_labeled_excluded_units"]) == (4, 3)
    headline = part["comparisons"][HEADLINE]
    after = headline["dimensions"]["answer_relevance"]
    assert (after["scheduled_units"], after["primary_share"]) == (1, 1.0)
    assert "low_primary_share" not in after["warnings"]
    disclosed = headline["policy_exclusions"]["answer_relevance"]
    assert disclosed["excluded_pairs"] == {"answered_unanswerable": 1, "system_abstained": 1}
    assert disclosed["before_exclusions"]["paired_units"] == 3
    assert "low_primary_share" in disclosed["before_exclusions"]["warnings"]
    # dev-004 has no required facts; dev-006 has, so its not_assessable label stays in
    completeness_pairs = headline["dimensions"]["answer_completeness"]
    assert headline["policy_exclusions"]["answer_completeness"]["excluded_pairs"] == {
        "no_required_facts": 1
    }
    assert (completeness_pairs["paired_units"], completeness_pairs["primary_pairs"]) == (2, 1)
    assert "low_primary_share" in completeness_pairs["warnings"]
    report = sr.build_report(ctx, ledger, manifest(ctx), prov, [run], [role])
    name = f"human_judge:{jd.judge_config_id()}:evaluation/answer_relevance"
    assert name in report["unfiltered_agreement"]["low_primary_share"]


def test_a_comparison_of_excluded_units_only_is_unavailable(
    ctx: an.AnnotationContext,  # noqa: F811
) -> None:
    role, ledger = Role.EVALUATION, an.Ledger()
    for annotator in ("ann-b2", "ann-c3"):
        ledger = answer_labels(ctx, ledger, "dev-004", annotator, role)
    prov = provenance(ctx, *(record("dev-004", a, C.BLIND) for a in ("ann-b2", "ann-c3")))
    humans = part_of(ctx, ledger, prov, role=role)["comparisons"][HUMANS]
    assert humans["status"] == "unavailable"
    assert humans["reason"] == "no_eligible_units_with_two_blind_labels"
    (population,) = humans["populations"].values()  # still disclosed
    assert population["dimensions"] == {}
    assert set(population["policy_exclusions"]) == {"answer_completeness", "answer_relevance"}


def test_headline_exclusions_count_blind_references_only(
    ctx: an.AnnotationContext,  # noqa: F811
    tmp_path: pathlib.Path,
) -> None:
    role, ledger = Role.EVALUATION, an.Ledger()
    for annotator in ("ann-a1", "ann-b2"):
        ledger = answer_labels(ctx, ledger, "dev-004", annotator, role)
    prov = provenance(
        ctx, record("dev-004", "ann-a1", C.ASSISTED), record("dev-004", "ann-b2", C.BLIND)
    )
    run = loaded(ctx, ledger, judge_run(ctx, ledger, tmp_path, role=role))
    comparisons = part_of(ctx, ledger, prov, run, role=role)["comparisons"]
    (diagnostic,) = comparisons[DIAGNOSTIC]["populations"].values()
    for population in (comparisons[HEADLINE], diagnostic):
        excluded = population["policy_exclusions"]["answer_relevance"]
        assert excluded["excluded_pairs"] == {"answered_unanswerable": 1}
        assert excluded["before_exclusions"]["paired_units"] == 1


def test_human_labels_do_not_change_eligibility_or_pairing(
    ctx: an.AnnotationContext,  # noqa: F811
    tmp_path: pathlib.Path,
) -> None:
    prov = provenance(ctx, record("dev-003", "ann-b2", C.BLIND))
    for value, scored, status in (("not_assessable", 0, "undefined"), ("off_topic", 1, None)):
        ws = sheet(ctx, annotator="ann-b2")
        ledger = commit(ctx, an.Ledger(), only(ws, label(ws, "answer_relevance", value)))
        run = loaded(ctx, ledger, judge_run(ctx, ledger, tmp_path / value))
        part = part_of(ctx, ledger, prov, run)
        row = part["dimensions"]["answer_relevance"]
        assert (row["eligible_units"], row["valid_paired_units"]) == (1, 1)
        assert row["scored_units"] == scored
        if status is not None:
            assert row["headline"]["status"] == status
            warnings = part["comparisons"][HEADLINE]["dimensions"]["answer_relevance"]["warnings"]
            assert "low_primary_share" in warnings


def synthetic_pairs(questions: int) -> list[ag.Pair]:
    cases = [("supported", "supported"), ("unsupported", "unsupported"),
             ("supported", "unsupported")]  # fmt: skip
    pairs = []
    for q in range(questions):
        for n in range(2):
            qid = f"dev-{q + 1:03d}"
            key = f"judgment:{qid}/claim:{n + 1}#claim_faithfulness"
            reference, compared = cases[(q + n) % 3]
            pairs.append(
                ag.Pair(qid, key, Dimension.CLAIM_FAITHFULNESS, reference, compared, "category",
                        "calibration")
            )  # fmt: skip
    return pairs


@pytest.mark.parametrize(
    ("questions", "status", "interval"),
    [(9, "descriptive_only", False), (12, "estimated", True)],
)
def test_intervals_follow_the_frozen_requirements(
    questions: int, status: str, interval: bool
) -> None:
    pairs = synthetic_pairs(questions)
    out = sr._compare(pairs, {}, {"claim_faithfulness": len(pairs)}, {})
    row = out["dimensions"]["claim_faithfulness"]
    assert row["status"] == status
    assert (row["bootstrap_kappa"]["interval"] is not None) is interval
    frozen = ag.analyze_dimension(pairs, Dimension.CLAIM_FAITHFULNESS, len(pairs))
    assert {k: v for k, v in row.items() if k != "status"} == frozen  # nothing recomputed


# --- missing and failed judge output ----------------------------------------------------------


def test_an_empty_ledger_and_no_judge_give_counts_only(
    ctx: an.AnnotationContext,  # noqa: F811
) -> None:
    report = sr.build_report(ctx, an.Ledger(), manifest(ctx), provenance(ctx))
    assert report["identity"]["judge_records"] == {"calibration": None, "evaluation": None}
    for part in report["partitions"].values():
        reconcile(part)
        assert {c["status"] for c in part["comparisons"].values()} == {"unavailable"}
        assert part["judge_run"] is None
        for row in part["dimensions"].values():
            assert row["missing_units"]["human_label"] == row["eligible_units"]
            assert set(row["missing_units"]["judge_label"]) <= {"no_judge_run"}
    assert "cohen_kappa" not in json.dumps(report["partitions"])  # no statistic was produced


def test_a_blind_reference_without_a_judge_is_unavailable(
    ctx: an.AnnotationContext,  # noqa: F811
) -> None:
    ledger = relevance_ledger(ctx, b2="directly_answers")
    part = part_of(ctx, ledger, provenance(ctx, record("dev-003", "ann-b2", C.BLIND)))
    row = part["dimensions"]["answer_relevance"]
    assert row["headline"] == {"status": "unavailable", "reason": "no_judge_run"}
    assert (row["scored_units"], row["valid_paired_units"]) == (1, 0)


def test_failed_and_unrun_judge_outcomes_are_missing_never_labels(
    ctx: an.AnnotationContext,  # noqa: F811
    tmp_path: pathlib.Path,
) -> None:
    ledger = claims_ledger(ctx, "ann-b2")
    ledger = answer_labels(ctx, ledger, "dev-003", "ann-b2", Role.CALIBRATION)
    prov = provenance(ctx, record("dev-003", "ann-b2", C.BLIND))

    def invalid(payload: dict[str, Any], call: int) -> list[dict[str, Any]]:
        results = default_results(payload)
        if any(u["dimension"] == "claim_faithfulness" for u in payload["units"]):
            results[0]["label"] = "no_such_label"
        return results

    run = loaded(ctx, ledger, judge_run(ctx, ledger, tmp_path / "invalid", invalid))
    part = part_of(ctx, ledger, prov, run)
    row = part["dimensions"]["claim_faithfulness"]
    assert (row["judge_labeled_units"], row["valid_paired_units"]) == (0, 0)
    assert row["headline"]["reason"] == "no_judge_label_on_reference_units"
    ((state, count),) = row["missing_units"]["judge_label"].items()
    assert state.startswith("failed:")
    assert count == row["eligible_units"]
    assert part["dimensions"]["answer_relevance"]["valid_paired_units"] == 1

    stopped = loaded(ctx, ledger, judge_run(ctx, ledger, tmp_path / "budget", max_requests=1))
    part = part_of(ctx, ledger, prov, stopped)
    assert part["judge_run"]["completion_state"] == "incomplete"
    missing = [row["missing_units"]["judge_label"] for row in part["dimensions"].values()]
    assert any("not_run_budget:budget_exhausted" in m for m in missing)

    errors: dict[int, BaseException] = {n: gerr.StructuredOutputError("x") for n in (1, 2)}
    failed = loaded(ctx, ledger, judge_run(ctx, ledger, tmp_path / "error", errors=errors))
    assert part_of(ctx, ledger, prov, failed)["judge_run"]["outcomes"]["failed"] == 1


def test_mock_altered_or_misplaced_judge_runs_are_refused(
    ctx: an.AnnotationContext,  # noqa: F811
    tmp_path: pathlib.Path,
) -> None:
    ledger = claims_ledger(ctx, "ann-b2")
    prov = provenance(ctx, record("dev-003", "ann-b2", C.BLIND))
    mock = judge_run(ctx, ledger, tmp_path / "mock", mode="mock")
    with pytest.raises(sc.ScoringError, match="live judge run"):
        loaded(ctx, ledger, mock)
    renamed = tmp_path / "renamed"
    renamed.mkdir()
    for path in (mock.records_path, mock.summary_path):
        target = renamed / path.name.replace("judge-mock", "judge-live")
        target.write_bytes(path.read_bytes())
    with pytest.raises(sc.ScoringError, match="does not match its records"):
        sr.load_judge_run(ctx, ledger, manifest(ctx), next(renamed.glob("*.records.jsonl")))
    live = judge_run(ctx, ledger, tmp_path / "live")
    run = loaded(ctx, ledger, live)
    with pytest.raises(sc.ScoringError, match="not reported"):
        sr.build_report(ctx, ledger, manifest(ctx), prov, [run], [Role.EVALUATION])
    with pytest.raises(sc.ScoringError, match="at most one"):
        sr.build_report(ctx, ledger, manifest(ctx), prov, [run, run])
    summary = json.loads(live.summary_path.read_text(encoding="utf-8"))
    live.summary_path.write_text(json.dumps({**summary, "attempts": 0}), encoding="utf-8")
    with pytest.raises(sc.ScoringError, match="does not follow"):
        loaded(ctx, ledger, live)
    for broken in ("[]", json.dumps({**summary, "partition": "other"})):
        live.summary_path.write_text(broken, encoding="utf-8")
        with pytest.raises(sc.ScoringError, match="malformed"):
            loaded(ctx, ledger, live)
    live.summary_path.write_text(json.dumps(summary), encoding="utf-8")
    first, rest = live.records_path.read_text(encoding="utf-8").split("\n", 1)
    edited = json.dumps({**json.loads(first), "outcome": "failed"})
    live.records_path.write_text(f"{edited}\n{rest}", encoding="utf-8")
    with pytest.raises(an.AnnotationError, match="broken seal"):
        loaded(ctx, ledger, live)
    with pytest.raises(sc.ScoringError, match="does not exist"):
        sr.load_judge_run(ctx, ledger, manifest(ctx), tmp_path / live.records_path.name)


# --- deterministic values ---------------------------------------------------------------------


def test_values_settled_by_assisted_facts_are_not_ground_truth(
    ctx: an.AnnotationContext,  # noqa: F811
    tmp_path: pathlib.Path,
) -> None:
    ledger = fact_ledger(ctx, an.Ledger(), "ann-a1")
    prov = provenance(
        ctx, record("dev-003", "ann-a1", C.ASSISTED), record("dev-003", "ann-b2", C.BLIND)
    )
    # a blind label on the value is a usable human reference, but the value has no judge job
    ws = sheet(ctx, annotator="ann-b2")
    judged = label(ws, "numerical_correctness", "correct", claim_position=1)
    judged.update(
        reference_basis="source_evidence", evidence=[span(Q3, "$35.1 billion", "reference_source")]
    )
    supplemented = commit(ctx, ledger, only(ws, judged))
    run = loaded(ctx, supplemented, judge_run(ctx, supplemented, tmp_path))
    part = part_of(ctx, supplemented, prov, run)
    assert part["deterministic_values"] == {
        "independent": [],
        "not_independent": {"assisted_provenance": [VALUE1]},
    }
    row = part["dimensions"]["numerical_correctness"]
    assert (row["settled_without_judge"], row["scored_units"]) == (1, 1)
    assert row["valid_paired_units"] == 0  # a checker result is never used as a judge label
    independent = part_of(ctx, fact_ledger(ctx, ledger, "ann-b2"), prov)
    assert independent["deterministic_values"] == {"independent": [VALUE1], "not_independent": {}}


# --- identity ---------------------------------------------------------------------------------


def test_identity_is_repeatable_and_covers_every_input(
    ctx: an.AnnotationContext,  # noqa: F811
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ledger = relevance_ledger(ctx, b2="directly_answers")
    allocation = manifest(ctx)
    prov = provenance(ctx, record("dev-003", "ann-b2", C.BLIND))
    off_topic = judge_says(answer_relevance="off_topic")
    run = loaded(ctx, ledger, judge_run(ctx, ledger, tmp_path / "a"))
    other = loaded(ctx, ledger, judge_run(ctx, ledger, tmp_path / "b", off_topic))
    base = sr.build_report(ctx, ledger, allocation, prov, [run])
    again = sr.build_report(ctx, ledger, allocation, prov, [run], reversed(tuple(Role)))
    assert json.dumps(base) == json.dumps(again)
    assert base["report_id"] == an.digest(base["identity"])[:12]
    shuffled = dict(reversed(list(base["identity"].items())))
    assert an.digest(shuffled)[:12] == base["report_id"]  # canonical
    assisted = provenance(ctx, record("dev-003", "ann-b2", C.ASSISTED))
    relabeled = relevance_ledger(ctx, b2="off_topic")
    changed = {
        "judge": sr.build_report(ctx, ledger, allocation, prov, [other]),
        "no judge": sr.build_report(ctx, ledger, allocation, prov),
        "partition": sr.build_report(ctx, ledger, allocation, prov, [run], [Role.CALIBRATION]),
        "provenance": sr.build_report(ctx, ledger, allocation, assisted, [run]),
        "ledger": sr.build_report(ctx, relabeled, allocation, prov, [run]),
    }
    monkeypatch.setitem(sc.SCORING_POLICY["reference_selection"], "reviewer_order", ["ann-b2"])
    changed["policy"] = sr.build_report(ctx, ledger, allocation, prov, [run])
    assert len({base["report_id"], *(r["report_id"] for r in changed.values())}) == 7


def test_reports_use_the_frozen_identities_and_leave_the_plan_alone(
    ctx: an.AnnotationContext,  # noqa: F811
) -> None:
    ledger = relevance_ledger(ctx, b2="directly_answers")
    allocation = manifest(ctx)
    plans = [jd.plan_jobs(ctx, ledger, r, manifest=allocation) for r in Role]
    entries = ledger.entries
    report = sr.build_report(ctx, ledger, allocation, provenance(ctx))
    assert report["identity"]["frozen"] == {
        "judge_config_id": "0a8a9b3b27c7",
        "prompt_template_id": "25a2bd69a03b",
        "response_schema_id": "416445ab90ab",
        "rubric_id": "e8b840e4f4af",
        "extractor_id": "c6956d52681f",
        "checker_id": "c4160f8c38ec",
        "agreement_config_id": "6f37129cddc2",
    }
    assert report["identity"]["scoring_policy_id"] == "3829a2d6cd10"
    assert [jd.plan_jobs(ctx, ledger, r, manifest=allocation) for r in Role] == plans
    assert ledger.entries == entries
    for module in (ag, jd, an, pt, pv, sc):  # the dependency is one-way
        assert "import scoring_report" not in inspect.getsource(module)


def test_the_unfiltered_report_stays_separate_and_unchanged(
    ctx: an.AnnotationContext,  # noqa: F811
    tmp_path: pathlib.Path,
) -> None:
    ledger = relevance_ledger(ctx, a1="off_topic", b2="off_topic")
    prov = provenance(ctx, *(record("dev-003", a, C.ASSISTED) for a in ("ann-a1", "ann-b2")))
    run = loaded(ctx, ledger, judge_run(ctx, ledger, tmp_path))
    unfiltered, _ = ag.build_report(ctx, ledger, jd.judge_outputs(run.records))
    report = sr.build_report(ctx, ledger, manifest(ctx), prov, [run])
    assert report["unfiltered_agreement"]["report_id"] == unfiltered["report_id"]
    assert unfiltered["human_judge_paired_units"] == 2  # it still pairs the assisted labels
    assert report["partitions"]["calibration"]["comparisons"][HEADLINE]["eligible_pairs"] == 0


# --- inspection, privacy and CLI --------------------------------------------------------------


def test_inspection_views(ctx: an.AnnotationContext) -> None:  # noqa: F811
    ledger = relevance_ledger(ctx, a1="off_topic", b2="directly_answers", c3="off_topic")
    prov = provenance(
        ctx, record("dev-003", "ann-a1", C.ASSISTED), record("dev-003", "ann-b2", C.BLIND)
    )
    allocation = manifest(ctx)
    report = sr.build_report(ctx, ledger, allocation, prov)
    short = sr.status(report)
    assert short["report_id"] == report["report_id"]
    relevance = short["partitions"]["evaluation"]["dimensions"]["answer_relevance"]
    assert relevance["excluded_units"] == {"answered_unanswerable": 1, "system_abstained": 2}
    coverage = sr.provenance_coverage(ctx, ledger, allocation, prov, [Role.CALIBRATION])
    (part,) = coverage["partitions"].values()
    assert part["entries_by_classification"] == {
        "judgment": {"assisted": 2, "blind": 2, "unknown": 2}
    }
    assert (part["entries"], part["entries_without_record"]) == (6, 2)
    assert (part["units_with_blind_label"], part["units_with_several_blind_labels"]) == (2, 0)
    assert (part["scored_units"], coverage["reviewer_order_fixed"]) == (2, False)


def test_outputs_are_public_and_nothing_is_written_or_held_out(
    ctx: an.AnnotationContext,  # noqa: F811
    tmp_path: pathlib.Path,
) -> None:
    violations = list(GUARD.violations)
    ledger = relevance_ledger(ctx, a1="off_topic", b2="directly_answers")
    prov = provenance(
        ctx, record("dev-003", "ann-a1", C.ASSISTED), record("dev-003", "ann-b2", C.BLIND)
    )
    outputs = judge_run(ctx, ledger, tmp_path)

    def files() -> dict[str, bytes]:
        return {str(p): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    before = files()
    run = loaded(ctx, ledger, outputs)
    report = sr.build_report(ctx, ledger, manifest(ctx), prov, [run])
    coverage = sr.provenance_coverage(ctx, ledger, manifest(ctx), prov)
    blob = json.dumps([report, sr.status(report), coverage])
    for private in ("ann-a1", "ann-b2", "private judge rationale", *private_texts(ctx)):
        assert private not in blob
    assert files() == before
    assert violations == GUARD.violations


@pytest.mark.parametrize("command", ["report", "status", "provenance"])
def test_cli_prints_json_and_refuses_other_files(
    ctx: an.AnnotationContext,  # noqa: F811
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: str,
) -> None:
    ledger = relevance_ledger(ctx, b2="directly_answers")
    allocation = manifest(ctx)
    prov = provenance(ctx, record("dev-003", "ann-b2", C.BLIND))
    outputs = judge_run(ctx, ledger, tmp_path)
    monkeypatch.setattr(an, "load_context", lambda settings, run: ctx)
    monkeypatch.setattr(an, "load_ledger", lambda path: ledger)
    monkeypatch.setattr(pt, "load_manifest", lambda settings, c: allocation)
    monkeypatch.setattr(pv, "load_manifest", lambda settings, c, a: prov)
    argv = [command, "--run", "live-20260101T000000000000Z-00000000", "--partition", "calibration"]
    if command == "provenance":
        assert sr.main(argv) == 0
        assert list(json.loads(capsys.readouterr().out)["partitions"]) == ["calibration"]
        return
    assert sr.main([*argv, "--records", str(outputs.records_path)]) == 0
    (part,) = json.loads(capsys.readouterr().out)["partitions"].values()
    assert part["judge_run"]["judge_run_id"] == outputs.judge_run_id
    # refused by its name, before anything is opened
    assert sr.main([*argv, "--records", "evaluation/questions.test.jsonl"]) == 1
    assert "only the records file of a live judge run" in capsys.readouterr().err


def test_cli_refuses_a_run_that_is_not_a_live_development_run(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert sr.main(["status", "--run", "test-run"]) == 1
    assert "Scoring status FAILED" in capsys.readouterr().err
