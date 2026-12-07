"""Scoring policy and annotation provenance (Commit 7.6C-1), offline and synthetic.

Synthetic run: dev-001 is a model-output failure; dev-002 and dev-003 are answerable and
answered; dev-004 is unanswerable but answered; dev-005 is an unanswerable local
abstention; dev-006 is answerable but abstained. dev-003 is calibration, the rest
evaluation.
"""

from __future__ import annotations

import dataclasses
import inspect
import json
import pathlib
from typing import Any

import pytest

from founderlens.config import load_settings
from founderlens.evaluation import agreement as ag
from founderlens.evaluation import annotation as an
from founderlens.evaluation import judge as jd
from founderlens.evaluation import partition as pt
from founderlens.evaluation import provenance as pv
from founderlens.evaluation import scoring as sc
from founderlens.evaluation.benchmark import load_dev_split
from founderlens.evaluation.judgments import Dimension, Role
from founderlens.evaluation.provenance import Classification as C
from tests.test_evaluation_agreement import judge_output, label
from tests.test_evaluation_annotation import (
    Q3,
    association,
    commit,
    ctx,  # noqa: F401  (fixture)
    fact_entry,
    inputs,  # noqa: F401  (fixture)
    manifest,
    offline,  # noqa: F401  (fixture)
    only,
    private_texts,
    sheet,
    span,
    supported,
)

RUN = "live-20261124T045739024562Z-8665d379"
COMPLETENESS, RELEVANCE = Dimension.ANSWER_COMPLETENESS, Dimension.ANSWER_RELEVANCE
CLAIM1 = "judgment:dev-003/claim:1#claim_faithfulness"
CLAIM2 = "judgment:dev-003/claim:2#claim_faithfulness"
ANSWER = "judgment:dev-003/answer#answer_relevance"
VALUE1 = "judgment:dev-003/claim:1/value:1/aspect:value#numerical_correctness"
JUDGE = "abcdef123456"
PILOT = ("dev-001", "dev-017", "dev-019", "dev-023")


def record(qid: str, annotator: str, classification: C) -> pv.ProvenanceRecord:
    return pv.ProvenanceRecord(
        question_id=qid,
        annotator_id=annotator,
        classification=classification,
        basis="reviewer_statement",
    )


def override(unit: str, annotator: str, reason: pv.OverrideReason) -> pv.ProvenanceOverride:
    return pv.ProvenanceOverride(
        unit_key=unit,
        annotator_id=annotator,
        classification=pv._REASON_CLASS[reason],
        basis="reviewer_statement",
        reason=reason,
    )


def provenance(
    ctx: an.AnnotationContext,  # noqa: F811
    *records: pv.ProvenanceRecord,
    overrides: tuple[pv.ProvenanceOverride, ...] = (),
) -> pv.ProvenanceManifest:
    allocation = manifest(ctx)
    return pv.verify_manifest(ctx, allocation, pv.build_manifest(allocation, records, overrides))


def answer_labels(
    ctx: an.AnnotationContext,  # noqa: F811
    ledger: an.Ledger,
    qid: str,
    annotator: str,
    role: Role,
    completeness: str = "complete",
    relevance: str = "directly_answers",
) -> an.Ledger:
    ws = sheet(ctx, qid, annotator, role)
    return commit(
        ctx,
        ledger,
        only(
            ws,
            label(ws, "answer_completeness", completeness),
            label(ws, "answer_relevance", relevance),
        ),
    )


def claims_ledger(ctx: an.AnnotationContext, *annotators: str) -> an.Ledger:  # noqa: F811
    ledger = an.Ledger()
    for annotator in annotators:
        ws = sheet(ctx, annotator=annotator)
        ledger = commit(ctx, ledger, only(ws, supported(ws), supported(ws, 2, "E03")))
    return ledger


# --- eligibility ------------------------------------------------------------------------------


def test_completeness_needs_required_facts_not_an_attempt(
    ctx: an.AnnotationContext,  # noqa: F811
) -> None:
    reasons = {
        q.question_id: sc.exclusion_reason(q, COMPLETENESS) for q in ctx.run.questions if q.eligible
    }
    assert reasons == {
        "dev-002": None,
        "dev-003": None,
        "dev-004": sc.ExclusionReason.NO_REQUIRED_FACTS,
        "dev-005": sc.ExclusionReason.NO_REQUIRED_FACTS,
        "dev-006": None,  # abstained on an answerable question: still has required facts
    }


def test_relevance_needs_an_answerable_question_and_an_attempt(
    ctx: an.AnnotationContext,  # noqa: F811
) -> None:
    reasons = {
        q.question_id: sc.exclusion_reason(q, RELEVANCE) for q in ctx.run.questions if q.eligible
    }
    assert reasons == {
        "dev-002": None,
        "dev-003": None,
        "dev-004": sc.ExclusionReason.ANSWERED_UNANSWERABLE,
        "dev-005": sc.ExclusionReason.SYSTEM_ABSTAINED,
        "dev-006": sc.ExclusionReason.SYSTEM_ABSTAINED,
    }
    partial = dataclasses.replace(ctx.question("dev-003"), status="partially_answered")
    assert sc.exclusion_reason(partial, RELEVANCE) is None


@pytest.mark.parametrize("status", sc.ATTEMPTED_STATUSES)
def test_answered_unanswerable_question_keeps_its_other_units(
    ctx: an.AnnotationContext,  # noqa: F811
    status: str,
) -> None:
    q = dataclasses.replace(ctx.question("dev-004"), status=status)
    assert not q.answerable
    excluded = {d for d in Dimension if sc.exclusion_reason(q, d) is not None}
    assert excluded == {COMPLETENESS, RELEVANCE}


def test_uncovered_inputs_are_refused(ctx: an.AnnotationContext) -> None:  # noqa: F811
    with pytest.raises(sc.ScoringError, match="model-output failure"):
        sc.exclusion_reason(ctx.question("dev-001"), RELEVANCE)
    for status in (None, "new_status"):
        odd = dataclasses.replace(ctx.question("dev-003"), status=status)
        with pytest.raises(sc.ScoringError, match="not covered"):
            sc.exclusion_reason(odd, RELEVANCE)


def test_eligibility_never_depends_on_labels(ctx: an.AnnotationContext) -> None:  # noqa: F811
    assert list(inspect.signature(sc.exclusion_reason).parameters) == ["q", "dimension"]
    allocation, prov = manifest(ctx), provenance(ctx)
    ledgers = [an.Ledger()]
    for completeness, relevance in (("complete", "directly_answers"), ("none", "off_topic")):
        # dev-004 is excluded from both; a substantive label must not bring it in
        ledgers.append(
            answer_labels(
                ctx, an.Ledger(), "dev-004", "ann-a1", Role.EVALUATION, completeness, relevance
            )
        )

    def population(ledger: an.Ledger) -> list[Any]:
        report = sc.account(ctx, ledger, allocation, prov)
        return [
            (r, d, row["planned_units"], row["eligible_units"], row["excluded_units"])
            for r, part in report["partitions"].items()
            for d, row in part["dimensions"].items()
        ]

    assert population(ledgers[0]) == population(ledgers[1]) == population(ledgers[2])


# --- provenance -------------------------------------------------------------------------------


def test_missing_or_conflicting_provenance_is_unknown(
    ctx: an.AnnotationContext,  # noqa: F811
) -> None:
    prov = provenance(
        ctx,
        record("dev-003", "ann-a1", C.BLIND),
        record("dev-003", "ann-b2", C.BLIND),
        record("dev-003", "ann-b2", C.ASSISTED),
    )
    assert prov.classify(CLAIM1, "ann-a1") is C.BLIND
    assert prov.classify(CLAIM1, "ann-b2") is C.UNKNOWN  # contradictory
    assert prov.classify(CLAIM1, "ann-c3") is C.UNKNOWN  # no record
    assert prov.classify("judgment:dev-002/answer#answer_relevance", "ann-a1") is C.UNKNOWN


def test_overrides_apply_to_one_unit_and_never_add_independence(
    ctx: an.AnnotationContext,  # noqa: F811
) -> None:
    assisted = pv.OverrideReason.AI_ASSISTANCE_ON_UNIT
    saw_other = pv.OverrideReason.SAW_OTHER_REVIEW
    lowered = provenance(
        ctx, record("dev-003", "ann-a1", C.BLIND), overrides=(override(CLAIM1, "ann-a1", assisted),)
    )
    assert lowered.classify(CLAIM1, "ann-a1") is C.ASSISTED
    assert lowered.classify(CLAIM2, "ann-a1") is C.BLIND
    raised = provenance(
        ctx,
        record("dev-003", "ann-a1", C.ASSISTED),
        overrides=(override(CLAIM1, "ann-a1", saw_other),),
    )
    assert raised.classify(CLAIM1, "ann-a1") is C.UNKNOWN
    assert raised.classify(CLAIM2, "ann-a1") is C.ASSISTED
    conflicting = provenance(
        ctx,
        record("dev-003", "ann-a1", C.BLIND),
        overrides=(override(CLAIM1, "ann-a1", assisted), override(CLAIM1, "ann-a1", saw_other)),
    )
    assert conflicting.classify(CLAIM1, "ann-a1") is C.UNKNOWN
    orphan = provenance(ctx, overrides=(override(CLAIM1, "ann-a1", saw_other),))
    assert orphan.classify(CLAIM1, "ann-a1") is C.UNKNOWN  # an override needs a record
    with pytest.raises(ValueError, match="does not fit"):
        pv.ProvenanceOverride(
            unit_key=CLAIM1,
            annotator_id="ann-a1",
            classification=C.BLIND,
            basis="owner_statement",
            reason=assisted,
        )


def test_judgments_facts_and_associations_can_be_overridden(ctx: an.AnnotationContext) -> None:  # noqa: F811
    units = pv.classifiable_units(ctx)
    assert set(an.template_judgment_units(ctx)) < units
    assert {"fact:dev-003-f1", "assoc:dev-003/claim:1/value:1"} < units
    for unit in units:
        assert pv.question_of(unit) in {q.question_id for q in ctx.run.questions}
        override(unit, "ann-a1", pv.OverrideReason.PROVENANCE_UNCERTAIN)


def test_edited_foreign_or_malformed_manifests_are_refused(
    ctx: an.AnnotationContext,  # noqa: F811
) -> None:
    allocation = manifest(ctx)
    built = pv.build_manifest(allocation, [record("dev-003", "ann-a1", C.ASSISTED)])

    def resealed(**changes: Any) -> dict[str, Any]:
        body = {**built, **changes}
        return {**body, "provenance_manifest_id": pv.manifest_id(body)}

    edited = json.loads(json.dumps(built))
    edited["records"][0]["classification"] = "blind"
    unknown_unit = override(
        "judgment:dev-003/claim:9#claim_faithfulness",
        "ann-a1",
        pv.OverrideReason.AI_ASSISTANCE_ON_UNIT,
    ).model_dump(mode="json")
    held_out = {**built["records"][0], "question_id": "test-001"}
    with_text = {**built["records"][0], "rationale": "private"}
    for data, match in (
        (edited, "digest does not match"),
        (resealed(source_run_id="live-other"), "another generation run"),
        (resealed(allocation_manifest_id="0" * 12), "another partition allocation"),
        (resealed(records=[{**built["records"][0], "question_id": "dev-001"}]), "outside the"),
        (resealed(overrides=[unknown_unit]), "unknown unit"),
        (resealed(records=[held_out]), "schema"),
        (resealed(records=[with_text]), "schema"),  # no free-text field exists
        ([], "schema"),
    ):
        with pytest.raises(pv.ProvenanceError, match=match):
            pv.verify_manifest(ctx, allocation, data)
    with pytest.raises(pv.ProvenanceError, match="fail closed"):
        pv.load_manifest(load_settings(), ctx, allocation)  # none for the synthetic run


# --- scored pairs -----------------------------------------------------------------------------


def test_excluded_units_never_reach_scored_agreement(
    ctx: an.AnnotationContext,  # noqa: F811
) -> None:
    ledger = an.Ledger()
    for annotator in ("ann-a1", "ann-b2"):
        for qid in ("dev-002", "dev-004", "dev-006"):
            ledger = answer_labels(ctx, ledger, qid, annotator, Role.EVALUATION)
    prov = provenance(
        ctx,
        *(
            record(qid, a, C.BLIND)
            for qid in ("dev-002", "dev-004", "dev-006")
            for a in ("ann-a1", "ann-b2")
        ),
    )
    pairs = ag.human_human_pairs(ctx, ledger).headline["evaluation"]
    assert len(pairs) == 6  # the frozen module pairs every unit, excluded ones included
    selected = sc.human_human_selection(ctx, prov, pairs)
    assert {(p.question_id, p.dimension) for p in selected.headline} == {
        ("dev-002", COMPLETENESS),
        ("dev-002", RELEVANCE),
        ("dev-006", COMPLETENESS),
    }
    assert {r.value: [(p.question_id, p.dimension) for p in ps]
            for r, ps in selected.excluded.items()} == {
        "answered_unanswerable": [("dev-004", RELEVANCE)],
        "no_required_facts": [("dev-004", COMPLETENESS)],
        "system_abstained": [("dev-006", RELEVANCE)],
    }  # fmt: skip
    assert not selected.disclosed
    analysis = ag.analyze_population(selected.headline, {})
    assert analysis["dimensions"]["answer_completeness"]["paired_units"] == 2
    assert analysis["dimensions"]["answer_relevance"]["paired_units"] == 1


@pytest.mark.parametrize(
    ("first", "second", "group"),
    [
        (C.BLIND, C.BLIND, None),
        (C.ASSISTED, C.BLIND, "assisted_versus_blind"),
        (C.BLIND, C.ASSISTED, "assisted_versus_blind"),
        (C.ASSISTED, C.ASSISTED, "assisted_versus_assisted"),
        (C.UNASSISTED, C.UNASSISTED, "unassisted_versus_unassisted"),
        (C.BLIND, C.UNASSISTED, "blind_versus_unassisted"),
        (C.BLIND, C.UNKNOWN, "blind_versus_unknown"),
    ],
)
def test_only_blind_pairs_are_independent_human_agreement(
    ctx: an.AnnotationContext,  # noqa: F811
    first: C,
    second: C,
    group: str | None,
) -> None:
    ledger = claims_ledger(ctx, "ann-a1", "ann-b2")
    # the ledger calls these agreed; only provenance shows whether that was independent
    assert ledger.resolution()[CLAIM1][0] is an.ReviewState.INDEPENDENTLY_AGREED
    pairs = ag.human_human_pairs(ctx, ledger).headline["calibration"]
    prov = provenance(ctx, record("dev-003", "ann-a1", first), record("dev-003", "ann-b2", second))
    selected = sc.human_human_selection(ctx, prov, pairs)
    if group is None:
        assert (len(selected.headline), selected.disclosed) == (2, {})
    else:
        assert selected.headline == ()
        assert {k: len(v) for k, v in selected.disclosed.items()} == {group: 2}


# --- reference selection ----------------------------------------------------------------------


def relevance_ledger(ctx: an.AnnotationContext, **labels: str) -> an.Ledger:  # noqa: F811
    """dev-003 answer labels; keyword ``a1="off_topic"`` is reviewer ``ann-a1``'s relevance."""
    ledger = an.Ledger()
    for name, value in labels.items():
        ledger = answer_labels(
            ctx, ledger, "dev-003", f"ann-{name}", Role.CALIBRATION, relevance=value
        )
    return ledger


def selected_label(
    ledger: an.Ledger,
    prov: pv.ProvenanceManifest,
    ctx: an.AnnotationContext,  # noqa: F811
) -> str | None:
    view = sc.reference_views(ledger, prov)[sc.INDEPENDENT]
    references, _ = ag.human_references(ctx, view)
    return references[ANSWER][0] if ANSWER in references else None


@pytest.mark.parametrize("assisted", ["directly_answers", "off_topic"])
@pytest.mark.parametrize("judge", ["directly_answers", "off_topic"])
def test_the_blind_label_is_selected_whatever_the_others_say(
    ctx: an.AnnotationContext,  # noqa: F811
    assisted: str,
    judge: str,
) -> None:
    ledger = relevance_ledger(ctx, a1=assisted, b2="directly_answers")
    entries = ledger.entries
    prov = provenance(
        ctx, record("dev-003", "ann-a1", C.ASSISTED), record("dev-003", "ann-b2", C.BLIND)
    )
    assert selected_label(ledger, prov, ctx) == "directly_answers"
    outputs = [judge_output(ctx, ledger, ANSWER, judge)]
    if assisted != "directly_answers":  # the frozen module alone would drop the unit
        assert ag.human_judge_pairs(ctx, ledger, outputs)[0] == {}
    selection = sc.human_judge_selection(ctx, ledger, prov, outputs)[JUDGE]
    assert [p.labels for p in selection.headline] == [("directly_answers", judge)]
    assert {k: [p.labels for p in v] for k, v in selection.disclosed.items()} == {
        "assisted": [(assisted, judge)]
    }
    row = sc.account(ctx, ledger, manifest(ctx), prov)["partitions"]["calibration"]["dimensions"][
        "answer_relevance"
    ]
    assert (row["scored_units"], row["labels_by_provenance"]) == (1, {"assisted": 1, "blind": 1})
    assert ledger.entries == entries  # history untouched


@pytest.mark.parametrize(
    ("classification", "reason"),
    [
        (C.ASSISTED, "assisted_provenance"),
        (C.UNASSISTED, "not_blind"),  # may have seen an assisted or other label
        (C.UNKNOWN, "unknown_provenance"),
        (None, "unknown_provenance"),
    ],
)
def test_units_without_a_blind_label_have_no_independent_reference(
    ctx: an.AnnotationContext,  # noqa: F811
    classification: C | None,
    reason: str,
) -> None:
    ledger = relevance_ledger(ctx, a1="directly_answers")
    records = [] if classification is None else [record("dev-003", "ann-a1", classification)]
    prov = provenance(ctx, *records)
    assert selected_label(ledger, prov, ctx) is None
    outputs = [judge_output(ctx, ledger, ANSWER, "directly_answers")]
    selection = sc.human_judge_selection(ctx, ledger, prov, outputs)[JUDGE]
    assert selection.headline == ()
    assert sum(map(len, selection.disclosed.values())) == 1
    rows = sc.account(ctx, ledger, manifest(ctx), prov)["partitions"]["calibration"]["dimensions"]
    assert rows["answer_relevance"]["unscored_labeled_units"] == {reason: 1}


def test_seeing_another_review_ends_blindness_for_that_unit(
    ctx: an.AnnotationContext,  # noqa: F811
) -> None:
    ledger = relevance_ledger(ctx, b2="directly_answers")
    prov = provenance(
        ctx,
        record("dev-003", "ann-b2", C.BLIND),
        overrides=(override(ANSWER, "ann-b2", pv.OverrideReason.SAW_OTHER_REVIEW),),
    )
    assert selected_label(ledger, prov, ctx) is None


@pytest.mark.parametrize("second", ["directly_answers", "off_topic"])
def test_several_blind_reviewers_need_a_predetermined_order(
    ctx: an.AnnotationContext,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    second: str,
) -> None:
    ledger = relevance_ledger(ctx, b2="directly_answers", c3=second)
    prov = provenance(ctx, *(record("dev-003", a, C.BLIND) for a in ("ann-b2", "ann-c3")))
    # no order is fixed: no reference, even where the two agree
    assert selected_label(ledger, prov, ctx) is None
    rows = sc.account(ctx, ledger, manifest(ctx), prov)["partitions"]["calibration"]["dimensions"]
    assert rows["answer_relevance"]["unscored_labeled_units"] == {"reviewer_selection_required": 1}
    without_order = sc.scoring_policy_id()
    monkeypatch.setitem(
        sc.SCORING_POLICY["reference_selection"], "reviewer_order", ["ann-c3", "ann-b2"]
    )
    assert sc.scoring_policy_id() != without_order  # the order is part of the identity
    assert selected_label(ledger, prov, ctx) == second
    outputs = [judge_output(ctx, ledger, ANSWER, "directly_answers")]
    selection = sc.human_judge_selection(ctx, ledger, prov, outputs)[JUDGE]
    assert [p.reference for p in selection.headline] == [second]
    assert [p.reference for p in selection.disclosed["blind_not_selected"]] == ["directly_answers"]


def test_adjudications_are_never_the_independent_reference(
    ctx: an.AnnotationContext,  # noqa: F811
) -> None:
    ledger = relevance_ledger(ctx, a1="off_topic", b2="directly_answers")
    ws = sheet(ctx, annotator="ann-d4")
    decision = {**label(ws, "answer_relevance", "off_topic"), "adjudication": True}
    ledger = commit(ctx, ledger, only(ws, decision))
    prov = provenance(
        ctx,
        record("dev-003", "ann-a1", C.ASSISTED),
        record("dev-003", "ann-b2", C.BLIND),
        record("dev-003", "ann-d4", C.BLIND),  # wrong: an adjudicator has seen both labels
    )
    assert ledger.resolution()[ANSWER][0] is an.ReviewState.ADJUDICATED
    assert selected_label(ledger, prov, ctx) == "directly_answers"


def test_selection_takes_names_not_labels() -> None:
    assert list(inspect.signature(sc.select_reviewer).parameters) == ["blind_reviewers"]
    assert sc.select_reviewer(set()) is None
    assert sc.SCORING_POLICY["reference_selection"]["reviewer_order"] == []


# --- reference facts --------------------------------------------------------------------------


def fact_ledger(
    ctx: an.AnnotationContext,  # noqa: F811
    ledger: an.Ledger,
    annotator: str,
    **fact: Any,
) -> an.Ledger:
    ws = sheet(ctx, annotator=annotator)
    ledger = commit(ctx, ledger, only(ws, fact_entry(**fact)))
    return ledger if fact else commit(ctx, ledger, only(ws, association(ctx)))


def test_assisted_facts_are_not_independent_numeric_references(
    ctx: an.AnnotationContext,  # noqa: F811
) -> None:
    ledger = fact_ledger(ctx, an.Ledger(), "ann-a1")
    prov = provenance(
        ctx, record("dev-003", "ann-a1", C.ASSISTED), record("dev-003", "ann-b2", C.BLIND)
    )
    plan = jd.plan_jobs(ctx, ledger, Role.CALIBRATION, manifest=manifest(ctx))
    assert plan.exclusions["deterministic_definitive"] == 1

    def calibration(current: an.Ledger) -> dict[str, Any]:
        part: dict[str, Any] = sc.account(ctx, current, manifest(ctx), prov)["partitions"][
            "calibration"
        ]
        return part

    part = calibration(ledger)
    assert part["deterministic_values"] == {"assisted_provenance": [VALUE1]}
    assert part["dimensions"]["numerical_correctness"]["scored_units"] == 0
    # supplement 1: a blind judgment of the value from source evidence; the plan is unchanged
    ws = sheet(ctx, annotator="ann-b2")
    judged = label(ws, "numerical_correctness", "correct", claim_position=1)
    judged.update(
        reference_basis="source_evidence", evidence=[span(Q3, "$35.1 billion", "reference_source")]
    )
    supplemented = commit(ctx, ledger, only(ws, judged))
    part = calibration(supplemented)
    assert part["dimensions"]["numerical_correctness"]["scored_units"] == 1
    assert part["deterministic_values"] == {"assisted_provenance": [VALUE1]}  # still disclosed
    assert jd.plan_jobs(ctx, supplemented, Role.CALIBRATION, manifest=manifest(ctx)) == plan
    # supplement 2: a blind reviewer independently records the same fact and association
    replaced = fact_ledger(ctx, ledger, "ann-b2")
    assert replaced.entries[: len(ledger.entries)] == ledger.entries
    assert calibration(replaced)["deterministic_values"] == {"independent": [VALUE1]}
    assert jd.plan_jobs(ctx, replaced, Role.CALIBRATION, manifest=manifest(ctx)) == plan


def test_a_blind_fact_without_its_association_is_not_enough(
    ctx: an.AnnotationContext,  # noqa: F811
) -> None:
    ledger = fact_ledger(ctx, an.Ledger(), "ann-a1")
    ws = sheet(ctx, annotator="ann-b2")
    ledger = commit(ctx, ledger, only(ws, fact_entry()))
    prov = provenance(
        ctx, record("dev-003", "ann-a1", C.ASSISTED), record("dev-003", "ann-b2", C.BLIND)
    )
    assert sc.value_basis(ctx, ledger, prov, VALUE1) == "assisted_provenance"
    assert sc.value_basis(ctx, ledger, provenance(ctx), VALUE1) == "unknown_provenance"


def test_a_conflicting_fact_unsettles_the_value_in_the_frozen_checker(
    ctx: an.AnnotationContext,  # noqa: F811
) -> None:
    """Existing ledger behaviour that the protocol warns about: prefer supplement 1."""
    ledger = fact_ledger(ctx, an.Ledger(), "ann-a1")
    other = {"magnitude": "35.2", "unit": "money", "scale": "billion", "currency": "USD"}
    ledger = fact_ledger(ctx, ledger, "ann-b2", value=other)
    prov = provenance(ctx, record("dev-003", "ann-b2", C.BLIND))
    assert sc.value_basis(ctx, ledger, prov, VALUE1) is None
    plan = jd.plan_jobs(ctx, ledger, Role.CALIBRATION, manifest=manifest(ctx))
    assert "deterministic_definitive" not in plan.exclusions


def test_revising_an_assisted_label_does_not_make_it_independent(
    ctx: an.AnnotationContext,  # noqa: F811
) -> None:
    ws = sheet(ctx)
    ledger = commit(ctx, an.Ledger(), only(ws, supported(ws)))
    again = supported(sheet(ctx))
    again.update(
        supersedes=ledger.entries[0].entry_id,
        revision_reason="reconsidered_evidence",
        rationale="confirmed by the reviewer",
    )
    ledger = commit(ctx, ledger, only(ws, again))
    assert ledger.entries[-1].revision == 2
    prov = provenance(ctx, record("dev-003", "ann-a1", C.ASSISTED))
    report = sc.account(ctx, ledger, manifest(ctx), prov)
    row = report["partitions"]["calibration"]["dimensions"]["claim_faithfulness"]
    assert (row["scored_units"], row["unscored_labeled_units"]) == (0, {"assisted_provenance": 1})


# --- accounting -------------------------------------------------------------------------------


def test_accounting_reconciles_and_keeps_partitions_apart(
    ctx: an.AnnotationContext,  # noqa: F811
) -> None:
    ledger = claims_ledger(ctx, "ann-a1")
    ledger = answer_labels(
        ctx, ledger, "dev-003", "ann-a1", Role.CALIBRATION, relevance="off_topic"
    )
    ledger = answer_labels(ctx, ledger, "dev-004", "ann-a1", Role.EVALUATION)
    ledger = answer_labels(ctx, ledger, "dev-006", "ann-c3", Role.EVALUATION)  # no provenance
    ws = sheet(ctx, "dev-002", "ann-a1", Role.EVALUATION)
    unsure = label(ws, "answer_relevance", "not_assessable")
    ledger = commit(ctx, ledger, only(ws, unsure))
    prov = provenance(
        ctx, *(record(q, "ann-a1", C.BLIND) for q in ("dev-002", "dev-003", "dev-004"))
    )
    report = sc.account(ctx, ledger, manifest(ctx), prov)
    assert report == sc.account(ctx, ledger, manifest(ctx), prov)
    assert report["model_output_failures"] == ["dev-001"]
    planned = 0
    for part in report["partitions"].values():
        for row in part["dimensions"].values():
            excluded = sum(map(len, row["excluded_units"].values()))
            unscored = sum(row["unscored_labeled_units"].values())
            assert row["planned_units"] == row["eligible_units"] + excluded
            assert row["eligible_units"] == row["missing_units"] + unscored + row["scored_units"]
            assert row["labeled_units"] == (
                row["labeled_excluded_units"] + unscored + row["scored_units"]
            )
            planned += row["planned_units"]
    assert planned == len(an.template_judgment_units(ctx))
    calibration = report["partitions"]["calibration"]["dimensions"]
    assert calibration["claim_faithfulness"]["scored_units"] == 2
    assert calibration["answer_relevance"]["scored_units"] == 1
    evaluation = report["partitions"]["evaluation"]["dimensions"]
    assert evaluation["answer_relevance"] == {
        "planned_units": 4,
        "eligible_units": 1,
        "excluded_units": {
            "answered_unanswerable": ["judgment:dev-004/answer#answer_relevance"],
            "system_abstained": [
                "judgment:dev-005/answer#answer_relevance",
                "judgment:dev-006/answer#answer_relevance",
            ],
        },
        "labeled_units": 3,
        "labeled_excluded_units": 2,
        "missing_units": 0,
        "labels_by_provenance": {"blind": 2, "unknown": 1},
        "unscored_labeled_units": {"non_substantive_label": 1},
        "scored_units": 0,
    }
    completeness = evaluation["answer_completeness"]
    assert (completeness["planned_units"], completeness["eligible_units"]) == (4, 2)
    assert completeness["unscored_labeled_units"] == {"unknown_provenance": 1}  # dev-006
    assert completeness["missing_units"] == 1  # dev-002


def test_accounting_refuses_mismatched_inputs(ctx: an.AnnotationContext) -> None:  # noqa: F811
    allocation, prov = manifest(ctx), provenance(ctx)
    other = prov.model_copy(update={"source_run_id": "live-other"})
    with pytest.raises(sc.ScoringError, match="do not match"):
        sc.account(ctx, an.Ledger(), allocation, other)
    with pytest.raises(sc.ScoringError, match="another generation run"):
        sc.human_human_selection(ctx, other, [])
    pair = ag.Pair("dev-003", CLAIM1, Dimension.CLAIM_FAITHFULNESS, "supported", "supported",
                   "cat", "calibration", synthetic=True)  # fmt: skip
    with pytest.raises(sc.ScoringError, match="synthetic"):
        sc.human_human_selection(ctx, prov, [pair])
    wrong_role = answer_labels(ctx, an.Ledger(), "dev-002", "ann-a1", Role.CALIBRATION)
    with pytest.raises(sc.ScoringError, match="ledger history is calibration"):
        sc.account(ctx, wrong_role, allocation, prov)


def test_outputs_hold_no_text_or_pseudonyms_and_open_no_held_out_file(
    ctx: an.AnnotationContext,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened: list[str] = []
    original = pathlib.Path.open

    def spy(self: pathlib.Path, *args: Any, **kw: Any) -> Any:
        opened.append(self.name)
        return original(self, *args, **kw)

    monkeypatch.setattr(pathlib.Path, "open", spy)
    ledger = claims_ledger(ctx, "ann-a1")
    prov = provenance(ctx, record("dev-003", "ann-a1", C.ASSISTED))
    blob = json.dumps(sc.account(ctx, ledger, manifest(ctx), prov))
    assert opened == []  # scoring works on verified inputs only; tests/heldout_guard.py also runs
    assert "ann-a1" not in blob
    for text in private_texts(ctx):
        assert text not in blob + prov.model_dump_json()


# --- identities -------------------------------------------------------------------------------


def test_policy_identity_is_canonical_and_covers_its_content(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert sc.scoring_policy_id() == "3829a2d6cd10"
    reordered = dict(reversed(list(sc.SCORING_POLICY.items())))
    assert an.digest(reordered)[:12] == sc.scoring_policy_id()
    json.dumps(sc.SCORING_POLICY)  # plain data
    monkeypatch.setitem(sc.SCORING_POLICY["reference_selection"], "reviewer_order", ["ann-b2"])
    assert sc.scoring_policy_id() != "3829a2d6cd10"


def test_provenance_identity_ignores_order_but_not_content(
    ctx: an.AnnotationContext,  # noqa: F811
) -> None:
    a, b = record("dev-003", "ann-a1", C.ASSISTED), record("dev-002", "ann-b2", C.BLIND)
    allocation = manifest(ctx)
    one, two = pv.build_manifest(allocation, [a, b]), pv.build_manifest(allocation, [b, a])
    assert one["provenance_manifest_id"] == two["provenance_manifest_id"]
    pv.verify_manifest(ctx, allocation, two)
    changed = pv.build_manifest(allocation, [a, record("dev-002", "ann-b2", C.UNASSISTED)])
    assert changed["provenance_manifest_id"] != one["provenance_manifest_id"]


def test_frozen_identities_are_unchanged() -> None:
    assert an.annotation_identity() == {
        "annotation_version": "1",
        "rubric_id": "e8b840e4f4af",
        "extractor_id": "c6956d52681f",
        "checker_id": "c4160f8c38ec",
    }
    assert jd.judge_config_id() == "0a8a9b3b27c7"
    assert jd.prompt_template_id() == "25a2bd69a03b"
    assert jd.response_schema_id() == "416445ab90ab"
    assert ag.config_id() == "6f37129cddc2"
    for module in (ag, jd, an, pt):  # the dependency is one-way
        source = inspect.getsource(module)
        assert "evaluation import scoring" not in source
        assert "evaluation import provenance" not in source


def test_committed_manifests() -> None:
    settings = load_settings()
    allocation = json.loads(pt.manifest_path(settings, RUN).read_text(encoding="utf-8"))
    body = {k: v for k, v in allocation.items() if k != "allocation_manifest_id"}
    assert an.digest(body)[:12] == allocation["allocation_manifest_id"] == "d3b06dedd4f0"
    data = json.loads(pv.manifest_path(settings, RUN).read_text(encoding="utf-8"))
    prov = pv.ProvenanceManifest.model_validate(data)
    assert pv.manifest_id(data) == prov.provenance_manifest_id
    assert prov.source_run_id == RUN
    assert prov.allocation_manifest_id == "d3b06dedd4f0"
    for qid in PILOT:
        assert prov.classify(f"judgment:{qid}/answer#answer_relevance", "ann-owner") is C.ASSISTED


def test_expected_eligibility_follows_from_committed_metadata() -> None:
    """Derived without the scoring module, from the dev split and the frozen strata; the
    opt-in real test checks that the module gives the same counts on the frozen run."""
    settings = load_settings()
    allocation = json.loads(pt.manifest_path(settings, RUN).read_text(encoding="utf-8"))
    split = load_dev_split(settings.evaluation_dir, settings.corpus_manifest_path)
    facts = {q.question_id: len(q.required_facts) for q in split.questions}
    counts = {}
    for role in ("calibration", "evaluation"):
        strata = allocation["coverage"][role]["by_stratum"]
        answered = sum(
            n
            for key, n in strata.items()
            if key.endswith("/answered") and not key.startswith("unanswerable/")
        )
        counts[role] = (sum(facts[q] > 0 for q in allocation[role]), answered)
    assert counts == {"calibration": (8, 7), "evaluation": (10, 9)}
