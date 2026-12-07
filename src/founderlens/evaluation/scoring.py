"""Versioned scoring policy: which planned units and labels may be scored (protocol §23).

The frozen judge plans and labels *every* template unit, and the frozen agreement module
compares whatever is paired. This module sits after both. It decides which of those units
count, and never changes what is annotated, judged or paired:

* **Eligibility** (:func:`exclusion_reason`) comes from frozen question metadata and the
  response status. It takes no label, so no human or judge decision can change it.
* **Reference selection** (:func:`reference_views`) picks at most one *blind* reviewer per
  unit from provenance and a fixed reviewer order, never from labels. Other labels on the
  unit neither block nor influence the choice; they go to separately disclosed views.
* **Deterministic values** (:func:`value_basis`) keep the provenance of the reference fact
  behind them. A value checked against an assisted fact is not independent ground truth.
* **Accounting** (:func:`account`) reports planned, eligible, excluded, labelled, missing
  and scored units per partition. Excluded units stay listed with their reason.

:data:`SCORING_POLICY` is content-addressed by :func:`scoring_policy_id`. It names the
rubric and agreement identities it was written for; neither of those modules, nor the
judge, refers back to it, so their identities do not depend on it.

There is no report or CLI here. Agreement figures under this policy are later work.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Final

from founderlens.evaluation import agreement as ag
from founderlens.evaluation import annotation as an
from founderlens.evaluation import judge as jd
from founderlens.evaluation import judging_input as ji
from founderlens.evaluation import partition as pt
from founderlens.evaluation import provenance as pv
from founderlens.evaluation.judgments import (
    ClaimValueUnit,
    Dimension,
    NumericAspect,
    Role,
    rubric_id,
)
from founderlens.evaluation.provenance import Classification

SCORING_POLICY_VERSION: Final = 1
ATTEMPTED_STATUSES: Final = ("answered", "partially_answered")
ABSTAINED_STATUS: Final = "insufficient_evidence"
LOCAL_ABSTENTION: Final = "local_abstention"
INDEPENDENT_PAIR: Final = "blind_versus_blind"
INDEPENDENT: Final = "independent"
BLIND_NOT_SELECTED: Final = "blind_not_selected"
VIEWS: Final = (
    INDEPENDENT,
    BLIND_NOT_SELECTED,
    Classification.UNASSISTED.value,
    Classification.ASSISTED.value,
    Classification.UNKNOWN.value,
)
# Entry types that can carry reference evidence; decompositions are kept in every view.
_REFERENCE_TYPES: Final = frozenset({"judgment", "reference_fact", "fact_association"})


class ScoringError(an.AnnotationError):
    """The policy cannot be applied to these inputs. Codes and IDs only."""


class ExclusionReason(StrEnum):
    """Why a planned unit is outside the scored population. One reason per unit."""

    NO_REQUIRED_FACTS = "no_required_facts"
    SYSTEM_ABSTAINED = "system_abstained"  # whether or not the question was answerable
    ANSWERED_UNANSWERABLE = "answered_unanswerable"


class UnscoredReason(StrEnum):
    """Why an eligible, labelled unit has no scored reference. The first that applies."""

    SELECTION_REQUIRED = "reviewer_selection_required"  # several blind reviewers, none named
    ASSISTED = "assisted_provenance"
    UNKNOWN = "unknown_provenance"
    NOT_BLIND = "not_blind"  # unassisted or adjudicated only
    INVALID = "invalid_reference"
    NON_SUBSTANTIVE = "non_substantive_label"


SCORING_POLICY: Final[dict[str, Any]] = {
    "scoring_policy_version": SCORING_POLICY_VERSION,
    "applies_to": {"rubric_id": rubric_id(), "agreement_config_id": ag.config_id()},
    "inputs": "frozen question metadata and verified response status; never a human or judge label",
    "planned_units": "judgment units of the annotation templates on eligible answers; "
    "model-output failures have none",
    "inclusion": {
        Dimension.ANSWER_COMPLETENESS.value: {
            "policy": "completeness-inclusion-v1",
            "eligible": "the question has at least one required fact",
            "exclusions": [ExclusionReason.NO_REQUIRED_FACTS.value],
        },
        Dimension.ANSWER_RELEVANCE.value: {
            "policy": "relevance-inclusion-v1",
            "eligible": "the question is answerable and the response attempts an answer",
            "attempted_statuses": list(ATTEMPTED_STATUSES),
            "abstained": [ABSTAINED_STATUS, LOCAL_ABSTENTION],
            "exclusions": [
                ExclusionReason.SYSTEM_ABSTAINED.value,
                ExclusionReason.ANSWERED_UNANSWERABLE.value,
            ],
        },
        "other_dimensions": "every planned unit is eligible",
    },
    "excluded_units": "still annotated and judged; kept and counted, whatever their label",
    "reference_selection": {
        "policy": "blind-reference-selection-v1",
        "definitions": dict(pv.DEFINITIONS),
        "candidates": "reviewers with a current, non-adjudication entry on the unit that is "
        "classified blind",
        "rule": "a single candidate is selected; of several, the first in reviewer_order; "
        "otherwise none, whether or not their labels agree",
        # Pseudonyms, fixed before any competing label or judge output is inspected.
        "reviewer_order": [],
        "never_used": "any label, agreement between labels, or judge output",
        "other_entries": "kept in separately disclosed views by classification; adjudications "
        "follow a look at other labels and are never selected",
        "applies_to_entries": sorted(_REFERENCE_TYPES),
        "missing_or_conflicting": Classification.UNKNOWN.value,
        "overrides": "per unit, explicit, with a coded reason; never more independent than "
        "the reviewer's record for the question",
    },
    "assisted_labels": {
        "policy": "assisted-reference-v1",
        "use": "disclosed comparisons only; never a headline reference",
        "independent_human_human": INDEPENDENT_PAIR,
    },
    "deterministic_values": "independent only if the selected blind reference fact and "
    "association settle the value by themselves; otherwise reported with the reason",
    "accounting": {
        "labeled": "planned units with at least one current human judgment",
        "missing": "eligible units without one",
        "scored": "eligible units whose selected independent reference is valid and substantive",
        "unscored_order": [r.value for r in UnscoredReason],
        "non_substantive_labels": list(ag.NON_SUBSTANTIVE),
    },
}


def scoring_policy_id() -> str:
    return an.digest(SCORING_POLICY)[:12]


# --------------------------------------------------------------------------- #
# Eligibility (label-free)
# --------------------------------------------------------------------------- #


def attempted_answer(q: ji.VerifiedQuestion) -> bool:
    """Whether the response tries to answer; an unrecognized status is refused."""
    if q.execution_outcome == LOCAL_ABSTENTION or q.status == ABSTAINED_STATUS:
        return False
    if q.status in ATTEMPTED_STATUSES:
        return True
    raise ScoringError([f"{q.question_id}: response status is not covered by the scoring policy"])


def exclusion_reason(q: ji.VerifiedQuestion, dimension: Dimension) -> ExclusionReason | None:
    """Why ``q``'s units of ``dimension`` are not scored, or ``None`` if they are eligible."""
    if not q.eligible:
        raise ScoringError([f"{q.question_id}: a model-output failure has no judgment units"])
    if dimension is Dimension.ANSWER_COMPLETENESS and not q.required_fact_ids:
        return ExclusionReason.NO_REQUIRED_FACTS
    if dimension is Dimension.ANSWER_RELEVANCE:
        if not attempted_answer(q):
            return ExclusionReason.SYSTEM_ABSTAINED
        if not q.answerable:
            return ExclusionReason.ANSWERED_UNANSWERABLE
    return None


# --------------------------------------------------------------------------- #
# Reference selection (label-free)
# --------------------------------------------------------------------------- #


def select_reviewer(blind_reviewers: Collection[str]) -> str | None:
    """The reviewer whose entry is the reference. Takes names only, so no label can matter."""
    if len(blind_reviewers) == 1:
        return next(iter(blind_reviewers))
    order: list[str] = SCORING_POLICY["reference_selection"]["reviewer_order"]
    return next((name for name in order if name in blind_reviewers), None)


def _blind_reviewers(
    provenance: pv.ProvenanceManifest, unit_key: str, entries: Iterable[an.LedgerEntry]
) -> set[str]:
    return {
        e.annotator_id
        for e in entries
        if not e.adjudication
        and provenance.classify(unit_key, e.annotator_id) is Classification.BLIND
    }


def reference_views(ledger: an.Ledger, provenance: pv.ProvenanceManifest) -> dict[str, an.Ledger]:
    """In-memory ledgers, one per provenance group; the stored ledger is never changed.

    ``independent`` holds at most one reviewer's entries per unit. The frozen agreement
    module can therefore use it as is: a differing assisted label cannot turn the unit into
    a dispute, which would keep only the units where the two agree.
    """
    view_of: dict[tuple[str, str], str] = {}
    for unit_key, entries in ledger.by_unit().items():
        if entries[0].entry_type not in _REFERENCE_TYPES:
            continue
        blind = _blind_reviewers(provenance, unit_key, entries)
        selected = select_reviewer(blind)
        for e in entries:
            if e.adjudication:
                continue
            if e.annotator_id == selected:
                name = INDEPENDENT
            elif e.annotator_id in blind:
                name = BLIND_NOT_SELECTED
            else:
                name = provenance.classify(unit_key, e.annotator_id).value
            view_of[(unit_key, e.annotator_id)] = name
    return {
        name: an.Ledger(
            tuple(
                e
                for e in ledger.entries
                if e.entry_type not in _REFERENCE_TYPES
                or view_of.get((e.unit_key, e.annotator_id)) == name
            )
        )
        for name in VIEWS
    }


def _unselected_reason(
    provenance: pv.ProvenanceManifest, unit_key: str, entries: Sequence[an.LedgerEntry]
) -> UnscoredReason | None:
    """Why the unit has no selected reviewer, or ``None`` if it has one."""
    blind = _blind_reviewers(provenance, unit_key, entries)
    if select_reviewer(blind) is not None:
        return None
    if blind:
        return UnscoredReason.SELECTION_REQUIRED
    found = {provenance.classify(unit_key, e.annotator_id) for e in entries}
    if Classification.ASSISTED in found:
        return UnscoredReason.ASSISTED
    if Classification.UNKNOWN in found or not found:
        return UnscoredReason.UNKNOWN
    return UnscoredReason.NOT_BLIND


def value_basis(
    ctx: an.AnnotationContext,
    ledger: an.Ledger,
    provenance: pv.ProvenanceManifest,
    unit_key: str,
) -> str | None:
    """What a deterministically settled value rests on: ``independent`` or a reason why not.

    ``None`` if the deterministic checker does not settle it. The judge's own test decides
    that, on the full ledger, so this reads the frozen plan and never changes it.
    """
    q = ctx.question(pv.question_of(unit_key))
    association = pv.association_key(unit_key)
    _, claim, value = association.split("/")
    unit = ClaimValueUnit(
        claim_position=int(claim.removeprefix("claim:")),
        value_index=int(value.removeprefix("value:")),
        aspect=NumericAspect.VALUE,
    )
    if not jd._definitive_value(ctx, q, unit, ledger):
        return None
    if jd._definitive_value(ctx, q, unit, reference_views(ledger, provenance)[INDEPENDENT]):
        return INDEPENDENT
    by_unit = ledger.by_unit()
    links = by_unit.get(association, [])
    facts = sorted({f"fact:{e.payload['fact_id']}" for e in links})
    for key in (association, *facts):
        reason = _unselected_reason(provenance, key, by_unit.get(key, []))
        if reason is not None:
            return reason.value
    return UnscoredReason.INVALID.value  # blind entries exist but do not settle the value


# --------------------------------------------------------------------------- #
# Pair selection
# --------------------------------------------------------------------------- #


def comparison_group(a: Classification, b: Classification) -> str:
    """What a two-reviewer comparison measures, e.g. ``assisted_versus_blind``.

    Only :data:`INDEPENDENT_PAIR` is independent human-human agreement: both reviewers
    worked without AI suggestions and without seeing each other's work.
    """
    return "_versus_".join(sorted((a.value, b.value)))


@dataclass(frozen=True, slots=True)
class PairSelection:
    """Every input pair, in exactly one place. Private: pairs hold pseudonyms."""

    headline: tuple[ag.Pair, ...]
    disclosed: Mapping[str, tuple[ag.Pair, ...]]  # eligible, but not independent; by group
    excluded: Mapping[ExclusionReason, tuple[ag.Pair, ...]]  # outside the scored population


def _split(
    ctx: an.AnnotationContext, grouped: Iterable[tuple[str, ag.Pair]], headline_group: str
) -> PairSelection:
    groups: dict[str, list[ag.Pair]] = {}
    excluded: dict[ExclusionReason, list[ag.Pair]] = {}
    for group, p in grouped:
        reason = exclusion_reason(ctx.question(p.question_id), p.dimension)
        if reason is None:
            groups.setdefault(group, []).append(p)
        else:
            excluded.setdefault(reason, []).append(p)
    return PairSelection(
        tuple(groups.pop(headline_group, [])),
        {k: tuple(v) for k, v in sorted(groups.items())},
        {k: tuple(v) for k, v in sorted(excluded.items())},
    )


def _check_run(ctx: an.AnnotationContext, provenance: pv.ProvenanceManifest) -> None:
    if provenance.source_run_id != ctx.run.run_id:
        raise ScoringError(["the provenance manifest belongs to another generation run"])


def human_human_selection(
    ctx: an.AnnotationContext, provenance: pv.ProvenanceManifest, pairs: Sequence[ag.Pair]
) -> PairSelection:
    """Split :func:`agreement.human_human_pairs` output by eligibility and provenance."""
    _check_run(ctx, provenance)
    if any(p.synthetic for p in pairs):
        raise ScoringError(["synthetic stress pairs are never scored under this policy"])

    def group(p: ag.Pair) -> str:
        first, second = (provenance.classify(p.unit_key, r) for r in p.reviewers)
        return comparison_group(first, second)

    return _split(ctx, ((group(p), p) for p in pairs), INDEPENDENT_PAIR)


def human_judge_selection(
    ctx: an.AnnotationContext,
    ledger: an.Ledger,
    provenance: pv.ProvenanceManifest,
    judge_outputs: Sequence[Mapping[str, Any]],
) -> dict[str, PairSelection]:
    """Per judge configuration: selected references against the judge, other views apart.

    Pairs come from the frozen agreement module, run once per view. A unit can appear in
    the headline and, with its assisted label, in a disclosed group.
    """
    _check_run(ctx, provenance)
    grouped: dict[str, list[tuple[str, ag.Pair]]] = {}
    for view, view_ledger in reference_views(ledger, provenance).items():
        by_config, _ = ag.human_judge_pairs(ctx, view_ledger, judge_outputs)
        for config, by_partition in by_config.items():
            for pairs in by_partition.values():
                grouped.setdefault(config, []).extend((view, p) for p in pairs)
    return {c: _split(ctx, pairs, INDEPENDENT) for c, pairs in sorted(grouped.items())}


# --------------------------------------------------------------------------- #
# Accounting
# --------------------------------------------------------------------------- #


def account(
    ctx: an.AnnotationContext,
    ledger: an.Ledger,
    allocation: pt.PartitionManifest,
    provenance: pv.ProvenanceManifest,
) -> dict[str, Any]:
    """Per partition and dimension, where every planned unit stands (IDs and counts only).

    For each dimension: ``planned = eligible + sum(excluded)`` and
    ``eligible = missing + sum(unscored) + scored``. ``labeled_units`` also counts labels
    on excluded units, which are never scored. ``labels_by_provenance`` counts every current
    label, so assisted labels stay visible on units scored with a blind one.
    """
    if not ctx.run.run_id == allocation.source_run_id == provenance.source_run_id:
        raise ScoringError(["run, allocation and provenance manifest do not match"])
    if provenance.allocation_manifest_id != allocation.manifest_id:
        raise ScoringError(["the provenance manifest names another partition allocation"])
    conflicts = pt.ledger_conflicts(allocation, ledger)
    if conflicts:
        raise ScoringError(conflicts)
    references, _ = ag.human_references(ctx, reference_views(ledger, provenance)[INDEPENDENT])
    by_unit = ledger.by_unit("judgment")
    planned = an.template_judgment_units(ctx)
    values: dict[Role, dict[str, list[str]]] = {role: {} for role in Role}
    rows: dict[Role, dict[Dimension, dict[str, Any]]] = {
        role: {
            d: {
                "planned_units": 0,
                "eligible_units": 0,
                "excluded_units": {},
                "labeled_units": 0,
                "labeled_excluded_units": 0,
                "missing_units": 0,
                "labels_by_provenance": Counter(),
                "unscored_labeled_units": Counter(),
                "scored_units": 0,
            }
            for d in Dimension
        }
        for role in Role
    }
    for unit_key in planned:
        q = ctx.question(pv.question_of(unit_key))
        dimension = Dimension(unit_key.rsplit("#", 1)[1])
        role = allocation.role_of(q.question_id)
        if role is None:
            raise ScoringError([f"{q.question_id}: planned units outside the allocation"])
        row = rows[role][dimension]
        row["planned_units"] += 1
        labeled = unit_key in by_unit
        row["labeled_units"] += labeled
        for e in by_unit.get(unit_key, []):
            row["labels_by_provenance"][provenance.classify(unit_key, e.annotator_id).value] += 1
        if dimension is Dimension.NUMERICAL_CORRECTNESS:
            basis = value_basis(ctx, ledger, provenance, unit_key)
            if basis is not None:
                values[role].setdefault(basis, []).append(unit_key)
        reason = exclusion_reason(q, dimension)
        if reason is not None:
            row["excluded_units"].setdefault(reason.value, []).append(unit_key)
            row["labeled_excluded_units"] += labeled
            continue
        row["eligible_units"] += 1
        if not labeled:
            row["missing_units"] += 1
            continue
        unscored = _unselected_reason(provenance, unit_key, by_unit[unit_key])
        if unscored is None and unit_key not in references:
            unscored = UnscoredReason.INVALID
        elif unscored is None and references[unit_key][0] in ag.NON_SUBSTANTIVE:
            unscored = UnscoredReason.NON_SUBSTANTIVE
        if unscored is None:
            row["scored_units"] += 1
        else:
            row["unscored_labeled_units"][unscored.value] += 1
    return an.ensure_public(
        {
            "scoring_policy_id": scoring_policy_id(),
            "provenance_manifest_id": provenance.provenance_manifest_id,
            "allocation_manifest_id": allocation.manifest_id,
            "run_id": ctx.run.run_id,
            "partitions": {
                role.value: {
                    "questions": len(allocation.questions(role)),
                    "dimensions": {
                        d.value: {
                            k: dict(sorted(v.items())) if isinstance(v, Counter) else v
                            for k, v in row.items()
                        }
                        for d, row in dims.items()
                    },
                    # values the checker settles (no judge job), by what they rest on
                    "deterministic_values": dict(sorted(values[role].items())),
                }
                for role, dims in rows.items()
            },
            "model_output_failures": list(allocation.excluded),
            # e.g. subclaim units: labelled, but not part of the planned population
            "labeled_units_outside_plan": len(set(by_unit) - set(planned)),
        }
    )
