"""Eligibility-aware agreement reports: read-only, offline, public-safe (protocol §24).

This module applies the scoring policy to records that already exist. It sits after the
frozen judge and agreement modules, uses them as they are, and writes no file:

* **Selection comes first.** One blind reference per unit is selected from provenance, and
  ineligible units are set aside, before any pair reaches the frozen agreement module.
* **Comparisons stay apart.** The judge against the selected blind reference is the only
  headline. Judge against assisted labels, assisted against blind reviewers, and blind
  against blind reviewers are separate populations; reviewers are never pooled.
* **Nothing is filled in.** Without a blind reference or a judge label the headline is
  ``unavailable`` with a reason. Statistics and their warnings are the frozen module's own.
* **Exclusions are disclosed.** Every comparison also shows its warnings as they were
  before policy exclusions, so leaving units out cannot hide a ``low_primary_share``.

A report is identified by its inputs (:func:`build_report`), not by when it was made. The
unfiltered report of :mod:`founderlens.evaluation.agreement` stays available, unchanged.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final

from founderlens.config import ConfigError, load_settings
from founderlens.evaluation import agreement as ag
from founderlens.evaluation import annotation as an
from founderlens.evaluation import generation_eval as ge
from founderlens.evaluation import judge as jd
from founderlens.evaluation import judging_input as ji
from founderlens.evaluation import partition as pt
from founderlens.evaluation import provenance as pv
from founderlens.evaluation import scoring as sc
from founderlens.evaluation.benchmark import EvaluationError
from founderlens.evaluation.judgments import Judgment, Role
from founderlens.evaluation.provenance import Classification
from founderlens.retrieval.schema import RetrievalError

REPORT_VERSION: Final = 1
LABELED: Final = "labeled"
SETTLED: Final = "settled_without_judge"
NO_RUN: Final = "no_judge_run"
ASSISTED_BLIND: Final = sc.comparison_group(Classification.ASSISTED, Classification.BLIND)
_RECORDS_NAME: Final = re.compile(r"(judge-live-[A-Za-z0-9-]+)\.records\.jsonl")


# --------------------------------------------------------------------------- #
# Judge records
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class JudgeRun:
    """One re-validated live judge run. Private: records hold judge rationales."""

    run_id: str
    partition: Role
    records: tuple[Mapping[str, Any], ...]
    summary: Mapping[str, Any]

    @property
    def snapshot(self) -> str:
        """Digest of the sealed records, in order."""
        return an.digest([r["record_sha256"] for r in self.records])


def load_judge_run(
    ctx: an.AnnotationContext,
    ledger: an.Ledger,
    allocation: pt.PartitionManifest,
    records_path: Path,
) -> JudgeRun:
    """Read one run through the judge's own replay; mock or altered runs are refused."""
    match = _RECORDS_NAME.fullmatch(records_path.name)
    if match is None:
        raise sc.ScoringError(["only the records file of a live judge run can be reported"])
    run_id = match.group(1)
    summary_path = records_path.with_name(f"{run_id}.json")
    if not records_path.is_file():
        raise sc.ScoringError(["the judge records file does not exist"])
    try:
        summary = jd.replay(ctx, ledger, records_path, summary_path, allocation)
        partition = Role(summary["partition"])
    except (KeyError, TypeError, AttributeError, ValueError):
        raise sc.ScoringError(["the judge run summary or records are malformed"]) from None
    if summary["judge_run_id"] != run_id or summary["mode"] != "live":
        raise sc.ScoringError(["the judge run summary does not match its records file"])
    if not summary["equivalent_to_original"]:
        raise sc.ScoringError(["the judge run summary does not follow from its records"])
    return JudgeRun(run_id, partition, tuple(jd.read_records(records_path)), summary)


def _judge_states(
    ctx: an.AnnotationContext,
    ledger: an.Ledger,
    allocation: pt.PartitionManifest,
    role: Role,
    run: JudgeRun | None,
) -> dict[str, str]:
    """Where the judge stands on each planned job: labelled, or why not.

    Units missing here have no job: the deterministic checker settled them.
    """
    records = {} if run is None else {str(r["batch_id"]): r for r in run.records}
    valid = [Judgment.model_validate(j) for r in records.values() for j in r["judgments"]]
    judged = {f"judgment:{j.unit_id}#{j.dimension.value}" for j in valid}
    states = {}
    for batch in jd.plan_jobs(ctx, ledger, role, manifest=allocation).batches:
        record = records.get(batch.batch_id)
        for job in batch.jobs:
            key = f"judgment:{job.unit_id}#{job.dimension.value}"
            if run is None:
                state = NO_RUN
            elif record is None:
                state = "no_record"
            elif record["failure"] is not None:
                state = f"{record['outcome']}:{record['failure']['category']}"
            elif key in judged:
                state = LABELED
            else:
                state = "no_judgment"
            states[key] = state
    return states


# --------------------------------------------------------------------------- #
# Comparisons
# --------------------------------------------------------------------------- #


def _status(analysis: Mapping[str, Any]) -> str:
    """How far the frozen module's own requirements were met for one dimension."""
    if analysis["cohen_kappa"]["value"] is None:
        return "undefined"
    if analysis["bootstrap_kappa"]["status"] != "estimated":
        return "descriptive_only"  # a point value without an interval
    return "estimated"


def _compare(
    selected: Sequence[ag.Pair],
    excluded: Mapping[sc.ExclusionReason, Sequence[ag.Pair]],
    eligible: Mapping[str, int],
    planned: Mapping[str, int],
) -> dict[str, Any]:
    """The frozen analysis of the eligible pairs, and what the exclusions left out."""
    analysis = ag.analyze_population(selected, eligible)
    for row in analysis["dimensions"].values():
        row["status"] = _status(row)
    everything = [*selected, *(p for pairs in excluded.values() for p in pairs)]
    before = ag.analyze_population(everything, planned)["dimensions"]
    exclusions: dict[str, dict[str, Any]] = {}
    for reason, pairs in excluded.items():
        for p in pairs:
            d = p.dimension.value
            row = exclusions.setdefault(
                d,
                {
                    "excluded_pairs": Counter(),
                    "before_exclusions": {
                        k: before[d][k]
                        for k in ("paired_units", "primary_pairs", "primary_share", "warnings")
                    },
                },
            )
            row["excluded_pairs"][reason.value] += 1
    return {
        "eligible_pairs": len(selected),
        **analysis,
        "policy_exclusions": {
            d: {**row, "excluded_pairs": dict(sorted(row["excluded_pairs"].items()))}
            for d, row in sorted(exclusions.items())
        },
    }


def _group(use: str, populations: Mapping[str, Any], reason: str) -> dict[str, Any]:
    """Populations of one comparison, one per reviewer or reviewer pair, never pooled."""
    available = any(p["eligible_pairs"] for p in populations.values())
    return {
        "use": use,
        "status": "available" if available else "unavailable",
        "reason": None if available else reason,
        "populations": dict(sorted(populations.items())),
    }


def _judge_comparison(
    ctx: an.AnnotationContext,
    view: an.Ledger,
    provenance: pv.ProvenanceManifest,
    run: JudgeRun | None,
) -> sc.PairSelection:
    """Judge pairs of one already selected view, so ``excluded`` belongs to it alone."""
    outputs = [] if run is None else jd.judge_outputs(run.records)
    selections = sc.human_judge_selection(ctx, view, provenance, outputs)
    return selections.get(jd.judge_config_id(), sc.PairSelection((), {}, {}))


def _reviewer_view(view: an.Ledger, annotator_id: str) -> an.Ledger:
    """One reviewer's entries. Two assisted reviewers who differ would otherwise become a
    dispute in the frozen module, which keeps only the units where they agree."""
    return an.Ledger(
        tuple(
            e
            for e in view.entries
            if e.entry_type == "decomposition" or e.annotator_id == annotator_id
        )
    )


def _blind_second(pair: ag.Pair, provenance: pv.ProvenanceManifest) -> ag.Pair:
    """``pair`` with the assisted label first, whatever the order of the pseudonyms."""
    first = provenance.classify(pair.unit_key, pair.reviewers[0])
    if first is not Classification.BLIND:
        return pair
    a, b = pair.reviewers
    return replace(pair, reference=pair.compared, compared=pair.reference, reviewers=(b, a))


def _human_groups(
    ctx: an.AnnotationContext,
    ledger: an.Ledger,
    provenance: pv.ProvenanceManifest,
    role: Role,
    planned_units: Iterable[str],
) -> tuple[dict[str, dict[str, sc.PairSelection]], int]:
    """Per provenance group and reviewer pair, the planned units both reviewed."""
    planned = set(planned_units)
    outside = 0
    groups: dict[str, dict[str, list[ag.Pair]]] = {}
    for reviewers, pairs in ag.human_human_pairs(ctx, ledger).by_reviewer_pair.items():
        for p in pairs:
            if p.partition != role.value:
                continue
            if p.unit_key not in planned:  # e.g. a subclaim: not in the scored population
                outside += 1
                continue
            group = sc.comparison_group(*(provenance.classify(p.unit_key, r) for r in p.reviewers))
            if group == ASSISTED_BLIND:
                p = _blind_second(p, provenance)
            by_pair = groups.setdefault(group, {})
            by_pair.setdefault(ag.reviewer_pair_id(reviewers), []).append(p)
    return {
        group: {
            name: sc.human_human_selection(ctx, provenance, pairs)
            for name, pairs in sorted(by_pair.items())
        }
        for group, by_pair in sorted(groups.items())
    }, outside


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


def _headline_reason(
    eligible: int, references: int, pairs: int, run: JudgeRun | None
) -> str | None:
    """Why a dimension has no headline figure. Depends on what exists, never on a label."""
    if not eligible:
        return "no_eligible_units"
    if not references:
        return "no_independent_reference"
    if run is None:
        return NO_RUN
    return None if pairs else "no_judge_label_on_reference_units"


def _partition(
    ctx: an.AnnotationContext,
    ledger: an.Ledger,
    allocation: pt.PartitionManifest,
    provenance: pv.ProvenanceManifest,
    role: Role,
    run: JudgeRun | None,
    accounting: Mapping[str, Any],
) -> dict[str, Any]:
    rows = accounting["dimensions"]
    eligible = {d: row["eligible_units"] for d, row in rows.items()}
    planned = {d: row["planned_units"] for d, row in rows.items()}
    units = [
        u for u in an.template_judgment_units(ctx) if allocation.role_of(pv.question_of(u)) is role
    ]
    excluded_units = {
        u for row in rows.values() for us in row["excluded_units"].values() for u in us
    }
    states = _judge_states(ctx, ledger, allocation, role, run)
    views = sc.reference_views(ledger, provenance)
    references, _ = ag.human_references(ctx, views[sc.INDEPENDENT])
    headline = _judge_comparison(ctx, views[sc.INDEPENDENT], provenance, run)
    compared = _compare(headline.headline, headline.excluded, eligible, planned)

    dimensions: dict[str, dict[str, Any]] = {}
    for d, row in rows.items():
        mine = [u for u in units if u.endswith(f"#{d}")]
        scored_from = [u for u in mine if u not in excluded_units]
        judge = Counter(states.get(u, SETTLED) for u in scored_from)
        paired = sum(p.dimension.value == d for p in headline.headline)
        reference_units = sum(u in references for u in scored_from)
        reason = _headline_reason(row["eligible_units"], reference_units, paired, run)
        analysis = compared["dimensions"].get(d)
        dimensions[d] = {
            "planned_units": row["planned_units"],
            "eligible_units": row["eligible_units"],
            "excluded_units": row["excluded_units"],
            "human_labeled_units": row["labeled_units"],
            "human_labeled_excluded_units": row["labeled_excluded_units"],
            "human_labels_by_provenance": row["labels_by_provenance"],
            "independent_reference_units": reference_units,
            "unscored_labeled_units": row["unscored_labeled_units"],
            "judge_labeled_units": sum(states.get(u) == LABELED for u in mine),
            "judge_labeled_excluded_units": sum(
                states.get(u) == LABELED for u in mine if u in excluded_units
            ),
            "settled_without_judge": judge.pop(SETTLED, 0),
            # eligible units only; a failed or absent judge outcome is never a label
            "missing_units": {
                "human_label": row["missing_units"],
                "judge_label": {k: n for k, n in sorted(judge.items()) if k != LABELED},
            },
            "valid_paired_units": paired,
            "scored_units": row["scored_units"],  # policy term: a usable blind reference
            "headline": {
                "status": "unavailable" if analysis is None else analysis["status"],
                "reason": reason,
            },
        }

    assisted = views[Classification.ASSISTED.value]
    diagnostic = {}
    for name in sorted({e.annotator_id for e in assisted.active("judgment")}):
        chosen = _judge_comparison(ctx, _reviewer_view(assisted, name), provenance, run)
        pairs = chosen.disclosed.get(Classification.ASSISTED.value, ())
        if pairs or chosen.excluded:
            diagnostic[an.digest(["reviewer", name])[:12]] = _compare(
                pairs, chosen.excluded, eligible, planned
            )
    human, outside = _human_groups(ctx, ledger, provenance, role, units)

    def human_group(group: str) -> dict[str, Any]:
        return {
            name: _compare(
                s.headline if group == sc.INDEPENDENT_PAIR else s.disclosed.get(group, ()),
                s.excluded,
                eligible,
                planned,
            )
            for name, s in human.get(group, {}).items()
        }

    reasons = sorted({str(r["headline"]["reason"]) for r in dimensions.values()} - {"None"})
    if not any(allocation.role_of(e.question_id) is role for e in assisted.active("judgment")):
        no_diagnostic = "no_assisted_labels"
    else:
        no_diagnostic = NO_RUN if run is None else "no_judge_label_on_eligible_assisted_units"
    return {
        "questions": accounting["questions"],
        "judge_run": None
        if run is None
        else {
            "judge_run_id": run.run_id,
            **{
                k: run.summary[k]
                for k in ("completion_state", "missing_records", "outcomes", "failures")
            },
        },
        "dimensions": dimensions,
        # values the checker settled, by what they rest on; only "independent" is ground truth
        "deterministic_values": {
            "independent": accounting["deterministic_values"].get(sc.INDEPENDENT, []),
            "not_independent": {
                k: v for k, v in accounting["deterministic_values"].items() if k != sc.INDEPENDENT
            },
        },
        "comparisons": {
            "judge_versus_independent_reference": {
                "use": "headline",
                "status": "available" if headline.headline else "unavailable",
                "unavailable_reasons": reasons,
                **compared,
            },
            "judge_versus_assisted_reference": _group("diagnostic_only", diagnostic, no_diagnostic),
            "assisted_versus_blind_reviewer": _group(
                "assistance_effect",
                human_group(ASSISTED_BLIND),
                "no_eligible_units_reviewed_both_ways",
            ),
            "independent_human_versus_human": _group(
                "human_agreement",
                human_group(sc.INDEPENDENT_PAIR),
                "no_eligible_units_with_two_blind_labels",
            ),
        },
        # pairs in no comparison above, e.g. with an unknown or unassisted reviewer
        "other_human_pairs": {
            group: sum(
                len(s.headline)
                + sum(map(len, s.disclosed.values()))
                + sum(map(len, s.excluded.values()))
                for s in by_pair.values()
            )
            for group, by_pair in human.items()
            if group not in (ASSISTED_BLIND, sc.INDEPENDENT_PAIR)
        },
        "human_pairs_outside_plan": outside,
    }


def _runs_by_role(runs: Sequence[JudgeRun], roles: Sequence[Role]) -> dict[Role, JudgeRun]:
    by_role = {r.partition: r for r in runs}
    if len(by_role) != len(runs):
        raise sc.ScoringError(["at most one judge run per partition can be reported"])
    if not set(by_role) <= set(roles):
        raise sc.ScoringError(["a judge run belongs to a partition that is not reported"])
    return by_role


def report_identity(
    ctx: an.AnnotationContext,
    ledger: an.Ledger,
    allocation: pt.PartitionManifest,
    provenance: pv.ProvenanceManifest,
    roles: Sequence[Role],
    runs: Mapping[Role, JudgeRun],
) -> dict[str, Any]:
    """Everything a report depends on, by content. No time, path or machine."""
    return {
        "report_version": REPORT_VERSION,
        "scoring_policy_id": sc.scoring_policy_id(),
        "provenance_manifest_id": provenance.provenance_manifest_id,
        "allocation_manifest_id": allocation.manifest_id,
        "partition_policy_id": allocation.policy_id,
        "source_run_id": ctx.run.run_id,
        "source_records_sha256": an.digest(
            sorted([q.question_id, q.record_sha256] for q in ctx.run.questions)
        ),
        "ledger_sha256": an.digest([e.model_dump(mode="json") for e in ledger.entries]),
        "ledger_entries": len(ledger.entries),
        "judge_records": {
            role.value: None
            if role not in runs
            else {"judge_run_id": runs[role].run_id, "records_sha256": runs[role].snapshot}
            for role in roles
        },
        "frozen": dict(jd._identities()),
        "parameters": {"partitions": [r.value for r in roles]},
    }


def build_report(
    ctx: an.AnnotationContext,
    ledger: an.Ledger,
    allocation: pt.PartitionManifest,
    provenance: pv.ProvenanceManifest,
    runs: Sequence[JudgeRun] = (),
    partitions: Iterable[Role] = tuple(Role),
) -> dict[str, Any]:
    """The public report. ``report_id`` is the digest of ``identity`` (its inputs) and
    ``content_id`` that of everything else, so a repeated run must give both again."""
    wanted = set(partitions)
    roles = [r for r in Role if r in wanted]
    by_role = _runs_by_role(runs, roles)
    accounting = sc.account(ctx, ledger, allocation, provenance)  # also checks the inputs
    identity = report_identity(ctx, ledger, allocation, provenance, roles, by_role)
    outputs = [
        j for role in roles if role in by_role for j in jd.judge_outputs(by_role[role].records)
    ]
    unfiltered, _ = ag.build_report(ctx, ledger, outputs)
    names = {role.value for role in roles}
    populations = {
        name: p for name, p in unfiltered["populations"].items() if p["partition"] in names
    }
    content = {
        "partitions": {
            role.value: _partition(
                ctx,
                ledger,
                allocation,
                provenance,
                role,
                by_role.get(role),
                accounting["partitions"][role.value],
            )
            for role in roles
        },
        "model_output_failures": accounting["model_output_failures"],
        "unfiltered_agreement": {
            "note": "a separate report over every paired unit; no policy applied",
            "module": "founderlens.evaluation.agreement",
            "report_id": unfiltered["report_id"],
            "paired_units": {name: p["paired_units"] for name, p in sorted(populations.items())},
            "low_primary_share": sorted(
                f"{name}/{d}"
                for name, p in populations.items()
                for d, row in p["dimensions"].items()
                if "low_primary_share" in row["warnings"]
            ),
        },
        "interpretation": "agreement is rater consistency, not factual truth",
    }
    return an.ensure_public(
        {
            "report_id": an.digest(identity)[:12],
            "content_id": an.digest(content)[:12],
            "identity": identity,
            **content,
        }
    )


# --------------------------------------------------------------------------- #
# Inspection
# --------------------------------------------------------------------------- #


def status(report: Mapping[str, Any]) -> dict[str, Any]:
    """Counts and headline availability of a report, without statistics or unit lists."""
    return an.ensure_public(
        {
            "report_id": report["report_id"],
            "scoring_policy_id": report["identity"]["scoring_policy_id"],
            "partitions": {
                role: {
                    "questions": part["questions"],
                    "judge_run": part["judge_run"],
                    "dimensions": {
                        d: {
                            **{k: v for k, v in row.items() if k != "excluded_units"},
                            "excluded_units": {
                                reason: len(units)
                                for reason, units in row["excluded_units"].items()
                            },
                        }
                        for d, row in part["dimensions"].items()
                    },
                    "comparisons": {k: c["status"] for k, c in part["comparisons"].items()},
                }
                for role, part in report["partitions"].items()
            },
        }
    )


def provenance_coverage(
    ctx: an.AnnotationContext,
    ledger: an.Ledger,
    allocation: pt.PartitionManifest,
    provenance: pv.ProvenanceManifest,
    partitions: Iterable[Role] = tuple(Role),
) -> dict[str, Any]:
    """How far labels and reference facts have recorded provenance (counts, no names)."""
    accounting = sc.account(ctx, ledger, allocation, provenance)
    wanted = set(partitions)
    recorded = {(r.question_id, r.annotator_id) for r in provenance.records}
    out: dict[str, Any] = {}
    for role in (r for r in Role if r in wanted):
        questions = set(allocation.questions(role))
        entries = [
            e
            for kind in ("judgment", "reference_fact", "fact_association")
            for e in ledger.active(kind)
            if e.question_id in questions
        ]
        by_type: dict[str, Counter[str]] = {}
        blind: dict[str, int] = Counter()
        for e in entries:
            found = provenance.classify(e.unit_key, e.annotator_id)
            by_type.setdefault(e.entry_type, Counter())[found.value] += 1
            if e.entry_type == "judgment" and found is Classification.BLIND and not e.adjudication:
                blind[e.unit_key] += 1
        part = accounting["partitions"][role.value]
        out[role.value] = {
            "questions": len(questions),
            "questions_with_entries": len({e.question_id for e in entries}),
            "entries": len(entries),
            "entries_without_record": sum(
                (e.question_id, e.annotator_id) not in recorded for e in entries
            ),
            "entries_by_classification": {
                kind: dict(sorted(c.items())) for kind, c in sorted(by_type.items())
            },
            "records_by_classification": dict(
                sorted(
                    Counter(
                        r.classification.value
                        for r in provenance.records
                        if r.question_id in questions
                    ).items()
                )
            ),
            "units_with_blind_label": len(blind),
            "units_with_several_blind_labels": sum(n > 1 for n in blind.values()),
            "unscored_labeled_units": dict(
                sorted(
                    sum(
                        (Counter(r["unscored_labeled_units"]) for r in part["dimensions"].values()),
                        Counter(),
                    ).items()
                )
            ),
            "scored_units": sum(r["scored_units"] for r in part["dimensions"].values()),
            "deterministic_values": {k: len(v) for k, v in part["deterministic_values"].items()},
        }
    return an.ensure_public(
        {
            "scoring_policy_id": sc.scoring_policy_id(),
            "provenance_manifest_id": provenance.provenance_manifest_id,
            "allocation_manifest_id": allocation.manifest_id,
            "run_id": ctx.run.run_id,
            "overrides": len(provenance.overrides),
            "reviewer_order_fixed": bool(
                sc.SCORING_POLICY["reference_selection"]["reviewer_order"]
            ),
            "partitions": out,
        }
    )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m founderlens.evaluation.scoring_report",
        description="Agreement under the scoring policy: offline, read-only, prints to stdout.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("report", "status", "provenance"):
        p = sub.add_parser(name)
        p.add_argument("--run", required=True)
        p.add_argument("--project-root", default=None)
        p.add_argument(
            "--partition",
            choices=[r.value for r in Role],
            default=None,
            help="defaults to both, reported separately",
        )
        if name != "provenance":
            p.add_argument(
                "--records",
                action="append",
                default=[],
                help="records file of a live judge run; at most one per partition",
            )
    args = parser.parse_args(argv)
    try:
        settings = load_settings(args.project_root)
        ctx = an.load_context(settings, args.run)
        ledger = an.load_ledger(an.annotation_paths(settings, args.run).ledger)
        allocation = pt.load_manifest(settings, ctx)
        provenance = pv.load_manifest(settings, ctx, allocation)
        roles = tuple(Role) if args.partition is None else (Role(args.partition),)
        if args.command == "provenance":
            output = provenance_coverage(ctx, ledger, allocation, provenance, roles)
        else:
            runs = [load_judge_run(ctx, ledger, allocation, Path(p)) for p in args.records]
            output = build_report(ctx, ledger, allocation, provenance, runs, roles)
            if args.command == "status":
                output = status(output)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except (
        an.AnnotationError,
        ag.AgreementError,
        ji.JudgingInputError,
        ge.EvaluationRunError,
        EvaluationError,
        RetrievalError,
        OSError,
    ) as exc:
        print(f"Scoring {args.command} FAILED: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
