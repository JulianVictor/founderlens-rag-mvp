"""How human labels were produced: a committed, identifiers-only manifest (protocol §23).

The annotation ledger records *who* decided a unit, not whether AI helped. This manifest
adds that, without touching the ledger: one record per ``(run, question, annotator)`` and,
only where needed, explicit per-unit overrides. It holds identifiers and codes, never a
label, rationale, question, answer or passage, and is committed under
``evaluation/provenance/<run_id>.json``.

A classification describes how the labels were first produced. Records are keyed by
reviewer and question, so a later revision or confirmation by the same reviewer keeps it:
an assisted label never becomes independent by being confirmed.

:meth:`ProvenanceManifest.classify` fails closed. No record, contradictory records,
contradictory overrides, or an override that claims more independence than its record
all give ``unknown``. A malformed, edited or foreign manifest is refused outright.
The classifications are statements by people; nothing here can verify them.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from enum import StrEnum
from pathlib import Path
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from founderlens.config import Settings
from founderlens.evaluation import annotation as an
from founderlens.evaluation import partition as pt
from founderlens.evaluation.judgments import Dimension

PROVENANCE_SCHEMA_VERSION: Final = 1
MANIFEST_SUBDIR: Final = "provenance"
_UNIT_KEY: Final = (
    r"^(judgment:dev-\d{3}/[a-z0-9:/_E-]{1,120}#[a-z_]{1,40}"
    r"|fact:dev-\d{3}-f\d+|assoc:dev-\d{3}/claim:\d+/value:\d+)$"
)
_QUESTION: Final = re.compile(r"(?:judgment|fact|assoc):(dev-\d{3})(?=[/-])")
_MODEL: Final = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)


class ProvenanceError(an.AnnotationError):
    """The provenance manifest is missing, malformed or foreign. Codes and IDs only."""


class Classification(StrEnum):
    ASSISTED = "assisted"
    UNASSISTED = "unassisted"
    BLIND = "blind"
    UNKNOWN = "unknown"


DEFINITIONS: Final[dict[str, str]] = {
    Classification.ASSISTED.value: "AI suggested labels, evidence spans or rationales, or judge "
    "output was seen, even if a human reviewed or later confirmed the result",
    Classification.UNASSISTED.value: "no AI suggestion or judge output was seen, but an existing "
    "annotation of the question was or may have been",
    Classification.BLIND.value: "no AI suggestion, judge output or existing annotation of the "
    "question was seen, the reviewer's own earlier assisted work included",
    Classification.UNKNOWN.value: "not recorded, contradictory or uncertain",
}

# An override may lower a record's rank or keep it, never raise it.
INDEPENDENCE_RANK: Final = {
    Classification.BLIND: 2,
    Classification.UNASSISTED: 1,
    Classification.ASSISTED: 0,
    Classification.UNKNOWN: 0,
}


class OverrideReason(StrEnum):
    AI_ASSISTANCE_ON_UNIT = "ai_assistance_on_unit"
    SAW_OTHER_REVIEW = "saw_other_review"
    PROVENANCE_UNCERTAIN = "provenance_uncertain"


_REASON_CLASS: Final = {
    OverrideReason.AI_ASSISTANCE_ON_UNIT: Classification.ASSISTED,
    OverrideReason.SAW_OTHER_REVIEW: Classification.UNASSISTED,
    OverrideReason.PROVENANCE_UNCERTAIN: Classification.UNKNOWN,
}
Basis = Literal["owner_statement", "reviewer_statement"]


class ProvenanceRecord(BaseModel):
    """The default for every label of one annotator on one question of the run."""

    model_config = _MODEL
    question_id: str = Field(pattern=an.QUESTION_PATTERN)  # held-out IDs cannot be named
    annotator_id: str = Field(pattern=an.ANNOTATOR_PATTERN)
    classification: Classification
    basis: Basis


class ProvenanceOverride(BaseModel):
    """An explicit exception for one judgment, reference fact or association."""

    model_config = _MODEL
    unit_key: str = Field(pattern=_UNIT_KEY)
    annotator_id: str = Field(pattern=an.ANNOTATOR_PATTERN)
    classification: Classification
    basis: Basis
    reason: OverrideReason

    @model_validator(mode="after")
    def _reason_fits(self) -> ProvenanceOverride:
        if _REASON_CLASS[self.reason] is not self.classification:
            raise ValueError("the override reason does not fit its classification")
        return self


def question_of(unit_key: str) -> str:
    """The question of a judgment, reference-fact or association unit key."""
    match = _QUESTION.match(unit_key)
    if match is None:
        raise ProvenanceError(["unit key names no judgment, reference fact or association"])
    return match.group(1)


def association_key(value_unit_key: str) -> str:
    """The association unit of a ``numerical_correctness`` value unit."""
    unit = value_unit_key.removeprefix("judgment:").split("#", 1)[0]
    return f"assoc:{unit.rsplit('/aspect:', 1)[0]}"


def classifiable_units(ctx: an.AnnotationContext) -> set[str]:
    """Every unit key an override may name."""
    judgments = an.template_judgment_units(ctx)
    values = [u for u in judgments if u.endswith(f"#{Dimension.NUMERICAL_CORRECTNESS.value}")]
    facts = [f for q in ctx.run.questions if q.eligible for f in q.required_fact_ids]
    return {*judgments, *map(association_key, values), *(f"fact:{f}" for f in facts)}


class ProvenanceManifest(BaseModel):
    model_config = _MODEL
    provenance_schema_version: Literal[1]
    source_run_id: str = Field(pattern=an.RUN_PATTERN)
    allocation_manifest_id: str = Field(pattern=r"^[0-9a-f]{12}$")
    records: tuple[ProvenanceRecord, ...]
    overrides: tuple[ProvenanceOverride, ...] = ()
    provenance_manifest_id: str = Field(pattern=r"^[0-9a-f]{12}$")

    def classify(self, unit_key: str, annotator_id: str) -> Classification:
        """How ``annotator_id`` produced its entry for one unit (fails closed)."""
        question_id = question_of(unit_key)
        defaults = {
            r.classification
            for r in self.records
            if (r.question_id, r.annotator_id) == (question_id, annotator_id)
        }
        if len(defaults) != 1:
            return Classification.UNKNOWN  # missing or contradictory
        (default,) = defaults
        overrides = {
            o.classification
            for o in self.overrides
            if (o.unit_key, o.annotator_id) == (unit_key, annotator_id)
        }
        if not overrides:
            return default
        if len(overrides) != 1:
            return Classification.UNKNOWN
        (override,) = overrides
        if INDEPENDENCE_RANK[override] > INDEPENDENCE_RANK[default]:
            return Classification.UNKNOWN
        return override


def manifest_id(body: dict[str, Any]) -> str:
    """Content ID of a manifest body; independent of record order, key order and layout."""
    canonical = {k: v for k, v in body.items() if k != "provenance_manifest_id"}
    for name in ("records", "overrides"):
        canonical[name] = sorted(canonical.get(name, []), key=an.digest)
    return an.digest(canonical)[:12]


def build_manifest(
    allocation: pt.PartitionManifest,
    records: Iterable[ProvenanceRecord],
    overrides: Iterable[ProvenanceOverride] = (),
) -> dict[str, Any]:
    """The JSON content of a manifest for ``allocation``'s run, with its content ID."""
    body: dict[str, Any] = {
        "provenance_schema_version": PROVENANCE_SCHEMA_VERSION,
        "source_run_id": allocation.source_run_id,
        "allocation_manifest_id": allocation.manifest_id,
        "records": [r.model_dump(mode="json") for r in records],
        "overrides": [o.model_dump(mode="json") for o in overrides],
    }
    return {**body, "provenance_manifest_id": manifest_id(body)}


def verify_manifest(
    ctx: an.AnnotationContext, allocation: pt.PartitionManifest, data: object
) -> ProvenanceManifest:
    """Refuse a manifest that is malformed, edited, or not about this run and allocation."""
    try:
        manifest = ProvenanceManifest.model_validate(data)
    except ValidationError:
        raise ProvenanceError(["provenance manifest does not match its schema"]) from None
    problems = []
    if manifest_id(manifest.model_dump(mode="json")) != manifest.provenance_manifest_id:
        problems.append("provenance manifest content digest does not match (edited or corrupted)")
    if not ctx.run.run_id == allocation.source_run_id == manifest.source_run_id:
        problems.append("provenance manifest belongs to another generation run")
    if manifest.allocation_manifest_id != allocation.manifest_id:
        problems.append("provenance manifest names another partition allocation")
    for r in manifest.records:
        if allocation.role_of(r.question_id) is None:
            problems.append(f"{r.question_id}: provenance for a question outside the allocation")
    if manifest.overrides:
        # a mistyped unit key would otherwise be ignored and leave the default in force
        units = classifiable_units(ctx)
        if any(o.unit_key not in units for o in manifest.overrides):
            problems.append("provenance override names an unknown unit")
    if problems:
        raise ProvenanceError(problems)
    return manifest


def manifest_path(settings: Settings, run_id: str) -> Path:
    an.annotation_paths(settings, run_id)  # validates the run ID
    return settings.evaluation_dir / MANIFEST_SUBDIR / f"{run_id}.json"


def load_manifest(
    settings: Settings, ctx: an.AnnotationContext, allocation: pt.PartitionManifest
) -> ProvenanceManifest:
    """The committed provenance manifest of ``ctx``'s run, verified."""
    try:
        data = json.loads(manifest_path(settings, ctx.run.run_id).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        raise ProvenanceError(
            ["no readable provenance manifest for this run (fail closed)"]
        ) from None
    return verify_manifest(ctx, allocation, data)
