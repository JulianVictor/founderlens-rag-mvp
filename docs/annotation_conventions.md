# Annotation conventions for Rubric v1 (Stage 6, Commit 7.6B)

How reviewers apply Rubric v1 (`e8b840e4f4af`) to the frozen development run
`live-20261124T045739024562Z-8665d379`, and which labels count in later scores.
The project owner set the policy direction (D1–D7) after the four-question
pilot and before any judge run.

This is documentation only. It changes no rubric, schema, judge prompt or
configuration (`0a8a9b3b27c7`), agreement configuration (`6f37129cddc2`),
allocation (`d3b06dedd4f0`), worksheet, ledger entry or generation record. No
code enforces section 2.

**Update (Commit 7.6C-1).** Section 3 is now implemented by
`founderlens.evaluation.scoring` (policy `3829a2d6cd10`, protocol §23), and section 5
is recorded in `evaluation/provenance/<run_id>.json`. A blind reviewer's label on a pilot
question can be the independent reference; the assisted label stays a disclosed
comparison. Elsewhere in this document,
statements that no code implements S1–S3 describe the 7.6B commit.

## How to read this document

| Tag | Category | Meaning |
|---|---|---|
| **H** | Historical behaviour | What the frozen rubric, protocol and code already say or do. Described, not changed. |
| **I** | Interpretive convention | How a reviewer chooses among existing labels where the rubric is silent. Binds reviewers, not the judge. |
| **S** | Prospective scoring policy | Which existing labels count in a future reported score. Does not change what is labelled or judged. |
| **F** | Future versioned change | Would change code, the prompt or a population computed by code. Not made here; needs its own authorized commit and new identities. |

| Decision | Subject | Recorded as |
|---|---|---|
| D1 | Completeness without required facts | I1, S1, F1 |
| D2 | Relevance: which responses can be scored | I2, S2, F1 |
| D3 | Full versus partial citation support; reporting periods | I3, I4, F2 |
| D4 | Unspecified accounting basis | I5, F2 |
| D5 | Pilot provenance | section 5 |
| D6 | Independent review; assisted labels | S3, F3 |
| D7 | Written rationales | I7, F4 |

## 1. Historical behaviour (H)

- **H1. Completeness.** The rubric derives it from the factual correctness of
  the required facts and has no `not_applicable` label. Protocol §6.4 covers
  answerable questions. The templates and the judge plan still create a
  completeness unit for every eligible answer, including four with no required
  facts: `dev-020`, `dev-023`, `dev-024` (calibration) and `dev-022`
  (evaluation).
- **H2. Relevance.** Protocol §6.3 covers answerable, non-abstained answers. The
  templates and the judge plan still create a relevance unit for every eligible
  answer, including five abstentions: `dev-005`, `dev-020`, `dev-023`
  (calibration) and `dev-006`, `dev-022` (evaluation).
- **H3. `not_assessable`.** Every dimension allows it, with exactly one reason.
  `outside_rubric_scope` is an existing reason; the rubric does not define it
  further.
- **H4. Citation support.** Each cited chunk is judged alone, and evidence must
  come from that chunk. The rubric names `supports`, `partially_supports` and
  `does_not_support` but does not say where one ends and the next begins.
- **H5. Reporting periods.** "A document's primary reporting period does not
  describe every value on its pages." The judge receives the text of each
  evidence record without its document ID, page or period; human packets show
  the document ID and page.
- **H6. Financial basis.** `unverified` and `not_applicable` are both valid
  attribution labels and need no evidence. The rubric does not say when to use
  which.
- **H7. Reference facts.** A structured reference fact holds a quantity (money,
  percent, percentage points or ratio), so it cannot hold a date. Factual
  correctness also accepts `source_evidence`.
- **H8. Agreement statistics.** A pair with `not_assessable`, `not_applicable`
  or `unverified` on either side is left out of the primary statistics but
  counted and shown. A dimension whose primary share is below 0.8 is flagged
  `low_primary_share`.
- **H9. Provenance.** The ledger records `source: human` and a pseudonym. It has
  no field for AI assistance.
- **H10. Rationales.** Optional and private in the worksheet schema.

## 2. Interpretive conventions (I)

**I1. Completeness without required facts (D1).** When `required_fact_ids` is
empty, label completeness `not_assessable` with reason `outside_rubric_scope`.
Never use `complete` to mean "nothing was required". The test is the empty
list, not abstention: an abstention on an answerable question still has
required facts and gets a substantive completeness label.

**I2. Relevance (D2).** Relevance can be scored only when the question is
answerable **and** the response attempts an answer (`answered` or
`partially_answered`). Otherwise label it `not_assessable` with reason
`outside_rubric_scope`. There are two such cases:

- **The system abstained** (status `insufficient_evidence` or a local
  abstention), whether or not the question was answerable.
- **The system answered an unanswerable question**, as in `dev-024`.

Every other unit of these answers is still judged on its own. Abstention
appropriateness is assessed with `evidence_sufficiency`; `missed_abstention` is
the label for answering when the corpus cannot answer. For `dev-024`, assess
claim faithfulness, citation support, attribution and numerical correctness as
usual. It has no required facts and therefore **no `factual_correctness` unit**,
so the correctness of its content is assessed through the attribution and
numerical units.

The `dev-024` convention was suggested during an AI-assisted discussion and then
adopted by the project owner. A human label that applies it is not automatically
an independently produced annotation; record its provenance in section 5.

Use `outside_rubric_scope` only for I1 and I2, or another unit the dimension's
protocol definition does not cover. For a hard or uncertain unit, use the
specific reason, such as `evidence_unreadable` or `annotator_uncertain`.

**I3. Full and partial citation support (D3).** The material elements of a claim
are everything it asserts: value with unit, scale and currency; metric; company
and segment; reporting period; basis, if asserted; and any comparison.

- `supports`: the cited chunk alone establishes every material element.
- `partially_supports`: it establishes some of them and contradicts none.
- `does_not_support`: it establishes none, or contradicts one.

Wording may differ from the claim, and a correct rounding of a stated figure
counts. Evidence spans should cover every element relied on, including scale
and column headers.

**I4. Reporting periods (D3).** Equivalent descriptions of a period need not be
verbatim, but the cited chunk itself must support the equivalence. Document IDs,
filenames, titles outside the chunk, page numbers and outside knowledge of a
company's fiscal calendar do not establish it. For example, a chunk headed
"Third Quarter Fiscal 2025" that also says "third quarter ended October 27,
2024" establishes both names. A chunk that gives only the end date does not
establish the fiscal-year name.

**I5. Financial basis (D4).**

| Situation | Label |
|---|---|
| The claim asserts a basis and the evidence confirms it | `correct` |
| The claim asserts a basis and the evidence contradicts it | `incorrect` |
| The claim asserts a basis and the evidence does not settle it | `unverified` |
| Basis is material to the metric, but the claim does not specify one | normally `unverified`; never `not_applicable` by default |
| Basis is irrelevant (a date), or the metric is genuinely basis-invariant | `not_applicable` |

"Basis-invariant" is a conclusion about the metric. State the reason in the
rationale; silence in the claim is not a reason.

**I6. Dates and other non-numeric facts.** Use `reference_basis:
"source_evidence"` with at least one `reference_source` span, on one of the
fact's trusted pages, that states the fact. Leave its structured fact entry
`pending`, not `unresolved`, and create no numeric association. `dev-019-f1` and
`dev-019-f2` already follow this.

**I7. Written rationales (D7).** Every confirmed judgment and every revision
needs a short written rationale naming the deciding evidence or rule. A reviewer
checks this before import; the importer does not. Rationales stay private and
are never sent to the judge. None of the 48 pilot entries has one yet.

## 3. Prospective scoring policy (S)

These names let a report say which rule it used. The content-addressed identity is
the scoring policy ID in protocol §23. A change to a policy gets a new version.

**S1. `completeness-inclusion-v1` (D1).** Completeness scores include only
questions with at least one required fact: 8 calibration and 10 evaluation
answers. The other four judge jobs still run. Their outputs are kept and
counted as excluded, **whatever label the judge returns**.

**S2. `relevance-inclusion-v1` (D2).** Relevance scores include only answerable
questions whose response attempts an answer (I2, and §6.3's population): 7
calibration and 9 evaluation answers. The excluded judge jobs still run; their
outputs are kept and counted as excluded, **whatever label the judge returns**.

**S3. `assisted-reference-v1` (D6).** AI-assisted labels are a separately
disclosed group and are excluded from headline agreement with an independent
reference. This holds for human–judge agreement and for human–human agreement
where either label was assisted.

Every report that uses S1–S3 must name the policy and give the included and
excluded counts.

## 4. Future versioned changes (F), not made here

- **F1.** Apply S1 and S2 in code, or stop planning the excluded judge jobs.
- **F2.** Put I1–I5 into the judge's instructions. This changes the prompt and
  judge configuration identities.
- **F3.** Record assistance per entry and separate assisted labels in the
  agreement analysis.
- **F4.** Have the importer require a rationale.

## 5. Pilot provenance (D5)

All four pilot questions were **AI-assisted and human-reviewed**, as stated by
the project owner. They are not independently produced human ground truth.

| Question | In the ledger | Provenance |
|---|---|---|
| `dev-023` | 2 judgments | AI-assisted, human-reviewed |
| `dev-001` | 12 judgments, 1 reference fact, 1 association | AI-assisted, human-reviewed |
| `dev-017` | 13 judgments, 2 reference facts, 2 associations | AI-assisted, human-reviewed |
| `dev-019` | 15 judgments | AI-assisted, human-reviewed |

For `dev-001`, `dev-017` and `dev-019`, ChatGPT suggested labels and evidence
spans and completed the worksheets. The extent of assistance on `dev-023` is not
recorded in more detail. "Verified reference fact" is a ledger state; for the
pilot it means human-reviewed after AI assistance.

ChatGPT comes from the same provider as the generator and judge model
(`gpt-5.4-mini-2026-03-17`), so their errors may be correlated. Agreement between
the judge and these labels could overstate the judge's reliability.

**Independent review (D6, recommended).** A second person labels all four pilot
questions (43 judgment units) and some unassisted calibration questions. They
use a different pseudonym and no AI suggestions, and do not see existing
worksheets, the ledger, the pending reviews in section 6 or any judge output.

- On the pilot questions, comparing the two reviewers measures *assisted versus
  blind* agreement, not independent human–human agreement.
- Independent human–human agreement needs questions that both reviewers labelled
  without assistance.
- The owner has seen the pilot labels and cannot be their blind reviewer.
- The reviewer gets an extract of section 2 without its `dev-001` period example
  (I4), its `dev-024` case (I2) or its remark on `dev-019` (I6). Those passages
  hint at labels.

If no second reviewer is available, the pilot stays in the S3 group.

**AI influence after the pilot.** The analysis in section 6 and the drafting of
these conventions were also AI-assisted. A human decision made after reading them
is human-reviewed, not blind. Human–human agreement is *independent* only where
both reviewers labelled without AI suggestions and without seeing each other's
work.

## 6. Pending human reviews

No stored decision was changed. Each item is for a human reviewer to decide.
Changing a stored label needs a ledger revision that names the entry it
supersedes and a reason (for a convention, `rubric_clarification`).

| Unit | Stored | Status |
|---|---|---|
| `dev-023` completeness | none (worksheet `pending`) | **Pending human revision** under I1. This will be a first ledger entry, so it supersedes nothing. |
| `dev-023` relevance | `directly_answers` | **Pending human revision** under I2. The stored label conflicts with I2 until revised. |
| `dev-001` claim 1, E02 | `supports` | **Pending semantic review** under I3 and I4. |
| `dev-001` claim 1, E04 | `supports` | **Pending semantic review** under I3 and I4. |
| `dev-001` claim 1, basis | `not_applicable` | Candidate for review under I5: is revenue basis-invariant here? |
| `dev-017` claim 1, basis | `not_applicable` | Candidate for review under I5: is the basis of the growth rates material? |

The two `dev-019` basis labels concern dates, so `not_applicable` fits I5.

**What the two complete cited chunks establish.** The claim is that NVIDIA's
total revenue for the third quarter of fiscal 2025 (quarter ended October 27,
2024) was $35.1 billion.

| Element | E02 (page 1, `c0001`) | E04 (page 3, `c0004`) |
|---|---|---|
| Company | Named only in a later quotation | Stated in the heading |
| Metric: total revenue | **Not stated**: the chunk starts mid-sentence and never says "revenue" | Stated: revenue row of the consolidated income statement |
| Value and scale | Stated: $35.1 billion | Stated: 35,082, in millions |
| Quarter ended October 27, 2024 | Stated | Stated: three months ended |
| Third quarter | Stated | Not named; the nine-month column with the same end date implies it |
| Fiscal 2025 | **Not stated** | **Not stated** |

Under I3 and I4 as written, neither chunk establishes every element, so full
support is hard to defend for either; E02 is the weaker of the two. E04's stored
spans also leave out the scale header at offsets [567, 603).

## 7. Conflicts and open questions

No code or frozen text was changed to resolve these.

1. **Execution contract versus scoring policy.** The frozen judge contract plans
   and executes every template unit except those settled deterministically. S1
   and S2 would score only some of those units.

   | Calibration | Judge jobs (frozen contract) | Scored under the policy | Excluded |
   |---|---|---|---|
   | Completeness | 11 | 8 (S1) | `dev-020`, `dev-023`, `dev-024` |
   | Relevance | 11 | 7 (S2) | `dev-005`, `dev-020`, `dev-023`, `dev-024` |

   In evaluation, S1 scores 10 of 11 (not `dev-022`) and S2 scores 9 of 11 (not
   `dev-006` or `dev-022`). **No code implements S1, S2 or S3.** The judge summary
   counts labels over all jobs, so its completeness and relevance counts are not
   scores under these policies. The agreement module drops a pair because of its
   label, not the question's scope (F1).
2. **The judge does not know I1–I5.** It may return `complete` or
   `directly_answers` for a unit that I1 or I2 makes `not_assessable`. It may also
   draw the `supports` and basis lines differently. Some disagreement will come
   from different instructions, not judge error (F2).
3. **An expected `low_primary_share` warning.** The frozen agreement
   configuration warns when fewer than 0.8 of the paired units are substantive on
   both sides. With all 11 calibration answers paired, completeness can keep at
   most 8 of 11 (0.73) and relevance at most 7 of 11 (0.64). Both warnings are
   expected. They must be reported with these counts; the warning is not
   suppressed and the 0.8 threshold is not changed.
4. **Assisted labels are not separated by code.** The agreement module accepts
   every single-reviewed label as a human reference and pools the pilot with other
   calibration questions. If a blind reviewer agrees with a pilot label, the
   ledger calls it `independently_agreed` although one side was assisted, and the
   module reports the pair as human–human. That is an assisted-versus-blind
   comparison. Until F3, its pooled output must not be presented as headline
   independent-reference or independent human–human agreement.
5. **§6.3 sets a scoring population, not a label.** I2 chooses `not_assessable`
   outside it. The rubric allows that label but does not require it.

## 8. Known discrepancies in the protocol

Each row applies only to the point it names. Nothing here gives a later protocol
section general precedence over an earlier one.

| Topic | Protocol text | Current behaviour | Handling |
|---|---|---|---|
| Completeness population | §6.4: answerable questions; derived, no separate call | Labelled and judged for every eligible answer | I1, S1 |
| Relevance population | §6.3: answerable, non-abstained | Labelled and judged for every eligible answer | I2, S2 |
| Calibration examples | The §8 table names `dev-003`, `dev-008`, `dev-012`, `dev-013`, `dev-014`, `dev-018` and `dev-022` | The frozen manifest assigns these seven to evaluation | Do not use them for calibration. The allocation is unchanged, so the affected case types need other calibration examples |
| Judge independence | §7: a different model family where practical, otherwise disclose | The judge uses the generator's model (§19) | Disclose with every judged result |
| Citation unit | §6.5: the cited page | The cited chunk (§15, §19) | Judge the chunk. Support elsewhere on the page does not count |

**Limits of the agreement figures**

- Human–human agreement cannot be measured with one reviewer.
- Human–judge agreement with one reviewer measures consistency with that
  reviewer, not truth.
- An interval needs at least 10 question clusters and 20 primary pairs. No
  calibration dimension can meet both (§20).
- The three pilot value labels (`dev-001` value 4; `dev-017` values 1 and 2) are
  now settled by the deterministic checker and are not sent to the judge. The
  calibration plan therefore has 164 jobs instead of 167, still in 54 requests.
- Different pseudonyms do not prove different people.

## 9. Pilot exit checklist

- [ ] `dev-023` completeness and relevance decided by a human and imported.
- [ ] `dev-001` E02 and E04 reviewed; any change imported as a revision.
- [ ] `dev-001` and `dev-017` basis labels reviewed under I5.
- [ ] Rationales written for the pilot judgments (I7), imported as revisions.
- [ ] Second reviewer arranged, or the S3 fallback recorded.
- [ ] `annotation status` and `partition preflight` run again: no conflicts.

## 10. Workflow for the remaining calibration questions

Order: `dev-020`, `dev-024`, `dev-002`, `dev-005`, `dev-009`, `dev-010`,
`dev-015`. For each question:

1. Create the worksheet: `python -m founderlens.evaluation.annotation worksheet
   --run <run_id> --question <question_id> --annotator <pseudonym>`.
2. Label from the private packet under section 2, without AI-suggested labels,
   spans or rationales. Offset lookup and validation tools are fine.
3. Write a rationale for every confirmed judgment.
4. Run `annotation validate`, then `annotation import`, each with `--run <run_id>
   --worksheet <path>`.
5. Run `annotation status` and `partition preflight`, each with `--run <run_id>`.
6. Record the question's provenance, including any assistance, in the provenance
   manifest (protocol §23). Until then its labels count as `unknown` and are not scored.

A judge run is a separate, paid step that needs explicit authorization.

## 11. Held-out access note

The held-out file `evaluation/questions.test.jsonl` **was opened and read** by the
structural checks. This note was compiled from the source code, recorded command
output and file timestamps, without opening the file again.

| Question | Finding |
|---|---|
| What opens it | `python -m founderlens.evaluation.validate` and the test `test_committed_dataset_is_structurally_valid`, which calls the same function. Every unfiltered `pytest` run includes that test, and CI is configured to run both. |
| What is read | The **whole file**. All 16 records, including questions, reference answers, required facts and evidence labels, are parsed in memory and checked. The file is read a second time to compute its SHA-256. |
| What is shown | On success, only the dataset version and status, the number of questions and the count per category. On failure, problem messages can name held-out question IDs and the failing fields. |
| Recorded runs | The local session records hold 26 validator runs with their output, from 2026-11-16 to 2026-11-27, plus many full test runs. None of those 26 reported a problem. Some other commands name the validator without its counts in the recorded output, so the true number of reads is higher. |
| Most recent recorded read | 2026-11-27 (about 09:33 UTC), during the first 7.6B draft. The file's last-access time agrees. |
| 2026-12-07 | One full test run was started with a guard that blocks the file. The test above tried to open it and was stopped before the read. Later runs deselect that test. |

**Assessment.** The checks' success output contains only counts. A search of the
recorded shell output for held-out question IDs found only synthetic test fixtures,
and no held-out content was used for the 7.6B documents. The protocol (§10) and
`CLAUDE.md` permitted these structural checks when they ran. This is evidence from
local records. It does not prove that no content was ever exposed or that no other
process read the file.

Two wider limits already apply. The held-out questions were written with AI
assistance and reviewed by the project owner before the freeze, and they are stored
in this repository. The split is a **procedural** holdout, not an isolated one (§10).

**Quality-gate exception for this commit.** `CLAUDE.md` lists
`founderlens.evaluation.validate` and the full test suite as gates before every
commit. For this documentation-only checkpoint the project owner authorized leaving
out two checks, because they open the held-out file:

- `python -m founderlens.evaluation.validate`: **not run**;
- `tests/test_evaluation_dataset.py::test_committed_dataset_is_structurally_valid`:
  **not run** (deselected).

They are omitted, not passed. All other gates apply. The exception covers this commit
only, and `CLAUDE.md` is unchanged. CI still runs both checks if the commit is pushed.

**Follow-up.** The table and the exception above describe the gates as they were at
the 7.6B commit. Gate policy v1 (protocol §22) later made the routine validator, the
test suite and CI held-out-safe, so no further exception is needed.

While that change was being tested on 2026-12-07, a misconfigured local CI rehearsal made
Git write a copy of the held-out file into a temporary clone outside the repository. No
command displayed or parsed the copy, and the clone was deleted. A corrected rehearsal
ran without the file or its content.

Two more accesses by the AI assistant followed on 2026-12-07. A Git Bash `stat` command
during the gate review updated the file's last-access time. During Commit 7.6C-1, a
repository-wide `git grep -l` for a reviewer pseudonym searched every tracked file,
including this one, at 10:09 UTC. It printed only the name of one matching test file. No
held-out content was displayed or used. The last-access time therefore no longer shows
the 2026-11-27 read.
