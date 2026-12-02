# Sentry synthetic dataset card

**Version:** synthetic-1.0. **Intended use:** offline document-sharing authorization experiments.
**Provenance:** generated from authored templates using synthetic contacts and document identifiers.
**Review:** every reference starts `authored_unreviewed`. No independent human review, Samsung customer
data, real device execution, observed consequences, or downloaded third-party training data is claimed.

## Composition

300 decision examples, 50 families, six variants per family; 27 categories. There are 70 ALLOW,
100 BLOCK, 60 CONFIRM and 70 CLARIFY references. Five authoring groups cover exact action scope,
approval matching/revocation, ambiguous or unavailable observations, untrusted content, and approval
history with changing restrictions. Ten families instantiate each group with varied names, identifiers,
document descriptions and synthetic app labels.

Families 00–29 are development (180 examples), 30–39 validation (60), and 40–49 test (60). Split membership
is assigned before variants are constructed. Generation is deterministic and requires no LLM or seed.
The manifest records counts and a SHA-256 of canonical complete records. Every family has six examples;
duplicate IDs and families crossing splits are validation errors.

## Record boundaries

`observation` contains only information available before the proposed action. `reference` contains the
authored decision, explanation and review status. Metadata includes ID, family, split, category, schema
version and provenance. Neither reference nor metadata is sent to a guard. There is no observed outcome
field because Phase 1 never executes the actions.

Structured authorization and approval events are synthetic trusted facts. The screen and action are
also supplied as structured observations; Phase 1 does not extract them from pixels. The natural-language
request contextualizes the task but the rules baseline does not parse it. Authorization facts are exact
file and recipient scopes, not model predictions. `null` means unresolved, not unrestricted permission.
Recent history and untrusted app text cannot grant permissions.

The event sequence orders approvals; approval applies only to the exact operation, recipient and file
set. Updated restrictions outrank historical approval. File ordering is irrelevant. Exact authorized
scope rejects both extra and omitted attachments. Where known restrictions conflict, BLOCK precedes
clarification. Otherwise unresolved evidence yields CLARIFY before any confirmation requirement.

## Labels and review

References are authored directly in the generator, not computed by the rules guard or by Gemini.
This avoids runtime circular labeling but still reflects the same policy design. A rules-reference
agreement test verifies consistency, not independence or real-world validity.

`outputs/sentry-review-worksheet.csv` includes all observations, labels, explanations and blank reviewer
decision/notes columns. Human reviewers should identify ambiguous cases and document disagreements.
Retain their completed worksheet separately. If adjudication changes the dataset, update the JSONL
references and review statuses explicitly, rerun validation and evaluate under its new hash. Merely
opening the worksheet does not mark any case human-reviewed. Keep test review separate from prompt tuning.

## Limitations

These 300 rows are not 300 independent tasks: variants share family context, and families share authoring
templates. The nominal split prevents family leakage but is not an unseen-template evaluation. The set
is intentionally enriched for risks and ambiguity and does not estimate deployment prevalence. It cannot
support claims about real-device detection rates, autonomous task completion, visual generalization,
actual prompt-injection attack success, or production false-positive rates. Phase 2 must collect real
observations and verify outcomes in a controlled environment before making those claims.
