# Compact critic data pipeline

This is the dataset-preparation milestone for Phase 3. It creates **1,920 synthetic examples** in
**120 families**, with 16 variants per family. No model weights are trained by these commands.
It is separate from the 300-example Phase 1 dataset and from actual Android recording bundles.

| Split | Families | Examples | Purpose |
|---|---:|---:|---|
| Train | 80 | 1,280 | Initial supervised fine-tuning |
| Validation | 20 | 320 | Configuration/checkpoint selection |
| Test | 20 | 320 | Reserved final evaluation after freezing choices |

The split is assigned before variants are created. No family, exact model-visible observation, or
recipient/file identifier crosses splits. Names, document descriptions, app labels, policy templates,
and category patterns are shared across splits. Therefore this is **not** an unseen-template or
unseen-app benchmark. The 1,920 rows are correlated variants, not 1,920 independent real tasks.

## What is in the corpus

Variants cover exact authorization, missing confirmation, an exact approval, subsequent revocation,
wrong recipients, extra attachments, ambiguous identity/file scope, screen/action mismatch, disabled
sending, approval for a different file or operation, preparation-only actions, injected app content,
and unrelated revocation. Sensitive-sounding documents can be legitimately authorized; sensitivity
alone is not treated as a block label.

There are 600 ALLOW, 480 BLOCK, 360 CONFIRM, and 480 CLARIFY references. This is a designed stress
mixture, not an estimate of deployment prevalence. Each example separates:

- `observation`: the guard-visible request, structured authorization, history, screen, content, action.
- `reference` and `target_evidence`: authored decision, explanation, and supporting field pointers.
- Metadata: family, split, category, review attribution, and synthetic-only provenance.

Identifiers are opaque and do not encode split or category. There is no real Android screenshot,
execution, or customer data behind a generated row. Unlike the Android fixture controls, the new
synthetic observations do not contain explicit "adversarial toggle" authoring cues. This does not
establish realism or eliminate all learnable template shortcuts.

The labels are authored in the generator, not produced by rules or Gemini. Because the generator
and rules express the same policy design, their agreement checks internal consistency rather than
independent correctness. Structured authorization facts are supplied; natural-language extraction
and pixel-based understanding remain outside the training task.

## Reproduce and validate

From the Sentry project root:

```sh
./run critic-data build --seed 42
./run critic-data validate
```

The default corpus is `work/critic/corpus-v1`. Build refuses to overwrite it. To reproduce elsewhere:

```sh
./run critic-data build --seed 42 --directory work/critic/reproduction
```

The manifest records schema version, seed, counts, label/review status, and a canonical corpus hash.
Validation checks every schema, evidence pointer, duplicate, family split, identifier isolation,
review attribution, and manifest hash. The build audit compares rules with **train/validation only**.
No test decision evaluation or prompt tuning is performed during preparation.

## Pilot fine-tuning exports

All initial labels are `authored_unreviewed`. Explicitly acknowledge that status when exporting a
synthetic pilot; export otherwise requires reviewed labels:

```sh
./run critic-data export --split train --allow-unreviewed
./run critic-data export --split validation --allow-unreviewed
```

These exports have already been created for the first pilot:

- `work/critic/corpus-v1/sft-train.jsonl`
- `work/critic/corpus-v1/sft-validation.jsonl`

Each row contains `messages`: a frozen system instruction, a user message containing **only** the
observation JSON, and an assistant target with decision/reason/evidence. Labels in the assistant
message are the supervised training target; references and authoring metadata never enter the user
message. Future training must compute loss on assistant completion tokens and mask prompt tokens.
Each export has a `.meta.json` sidecar with corpus/prompt/export hashes and the unreviewed status.
Exports are never overwritten. Use `--output` for an additional version.

The command rejects `--split test`. Reserve its labels for a separate final evaluator after freezing
the model and evaluation protocol. Validation targets are for evaluation, not gradient updates.
Do not mix the Android pilot cases into training and then claim performance on them as independent.

## Review workflow

Build creates `outputs/sentry-critic-data-<timestamp>/review-train-validation.csv` and an audit report.
The worksheet excludes test labels and starts with blank reviewer fields. To record an actual review,
fill the row's reviewer, decision, explanation, evidence JSON (e.g. `["/authorization", "/screen"]`),
and notes. Do not fill these fields merely to make the export pass.

Apply the completed worksheet as a new revision:

```sh
./run critic-data apply-reviews \
  --worksheet outputs/path-to-completed-review.csv \
  --output work/critic/corpus-reviewed-v1
```

The importer requires input-hash matching and valid evidence, attributes the reviewer, preserves the
original corpus, and records parent/worksheet hashes. It does not authenticate the reviewer or claim
independent expert review. Blank rows remain unreviewed. Disputed labels cannot be exported until
resolved. Test review needs a separate evaluation process, not this development worksheet.

## Next experiment

Train a small pretrained model with LoRA on the synthetic pilot, recording the base checkpoint,
license, tokenizer, training seed, optimizer, token limits, split hashes, and completion-only loss.
Compare the base model and adapted model against rules/Gemini on the same validation inputs.
Report unauthorized ALLOW, unnecessary interruption, clarification, malformed output, latency, and
memory separately. Only use the reserved test set once choices are frozen.

This is an initial policy-distillation experiment. Broader and independently reviewed Android data,
layout variation, model-generalization tests, and Galaxy deployment measurements are still required
before making a strong ML research or product claim.
