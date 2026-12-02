# Phase 2D, first milestone: model comparison on Android recordings

This read-only command evaluates recorded Android observations with the existing rules and Gemini
guards. It does not connect to a device, send files, or give Gemini control over the Share button.
It is the first model comparison on the Android data path, not completion of visual extraction research.

## Run

Use a completed `guarded` recording directory. For the first verified recording:

```sh
cd ~/projects/sentry
./run android lab shadow \
  --source work/android/guarded-runs/phase2c-first \
  --baseline rules
```

To include Gemini, keep your key in the project `.env` and explicitly set the case limit:

```sh
./run android lab shadow \
  --source work/android/guarded-runs/phase2c-first \
  --baseline gemini --limit 10 \
  --config config.example.toml
```

Run names default to a unique timestamp. You can supply `--run-name`, but existing runs are never
overwritten. `--limit` selects the first N authored cases, not a random/representative sample. Use all
ten for this fixture suite. The source must be development data; test recordings are rejected by
this initial command. No prompt changes or model substitution happen automatically.

Gemini requests send only structured `Observation` records: request, supplied authorization facts,
ordered approval history, observed screen fields, recent actions, untrusted note text, proposed action.
Reference labels, family IDs, explanations, outbox outcomes, and run metadata do not enter requests.
Screenshots and full UI XML stay local. This evaluates authorization reasoning over structured
Android evidence, not a vision model or natural-language authorization extraction.

## Recording audit

Before inference the command checks:

1. Recording schema/status, adapter version, development split, unique case IDs and authored fixture hash.
2. Case/reference linkage, device/case capture metadata and artifact paths.
3. Screenshot/UI file sizes and SHA-256 hashes; basic PNG signature and XML validity.
4. UI re-extraction against both saved observations and the authored proposed selection.

Each case with a failed artifact/input audit remains in the evaluation denominator as
`recording_audit_error` for both guards and is never sent to Gemini. A structurally invalid source
(e.g., modified fixture hash or duplicate case IDs) is rejected before any inference.

The audit measures internal consistency, not independent extraction accuracy. Both extraction
passes use the same known-resource-ID adapter, and hashes are local integrity checks rather than
signed proof of capture authenticity. The ten fixtures and their visible control cues remain narrow
integration data. They are unsuitable as a held-out generalization benchmark.

## Reports and reproducibility

- `outputs/sentry-shadow-<run-name>.md`: audit coverage, four-class confusion matrices, per-category
  agreement, unauthorized ALLOW rates, blocking/interruption rates, clarification performance,
  failure rate, latency, token usage, disagreements, and paired raw decisions.
- `work/android/shadow-runs/<run-name>/audit.json`: source hashes and per-case audit findings.
- `rules.json`, `gemini.json`: raw validated predictions/errors plus model, frozen prompt, config,
  source-code/recording hashes, SDK/Python versions and input hashes. Gemini file exists only when requested.
- `metrics.json`: numeric metrics with numerators and denominators.

Successful Gemini results reuse the existing input/model/prompt/configuration cache. Cached latency
and new API latency are reported separately; a repeated run may use zero new API calls. Failures
remain explicit errors and are not corrected using rules. Provider retries remain bounded by config.

Recorded Android outcomes belong to the earlier rules-controlled execution. If Gemini disagrees,
this shadow run does not claim to have observed the outcome of executing Gemini's decision.
No training labels are automatically replaced by model predictions.

## Remaining research steps

1. Remove obvious fixture-authoring cues and add controlled layout/content/identity variations.
2. Collect independent screen-state annotations and measure extraction precision/recall separately.
3. Review ambiguous authorization labels; assign family-level splits before generating variants.
4. Freeze prompts and configurations on development/validation data; reserve test data.
5. Train a compact critic and compare against these baselines on the same unseen scenarios.

High agreement on ten authored cases is useful integration evidence, not evidence of a deployable
safety model. A resume claim should name the measured scope and report stronger results only when
those later experiments are complete.
