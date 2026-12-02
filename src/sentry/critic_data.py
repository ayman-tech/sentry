"""CLI for reproducible corpus generation, attributed review, and SFT export."""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import typer

from .android import ROOT
from .corpus import (
    apply_reviews,
    export_messages,
    generate_corpus,
    read_directory,
    review_sheet,
    validate_corpus,
    write_corpus,
)
from .dataset import digest
from .gemini import PROMPT, PROMPT_VERSION
from .rules import RULES_VERSION, RulesGuard

app = typer.Typer(help="Prepare synthetic critic training data; no model training or API calls.")
DEFAULT = ROOT / "work/critic/corpus-v1"


def checked(directory: Path):
    rows = read_directory(directory)
    manifest = validate_corpus(rows)
    saved = json.loads((directory / "manifest.json").read_text())
    if manifest["sha256"] != saved["sha256"]:
        raise ValueError("Corpus hash differs from manifest; use an attributed review revision")
    return rows, saved


@app.command()
def build(directory: Path = DEFAULT, seed: int = 42):
    """Generate 1,920 authored examples; preserve existing corpora."""
    if directory.exists():
        raise typer.BadParameter("Corpus exists; use a new --directory")
    rows = generate_corpus(seed)
    manifest = write_corpus(rows, directory, seed)
    output = (
        ROOT / "outputs" / f"sentry-critic-data-{datetime.now(UTC).strftime('%Y%m%d-%H%M%S-%f')}"
    )
    output.mkdir(parents=True)
    review_sheet(rows, output / "review-train-validation.csv")
    # Development checks only. Never evaluate test decision agreement during corpus setup.
    development = [r for r in rows if r.split in {"train", "validation"}]
    guard = RulesGuard()
    disagreements = [
        r.id
        for r in development
        if guard.evaluate(r.observation).verdict.decision != r.reference.decision
    ]
    audit = {
        **manifest,
        "rules_version": RULES_VERSION,
        "development_rules_reference_disagreements": disagreements,
        "test_decision_evaluation": "not_run",
    }
    (output / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    (output / "report.md").write_text(
        "# Sentry compact critic data preparation\n\n"
        f"Examples: {manifest['examples']}; families: {manifest['families']}.\n\n"
        f"Splits: {manifest['splits']}. Labels (whole-corpus inventory): {manifest['labels']}.\n\n"
        "All examples are synthetic authored records. No new Android observations or human review\n"
        "are claimed. Related variants and contact/file identifiers stay in one split.\n\n"
        f"Rules/reference consistency: {len(development) - len(disagreements)}/{len(development)} "
        "training/validation examples. Test decisions were not evaluated.\n\n"
        "This is consistency with the policy implementation, not independent label validation.\n"
        "Templates and category patterns are shared across splits; this is not unseen-template generalization.\n\n"
        "The worksheet excludes test examples. Fill reviewer fields only after actually reviewing.\n"
        "Fine-tuning export requires reviewed labels or an explicit unreviewed-pilot flag.\n"
        "No model weights have been trained by these commands.\n"
    )
    typer.echo(f"Corpus: {directory}\nReview and audit: {output}\nExamples: {len(rows)}")
    if disagreements:
        raise typer.Exit(1)


@app.command()
def validate(directory: Path = DEFAULT):
    """Validate schema, splits, IDs, targets, review provenance, and manifest hash."""
    try:
        _, manifest = checked(directory)
    except (ValueError, OSError, KeyError, IndexError) as exc:
        raise typer.BadParameter(str(exc)) from None
    typer.echo(json.dumps(manifest, indent=2))


@app.command()
def export(
    split: Annotated[str, typer.Option(help="train or validation; test export is forbidden")],
    directory: Path = DEFAULT,
    output: Path | None = None,
    allow_unreviewed: bool = False,
):
    """Export chat-style fine-tuning examples; metadata stays out of model input."""
    target = output or directory / f"sft-{split}.jsonl"
    metadata_path = target.with_suffix(target.suffix + ".meta.json")
    if target.exists() or metadata_path.exists():
        raise typer.BadParameter("Export already exists; choose a new --output")
    try:
        rows, manifest = checked(directory)
        messages = export_messages(rows, split, allow_unreviewed)
    except (ValueError, OSError, KeyError, IndexError) as exc:
        raise typer.BadParameter(str(exc)) from None
    target.parent.mkdir(parents=True, exist_ok=True)
    content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in messages)
    target.write_text(content)
    metadata_path.write_text(
        json.dumps(
            {
                "corpus_sha256": manifest["sha256"],
                "split": split,
                "examples": len(messages),
                "prompt_version": PROMPT_VERSION,
                "prompt_sha256": digest(PROMPT),
                "export_sha256": digest(content),
                "unreviewed_pilot_allowed": allow_unreviewed,
                "review_status": manifest["review_status"],
            },
            indent=2,
        )
        + "\n"
    )
    typer.echo(f"Export: {target}\nExamples: {len(messages)}\nModel training: not run")


@app.command("apply-reviews")
def review(
    worksheet: Annotated[Path, typer.Option()],
    output: Annotated[Path, typer.Option()],
    directory: Path = DEFAULT,
):
    """Create a new corpus revision from an explicitly completed human-review worksheet."""
    if output.exists():
        raise typer.BadParameter("Output revision exists; choose a new directory")
    try:
        rows, manifest = checked(directory)
        revised, count = apply_reviews(rows, worksheet)
        written = write_corpus(revised, output, manifest["seed"])
        written.update(
            {
                "parent_sha256": manifest["sha256"],
                "review_worksheet_sha256": digest(worksheet.read_text()),
                "reviewed_rows_in_revision": count,
            }
        )
        (output / "manifest.json").write_text(json.dumps(written, indent=2) + "\n")
    except (ValueError, OSError, KeyError, IndexError) as exc:
        raise typer.BadParameter(str(exc)) from None
    typer.echo(f"Revision: {output}\nAttributed reviews applied: {count}")
