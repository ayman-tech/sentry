import json
import platform
import tomllib
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from typing import Annotated

import typer

from .android import app as android_app
from .critic_data import app as critic_data_app
from .dataset import digest, load_dataset, review_worksheet, validate_dataset, write_dataset
from .evaluation import evaluate, load_run, report, write_run
from .gemini import PROMPT, PROMPT_VERSION, GeminiConfig, GeminiGuard
from .lab import app as lab_app
from .replay import guarded
from .rules import RULES_VERSION, RulesGuard
from .shadow import shadow

app = typer.Typer(
    help="Sentry authorization research: offline baselines and controlled Android workflows.",
    pretty_exceptions_enable=False,
)
app.add_typer(critic_data_app, name="critic-data")
lab_app.command()(guarded)
lab_app.command()(shadow)
android_app.add_typer(lab_app, name="lab")
app.add_typer(android_app, name="android")
WORKSPACE = Path(__file__).resolve().parents[2]
WORK = WORKSPACE / "work" / "sentry"
OUTPUTS = WORKSPACE / "outputs"
DEFAULT_DATA = WORK / "dataset" / "scenarios.jsonl"


@app.command()
def generate(dataset: Path = DEFAULT_DATA):
    """Create the deterministic 300-case dataset, manifest, and review worksheet."""
    manifest = write_dataset(dataset)
    review_worksheet(load_dataset(dataset), OUTPUTS / "sentry-review-worksheet.csv")
    typer.echo(json.dumps(manifest, indent=2))


@app.command()
def validate(dataset: Path = DEFAULT_DATA):
    """Check schema, unique IDs, split counts, and family separation."""
    try:
        typer.echo(json.dumps(validate_dataset(load_dataset(dataset)), indent=2))
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from None


@app.command("inspect")
def inspect_scenario(scenario_id: str, dataset: Path = DEFAULT_DATA, inputs_only: bool = False):
    """Inspect one scenario; --inputs-only shows exactly the guard-visible observation."""
    for row in load_dataset(dataset):
        if row.id == scenario_id:
            typer.echo((row.observation if inputs_only else row).model_dump_json(indent=2))
            return
    raise typer.BadParameter("Unknown scenario ID")


@app.command("evaluate")
def evaluate_command(
    baseline: Annotated[str, typer.Option(help="rules or gemini")],
    dataset: Path = DEFAULT_DATA,
    split: str = "development",
    limit: Annotated[int | None, typer.Option(min=1, max=300)] = None,
    config: Path | None = None,
    model: str | None = None,
    run_name: str | None = None,
):
    """Evaluate one guard. Gemini always requires an explicit --limit (paid calls)."""
    if baseline not in {"rules", "gemini"}:
        raise typer.BadParameter("baseline must be rules or gemini")
    if split not in {"all", "development", "validation", "test"}:
        raise typer.BadParameter("Unknown split")
    if baseline == "gemini" and limit is None:
        raise typer.BadParameter("Gemini requires an explicit --limit; start with --limit 10")
    if run_name and (not run_name.replace("-", "").replace("_", "").isalnum()):
        raise typer.BadParameter("run-name must contain only letters, digits, hyphens, underscores")
    try:
        rows = load_dataset(dataset)
        manifest = validate_dataset(rows)
        selected = [r for r in rows if split == "all" or r.split == split][:limit]
        if not selected:
            raise ValueError("No selected cases")
        if baseline == "rules":
            guard, model_name, settings = (
                RulesGuard(),
                RULES_VERSION,
                {"rules_version": RULES_VERSION},
            )
        else:
            options = tomllib.loads(config.read_text()) if config else {"gemini": {}}
            if set(options) - {"gemini"}:
                raise ValueError("Only a [gemini] configuration section is supported")
            gc = GeminiConfig.model_validate(options.get("gemini", {}))
            if model:
                gc.model = model
            guard = GeminiGuard(gc, WORK / "cache")
            model_name, settings = (
                gc.model,
                {
                    **gc.model_dump(),
                    "prompt_version": PROMPT_VERSION,
                    "prompt_sha256": digest(PROMPT),
                    "frozen_prompt": PROMPT,
                    "sdk_version": version("google-genai"),
                },
            )
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from None
    settings.update(
        {
            "split": split,
            "limit": limit,
            "python_version": platform.python_version(),
            "source_sha256": digest(
                {p.name: p.read_text() for p in sorted(Path(__file__).parent.glob("*.py"))}
            ),
        }
    )
    name = run_name or f"{baseline}-{split}-{len(selected)}"
    path = WORK / "runs" / f"{name}.json"
    if path.exists():
        close = getattr(guard, "close", None)
        if close:
            close()
        raise typer.BadParameter("Run already exists; choose a new --run-name to preserve results")
    typer.echo(f"Evaluating {len(selected)} cases using {baseline}; split={split}.")
    try:
        run = evaluate(selected, guard, baseline, model_name, manifest["sha256"], settings)
    finally:
        close = getattr(guard, "close", None)
        if close:
            close()
    write_run(run, path)
    report_path = OUTPUTS / f"sentry-{name}.md"
    report([run], report_path)
    typer.echo(f"Run: {path}\nReport: {report_path}\nStatus: {run.status}")
    if run.status != "completed":
        counts = Counter(row.result.error for row in run.rows if row.result.error)
        typer.echo(
            "Errors: " + ", ".join(f"{kind}={count}" for kind, count in sorted(counts.items()))
        )
        raise typer.Exit(code=1)


@app.command()
def compare(runs: list[Path], output: Path = OUTPUTS / "sentry-comparison.md"):
    """Compare saved runs on identical shared cases and export a readable report."""
    try:
        report([load_run(path) for path in runs], output)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from None
    typer.echo(f"Report: {output}")
