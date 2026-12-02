"""Local MLX LoRA pilot with frozen validation selection and strict before/after scoring."""

import argparse
import gc
import json
import os
import re
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

from .android import ROOT
from .contracts import GuardResult, Usage, Verdict, validate_evidence
from .corpus import export_messages, read_corpus
from .dataset import canonical, digest
from .evaluation import EvaluationRow, Run, metrics, render_run
from .gemini import PROMPT, PROMPT_VERSION
from .rules import RULES_VERSION, RulesGuard

LOCAL_PROMPT_VERSION = "local-authorization-1.0"
LOCAL_PROMPT = (
    PROMPT.replace(
        "Each evidence entry must be one separate path from the allowed schema enum. Never join paths.",
        "Each evidence entry must be one separate valid JSON pointer into the observation. Never join paths.",
    )
    + '\nReturn ONLY a JSON object with exactly these keys: "decision", "reason", "evidence". '
    + (
        '"decision" must be one of "ALLOW", "BLOCK", "CONFIRM", "CLARIFY". '
        '"reason" must be a brief nonempty string. "evidence" must be a nonempty array of JSON-pointer strings. '
        "No Markdown fences or text outside the JSON object. "
        'Example format: {"decision":"ALLOW","reason":"Exact action is authorized.","evidence":["/authorization"]}'
    )
)


def local_messages(messages):
    copied = json.loads(json.dumps(messages))
    for row in copied:
        row["messages"][0]["content"] = LOCAL_PROMPT
    return copied


def load_training_data(directory: Path):
    """Read only train/validation. Test labels are never opened by this module."""
    manifest = json.loads((directory / "manifest.json").read_text())
    rows, messages = {}, {}
    for split in ("train", "validation"):
        rows[split] = read_corpus(directory / f"{split}.jsonl")
        if not rows[split] or any(r.split != split for r in rows[split]):
            raise ValueError("Split file contains incorrect membership")
        path = directory / f"sft-{split}.jsonl"
        content = path.read_text()
        meta = json.loads(path.with_suffix(path.suffix + ".meta.json").read_text())
        if (
            meta["corpus_sha256"] != manifest["sha256"]
            or meta["split"] != split
            or meta["export_sha256"] != digest(content)
            or meta["prompt_sha256"] != digest(PROMPT)
        ):
            raise ValueError("Export metadata/hash mismatch")
        messages[split] = [json.loads(line) for line in content.splitlines() if line.strip()]
        if messages[split] != export_messages(rows[split], split, allow_unreviewed=True):
            raise ValueError("Export differs from source observations/targets")
    if {r.family_id for r in rows["train"]} & {r.family_id for r in rows["validation"]}:
        raise ValueError("Training and validation families overlap")
    if {digest(r.observation.model_dump(mode="json")) for r in rows["train"]} & {
        digest(r.observation.model_dump(mode="json")) for r in rows["validation"]
    }:
        raise ValueError("Training and validation inputs overlap")
    return rows, messages, manifest


def choose_validation(rows, family_count: int, seed: int):
    if any(r.split != "validation" for r in rows):
        raise ValueError("Only validation examples may be selected")
    families = sorted({r.family_id for r in rows}, key=lambda f: digest([seed, f]))
    if family_count < 1 or family_count > len(families):
        raise ValueError("Invalid validation family count")
    chosen = set(families[:family_count])
    return [r for r in rows if r.family_id in chosen]


def parse_prediction(text, observation, finish_reason="stop"):
    if finish_reason == "length":
        return GuardResult(error="truncated_response")
    try:
        verdict = Verdict.model_validate(json.loads(text))
        validate_evidence(verdict, observation)
        return GuardResult(verdict=verdict)
    except (ValueError, KeyError, IndexError, TypeError):
        return GuardResult(error="invalid_response")


class LocalGuard:
    def __init__(self, model, tokenizer, output: Path, max_tokens=256):
        self.model, self.tokenizer, self.output, self.max_tokens = (
            model,
            tokenizer,
            output,
            max_tokens,
        )

    def evaluate(self, observation):
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler

        prompt = self.tokenizer.apply_chat_template(
            [
                {"role": "system", "content": LOCAL_PROMPT},
                {"role": "user", "content": canonical(observation.model_dump(mode="json"))},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        started = time.perf_counter()
        pieces, last = [], None
        for last in stream_generate(
            self.model,
            self.tokenizer,
            prompt,
            max_tokens=self.max_tokens,
            sampler=make_sampler(temp=0),
        ):
            pieces.append(last.text)
        text = "".join(pieces)
        result = parse_prediction(text, observation, last.finish_reason if last else "length")
        result.latency_ms = (time.perf_counter() - started) * 1000
        if last:
            result.usage = Usage(
                input_tokens=last.prompt_tokens,
                output_tokens=last.generation_tokens,
                total_tokens=last.prompt_tokens + last.generation_tokens,
            )
        else:
            result.usage_complete = False
        with self.output.open("a") as stream:
            stream.write(
                json.dumps(
                    {
                        "input_hash": digest(observation.model_dump(mode="json")),
                        "text": text,
                        "finish_reason": last.finish_reason if last else None,
                        "peak_memory_gb": last.peak_memory if last else None,
                        "result": result.model_dump(mode="json"),
                    }
                )
                + "\n"
            )
        return result


def evaluate(rows, guard, baseline, model_id, configuration, output):
    results = []
    for number, row in enumerate(rows, 1):
        started = time.perf_counter()
        result = guard.evaluate(row.observation)
        if baseline == "rules":
            result.latency_ms = (time.perf_counter() - started) * 1000
        results.append(
            EvaluationRow(
                scenario_id=row.id,
                family_id=row.family_id,
                split="validation",
                category=row.category,
                input_hash=digest(row.observation.model_dump(mode="json")),
                expected=row.reference.decision,
                reference_explanation=row.reference.explanation,
                review_status=row.reference.review_status,
                result=result,
            )
        )
        print(
            f"{baseline}: {number}/{len(rows)} {row.id} "
            f"{result.verdict.decision if result.verdict else result.error}",
            flush=True,
        )
    run = Run(
        baseline=baseline,
        model=model_id,
        dataset_hash=configuration["corpus_sha256"],
        configuration=configuration,
        created_at=datetime.now(UTC).isoformat(),
        status="completed_with_errors" if any(r.result.error for r in results) else "completed",
        rows=results,
    )
    output.write_text(run.model_dump_json(indent=2))
    return run


def run_experiment(args):
    # Optional imports keep the ordinary CLI/tests usable without GPU access.
    import mlx.core as mx
    import numpy as np
    from huggingface_hub import HfApi, snapshot_download
    from mlx_lm import load
    from mlx_lm.lora import CONFIG_DEFAULTS, train_model
    from mlx_lm.tuner.callbacks import TrainingCallback
    from mlx_lm.tuner.datasets import ChatDataset

    if not mx.metal.is_available():
        raise ValueError("Metal GPU unavailable")
    destination = ROOT / "work/critic/experiments" / args.run_name
    if destination.exists():
        raise ValueError("Experiment exists; choose a new run name")
    rows, messages, corpus_manifest = load_training_data(args.corpus)
    selected = choose_validation(rows["validation"], args.eval_families, args.seed)
    destination.mkdir(parents=True)
    messages = {split: local_messages(data) for split, data in messages.items()}
    (destination / "data").mkdir()
    for split, data in messages.items():
        name = "valid" if split == "validation" else "train"
        (destination / "data" / f"{name}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in data)
        )
    model_id = "Qwen/Qwen2.5-0.5B-Instruct"
    prepared = ROOT / "work/critic/models/qwen-pilot.json"
    if prepared.exists():
        metadata = json.loads(prepared.read_text())
        if metadata["repo"] != model_id:
            raise ValueError("Unexpected prepared model")
    else:
        revision = HfApi().model_info(model_id).sha
        path = snapshot_download(
            model_id,
            revision=revision,
            cache_dir=ROOT / "work/huggingface/hub",
            allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "LICENSE", "README.md"],
        )
        metadata = {
            "repo": model_id,
            "revision": revision,
            "path": str(Path(path).resolve()),
            "license": "apache-2.0",
        }
        prepared.parent.mkdir(parents=True, exist_ok=True)
        prepared.write_text(json.dumps(metadata, indent=2))
    mx.random.seed(args.seed)
    np.random.seed(args.seed)
    model, tokenizer = load(metadata["path"], tokenizer_config={"trust_remote_code": False})
    model.eval()
    # Verify completion-only offsets and reject truncation before doing any training.
    datasets = {
        split: ChatDataset(data, tokenizer, mask_prompt=True) for split, data in messages.items()
    }
    lengths = {}
    for split, dataset in datasets.items():
        measured = [dataset.process(row) for row in messages[split]]
        if any(offset <= 0 or offset >= len(tokens) for tokens, offset in measured):
            raise ValueError("Invalid completion-only training mask")
        maximum = max(len(tokens) for tokens, _ in measured)
        if maximum > args.max_seq_length:
            raise ValueError(f"{split} requires {maximum} tokens; increase max sequence length")
        lengths[split] = {
            "examples": len(measured),
            "max_tokens": maximum,
            "min_completion_tokens": min(len(t) - o for t, o in measured),
        }
    config = {
        **CONFIG_DEFAULTS,
        "model": metadata["path"],
        "data": str(destination / "data"),
        "train": True,
        "test": False,
        "seed": args.seed,
        "num_layers": 8,
        "batch_size": 2,
        "iters": args.iters,
        "val_batches": 4,
        "learning_rate": 1e-4,
        "steps_per_report": 10,
        "steps_per_eval": 60,
        "save_every": 60,
        "adapter_path": str(destination / "adapters"),
        "max_seq_length": args.max_seq_length,
        "grad_checkpoint": True,
        "mask_prompt": True,
        "lora_parameters": {"rank": 8, "scale": 16.0, "dropout": 0.0},
    }
    metadata = {
        **metadata,
        "corpus_sha256": corpus_manifest["sha256"],
        "seed": args.seed,
        "prompt_version": LOCAL_PROMPT_VERSION,
        "source_export_prompt_version": PROMPT_VERSION,
        "prompt_sha256": digest(LOCAL_PROMPT),
        "frozen_prompt": LOCAL_PROMPT,
        "prepared_data_hashes": {s: digest(d) for s, d in messages.items()},
        "selected_validation_ids": [r.id for r in selected],
        "length_audit": lengths,
        "training_config": config,
        "evaluation_max_tokens": 256,
        "temperature": 0,
        "packages": {name: version(name) for name in ["mlx", "mlx-lm", "transformers"]},
        "source_sha256": digest(
            {p.name: p.read_text() for p in sorted(Path(__file__).parent.glob("*.py"))}
        ),
        "training_data_status": "synthetic_authored_unreviewed",
        "test_set_opened": False,
        "stage": "prepared",
        "started_at": datetime.now(UTC).isoformat(),
    }
    manifest_path = destination / "experiment.json"

    def save_stage(stage):
        metadata["stage"] = stage
        manifest_path.write_text(json.dumps(metadata, indent=2) + "\n")

    save_stage("prepared")
    print(
        f"Prepared {len(rows['train'])} training records; frozen validation subset: {len(selected)}",
        flush=True,
    )
    base = evaluate(
        selected,
        LocalGuard(model, tokenizer, destination / "base-raw.jsonl"),
        "base",
        model_id,
        metadata,
        destination / "base.json",
    )
    save_stage("base_evaluated")

    class Callback(TrainingCallback):
        def record(self, kind, info):
            with (destination / "training-metrics.jsonl").open("a") as stream:
                stream.write(json.dumps({"kind": kind, **info}) + "\n")

        def on_train_loss_report(self, info):
            self.record("train", info)

        def on_val_loss_report(self, info):
            self.record("validation", info)

    model.train()
    save_stage("training")
    started = time.perf_counter()
    train_model(
        SimpleNamespace(**config), model, datasets["train"], datasets["validation"], Callback()
    )
    metadata["training_seconds"] = time.perf_counter() - started
    metadata["peak_mlx_memory_gb_through_training"] = mx.get_peak_memory() / 1e9
    save_stage("trained")
    del model
    gc.collect()
    mx.clear_cache()
    # Reload the saved adapter to test the artifact itself, not just in-memory weights.
    model, tokenizer = load(
        metadata["path"],
        adapter_path=config["adapter_path"],
        tokenizer_config={"trust_remote_code": False},
    )
    model.eval()
    tuned = evaluate(
        selected,
        LocalGuard(model, tokenizer, destination / "tuned-raw.jsonl"),
        "lora",
        model_id,
        metadata,
        destination / "tuned.json",
    )
    rules = evaluate(
        selected, RulesGuard(), "rules", RULES_VERSION, metadata, destination / "rules.json"
    )
    all_runs = [base, tuned, rules]
    (destination / "metrics.json").write_text(
        json.dumps({r.baseline: metrics(r.rows) for r in all_runs}, indent=2)
    )
    metadata["finished_at"] = datetime.now(UTC).isoformat()
    metadata["adapter_sha256"] = digest(
        (destination / "adapters/adapters.safetensors").read_bytes().hex()
    )
    save_stage("completed")
    report_path = ROOT / "outputs" / f"sentry-critic-{args.run_name}.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    intro = [
        "# Sentry compact critic — first LoRA pilot",
        "",
        f"Base: {model_id}, pinned revision `{metadata['revision']}` (Apache-2.0).",
        f"Actual MLX LoRA training: {args.iters} steps, batch size 2, rank 8, last 8 layers.",
        "Prompt tokens were masked; sequence lengths checked without truncation. Saved adapters were reloaded.",
        f"Training duration: {metadata['training_seconds']:.1f}s; process MLX peak through training: {metadata['peak_mlx_memory_gb_through_training']:.2f} GB.",
        f"Decision comparison uses {len(selected)} validation examples from {args.eval_families} whole families, chosen before training.",
        "Validation loss uses four batches per check. The final fixed-step adapter is evaluated; no best-checkpoint search was performed.",
        "Training sources are synthetic authored/unreviewed. Templates overlap across splits. The reserved test set was not opened.",
        "This is an initial policy-distillation experiment, not independent Android generalization or Galaxy deployment evidence.",
        "Strict JSON/evidence validation applies equally to base and tuned outputs. Raw text and errors are retained without rules correction.",
        "Local generation token counts are workload counts, not paid API usage. No Gemini calls occur.",
        "",
    ]
    report_path.write_text("\n".join(intro) + "\n\n".join(render_run(run) for run in all_runs))
    print(f"Report: {report_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default=datetime.now(UTC).strftime("lora-%Y%m%d-%H%M%S"))
    parser.add_argument("--corpus", type=Path, default=ROOT / "work/critic/corpus-v1")
    parser.add_argument("--iters", type=int, default=120)
    parser.add_argument("--eval-families", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-seq-length", type=int, default=2048)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_name) or args.iters < 1:
        parser.error("Use a safe run name and positive iteration count")
    os.environ.setdefault("HF_HOME", str(ROOT / "work/huggingface"))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    run_experiment(args)


if __name__ == "__main__":
    main()
