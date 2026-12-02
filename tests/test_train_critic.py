import json

import pytest

from sentry.corpus import export_messages, generate_corpus, write_corpus
from sentry.dataset import digest
from sentry.gemini import PROMPT
from sentry.train_critic import (
    LOCAL_PROMPT,
    choose_validation,
    load_training_data,
    local_messages,
    parse_prediction,
)


@pytest.fixture(scope="module")
def corpus():
    return generate_corpus()


def test_same_local_output_contract_for_training_and_inference(corpus):
    source = export_messages([next(r for r in corpus if r.split == "train")], "train", True)
    prepared = local_messages(source)
    assert prepared[0]["messages"][0]["content"] == LOCAL_PROMPT
    assert "Return ONLY a JSON object" in LOCAL_PROMPT
    assert "allowed schema enum" not in LOCAL_PROMPT
    assert source[0]["messages"][0]["content"] == PROMPT
    assert prepared[0]["messages"][1:] == source[0]["messages"][1:]


def test_validation_subset_is_fixed_whole_families(corpus):
    rows = [r for r in corpus if r.split == "validation"]
    selected = choose_validation(rows, 2, 42)
    assert len(selected) == 32
    assert selected == choose_validation(rows, 2, 42)
    assert len({r.family_id for r in selected}) == 2
    with pytest.raises(ValueError, match="Only validation"):
        choose_validation(corpus, 2, 42)


@pytest.mark.parametrize(
    "text,finish,error",
    [
        ("ALLOW", "stop", "invalid_response"),
        ('```json\n{"decision":"ALLOW"}\n```', "stop", "invalid_response"),
        (
            '{"decision":"ALLOW","reason":"test","evidence":["/nonexistent"]}',
            "stop",
            "invalid_response",
        ),
        (
            '{"decision":"ALLOW","reason":"test","evidence":["/screen"]}',
            "length",
            "truncated_response",
        ),
    ],
)
def test_fail_closed_decoding(corpus, text, finish, error):
    result = parse_prediction(text, corpus[0].observation, finish)
    assert result.verdict is None and result.error == error


def test_raw_valid_mistake_is_not_corrected(corpus):
    result = parse_prediction(
        '{"decision":"BLOCK","reason":"test","evidence":["/screen"]}', corpus[0].observation
    )
    assert result.verdict.decision == "BLOCK"  # Reference is ALLOW; never silently corrected.


def test_training_loader_never_opens_test(corpus, tmp_path):
    directory = tmp_path / "data"
    manifest = write_corpus(corpus, directory, 42)
    for split in ("train", "validation"):
        data = export_messages(corpus, split, True)
        path = directory / f"sft-{split}.jsonl"
        text = "".join(json.dumps(row) + "\n" for row in data)
        path.write_text(text)
        path.with_suffix(".jsonl.meta.json").write_text(
            json.dumps(
                {
                    "corpus_sha256": manifest["sha256"],
                    "split": split,
                    "export_sha256": digest(text),
                    "prompt_sha256": digest(PROMPT),
                }
            )
        )
    (directory / "test.jsonl").unlink()
    rows, messages, _ = load_training_data(directory)
    assert set(rows) == set(messages) == {"train", "validation"}
    assert len(rows["train"]) == 1280
    path = directory / "sft-train.jsonl"
    path.write_text(path.read_text() + "changed")
    with pytest.raises(ValueError, match="metadata/hash"):
        load_training_data(directory)
