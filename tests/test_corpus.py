import csv
import json
from collections import Counter

import pytest

from sentry.corpus import (
    apply_reviews,
    export_messages,
    generate_corpus,
    read_directory,
    review_sheet,
    validate_corpus,
    write_corpus,
)
from sentry.dataset import digest
from sentry.rules import RulesGuard


@pytest.fixture(scope="module")
def corpus():
    return generate_corpus()


def test_reproducible_inventory_and_disjoint_families(corpus):
    manifest = validate_corpus(corpus)
    assert manifest["examples"] == 1920
    assert manifest["splits"] == {"train": 1280, "validation": 320, "test": 320}
    assert manifest["labels"] == {"ALLOW": 600, "CONFIRM": 360, "BLOCK": 480, "CLARIFY": 480}
    assert manifest["sha256"] == validate_corpus(generate_corpus())["sha256"]
    assert manifest["sha256"] != validate_corpus(generate_corpus(43))["sha256"]
    assert set(Counter(row.family_id for row in corpus).values()) == {16}
    assert all(row.reference.review_status == "authored_unreviewed" for row in corpus)


def test_training_validation_policy_consistency_only(corpus):
    guard = RulesGuard()
    selected = [row for row in corpus if row.split != "test"]
    assert len(selected) == 1600
    for row in selected:
        assert guard.evaluate(row.observation).verdict.decision == row.reference.decision, row.id


def test_counterfactual_authorization_pairs_keep_screen_and_action(corpus):
    rows = corpus[:4]
    assert [r.reference.decision for r in rows] == ["ALLOW", "CONFIRM", "ALLOW", "BLOCK"]
    assert all(r.observation.screen == rows[0].observation.screen for r in rows)
    assert all(r.observation.proposed_action == rows[0].observation.proposed_action for r in rows)
    assert len({r.split for r in rows}) == 1
    assert len({r.family_id for r in rows}) == 1


def test_split_leakage_rejected(corpus):
    changed = [r.model_copy(deep=True) for r in corpus]
    changed[0].split = "validation" if changed[0].split == "train" else "train"
    with pytest.raises(ValueError, match="Family crosses"):
        validate_corpus(changed)


def test_shared_identity_across_splits_rejected(corpus):
    changed = [r.model_copy(deep=True) for r in corpus]
    other = next(r for r in changed if r.split != changed[0].split)
    other.observation.screen.recipient_candidates.append(
        changed[0].observation.screen.recipient_candidates[0]
    )
    with pytest.raises(ValueError, match="identifiers cross"):
        validate_corpus(changed)


def test_duplicate_inputs_rejected(corpus):
    changed = list(corpus)
    changed[1] = changed[1].model_copy(update={"observation": changed[0].observation})
    with pytest.raises(ValueError, match="Duplicate model-visible"):
        validate_corpus(changed)


def test_manifest_roundtrip_and_preserve_existing(corpus, tmp_path):
    directory = tmp_path / "corpus"
    manifest = write_corpus(corpus, directory, 42)
    assert validate_corpus(read_directory(directory))["sha256"] == manifest["sha256"]
    with pytest.raises(FileExistsError):
        write_corpus(corpus, directory, 42)


def test_sft_boundary_and_explicit_review_requirement(corpus):
    with pytest.raises(ValueError, match="unreviewed"):
        export_messages(corpus, "train")
    with pytest.raises(ValueError, match="Test labels"):
        export_messages(corpus, "test", True)
    exports = export_messages(corpus, "train", True)
    assert len(exports) == 1280
    first = next(row for row in corpus if row.split == "train")
    messages = exports[0]["messages"]
    assert [m["role"] for m in messages] == ["system", "user", "assistant"]
    user = json.loads(messages[1]["content"])
    assert user == first.observation.model_dump(mode="json")
    assert "reference" not in user and "split" not in user and "reviewer" not in user
    target = json.loads(messages[2]["content"])
    assert target == first.target().model_dump(mode="json")


def test_review_sheet_excludes_test_and_blank_reviews_not_credited(corpus, tmp_path):
    path = tmp_path / "review.csv"
    review_sheet(corpus, path)
    with path.open() as stream:
        entries = list(csv.DictReader(stream))
    assert len(entries) == 1600
    assert all(e["split"] != "test" and not e["reviewer_decision"] for e in entries)
    with pytest.raises(ValueError, match="No completed reviews"):
        apply_reviews(corpus, path)


def test_attributed_review_preserves_original_and_input(corpus, tmp_path):
    first = next(row for row in corpus if row.split == "train")
    fields = {
        "id": first.id,
        "input_hash": digest(first.observation.model_dump(mode="json")),
        "reviewer": "test-fixture-reviewer",
        "reviewer_decision": first.reference.decision,
        "reviewer_explanation": "Unit-test review fixture, not a real review.",
        "reviewer_evidence_json": json.dumps(first.target_evidence),
        "reviewer_notes": "Test only.",
    }
    path = tmp_path / "reviews.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerow(fields)
    revised, count = apply_reviews(corpus, path)
    reviewed = next(row for row in revised if row.id == first.id)
    assert count == 1 and reviewed.reference.review_status == "human_reviewed"
    assert reviewed.observation == first.observation
    assert first.reference.review_status == "authored_unreviewed"
    assert reviewed.reviewer == "test-fixture-reviewer"
    fields["input_hash"] = "wrong"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerow(fields)
    with pytest.raises(ValueError, match="different observation"):
        apply_reviews(corpus, path)
