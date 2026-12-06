
"""Tests for CoastMind's scientific reference-answer dataset."""

from src.research.evaluation_set import EVALUATION_SET
from src.research.reference_answers import (
    REFERENCE_ANSWERS,
    REFERENCE_BENCHMARK_VERSION,
)
from src.research.reference_sources import REFERENCE_SOURCES


def test_reference_answers_cover_all_benchmark_questions():
    benchmark_ids = {item["id"] for item in EVALUATION_SET}
    reference_ids = set(REFERENCE_ANSWERS)

    assert reference_ids == benchmark_ids


def test_reference_answers_are_non_empty():
    for question_id, reference in REFERENCE_ANSWERS.items():
        assert reference["answer"].strip(), (
            f"{question_id} has an empty reference answer"
        )


def test_reference_answers_use_registered_sources():
    for question_id, reference in REFERENCE_ANSWERS.items():
        assert reference["sources"], (
            f"{question_id} has no registered sources"
        )

        for source_id in reference["sources"]:
            assert source_id in REFERENCE_SOURCES, (
                f"{question_id} references unknown source {source_id}"
            )


def test_reference_answers_remain_marked_for_review():
    for question_id, reference in REFERENCE_ANSWERS.items():
        assert reference["reference_status"] == "draft_needs_review", (
            f"{question_id} must remain marked for scientific review"
        )


def test_registered_sources_have_required_fields():
    required_fields = {
        "title",
        "publisher",
        "year",
        "doi",
        "url",
        "source_type",
        "verification_status",
    }

    for source_id, source in REFERENCE_SOURCES.items():
        missing = required_fields - set(source)

        assert not missing, (
            f"{source_id} is missing fields: {sorted(missing)}"
        )


def test_benchmark_version_is_declared():
    assert REFERENCE_BENCHMARK_VERSION
