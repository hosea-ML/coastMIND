
"""Tests for CoastMind's pretrained research generation service."""

import pytest

from src.research.generation_service import generate_answer
from src.research.model_loader import load_research_model


@pytest.fixture(scope="module")
def research_model():
    """Load the local model once for this test module."""
    return load_research_model(local_files_only=True)


def test_generate_answer_returns_expected_fields(research_model):
    result = generate_answer(
        research_model,
        "Explain how tides influence sediment transport in an estuary.",
        max_new_tokens=40,
    )

    assert result["question"].startswith("Explain how tides")
    assert isinstance(result["answer"], str)
    assert len(result["answer"]) > 0
    assert result["input_tokens"] > 0
    assert 0 < result["output_tokens"] <= 40
    assert result["context_limit"] == 8192
    assert result["device"] == "cpu"


def test_generate_answer_rejects_empty_question(research_model):
    with pytest.raises(ValueError, match="Question cannot be empty"):
        generate_answer(research_model, "   ")


@pytest.mark.parametrize("token_limit", [0, -1, 1025])
def test_generate_answer_rejects_invalid_output_limit(
    research_model, token_limit
):
    with pytest.raises(ValueError, match="max_new_tokens"):
        generate_answer(
            research_model,
            "What is an estuary?",
            max_new_tokens=token_limit,
        )
