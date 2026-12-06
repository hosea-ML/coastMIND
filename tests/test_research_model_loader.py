"""Tests for the pretrained CoastMind research model loader."""

from src.research.model_loader import (
    MODEL_NAME,
    TARGET_CONTEXT_LENGTH,
    load_research_model,
)


def test_load_research_model_from_local_cache():
    """Load the pretrained model without downloading files."""
    research_model = load_research_model(local_files_only=True)

    assert research_model.model_name == MODEL_NAME
    assert research_model.device == "cpu"
    assert research_model.model.training is False
    assert research_model.model_context_length == 32768
    assert research_model.target_context_length == TARGET_CONTEXT_LENGTH
    assert research_model.target_context_length == 8192
    assert research_model.tokenizer is not None