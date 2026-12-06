"""Load the pretrained language model for CoastMind research."""

from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
TARGET_CONTEXT_LENGTH = 8192


@dataclass
class ResearchModel:
    """Hold the pretrained model, tokenizer, and context settings."""

    model: object
    tokenizer: object
    model_name: str
    model_context_length: int
    target_context_length: int
    device: str


def load_research_model(
    model_name: str = MODEL_NAME,
    local_files_only: bool = False,
) -> ResearchModel:
    """Load a pretrained model and tokenizer into memory."""

    device = "cpu"

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        local_files_only=local_files_only,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        local_files_only=local_files_only,
    )

    model.to(device)
    model.eval()

    model_context_length = int(model.config.max_position_embeddings)

    if model_context_length < TARGET_CONTEXT_LENGTH:
        raise ValueError(
            f"Model context capacity ({model_context_length}) is below "
            f"CoastMind's target ({TARGET_CONTEXT_LENGTH})."
        )

    return ResearchModel(
        model=model,
        tokenizer=tokenizer,
        model_name=model_name,
        model_context_length=model_context_length,
        target_context_length=TARGET_CONTEXT_LENGTH,
        device=device,
    )