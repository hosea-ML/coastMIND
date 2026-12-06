
"""Generate research answers using CoastMind's pretrained model."""

import torch

from src.research.model_loader import ResearchModel


SYSTEM_PROMPT = (
    "You are CoastMind, a scientific research assistant "
    "specializing in coastal and marine science. "

    "When reference material is provided, treat it as the "
    "primary evidence for your answer. "

    "Answer only with claims directly supported by the "
    "provided reference material. Do not introduce "
    "unsupported facts, assumptions, statistics, causes, "
    "or consequences. "

    "Do not expand the answer with general knowledge "
    "when scientific evidence is insufficient. "

    "If the reference material cannot answer a question, "
    "say so explicitly. "

    "Distinguish source-supported findings from your own "
    "explanations. Never invent citations or measurements. "

    "Use clear scientific language, concise paragraphs, "
    "and relevant bullet points. "

    "Prioritize accuracy, evidence, and scientific "
    "integrity over answer length."
)



def generate_answer(
    research_model: ResearchModel,
    question: str,
    max_new_tokens: int = 256,
    context: str | None = None,
) -> dict:
    """Generate an answer, optionally grounded in retrieved evidence."""

    question = question.strip()

    if not question:
        raise ValueError("Question cannot be empty.")

    if not 1 <= max_new_tokens <= 1024:
        raise ValueError("max_new_tokens must be between 1 and 1024.")

    context = context.strip() if context else ""

    if context:
        user_content = (
            "SCIENTIFIC REFERENCE MATERIAL:\n"
            f"{context}\n\n"
            "USER QUESTION:\n"
            f"{question}\n\n"
            "Instructions: Use the reference material as evidence. "
            "Do not claim that it supports something it does not state. "
            "If the material does not adequately answer the question, "
            "identify the missing evidence. Clearly distinguish source "
            "information from your explanation."
        )
    else:
        user_content = question

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]

    prompt = research_model.tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = research_model.tokenizer(
        prompt,
        return_tensors="pt",
        add_special_tokens=False,
    )

    input_token_count = inputs["input_ids"].shape[1]
    context_limit = research_model.target_context_length

    if input_token_count > context_limit:
        raise ValueError(
            f"Input uses {input_token_count} tokens, exceeding "
            f"CoastMind's {context_limit}-token context limit."
        )

    output_limit = min(
        max_new_tokens,
        context_limit - input_token_count,
    )

    if output_limit < 1:
        raise ValueError("No context space remains for generating an answer.")

    inputs = {
        key: value.to(research_model.device)
        for key, value in inputs.items()
    }

    with torch.inference_mode():
        output = research_model.model.generate(
            **inputs,
            max_new_tokens=output_limit,
            do_sample=False,
            pad_token_id=research_model.tokenizer.eos_token_id,
        )

    generated_ids = output[0, input_token_count:]

    answer = research_model.tokenizer.decode(
        generated_ids,
        skip_special_tokens=True,
    ).strip()

    return {
        "question": question,
        "answer": answer,
        "input_tokens": input_token_count,
        "output_tokens": len(generated_ids),
        "context_limit": context_limit,
        "model_name": research_model.model_name,
        "device": research_model.device,
        "used_context": bool(context),
    }
