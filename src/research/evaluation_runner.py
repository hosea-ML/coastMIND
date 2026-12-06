"""Run preliminary scientific evaluations for CoastMind."""

import json
from datetime import datetime, timezone
from pathlib import Path

from src.research.evaluation_set import EVALUATION_SET
from src.research.generation_service import generate_answer
from src.research.model_loader import ResearchModel
from src.research.claim_evidence import CLAIM_EVIDENCE
from src.research.reference_sources import REFERENCE_SOURCES
from src.research.reference_answers import (
    REFERENCE_ANSWERS,
    REFERENCE_BENCHMARK_VERSION,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "outputs" / "research_evaluations"


def evaluate_concepts(
    answer: str,
    expected_concepts: list[str],
) -> dict:
    """Check whether expected concept phrases appear in an answer.

    This is a preliminary keyword check, not a scientific correctness test.
    """
    normalized_answer = answer.casefold()

    found = [
        concept
        for concept in expected_concepts
        if concept.casefold() in normalized_answer
    ]

    missing = [
        concept
        for concept in expected_concepts
        if concept.casefold() not in normalized_answer
    ]

    return {
        "found_concepts": found,
        "missing_concepts": missing,
        "concepts_found": len(found),
        "concepts_expected": len(expected_concepts),
    }


def flag_critical_phrases(
    answer: str,
    critical_errors: list[str],
) -> list[str]:
    """Flag configured phrases for human review.

    Phrase matching cannot determine whether a claim is actually erroneous.
    """
    normalized_answer = answer.casefold()

    return [
        phrase for phrase in critical_errors if phrase.casefold() in normalized_answer
    ]


def get_reference_source_details(source_ids: list[str]) -> list[dict]:
    """Return registered metadata for the supplied reference source IDs."""
    details = []

    for source_id in source_ids:
        source = REFERENCE_SOURCES.get(source_id)

        if source is None:
            details.append(
                {
                    "source_id": source_id,
                    "metadata_status": "missing_from_source_register",
                }
            )
            continue

        details.append(
            {
                "source_id": source_id,
                "title": source["title"],
                "publisher": source["publisher"],
                "year": source["year"],
                "doi": source["doi"],
                "url": source["url"],
                "source_type": source["source_type"],
                "verification_status": source["verification_status"],
            }
        )

    return details


def run_evaluation(
    research_model: ResearchModel,
    max_new_tokens: int = 600,
) -> dict:
    """Generate and record preliminary results for all benchmark questions."""
    results = []

    for item in EVALUATION_SET:
        print(f"Evaluating {item['id']}: {item['topic']}")

        generated = generate_answer(
            research_model=research_model,
            question=item["question"],
            max_new_tokens=max_new_tokens,
        )

        answer = generated["answer"]
        reference = REFERENCE_ANSWERS.get(item["id"])
        possibly_truncated = generated["output_tokens"] >= max_new_tokens

        results.append(
            {
                "id": item["id"],
                "topic": item["topic"],
                "question": item["question"],
                "reference_answer": (reference["answer"] if reference else None),
                "reference_sources": (reference["sources"] if reference else []),
                "reference_review_status": (
                    reference["reference_status"] if reference else "missing_reference"
                ),
                "reference_source_details": get_reference_source_details(
                    reference["sources"] if reference else []
                ),
                "claim_evidence": CLAIM_EVIDENCE.get(item["id"], []),
                "answer": answer,
                "possibly_truncated": possibly_truncated,
                "truncation_warning": (
                    "Answer reached its generation-token limit; "
                    "check whether it is incomplete."
                    if possibly_truncated
                    else None
                ),
                "input_tokens": generated["input_tokens"],
                "output_tokens": generated["output_tokens"],
                "context_limit": generated["context_limit"],
                "concept_check": evaluate_concepts(
                    answer,
                    item["expected_concepts"],
                ),
                "critical_phrases_for_review": flag_critical_phrases(
                    answer,
                    item["critical_errors"],
                ),
                "scientific_review_status": "not_reviewed",
            }
        )

    report = {
        "benchmark": "CoastMind Scientific Evaluation Set v1",
        "reference_benchmark_version": REFERENCE_BENCHMARK_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_name": research_model.model_name,
        "device": research_model.device,
        "evaluation_type": "preliminary_keyword_screening",
        "scientific_correctness_verified": False,
        "results": results,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report_path = RESULTS_DIR / f"evaluation_{timestamp}.json"

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)

    print(f"\nEvaluation report saved to: {report_path}")

    for result in results:
        check = result["concept_check"]
        print(
            f"{result['id']}: "
            f"{check['concepts_found']}/{check['concepts_expected']} "
            "concept phrases found; "
            f"{len(result['critical_phrases_for_review'])} "
            "critical phrases flagged for review."
        )

    return report
