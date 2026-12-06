import json

from src.research import evaluation_runner


class FakeResearchModel:
    model_name = "test-model"
    device = "cpu"


def test_report_includes_reference_answers_and_sources(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(
        evaluation_runner,
        "RESULTS_DIR",
        tmp_path,
    )

    monkeypatch.setattr(
        evaluation_runner,
        "generate_answer",
        lambda **kwargs: {
            "answer": "A test scientific answer.",
            "input_tokens": 10,
            "output_tokens": 5,
            "context_limit": 8192,
        },
    )

    report = evaluation_runner.run_evaluation(
        research_model=FakeResearchModel(),
        max_new_tokens=20,
    )

    assert (
        report["reference_benchmark_version"]
        == evaluation_runner.REFERENCE_BENCHMARK_VERSION
    )

    assert len(report["results"]) == 5

    for result in report["results"]:
        reference = evaluation_runner.REFERENCE_ANSWERS[result["id"]]

        assert result["answer"] == "A test scientific answer."
        assert result["reference_answer"] == reference["answer"]
        assert result["reference_sources"] == reference["sources"]
        assert result["reference_review_status"] == "draft_needs_review"
        assert result["scientific_review_status"] == "not_reviewed"

    report_files = list(tmp_path.glob("evaluation_*.json"))
    assert len(report_files) == 1

    saved_report = json.loads(report_files[0].read_text(encoding="utf-8"))

    assert len(saved_report["results"]) == 5
    assert saved_report["scientific_correctness_verified"] is False


def test_report_includes_reference_source_details():
    source_details = evaluation_runner.get_reference_source_details(["S03"])

    assert len(source_details) == 1

    source = source_details[0]

    assert source["source_id"] == "S03"
    assert source["title"] == (
        "Benchmarking satellite-derived shoreline mapping algorithms"
    )
    assert source["publisher"] == "Communications Earth & Environment"
    assert source["year"] == 2023
    assert source["verification_status"] == ("metadata_and_relevance_verified")
    assert source["url"].startswith("https://")


def test_missing_reference_source_is_flagged():
    source_details = evaluation_runner.get_reference_source_details(["S99"])

    assert source_details == [
        {
            "source_id": "S99",
            "metadata_status": "missing_from_source_register",
        }
    ]
def test_evaluation_report_includes_claim_evidence():
    claims = evaluation_runner.CLAIM_EVIDENCE["CM-E01"]

    assert len(claims) == 3
    assert all(
        claim["evidence_review_status"] == "not_verified"
        for claim in claims
    )