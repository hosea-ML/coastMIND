
from src.research.claim_evidence import CLAIM_EVIDENCE
from src.research.evaluation_set import EVALUATION_SET
from src.research.reference_sources import REFERENCE_SOURCES


def test_claim_evidence_uses_valid_benchmark_ids():
    benchmark_ids = {item["id"] for item in EVALUATION_SET}

    assert set(CLAIM_EVIDENCE).issubset(benchmark_ids)


def test_claim_evidence_uses_registered_source_ids():
    for claims in CLAIM_EVIDENCE.values():
        for claim in claims:
            for source_id in claim["source_ids"]:
                assert source_id in REFERENCE_SOURCES


def test_claims_remain_unverified_until_evidence_is_checked():
    for claims in CLAIM_EVIDENCE.values():
        for claim in claims:
            assert claim["evidence_review_status"] == "not_verified"
            assert claim["evidence_location"] is None
            assert claim["supporting_excerpt"] is None


def test_claim_ids_are_unique():
    claim_ids = [
        claim["claim_id"]
        for claims in CLAIM_EVIDENCE.values()
        for claim in claims
    ]

    assert len(claim_ids) == len(set(claim_ids))
