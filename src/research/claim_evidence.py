
"""Claim-level evidence records for CoastMind's research benchmark.

Evidence links are provisional until a human reviewer checks the
original source passage and confirms that it supports the claim.
"""

CLAIM_EVIDENCE = {
    "CM-E01": [
        {
            "claim_id": "CM-E01-C01",
            "claim": (
                "Tidal currents exert forces on the bed and can move "
                "sediment through an estuary."
            ),
            "source_ids": ["S02"],
            "evidence_location": None,
            "supporting_excerpt": None,
            "evidence_review_status": "not_verified",
            "reviewer_notes": (
                "Check the original source for direct support. "
                "Do not infer a supporting passage from the title alone."
            ),
        },
        {
            "claim_id": "CM-E01-C02",
            "claim": (
                "Sediment transport can occur as suspended load "
                "or as bedload."
            ),
            "source_ids": ["S02"],
            "evidence_location": None,
            "supporting_excerpt": None,
            "evidence_review_status": "not_verified",
            "reviewer_notes": (
                "Locate a relevant passage in the original article "
                "before treating this source as evidence."
            ),
        },
        {
            "claim_id": "CM-E01-C03",
            "claim": (
                "Stronger currents do not necessarily produce net "
                "sediment export from an estuary."
            ),
            "source_ids": ["S02"],
            "evidence_location": None,
            "supporting_excerpt": None,
            "evidence_review_status": "not_verified",
            "reviewer_notes": (
                "Verify the relationship between tidal asymmetry, "
                "river flow, and net sediment transport in the article."
            ),
        },
    ],
}
