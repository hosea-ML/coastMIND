
"""Scientific evaluation benchmark for CoastMind.

Reference concepts are evaluation criteria, not generated answers.
Scientific reference answers and citations will be added after verification.
"""

EVALUATION_SET = [
    {
        "id": "CM-E01",
        "topic": "Tidal currents and sediment transport",
        "question": (
            "How do tidal currents influence sediment transport "
            "in an estuary?"
        ),
        "expected_concepts": [
            "sediment entrainment",
            "erosion and deposition",
            "suspended and bedload transport",
            "current velocity and bed shear stress",
            "sediment properties",
            "estuary geometry and bathymetry",
        ],
        "critical_errors": [
            "Claiming that stronger currents always increase "
            "net sediment export",
            "Ignoring the possibility of deposition",
        ],
    },
    {
        "id": "CM-E02",
        "topic": "Ebb and flood sediment transport",
        "question": (
            "Why might sediment transport differ between ebb "
            "and flood tides in an estuary?"
        ),
        "expected_concepts": [
            "ebb and flood current velocities",
            "tidal asymmetry",
            "river discharge",
            "sediment availability",
            "settling and resuspension",
            "net transport depends on local conditions",
        ],
        "critical_errors": [
            "Claiming that ebb transport always exceeds flood transport",
            "Claiming that flood transport always exceeds ebb transport",
        ],
    },
    {
        "id": "CM-E03",
        "topic": "Satellite-derived shoreline change",
        "question": (
            "How reliably can satellite imagery be used to "
            "measure shoreline change?"
        ),
        "expected_concepts": [
            "shoreline indicator definition",
            "spatial resolution",
            "tide and water level",
            "image registration",
            "cloud and image quality",
            "uncertainty assessment",
            "consistent methods across observation dates",
        ],
        "critical_errors": [
            "Treating a satellite-derived shoreline as perfectly exact",
            "Ignoring water-level differences between images",
        ],
    },
    {
        "id": "CM-E04",
        "topic": "InSAR and coastal subsidence",
        "question": (
            "How can InSAR help identify coastal subsidence, "
            "and what are its limitations?"
        ),
        "expected_concepts": [
            "radar phase differences",
            "line-of-sight surface displacement",
            "interferometric coherence",
            "atmospheric and orbital errors",
            "reference assumptions",
            "ground validation using GNSS or other observations",
            "limitations in deformation interpretation",
        ],
        "critical_errors": [
            "Claiming that InSAR directly measures absolute elevation",
            "Treating every radar displacement signal as subsidence",
        ],
    },
    {
        "id": "CM-E05",
        "topic": "Observations, predictions, and scenarios",
        "question": (
            "What is the difference between a measured observation, "
            "a model prediction, and a future scenario in coastal science?"
        ),
        "expected_concepts": [
            "observations are measurements with uncertainty",
            "predictions are model estimates",
            "scenarios describe conditional possible futures",
            "assumptions and input data",
            "validation against observations",
            "uncertainty communication",
        ],
        "critical_errors": [
            "Presenting a scenario as a guaranteed future outcome",
            "Presenting a model prediction as a direct measurement",
        ],
    },
]

SCORING_RUBRIC = {
    "scientific_correctness": {
        "maximum": 2,
        "description": "Scientific claims are physically and conceptually sound.",
    },
    "completeness": {
        "maximum": 2,
        "description": "The answer covers the important concepts for the question.",
    },
    "evidence": {
        "maximum": 2,
        "description": "Claims are supported by relevant, verifiable sources.",
    },
    "uncertainty": {
        "maximum": 2,
        "description": "Limitations and dependence on local conditions are explained.",
    },
    "clarity": {
        "maximum": 2,
        "description": "The answer is understandable and appropriately structured.",
    },
}
