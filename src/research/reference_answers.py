
"""Source-backed draft reference answers for CoastMind evaluation.

These answers are scientific evaluation baselines, not yet independently
validated gold-standard answers. Source relevance and scientific claims
require human review before benchmark release.
"""

REFERENCE_BENCHMARK_VERSION = "1.1-draft"

REFERENCE_ANSWERS = {
    "CM-E01": {
        "topic": "Tidal currents and sediment transport",
        "reference_status": "draft_needs_review",
        "answer": (
            "Tidal currents influence sediment transport by exerting "
            "forces on the bed and moving sediment through an estuary. "
            "When bed shear stress becomes sufficient to overcome the "
            "resistance of the bed, sediment may be eroded or entrained. "
            "It can then travel as suspended load within the water column "
            "or as bedload moving close to the bed. When flow conditions "
            "allow particles to settle, deposition may occur. Current "
            "velocity, bed shear stress, sediment grain size and cohesion, "
            "sediment availability, and estuary geometry and bathymetry "
            "all influence these processes. Stronger currents may increase "
            "local transport capacity, but they do not necessarily produce "
            "net sediment export from the estuary: transport direction, "
            "tidal timing, sediment supply, and deposition also matter."
        ),
        "sources": ["S01", "S02"],
    },
    "CM-E02": {
        "topic": "Ebb and flood sediment transport",
        "reference_status": "draft_needs_review",
        "answer": (
            "Sediment transport can differ between ebb and flood tides "
            "because the two phases may have different current velocities, "
            "durations, and bed shear stresses. This inequality is known "
            "as tidal asymmetry. River discharge can alter the balance "
            "between seaward and landward flow, while sediment availability, "
            "grain properties, settling, and resuspension affect how much "
            "material each phase carries. Net transport reflects the "
            "combined sediment flux over time, rather than current speed "
            "at a single moment. Ebb-dominant, flood-dominant, or nearly "
            "balanced transport may occur depending on local hydrodynamics, "
            "sediment characteristics, and estuary morphology. Therefore, "
            "neither ebb transport nor flood transport should be assumed "
            "to dominate without observations or a suitable analysis."
        ),
        "sources": ["S02"],
    },
    "CM-E03": {
        "topic": "Satellite-derived shoreline change",
        "reference_status": "draft_needs_review",
        "answer": (
            "Satellite imagery can support shoreline-change monitoring "
            "over large areas and across multiple dates, but the reliability "
            "of the results depends on the shoreline indicator, sensor "
            "resolution, image georeferencing and registration, water level, "
            "tides, wave conditions, image quality, and the shoreline "
            "extraction method. A waterline observed in an image is not "
            "automatically equivalent to a fixed shoreline datum such as "
            "the mean sea level contour. Differences in water level between "
            "images can create apparent movement that is not entirely "
            "caused by long-term shoreline change. Cloud contamination "
            "and poor image quality can also reduce reliability. Researchers "
            "should apply consistent methods across dates, document "
            "corrections and assumptions, quantify uncertainty, and validate "
            "derived shorelines against suitable field surveys or other "
            "independent reference data. Accuracy must be assessed for the "
            "specific site and method; it should not be assumed to be "
            "identical across coastlines or observation dates."
        ),
        "sources": ["S03"],
    },
    "CM-E04": {
        "topic": "InSAR and coastal subsidence",
        "reference_status": "draft_needs_review",
        "answer": (
            "Interferometric Synthetic Aperture Radar (InSAR) compares "
            "the radar phase from SAR acquisitions to estimate changes "
            "in the radar signal's path length. With suitable processing, "
            "a time series can estimate surface displacement along the "
            "radar line of sight. Interferometric coherence helps indicate "
            "whether phase information is sufficiently consistent for "
            "reliable interpretation. However, atmospheric delays, orbital "
            "errors, decorrelation, processing choices, and the reference "
            "area or reference assumptions can affect the results. "
            "Line-of-sight displacement is not the same as absolute "
            "elevation, and a displacement signal alone does not prove "
            "that the ground is subsiding: motion may have horizontal and "
            "vertical components, and the radar observes only its "
            "line-of-sight component. Reliable coastal subsidence analysis "
            "should examine time-series behaviour, data quality, reference "
            "choices, and alternative explanations, and where possible "
            "compare the results with GNSS, levelling, or other independent "
            "ground observations."
        ),
        "sources": ["S04", "S05"],
    },
    "CM-E05": {
        "topic": "Observations, predictions, and scenarios",
        "reference_status": "draft_needs_review",
        "answer": (
            "A measured observation is information obtained from an actual "
            "measurement, such as a surveyed shoreline position or a GNSS "
            "displacement record. Observations have measurement uncertainty "
            "and may also contain sampling, processing, or representativeness "
            "limitations. A model prediction is an estimate produced by a "
            "model from specified inputs, assumptions, and model structure; "
            "it is not a direct measurement and should be evaluated against "
            "appropriate observations where possible. A future scenario is "
            "a coherent, plausible description of one possible future under "
            "specified assumptions or conditions. A scenario is not a "
            "guaranteed outcome or necessarily the most likely prediction. "
            "Coastal studies should clearly label observations, model "
            "predictions, and scenarios; document their data and assumptions; "
            "validate predictions where suitable observations exist; and "
            "communicate uncertainty and limitations. The meaning of each "
            "result depends on how it was produced and what assumptions "
            "support it."
        ),
        "sources": ["S06"],
    },
}
