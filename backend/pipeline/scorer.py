WEIGHTS = {
    "nucleus_accumbens":  0.30,   # Purchase intent — highest weight
    "amygdala_zone":      0.25,   # Emotional resonance
    "hippocampal":        0.20,   # Memory — will they recall it?
    "fusiform_face_area": 0.12,   # Social attention
    "vmPFC":              0.13,   # Rational decision-making
    "anterior_cingulate": -0.00,  # Annoyance — not in NIS, reported separately
}

def compute_neural_impact_score(roi_scores: dict) -> dict:
    """
    Compute overall Neural Impact Score (NIS) from ROI scores.
    Returns NIS (0–100) plus individual region scores.
    """
    nis = sum(roi_scores.get(roi, 0) * w for roi, w in WEIGHTS.items())
    # Clamp to 0–100
    nis = max(0.0, min(100.0, nis))
    annoyance = roi_scores.get("anterior_cingulate", 0)
    return {
        "neural_impact_score": round(nis, 1),
        "annoyance_alert":     annoyance > 65,
        "annoyance_score":     annoyance,
        "roi_scores":          roi_scores,
        "grade": (
            "A" if nis >= 80 else
            "B" if nis >= 65 else
            "C" if nis >= 50 else
            "D" if nis >= 35 else "F"
        ),
    }
