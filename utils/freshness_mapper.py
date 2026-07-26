def map_confidence_to_freshness(raw_freshness: str, confidence: float) -> str:
    """
    raw_freshness: 'fresh' atau 'spoiled' (2 label asli dari model)
    confidence: confidence score dari prediksi model (0-1)
    """
    if raw_freshness == "spoiled":
        return "Spoiled"
    if raw_freshness == "fresh":
        return "Fresh" if confidence >= 0.75 else "Ripe"
    return "Unknown"


FOOD_RECOMMENDATION = {
    "Fresh":   {"action": "Consume", "description": "Makanan masih segar, aman dikonsumsi langsung."},
    "Ripe":    {"action": "Consume Soon", "description": "Segera konsumsi atau olah sebelum kualitasnya menurun."},
    "Spoiled": {"action": "Compost", "description": "Sudah tidak layak konsumsi, cocok dijadikan kompos."},
}