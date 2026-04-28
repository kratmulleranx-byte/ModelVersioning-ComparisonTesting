# models/model_v1.py
"""
Model V1 - Original classification model
Simple keyword-based classifier (baseline)
"""


def predict(text):
    """
    V1 classifier - basic keyword matching.
    Returns: {"label": str, "confidence": float, "version": str}
    """
    if not text or not text.strip():
        return {"label": "general", "confidence": 0.3, "version": "v1"}
    
    text_lower = text.lower()
    
    # Simple keyword matching
    if any(word in text_lower for word in ["bill", "charge", "payment", "invoice"]):
        return {"label": "billing", "confidence": 0.75, "version": "v1"}
    
    if any(word in text_lower for word in ["crash", "error", "bug", "broken"]):
        return {"label": "technical", "confidence": 0.75, "version": "v1"}
    
    if any(word in text_lower for word in ["cancel", "unsubscribe", "terminate"]):
        return {"label": "cancellation", "confidence": 0.75, "version": "v1"}
    
    return {"label": "general", "confidence": 0.60, "version": "v1"}