# models/model_v2.py
"""
Model V2 - Improved classification model
Enhanced with phrase matching and negation handling
"""

import re


def predict(text):
    """
    V2 classifier - improved with phrase matching and negation.
    Returns: {"label": str, "confidence": float, "version": str}
    """
    if not text or not text.strip():
        return {"label": "general", "confidence": 0.3, "version": "v2"}
    
    text_lower = text.lower()
    
    # Check for negation patterns - improved to handle multiple words between negation and action
    negation_pattern = r'\b(not|no|never|dont|don\'t)\b.{0,30}\b(cancel|unsubscribe|terminate)\b'
    if re.search(negation_pattern, text_lower):
        # "I do NOT want to cancel" should not be cancellation
        return {"label": "general", "confidence": 0.70, "version": "v2"}
    
    # Enhanced phrase matching (V2 improvement)
    if any(phrase in text_lower for phrase in ["charged twice", "double charge", "refund request"]):
        return {"label": "billing", "confidence": 0.90, "version": "v2"}
    
    if any(phrase in text_lower for phrase in ["app crash", "won't start", "error message"]):
        return {"label": "technical", "confidence": 0.90, "version": "v2"}
    
    if any(phrase in text_lower for phrase in ["cancel subscription", "close account", "stop billing"]):
        return {"label": "cancellation", "confidence": 0.90, "version": "v2"}
    
    # Fallback to single keyword matching (like V1)
    if any(word in text_lower for word in ["bill", "charge", "payment", "invoice"]):
        return {"label": "billing", "confidence": 0.75, "version": "v2"}
    
    if any(word in text_lower for word in ["crash", "error", "bug", "broken"]):
        return {"label": "technical", "confidence": 0.75, "version": "v2"}
    
    if any(word in text_lower for word in ["cancel", "unsubscribe", "terminate"]):
        return {"label": "cancellation", "confidence": 0.75, "version": "v2"}
    
    return {"label": "general", "confidence": 0.60, "version": "v2"}