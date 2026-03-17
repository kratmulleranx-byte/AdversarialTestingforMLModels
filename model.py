# model.py
"""
Lightweight mock ML classifier for adversarial testing demo.
Simulates a support ticket classification system.
"""

import re
import random


def classify_ticket(text):
    """
    Classifies support ticket into: billing, technical, cancellation, or general.
    
    Returns:
        dict: {"intent": str, "confidence": float}
    
    Handles edge cases gracefully:
    - Empty input → general with low confidence
    - Gibberish → general with low confidence
    - Valid keywords → appropriate intent with high confidence
    """
    
    # Handle None/empty input
    if text is None or not text.strip():
        return {"intent": "general", "confidence": 0.3}
    
    # Normalize
    normalized = text.strip().lower()
    
    # Handle extremely long inputs (>1000 chars)
    if len(normalized) > 1000:
        return {"intent": "general", "confidence": 0.4}
    
    # Check for gibberish (mostly non-alphabetic)
    alpha_ratio = sum(c.isalpha() for c in normalized) / len(normalized) if normalized else 0
    if alpha_ratio < 0.3:
        return {"intent": "general", "confidence": 0.35}
    
    # Keyword-based classification
    keywords = {
        "billing": ["bill", "charge", "payment", "invoice", "refund", "credit card"],
        "technical": ["crash", "error", "bug", "broken", "not working", "login"],
        "cancellation": ["cancel", "unsubscribe", "terminate", "close account"]
    }
    
    for intent, words in keywords.items():
        for keyword in words:
            if keyword in normalized:
                # Simulate slight variance in confidence
                confidence = 0.85 + random.uniform(-0.05, 0.05)
                return {"intent": intent, "confidence": round(confidence, 2)}
    
    # Fallback
    return {"intent": "general", "confidence": round(0.5 + random.uniform(-0.1, 0.1), 2)}