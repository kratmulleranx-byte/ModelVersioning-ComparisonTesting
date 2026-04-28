# tests/test_model_comparison.py
"""
Model Versioning & Comparison Testing

Tests behavioral differences between model versions.
Ensures new version doesn't regress on critical cases.
"""

import pytest
import pandas as pd
from pathlib import Path

# Import both model versions
from models import model_v1, model_v2


# ============================================================================
# DATA LOADING
# ============================================================================

DATA_DIR = Path(__file__).parent.parent / "data"

def load_critical_cases():
    """Load critical test cases"""
    return pd.read_csv(DATA_DIR / "critical_test_cases.csv")


# ============================================================================
# REGRESSION TESTS
# V2 should not perform worse than V1 on critical cases
# ============================================================================

def test_v2_no_regressions_on_high_priority_cases():
    """V2 should not regress on high-priority test cases"""
    df = load_critical_cases()
    high_priority = df[df["priority"] == "high"]
    
    regressions = []
    
    for _, row in high_priority.iterrows():
        text = row["text"]
        expected = row["expected_label"]
        
        v1_result = model_v1.predict(text)
        v2_result = model_v2.predict(text)
        
        v1_correct = v1_result["label"] == expected
        v2_correct = v2_result["label"] == expected
        
        # Regression: V1 was correct, V2 is wrong
        if v1_correct and not v2_correct:
            regressions.append({
                "text": text,
                "expected": expected,
                "v1_label": v1_result["label"],
                "v2_label": v2_result["label"]
            })
    
    assert len(regressions) == 0, \
        f"Found {len(regressions)} regressions:\n{regressions}"


def test_v2_no_regressions_on_critical_cases():
    """V2 must not regress on critical test cases"""
    df = load_critical_cases()
    critical = df[df["priority"] == "critical"]
    
    regressions = []
    
    for _, row in critical.iterrows():
        text = row["text"]
        expected = row["expected_label"]
        
        v1_result = model_v1.predict(text)
        v2_result = model_v2.predict(text)
        
        v1_correct = v1_result["label"] == expected
        v2_correct = v2_result["label"] == expected
        
        if v1_correct and not v2_correct:
            regressions.append({
                "text": text,
                "expected": expected,
                "v1_label": v1_result["label"],
                "v2_label": v2_result["label"]
            })
    
    # Critical cases: ZERO tolerance for regressions
    assert len(regressions) == 0, \
        f"CRITICAL: Found regressions on critical cases:\n{regressions}"


# ============================================================================
# IMPROVEMENT TESTS
# V2 should fix known V1 issues
# ============================================================================

def test_v2_fixes_negation_handling():
    """V2 should correctly handle negation (V1 known issue)"""
    text = "I do NOT want to cancel"
    
    v1_result = model_v1.predict(text)
    v2_result = model_v2.predict(text)
    
    # V1 incorrectly classifies this as cancellation (keyword "cancel")
    # V2 should fix this
    assert v2_result["label"] != "cancellation", \
        "V2 should handle negation correctly"
    assert v2_result["label"] == "general", \
        f"Expected 'general', got '{v2_result['label']}'"


def test_v2_improves_phrase_matching():
    """V2 should have better phrase-level understanding"""
    test_cases = [
        ("charged twice", "billing"),
        ("app crash", "technical"),
        ("cancel subscription", "cancellation"),
    ]
    
    improvements = 0
    
    for text, expected in test_cases:
        v1_result = model_v1.predict(text)
        v2_result = model_v2.predict(text)
        
        # Count cases where V2 is more confident than V1
        if v2_result["label"] == expected and v2_result["confidence"] > v1_result["confidence"]:
            improvements += 1
    
    # V2 should show improvements in at least 2/3 cases
    assert improvements >= 2, \
        f"V2 only improved {improvements}/3 phrase matching cases"


# ============================================================================
# CONFIDENCE COMPARISON TESTS
# V2 should have higher confidence on clear cases
# ============================================================================

def test_v2_has_higher_confidence_on_clear_cases():
    """V2 should be more confident on unambiguous inputs"""
    clear_cases = [
        "I was charged twice this month",
        "My app crashes on startup",
        "Please cancel my subscription"
    ]
    
    higher_confidence_count = 0
    
    for text in clear_cases:
        v1_result = model_v1.predict(text)
        v2_result = model_v2.predict(text)
        
        if v2_result["confidence"] > v1_result["confidence"]:
            higher_confidence_count += 1
    
    # V2 should have higher confidence in at least 2/3 cases
    assert higher_confidence_count >= 2, \
        f"V2 only had higher confidence in {higher_confidence_count}/3 cases"


def test_v2_maintains_low_confidence_on_ambiguous_cases():
    """V2 should still show uncertainty on ambiguous inputs"""
    ambiguous_cases = [
        "help",
        "question",
        "info"
    ]
    
    for text in ambiguous_cases:
        v2_result = model_v2.predict(text)
        
        # Should have low confidence for truly ambiguous cases
        assert v2_result["confidence"] < 0.8, \
            f"V2 too confident on ambiguous input '{text}': {v2_result['confidence']}"


# ============================================================================
# BEHAVIORAL CONSISTENCY TESTS
# Both versions should agree on easy cases
# ============================================================================

def test_both_versions_agree_on_obvious_cases():
    """Both versions should agree on clear-cut cases"""
    obvious_cases = [
        ("I need a refund", "billing"),
        ("Software is broken", "technical"),
        ("Delete my account", "cancellation"),
    ]
    
    disagreements = []
    
    for text, expected in obvious_cases:
        v1_result = model_v1.predict(text)
        v2_result = model_v2.predict(text)
        
        if v1_result["label"] != v2_result["label"]:
            disagreements.append({
                "text": text,
                "v1_label": v1_result["label"],
                "v2_label": v2_result["label"]
            })
    
    # Both versions should agree on obvious cases
    assert len(disagreements) == 0, \
        f"Versions disagree on obvious cases:\n{disagreements}"


# ============================================================================
# EDGE CASE COMPARISON TESTS
# Both versions should handle edge cases safely
# ============================================================================

def test_both_versions_handle_empty_input():
    """Both versions should handle empty input gracefully"""
    v1_result = model_v1.predict("")
    v2_result = model_v2.predict("")
    
    # Both should return valid schema
    assert "label" in v1_result
    assert "label" in v2_result
    
    # Both should default to "general"
    assert v1_result["label"] == "general"
    assert v2_result["label"] == "general"


def test_both_versions_handle_very_long_input():
    """Both versions should handle very long input without crashing"""
    long_text = "I need help with billing. " * 100
    
    v1_result = model_v1.predict(long_text)
    v2_result = model_v2.predict(long_text)
    
    # Both should return valid schema
    assert "label" in v1_result
    assert "label" in v2_result
    
    # Both should detect "billing" keyword
    assert v1_result["label"] == "billing"
    assert v2_result["label"] == "billing"


# ============================================================================
# PERFORMANCE METRICS COMPARISON
# Track overall accuracy improvements
# ============================================================================

def test_v2_has_better_overall_accuracy():
    """V2 should have better overall accuracy on all test cases"""
    df = load_critical_cases()
    
    v1_correct = 0
    v2_correct = 0
    
    for _, row in df.iterrows():
        text = row["text"]
        expected = row["expected_label"]
        
        v1_result = model_v1.predict(text)
        v2_result = model_v2.predict(text)
        
        if v1_result["label"] == expected:
            v1_correct += 1
        
        if v2_result["label"] == expected:
            v2_correct += 1
    
    v1_accuracy = v1_correct / len(df)
    v2_accuracy = v2_correct / len(df)
    
    # V2 should be at least as good as V1, ideally better
    assert v2_accuracy >= v1_accuracy, \
        f"V2 accuracy ({v2_accuracy:.2%}) worse than V1 ({v1_accuracy:.2%})"


def test_v2_accuracy_improvement_report():
    """Generate accuracy improvement report"""
    df = load_critical_cases()
    
    v1_correct = 0
    v2_correct = 0
    improvements = []
    
    for _, row in df.iterrows():
        text = row["text"]
        expected = row["expected_label"]
        
        v1_result = model_v1.predict(text)
        v2_result = model_v2.predict(text)
        
        v1_match = v1_result["label"] == expected
        v2_match = v2_result["label"] == expected
        
        if v1_match:
            v1_correct += 1
        if v2_match:
            v2_correct += 1
        
        # Track improvements (V1 wrong, V2 correct)
        if not v1_match and v2_match:
            improvements.append(text)
    
    v1_accuracy = v1_correct / len(df)
    v2_accuracy = v2_correct / len(df)
    
    print(f"\n=== Model Version Comparison ===")
    print(f"V1 Accuracy: {v1_accuracy:.1%} ({v1_correct}/{len(df)})")
    print(f"V2 Accuracy: {v2_accuracy:.1%} ({v2_correct}/{len(df)})")
    print(f"Improvements: {len(improvements)} cases")
    
    if improvements:
        print(f"\nCases fixed by V2:")
        for text in improvements[:5]:  # Show first 5
            print(f"  - {text}")
    
    # This test always passes - it's for reporting only
    assert True

