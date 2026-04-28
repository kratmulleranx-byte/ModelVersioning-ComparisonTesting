# Model Versioning & Comparison Testing

Testing behavioral differences between model versions to prevent regressions.

This is my lab project for exploring model version comparison — ensuring new model versions don't break critical functionality while introducing improvements.

## The Problem

You train a new model version. It has better overall accuracy. You deploy it.

Then production breaks on specific edge cases that the old model handled correctly.

**Common issues:**
- New model regresses on critical test cases
- Improvements in one area break another
- Confidence calibration changes unexpectedly
- Edge case handling deteriorates

Traditional accuracy metrics don't catch these behavioral regressions.

## The Approach

Version comparison testing validates that **V2 doesn't break what V1 got right**:

✅ **Regression detection** — V2 must not perform worse on critical cases  
✅ **Improvement validation** — V2 should fix known V1 issues  
✅ **Confidence comparison** — V2 should be more confident on clear cases  
✅ **Behavioral consistency** — Both versions should agree on obvious cases  
✅ **Edge case safety** — Both handle edge cases without crashing  
✅ **Accuracy tracking** — Overall performance improvement metrics  

## What This Tests

**Two Model Versions:**
- **V1**: Simple keyword-based classifier (baseline)
- **V2**: Enhanced with phrase matching + negation handling

**Test Coverage:**
- Zero regressions on high-priority cases
- Zero regressions on critical cases (zero tolerance)
- V2 fixes negation handling (known V1 issue)
- V2 improves phrase matching
- V2 has higher confidence on clear cases
- V2 maintains uncertainty on ambiguous cases
- Both versions agree on obvious cases
- Both handle edge cases safely
- Overall accuracy improvement tracking

## Running It
```
pip install -r requirements.txt
python -m pytest tests/test_model_comparison.py -v
```

**Expected output:**
```
collected 11 items

tests/test_model_comparison.py::test_v2_no_regressions_on_high_priority_cases PASSED
tests/test_model_comparison.py::test_v2_no_regressions_on_critical_cases PASSED
tests/test_model_comparison.py::test_v2_fixes_negation_handling PASSED
tests/test_model_comparison.py::test_v2_improves_phrase_matching PASSED
...
==================== 11 passed in 0.18s ====================

=== Model Version Comparison ===
V1 Accuracy: 85.0% (17/20)
V2 Accuracy: 95.0% (19/20)
Improvements: 3 cases

Cases fixed by V2:
  - I do NOT want to cancel
  - Double charge on my credit card
  - App won't start at all
```

## Project Structure
```
model-versioning-demo/
├── models/
│   ├── model_v1.py              # Original model version
│   └── model_v2.py              # New model version
├── data/
│   └── critical_test_cases.csv  # High-priority test cases
├── tests/
│   └── test_model_comparison.py # Version comparison tests
└── requirements.txt
```

## Key Insight

**Accuracy isn't enough. Behavioral consistency matters.**

Model V2 might have 95% accuracy vs V1's 85%. Great!

But if V2 breaks on:
- "I do NOT want to cancel" (V1 handled correctly)
- High-priority billing cases
- Critical compliance scenarios

Then V2 isn't ready for production — even with better overall accuracy.

Version comparison tests catch these regressions before deployment.

## What I Learned

**Critical test cases need explicit tracking.** Not all test cases are equal. Some failures are business-critical.

**Confidence calibration changes are risky.** V2 might be more confident overall, but overconfidence on ambiguous cases is dangerous.

**Negation handling is hard.** "I want to cancel" vs "I do NOT want to cancel" — many models fail this.

**Phrase matching > keyword matching.** "charged twice" is stronger signal than just "charge".

**Agreement between versions is a good signal.** If V1 and V2 both say "billing", it's probably right.

## Real-World Usage

This pattern works for:

✅ **Model retraining** (same architecture, new data)  
✅ **Model upgrades** (new architecture, better performance)  
✅ **A/B testing** (comparing model variants)  
✅ **Rollback decisions** (is V2 safe to deploy?)  

Run these tests:
- Before deploying new model version
- In CI/CD (automated regression detection)
- When comparing model candidates
- After retraining on new data

## What's Next

Planning to add:
- [ ] Confidence distribution comparison
- [ ] Latency regression tests
- [ ] Multi-version comparison (V1 vs V2 vs V3)
- [ ] Automated rollback triggers

## Why This Exists

I'm learning AI QA and wanted hands-on experience with model versioning testing patterns.

This is a lab project — not production code, but hopefully useful for others exploring model deployment safety.

Feedback welcome if you've dealt with model version regressions in real systems.
