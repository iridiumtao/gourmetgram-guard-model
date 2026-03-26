---
phase: 01
slug: model-training
status: complete
nyquist_compliant: true
wave_0_complete: true
created: 2026-03-26
---

# Phase 01 - Validation Strategy

> Retroactive Nyquist validation for the shared training foundation and both guard-training plans.

---

## Test Infrastructure

| Property | Value |
|----------|-------|
| **Framework** | unittest (Python stdlib) |
| **Config file** | none |
| **Quick run command** | `python -m unittest -v tests/test_phase01_validation.py` |
| **Full suite command** | `python -m unittest discover -s tests -p 'test_*.py'` |
| **Estimated runtime** | ~6 seconds |

---

## Sampling Rate

- **After every task commit:** Run `python -m unittest -v tests/test_phase01_validation.py`
- **After every plan wave:** Run `python -m unittest discover -s tests -p 'test_*.py'`
- **Before `$gsd-verify-work`:** Full suite must be green
- **Max feedback latency:** 10 seconds

---

## Per-Task Verification Map

| Task ID | Plan | Wave | Requirement | Test Type | Automated Command | File Exists | Status |
|---------|------|------|-------------|-----------|-------------------|-------------|--------|
| 01-01-01 | 01 | 1 | TRAIN-01 | unit | `python -m unittest tests.test_preprocess tests.test_manifests` | ✅ | ✅ green |
| 01-01-02 | 01 | 1 | TRAIN-02 | unit | `python -m unittest tests.test_manifests` | ✅ | ✅ green |
| 01-01-03 | 01 | 1 | TRAIN-03 | unit | `python -m unittest tests.test_manifests` | ✅ | ✅ green |
| 01-01-04 | 01 | 1 | TRAIN-04 | unit | `python -m unittest tests.test_metrics` | ✅ | ✅ green |
| 01-01-05 | 01 | 1 | TRAIN-05 | integration | `python -m unittest tests.test_runtime_and_evaluation tests.test_phase01_validation` | ✅ | ✅ green |
| 01-02-01 | 02 | 2 | TRAIN-01 | integration | `python evaluate_phase1_guards.py && python -m unittest tests.test_phase01_validation` | ✅ | ✅ green |
| 01-02-02 | 02 | 2 | TRAIN-04 | integration | `python -m unittest tests.test_metrics tests.test_phase01_validation` | ✅ | ✅ green |
| 01-02-03 | 02 | 2 | TRAIN-05 | integration | `python -m unittest tests.test_runtime_and_evaluation tests.test_phase01_validation` | ✅ | ✅ green |
| 01-03-01 | 03 | 2 | TRAIN-02 | integration | `python evaluate_phase1_guards.py && python -m unittest tests.test_phase01_validation` | ✅ | ✅ green |
| 01-03-02 | 03 | 2 | TRAIN-03 | integration | `python -m unittest tests.test_manifests tests.test_phase01_validation` | ✅ | ✅ green |
| 01-03-03 | 03 | 2 | TRAIN-04 | integration | `python evaluate_phase1_guards.py && python -m unittest tests.test_phase01_validation` | ✅ | ✅ green |
| 01-03-04 | 03 | 2 | TRAIN-05 | integration | `python -m unittest tests.test_runtime_and_evaluation tests.test_phase01_validation` | ✅ | ✅ green |

*Status: ⬜ pending · ✅ green · ❌ red · ⚠️ flaky*

---

## Wave 0 Requirements

- [x] `tests/test_preprocess.py` - serving-preprocessing parity coverage
- [x] `tests/test_metrics.py` - threshold and metric helper coverage
- [x] `tests/test_manifests.py` - manifest contract and leakage-control coverage
- [x] `tests/test_runtime_and_evaluation.py` - CPU checkpoint reload and evaluation helper coverage
- [x] `tests/test_phase01_validation.py` - phase-level regression coverage

Existing infrastructure covers all phase requirements.

---

## Manual-Only Verifications

All phase behaviors have automated verification.

---

## Evaluation Evidence

- `python evaluate_phase1_guards.py` writes:
  - `artifacts/weights/phase1_guard_evaluation.json`
  - `training/reports/phase1_guard_evaluation.md`
- Food boundary guard validation evidence:
  - threshold `0.30`
  - accuracy `1.0000`
  - precision `1.0000`
  - recall `1.0000`
  - F1 `1.0000`
  - confusion matrix `TP=4, FP=0, FN=0, TN=4`
- Harmful content guard validation evidence:
  - threshold `0.45`
  - accuracy `0.5294`
  - precision `0.5294`
  - recall `1.0000`
  - F1 `0.6923`
  - confusion matrix `TP=9, FP=8, FN=0, TN=0`
  - held-out harmful recall `1.0000` against floor `0.90`
- These are validation-split metrics on deterministic fixture data. They validate the implemented Phase 1 behavior, but they are not a replacement for a future untouched real-data test set.

---

## Validation Sign-Off

- [x] All tasks have `<automated>` verify or Wave 0 dependencies
- [x] Sampling continuity: no 3 consecutive tasks without automated verify
- [x] Wave 0 covers all MISSING references
- [x] No watch-mode flags
- [x] Feedback latency < 10s
- [x] `nyquist_compliant: true` set in frontmatter

**Approval:** approved 2026-03-26
