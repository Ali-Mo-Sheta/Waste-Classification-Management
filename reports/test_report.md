# Test Report

The complete synthetic test suite was run with `.venv/bin/python -m pytest -q`.

## Result

- 22 tests passed in 11.21s.
- Focused audit/preparation regression tests: 6 passed.
- Coverage includes acquisition, YOLO annotation validation, real-data edge-case behavior,
  pHash search, deterministic grouping, image discovery, and stale generated-output handling.

Synthetic test success is separate from the real-data pipeline result. The independent real-data
validator also passes; see `reports/DATA_VALIDATION_REPORT.md`. Training readiness remains gated
on manual review of 17 duplicate-image annotation disagreements.
