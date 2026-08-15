# Contributing

Create and activate `.venv` as described in [the reproducibility guide](docs/reproducibility.md) before making changes. Keep numerical routines small,
typed, and independently testable.

Before opening a pull request, run:

```bash
python -m ruff format --check .
python -m ruff check .
python -m pytest
python scripts/verify.py
```

Add or update a focused test for every change to a public routine. Preserve
the compatibility exports in `lcp_error_bounds.core` unless a documented
major-version change intentionally removes them.
