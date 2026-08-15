# Reproducibility

Use a project-local virtual environment for every install, check, and
experiment. The environment is ignored by Git and prevents project
dependencies from being installed into a shared Python installation.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev,experiments]"
```

Run the fast validation suite:

```bash
python -m ruff format --check .
python -m ruff check .
python -m pytest
python scripts/verify.py
```

Generate the complete deterministic tables, figures, and JSON summary:

```bash
python scripts/reproduce.py
python scripts/extended_tables.py
```

Generated outputs are written below `artifacts/` and are ignored by Git. The
full reproduction command performs dense solves, inverse computations, and
small exhaustive LCP searches; it can take several minutes on a laptop.

To write outputs outside the repository, set `LCP_ERROR_BOUNDS_OUTPUT`:

```bash
LCP_ERROR_BOUNDS_OUTPUT=/path/to/results python scripts/reproduce.py
```
