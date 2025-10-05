# Agent Architecture Guide

## Scope
These instructions apply to the entire repository. When adding new files, follow these conventions unless a more specific `AGENTS.md` overrides them.

## Design Principles
- Prefer explicit, well-documented configuration over hard coded hyperparameters.
- Keep Python modules importable as packages; avoid executing code at import time beyond lightweight configuration.
- Write Python with type hints and docstrings for public functions and classes.
- Use the built-in `logging` module for runtime diagnostics instead of `print`.
- Organize data, configuration, and scripts into dedicated directories (`data/`, `configs/`, `scripts/`).

## Testing & Reproducibility
- Provide deterministic behaviour by seeding libraries where relevant.
- Document how to execute training or evaluation scripts in the project `readme.md`.
