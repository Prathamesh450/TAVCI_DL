# Development notes

- Keep Standard Visual Understanding functional when changing experimental modes.
- Keep DA-CNN disabled by default unless a new measured comparison supports changing that choice.
- Treat CRN scores as inspection priority, not truth or caption-admission evidence.
- Keep benchmark annotation units and provenance explicit; do not merge human, benchmark, AI-generated, or synthetic labels under one label source.
- Preserve image-family separation and frozen held-out manifests in research evaluations.
- Record negative results, class counts, evaluation splits, and software environment with the measurement.
- Run the focused tests for affected code and the full suite before a release. Clearly distinguish regression tests from scientific evaluation.
- Do not commit `.env`, downloaded weights, generated private data, or machine-specific configuration.

