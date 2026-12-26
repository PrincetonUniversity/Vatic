# Repository Map

## Overview

Vatic runs deterministic power grid simulations in Python 3.8–3.11. The
`vatic-det` command combines day-ahead reliability unit commitment (RUC)
and hourly security-constrained economic dispatch (SCED) via Pyomo and Egret.

## Architecture & Module Boundaries

- `vatic/command_line.py` parses a scenario and validates output paths.
- `vatic/data/loaders.py` loads the grid and time series. The data provider
  builds per-day model inputs and maintains shutdown curves.
- `vatic/engines.py` coordinates the clock, simulation state, network constraints
  and solver. The time manager determines planning and activation boundaries.
- `vatic/checkpoint.py` stores committed history and the live state needed at
  the next step. `vatic/progress.py` and `stats_manager.py` share the hourly
  fields used by the live and final reports.

## Key Invariants

- Supply complete hourly data through the day following the final dispatch.
- Publish completed dispatches only. Preserve the original report columns
  and the default behavior when tracking is disabled.
- When state changes, review the checkpoint version and round-trip tests.
  Keep solver objects, executable serialization and secrets out of checkpoints.
- Run `zsh scripts/test.sh` with Docker, Compose, Git LFS and the initialized
  RTS submodule. This tests the installed package outside the source tree.
  The restart test needs a real CBC executable. Skipping end-to-end tests
  leaves simulation behavior unverified.

## Release citations

Before tagging a release, update the version, release date and URL in
`CITATION.cff` and remove any previous commit hash. Zenodo reads metadata
from the tagged revision. Once the tag exists, verify the README citation
and BibTeX entry against its commit and keep the author order consistent
with `CITATION.cff`. The project DOI identifies the archived collection.
Only use a version DOI after checking that its record matches the tag.

## Deeper Docs (Read When Relevant)

- [Installation, solver options and reports](../README.md)
- [Forecast coverage, initialization, restart and verification](reproducibility.md)
- [Continuous integration](../.github/workflows/ci.yml)

## Out of Bounds (Ask Before Editing)

Keep the pinned grid submodule, LFS data and archived reference outputs
unchanged during simulator work. A data revision needs its own review of
the reference inputs and numerical expectations.
