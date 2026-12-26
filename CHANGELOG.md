# Vatic release notes

## v0.6.0

This release continues the Egret and Pyomo implementation used by
[v0.4.1-a1](https://github.com/PrincetonUniversity/Vatic/releases/tag/v0.4.1-a1).
Existing `vatic-det` commands retain their default report formats.

### Changes for users

- Follow long simulations with `--progress-file`. Each completed hourly
  dispatch adds one row with the hourly summary fields and elapsed seconds.
- Save recoverable state with `--checkpoint` and set the interval with
  `--checkpoint-every`. Use `--resume` to continue the same study. A completed
  checkpoint can regenerate reports without another solve.
- Check the installed version with `vatic-det --version` or
  `vatic.__version__`. Both agree with the installed package metadata.
- Fix pandas frequency and indexing compatibility and plotting with NumPy 2.
- Verify hourly RTS-GMLC demand against the public five-minute load data.
  The regression suite also compares interrupted and uninterrupted CBC runs
  across the afternoon planning step and midnight activation.

### Upgrading

Use Python 3.8–3.11. Fetch the Git LFS objects and initialize the pinned
RTS-GMLC submodule before reinstalling. See [installation](README.md#installing-vatic)
and the [worked restart example](docs/reproducibility.md#track-and-resume-a-run).
The source archive alone lacks the initialized submodule. The RTS pin and
grid data values are unchanged from v0.4.1-a1.

Start new checkpoints with this version. A progress CSV, initial commitment
cache or final thermal conditions file cannot restore a simulation. Keep the
inputs, solver and runtime unchanged on resume and use a fresh progress path.
Allow a full forecast day beyond the last dispatch. See the
[tested date windows](docs/reproducibility.md#choose-the-study-window).

Review the current [license](LICENSE) and [license notice](README.md)
before use. The license changed since v0.4.1-a1.

### How the version lines relate

The 2023 v0.5 tags tracked development of an alternative Gurobi implementation.
Main reached [v0.5.2-rc0](https://github.com/PrincetonUniversity/Vatic/tree/v0.5.2-rc0).
The [three subsequent rc1 commits](https://github.com/PrincetonUniversity/Vatic/compare/v0.5.2-rc0...v0.5.2-rc1)
remained on a separate line. GitHub published v0.4.1-a1 in September 2023.
In December 2023, [PR #4](https://github.com/PrincetonUniversity/Vatic/pull/4)
restored the [v0.4.1-a1 code line](https://github.com/PrincetonUniversity/Vatic/commit/444f9b7ebdd1bcde2b4aef1f59951499821aa39e),
including its package version. Version 0.6.0 sorts after both lines and leaves
all previous tags intact. Users of the v0.5 prototypes should verify
model and solver compatibility before migrating.
