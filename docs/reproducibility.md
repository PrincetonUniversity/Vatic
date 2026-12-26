# Reproducible deterministic simulations

Existing commands still produce the same reports. Progress and checkpoints
are optional and independent. Update your checkout, fetch the data and
reinstall Vatic before trying the new flags. Run `vatic-det --help` in the
environment you will actually use.

## Choose the study window

Vatic needs 24 hourly generation and load observations per UTC day **through
the day after the last dispatch**. The default day-ahead model looks ahead
48 hours. Shortening `--sced-horizon` changes the dispatch optimization and
leaves the provider's input requirement in place.

| Bundled grid | First tested dispatch date | Last tested dispatch date |
| --- | --- | --- |
| RTS-GMLC | 2020-01-01 | 2020-12-30 |
| Texas-7k | 2018-01-02 | 2018-12-29 |
| Texas-7k_2030 | 2018-01-02 | 2018-12-29 |

For example, 365 consecutive days starting on January 1, 2020 include
February 29 and finish on December 30. December 31 supplies the final
look-ahead. Check new datasets for missing hours and missing values throughout
the study period. The table describes tested endpoints for the bundled data.

### Decide how to initialize

- **Independent days** start from the bundled thermal conditions or your
  `--init-conditions-file`. The CSV columns are `GEN`, `UnitOnT0State` and
  `PowerGeneratedT0`. The signed duration records hours on (positive) or
  off (negative). The last column records prior output in MW. These values
  constrain initial ramping, minimum run times and the first commitment.
- **Warm-up** includes earlier dispatches in the same simulation. To study
  May 4, run May 3–4 and score only the 24 May 4 rows. Compare with a
  separate May 4 start under the same settings. Demand should match, while
  costs, curtailment, shedding and reserve shortfalls may differ. Report
  the warm-up length and keep it identical across policies.
- **Continuous studies** carry the rolling forecasts, generator state and
  commitments across midnight. Independent daily jobs change this experiment.
  Parallelize independent scenarios or repeats when continuity matters.

`--last-conditions-file` with output detail 1 or 2 exports thermal conditions
for a new run. A fresh run recalculates its first commitment.
`--init-ruc-file` caches that first solve. Reuse it only for an identical
initial problem. Neither file contains the full simulation history.
Use only trusted pickle inputs. An initial RUC cache takes precedence over
solving a new commitment even if you change the initial conditions.

## Track and resume a run

The example uses CBC on PATH, one solver thread and a short dispatch horizon.
Start in a fresh directory. Use a persistent local filesystem with working
SQLite locking and enough space for report history.

```sh
vatic-det RTS-GMLC 2020-05-04 2 --solver cbc --threads 1 \
  --sced-horizon 1 --ruc-mipgap 0.05 --csv --output-detail 2 \
  --checkpoint study.db --checkpoint-every 12 \
  --progress-file first.csv --out-dir results
```

Watch `tail -f first.csv` in another terminal. The header appears before
initialization. Each flushed row contains the same date, zero-based hour
and 14 measurements as `hourly_summary.csv`, plus `elapsed_s` in seconds.
A long planning solve can leave the last row unchanged. A progress CSV
alone cannot restart a run.

After the process stops, keep the original start date, duration, inputs,
solver, model settings, precision and output detail. Replace `--checkpoint`
with `--resume` and use a **new** progress filename or omit progress.

```sh
vatic-det RTS-GMLC 2020-05-04 2 --solver cbc --threads 1 \
  --sced-horizon 1 --ruc-mipgap 0.05 --csv --output-detail 2 \
  --resume study.db --checkpoint-every 12 \
  --progress-file resumed.csv --out-dir recovered
```

- Vatic commits after initialization, every N completed hours from the
  original start (default 24), and at completion before writing reports.
  If the first solve never completed, start again with a fresh filename.
- The checkpoint updates in place with one writer. An interruption after
  hour 14 with a 12-hour interval restores 12 completed hours. The new
  progress CSV begins with those 12 rows. Vatic recomputes hours 13 and 14
  and continues. Avoid concatenating the two files. Elapsed time excludes
  downtime and work discarded since the last commit.
- A completed checkpoint regenerates the reports without solving again.
  You can change the reporting directory, CSV versus pickle, progress path
  and save interval. Use a fresh directory to preserve earlier reports.
  A checkpoint cannot extend or shorten the study.
- Keep the same installed Vatic source, platform, packages, solver and data.
  The checkpoint checks a fingerprint of the loaded inputs, settings and
  runtime, including the solver executable when found on PATH. Keep any
  custom initial conditions available. Resume skips the initial RUC cache.
  If the fingerprint differs, restore the original environment or start
  a new study. An unsupported version or failed checksum requires a known
  good backup or a new run.
- Checkpoints contain compressed simulation data, including prior reports.
  Protect them like the source data. Use only your own trusted files. The
  checksum detects accidental damage. It does not authenticate the writer.
  Preserve SQLite recovery files after a crash. Back up only a closed,
  clean checkpoint. Keep checkpoints and progress logs out of Git.

## Verify a comparison

Record the Vatic commit, grid submodule revision, data checksums, initial
conditions, exact command, solver build, package versions and thread count.
Use the same environment and one thread for repeat comparisons. A 0.05
relative MIP gap controls when a commitment solve can stop. Different
solver versions, tie breaking and parallel solves can produce different
feasible schedules. Report lost load, reserve shortfall and thermal costs
separately. Fixed plus variable thermal costs exclude shortage penalties.

For the bundled RTS data, the independent check sums the three regional
loads at each five-minute period, averages all 12 samples per hour, then
compares with the reported demand in MW. With four decimal places the
tolerance is 0.0000501 MW. The May 4, 2020 hourly values sum to
97,228.4123 MWh with a peak of 4,932.0993 MW. This check is independent
of the dispatch policy. For restart comparisons also check commitment,
generation, flow and cost outputs. Exclude timing fields.

## Reproduce the tests

From a checkout with Git LFS, Docker, `docker-compose` and zsh installed,
run the following commands. The full suite loads the Texas grids too.

```sh
git lfs install --local
git lfs pull
git submodule update --init
zsh scripts/test.sh
```

The test image uses Python 3.11.10, the packages in
[`requirements-test.lock`](../requirements-test.lock) and Debian CBC.
Record the installed CBC version separately. The test runner exercises
the installed package outside the source tree. To focus on restart and
progress, run `zsh scripts/test.sh -k 'checkpoint or progress'`.
See the [installation guide](../README.md#installing-vatic) for a native
installation. No commercial solver license is needed for these examples.
