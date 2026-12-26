"""Transactional checkpoints for the deterministic simulation loop.

Only data cross the restart boundary. Recreate solver objects, network
matrices and input caches from the original inputs in a fresh Simulator.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import sqlite3
import sys
import zlib
from contextlib import closing, contextmanager
from datetime import date
from importlib import metadata
from itertools import islice
from pathlib import Path

import numpy as np

from .ptdf_manager import (
    LowConfidenceOptions,
    MediumConfidenceOptions,
    HighConfidenceOptions,
)

VERSION = 1
CONFIDENCE = (LowConfidenceOptions, MediumConfidenceOptions, HighConfidenceOptions)


class CheckpointError(ValueError):
    """A checkpoint cannot safely be used for the requested run."""


def _encode(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, set):
        return sorted(value)
    if isinstance(value, date):
        return value.isoformat()
    raise TypeError(f"Unsupported checkpoint value: {type(value)}")


def _pack(value):
    # Preserve mapping order for model construction and report columns.
    return zlib.compress(
        json.dumps(value, default=_encode, separators=(",", ":")).encode(), 1
    )


def fingerprint(args, template, generation, load):
    """Hash effective inputs and the local runtime, never store CLI secrets."""
    ignored = {
        "checkpoint",
        "resume",
        "checkpoint_every",
        "progress_file",
        "out_dir",
        "init_ruc_file",
        "init_conds_file",
        "last_conds_file",
        "csv",
        "create_plots",
        "verbose",
    }
    settings = {k: v for k, v in vars(args).items() if k not in ignored}
    runtime = [sys.version, platform.platform()]
    for package in ("numpy", "pandas", "scipy", "pyomo", "gridx-egret"):
        try:
            runtime.append(metadata.version(package))
        except metadata.PackageNotFoundError:
            runtime.append(None)
    h = hashlib.sha256(
        json.dumps(
            [settings, runtime, template], default=_encode, sort_keys=True
        ).encode()
    )
    for frame in (generation, load):
        h.update(
            repr(
                (frame.columns.tolist(), frame.dtypes.tolist(), frame.index.dtype)
            ).encode()
        )
        h.update(frame.index.asi8.tobytes())
        h.update(frame.to_numpy(dtype="float64").tobytes())
    root = Path(__file__).parent
    files = [path for path in sorted(root.rglob("*.py")) if "grids" not in path.parts]
    solver = shutil.which(args.solver)
    if solver:
        files.append(Path(solver))
    if args.renew_costs and len(args.renew_costs) == 1:
        files.append(Path(args.renew_costs[0]))
    for path in files:
        h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def _snapshot(sim, elapsed):
    state = vars(sim._simulation_state).copy()
    for name in ("_forecasts", "_actuals"):
        state[name] = list(state[name].items())
    ptdf = sim._ptdf_manager
    return _pack(
        {
            "state": state,
            "shutdown": list(sim._data_provider.shutdown_curves.items()),
            "branches": ptdf._active_branch_constraints,
            "interfaces": ptdf._active_interface_constraints,
            "calls": ptdf._calls_since_last_miss,
            "confidence": CONFIDENCE.index(ptdf._ptdf_options),
            "times": sim.simulation_times,
            "elapsed": elapsed,
        }
    )


def _restore(sim, saved, steps, rucs, dispatches):
    clock = sim._time_manager
    timeline = list(islice(clock.time_steps(), steps))
    plans = [clock.get_first_timestep()] + [t for t in timeline if t.is_planning_time]
    state = saved["state"]
    if (
        len(timeline) != steps
        or len(dispatches) != steps
        or len(rucs) != len(plans)
        or state.keys() != vars(sim._simulation_state).keys()
        or state["_simulation_minute"] != steps * sim._sced_frequency_minutes
    ):
        raise CheckpointError("inconsistent checkpoint timeline or state")
    for name in ("_forecasts", "_actuals"):
        state[name] = {tuple(k): v for k, v in state[name]}
    state["_commits"] = {g: tuple(v) for g, v in state["_commits"].items()}
    vars(sim._simulation_state).update(state)
    sim._data_provider.shutdown_curves = {tuple(k): v for k, v in saved["shutdown"]}
    ptdf = sim._ptdf_manager
    ptdf._active_branch_constraints = saved["branches"]
    ptdf._active_interface_constraints = saved["interfaces"]
    ptdf._calls_since_last_miss = saved["calls"]
    ptdf._ptdf_options = CONFIDENCE[saved["confidence"]]
    sim.simulation_times = saved["times"]
    sim._stats_manager._ruc_stats.update(zip(plans, rucs))
    sim._stats_manager._sced_stats.update(zip(timeline, dispatches))


class Checkpoint:
    """One writer, one current state, append-only chunks of report data."""

    def __init__(self, path: Path, identity: str, interval: int, resume: bool):
        self.path = path
        self.identity = identity
        self.interval = interval
        self.resume = resume
        self.steps = self.plans = 0
        self.elapsed = 0.0
        self._digest = hashlib.sha256(identity.encode())

    @contextmanager
    def open(self, sim):
        if not self.resume:
            self.path.parent.mkdir(exist_ok=True, parents=True)
            os.close(os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
        uri = self.path.absolute().as_uri() + "?mode=rw"
        with closing(sqlite3.connect(uri, uri=True, timeout=0)) as db:
            self._db = db
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute("PRAGMA locking_mode=EXCLUSIVE")
            db.execute("BEGIN EXCLUSIVE")
            if self.resume:
                try:
                    self._load(sim)
                except (
                    TypeError,
                    IndexError,
                    KeyError,
                    OverflowError,
                    zlib.error,
                    json.JSONDecodeError,
                ) as exc:
                    raise CheckpointError("corrupt checkpoint") from exc
            else:
                db.execute(f"PRAGMA user_version={VERSION}")
                db.execute(
                    "CREATE TABLE history (steps INTEGER PRIMARY KEY, data BLOB)"
                )
                db.execute(
                    "CREATE TABLE snapshot (identity TEXT, data BLOB, checksum BLOB)"
                )
            db.commit()
            yield

    def save(self, sim, steps, elapsed):
        stats = sim._stats_manager
        chunk = _pack(
            [
                list(islice(stats._ruc_stats.values(), self.plans, None)),
                list(islice(stats._sced_stats.values(), self.steps, None)),
            ]
        )
        state = _snapshot(sim, elapsed)
        digest = self._digest.copy()
        digest.update(steps.to_bytes(8, "big"))
        digest.update(chunk)
        checksum = digest.copy()
        checksum.update(state)
        # SQLite commits both the new rows and their matching state or neither.
        with self._db as db:
            db.execute("INSERT INTO history VALUES (?, ?)", (steps, chunk))
            db.execute("DELETE FROM snapshot")
            db.execute(
                "INSERT INTO snapshot VALUES (?, ?, ?)",
                (self.identity, state, checksum.digest()),
            )
        self._digest = digest
        self.steps = steps
        self.plans = len(stats._ruc_stats)

    def _load(self, sim):
        if self._db.execute("PRAGMA user_version").fetchone()[0] != VERSION:
            raise CheckpointError("unsupported checkpoint version or empty file")
        row = self._db.execute(
            "SELECT identity, data, checksum FROM snapshot"
        ).fetchone()
        if not row:
            raise CheckpointError("no completed initialization in checkpoint")
        identity, state, checksum = row
        if identity != self.identity:
            raise CheckpointError("checkpoint inputs, settings or runtime have changed")
        for steps, chunk in self._db.execute(
            "SELECT steps, data FROM history ORDER BY steps"
        ):
            if steps < 0 or not isinstance(chunk, bytes):
                raise CheckpointError("corrupt checkpoint history")
            self._digest.update(steps.to_bytes(8, "big"))
            self._digest.update(chunk)
            self.steps = steps
        expected = self._digest.copy()
        expected.update(state)
        if expected.digest() != checksum:
            raise CheckpointError("checkpoint checksum mismatch")
        rucs, dispatches = [], []
        for (chunk,) in self._db.execute("SELECT data FROM history ORDER BY steps"):
            plans, rows = json.loads(zlib.decompress(chunk))
            rucs.extend(plans)
            dispatches.extend(rows)
        saved = json.loads(zlib.decompress(state))
        _restore(sim, saved, self.steps, rucs, dispatches)
        self.plans = len(rucs)
        self.elapsed = saved["elapsed"]
