"""Storage and compatibility checks without solver dependencies."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import date
from types import SimpleNamespace

import pandas as pd
import pytest

from vatic.checkpoint import Checkpoint, CheckpointError, fingerprint
from vatic.ptdf_manager import VaticPTDFManager
from vatic.simulation_state import VaticSimulationState
from vatic.time_manager import VaticTimeManager


@pytest.fixture
def sim():
    clock = VaticTimeManager(date(2020, 5, 4), date(2020, 5, 5), 16, 24, 48, 60)
    state = VaticSimulationState(16, 24, 60)
    state._forecasts = {("p_max", "plant"): [1.2, 3.4]}
    state._actuals = {("p_max", "plant"): [1.0, 3.0]}
    state._commits = {"plant": (1, 1)}
    return SimpleNamespace(
        _simulation_state=state,
        _time_manager=clock,
        _stats_manager=SimpleNamespace(
            _ruc_stats={clock.get_first_timestep(): {"runtime": 3.4}}, _sced_stats={}
        ),
        _data_provider=SimpleNamespace(shutdown_curves={("plant", 60): [1.0]}),
        _ptdf_manager=VaticPTDFManager(),
        _sced_frequency_minutes=60,
        simulation_times={"Init": 10.0},
    )


@pytest.fixture
def saved(tmp_path, sim):
    path = tmp_path / "a folder" / "run #1.db"
    checkpoint = Checkpoint(path, "original", 1, False)
    with checkpoint.open(sim):
        checkpoint.save(sim, 0, 11.0)
    sim._stats_manager._ruc_stats.clear()
    return path


def test_initial_snapshot(saved, sim):
    """Even an interruption during the first SCED preserves the initial RUC."""
    sim._simulation_state._forecasts.clear()
    sim._data_provider.shutdown_curves.clear()
    checkpoint = Checkpoint(saved, "original", 1, True)
    with checkpoint.open(sim):
        assert checkpoint.steps == 0 and checkpoint.elapsed == 11.0
        assert checkpoint.plans == 1
        assert sim._simulation_state.get_forecasts(("p_max", "plant")) == [1.2, 3.4]
        assert sim._simulation_state._commits["plant"] == (1, 1)
        assert sim._data_provider.shutdown_curves == {("plant", 60): [1.0]}


def test_transaction_rollback(saved, sim):
    """A failed state write must roll back the history insert too."""
    with closing(sqlite3.connect(saved)) as db:
        db.execute(
            "CREATE TRIGGER abort_save BEFORE INSERT ON snapshot BEGIN SELECT RAISE(ABORT, 'full'); END"
        )
    checkpoint = Checkpoint(saved, "original", 1, True)
    with checkpoint.open(sim):
        with pytest.raises(sqlite3.IntegrityError, match="full"):
            checkpoint.save(sim, 1, 12.0)
    sim._stats_manager._ruc_stats.clear()
    again = Checkpoint(saved, "original", 1, True)
    with again.open(sim):
        assert again.steps == 0 and again.elapsed == 11.0


def test_exclusive_access(saved, sim):
    """Competing jobs may neither fork a live run nor truncate prior work."""
    with pytest.raises(FileExistsError), Checkpoint(saved, "original", 1, False).open(
        sim
    ):
        pytest.fail("overwrote a checkpoint")
    with Checkpoint(saved, "original", 1, True).open(sim):
        with pytest.raises(sqlite3.OperationalError, match="locked"), Checkpoint(
            saved, "original", 1, True
        ).open(sim):
            pytest.fail("two writers")


@pytest.mark.parametrize(
    "statement,reason",
    [
        ("PRAGMA user_version=42", "version"),
        ("DELETE FROM snapshot", "initialization"),
        ("UPDATE snapshot SET data=x'00'", "checksum"),
        ("DELETE FROM history", "checksum"),
        ("UPDATE history SET steps=-1", "corrupt"),
        ("UPDATE snapshot SET data=NULL", "corrupt"),
        ("UPDATE history SET data=x'00'", "checksum"),
    ],
)
def test_corrupt_checkpoint(saved, sim, statement, reason):
    """Verify both history and live state before decoding or applying either."""
    with closing(sqlite3.connect(saved)) as db:
        db.execute(statement)
        db.commit()
    with pytest.raises(CheckpointError, match=reason), Checkpoint(
        saved, "original", 1, True
    ).open(sim):
        pytest.fail("accepted corrupt checkpoint")
    assert not sim._stats_manager._ruc_stats


def test_incompatible_run(saved, sim):
    """A different grid or solver cannot inherit the original commitments."""
    with pytest.raises(CheckpointError, match="changed"), Checkpoint(
        saved, "new", 1, True
    ).open(sim):
        pytest.fail("accepted changed inputs")
    assert not sim._stats_manager._ruc_stats


def test_fingerprint():
    """Detect a changed sample, scenario or model option even at the same path."""
    args = SimpleNamespace(solver="cbc", threads=1, renew_costs=None, out_dir="old")
    frame = pd.DataFrame({"plant": [1.0]}, index=pd.date_range("2020-05-04", periods=1))
    template = {"gen": {"plant"}, "state": 1}
    original = fingerprint(args, template, frame, frame)
    args.out_dir = "new"
    assert fingerprint(args, template, frame, frame) == original
    assert fingerprint(args, template, frame + 1, frame) != original
    assert fingerprint(args, template, frame, frame + 1) != original
    assert fingerprint(args, dict(template, state=0), frame, frame) != original
    args.threads = 2
    assert fingerprint(args, template, frame, frame) != original
