"""Restart regressions for the deterministic command."""

from __future__ import annotations

import csv
import subprocess
import sys
from datetime import date
from unittest.mock import patch

import pytest

from rts_reference import check_hourly_demand
from vatic import command_line
from vatic.engines import Simulator


@pytest.mark.parametrize(
    "flags",
    [
        ["--checkpoint", "a", "--resume", "a"],
        ["--checkpoint-every", "2"],
        ["--checkpoint", "a", "--checkpoint-every", "0"],
        ["--checkpoint", "a", "--checkpoint-every", "-1"],
        ["--checkpoint", "a", "--progress-file", "./a"],
        ["--checkpoint", "a", "--progress-file", "a-journal"],
        ["--checkpoint", "output.p.gz"],
        ["--checkpoint", "a", "--last-conditions-file", "a"],
        ["--resume", "missing"],
    ],
)
def test_bad_options(monkeypatch, tmp_path, flags):
    """Reject invalid cadence and path collisions before loading the grid."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys, "argv", ["vatic-det", "RTS-GMLC", "2020-05-04", "2", *flags]
    )
    with patch.object(command_line, "load_input") as loader, pytest.raises(
        SystemExit
    ) as error:
        command_line.run_deterministic()
    assert error.value.code == 2
    loader.assert_not_called()
    assert not list(tmp_path.iterdir())


@pytest.mark.e2e
@pytest.mark.usefixtures("cbc_available")
def test_restart_across_planning_and_activation(tmp_path, monkeypatch):
    """Exercise rollback on both sides of 16:00 and activation at midnight."""
    monkeypatch.chdir(tmp_path)
    base = [
        "vatic-det",
        "RTS-GMLC",
        "2020-05-04",
        "2",
        "--solver",
        "cbc",
        "--threads",
        "1",
        "--sced-horizon",
        "1",
        "--ruc-mipgap",
        "0.05",
        "--csv",
        "--output-detail",
        "2",
    ]

    def run(*args):
        result = subprocess.run(
            [*base, *args], text=True, capture_output=True, timeout=1200
        )
        assert result.returncode == 0, result.stderr[-3000:]

    class Interrupt(Exception):
        pass

    original = Simulator.call_oracle

    def interrupt_after(count, *args):
        def dispatch(sim):
            if len(sim._stats_manager._sced_stats) == count:
                raise Interrupt
            original(sim)

        monkeypatch.setattr(sys, "argv", [*base, *args])
        with patch.object(Simulator, "call_oracle", dispatch), pytest.raises(Interrupt):
            command_line.run_deterministic()

    interrupt_after(
        14,
        "--checkpoint",
        "state.db",
        "--checkpoint-every",
        "12",
        "--progress-file",
        "first.csv",
    )
    interrupt_after(
        19,
        "--resume",
        "state.db",
        "--checkpoint-every",
        "17",
        "--progress-file",
        "second.csv",
    )
    run(
        "--resume",
        "state.db",
        "--progress-file",
        "final.csv",
        "-o",
        "resumed",
        "--last-conditions-file",
        "final-states.csv",
    )
    run("-o", "control", "--last-conditions-file", "control-states.csv")

    def rows(name):
        with (tmp_path / name).open() as stream:
            return list(csv.DictReader(stream))

    first, second, final = map(rows, ["first.csv", "second.csv", "final.csv"])
    assert [len(first), len(second), len(final)] == [14, 19, 48]
    assert first[:12] == second[:12]
    assert second[:17] == final[:17]
    elapsed = [float(r["elapsed_s"]) for r in final]
    assert elapsed == sorted(elapsed)
    check_hourly_demand(final, date(2020, 5, 4), 2)
    assert rows("control-states.csv") == rows("final-states.csv")
    expected = {f.name for f in (tmp_path / "control").glob("*.csv")}
    assert len(expected) == 8
    assert {f.name for f in (tmp_path / "resumed").glob("*.csv")} == expected
    for name in expected - {"runtimes.csv"}:
        assert rows("control/" + name) == rows("resumed/" + name), name

    # A failure while writing reports must never require a second solve.
    monkeypatch.setattr(sys, "argv", [*base, "--resume", "state.db", "-o", "replay"])
    with patch.object(
        Simulator, "call_oracle", side_effect=AssertionError
    ), patch.object(Simulator, "initialize_oracle", side_effect=AssertionError):
        command_line.run_deterministic()
    for name in expected:
        assert rows("resumed/" + name) == rows("replay/" + name), name


@pytest.mark.parametrize("link", ["symlink", "hardlink"])
def test_output_alias_is_rejected(tmp_path, monkeypatch, link):
    """A pre-existing output alias must never overwrite the live database."""
    import os

    state = tmp_path / "state.db"
    state.write_bytes(b"keep")
    output = tmp_path / "hourly_summary.csv"
    if link == "symlink":
        output.symlink_to(state)
    else:
        os.link(state, output)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "vatic-det",
            "RTS-GMLC",
            "2020-05-04",
            "1",
            "--csv",
            "--resume",
            "state.db",
        ],
    )
    with patch.object(command_line, "load_input") as loader, pytest.raises(SystemExit):
        command_line.run_deterministic()
    loader.assert_not_called()
    assert state.read_bytes() == b"keep"
