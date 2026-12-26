"""Completion semantics of the optional deterministic progress stream."""

from __future__ import annotations

import csv
from datetime import datetime

import pytest

from vatic.time_manager import VaticTime


def test_visible_before_close(tmp_path):
    """A reader polling during a solve must see every prior completed hour."""
    from vatic.progress import HOURLY_FIELDS, journal

    path = tmp_path / "progress.csv"
    step = VaticTime(datetime(2020, 5, 4), False, False)
    values = {key: i for i, key in enumerate(HOURLY_FIELDS.values())}
    values["elapsed_s"] = 1.25
    with journal(path) as append:
        append(step, values)
        with path.open() as stream:
            (row,) = csv.DictReader(stream)
        assert row["Date"] == "2020-05-04"
        assert row["Hour"] == "0"
        assert row["elapsed_s"] == "1.25"
        assert float(row["Demand"]) == values["total_demand"]


def test_progress_does_not_clobber(tmp_path):
    """A fresh run must never truncate another run's journal."""
    from vatic.progress import journal

    path = tmp_path / "existing.csv"
    path.write_text("keep me")
    with pytest.raises(FileExistsError), journal(path):
        pytest.fail("entered progress writer")
    assert path.read_text() == "keep me"


def test_live_csv_cannot_alias_final_output(monkeypatch, tmp_path):
    """Protect the live stream from replacement by save_output."""
    import sys
    from unittest.mock import patch
    from vatic import command_line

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
            "--progress-file",
            "hourly_summary.csv",
        ],
    )
    with patch.object(command_line, "load_input") as loader, pytest.raises(SystemExit):
        command_line.run_deterministic()
    loader.assert_not_called()
