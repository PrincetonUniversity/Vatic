"""An independent RTS load oracle, without using Vatic's resampling code."""

from __future__ import annotations

import csv
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

from vatic.data.loaders import _ROOT

REAL_TIME = (
    Path(_ROOT)
    / "grids/RTS-GMLC/RTS_Data/timeseries_data_files/Load/REAL_TIME_regional_Load.csv"
)


def check_hourly_demand(rows, start: date, days: int, source: Path = REAL_TIME):
    """Catch timezone shifts, missing periods and incorrect regional weighting."""
    hourly: dict[tuple[str, int], list[Decimal]] = {}
    with source.open(newline="") as stream:
        for record in csv.DictReader(stream):
            day = date(*(int(record[k]) for k in ("Year", "Month", "Day")))
            if not start <= day < start + timedelta(days=days):
                continue
            hour, offset = divmod(int(record["Period"]) - 1, 12)
            readings = hourly.setdefault((day.isoformat(), hour), [])
            assert 0 <= hour < 24 and offset == len(readings), "invalid RTS period"
            readings.append(
                sum((Decimal(record[k]) for k in ("1", "2", "3")), Decimal(0))
            )

    expected = [
        ((start + timedelta(days=i // 24)).isoformat(), i % 24)
        for i in range(days * 24)
    ]
    assert expected and list(hourly) == expected
    assert [(r["Date"], int(r["Hour"])) for r in rows] == expected
    for key, row in zip(expected, rows):
        assert len(hourly[key]) == 12
        reference = sum(hourly[key], Decimal(0)) / 12
        # Half a unit at the default four decimal places, plus float noise.
        assert abs(Decimal(str(row["Demand"])) - reference) <= Decimal("0.0000501"), key
