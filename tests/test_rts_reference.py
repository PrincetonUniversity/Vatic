"""Protect the independent demand comparison from common false positives."""

from __future__ import annotations

import hashlib
from datetime import date

import pytest

from rts_reference import REAL_TIME, check_hourly_demand


def test_pinned_rts_load():
    """An updated grid needs review even if Vatic and the reference agree."""
    assert hashlib.sha256(REAL_TIME.read_bytes()).hexdigest() == (
        "462888ae357239ec63bd22b96863900259a9849743df0ca6711ceb5a6d53da57"
    )


def test_demand_oracle(tmp_path):
    """A missing period or a shifted hour can hide behind a correct daily sum."""
    source = tmp_path / "load.csv"
    records = ["Year,Month,Day,Period,1,2,3"] + [
        f"2020,2,29,{i+1},{i},1,2" for i in range(288)
    ]
    source.write_text("\n".join(records))
    day = date(2020, 2, 29)
    rows = [
        {"Date": day.isoformat(), "Hour": i, "Demand": 8.5 + 12 * i} for i in range(24)
    ]
    check_hourly_demand(rows, day, 1, source)
    with pytest.raises(AssertionError):
        check_hourly_demand(rows[1:] + rows[:1], day, 1, source)
    with pytest.raises(AssertionError):
        check_hourly_demand([dict(rows[0], Demand=8.5001), *rows[1:]], day, 1, source)
    source.write_text("\n".join(records[:-1]))
    with pytest.raises(AssertionError):
        check_hourly_demand(rows, day, 1, source)
