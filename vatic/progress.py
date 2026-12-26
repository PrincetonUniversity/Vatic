"""Live CSV reporting from the same rounded observations as the final report."""

from __future__ import annotations

import csv
from contextlib import contextmanager
from pathlib import Path

# Order is part of the public hourly_summary.csv format.
HOURLY_FIELDS = {
    "FixedCosts": "fixed_costs",
    "VariableCosts": "variable_costs",
    "LoadShedding": "load_shedding",
    "OverGeneration": "over_generation",
    "AvailableReserves": "available_reserve",
    "ReserveShortfall": "reserve_shortfall",
    "RenewablesUsed": "renewable_generation",
    "RenewablesAvailable": "available_renewables",
    "RenewablesCurtailment": "renewables_curtailment",
    "Demand": "total_demand",
    "Price": "price",
    "Number on/offs": "on_offs",
    "Sum on/off ramps": "sum_on_off_ramps",
    "Sum nominal ramps": "sum_nominal_ramps",
}


def hourly_row(step, stats):
    return {
        "Date": step.date().isoformat(),
        "Hour": step.hour(),
        **{column: stats[key] for column, key in HOURLY_FIELDS.items()},
    }


@contextmanager
def journal(path: Path):
    """Publish only completed dispatches, including while the next solve runs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["Date", "Hour", *HOURLY_FIELDS, "elapsed_s"]
        )
        writer.writeheader()
        stream.flush()

        def append(step, stats):
            writer.writerow(
                {**hourly_row(step, stats), "elapsed_s": stats["elapsed_s"]}
            )
            stream.flush()

        yield append
