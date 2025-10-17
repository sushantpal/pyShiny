"""Quality control checks for dashboard metrics.

This script imports the data wrangling helpers from ``app.py`` and runs a
series of numerical checks so we can confirm the visualisations are being fed
with sensible numbers.

Run with ``python qc_dashboard_metrics.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import pandas as pd

from app import (
    DEFAULT_VACCINE,
    compute_metrics,
    df,
    get_filtered_df,
    phn_by_state,
    state_options,
)


@dataclass
class Region:
    state: str
    phn: str

    @property
    def label(self) -> str:
        if self.state == "Australia":
            return "Australia (All PHNs)"
        if self.phn == "All":
            return f"{self.state} (All PHNs)"
        return f"{self.state} — {self.phn}"


def iter_regions() -> Iterable[Region]:
    """Yield the selectable state/PHN combinations from the dashboard."""

    yield Region("Australia", "All")
    for state in state_options:
        if state == "Australia":
            continue
        yield Region(state, "All")
        for phn in phn_by_state.get(state, []):
            yield Region(state, phn)


def describe_trend(ts: pd.DataFrame) -> dict[str, float]:
    """Return quick summary stats for a trend dataframe."""

    if ts.empty:
        return {"min": float("nan"), "max": float("nan"), "range": 0.0}
    vals = ts[["Girls", "Boys"]]
    return {
        "min": float(vals.min().min()),
        "max": float(vals.max().max()),
        "range": float(vals.max().max() - vals.min().min()),
    }


def check_region(region: Region) -> dict[str, object]:
    """Compute metrics and return a summary for QC logging."""

    region_df = get_filtered_df(region.state, region.phn)
    metrics = compute_metrics(region_df, DEFAULT_VACCINE)
    latest_year = metrics["latest_year"]
    trend_pct = metrics["trend_unv_pct"]

    identical_lines = bool(
        not trend_pct.empty and trend_pct["Girls"].equals(trend_pct["Boys"])
    )

    coverage_bounds_ok = True
    for sex in ("girls", "boys"):
        value = metrics["coverage"].get(sex, 0.0)
        coverage_bounds_ok &= 0.0 <= value <= 1.0

    vacc_counts = metrics["vaccinated"]
    unvacc_counts = metrics["unvacc"]
    totals_ok = True
    if latest_year is not None and not trend_pct.empty:
        latest_row = trend_pct.loc[trend_pct["Year"] == latest_year]
        if not latest_row.empty:
            girls_total = vacc_counts["girls"] + unvacc_counts["girls"]
            boys_total = vacc_counts["boys"] + unvacc_counts["boys"]
            denom_f = df.loc[
                (df["State"] == region.state)
                & (df["PHN"] == region.phn)
                & (df["Year"] == latest_year)
                & (df["Age"] == 15)
                & (df["Vaccination_Name"] == DEFAULT_VACCINE),
                "Eligible_F",
            ].sum()
            denom_m = df.loc[
                (df["State"] == region.state)
                & (df["PHN"] == region.phn)
                & (df["Year"] == latest_year)
                & (df["Age"] == 15)
                & (df["Vaccination_Name"] == DEFAULT_VACCINE),
                "Eligible_M",
            ].sum()
            totals_ok = (
                abs(girls_total - denom_f) < 1e-3
                and abs(boys_total - denom_m) < 1e-3
            )

    return {
        "region": region.label,
        "latest_year": latest_year,
        "coverage_bounds_ok": coverage_bounds_ok,
        "identical_pct_trend": identical_lines,
        "pct_trend_range": describe_trend(trend_pct)["range"],
        "totals_ok": totals_ok,
    }


def main() -> None:
    reports = [check_region(region) for region in iter_regions()]
    summary = pd.DataFrame(reports)

    print("QC summary for dashboard metrics:\n")
    print(summary.to_string(index=False))

    identical_regions = summary.loc[summary["identical_pct_trend"]]
    if not identical_regions.empty:
        print("\nRegions with identical girls/boys unvaccinated percentage trend:")
        print(identical_regions[["region", "pct_trend_range"]].to_string(index=False))
    else:
        print("\nAll regions show distinct unvaccinated percentage trends for girls vs boys.")

    if not summary["coverage_bounds_ok"].all():
        raise SystemExit("Coverage values outside 0-1 detected.")
    if not summary["totals_ok"].all():
        raise SystemExit("Vaccinated + unvaccinated totals do not match denominators.")


if __name__ == "__main__":
    main()
