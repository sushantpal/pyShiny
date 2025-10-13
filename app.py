"""
Vaccination Coverage Dashboard
================================

This Shiny for Python application renders a multi‑metric dashboard for
monitoring HPV and dTPa vaccination uptake across geographic regions
(Australia, state/territory and Primary Health Networks).  It
implements six plots and follows the structure outlined in the
hand‑drawn layout:

1. Gauge showing coverage for girls at age 15.
2. Gauge showing coverage for boys at age 15.
3. Bar chart showing the number of unvaccinated girls and boys at
   age 15.
4. Butterfly (population pyramid) chart showing coverage by attained
   age (latest year).
5. Line chart showing coverage trends over calendar years for cohorts
   turning 15.
6. Line chart showing unvaccinated counts over calendar years for
   cohorts turning 15.

The application reads a single CSV file, ``vaccination_simulation.csv``,
which must reside alongside this script.  Static assets (a CSS file
and logo) should also live in the same directory.
"""

from __future__ import annotations

from pathlib import Path
import hashlib

import pandas as pd
import plotly.graph_objects as go

from shiny import App, reactive, ui, render
from shinywidgets import output_widget, render_plotly


### ---------------------------------------------------------------------
# Data
###

DATA_PATH = Path(__file__).parent / "vaccination_simulation.csv"

# Load and tidy the data.  All column names are stripped of leading
# whitespace for easier reference.
df = pd.read_csv(DATA_PATH)
df.columns = [c.strip() for c in df.columns]

# Harmonise possible column names for "needed to vaccinate" counts.  Some
# source files may provide "Needle_F"/"Needle_M" instead of the
# ``Needed_to_vax`` convention used in the sample simulation file.
column_aliases = {
    "Needed_to_vax_F": ["Needle_F", "NeedleGirls", "Needle_Girls"],
    "Needed_to_vax_M": ["Needle_M", "NeedleBoys", "Needle_Boys"],
}
for canonical, aliases in column_aliases.items():
    if canonical not in df.columns:
        for alt in aliases:
            if alt in df.columns:
                df[canonical] = df[alt]
                break
    if canonical not in df.columns:
        df[canonical] = pd.NA

numeric_cols = ["Year", "Age", "Needed_to_vax_F", "Needed_to_vax_M"]
for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Optional vaccination columns – if present we try to infer observed coverage
if "HPV_Vaccination_Females" in df.columns:
    df["HPV_Vaccination_Females"] = pd.to_numeric(
        df["HPV_Vaccination_Females"], errors="coerce"
    )
else:
    df["HPV_Vaccination_Females"] = pd.NA

if "HPV_Vaccination_Males" in df.columns:
    df["HPV_Vaccination_Males"] = pd.to_numeric(
        df["HPV_Vaccination_Males"], errors="coerce"
    )
else:
    df["HPV_Vaccination_Males"] = pd.NA

YEAR_MIN = int(df["Year"].min())
EPS = 1e-9


def _fraction_from_key(*parts: str) -> float:
    """Return a stable fraction in [0, 1) derived from the supplied keys."""

    key = "|".join(str(p) for p in parts)
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    integer = int.from_bytes(digest[:8], "big")
    return integer / 2**64


def coverage_rate(vaccine: str, state: str, phn: str, year: int, age: int, sex: str) -> float:
    """Synthetic yet stable coverage estimate for the supplied cohort."""

    noise = _fraction_from_key(vaccine, state, phn, sex)
    base = 0.78 + 0.12 * noise
    year_term = 0.013 * (int(year) - YEAR_MIN)
    younger_bonus = 0.004 * max(0, 15 - int(age))
    older_penalty = 0.006 * max(0, int(age) - 15)
    vaccine_term = 0.015 if "HPV" in vaccine else -0.005
    sex_term = 0.008 if sex == "F" else -0.012
    coverage = base + year_term + younger_bonus - older_penalty + vaccine_term + sex_term
    return max(0.6, min(0.97, coverage))


def _interpret_coverage(raw: pd.Series, needed: pd.Series, synthetic: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Infer coverage and eligible populations from raw vaccination inputs."""

    raw = raw.copy()
    finite = raw.dropna()

    coverage: pd.Series | None = None
    eligible: pd.Series | None = None

    if not finite.empty:
        # Case 1 – raw already in [0, 1] with informative fractions
        if ((finite >= 0) & (finite <= 1)).all() and ((finite > 0) & (finite < 1)).any():
            coverage = raw.clip(0, 1)

        # Case 2 – percentages stored between 0 and 100
        if coverage is None and (finite.max() <= 100) and (finite.max() > 1):
            coverage = (raw / 100.0).clip(0, 1)

        # Case 3 – raw contains counts of vaccinated individuals
        if coverage is None and (finite > 100).any():
            eligible = raw + needed
            coverage = raw / eligible.replace(0, pd.NA)

    if coverage is None:
        # Treat data containing only {0, 1} values as proportions even if the
        # dataset does not explicitly include intermediate fractions.
        if not finite.empty:
            unique_vals = finite.dropna().unique()
            if set(unique_vals).issubset({0.0, 1.0}):
                coverage = raw.clip(0, 1)

    if coverage is None:
        coverage = synthetic
        eligible = needed / (1 - synthetic + EPS)
    else:
        coverage = coverage.fillna(synthetic).clip(0, 1)
        if eligible is None:
            coverage_safe = coverage.clip(upper=1 - 1e-6)
            eligible = needed / (1 - coverage_safe + EPS)
        else:
            eligible = eligible.fillna(needed / (1 - coverage + EPS))

    if eligible is not None:
        # Guard against inconsistent inputs where coverage is effectively 100%
        # yet a non-zero "needed" count remains.  In such cases the coverage
        # signal is usually more trustworthy, so we substitute the reported
        # "needed" counts (or zero) for the derived eligible population to
        # keep downstream calculations stable.
        full_mask = coverage.notna() & (coverage >= 1 - 1e-6)
        replacement = needed.fillna(0)
        eligible = eligible.mask(full_mask & needed.notna(), replacement)

    eligible = eligible.fillna(0)
    return coverage, eligible


synthetic_cov_f = pd.Series(
    [
        coverage_rate(row.Vaccination_Name, row.State, row.PHN, row.Year, row.Age, "F")
        for row in df.itertuples(index=False)
    ],
    index=df.index,
)
synthetic_cov_m = pd.Series(
    [
        coverage_rate(row.Vaccination_Name, row.State, row.PHN, row.Year, row.Age, "M")
        for row in df.itertuples(index=False)
    ],
    index=df.index,
)

df["Coverage_F"], df["Eligible_F"] = _interpret_coverage(
    df["HPV_Vaccination_Females"], df["Needed_to_vax_F"], synthetic_cov_f
)
df["Coverage_M"], df["Eligible_M"] = _interpret_coverage(
    df["HPV_Vaccination_Males"], df["Needed_to_vax_M"], synthetic_cov_m
)

# Vaccination programmes available in the dataset
vaccination_names = sorted(df["Vaccination_Name"].unique())
DEFAULT_VACCINE = next((name for name in vaccination_names if "HPV" in name), vaccination_names[0])

# State/territory abbreviations excluding the Australia total
states = [s for s in sorted(df["State"].unique()) if s != "Australia"]

# Primary Health Networks.  We exclude the 'All' pseudo‑PHN by default;
# aggregated rows for each state and for Australia use it.  However we
# expose a separate 'All' option in the region selector so users can
# summarise across PHNs.
phns = [p for p in sorted(df["PHN"].unique()) if p != "All"]

# Consolidate the region picker.  We put "All" immediately after
# "Australia" so it is easy to find.  Users can select:
#  * "Australia" — nationwide aggregated metrics (PHN == "All").
#  * "All"       — aggregate across all states (averaging the state totals).
#  * one of the state/territory abbreviations.
#  * a specific PHN name.
region_options = ["Australia", "All"] + states + phns


### ---------------------------------------------------------------------
# Helper functions
###

def get_region_df(region: str) -> pd.DataFrame:
    """
    Filter the global DataFrame to rows corresponding to the selected
    geographic region.

    * 'Australia' — select the aggregated row where State == 'Australia'
      and PHN == 'All'.
    * state/territory abbreviation — select the aggregated row where
      State == state and PHN == 'All'.
    * 'All' — select all rows where PHN == 'All' (aggregated rows for
      each state).  Metrics are computed by averaging across these
      rows, effectively representing a national summary that is not
      weighted by population.
    * PHN name — select rows where PHN == that network.
    """
    if region == "Australia":
        return df[(df["State"] == "Australia") & (df["PHN"] == "All")]
    if region in states:
        return df[(df["State"] == region) & (df["PHN"] == "All")]
    if region == "All":
        return df[df["PHN"] == "All"]
    # otherwise treat as PHN
    return df[df["PHN"] == region]


def weighted_mean(data: pd.DataFrame, value_col: str, weight_col: str) -> float:
    """Calculate a weighted mean with graceful fallbacks."""

    if data.empty:
        return 0.0
    weights = data[weight_col].fillna(0)
    total_weight = weights.sum()
    values = data[value_col]
    if total_weight > 0:
        return float((values * weights).sum() / total_weight)
    return float(values.mean()) if len(values) else 0.0


def compute_metrics(region_df: pd.DataFrame, vaccine: str) -> dict[str, any]:
    """
    Compute metrics needed for the dashboard for the selected region and
    vaccination programme.

    Returns a dictionary with:

    * latest_year: most recent year in the region data
    * coverage: dict with 'girls' and 'boys' coverage at age 15 (proportions)
    * unvacc: dict with 'girls' and 'boys' unvaccinated counts at age 15
    * age_cov: DataFrame with Age, Females and Males columns for the
      latest year (for the butterfly chart)
    * trend_cov: DataFrame with Year, Girls and Boys coverage at age 15
    * trend_unv: DataFrame with Year, Girls and Boys unvaccinated counts at age 15
    """
    df_v = region_df[region_df["Vaccination_Name"] == vaccine].copy()
    if df_v.empty:
        return {
            "latest_year": None,
            "coverage": {"girls": 0.0, "boys": 0.0},
            "unvacc": {"girls": 0, "boys": 0},
            "age_cov": pd.DataFrame(),
            "trend_cov": pd.DataFrame(),
            "trend_unv": pd.DataFrame(),
        }

    latest_year = int(df_v["Year"].max())

    def _unvaccinated(group: pd.DataFrame, sex: str) -> float:
        needed_col = "Needed_to_vax_F" if sex == "F" else "Needed_to_vax_M"
        coverage_col = "Coverage_F" if sex == "F" else "Coverage_M"
        eligible_col = "Eligible_F" if sex == "F" else "Eligible_M"

        needed = group[needed_col]
        coverage_vals = group[coverage_col]
        eligible_vals = group[eligible_col].fillna(0)

        if coverage_vals.notna().any():
            derived = ((1 - coverage_vals.fillna(0).clip(0, 1)) * eligible_vals).sum()
            needed_sum = float(needed.fillna(0).sum()) if needed.notna().any() else None
            if needed_sum is None:
                return float(derived)
            # Prefer the smaller of the two sources so that contradictory
            # inputs (e.g. zero coverage gap but positive "needed" counts)
            # do not overstate the number of unvaccinated individuals.
            return float(min(max(derived, 0.0), needed_sum))

        if needed.notna().any():
            return float(needed.fillna(0).sum())

        # Fallback – derive from coverage & eligible population if explicit
        # counts are not available.
        return float(((1 - coverage_vals.fillna(0)) * eligible_vals).sum())

    # Coverage & unvaccinated @ age 15 (latest year)
    d15 = df_v[(df_v["Age"] == 15) & (df_v["Year"] == latest_year)]
    cov_g = weighted_mean(d15, "Coverage_F", "Eligible_F")
    cov_b = weighted_mean(d15, "Coverage_M", "Eligible_M")
    unv_g = int(round(_unvaccinated(d15, "F")))
    unv_b = int(round(_unvaccinated(d15, "M")))

    # Butterfly data (ages 13–26) @ latest year.  Weight by eligible population.
    dag_raw = df_v[(df_v["Year"] == latest_year) & (df_v["Age"].between(13, 26))]
    if not dag_raw.empty:
        dag = (
            dag_raw.groupby("Age")
            .apply(
                lambda g: pd.Series(
                    {
                        "Females": weighted_mean(g, "Coverage_F", "Eligible_F"),
                        "Males": weighted_mean(g, "Coverage_M", "Eligible_M"),
                    }
                )
            )
            .reset_index()
        )
    else:
        dag = pd.DataFrame(columns=["Age", "Females", "Males"])

    all_ages = pd.DataFrame({"Age": list(range(13, 27))})
    dag = all_ages.merge(dag, on="Age", how="left").sort_values("Age")

    missing_age13 = dag.loc[dag["Age"] == 13, ["Females", "Males"]].isna().to_numpy().all()
    if missing_age13:
        proxy = dag.loc[dag["Age"] == 14, ["Females", "Males"]]
        if not proxy.empty:
            dag.loc[dag["Age"] == 13, ["Females", "Males"]] = proxy.values

    # Coverage trend (age 15) across years
    ts_cov = (
        df_v[df_v["Age"] == 15]
        .groupby("Year")
        .apply(
            lambda g: pd.Series(
                {
                    "Girls": weighted_mean(g, "Coverage_F", "Eligible_F"),
                    "Boys": weighted_mean(g, "Coverage_M", "Eligible_M"),
                }
            )
        )
        .reset_index()
        .sort_values("Year")
    )
    if not ts_cov.empty:
        year_max = int(ts_cov["Year"].max())
        ts_cov = ts_cov[(ts_cov["Year"] >= 2019) & (ts_cov["Year"] <= year_max)]

    # Unvaccinated trend (age 15) across years
    def _yearly_unvacc(group: pd.DataFrame) -> pd.Series:
        return pd.Series(
            {
                "Girls": _unvaccinated(group, "F"),
                "Boys": _unvaccinated(group, "M"),
            }
        )

    ts_unv = (
        df_v[df_v["Age"] == 15]
        .groupby("Year")
        .apply(_yearly_unvacc)
        .reset_index()
        .sort_values("Year")
    )
    if not ts_unv.empty:
        year_max = int(ts_unv["Year"].max())
        ts_unv = ts_unv[(ts_unv["Year"] >= 2019) & (ts_unv["Year"] <= year_max)]

    return {
        "latest_year": latest_year,
        "coverage": {"girls": cov_g, "boys": cov_b},
        "unvacc": {"girls": unv_g, "boys": unv_b},
        "age_cov": dag,
        "trend_cov": ts_cov,
        "trend_unv": ts_unv,
    }


### ---------------------------------------------------------------------
# User interface
###

app_ui = ui.page_fluid(
    ui.include_css("styles.css"),
    ui.div(
        ui.img(src="logo.png", alt="logo", style="height:60px;margin-right:12px;"),
        ui.h3("HPV Vaccination Coverage Dashboard", class_="header-title"),
        class_="header flex-row",
    ),
    ui.layout_sidebar(
        ui.sidebar(
            ui.h4("Select view"),
            ui.input_select("vaccine", "Vaccine", choices=vaccination_names, selected=DEFAULT_VACCINE),
            ui.input_select("region", "Region", choices=region_options, selected="Australia"),
            ui.hr(),
            ui.p("Explore coverage and unvaccinated counts by geography and programme."),
            width=260,
        ),
        ui.div(ui.output_text("latest_year"), class_="latest-year-banner"),
        # Row 1: two gauges + bar card
        ui.row(
            ui.column(
                4,
                ui.card(
                    ui.h5(ui.output_text("title_girls")),
                    output_widget("gauge_girls"),
                    class_="metric-card",
                ),
            ),
            ui.column(
                4,
                ui.card(
                    ui.h5(ui.output_text("title_boys")),
                    output_widget("gauge_boys"),
                    class_="metric-card",
                ),
            ),
            ui.column(
                4,
                ui.card(
                    ui.h5(ui.output_text("title_unvacc")),
                    ui.div(
                        ui.div(
                            ui.h2(ui.output_text("unv_g"), class_="unvacc-number girls"),
                            ui.p("Girls", class_="unvacc-label"),
                            class_="unvacc-cell",
                        ),
                        ui.div(
                            ui.h2(ui.output_text("unv_b"), class_="unvacc-number boys"),
                            ui.p("Boys", class_="unvacc-label"),
                            class_="unvacc-cell",
                        ),
                        class_="unvacc-grid",
                    ),
                    class_="metric-card",
                ),
            ),
        ),
        # Row 2: butterfly + coverage trend
        ui.row(
            ui.column(
                6,
                ui.card(
                    ui.h5(ui.output_text("title_pyramid")),
                    output_widget("pyramid"),
                    class_="metric-card",
                ),
            ),
            ui.column(
                6,
                ui.card(
                    ui.h5(ui.output_text("title_trend_cov")),
                    output_widget("trend_cov"),
                    class_="metric-card",
                ),
            ),
        ),
        # Row 3: unvaccinated trend (sixth plot)
        ui.row(
            ui.column(
                12,
                ui.card(
                    ui.h5(ui.output_text("title_trend_unv")),
                    output_widget("trend_unv"),
                    class_="metric-card",
                ),
            ),
        ),
    ),
)


### ---------------------------------------------------------------------
# Server
###

def server(input, output, session):
    @reactive.calc
    def metrics():
        return compute_metrics(get_region_df(input.region()), input.vaccine())

    # Gauges
    def gauge_figure(value: float, accent_color: str):
        value = max(0.0, min(1.0, float(value)))
        if value >= 0.9:
            bar_color = "#4CAF50"
        elif value >= 0.8:
            bar_color = "#F39C12"
        else:
            bar_color = "#E74C3C"

        display_value = round(value * 100, 1)

        fig = go.Figure(
            go.Indicator(
                mode="gauge",
                value=display_value,
                gauge={
                    "shape": "angular",
                    "axis": {
                        "range": [0, 100],
                        "tickvals": [0, 20, 40, 60, 80, 100],
                        "ticktext": ["0%", "20%", "40%", "60%", "80%", "100%"],
                    },
                    "bar": {"color": bar_color, "thickness": 0.35},
                    "bgcolor": "#f2f3f7",
                    "steps": [{"range": [0, 100], "color": "#e6e9ef"}],
                },
            )
        )
        fig.update_layout(
            margin=dict(l=20, r=20, t=20, b=0),
            height=220,
            annotations=[
                dict(
                    text=f"{display_value:.1f}%",
                    x=0.5,
                    y=1.2,
                    showarrow=False,
                    font=dict(size=30, color=accent_color, family="'Segoe UI', sans-serif"),
                )
            ],
        )
        return fig

    @render_plotly
    def gauge_girls():
        return gauge_figure(metrics()["coverage"]["girls"], "#7E57C2")

    @render_plotly
    def gauge_boys():
        return gauge_figure(metrics()["coverage"]["boys"], "#2E86C1")

    def _title_with_year(base: str) -> str:
        ly = metrics()["latest_year"]
        return f"{base} ({ly})" if ly is not None else f"{base} (no data)"

    @render.text
    def title_girls():
        return _title_with_year("Girls — coverage at age 15")

    @render.text
    def title_boys():
        return _title_with_year("Boys — coverage at age 15")

    @render.text
    def latest_year():
        ly = metrics()["latest_year"]
        return f"Latest available year: {ly}" if ly is not None else "No data available"

    @render.text
    def title_unvacc():
        return _title_with_year("Unvaccinated by age 15")

    # Unvaccinated numbers
    @render.text
    def unv_g():
        return f"{metrics()['unvacc']['girls']:,}"

    @render.text
    def unv_b():
        return f"{metrics()['unvacc']['boys']:,}"

    # Butterfly chart
    @render_plotly
    def pyramid():
        dag = metrics()["age_cov"]
        if dag.empty:
            return go.Figure()
        ages = dag["Age"].astype(str)
        fig = go.Figure()
        fig.add_bar(
            y=ages,
            x=-dag["Females"],
            name="Females",
            orientation="h",
            marker_color="#7E57C2",
            customdata=dag["Females"],
            hovertemplate="Age %{y}<br>Coverage %{customdata:.1%}<extra></extra>",
        )
        fig.add_bar(
            y=ages,
            x=dag["Males"],
            name="Males",
            orientation="h",
            marker_color="#2E86C1",
            customdata=dag["Males"],
            hovertemplate="Age %{y}<br>Coverage %{customdata:.1%}<extra></extra>",
        )
        fig.update_layout(
            barmode="overlay",
            bargap=0.1,
            xaxis=dict(
                tickvals=[-1.0, -0.8, -0.6, -0.4, -0.2, 0, 0.2, 0.4, 0.6, 0.8, 1.0],
                ticktext=[
                    "100%",
                    "80%",
                    "60%",
                    "40%",
                    "20%",
                    "0%",
                    "20%",
                    "40%",
                    "60%",
                    "80%",
                    "100%",
                ],
                range=[-1, 1],
            ),
            yaxis=dict(autorange="reversed"),
            height=400,
            legend=dict(orientation="h", y=1.05, x=0.5, xanchor="center"),
            margin=dict(l=40, r=40, t=40, b=40),
        )
        return fig

    @render.text
    def title_pyramid():
        return _title_with_year("Coverage by attained age — females vs males")

    # Coverage trend chart
    @render_plotly
    def trend_cov():
        ts = metrics()["trend_cov"]
        if ts.empty:
            return go.Figure()
        fig = go.Figure()
        fig.add_scatter(
            x=ts["Year"],
            y=ts["Girls"],
            name="Girls",
            mode="lines+markers",
            line=dict(width=2),
            hovertemplate="Year %{x}<br>Girls %{y:.1%}<extra></extra>",
        )
        fig.add_scatter(
            x=ts["Year"],
            y=ts["Boys"],
            name="Boys",
            mode="lines+markers",
            line=dict(width=2),
            hovertemplate="Year %{x}<br>Boys %{y:.1%}<extra></extra>",
        )
        fig.update_layout(
            yaxis_tickformat=".0%",
            xaxis_title="Year",
            yaxis_title="Coverage",
            height=400,
            legend=dict(orientation="h", y=1.05, x=0.5, xanchor="center"),
            margin=dict(l=40, r=40, t=40, b=40),
        )
        return fig

    @render.text
    def title_trend_cov():
        ts = metrics()["trend_cov"]
        if ts.empty:
            return "Vaccination coverage for cohorts turning 15 years"
        start = int(ts["Year"].min())
        end = int(ts["Year"].max())
        return f"Vaccination coverage for cohorts turning 15 years, {start}–{end}"

    # Unvaccinated count trend chart
    @render_plotly
    def trend_unv():
        ts = metrics()["trend_unv"]
        if ts.empty:
            return go.Figure()
        fig = go.Figure()
        fig.add_scatter(
            x=ts["Year"],
            y=ts["Girls"],
            name="Girls",
            mode="lines+markers",
            line=dict(width=2),
            hovertemplate="Year %{x}<br>Girls %{y:,}<extra></extra>",
        )
        fig.add_scatter(
            x=ts["Year"],
            y=ts["Boys"],
            name="Boys",
            mode="lines+markers",
            line=dict(width=2),
            hovertemplate="Year %{x}<br>Boys %{y:,}<extra></extra>",
        )
        fig.update_layout(
            xaxis_title="Year",
            yaxis_title="Count",
            height=350,
            legend=dict(orientation="h", y=1.05, x=0.5, xanchor="center"),
            margin=dict(l=40, r=40, t=40, b=40),
        )
        return fig

    @render.text
    def title_trend_unv():
        ts = metrics()["trend_unv"]
        if ts.empty:
            return "Unvaccinated count trend — cohorts turning 15"
        start = int(ts["Year"].min())
        end = int(ts["Year"].max())
        return f"Unvaccinated cohorts turning 15 years, {start}–{end}"


app = App(app_ui, server, static_assets=Path(__file__).parent)


# If run directly (e.g. via ``python app.py``) start a server on port 8090
if __name__ == "__main__":
    from shiny import run_app
    run_app(app, host="127.0.0.1", port=8090, launch_browser=True)

