"""
Vaccination Coverage Dashboard
================================

This Shiny for Python application renders a multi‑metric dashboard for
monitoring HPV vaccination uptake across geographic regions (Australia,
state/territory and Primary Health Networks).  The layout mirrors the
hand‑drawn reference and contains six visual elements:

1. Gauges showing coverage for girls and boys at age 15 (stacked in the
   first column).
2. A companion card summarising the number of vaccinated girls and boys
   at age 15.
3. Population pyramids showing coverage by age (percentage) for the
   latest year.
4. Population pyramids showing vaccinated counts by age for the latest
   year.
5. A trend line for unvaccinated counts (girls vs boys) at age 15.
6. A trend line for the percentage unvaccinated (girls vs boys) at
   age 15.

The application reads a single CSV file, ``vaccination_simulation.csv``,
which must reside alongside this script.  Static assets (a CSS file
and logo) should also live in the same directory.
"""

from __future__ import annotations

from pathlib import Path
import math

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

numeric_cols = ["Year", "Age", "Needed_to_vax_F", "Needed_to_vax_M"]
for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

YEAR_MIN = int(df["Year"].min())
EPS = 1e-9


def coverage_rate(vaccine: str, state: str, phn: str, year: int, age: int, sex: str) -> float:
    """Synthetic yet stable coverage estimate for the supplied cohort."""

    base = 0.82
    year_term = 0.013 * (int(year) - YEAR_MIN)
    younger_bonus = 0.004 * max(0, 15 - int(age))
    older_penalty = 0.006 * max(0, int(age) - 15)
    vaccine_term = 0.015 if "HPV" in vaccine else -0.005
    sex_term = 0.008 if sex == "F" else -0.012
    coverage = base + year_term + younger_bonus - older_penalty + vaccine_term + sex_term
    return max(0.6, min(0.97, coverage))


df["Coverage_F"] = [
    coverage_rate(row.Vaccination_Name, row.State, row.PHN, row.Year, row.Age, "F")
    for row in df.itertuples(index=False)
]
df["Coverage_M"] = [
    coverage_rate(row.Vaccination_Name, row.State, row.PHN, row.Year, row.Age, "M")
    for row in df.itertuples(index=False)
]

df["Eligible_F"] = df["Needed_to_vax_F"] / (1 - df["Coverage_F"] + EPS)
df["Eligible_M"] = df["Needed_to_vax_M"] / (1 - df["Coverage_M"] + EPS)

# Vaccination programmes available in the dataset
vaccination_names = sorted(df["Vaccination_Name"].unique())
DEFAULT_VACCINE = next((name for name in vaccination_names if "HPV" in name), vaccination_names[0])

# State/territory abbreviations excluding the Australia total
states = [s for s in sorted(df["State"].unique()) if s != "Australia"]
state_options = ["Australia"] + states

# Mapping of state -> Primary Health Networks (excluding the aggregated "All")
phn_by_state = {
    state: sorted({phn for phn in df.loc[df["State"] == state, "PHN"].unique() if phn != "All"})
    for state in states
}


### ---------------------------------------------------------------------
# Helper functions
###

def get_filtered_df(state: str, phn: str) -> pd.DataFrame:
    """Return rows for the selected state and PHN combination."""

    if state == "Australia":
        return df[(df["State"] == "Australia") & (df["PHN"] == "All")]

    if not state:
        return df[df["PHN"] == phn] if phn and phn != "All" else df[df["PHN"] == "All"]

    if not phn or phn == "All":
        return df[(df["State"] == state) & (df["PHN"] == "All")]

    return df[(df["State"] == state) & (df["PHN"] == phn)]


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
    * vaccinated: dict with 'girls' and 'boys' vaccinated counts at age 15
    * unvacc: dict with 'girls' and 'boys' unvaccinated counts at age 15
    * age_cov_pct: DataFrame with Age, Females and Males columns for the
      latest year (coverage proportions for the butterfly chart)
    * age_cov_counts: DataFrame with Age, Females and Males columns for
      vaccinated counts (butterfly chart)
    * trend_cov: DataFrame with Year, Girls and Boys coverage at age 15
    * trend_unv: DataFrame with Year, Girls and Boys unvaccinated counts at age 15
    * trend_unv_pct: DataFrame with Year, Girls and Boys unvaccinated
      percentages at age 15
    """
    df_v = region_df[region_df["Vaccination_Name"] == vaccine].copy()
    if df_v.empty:
        return {
            "latest_year": None,
            "coverage": {"girls": 0.0, "boys": 0.0},
            "vaccinated": {"girls": 0, "boys": 0},
            "unvacc": {"girls": 0, "boys": 0},
            "age_cov_pct": pd.DataFrame(),
            "age_cov_counts": pd.DataFrame(),
            "trend_cov": pd.DataFrame(),
            "trend_unv": pd.DataFrame(),
            "trend_unv_pct": pd.DataFrame(),
        }

    latest_year = int(df_v["Year"].max())

    # Coverage & counts @ age 15 (latest year)
    d15 = df_v[(df_v["Age"] == 15) & (df_v["Year"] == latest_year)]
    cov_g = weighted_mean(d15, "Coverage_F", "Eligible_F")
    cov_b = weighted_mean(d15, "Coverage_M", "Eligible_M")
    unv_g = int(d15["Needed_to_vax_F"].sum())
    unv_b = int(d15["Needed_to_vax_M"].sum())
    vacc_g = int(round((d15["Coverage_F"] * d15["Eligible_F"]).sum()))
    vacc_b = int(round((d15["Coverage_M"] * d15["Eligible_M"]).sum()))

    # Butterfly data (ages 13–26) @ latest year.
    dag_raw = (
        df_v[(df_v["Year"] == latest_year) & (df_v["Age"].between(13, 26))]
        .copy()
    )
    if not dag_raw.empty:
        dag_raw["Vaccinated_F"] = dag_raw["Coverage_F"] * dag_raw["Eligible_F"]
        dag_raw["Vaccinated_M"] = dag_raw["Coverage_M"] * dag_raw["Eligible_M"]
        dag_pct = (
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
        dag_counts = (
            dag_raw.groupby("Age")
            .agg(
                Females=("Vaccinated_F", "sum"),
                Males=("Vaccinated_M", "sum"),
            )
            .reset_index()
        )
    else:
        dag_pct = pd.DataFrame(columns=["Age", "Females", "Males"])
        dag_counts = pd.DataFrame(columns=["Age", "Females", "Males"])

    all_ages = pd.DataFrame({"Age": list(range(13, 27))})
    dag_pct = all_ages.merge(dag_pct, on="Age", how="left").sort_values("Age")
    dag_counts = all_ages.merge(dag_counts, on="Age", how="left").sort_values("Age")

    missing_age13 = dag_pct.loc[dag_pct["Age"] == 13, ["Females", "Males"]].isna().to_numpy().all()
    if missing_age13:
        approx_rows = df_v[(df_v["Year"] == latest_year) & (df_v["Age"] == 14)].copy()
        if not approx_rows.empty:
            approx_rows["Coverage_F"] = [
                coverage_rate(row.Vaccination_Name, row.State, row.PHN, row.Year, 13, "F")
                for row in approx_rows.itertuples(index=False)
            ]
            approx_rows["Coverage_M"] = [
                coverage_rate(row.Vaccination_Name, row.State, row.PHN, row.Year, 13, "M")
                for row in approx_rows.itertuples(index=False)
            ]
            approx_rows["Vaccinated_F"] = approx_rows["Coverage_F"] * approx_rows["Eligible_F"]
            approx_rows["Vaccinated_M"] = approx_rows["Coverage_M"] * approx_rows["Eligible_M"]
            dag_pct.loc[dag_pct["Age"] == 13, "Females"] = weighted_mean(
                approx_rows, "Coverage_F", "Eligible_F"
            )
            dag_pct.loc[dag_pct["Age"] == 13, "Males"] = weighted_mean(
                approx_rows, "Coverage_M", "Eligible_M"
            )
            dag_counts.loc[dag_counts["Age"] == 13, "Females"] = (
                approx_rows["Vaccinated_F"].sum()
            )
            dag_counts.loc[dag_counts["Age"] == 13, "Males"] = (
                approx_rows["Vaccinated_M"].sum()
            )

    dag_counts[["Females", "Males"]] = dag_counts[["Females", "Males"]].fillna(0.0)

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

    # Unvaccinated trend (age 15) across years
    ts_unv = (
        df_v[df_v["Age"] == 15]
        .groupby("Year")
        .agg(Girls=("Needed_to_vax_F", "sum"), Boys=("Needed_to_vax_M", "sum"))
        .reset_index()
        .sort_values("Year")
    )

    ts_unv_pct = (
        df_v[df_v["Age"] == 15]
        .groupby("Year")
        .apply(
            lambda g: pd.Series(
                {
                    "Girls": float(
                        g["Needed_to_vax_F"].sum() / (g["Eligible_F"].sum() + EPS)
                    ),
                    "Boys": float(
                        g["Needed_to_vax_M"].sum() / (g["Eligible_M"].sum() + EPS)
                    ),
                }
            )
        )
        .reset_index()
        .sort_values("Year")
    )

    return {
        "latest_year": latest_year,
        "coverage": {"girls": cov_g, "boys": cov_b},
        "vaccinated": {"girls": vacc_g, "boys": vacc_b},
        "unvacc": {"girls": unv_g, "boys": unv_b},
        "age_cov_pct": dag_pct,
        "age_cov_counts": dag_counts,
        "trend_cov": ts_cov,
        "trend_unv": ts_unv,
        "trend_unv_pct": ts_unv_pct,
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
            ui.input_select("state", "State", choices=state_options, selected="Australia"),
            ui.input_select("phn", "PHN", choices=["All"], selected="All"),
            ui.hr(),
            ui.p("Explore coverage and unvaccinated counts by state and Primary Health Network."),
            width=260,
        ),
        ui.div(ui.output_text("latest_year"), class_="latest-year-banner"),
        # Row 1
        ui.row(
            ui.column(
                6,
                ui.card(
                    ui.h5("Girls — coverage at age 15"),
                    output_widget("gauge_girls"),
                    class_="metric-card",
                ),
                ui.card(
                    ui.h5("Boys — coverage at age 15"),
                    output_widget("gauge_boys"),
                    class_="metric-card",
                ),
            ),
            ui.column(
                6,
                ui.card(
                    ui.h5("Number vaccinated at age 15"),
                    ui.div(
                        ui.div(
                            ui.h2(ui.output_text("vacc_g"), class_="vacc-number girls"),
                            ui.p("Girls", class_="vacc-label"),
                            class_="text-center",
                        ),
                        ui.div(
                            ui.h2(ui.output_text("vacc_b"), class_="vacc-number boys"),
                            ui.p("Boys", class_="vacc-label"),
                            class_="text-center",
                        ),
                        class_="vacc-flex",
                    ),
                    output_widget("vaccinated_bar"),
                    class_="metric-card",
                ),
            ),
        ),
        # Row 2: population pyramids
        ui.row(
            ui.column(
                6,
                ui.card(
                    ui.h5("Coverage by age in 2024 (percentage)"),
                    output_widget("pyramid_pct"),
                    class_="metric-card",
                ),
            ),
            ui.column(
                6,
                ui.card(
                    ui.h5("Coverage by age in 2024 (count)"),
                    output_widget("pyramid_count"),
                    class_="metric-card",
                ),
            ),
        ),
        # Row 3: unvaccinated trends
        ui.row(
            ui.column(
                6,
                ui.card(
                    ui.h5("Unvaccinated count trend — Girls vs Boys"),
                    output_widget("trend_unv_count"),
                    class_="metric-card",
                ),
            ),
            ui.column(
                6,
                ui.card(
                    ui.h5("Unvaccinated percentage trend — Girls vs Boys"),
                    output_widget("trend_unv_pct"),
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
    @reactive.effect
    def _update_phn_choices():
        state = input.state()
        if state == "Australia":
            choices = ["All"]
        else:
            choices = ["All"] + phn_by_state.get(state, [])
        selected = "All" if "All" in choices else (choices[0] if choices else None)
        ui.update_select("phn", choices=choices, selected=selected)

    @reactive.calc
    def metrics():
        return compute_metrics(get_filtered_df(input.state(), input.phn()), DEFAULT_VACCINE)

    # Gauges
    def gauge_figure(value: float, accent_color: str):
        steps = [
            {"range": [0, 0.8], "color": "#f9d6d2"},
            {"range": [0.8, 0.9], "color": "#fbe5c2"},
            {"range": [0.9, 1.0], "color": "#d9f2d9"},
        ]
        if value >= 0.9:
            bar_color = "#4CAF50"
        elif value >= 0.8:
            bar_color = "#F39C12"
        else:
            bar_color = "#E74C3C"
        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=value,
                number={
                    "valueformat": ".1%",
                    "font": {"size": 28, "color": accent_color},
                },
                gauge={
                    "axis": {
                        "range": [0, 1],
                        "tickvals": [0, 0.25, 0.5, 0.75, 1],
                        "ticktext": ["0%", "25%", "50%", "75%", "100%"],
                    },
                    "bar": {"color": bar_color},
                    "steps": steps,
                },
            )
        )
        fig.update_layout(margin=dict(l=20, r=20, t=10, b=10), height=180)
        return fig

    @render_plotly
    def gauge_girls():
        return gauge_figure(metrics()["coverage"]["girls"], "#7E57C2")

    @render_plotly
    def gauge_boys():
        return gauge_figure(metrics()["coverage"]["boys"], "#2E86C1")

    @render.text
    def latest_year():
        ly = metrics()["latest_year"]
        return f"Latest available year: {ly}" if ly is not None else "No data available"

    # Unvaccinated numbers
    @render.text
    def vacc_g():
        return f"{metrics()['vaccinated']['girls']:,}"

    @render.text
    def vacc_b():
        return f"{metrics()['vaccinated']['boys']:,}"

    @render_plotly
    def vaccinated_bar():
        vals = [metrics()["vaccinated"]["girls"], metrics()["vaccinated"]["boys"]]
        fig = go.Figure(go.Bar(
            x=vals,
            y=["Girls", "Boys"],
            orientation="h",
            marker_color=["#7E57C2", "#2E86C1"],
            text=[f"{v:,}" for v in vals],
            textposition="outside",
        ))
        fig.update_layout(
            xaxis_visible=False,
            yaxis_visible=False,
            height=140,
            margin=dict(l=20, r=20, t=10, b=10),
        )
        return fig

    # Butterfly chart
    @render_plotly
    def pyramid_pct():
        dag = metrics()["age_cov_pct"]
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

    @render_plotly
    def pyramid_count():
        dag = metrics()["age_cov_counts"]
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
            hovertemplate="Age %{y}<br>Vaccinated %{customdata:,.0f}<extra></extra>",
        )
        fig.add_bar(
            y=ages,
            x=dag["Males"],
            name="Males",
            orientation="h",
            marker_color="#2E86C1",
            customdata=dag["Males"],
            hovertemplate="Age %{y}<br>Vaccinated %{customdata:,.0f}<extra></extra>",
        )
        arr = dag[["Females", "Males"]].fillna(0).to_numpy().flatten()
        max_count = float(arr.max()) if arr.size else 0.0
        if max_count <= 0:
            limit = 1.0
        else:
            magnitude = 10 ** int(math.floor(math.log10(max_count)))
            limit = math.ceil(max_count / magnitude) * magnitude
        tick_vals = [limit * i / 4 for i in range(5)]
        if limit >= 10:
            tick_text = [f"{abs(v):,.0f}" for v in tick_vals]
        else:
            tick_text = [f"{abs(v):,.1f}" for v in tick_vals]
        fig.update_layout(
            barmode="overlay",
            bargap=0.1,
            xaxis=dict(
                range=[-limit, limit],
                tickvals=[-v for v in reversed(tick_vals[1:])] + [0] + tick_vals[1:],
                ticktext=list(reversed(tick_text[1:])) + ["0"] + tick_text[1:],
            ),
            yaxis=dict(autorange="reversed"),
            height=400,
            legend=dict(orientation="h", y=1.05, x=0.5, xanchor="center"),
            margin=dict(l=60, r=60, t=40, b=40),
        )
        return fig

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

    # Unvaccinated count trend chart
    @render_plotly
    def trend_unv_count():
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

    @render_plotly
    def trend_unv_pct():
        ts = metrics()["trend_unv_pct"]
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
            xaxis_title="Year",
            yaxis_title="Percentage unvaccinated",
            yaxis_tickformat=".0%",
            height=350,
            legend=dict(orientation="h", y=1.05, x=0.5, xanchor="center"),
            margin=dict(l=40, r=40, t=40, b=40),
        )
        return fig


app = App(app_ui, server)


# If run directly (e.g. via ``python app.py``) start a server on port 8090
if __name__ == "__main__":
    from shiny import run_app
    run_app(app, host="127.0.0.1", port=8090, launch_browser=True)