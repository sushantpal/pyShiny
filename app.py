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

# Vaccination programmes available in the dataset
vaccination_names = sorted(df["Vaccination_Name"].unique())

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

    # Coverage & unvaccinated @ age 15 (latest year)
    d15 = df_v[(df_v["Age"] == 15) & (df_v["Year"] == latest_year)]
    if d15.empty:
        # compute mean across all available rows for Age=15 in latest year
        d15 = df_v[(df_v["Age"] == 15) & (df_v["Year"] == latest_year)]
    cov_g = float(d15["HPV_Vaccination_Females"].mean())
    cov_b = float(d15["HPV_Vaccination_Males"].mean())
    unv_g = int(d15["Needed_to_vax_F"].sum())
    unv_b = int(d15["Needed_to_vax_M"].sum())

    # Butterfly data (ages 14–26) @ latest year.  Use means across PHNs.
    dag = (
        df_v[(df_v["Year"] == latest_year) & (df_v["Age"].between(14, 26))]
        .groupby("Age", as_index=False)
        .agg(Females=("HPV_Vaccination_Females", "mean"),
             Males=("HPV_Vaccination_Males", "mean"))
    )

    # Coverage trend (age 15) across years
    ts_cov = (
        df_v[df_v["Age"] == 15]
        .sort_values("Year")[["Year", "HPV_Vaccination_Females", "HPV_Vaccination_Males"]]
        .rename(columns={
            "HPV_Vaccination_Females": "Girls",
            "HPV_Vaccination_Males": "Boys",
        })
    )

    # Unvaccinated trend (age 15) across years
    ts_unv = (
        df_v[df_v["Age"] == 15]
        .sort_values("Year")[["Year", "Needed_to_vax_F", "Needed_to_vax_M"]]
        .rename(columns={
            "Needed_to_vax_F": "Girls",
            "Needed_to_vax_M": "Boys",
        })
    )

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
            ui.input_select("region", "Region", choices=region_options, selected="Australia"),
            ui.input_select("vaccine", "Vaccine", choices=vaccination_names, selected=vaccination_names[0]),
            ui.hr(),
            ui.p("Explore coverage and unvaccinated counts by geography and programme."),
            width=260,
        ),
        # Row 1: two gauges + bar card
        ui.row(
            ui.column(
                4,
                ui.card(
                    ui.h5("Girls — coverage at age 15"),
                    output_widget("gauge_girls"),
                    class_="metric-card",
                ),
            ),
            ui.column(
                4,
                ui.card(
                    ui.h5("Boys — coverage at age 15"),
                    output_widget("gauge_boys"),
                    class_="metric-card",
                ),
            ),
            ui.column(
                4,
                ui.card(
                    ui.h5("Number unvaccinated by age 15"),
                    ui.div(
                        ui.div(
                            ui.h2(ui.output_text("unv_g"), class_="unvacc-number girls"),
                            ui.p("Girls", class_="unvacc-label"),
                            class_="text-center",
                        ),
                        ui.div(
                            ui.h2(ui.output_text("unv_b"), class_="unvacc-number boys"),
                            ui.p("Boys", class_="unvacc-label"),
                            class_="text-center",
                        ),
                        class_="unvacc-flex",
                    ),
                    output_widget("unvacc_bar"),
                    class_="metric-card",
                ),
            ),
        ),
        # Row 2: butterfly + coverage trend
        ui.row(
            ui.column(
                6,
                ui.card(
                    ui.h5("Coverage by attained age (latest year)"),
                    output_widget("pyramid"),
                    class_="metric-card",
                ),
            ),
            ui.column(
                6,
                ui.card(
                    ui.h5("Coverage trend for cohorts turning 15"),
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
                    ui.h5("Unvaccinated count trend — cohorts turning 15"),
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
    def gauge_figure(value: float, bar_color: str):
        steps = [
            {"range": [0, 0.8], "color": "#D9534F"},
            {"range": [0.8, 0.9], "color": "#F0AD4E"},
            {"range": [0.9, 1.0], "color": "#5CB85C"},
        ]
        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=value,
                number={"valueformat": ".1%", "font": {"size": 24}},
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
        fig.update_layout(margin=dict(l=20, r=20, t=10, b=10), height=200)
        return fig

    @render_plotly
    def gauge_girls():
        return gauge_figure(metrics()["coverage"]["girls"], "#7E57C2")

    @render_plotly
    def gauge_boys():
        return gauge_figure(metrics()["coverage"]["boys"], "#2E86C1")

    # Unvaccinated numbers
    @render.text
    def unv_g():
        return f"{metrics()['unvacc']['girls']:,}"

    @render.text
    def unv_b():
        return f"{metrics()['unvacc']['boys']:,}"

    @render_plotly
    def unvacc_bar():
        vals = [metrics()["unvacc"]["girls"], metrics()["unvacc"]["boys"]]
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
            height=120,
            margin=dict(l=20, r=20, t=10, b=10),
        )
        return fig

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
            hovertemplate="Age %{y}<br>Coverage %{x:.1%}<extra></extra>",
        )
        fig.add_bar(
            y=ages,
            x=dag["Males"],
            name="Males",
            orientation="h",
            marker_color="#2E86C1",
            hovertemplate="Age %{y}<br>Coverage %{x:.1%}<extra></extra>",
        )
        fig.update_layout(
            barmode="overlay",
            bargap=0.1,
            xaxis=dict(
                tickvals=[-1, -0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75, 1],
                ticktext=["100%", "75%", "50%", "25%", "0%", "25%", "50%", "75%", "100%"],
                range=[-1, 1],
            ),
            yaxis=dict(autorange="reversed"),
            height=400,
            legend=dict(orientation="h", y=1.05, x=0.5, xanchor="center"),
            margin=dict(l=40, r=40, t=40, b=40),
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
    def trend_unv():
        ts = metrics()["trend_unv"]
        if ts.empty:
            return go.Figure()
        fig = go.Figure()
        fig.add_scatter(
            x=ts["Year"],
            y=ts["Girls"],
            name="Girls (unvacc.)",
            mode="lines+markers",
            line=dict(width=2),
            hovertemplate="Year %{x}<br>Girls %{y:,}<extra></extra>",
        )
        fig.add_scatter(
            x=ts["Year"],
            y=ts["Boys"],
            name="Boys (unvacc.)",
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


app = App(app_ui, server)


# If run directly (e.g. via ``python app.py``) start a server on port 8090
if __name__ == "__main__":
    from shiny import run_app
    run_app(app, host="127.0.0.1", port=8090, launch_browser=True)