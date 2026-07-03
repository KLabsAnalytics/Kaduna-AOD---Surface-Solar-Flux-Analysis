"""
app.py — Kaduna AOD & Solar Flux Dashboard
========================================================
AOD vs Surface Solar Flux | Kaduna Region, Nigeria | 2015-2024

This is the main entry point. It handles:
  - Page configuration
  - Data loading
  - Sidebar navigation with full season name label
  - Routing to page modules

Architecture:
  streamlit_app/
  ├── app.py                      (this file — orchestrator)
  ├── theme.py                    (theme system)
  ├── interpretation_engine.py    (dynamic explanation generator)
  ├── pages/                      (page modules)
  └── components/                 (reusable UI components)
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import streamlit as st

warnings.filterwarnings('ignore')

# ── Ensure the project root is on sys.path for imports ────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# ── Paths ─────────────────────────────────────────────────────────────
DATA = os.path.join(ROOT, "data", "processed", "combined_cleaned_dataset.csv")
FIGS = os.path.join(ROOT, "outputs", "figures")
TABS = os.path.join(ROOT, "outputs", "tables")

# ── Page configuration (must be the first Streamlit call) ─────────────
st.set_page_config(
    page_title="Kaduna AOD & Solar Flux Dashboard",
    page_icon="🌤️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Theme system ──────────────────────────────────────────────────────
from streamlit_app.theme import (
    get_theme, apply_matplotlib_theme,
    inject_custom_css, SEASON_LABELS, SEASON_COLORS,
)

theme = get_theme()
inject_custom_css(theme)
apply_matplotlib_theme(theme)

# ── Import page modules ──────────────────────────────────────────────
from streamlit_app.page_modules import overview as pg_overview
from streamlit_app.page_modules import timeseries as pg_timeseries
from streamlit_app.page_modules import scatter_explorer as pg_scatter
from streamlit_app.page_modules import statistics as pg_statistics
from streamlit_app.page_modules import ml_models as pg_ml
from streamlit_app.page_modules import ssrd_estimator as pg_ssrd
from streamlit_app.page_modules import data_explorer as pg_data


# ══════════════════════════════════════════════════════════════════════
# DATA LOADING
# ══════════════════════════════════════════════════════════════════════
@st.cache_data
def load_data():
    """Load and prepare the combined cleaned dataset."""
    df = pd.read_csv(DATA, parse_dates=["date"])
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["season"] = df["month"].map({
        1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
        6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON", 12: "DJF",
    })
    return df


def filter_df(df, year_range, seasons):
    """Filter dataframe by year range and seasons."""
    return df[
        (df["year"] >= year_range[0])
        & (df["year"] <= year_range[1])
        & (df["season"].isin(seasons))
    ].copy()


# ══════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════
def sidebar(df):
    """Render the sidebar with navigation and filters."""
    st.sidebar.title("🌤️ Kaduna Atmospheric Dashboard")
    st.sidebar.markdown("**AOD and Solar Flux Analysis**")
    st.sidebar.divider()

    # ── Navigation ────────────────────────────────────────────────────
    # Logical flow: explore → visualize → test → model → predict → data
    page = st.sidebar.radio("Navigate", [
        "📊 Overview",
        "🔮 SSRD Estimator",
        "📈 Time Series Explorer",
        "🔍 Scatter Explorer",
        "🔬 Statistical Analysis",
        "🤖 ML Model Results",
        "📁 Data Explorer",
    ])

    st.sidebar.divider()

    # ── Year range filter ─────────────────────────────────────────────
    yr_min, yr_max = int(df["year"].min()), int(df["year"].max())
    year_range = st.sidebar.slider("Year range", yr_min, yr_max, (yr_min, yr_max))

    # ── Season filter (full descriptive names) ────────────────────────
    season_options = ["DJF", "MAM", "JJA", "SON"]
    seasons = st.sidebar.multiselect(
        "Seasons",
        season_options,
        default=season_options,
        format_func=lambda s: SEASON_LABELS.get(s, s),
    )

    st.sidebar.divider()
    st.sidebar.caption("Sources: CAMS EAC4 · ERA5 | Kaduna, Nigeria")

    return page, year_range, seasons


# ══════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════
def main():
    """Main application entry point."""
    df = load_data()
    page, year_range, seasons = sidebar(df)
    fdf = filter_df(df, year_range, seasons)

    # ── Route to page modules ─────────────────────────────────────────
    if page == "📊 Overview":
        pg_overview.render(df, fdf, FIGS)

    elif page == "📈 Time Series Explorer":
        pg_timeseries.render(fdf)

    elif page == "🔍 Scatter Explorer":
        pg_scatter.render(df, fdf)

    elif page == "🔬 Statistical Analysis":
        pg_statistics.render(fdf, FIGS)

    elif page == "🤖 ML Model Results":
        pg_ml.render(df, FIGS, TABS)

    elif page == "🔮 SSRD Estimator":
        pg_ssrd.render(df)

    elif page == "📁 Data Explorer":
        pg_data.render(df, fdf)


if __name__ == "__main__":
    main()
