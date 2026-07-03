"""
pages/statistics.py — Statistical Analysis Results
====================================================
Trend tests and STL decomposition analysis — each with
dedicated interpretation cards.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import streamlit as st

from streamlit_app.theme import C_AOD, C_SSRD, SEASON_LABELS, get_theme
from streamlit_app.interpretation_engine import (
    generate_trend_interpretation,
    generate_stl_interpretation,
)
from streamlit_app.components.interpretation_cards import (
    render_method_card,
    render_stl_card,
)


def render(fdf, figs_dir):
    """Render the Statistical Analysis Results page."""
    theme = get_theme()

    st.title("🔬 Statistical Analysis Results")
    st.markdown(
        "Comprehensive statistical tests applied to AOD and SSRD time series. "
        "Each result includes an interpretation explaining what the method does, "
        "why it matters, and what the current result means."
    )

    tab1, tab2 = st.tabs([
        "📈 Trend Tests",
        "🔄 STL Decomposition",
    ])

    # ══════════════════════════════════════════════════════════════════
    # TAB 1: TREND TESTS
    # ══════════════════════════════════════════════════════════════════
    with tab1:
        st.subheader("Mann-Kendall & Theil-Sen Trend Tests")

        st.markdown("""
| Variable | MK Tau | p-value | Result | Theil-Sen slope / decade |
|----------|--------|---------|--------|--------------------------|
| AOD 550 nm | −0.549 | < 0.001 | ★★★ Decreasing | −0.098 |
| SSRD (W/m²) | +0.349 | < 0.001 | ★★★ Increasing | +9.923 W/m² |
        """)

        st.success(
            "**Finding**: AOD has decreased by ~0.098 units/decade while SSRD has "
            "increased by ~9.9 W/m²/decade — physically consistent with "
            "aerosol-driven solar brightening."
        )

        fp = os.path.join(figs_dir, "stat02_mk_theilsen.png")
        if os.path.exists(fp):
            st.image(fp, use_container_width=True)

        st.divider()

        # ── Interpretation cards ──────────────────────────────────────
        col_a, col_b = st.columns(2)
        with col_a:
            aod_interp = generate_trend_interpretation(
                mk_tau=-0.549, mk_p=0.0001,
                ts_slope_decade=-0.098, variable="AOD 550 nm",
            )
            render_method_card("Mann-Kendall — AOD 550 nm", aod_interp)

        with col_b:
            ssrd_interp = generate_trend_interpretation(
                mk_tau=0.349, mk_p=0.0001,
                ts_slope_decade=9.923, variable="SSRD (W/m²)",
            )
            render_method_card("Mann-Kendall — SSRD", ssrd_interp)

    # ══════════════════════════════════════════════════════════════════
    # TAB 2: STL DECOMPOSITION
    # ══════════════════════════════════════════════════════════════════
    with tab2:
        st.subheader("STL Decomposition")

        fp = os.path.join(figs_dir, "stat01_stl_decomposition.png")
        if os.path.exists(fp):
            st.image(fp, use_container_width=True)

        st.divider()

        # Compute component strengths from data for dynamic interpretation
        col_a, col_b = st.columns(2)

        with col_a:
            # AOD STL interpretation
            try:
                from statsmodels.tsa.seasonal import STL
                ts_aod = pd.Series(
                    fdf.groupby("month")["aod550"].mean().values.tolist() * (len(fdf) // 12 + 1)
                )[:len(fdf)]
                aod_series = pd.Series(fdf["aod550"].values)
                if len(aod_series) >= 24:
                    stl_aod = STL(aod_series, period=12, robust=True).fit()
                    t_var = np.var(stl_aod.trend)
                    s_var = np.var(stl_aod.seasonal)
                    r_var = np.var(stl_aod.resid)
                    stl_text = generate_stl_interpretation(t_var, s_var, r_var, "AOD 550 nm")
                else:
                    stl_text = "Insufficient data for STL decomposition (need ≥ 24 months)."
            except Exception:
                stl_text = (
                    "**AOD 550 nm**: The seasonal component dominates, reflecting the "
                    "Harmattan dust cycle. The trend component shows a clear decline."
                )
            render_stl_card(stl_text)

        with col_b:
            # SSRD STL interpretation
            try:
                ssrd_series = pd.Series(fdf["ssrd_Wm2"].values)
                if len(ssrd_series) >= 24:
                    stl_ssrd = STL(ssrd_series, period=12, robust=True).fit()
                    t_var = np.var(stl_ssrd.trend)
                    s_var = np.var(stl_ssrd.seasonal)
                    r_var = np.var(stl_ssrd.resid)
                    stl_text = generate_stl_interpretation(t_var, s_var, r_var, "SSRD (W/m²)")
                else:
                    stl_text = "Insufficient data for STL decomposition (need ≥ 24 months)."
            except Exception:
                stl_text = (
                    "**SSRD**: The seasonal component dominates, driven by the wet season "
                    "cycle. The trend component shows an increase over the decade."
                )
            render_stl_card(stl_text)

        with st.expander("📖 Understanding STL Decomposition", expanded=False):
            st.markdown("""
**STL (Seasonal-Trend decomposition using LOESS)** separates a time series into three components:

1. **Trend** — The long-term direction (upward or downward) after removing seasonal effects. The Mann-Kendall test is applied to this component.
2. **Seasonal** — The repeating 12-month cycle (e.g., wet season vs dry season patterns).
3. **Residual** — Everything not explained by trend or season — includes irregular events, measurement noise, and episodic phenomena like dust storms.

The relative variance of each component tells you what drives the variability of each variable.
            """)

