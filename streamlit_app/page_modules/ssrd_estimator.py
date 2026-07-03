"""
pages/ssrd_estimator.py — Climatology-Adjusted SSRD Estimator
==============================================================
Standalone page for the SSRD prediction tool with input controls,
prediction results, and dynamic explanations that update live.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import streamlit as st

from streamlit_app.theme import (
    C_SSRD, SEASON_LABELS, SEASON_COLORS, get_theme,
)
from streamlit_app.interpretation_engine import (
    generate_ssrd_prediction_interpretation,
    MONTH_NAMES,
)
from streamlit_app.components.interpretation_cards import render_interpretation_card
from streamlit_app.components.chart_helpers import MONTHS_SHORT


SEASON_MAP = {
    1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
    6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON", 12: "DJF",
}


def render(df):
    """Render the SSRD Estimator page."""
    theme = get_theme()

    st.title("🔮 Climatology-Adjusted SSRD Estimator")
    st.markdown(
        "Estimate surface solar flux (SSRD) for a given month based on "
        "climatological baselines and atmospheric conditions. Adjust the "
        "inputs below and see the prediction update in real time."
    )

    # ── Method explanation ────────────────────────────────────────────
    with st.expander("📖 How This Estimator Works", expanded=False):
        st.markdown("""
This estimator uses the **climatological monthly mean SSRD** as a baseline, then
applies physically-motivated linear adjustments for:

1. **Cloud Cover** — Clouds are the strongest modulator of surface solar flux.
   Each 1% increase in cloud fraction reduces SSRD by ~12 W/m².
2. **Aerosol Optical Depth (AOD)** — Aerosols scatter and absorb solar radiation.
   Deviations from the mean AOD (0.4) adjust SSRD by ~15 W/m² per 0.1 AOD units.
3. **Relative Humidity** — Higher humidity enhances aerosol hygroscopic growth and
   haze formation, reducing solar transmittance (~0.8 W/m² per 1% RH above average).
        """)

    st.divider()

    # ── Input Controls ────────────────────────────────────────────────
    st.subheader("🎛️ Input Controls")

    col1, col2, col3 = st.columns(3)
    aod_i = col1.slider(
        "AOD 550 nm",
        min_value=0.10, max_value=0.90, value=0.40, step=0.01,
        help="Aerosol Optical Depth at 550 nm. Higher = more aerosols.",
    )
    cc_i = col2.slider(
        "Cloud Cover (fraction)",
        min_value=0.0, max_value=0.10, value=0.02, step=0.005,
        help="925 hPa cloud cover fraction. 0 = clear sky.",
    )
    rh_i = col3.slider(
        "Relative Humidity (%)",
        min_value=5.0, max_value=90.0, value=50.0, step=1.0,
        help="Near-surface relative humidity percentage.",
    )

    month_i = st.select_slider(
        "Month",
        options=list(range(1, 13)),
        value=6,
        format_func=lambda m: f"{MONTH_NAMES[m - 1]} ({SEASON_LABELS[SEASON_MAP[m]]})",
    )

    # ── Prediction Calculation ────────────────────────────────────────
    clim_val = df.groupby("month")["ssrd_Wm2"].mean().get(month_i, 250.0)
    adj = -cc_i * 1200 - (aod_i - 0.4) * 15 - (rh_i - 50) * 0.8
    pred_ssrd = max(100.0, clim_val + adj)

    st.divider()

    # ── Prediction Results ────────────────────────────────────────────
    st.subheader("🎯 Prediction Results")

    col_r1, col_r2, col_r3 = st.columns(3)
    departure = pred_ssrd - clim_val
    col_r1.metric(
        "Estimated SSRD",
        f"{pred_ssrd:.1f} W/m²",
        f"{departure:+.1f} W/m² from climatology",
    )
    col_r2.metric(
        "Climatological Base",
        f"{clim_val:.1f} W/m²",
        f"{MONTH_NAMES[month_i - 1]}",
    )
    col_r3.metric(
        "Season",
        SEASON_LABELS[SEASON_MAP[month_i]],
    )

    # ── Visual: Climatology bar with prediction marker ────────────────
    st.markdown("")
    clim_monthly = df.groupby("month")["ssrd_Wm2"].mean()

    fig, ax = plt.subplots(figsize=(10, 3.5))
    fig.patch.set_facecolor(theme["chart_bg"])
    ax.set_facecolor(theme["chart_bg"])

    colors = []
    for m in range(1, 13):
        season = SEASON_MAP[m]
        colors.append(SEASON_COLORS[season])

    bars = ax.bar(
        MONTHS_SHORT, clim_monthly.values, color=colors, alpha=0.6,
        edgecolor="white", lw=0.5,
    )

    # Highlight selected month
    bars[month_i - 1].set_alpha(1.0)
    bars[month_i - 1].set_edgecolor("#333333")
    bars[month_i - 1].set_linewidth(2)

    # Prediction marker
    ax.plot(
        month_i - 1, pred_ssrd, "D", color="#D73027", ms=12,
        zorder=10, label=f"Prediction: {pred_ssrd:.1f} W/m²",
    )
    ax.axhline(
        pred_ssrd, color="#D73027", ls="--", lw=1, alpha=0.6,
    )

    ax.set_ylabel("SSRD (W/m²)")
    ax.set_title("Monthly Climatology with Prediction", fontweight="bold")
    ax.legend(fontsize=9, framealpha=0.9)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # ── Dynamic Explanations ──────────────────────────────────────────
    st.divider()
    interpretation = generate_ssrd_prediction_interpretation(
        pred_ssrd=pred_ssrd,
        clim_val=clim_val,
        aod=aod_i,
        cc=cc_i,
        rh=rh_i,
        month=month_i,
    )

    render_interpretation_card(
        title="Live Prediction Explanation",
        icon="🧠",
        sections=interpretation,
        theme=theme,
    )