"""
pages/overview.py — Overview Dashboard Page
=============================================
Project overview with key metrics, dual-axis time series chart,
seasonal summary, and dynamic interpretation panel.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import streamlit as st

from streamlit_app.theme import (
    C_AOD, C_SSRD, SEASON_COLORS, SEASON_LABELS, SEASON_SHORT_DESC, get_theme,
)
from streamlit_app.interpretation_engine import generate_dual_axis_interpretation
from streamlit_app.components.interpretation_cards import render_interpretation_card
from streamlit_app.components.metrics_display import render_metric_row


def render(df, fdf, figs_dir):
    """Render the Overview Dashboard page."""
    theme = get_theme()

    st.title("📊 Project Overview")
    st.markdown(
        "Exploratory, statistical, and ML analysis of **AOD 550 nm** and "
        "**Surface Solar Flux (SSRD)** over Kaduna, Nigeria using "
        "CAMS EAC4 & ERA5 reanalysis data (2015–2024)."
    )

    # ── Key Metrics Row ───────────────────────────────────────────────
    st.markdown("")
    render_metric_row([
        {"label": "Total Months", "value": f"{len(df)}", "delta": "120 records"},
        {"label": "Mean AOD 550 nm", "value": f"{df['aod550'].mean():.3f}",
         "delta": f"±{df['aod550'].std():.3f}"},
        {"label": "Mean SSRD", "value": f"{df['ssrd_Wm2'].mean():.1f} W/m²"},
        {"label": "AOD Decadal Trend", "value": "↓ Decreasing", "delta": "τ = −0.55 ***"},
        {"label": "Best ML Model", "value": "Prophet", "delta": "R² = 0.962"},
    ])

    st.divider()

    # ── Dual-Axis Time Series ─────────────────────────────────────────
    col1, col2 = st.columns([1.7, 1])

    with col1:
        st.subheader("Dual-Axis Time Series")
        fig, ax1 = plt.subplots(figsize=(10, 4))
        ax2 = ax1.twinx()

        ax1.plot(fdf["date"], fdf["aod550"], color=C_AOD, lw=1.6, label="AOD 550 nm")
        ax1.fill_between(fdf["date"], fdf["aod550"], alpha=0.12, color=C_AOD)
        ax2.plot(fdf["date"], fdf["ssrd_Wm2"], color=C_SSRD, lw=1.6, ls="--",
                 label="SSRD (W/m²)")

        ax1.set_ylabel("AOD 550 nm", color=C_AOD)
        ax2.set_ylabel("SSRD (W/m²)", color=C_SSRD)
        ax1.tick_params(axis="y", labelcolor=C_AOD)
        ax2.tick_params(axis="y", labelcolor=C_SSRD)

        l1, b1 = ax1.get_legend_handles_labels()
        l2, b2 = ax2.get_legend_handles_labels()
        ax1.legend(l1 + l2, b1 + b2, loc="upper right", fontsize=9, framealpha=0.9)

        fig.patch.set_facecolor(theme["chart_bg"])
        ax1.set_facecolor(theme["chart_bg"])
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col2:
        st.subheader("Seasonal Summary")
        sea = fdf.groupby("season").agg(
            AOD=("aod550", "mean"),
            SSRD=("ssrd_Wm2", "mean"),
            ARE=("ARE_proxy", "mean"),
        ).round(3)

        # Replace index with full season names
        sea.index = sea.index.map(
            lambda s: f"{SEASON_LABELS.get(s, s)}"
        )
        st.dataframe(sea, use_container_width=True)

        # Season legend
        for code, desc in SEASON_SHORT_DESC.items():
            color = SEASON_COLORS[code]
            st.markdown(
                f'<span style="color:{color}; font-weight:600;">●</span> '
                f'**{SEASON_LABELS[code]}** — {desc}',
                unsafe_allow_html=True,
            )

    # ── Dynamic Interpretation Panel ──────────────────────────────────
    st.divider()
    seasons_in_data = fdf["season"].unique().tolist()
    interpretation = generate_dual_axis_interpretation(
        aod_data=fdf["aod550"].values,
        ssrd_data=fdf["ssrd_Wm2"].values,
        dates=fdf["date"].values,
        seasons_selected=seasons_in_data,
    )
    render_interpretation_card(
        title="Dynamic Interpretation — Dual-Axis Analysis",
        icon="🧠",
        sections=interpretation,
        theme=theme,
    )