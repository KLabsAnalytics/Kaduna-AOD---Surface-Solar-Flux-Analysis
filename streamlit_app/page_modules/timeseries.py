"""
pages/timeseries.py — Interactive Time Series Explorer
=======================================================
Variable exploration with rolling means, wet season shading,
monthly climatology, and live interpretation sections.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import streamlit as st

from streamlit_app.theme import C_AOD, C_SSRD, C_ARE, get_theme
from streamlit_app.components.chart_helpers import (
    VAR_LABELS, VAR_COLORS, MONTHS_SHORT, get_var_label, get_var_color,
)
from streamlit_app.interpretation_engine import (
    generate_timeseries_interpretation,
    generate_climatology_interpretation,
)
from streamlit_app.components.interpretation_cards import render_interpretation_card


def render(fdf):
    """Render the Time Series Explorer page."""
    theme = get_theme()

    st.title("📈 Interactive Time Series Explorer")

    # ── Variable selector ─────────────────────────────────────────────
    available_vars = [c for c in VAR_LABELS if c in fdf.columns]
    var = st.selectbox(
        "Select Variable",
        available_vars,
        format_func=lambda x: VAR_LABELS.get(x, x),
        key="ts_var_select",
    )

    col_a, col_b = st.columns(2)
    show_roll = col_a.checkbox("12-month rolling mean", value=True)
    show_shade = col_b.checkbox("JJA wet season shading", value=True)

    color = get_var_color(var)
    label = get_var_label(var)

    # ── Main time series chart ────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(11, 4.5))
    fig.patch.set_facecolor(theme["chart_bg"])
    ax.set_facecolor(theme["chart_bg"])

    if show_shade:
        for yr in fdf["year"].unique():
            ax.axvspan(
                __import__("pandas").Timestamp(f"{yr}-06-01"),
                __import__("pandas").Timestamp(f"{yr}-09-01"),
                color="#4575B4", alpha=0.07, lw=0,
            )

    ax.plot(fdf["date"], fdf[var], color=color, lw=1.5, alpha=0.85, label=label)
    ax.fill_between(fdf["date"], fdf[var], alpha=0.10, color=color)

    if show_roll:
        roll = fdf.set_index("date")[var].rolling(12, center=True).mean()
        ax.plot(roll.index, roll.values, "k--", lw=2, label="12-mo rolling mean")

    ax.axhline(
        fdf[var].mean(), color="gray", ls=":", lw=1.2,
        label=f"Mean = {fdf[var].mean():.3g}",
    )
    ax.set_ylabel(label)
    ax.legend(fontsize=9, framealpha=0.9)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # ── Summary metrics ───────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Mean", f"{fdf[var].mean():.4g}")
    c2.metric("Std Dev", f"{fdf[var].std():.4g}")
    c3.metric("Min", f"{fdf[var].min():.4g}")
    c4.metric("Max", f"{fdf[var].max():.4g}")

    # ── Live interpretation ───────────────────────────────────────────
    st.divider()
    interpretation = generate_timeseries_interpretation(
        data=fdf[var].values,
        var_name=var,
        var_label=label,
        dates=fdf["date"].values,
        months=fdf["month"].values,
    )

    tab_tech, tab_simple = st.tabs(["🔬 Technical Interpretation", "📖 Plain-Language Summary"])

    with tab_tech:
        render_interpretation_card(
            title=f"Live Analysis — {label}",
            icon="🧠",
            sections=interpretation,
            theme=theme,
        )

    with tab_simple:
        # Generate a simplified version for non-technical users
        simple_sections = {}
        if "seasonal_patterns" in interpretation:
            simple_sections["seasonal_patterns"] = interpretation["seasonal_patterns"]
        if "trend" in interpretation:
            simple_sections["trend"] = interpretation["trend"]
        if "practical" in interpretation:
            simple_sections["practical"] = interpretation["practical"]

        render_interpretation_card(
            title=f"What This Means — {label}",
            icon="💡",
            sections=simple_sections,
            theme=theme,
        )

    # ── Monthly Climatology ───────────────────────────────────────────
    st.divider()
    st.subheader("Monthly Climatology")

    clim = fdf.groupby("month")[var].agg(["mean", "std"]).reset_index()

    fig2, ax2 = plt.subplots(figsize=(10, 3.5))
    fig2.patch.set_facecolor(theme["chart_bg"])
    ax2.set_facecolor(theme["chart_bg"])

    ax2.bar(
        MONTHS_SHORT, clim["mean"], yerr=clim["std"],
        color=color, alpha=0.75,
        error_kw={"capsize": 4, "elinewidth": 1.2},
    )
    ax2.set_ylabel(label)
    ax2.set_title("Monthly Climatological Mean ± 1σ", fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig2)
    plt.close()

    # ── Climatology interpretation ────────────────────────────────────
    clim_interp = generate_climatology_interpretation(
        monthly_means=clim["mean"].values,
        monthly_stds=clim["std"].values,
        var_label=label,
    )
    with st.expander("🧠 Climatology Interpretation", expanded=True):
        st.markdown(clim_interp)
