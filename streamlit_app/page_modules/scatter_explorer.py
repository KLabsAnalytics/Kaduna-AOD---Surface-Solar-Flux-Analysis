"""
pages/scatter_explorer.py — Enhanced Interactive Scatter Explorer
=================================================================
Modern scatter plot with variable selection, coloring, regression
overlays, density overlays, and a dynamic interpretation engine.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, gaussian_kde
import streamlit as st

from streamlit_app.theme import (
    SEASON_COLORS, SEASON_LABELS, get_theme,
)
from streamlit_app.components.chart_helpers import VAR_LABELS, get_var_label
from streamlit_app.interpretation_engine import generate_scatter_interpretation
from streamlit_app.components.interpretation_cards import render_interpretation_card


def render(df, fdf):
    """Render the Scatter Explorer page."""
    theme = get_theme()

    st.title("🔍 Scatter Explorer")
    st.markdown(
        "Explore pairwise relationships between any two variables. "
        "Customize the visualization with coloring, regression overlays, "
        "and density contours. Interpretations update live."
    )

    # ── Variable and display controls ─────────────────────────────────
    num_cols = [
        c for c in fdf.select_dtypes(include="number").columns
        if c not in ["month", "year"]
    ]

    col_ctrl1, col_ctrl2 = st.columns(2)
    with col_ctrl1:
        xc = st.selectbox(
            "X-axis variable", num_cols, index=0,
            format_func=lambda x: VAR_LABELS.get(x, x),
            key="scatter_x",
        )
    with col_ctrl2:
        default_y = min(2, len(num_cols) - 1)
        yc = st.selectbox(
            "Y-axis variable", num_cols, index=default_y,
            format_func=lambda x: VAR_LABELS.get(x, x),
            key="scatter_y",
        )

    col_opt1, col_opt2, col_opt3 = st.columns(3)
    with col_opt1:
        cb = st.selectbox(
            "Colour by", ["season", "year", "month"],
            key="scatter_color",
        )
    with col_opt2:
        reg_type = st.selectbox(
            "Regression overlay",
            ["None", "Linear", "Polynomial (deg 2)", "Polynomial (deg 3)", "LOWESS"],
            key="scatter_reg",
        )
    with col_opt3:
        show_density = st.checkbox("Show density contours", value=False, key="scatter_density")

    # ── Build the scatter plot ────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 5.5))
    fig.patch.set_facecolor(theme["chart_bg"])
    ax.set_facecolor(theme["chart_bg"])

    x_data = fdf[xc].dropna()
    y_data = fdf[yc].dropna()
    common_idx = x_data.index.intersection(y_data.index)
    x_data = x_data.loc[common_idx]
    y_data = y_data.loc[common_idx]
    plot_df = fdf.loc[common_idx].copy()

    # Scatter points coloured by group
    if cb == "season":
        for key, grp in plot_df.groupby("season"):
            c = SEASON_COLORS.get(str(key), None)
            label = SEASON_LABELS.get(str(key), str(key))
            ax.scatter(
                grp[xc], grp[yc], label=label, s=60,
                alpha=0.8, edgecolors="white", lw=0.4, color=c,
            )
    else:
        for key, grp in plot_df.groupby(cb):
            ax.scatter(
                grp[xc], grp[yc], label=str(key), s=60,
                alpha=0.8, edgecolors="white", lw=0.4,
            )

    # ── Regression overlays ───────────────────────────────────────────
    x_arr = x_data.values
    y_arr = y_data.values

    if reg_type == "Linear" and len(x_arr) > 2:
        coeffs = np.polyfit(x_arr, y_arr, 1)
        x_fit = np.linspace(x_arr.min(), x_arr.max(), 100)
        y_fit = np.polyval(coeffs, x_fit)
        ax.plot(x_fit, y_fit, "k-", lw=2, alpha=0.8, label="Linear fit")

    elif reg_type == "Polynomial (deg 2)" and len(x_arr) > 3:
        coeffs = np.polyfit(x_arr, y_arr, 2)
        x_fit = np.linspace(x_arr.min(), x_arr.max(), 100)
        y_fit = np.polyval(coeffs, x_fit)
        ax.plot(x_fit, y_fit, "k-", lw=2, alpha=0.8, label="Quadratic fit")

    elif reg_type == "Polynomial (deg 3)" and len(x_arr) > 4:
        coeffs = np.polyfit(x_arr, y_arr, 3)
        x_fit = np.linspace(x_arr.min(), x_arr.max(), 100)
        y_fit = np.polyval(coeffs, x_fit)
        ax.plot(x_fit, y_fit, "k-", lw=2, alpha=0.8, label="Cubic fit")

    elif reg_type == "LOWESS" and len(x_arr) > 5:
        try:
            import statsmodels.api as sm
            lowess = sm.nonparametric.lowess(y_arr, x_arr, frac=0.4)
            ax.plot(lowess[:, 0], lowess[:, 1], "k-", lw=2.5, alpha=0.8,
                    label="LOWESS smoothing")
        except ImportError:
            st.warning("statsmodels not available for LOWESS.")

    # ── Density contours ──────────────────────────────────────────────
    if show_density and len(x_arr) > 10:
        try:
            xy = np.vstack([x_arr, y_arr])
            kde = gaussian_kde(xy)
            x_grid = np.linspace(x_arr.min(), x_arr.max(), 80)
            y_grid = np.linspace(y_arr.min(), y_arr.max(), 80)
            X_grid, Y_grid = np.meshgrid(x_grid, y_grid)
            Z = kde(np.vstack([X_grid.ravel(), Y_grid.ravel()])).reshape(X_grid.shape)
            ax.contour(X_grid, Y_grid, Z, levels=6, colors="gray", alpha=0.5, linewidths=0.8)
        except Exception:
            pass

    # ── Labels and title ──────────────────────────────────────────────
    x_label = get_var_label(xc)
    y_label = get_var_label(yc)

    if len(x_arr) > 2 and len(y_arr) > 2:
        r, p = pearsonr(x_arr, y_arr)
        title = f"{x_label} vs {y_label} | r = {r:.3f}, p = {p:.3f}"
    else:
        r, p = 0, 1
        title = f"{x_label} vs {y_label}"

    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(title, fontweight="bold")
    ax.legend(fontsize=8, ncol=2, framealpha=0.9)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # ── Summary metrics ───────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Pearson r", f"{r:+.4f}")
    c2.metric("p-value", f"{p:.4f}")
    c3.metric("N points", f"{len(x_arr)}")
    r_squared = r ** 2
    c4.metric("R²", f"{r_squared:.4f}")

    # ── Dynamic Interpretation ────────────────────────────────────────
    st.divider()
    interpretation = generate_scatter_interpretation(
        x=x_arr, y=y_arr,
        x_label=x_label, y_label=y_label,
        color_by=cb,
    )

    render_interpretation_card(
        title=f"Scatter Analysis — {x_label} vs {y_label}",
        icon="🧠",
        sections=interpretation,
        theme=theme,
    )
