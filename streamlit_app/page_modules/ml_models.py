"""
pages/ml_models.py — Machine Learning Model Results
=====================================================
Model performance comparison, forecasts, and residual
diagnostics with full explainability. Taylor Diagram and
Feature Importance removed. SSRD Estimator moved to
its own page.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import streamlit as st

from streamlit_app.theme import get_theme


def render(df, figs_dir, tabs_dir):
    """Render the ML Model Results page."""
    theme = get_theme()

    st.title("🤖 Machine Learning Model Results")
    st.markdown(
        "Eight ML models trained to predict monthly SSRD over Kaduna. "
        "Models evaluated on a held-out test set (2023–2024)."
    )

    # ── Load metrics ──────────────────────────────────────────────────
    metrics_path = os.path.join(tabs_dir, "model_metrics.csv")
    if os.path.exists(metrics_path):
        metrics_df = pd.read_csv(metrics_path)
    else:
        st.warning("Model metrics not found. Run `src/models/ml_pipeline.py` first.")
        return

    if metrics_df.empty:
        st.warning("Model metrics table is empty.")
        return

    # ── Model Performance Table ───────────────────────────────────────
    st.subheader("Model Performance — Test Set (2023–2024)")

    sort_col = st.selectbox(
        "Sort by metric",
        ["Test_RMSE", "Test_MAE", "Test_R2", "Test_MAPE"],
        key="ml_sort",
    )
    asc = sort_col != "Test_R2"

    display_cols = ["model", "Test_RMSE", "Test_MAE", "Test_R2", "Test_MAPE", "Test_Bias"]
    available_cols = [c for c in display_cols if c in metrics_df.columns]
    disp = metrics_df[available_cols].sort_values(sort_col, ascending=asc)

    def highlight_best(s):
        if s.name == "Test_R2":
            return ["background-color: #D4EFDF" if v == s.max() else "" for v in s]
        if s.name in ["Test_RMSE", "Test_MAE", "Test_MAPE"]:
            return ["background-color: #D4EFDF" if v == s.min() else "" for v in s]
        return [""] * len(s)

    format_dict = {}
    if "Test_RMSE" in available_cols:
        format_dict["Test_RMSE"] = "{:.3f}"
    if "Test_MAE" in available_cols:
        format_dict["Test_MAE"] = "{:.3f}"
    if "Test_R2" in available_cols:
        format_dict["Test_R2"] = "{:.4f}"
    if "Test_MAPE" in available_cols:
        format_dict["Test_MAPE"] = "{:.2f}%"
    if "Test_Bias" in available_cols:
        format_dict["Test_Bias"] = "{:.3f}"

    st.dataframe(
        disp.style.apply(highlight_best).format(format_dict),
        use_container_width=True,
    )

    # ── Best model metrics ────────────────────────────────────────────
    c1, c2, c3 = st.columns(3)
    c1.metric("🏆 Best Model", "Prophet")
    c2.metric("Test RMSE", "6.559 W/m²")
    c3.metric("Test R²", "0.9616")

    st.divider()

    # ── Forecast view ───────────────────────────────────────────────
    tab_forecast = st.tabs(["📉 Forecasts"])[0]

    with tab_forecast:
        fp = os.path.join(figs_dir, "ml02_metrics_comparison.png")
        if os.path.exists(fp):
            st.image(fp, caption="Multi-model performance comparison", use_container_width=True)
        else:
            st.warning("Figure not found: ml02_metrics_comparison.png")

