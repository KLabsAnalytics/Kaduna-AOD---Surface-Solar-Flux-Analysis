"""
metrics_display.py — Styled Metric Display Components
======================================================
"""
import streamlit as st


def render_metric_row(metrics_list):
    """
    Render a row of styled metric cards.

    Parameters
    ----------
    metrics_list : list of dict
        Each dict: {'label': str, 'value': str, 'delta': str (optional)}
    """
    cols = st.columns(len(metrics_list))
    for col, m in zip(cols, metrics_list):
        col.metric(
            label=m.get("label", ""),
            value=m.get("value", ""),
            delta=m.get("delta", None),
        )
