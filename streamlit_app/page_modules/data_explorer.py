"""
pages/data_explorer.py — Data Explorer
========================================
Browse the filtered dataset, select columns, and download CSV.
Scatter Explorer has been moved to its own page.
"""
import streamlit as st

from streamlit_app.theme import get_theme


def render(df, fdf):
    """Render the Data Explorer page."""
    theme = get_theme()

    st.title("📁 Data Explorer")
    st.markdown(
        "Browse and download the filtered dataset. "
        "Use the sidebar filters to narrow the data range, "
        "then select columns to display."
    )

    # ── Column selector ───────────────────────────────────────────────
    default_cols = [
        "date", "aod550", "ssrd_Wm2", "ARE_proxy",
        "aod550_anomaly", "ssrd_anomaly",
        "ads_temperature_K", "cds_cc_925hPa",
    ]
    # Filter to columns that actually exist
    default_cols = [c for c in default_cols if c in df.columns]

    cols_sel = st.multiselect(
        "Columns to display",
        df.columns.tolist(),
        default=default_cols,
        key="data_cols",
    )

    if cols_sel:
        display_cols = [c for c in cols_sel if c in fdf.columns]
        st.dataframe(fdf[display_cols], use_container_width=True, height=400)
    else:
        st.info("Select at least one column to display.")

    # ── Dataset summary ───────────────────────────────────────────────
    st.divider()
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Rows", f"{len(df)}")
    c2.metric("Filtered Rows", f"{len(fdf)}")
    c3.metric("Columns", f"{len(df.columns)}")

    # ── Descriptive statistics ────────────────────────────────────────
    with st.expander("📊 Descriptive Statistics (Filtered Data)", expanded=False):
        numeric_cols = fdf.select_dtypes(include="number").columns.tolist()
        if numeric_cols:
            st.dataframe(
                fdf[numeric_cols].describe().round(4),
                use_container_width=True,
            )
        else:
            st.info("No numeric columns in the filtered data.")

    # ── Download ──────────────────────────────────────────────────────
    st.divider()
    st.download_button(
        "⬇️ Download filtered dataset (CSV)",
        fdf.to_csv(index=False),
        "kaduna_filtered.csv",
        "text/csv",
        use_container_width=True,
    )
