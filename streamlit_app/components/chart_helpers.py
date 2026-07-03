"""
chart_helpers.py — Shared Chart Utilities with Theme Support
=============================================================
Provides theme-aware matplotlib figure creation, season name
mapping, and consistent color application.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from streamlit_app.theme import (
    C_AOD, C_SSRD, C_ARE,
    SEASON_COLORS, SEASON_LABELS, SEASON_SHORT_DESC,
)


# ── Variable display labels ───────────────────────────────────────────
VAR_LABELS = {
    "aod550": "AOD 550 nm",
    "ssrd_Wm2": "SSRD (W/m²)",
    "ssrdc_Wm2": "Clear-sky SSRD (W/m²)",
    "ARE_proxy": "ARE Proxy (W/m²)",
    "aod550_anomaly": "AOD Anomaly",
    "ssrd_anomaly": "SSRD Anomaly (W/m²)",
    "ARE_proxy_anomaly": "ARE Anomaly (W/m²)",
    "ads_temperature_K": "Temperature (K)",
    "ads_relative_humidity_pct": "Relative Humidity (%)",
    "cds_cc_925hPa": "Cloud Cover (fraction)",
    "cds_r_925hPa": "Relative Humidity 925 hPa (%)",
    "cds_u_925hPa": "Zonal Wind u (m/s)",
    "cds_v_925hPa": "Meridional Wind v (m/s)",
    "cds_q_925hPa": "Specific Humidity (kg/kg)",
    "cds_t_925hPa": "Temperature 925 hPa (K)",
    "cds_z_925hPa": "Geopotential 925 hPa (m²/s²)",
    "ads_aermr04_dust_bin1": "Dust Bin 1",
    "ads_aermr05_dust_bin2": "Dust Bin 2",
    "ads_aermr06_dust_bin3": "Dust Bin 3",
}

VAR_COLORS = {
    "aod550": C_AOD,
    "ssrd_Wm2": C_SSRD,
    "ssrdc_Wm2": "#4DAC26",
    "ARE_proxy": C_ARE,
    "aod550_anomaly": C_AOD,
    "ssrd_anomaly": C_SSRD,
    "ARE_proxy_anomaly": C_ARE,
}

MONTHS_SHORT = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
]

MONTHS_FULL = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]


def get_var_label(var_name):
    """Return human-readable label for a variable name."""
    return VAR_LABELS.get(var_name, var_name)


def get_var_color(var_name):
    """Return the colour for a variable."""
    return VAR_COLORS.get(var_name, "#555555")


def season_code_to_label(code):
    """Convert season code (e.g. 'DJF') to full label."""
    return SEASON_LABELS.get(code, code)


def season_code_to_short(code):
    """Convert season code to short description."""
    return SEASON_SHORT_DESC.get(code, code)


def create_figure(figsize=(10, 4.5), theme=None):
    """Create a theme-aware matplotlib figure."""
    fig, ax = plt.subplots(figsize=figsize)
    if theme:
        fig.patch.set_facecolor(theme["chart_bg"])
        ax.set_facecolor(theme["chart_bg"])
    return fig, ax


def shade_wet_season(ax, years):
    """Add JJA wet season shading to an axis."""
    for yr in years:
        ax.axvspan(
            pd.Timestamp(f"{yr}-06-01"),
            pd.Timestamp(f"{yr}-09-01"),
            color="#4575B4", alpha=0.07, lw=0,
        )


def format_season_labels(season_codes):
    """Convert a list of season codes to full labels for display."""
    return [SEASON_LABELS.get(s, s) for s in season_codes]
