"""
theme.py — Theme System for the Kaduna AOD & Solar Flux Dashboard
================================================================
Provides light/dark mode toggle with consistent styling across
charts, tables, metrics, containers, and navigation.
"""
import streamlit as st
import matplotlib.pyplot as plt


# ── Theme colour palettes ──────────────────────────────────────────────
LIGHT_THEME = {
    "name": "light",
    "bg": "#FFFFFF",
    "bg_secondary": "#F0F4FA",
    "surface": "#FFFFFF",
    "card_bg": "#F7F9FC",
    "card_border": "#E2E8F0",
    "text": "#1F3864",
    "text_secondary": "#4A5568",
    "text_muted": "#718096",
    "accent": "#2E75B6",
    "accent_light": "#E8F0FE",
    "success": "#0D9488",
    "success_bg": "#ECFDF5",
    "warning": "#D97706",
    "warning_bg": "#FFFBEB",
    "info": "#2563EB",
    "info_bg": "#EFF6FF",
    "error": "#DC2626",
    "error_bg": "#FEF2F2",
    "divider": "#E2E8F0",
    # Chart
    "chart_bg": "#FFFFFF",
    "chart_text": "#1F3864",
    "chart_grid": "#E2E8F0",
    "chart_grid_alpha": 0.5,
    "chart_spine": "#CBD5E1",
}

DARK_THEME = {
    "name": "dark",
    "bg": "#0A1626",
    "bg_secondary": "#12223A",
    "surface": "#142A40",
    "card_bg": "#172F4F",
    "card_border": "#2A3F5E",
    "text": "#E2E8F0",
    "text_secondary": "#A8B5CC",
    "text_muted": "#94A3B8",
    "accent": "#79A7F5",
    "accent_light": "#223655",
    "success": "#2DD4BF",
    "success_bg": "#0F2730",
    "warning": "#FBBF24",
    "warning_bg": "#3E3416",
    "info": "#60A5FA",
    "info_bg": "#11243D",
    "error": "#F87171",
    "error_bg": "#4B1616",
    "divider": "#334155",
    "chart_bg": "#0A1626",
    "chart_text": "#E2E8F0",
    "chart_grid": "#334155",
    "chart_grid_alpha": 0.45,
    "chart_spine": "#475569",
}

# ── Variable colour constants (colorblind-friendly) ────────────────────
C_AOD = "#E05A2B"
C_SSRD = "#2166AC"
C_ARE = "#762A83"

SEASON_COLORS = {
    "DJF": "#91BFDB",
    "MAM": "#FC8D59",
    "JJA": "#1A9850",
    "SON": "#D9BF0D",
}

SEASON_LABELS = {
    "DJF": "December–January–February",
    "MAM": "March–April–May",
    "JJA": "June–July–August",
    "SON": "September–October–November",
}

SEASON_SHORT_DESC = {
    "DJF": "Dry / Harmattan",
    "MAM": "Pre-wet season transition",
    "JJA": "West African wet season",
    "SON": "Wet season retreat",
}


def get_theme() -> dict:
    """Return the active theme dictionary based on session state."""
    if "theme_mode" not in st.session_state:
        st.session_state.theme_mode = "light"
    return DARK_THEME if st.session_state.theme_mode == "dark" else LIGHT_THEME


def render_theme_toggle():
    """Render theme toggle button in sidebar."""
    current = st.session_state.get("theme_mode", "light")
    label = "🌙 Dark Mode" if current == "light" else "☀️ Light Mode"
    if st.sidebar.button(label, key="theme_toggle", use_container_width=True):
        st.session_state.theme_mode = "dark" if current == "light" else "light"
        st.rerun()


def apply_matplotlib_theme(theme: dict):
    """Set matplotlib rcParams to match the active Streamlit theme."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "figure.facecolor": theme["chart_bg"],
        "axes.facecolor": theme["chart_bg"],
        "axes.edgecolor": theme["chart_spine"],
        "axes.labelcolor": theme["chart_text"],
        "axes.grid": True,
        "grid.alpha": theme["chart_grid_alpha"],
        "grid.color": theme["chart_grid"],
        "grid.linestyle": "--",
        "xtick.color": theme["chart_text"],
        "ytick.color": theme["chart_text"],
        "text.color": theme["chart_text"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelsize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "legend.facecolor": theme["card_bg"],
        "legend.edgecolor": theme["card_border"],
        "figure.dpi": 150,
        "figure.autolayout": True,
        "figure.constrained_layout.use": True,
        "savefig.facecolor": theme["chart_bg"],
    })


def inject_custom_css(theme: dict):
    """Inject custom CSS to style Streamlit components for the active theme."""
    st.markdown(f"""
    <style>
    /* ── Global overrides ──────────────────────────────────── */
    .stApp {{
        background-color: {theme["bg"]};
    }}
    section[data-testid="stSidebar"] {{
        background-color: {theme["bg_secondary"]};
    }}
    section[data-testid="stSidebar"] .stMarkdown p,
    section[data-testid="stSidebar"] .stMarkdown span {{
        color: {theme["text"]};
    }}

    /* ── Metric cards ──────────────────────────────────────── */
    [data-testid="stMetric"] {{
        background: {theme["card_bg"]};
        border: 1px solid {theme["card_border"]};
        border-radius: 12px;
        padding: 16px 20px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.06);
    }}
    [data-testid="stMetricLabel"] {{
        color: {theme["text_secondary"]} !important;
        font-size: 0.82rem !important;
        font-weight: 500 !important;
        letter-spacing: 0.02em;
    }}
    [data-testid="stMetricValue"] {{
        color: {theme["text"]} !important;
        font-weight: 700 !important;
    }}

    /* ── Expanders ─────────────────────────────────────────── */
    .streamlit-expanderHeader {{
        background: {theme["card_bg"]};
        border-radius: 10px;
        font-weight: 600;
        color: {theme["text"]};
    }}

    /* ── Tabs ──────────────────────────────────────────────── */
    .stTabs [data-baseweb="tab-list"] {{
        gap: 8px;
    }}
    .stTabs [data-baseweb="tab"] {{
        border-radius: 8px 8px 0 0;
        padding: 8px 20px;
        font-weight: 500;
        color: {theme["text_secondary"]};
    }}
    .stTabs [aria-selected="true"] {{
        background: {theme["accent_light"]};
        color: {theme["accent"]} !important;
        border-bottom: 2px solid {theme["accent"]};
    }}

    /* ── Interpretation cards ──────────────────────────────── */
    .interp-card {{
        background: {theme["card_bg"]};
        border: 1px solid {theme["card_border"]};
        border-left: 4px solid {theme["accent"]};
        border-radius: 10px;
        padding: 20px 24px;
        margin: 12px 0;
        color: {theme["text"]};
    }}
    .interp-card h4 {{
        margin: 0 0 10px 0;
        color: {theme["accent"]};
        font-size: 1rem;
        font-weight: 600;
    }}
    .interp-card p {{
        color: {theme["text_secondary"]};
        font-size: 0.92rem;
        line-height: 1.6;
        margin: 6px 0;
    }}
    .interp-card .highlight {{
        color: {theme["text"]};
        font-weight: 600;
    }}

    /* ── Section headers ──────────────────────────────────── */
    .section-header {{
        display: flex;
        align-items: center;
        gap: 10px;
        margin: 24px 0 12px 0;
        padding-bottom: 8px;
        border-bottom: 2px solid {theme["divider"]};
    }}
    .section-header h3 {{
        margin: 0;
        color: {theme["text"]};
        font-weight: 600;
    }}

    /* ── Method cards ─────────────────────────────────────── */
    .method-card {{
        background: {theme["info_bg"]};
        border: 1px solid {theme["card_border"]};
        border-radius: 10px;
        padding: 16px 20px;
        margin: 8px 0;
    }}
    .method-card h5 {{
        color: {theme["info"]};
        margin: 0 0 8px 0;
        font-weight: 600;
    }}
    .method-card p {{
        color: {theme["text_secondary"]};
        font-size: 0.88rem;
        margin: 4px 0;
        line-height: 1.55;
    }}

    /* ── Success / warning / info boxes ────────────────────── */
    .result-success {{
        background: {theme["success_bg"]};
        border-left: 4px solid {theme["success"]};
        border-radius: 8px;
        padding: 14px 18px;
        margin: 8px 0;
    }}
    .result-warning {{
        background: {theme["warning_bg"]};
        border-left: 4px solid {theme["warning"]};
        border-radius: 8px;
        padding: 14px 18px;
        margin: 8px 0;
    }}
    .result-info {{
        background: {theme["info_bg"]};
        border-left: 4px solid {theme["info"]};
        border-radius: 8px;
        padding: 14px 18px;
        margin: 8px 0;
    }}

    /* ── Dividers ──────────────────────────────────────────── */
    hr {{
        border-color: {theme["divider"]} !important;
    }}

    /* ── Hide Streamlit branding ──────────────────────────── */
    #MainMenu {{visibility: hidden;}}
    footer {{visibility: hidden;}}

    /* ── Smooth transitions ───────────────────────────────── */
    .stApp, [data-testid="stMetric"], .interp-card, .method-card {{
        transition: background-color 0.3s ease, color 0.3s ease, border-color 0.3s ease;
    }}
    </style>
    """, unsafe_allow_html=True)
