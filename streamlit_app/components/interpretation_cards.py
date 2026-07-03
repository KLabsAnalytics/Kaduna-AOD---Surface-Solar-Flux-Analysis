"""
interpretation_cards.py — Reusable Interpretation Card Components
=================================================================
Styled UI components for displaying dynamic interpretations,
statistical method explanations, and residual diagnostics.
"""
import streamlit as st


def render_interpretation_card(title, icon, sections, theme=None):
    """
    Render a styled interpretation card with multiple sections.

    Parameters
    ----------
    title : str
        Card title.
    icon : str
        Emoji icon.
    sections : dict
        Mapping of section_key -> section_text (markdown).
    theme : dict, optional
        Active theme dictionary.
    """
    section_icons = {
        "trend": "📈",
        "relationship": "🔗",
        "variability": "📊",
        "scientific_context": "🔬",
        "seasonal_patterns": "🌦️",
        "anomalies": "⚡",
        "practical": "💡",
        "correlation": "🔗",
        "nonlinearity": "〰️",
        "heteroscedasticity": "📐",
        "prediction": "🔮",
        "confidence": "🎯",
        "seasonal_context": "🗓️",
        "physical": "⚛️",
    }

    section_titles = {
        "trend": "Trend Analysis",
        "relationship": "Relationship Analysis",
        "variability": "Variability Analysis",
        "scientific_context": "Scientific Context",
        "seasonal_patterns": "Seasonal Patterns",
        "anomalies": "Anomaly Detection",
        "practical": "Practical Implications",
        "correlation": "Correlation",
        "nonlinearity": "Nonlinearity Check",
        "heteroscedasticity": "Variance Stability",
        "prediction": "Prediction Summary",
        "confidence": "Confidence Assessment",
        "seasonal_context": "Seasonal Context",
        "physical": "Physical Interpretation",
    }

    with st.expander(f"{icon} {title}", expanded=True):
        for key, text in sections.items():
            sec_icon = section_icons.get(key, "📌")
            sec_title = section_titles.get(key, key.replace("_", " ").title())
            st.markdown(f"**{sec_icon} {sec_title}**")
            st.markdown(text)
            st.markdown("")  # spacing


def render_method_card(method_name, sections):
    """
    Render a statistical method explanation card.

    Parameters
    ----------
    method_name : str
        Name of the statistical method.
    sections : dict
        Keys: 'what', 'why', 'result', 'confidence', 'implications'.
    """
    labels = {
        "what": ("📖", "What This Method Does"),
        "why": ("❓", "Why It Matters"),
        "result": ("📊", "Current Result"),
        "confidence": ("🎯", "Confidence Level"),
        "implications": ("💡", "Scientific & Practical Implications"),
        "practical_significance": ("⚖️", "Practical Significance"),
    }

    with st.expander(f"🔍 Understanding: {method_name}", expanded=False):
        for key, text in sections.items():
            if key in labels:
                icon, title = labels[key]
                st.markdown(f"**{icon} {title}**")
            else:
                st.markdown(f"**{key.replace('_', ' ').title()}**")
            st.markdown(text)
            st.markdown("")


def render_residual_card(chart_name, details):
    """
    Render a residual diagnostics explanation card.

    Parameters
    ----------
    chart_name : str
        Name of the diagnostic chart.
    details : dict
        Keys: 'what', 'why', 'good_result', 'current'.
    """
    with st.expander(f"📋 {chart_name}", expanded=False):
        cols = st.columns([1, 1])
        with cols[0]:
            st.markdown("**📖 What is this chart?**")
            st.markdown(details.get("what", ""))
            st.markdown("")
            st.markdown("**❓ Why is it important?**")
            st.markdown(details.get("why", ""))
        with cols[1]:
            st.markdown("**✅ What does a good result look like?**")
            st.markdown(details.get("good_result", ""))
            st.markdown("")
            st.markdown("**📊 What does the current result indicate?**")
            st.markdown(details.get("current", ""))


def render_stl_card(interpretation_text):
    """Render an STL decomposition interpretation card."""
    st.markdown(
        f'<div class="interp-card"><h4>🔬 STL Decomposition Interpretation</h4>'
        f'<p>{interpretation_text}</p></div>',
        unsafe_allow_html=True,
    )


def render_assessment_badge(text, badge_type="info"):
    """
    Render a colored assessment badge.

    Parameters
    ----------
    text : str
        Assessment text.
    badge_type : str
        One of 'success', 'warning', 'info', 'error'.
    """
    css_class = f"result-{badge_type}"
    st.markdown(f'<div class="{css_class}">{text}</div>', unsafe_allow_html=True)
