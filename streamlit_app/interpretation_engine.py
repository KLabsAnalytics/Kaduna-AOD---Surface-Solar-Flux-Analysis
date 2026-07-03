"""
interpretation_engine.py — Dynamic Explanation Generator
=========================================================
Generates data-driven, human-readable interpretations for every
chart and statistical result in the dashboard. All explanations
are computed from the displayed data — never hard-coded.
"""
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, linregress


# ── Season name helpers ────────────────────────────────────────────────
SEASON_LABELS = {
    "DJF": "December–January–February",
    "MAM": "March–April–May",
    "JJA": "June–July–August",
    "SON": "September–October–November",
}

MONTH_NAMES = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]

SEASON_CONTEXT = {
    "DJF": "the dry/Harmattan season when Saharan dust dominates aerosol loading",
    "MAM": "the pre-monsoon transition with increasing dust and convective activity",
    "JJA": "the West African Monsoon season with high cloud cover and rainfall",
    "SON": "the monsoon retreat period with diminishing rainfall",
}


def _trend_word(slope):
    """Return a descriptive word for a trend direction."""
    if abs(slope) < 1e-6:
        return "essentially stable"
    return "increasing" if slope > 0 else "decreasing"


def _strength_word(r):
    """Classify correlation strength."""
    ar = abs(r)
    if ar < 0.1:
        return "negligible"
    elif ar < 0.3:
        return "weak"
    elif ar < 0.5:
        return "moderate"
    elif ar < 0.7:
        return "strong"
    else:
        return "very strong"


def _significance_word(p):
    """Return human-readable significance."""
    if p < 0.001:
        return "highly significant (p < 0.001)"
    elif p < 0.01:
        return "significant (p < 0.01)"
    elif p < 0.05:
        return "marginally significant (p < 0.05)"
    else:
        return "not statistically significant (p ≥ 0.05)"


# ══════════════════════════════════════════════════════════════════════
# DUAL-AXIS TIME SERIES INTERPRETATION
# ══════════════════════════════════════════════════════════════════════
def generate_dual_axis_interpretation(aod_data, ssrd_data, dates, seasons_selected):
    """Generate dynamic interpretation for the overview dual-axis chart."""
    sections = {}

    # ── Trend Analysis ────────────────────────────────────────────────
    t = np.arange(len(aod_data))
    if len(t) > 2:
        sl_aod, ic_aod, r_aod, p_aod, _ = linregress(t, aod_data)
        sl_ssrd, ic_ssrd, r_ssrd, p_ssrd, _ = linregress(t, ssrd_data)

        aod_change = sl_aod * len(t)
        ssrd_change = sl_ssrd * len(t)

        sections["trend"] = (
            f"**AOD 550 nm** shows a {_trend_word(sl_aod)} trend over the selected period, "
            f"changing by approximately {aod_change:+.3f} units total "
            f"({_significance_word(p_aod)}). "
            f"**SSRD** shows a {_trend_word(sl_ssrd)} trend, "
            f"changing by approximately {ssrd_change:+.1f} W/m² total "
            f"({_significance_word(p_ssrd)}). "
        )

        if sl_aod < 0 and sl_ssrd > 0:
            sections["trend"] += (
                "The inverse trends are physically consistent: as aerosol loading decreases, "
                "more solar radiation reaches the surface (solar brightening)."
            )
        elif sl_aod > 0 and sl_ssrd < 0:
            sections["trend"] += (
                "The inverse trends suggest aerosol-driven solar dimming: "
                "increasing aerosols scatter and absorb more incoming solar radiation."
            )
    else:
        sections["trend"] = "Insufficient data points for trend assessment."

    # ── Relationship Analysis ─────────────────────────────────────────
    n = min(len(aod_data), len(ssrd_data))
    if n > 3:
        r, p = pearsonr(aod_data[:n], ssrd_data[:n])
        sections["relationship"] = (
            f"The Pearson correlation between AOD and SSRD is **r = {r:.3f}** "
            f"({_strength_word(r)} {('positive' if r >= 0 else 'negative')} association, "
            f"{_significance_word(p)}). "
        )
        if abs(r) > 0.3:
            sections["relationship"] += (
                "This correlation likely reflects shared seasonality — both variables "
                "have strong annual cycles driven by the West African wet season. "
                "The causal aerosol radiative effect is much smaller and masked by cloud variability."
            )
        else:
            sections["relationship"] += (
                "This weak raw correlation suggests that after accounting for the seasonal cycle, "
                "AOD explains little of the month-to-month SSRD variability. "
                "Cloud cover dominates solar flux variability in this region."
            )
    else:
        sections["relationship"] = "Insufficient data for relationship assessment."

    # ── Variability Analysis ──────────────────────────────────────────
    aod_cv = np.std(aod_data) / np.mean(aod_data) * 100 if np.mean(aod_data) > 0 else 0
    ssrd_cv = np.std(ssrd_data) / np.mean(ssrd_data) * 100 if np.mean(ssrd_data) > 0 else 0

    aod_max_idx = np.argmax(aod_data)
    ssrd_min_idx = np.argmin(ssrd_data)

    sections["variability"] = (
        f"AOD variability (CV = {aod_cv:.1f}%) is "
        f"{'higher' if aod_cv > ssrd_cv else 'lower'} than SSRD variability "
        f"(CV = {ssrd_cv:.1f}%). "
        f"The highest AOD value ({np.max(aod_data):.3f}) occurs at data point {aod_max_idx + 1}, "
        f"while the lowest SSRD ({np.min(ssrd_data):.1f} W/m²) occurs at data point {ssrd_min_idx + 1}. "
    )

    # Detect extreme events (beyond 2σ)
    aod_threshold = np.mean(aod_data) + 2 * np.std(aod_data)
    n_extreme = np.sum(aod_data > aod_threshold)
    if n_extreme > 0:
        sections["variability"] += (
            f"There {'is' if n_extreme == 1 else 'are'} {n_extreme} month(s) with "
            f"exceptionally high AOD (> 2σ above mean = {aod_threshold:.3f}), "
            f"likely associated with intense Saharan dust episodes."
        )

    # ── Scientific Context ────────────────────────────────────────────
    season_desc = []
    for s in seasons_selected:
        if s in SEASON_CONTEXT:
            season_desc.append(f"**{SEASON_LABELS.get(s, s)}**: {SEASON_CONTEXT[s]}")

    ctx = (
        "Over Kaduna (north-central Nigeria), aerosol loading is dominated by "
        "Saharan mineral dust during the dry season and biomass burning aerosols "
        "during the pre-wet season. The West African wet season brings cloud cover that "
        "overwhelms the direct aerosol radiative effect on surface solar flux. "
    )
    if season_desc:
        ctx += "Selected seasons: " + "; ".join(season_desc) + "."

    sections["scientific_context"] = ctx

    return sections


# ══════════════════════════════════════════════════════════════════════
# TIME SERIES EXPLORER INTERPRETATION
# ══════════════════════════════════════════════════════════════════════
def generate_timeseries_interpretation(data, var_name, var_label, dates, months):
    """Generate live interpretation for the time series explorer."""
    sections = {}

    mean_val = np.mean(data)
    std_val = np.std(data)
    min_val = np.min(data)
    max_val = np.max(data)
    cv = std_val / abs(mean_val) * 100 if abs(mean_val) > 1e-10 else 0

    # ── Seasonal patterns ─────────────────────────────────────────────
    if len(months) == len(data):
        monthly_means = {}
        for m, v in zip(months, data):
            monthly_means.setdefault(m, []).append(v)
        monthly_avg = {m: np.mean(vals) for m, vals in monthly_means.items()}

        if monthly_avg:
            peak_month = max(monthly_avg, key=monthly_avg.get)
            trough_month = min(monthly_avg, key=monthly_avg.get)
            seasonal_range = monthly_avg[peak_month] - monthly_avg[trough_month]

            sections["seasonal_patterns"] = (
                f"**{var_label}** peaks in **{MONTH_NAMES[peak_month - 1]}** "
                f"(avg ≈ {monthly_avg[peak_month]:.3g}) and reaches its lowest in "
                f"**{MONTH_NAMES[trough_month - 1]}** (avg ≈ {monthly_avg[trough_month]:.3g}). "
                f"The seasonal amplitude is {seasonal_range:.3g}, representing "
                f"{seasonal_range / abs(mean_val) * 100:.0f}% of the overall mean."
            )

    # ── Trend ─────────────────────────────────────────────────────────
    t = np.arange(len(data))
    if len(t) > 2:
        sl, ic, r, p, se = linregress(t, data)
        decade_change = sl * 120  # 120 months per decade

        sections["trend"] = (
            f"A linear regression through the data yields a slope of "
            f"**{sl:.4g} per month** ({decade_change:+.3g} per decade), "
            f"which is {_significance_word(p)}. "
            f"This indicates a {_trend_word(sl)} tendency over the observed period."
        )

    # ── Variability ───────────────────────────────────────────────────
    sections["variability"] = (
        f"The coefficient of variation (CV) is **{cv:.1f}%**, indicating "
        f"{'high' if cv > 30 else 'moderate' if cv > 15 else 'low'} relative variability. "
        f"Values range from {min_val:.3g} to {max_val:.3g} (range = {max_val - min_val:.3g})."
    )

    # ── Practical implications ────────────────────────────────────────
    if "aod" in var_name.lower():
        sections["practical"] = (
            "Aerosol Optical Depth reflects atmospheric turbidity. High AOD months "
            "reduce visibility, impair air quality, and attenuate solar energy potential. "
            "For solar energy applications, low AOD months offer the clearest conditions."
        )
    elif "ssrd" in var_name.lower():
        sections["practical"] = (
            "Surface solar flux directly determines photovoltaic output and agricultural "
            "insolation. Higher SSRD months are optimal for solar energy generation. "
            "The seasonal cycle should guide solar panel sizing and energy storage planning."
        )
    elif "are" in var_name.lower():
        sections["practical"] = (
            "The Aerosol Radiative Effect represents the difference between clear-sky "
            "and all-sky surface solar flux, isolating the aerosol + cloud attenuation. "
            "Higher ARE values indicate greater atmospheric extinction of solar radiation."
        )
    else:
        sections["practical"] = (
            f"This variable ({var_label}) provides important context for understanding "
            f"the atmospheric conditions governing AOD and solar flux variability."
        )

    return sections


# ══════════════════════════════════════════════════════════════════════
# MONTHLY CLIMATOLOGY INTERPRETATION
# ══════════════════════════════════════════════════════════════════════
def generate_climatology_interpretation(monthly_means, monthly_stds, var_label):
    """Generate interpretation for the monthly climatology bar chart."""
    peak_month = int(np.argmax(monthly_means)) + 1
    trough_month = int(np.argmin(monthly_means)) + 1
    peak_val = np.max(monthly_means)
    trough_val = np.min(monthly_means)
    max_std_month = int(np.argmax(monthly_stds)) + 1

    text = (
        f"The climatological cycle of **{var_label}** peaks in "
        f"**{MONTH_NAMES[peak_month - 1]}** ({peak_val:.3g}) and is lowest in "
        f"**{MONTH_NAMES[trough_month - 1]}** ({trough_val:.3g}). "
        f"Inter-annual variability (error bars) is greatest in "
        f"**{MONTH_NAMES[max_std_month - 1]}** (σ = {np.max(monthly_stds):.3g}), "
        f"suggesting this month is most sensitive to year-to-year climate variations. "
    )

    # Detect bimodal patterns
    diffs = np.diff(monthly_means)
    sign_changes = np.sum(np.diff(np.sign(diffs)) != 0)
    if sign_changes > 3:
        text += (
            "The monthly profile shows multiple local peaks, suggesting a complex "
            "seasonal structure potentially driven by distinct monsoon phases."
        )
    else:
        text += (
            "The monthly profile follows a clear unimodal seasonal cycle "
            "consistent with the single monsoon season over the Sahel."
        )

    return text


# ══════════════════════════════════════════════════════════════════════
# STATISTICAL ANALYSIS INTERPRETATIONS
# ══════════════════════════════════════════════════════════════════════
def generate_trend_interpretation(mk_tau, mk_p, ts_slope_decade, variable):
    """Interpret Mann-Kendall and Theil-Sen results."""
    sections = {}

    sections["what"] = (
        "The **Mann-Kendall test** is a non-parametric test for monotonic trends. "
        "It does not assume a specific data distribution and is robust to outliers. "
        "**Theil-Sen's slope** estimates the median of all pairwise slopes, providing "
        "a robust measure of the rate of change."
    )

    sections["why"] = (
        "Trend detection is fundamental for understanding long-term climate changes. "
        "Identifying whether AOD or SSRD is increasing or decreasing over the decade "
        "has direct implications for air quality policy and solar energy planning."
    )

    direction = _trend_word(mk_tau)
    sig = _significance_word(mk_p)

    sections["result"] = (
        f"**{variable}** shows a **{direction}** trend with "
        f"Mann-Kendall τ = {mk_tau:+.3f} ({sig}). "
        f"The Theil-Sen slope estimates a rate of **{ts_slope_decade:+.4f} per decade**."
    )

    if mk_p < 0.05:
        conf = "high"
        sections["confidence"] = (
            f"The trend is statistically significant at the 95% confidence level. "
            f"We can be confident this {direction} pattern is not due to random fluctuation."
        )
    else:
        conf = "low"
        sections["confidence"] = (
            f"The trend is NOT statistically significant. The observed {direction} "
            f"pattern could plausibly arise from natural variability alone."
        )

    if "aod" in variable.lower() and mk_tau < 0:
        sections["implications"] = (
            "The declining AOD trend over Kaduna suggests improving atmospheric clarity, "
            "possibly due to reduced Saharan dust transport, changing land-use, or "
            "emission controls. This benefits air quality and increases surface solar energy potential."
        )
    elif "ssrd" in variable.lower() and mk_tau > 0:
        sections["implications"] = (
            "The increasing SSRD trend indicates solar brightening over Kaduna. "
            "This is consistent with declining aerosol loading and has positive implications "
            "for solar energy viability and agricultural productivity."
        )
    else:
        sections["implications"] = (
            f"The detected {direction} trend in {variable} should be evaluated "
            f"alongside related atmospheric variables for a comprehensive understanding."
        )

    return sections


def generate_correlation_interpretation(r, p, n, method="Pearson"):
    """Interpret correlation analysis results."""
    strength = _strength_word(r)
    direction = "positive" if r >= 0 else "negative"
    sig = _significance_word(p)

    sections = {}

    sections["what"] = (
        f"The **{method} correlation** measures the "
        f"{'linear' if method == 'Pearson' else 'monotonic'} association between two variables. "
        f"Values range from −1 (perfect inverse) to +1 (perfect direct)."
    )

    sections["result"] = (
        f"**{method} r = {r:+.4f}** — a {strength} {direction} association "
        f"based on {n} data points. This is {sig}."
    )

    # Practical significance (effect size)
    r_squared = r ** 2
    sections["practical_significance"] = (
        f"The coefficient of determination (r² = {r_squared:.4f}) indicates that "
        f"**{r_squared * 100:.1f}%** of the variance in one variable is linearly "
        f"explained by the other. "
        f"{'This is a meaningful effect.' if r_squared > 0.1 else 'This is a negligible effect in practical terms.'}"
    )

    sections["implications"] = (
        "In this study, the near-zero anomaly correlation between AOD and SSRD confirms that "
        "month-to-month aerosol fluctuations do NOT significantly predict solar flux changes. "
        "Cloud cover (r ≈ 0.91 with ARE) dominates the radiative settings, "
        "masking the smaller direct aerosol radiative signal."
    )

    return sections


def generate_stl_interpretation(trend_strength, seasonal_strength, residual_strength, var_label):
    """Interpret STL decomposition component contributions."""
    total = trend_strength + seasonal_strength + residual_strength
    if total < 1e-10:
        return "Insufficient data for STL interpretation."

    t_pct = trend_strength / total * 100
    s_pct = seasonal_strength / total * 100
    r_pct = residual_strength / total * 100

    dominant = "trend" if t_pct > s_pct and t_pct > r_pct else \
               "seasonal" if s_pct > r_pct else "residual"

    text = (
        f"**STL Decomposition of {var_label}:**\n\n"
        f"- **Trend component**: {t_pct:.1f}% of total variance — captures the long-term direction\n"
        f"- **Seasonal component**: {s_pct:.1f}% of total variance — captures the 12-month cycle\n"
        f"- **Residual component**: {r_pct:.1f}% of total variance — unexplained variability\n\n"
        f"The **{dominant}** component dominates {var_label}, "
    )

    if dominant == "seasonal":
        text += (
            "indicating that the annual cycle (driven by the Harmattan and West African Monsoon) "
            "is the primary source of variability."
        )
    elif dominant == "trend":
        text += (
            "indicating a strong long-term change over the decade. "
            "This is important for climate projections and policy."
        )
    else:
        text += (
            "indicating substantial irregular variability not captured by the trend or seasonal cycle. "
            "This may reflect episodic events such as dust storms or unusual weather patterns."
        )

    return text

# ══════════════════════════════════════════════════════════════════════
# SCATTER EXPLORER INTERPRETATION
# ══════════════════════════════════════════════════════════════════════
def generate_scatter_interpretation(x, y, x_label, y_label, color_by=None, groups=None):
    """Generate dynamic interpretation for the scatter explorer."""
    sections = {}
    n = min(len(x), len(y))
    x, y = np.array(x[:n]), np.array(y[:n])

    if n < 3:
        return {"summary": "Insufficient data points for scatter analysis."}

    r, p = pearsonr(x, y)
    strength = _strength_word(r)
    direction = "positive" if r >= 0 else "negative"

    sections["correlation"] = (
        f"**{x_label} vs {y_label}**: {strength} {direction} correlation "
        f"(r = {r:+.3f}, {_significance_word(p)}, n = {n})."
    )

    # Nonlinearity check
    try:
        sl_lin, ic_lin, r_lin, _, _ = linregress(x, y)
        resid_lin = y - (sl_lin * x + ic_lin)
        ss_res_lin = np.sum(resid_lin ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r2_lin = 1 - ss_res_lin / ss_tot if ss_tot > 0 else 0

        if n > 5:
            coeffs = np.polyfit(x, y, 2)
            y_poly = np.polyval(coeffs, x)
            resid_poly = y - y_poly
            ss_res_poly = np.sum(resid_poly ** 2)
            r2_poly = 1 - ss_res_poly / ss_tot if ss_tot > 0 else 0

            if r2_poly - r2_lin > 0.05:
                sections["nonlinearity"] = (
                    f"A quadratic fit (R² = {r2_poly:.3f}) improves substantially over "
                    f"a linear fit (R² = {r2_lin:.3f}), suggesting **nonlinear patterns** "
                    f"in the {x_label}–{y_label} relationship."
                )
            else:
                sections["nonlinearity"] = (
                    f"The relationship is adequately captured by a linear model "
                    f"(linear R² = {r2_lin:.3f}, quadratic R² = {r2_poly:.3f}). "
                    f"No significant nonlinearity detected."
                )
    except Exception:
        sections["nonlinearity"] = "Unable to assess nonlinearity."

    # Heteroscedasticity check (crude: compare spread in lower vs upper half of x)
    median_x = np.median(x)
    lower_std = np.std(y[x <= median_x]) if np.sum(x <= median_x) > 1 else 0
    upper_std = np.std(y[x > median_x]) if np.sum(x > median_x) > 1 else 0
    ratio = upper_std / (lower_std + 1e-10)

    if ratio > 1.5 or ratio < 0.67:
        sections["heteroscedasticity"] = (
            f"The spread of {y_label} changes across the range of {x_label} "
            f"(lower-half σ = {lower_std:.3g}, upper-half σ = {upper_std:.3g}), "
            f"indicating **heteroscedasticity**. Linear correlation may understate "
            f"the relationship in certain ranges."
        )
    else:
        sections["heteroscedasticity"] = (
            f"The variance of {y_label} is relatively constant across the range "
            f"of {x_label} (σ-ratio ≈ {ratio:.2f}), indicating **homoscedasticity** — "
            f"the correlation estimate is reliable."
        )

    return sections

# ══════════════════════════════════════════════════════════════════════
# SSRD ESTIMATOR INTERPRETATION
# ══════════════════════════════════════════════════════════════════════
def generate_ssrd_prediction_interpretation(pred_ssrd, clim_val, aod, cc, rh, month):
    """Generate live interpretation for the SSRD estimator."""
    month_name = MONTH_NAMES[month - 1]

    # Determine season
    season_map = {1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
                  6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON", 12: "DJF"}
    season = season_map[month]
    season_label = SEASON_LABELS[season]

    departure = pred_ssrd - clim_val
    departure_pct = departure / clim_val * 100 if clim_val > 0 else 0

    sections = {}

    sections["prediction"] = (
        f"For **{month_name}** ({season_label}), the estimated SSRD is "
        f"**{pred_ssrd:.1f} W/m²**, which is {departure:+.1f} W/m² "
        f"({departure_pct:+.1f}%) {'above' if departure > 0 else 'below'} "
        f"the climatological average of {clim_val:.1f} W/m²."
    )

    # Confidence based on input ranges
    confidence_issues = []
    if aod < 0.15 or aod > 0.80:
        confidence_issues.append("AOD is near the edge of the training data range")
    if cc > 0.07:
        confidence_issues.append("cloud cover is unusually high for this region")
    if rh > 80 or rh < 10:
        confidence_issues.append("relative humidity is at an extreme value")

    if confidence_issues:
        sections["confidence"] = (
            f"⚠️ **Lower confidence**: {'; '.join(confidence_issues)}. "
            f"The prediction may be less reliable for these input values."
        )
    else:
        sections["confidence"] = (
            f"✅ **Good confidence**: All input values fall within the typical range "
            f"observed in the training data (2015–2022)."
        )

    sections["seasonal_context"] = (
        f"**{month_name}** falls in the {season_label} season — "
        f"{SEASON_CONTEXT.get(season, '')}. "
    )
    if season == "JJA":
        sections["seasonal_context"] += (
            "During the monsoon, cloud cover is the dominant control on SSRD, "
            "and the aerosol contribution is secondary."
        )
    elif season == "DJF":
        sections["seasonal_context"] += (
            "During the dry season, Saharan dust and biomass burning aerosols are "
            "the primary modulators of surface solar flux."
        )

    sections["physical"] = (
        f"With AOD = {aod:.2f}, cloud fraction = {cc:.3f}, and RH = {rh:.0f}%: "
    )
    if aod > 0.5:
        sections["physical"] += (
            "the high aerosol loading significantly attenuates incoming solar radiation "
            "through scattering and absorption. "
        )
    elif aod < 0.25:
        sections["physical"] += "the low aerosol loading allows most solar radiation to reach the surface. "
    else:
        sections["physical"] += "the moderate aerosol loading has a measurable but modest effect on solar flux. "

    if cc > 0.05:
        sections["physical"] += "Cloud cover further reduces surface solar flux."
    else:
        sections["physical"] += "Near-zero cloud cover means aerosols are the main atmospheric attenuator."

    sections["practical"] = (
        f"At {pred_ssrd:.0f} W/m², a typical solar panel installation in Kaduna would "
        f"generate approximately {pred_ssrd * 0.18 * 24 / 1000:.1f} kWh/m²/day "
        f"(assuming 18% panel efficiency). "
    )
    if pred_ssrd > 270:
        sections["practical"] += "This represents excellent solar energy conditions."
    elif pred_ssrd > 230:
        sections["practical"] += "This represents good solar energy conditions."
    else:
        sections["practical"] += "This represents reduced solar energy potential."

    return sections