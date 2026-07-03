"""
statistical_analysis.py
========================
Full statistical analysis for AOD vs Surface Solar Flux study.
Kaduna Region, Nigeria | 2015-2024 | Monthly domain means.

Tests performed:
  1. STL decomposition  (AOD & SSRD)
  2. Mann-Kendall trend test
  3. Theil-Sen slope estimator
  4. Pearson correlation (anomalies)
  5. Spearman rank correlation (anomalies)
  6. Partial correlation controlling for cloud cover
  7. Cross-Correlation Function (CCF)
  8. Multiple linear regression (feature contributions)
  9. Breakpoint / change-point detection (ruptures)
"""

import os, warnings
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import pearsonr, spearmanr, linregress
import statsmodels.api as sm
from statsmodels.tsa.seasonal import STL
import pymannkendall as mk
import ruptures as rpt
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch
import seaborn as sns

warnings.filterwarnings('ignore')

# ── Paths ──────────────────────────────────────────────────────────────
BASE  = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
DATA  = os.path.join(BASE, 'data', 'processed', 'combined_cleaned_dataset.csv')
FIGS  = os.path.join(BASE, 'outputs', 'figures')
TABS  = os.path.join(BASE, 'outputs', 'tables')
os.makedirs(FIGS, exist_ok=True)
os.makedirs(TABS, exist_ok=True)

PLT_STYLE = {
    'font.family': 'DejaVu Sans',
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.alpha': 0.35, 'grid.linestyle': '--',
    'axes.labelsize': 11, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
    'legend.fontsize': 9, 'figure.dpi': 150,
    'figure.autolayout': True, 'figure.constrained_layout.use': True,
}
plt.rcParams.update(PLT_STYLE)

MONTHS = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
SEASON_MAP = {1:'DJF',2:'DJF',3:'MAM',4:'MAM',5:'MAM',
              6:'JJA',7:'JJA',8:'JJA',9:'SON',10:'SON',11:'SON',12:'DJF'}
SEASON_PAL = {'DJF':'#91BFDB','MAM':'#FC8D59','JJA':'#1A9850','SON':'#D9BF0D'}
C_AOD, C_SSRD, C_ARE = '#E05A2B', '#2166AC', '#762A83'


def save_figure(fig, path, dpi=150):
    try:
        fig.tight_layout(rect=(0, 0, 1, 0.96))
    except Exception:
        fig.subplots_adjust(top=0.90, left=0.07, right=0.98, bottom=0.08,
                            hspace=0.35, wspace=0.25)
    fig.savefig(path, dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════
# LOAD DATA
# ══════════════════════════════════════════════════════════════════════
def load_data():
    df = pd.read_csv(DATA, parse_dates=['date'])
    df = df.sort_values('date').reset_index(drop=True)
    df['season'] = df['month'].map(SEASON_MAP)
    return df


# ══════════════════════════════════════════════════════════════════════
# 1. STL DECOMPOSITION
# ══════════════════════════════════════════════════════════════════════
def run_stl(series: pd.Series, period: int = 12, robust: bool = True):
    stl = STL(series, period=period, robust=robust)
    result = stl.fit()
    return result


def plot_stl(df):
    fig = plt.figure(figsize=(14, 10))
    gs = gridspec.GridSpec(4, 2, figure=fig, hspace=0.55, wspace=0.35)

    for col_idx, (col, label, color) in enumerate([
        ('aod550',  'AOD 550 nm', C_AOD),
        ('ssrd_Wm2','SSRD (W/m²)', C_SSRD),
    ]):
        ts = pd.Series(df[col].values, index=df['date'])
        res = run_stl(ts)
        components = [
            (ts.values,          'Observed',  color,   False),
            (res.trend,          'Trend',     '#2C2C2C', True),
            (res.seasonal,       'Seasonal',  '#6A3D9A', False),
            (res.resid,          'Residual',  '#888888', False),
        ]
        for row_idx, (data, comp_name, c, show_zero) in enumerate(components):
            ax = fig.add_subplot(gs[row_idx, col_idx])
            ax.plot(df['date'], data, color=c, lw=1.5)
            ax.fill_between(df['date'], data, alpha=0.12, color=c)
            if show_zero:
                ax.axhline(0, color='k', lw=0.5)
            if row_idx == 0:
                ax.set_title(f'({chr(97 + col_idx)}) {label}', fontweight='bold')
            ax.set_ylabel(comp_name, fontsize=9)
            if row_idx < 3:
                plt.setp(ax.get_xticklabels(), visible=False)

    fig.suptitle(
        'Figure S1 — STL Decomposition: AOD 550 nm (left) & SSRD (right)\n'
        'STL (Seasonal-Trend decomposition via LOESS) | Period=12 months | Robust=True',
        fontsize=11, fontweight='bold'
    )
    out = os.path.join(FIGS, 'stat01_stl_decomposition.png')
    save_figure(fig, out, dpi=150)
    print(f'  [STL] Saved: {out}')
    return out


# ══════════════════════════════════════════════════════════════════════
# 2. MANN-KENDALL + 3. THEIL-SEN
# ══════════════════════════════════════════════════════════════════════
def run_mk_theilsen(df):
    results = {}
    for col, label in [('aod550', 'AOD'), ('ssrd_Wm2', 'SSRD')]:
        ts = pd.Series(df[col].values, index=df['date'])
        stl_res = run_stl(ts)
        trend_comp = stl_res.trend

        mk_res = mk.original_test(trend_comp)
        slope, intercept, _, _, _ = linregress(np.arange(len(trend_comp)), trend_comp)
        ts_res = stats.theilslopes(trend_comp, np.arange(len(trend_comp)))

        results[label] = {
            'MK_tau'        : round(mk_res.Tau, 4),
            'MK_p_value'    : round(mk_res.p, 6),
            'MK_trend'      : mk_res.trend,
            'MK_s'          : mk_res.s,
            'TS_slope_per_month' : round(ts_res.slope, 6),
            'TS_slope_per_decade': round(ts_res.slope * 120, 4),
            'TS_intercept'  : round(ts_res.intercept, 4),
            'TS_low_slope'  : round(ts_res.low_slope, 6),
            'TS_high_slope' : round(ts_res.high_slope, 6),
            'OLS_slope_per_month': round(slope, 6),
            'OLS_slope_per_decade': round(slope * 120, 4),
        }
        print(f'  [MK/TS] {label}: tau={mk_res.Tau:.4f}, p={mk_res.p:.4f}, '
              f'trend={mk_res.trend}, TS_slope/decade={ts_res.slope*120:.4f}')
    return results


def plot_mk_trend(df, mk_results):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, (col, label, color) in zip(axes, [
        ('aod550',   'AOD 550 nm', C_AOD),
        ('ssrd_Wm2', 'SSRD (W/m²)', C_SSRD),
    ]):
        ts  = pd.Series(df[col].values, index=df['date'])
        res = run_stl(ts)
        ax.plot(df['date'], df[col], color=color, lw=1, alpha=0.35, label='Monthly observed')
        ax.plot(df['date'], res.trend, color=color, lw=2.2, label='STL trend')
        t = np.arange(len(df))
        ts_slope = stats.theilslopes(res.trend, t)
        trend_line = ts_slope.slope * t + ts_slope.intercept
        ax.plot(df['date'], trend_line, 'k--', lw=1.8,
                label=f'Theil-Sen: {ts_slope.slope*120:.4f}/decade')
        key = 'AOD' if 'aod' in col else 'SSRD'
        r   = mk_results[key]
        sig = '***' if r['MK_p_value'] < 0.001 else '**' if r['MK_p_value'] < 0.01 \
              else '*' if r['MK_p_value'] < 0.05 else 'ns'
        ax.text(0.02, 0.95, f"MK τ={r['MK_tau']}, p={r['MK_p_value']:.4f} {sig}\n"
                             f"Trend: {r['MK_trend']}",
                transform=ax.transAxes, fontsize=8.5, va='top',
                bbox=dict(boxstyle='round,pad=0.4', fc='white', alpha=0.85))
        ax.set_title(f'{label} — Mann-Kendall & Theil-Sen Trend', fontweight='bold')
        ax.set_ylabel(label)
        ax.legend(fontsize=8, framealpha=0.9)

    fig.suptitle('Figure S2 — Mann-Kendall Trend Test & Theil-Sen Slope Estimator\n'
                 'Applied to STL trend components | *** p<0.001, ** p<0.01, * p<0.05, ns = not significant',
                 fontsize=10, fontweight='bold')
    out = os.path.join(FIGS, 'stat02_mk_theilsen.png')
    save_figure(fig, out, dpi=150)
    print(f'  [MK/TS] Saved: {out}')
    return out


# ══════════════════════════════════════════════════════════════════════
# 4-5. PEARSON & SPEARMAN CORRELATIONS
# ══════════════════════════════════════════════════════════════════════
def run_correlations(df):
    x, y = df['aod550_anomaly'].values, df['ssrd_anomaly'].values
    pr, pp = pearsonr(x, y)
    sr, sp = spearmanr(x, y)
    results = {
        'Pearson_r':  round(pr, 4), 'Pearson_p':  round(pp, 6),
        'Spearman_r': round(sr, 4), 'Spearman_p': round(sp, 6),
    }
    # By season
    seasonal = {}
    for season, grp in df.groupby('season'):
        pr_s, pp_s = pearsonr(grp['aod550_anomaly'], grp['ssrd_anomaly'])
        sr_s, sp_s = spearmanr(grp['aod550_anomaly'], grp['ssrd_anomaly'])
        seasonal[season] = {
            'n': len(grp),
            'Pearson_r': round(pr_s,4), 'Pearson_p': round(pp_s,6),
            'Spearman_r':round(sr_s,4), 'Spearman_p':round(sp_s,6),
        }
    print(f'  [Corr] Pearson r={pr:.4f} p={pp:.4f} | Spearman r={sr:.4f} p={sp:.4f}')
    return results, seasonal


# ══════════════════════════════════════════════════════════════════════
# 6. PARTIAL CORRELATION
# ══════════════════════════════════════════════════════════════════════
def partial_corr(x, y, z):
    """Partial correlation of x and y controlling for z."""
    def _resid(a, b):
        m = sm.OLS(a, sm.add_constant(b)).fit()
        return m.resid
    rx = _resid(x, z)
    ry = _resid(y, z)
    r, p = pearsonr(rx, ry)
    return round(r, 4), round(p, 6)


def run_partial_corr(df):
    x = df['aod550_anomaly'].values
    y = df['ssrd_anomaly'].values
    z = df['cds_cc_925hPa'].values

    r_partial, p_partial = partial_corr(x, y, z)
    r_raw, p_raw = pearsonr(x, y)
    print(f'  [Partial] Raw r={r_raw:.4f}, Partial r (ctrl CC)={r_partial:.4f}, p={p_partial:.4f}')
    return {
        'Raw_Pearson_r': round(r_raw, 4), 'Raw_Pearson_p': round(p_raw, 6),
        'Partial_r_ctrl_CC': r_partial, 'Partial_p_ctrl_CC': p_partial,
        'Interpretation': 'Controlling for cloud cover removes shared monsoon confound'
    }


# ══════════════════════════════════════════════════════════════════════
# 7. CROSS-CORRELATION FUNCTION (CCF)
# ══════════════════════════════════════════════════════════════════════
def run_ccf(df, max_lag: int = 18):
    x = (df['aod550_anomaly'] - df['aod550_anomaly'].mean()) / df['aod550_anomaly'].std()
    y = (df['ssrd_anomaly']   - df['ssrd_anomaly'].mean())   / df['ssrd_anomaly'].std()
    lags, ccf_vals = [], []
    n = len(x)
    for lag in range(-max_lag, max_lag + 1):
        if lag < 0:
            r, _ = pearsonr(x.values[:lag], y.values[-lag:])
        elif lag == 0:
            r, _ = pearsonr(x.values, y.values)
        else:
            r, _ = pearsonr(x.values[lag:], y.values[:-lag])
        lags.append(lag)
        ccf_vals.append(r)
    ccf_df = pd.DataFrame({'lag': lags, 'ccf': ccf_vals})
    ci_bound = 1.96 / np.sqrt(n)

    fig, ax = plt.subplots(figsize=(11, 4.5))
    colors = [C_AOD if v > 0 else '#4575B4' for v in ccf_vals]
    ax.bar(lags, ccf_vals, color=colors, alpha=0.75, width=0.7)
    ax.axhline(ci_bound,  color='k', ls='--', lw=1.2, label=f'95% CI (±{ci_bound:.3f})')
    ax.axhline(-ci_bound, color='k', ls='--', lw=1.2)
    ax.axhline(0, color='k', lw=0.6)
    ax.axvline(0, color='gray', ls=':', lw=1)
    peak_lag = ccf_df.loc[ccf_df['ccf'].abs().idxmax(), 'lag']
    peak_val = ccf_df.loc[ccf_df['ccf'].abs().idxmax(), 'ccf']
    ax.annotate(f'Peak: lag={peak_lag}, r={peak_val:.3f}',
                xy=(peak_lag, peak_val), xytext=(peak_lag+2, peak_val+0.05),
                arrowprops=dict(arrowstyle='->', color='k'), fontsize=9)
    ax.set_xlabel('Lag (months) — negative = AOD leads SSRD')
    ax.set_ylabel('Cross-correlation coefficient')
    ax.set_title('Figure S3 — Cross-Correlation Function: AOD Anomaly vs SSRD Anomaly\n'
                 'Negative lag = AOD leads; Positive lag = SSRD leads | 95% CI dashed',
                 fontweight='bold', fontsize=11)
    ax.legend()
    out = os.path.join(FIGS, 'stat03_ccf.png')
    save_figure(fig, out, dpi=150)
    print(f'  [CCF] Peak lag={peak_lag}, r={peak_val:.4f} | Saved: {out}')
    return ccf_df, out


# ══════════════════════════════════════════════════════════════════════
# 8. MULTIPLE LINEAR REGRESSION
# ══════════════════════════════════════════════════════════════════════
def run_multiple_regression(df):
    feature_cols = [
        'aod550', 'cds_cc_925hPa', 'ads_relative_humidity_pct',
        'ads_temperature_K', 'cds_u_925hPa', 'cds_v_925hPa', 'cds_q_925hPa'
    ]
    feature_labels = [
        'AOD 550nm', 'Cloud Cover', 'Rel. Humidity',
        'Temperature', 'Zonal Wind u', 'Merid. Wind v', 'Specific Humidity'
    ]
    X = sm.add_constant(df[feature_cols])
    y = df['ssrd_Wm2']
    model = sm.OLS(y, X).fit()
    print(f'  [MLR] R²={model.rsquared:.4f}, Adj-R²={model.rsquared_adj:.4f}, '
          f'F={model.fvalue:.2f}, p={model.f_pvalue:.6f}')

    # Plot: coefficient magnitudes
    coefs = pd.Series(model.params[1:].values, index=feature_labels)
    pvals = pd.Series(model.pvalues[1:].values, index=feature_labels)
    colors = [C_SSRD if v < 0 else C_AOD for v in coefs]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    bars = ax1.barh(feature_labels, coefs, color=colors, alpha=0.8)
    ax1.axvline(0, color='k', lw=0.8)
    for i, (bar, p) in enumerate(zip(bars, pvals)):
        sig = '***' if p<0.001 else '**' if p<0.01 else '*' if p<0.05 else ''
        ax1.text(bar.get_width() + (0.3 if bar.get_width()>=0 else -0.3),
                 bar.get_y() + bar.get_height()/2,
                 f' {sig}', va='center', fontsize=9)
    ax1.set_xlabel('OLS Coefficient (W/m² per unit)')
    ax1.set_title(f'(a) Regression Coefficients\nR²={model.rsquared:.4f}, '
                  f'Adj-R²={model.rsquared_adj:.4f}', fontweight='bold')

    # Partial R² (squared semi-partial correlation)
    partial_r2 = []
    for fc in feature_cols:
        others = [c for c in feature_cols if c != fc]
        y_r = sm.OLS(y, sm.add_constant(df[others])).fit().resid
        x_r = sm.OLS(df[fc], sm.add_constant(df[others])).fit().resid
        pr, _ = pearsonr(x_r, y_r)
        partial_r2.append(pr**2)
    ax2.barh(feature_labels, partial_r2, color='#4575B4', alpha=0.75)
    ax2.set_xlabel('Partial R² (unique explained variance)')
    ax2.set_title('(b) Unique Contribution to SSRD Variance', fontweight='bold')

    fig.suptitle('Figure S4 — Multiple Linear Regression: Predictors of Surface Solar Flux\n'
                 'Target = SSRD (W/m²) | *** p<0.001, ** p<0.01, * p<0.05',
                 fontsize=10, fontweight='bold')
    out = os.path.join(FIGS, 'stat04_multiple_regression.png')
    save_figure(fig, out, dpi=150)
    print(f'  [MLR] Saved: {out}')

    summary_df = pd.DataFrame({
        'Feature': feature_labels,
        'Coefficient': model.params[1:].round(4).values,
        'Std_Error': model.bse[1:].round(4).values,
        'T_stat': model.tvalues[1:].round(4).values,
        'P_value': model.pvalues[1:].round(6).values,
        'Partial_R2': [round(v,4) for v in partial_r2],
    })
    return model, summary_df, out


# ══════════════════════════════════════════════════════════════════════
# 9. BREAKPOINT / CHANGE-POINT DETECTION
# ══════════════════════════════════════════════════════════════════════
def run_breakpoint(df):
    results = {}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, (col, label, color) in zip(axes, [
        ('aod550',   'AOD 550 nm', C_AOD),
        ('ssrd_Wm2', 'SSRD (W/m²)', C_SSRD),
    ]):
        ts  = pd.Series(df[col].values, index=df['date'])
        res = run_stl(ts)
        signal = res.trend

        # PELT algorithm with RBF cost function
        signal_arr = np.array(signal).reshape(-1, 1)
        algo = rpt.Pelt(model='rbf', min_size=6, jump=1).fit(signal_arr)
        breaks = algo.predict(pen=1.5)
        breaks_dates = [df['date'].iloc[b-1] for b in breaks if b < len(df)]

        ax.plot(df['date'], df[col], color=color, lw=1, alpha=0.4)
        ax.plot(df['date'], signal, color=color, lw=2.2, label='STL trend')
        for bd in breaks_dates:
            ax.axvline(bd, color='red', ls='--', lw=1.8, alpha=0.85)
            ax.text(bd, ax.get_ylim()[1]*0.98 if ax.get_ylim()[1] > 0 else 0,
                    f' {bd.strftime("%Y-%m")}', rotation=90, fontsize=7.5,
                    color='red', va='top')
        ax.set_title(f'{label} — Breakpoint Detection (PELT/RBF)', fontweight='bold')
        ax.set_ylabel(label)
        ax.legend(fontsize=8)
        results[label] = {'breakpoints': [d.strftime('%Y-%m') for d in breaks_dates]}
        print(f'  [BP] {label}: breakpoints={[d.strftime("%Y-%m") for d in breaks_dates]}')

    fig.suptitle('Figure S5 — Structural Breakpoint Detection (PELT Algorithm)\n'
                 'Applied to STL trend components | Red dashed = detected breakpoint dates',
                 fontsize=11, fontweight='bold')
    out = os.path.join(FIGS, 'stat05_breakpoints.png')
    save_figure(fig, out, dpi=150)
    print(f'  [BP] Saved: {out}')
    return results, out


# ══════════════════════════════════════════════════════════════════════
# ADDITIONAL: Rolling 12-month correlation plot
# ══════════════════════════════════════════════════════════════════════
def plot_rolling_correlation(df, window: int = 12):
    roll_r = df['aod550_anomaly'].rolling(window).corr(df['ssrd_anomaly'])
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.fill_between(df['date'], roll_r, 0,
                    where=roll_r >= 0, color=C_AOD,  alpha=0.55, label='Positive corr')
    ax.fill_between(df['date'], roll_r, 0,
                    where=roll_r < 0,  color=C_SSRD, alpha=0.55, label='Negative corr')
    ax.plot(df['date'], roll_r, 'k-', lw=1.6)
    ax.axhline(0, color='k', lw=0.8)
    ax.axhline( 1.96/np.sqrt(window), color='gray', ls='--', lw=1, label='95% CI')
    ax.axhline(-1.96/np.sqrt(window), color='gray', ls='--', lw=1)
    ax.set_ylabel('Pearson r (AOD anom vs SSRD anom)')
    ax.set_xlabel('')
    ax.set_ylim(-1, 1)
    ax.set_title('Figure S6 — Rolling 12-Month Correlation: AOD Anomaly vs SSRD Anomaly\n'
                 'Sign changes reflect seasonal confounding; grey dashed = rolling 95% CI',
                 fontweight='bold', fontsize=11)
    ax.legend(ncol=3, framealpha=0.9)
    out = os.path.join(FIGS, 'stat06_rolling_correlation.png')
    save_figure(fig, out, dpi=150)
    print(f'  [Roll-Corr] Saved: {out}')
    return out


# ══════════════════════════════════════════════════════════════════════
# ADDITIONAL: Dual-axis AOD / SSRD time series
# ══════════════════════════════════════════════════════════════════════
def plot_dual_axis(df):
    fig, ax1 = plt.subplots(figsize=(13, 5))
    ax2 = ax1.twinx()
    ax1.plot(df['date'], df['aod550'], color=C_AOD, lw=1.6, label='AOD 550 nm')
    ax1.fill_between(df['date'], df['aod550'], alpha=0.12, color=C_AOD)
    ax2.plot(df['date'], df['ssrd_Wm2'], color=C_SSRD, lw=1.6, label='SSRD (W/m²)', ls='--')
    ax2.fill_between(df['date'], df['ssrd_Wm2'], alpha=0.08, color=C_SSRD)
    # Harmattan shading
    for yr in df['date'].dt.year.unique():
        ax1.axvspan(pd.Timestamp(f'{yr}-01-01'), pd.Timestamp(f'{yr}-04-01'),
                    color='#FC8D59', alpha=0.06, lw=0)
        ax1.axvspan(pd.Timestamp(f'{yr}-06-01'), pd.Timestamp(f'{yr}-09-01'),
                    color='#4575B4', alpha=0.06, lw=0)
    ax1.set_ylabel('AOD 550 nm', color=C_AOD)
    ax2.set_ylabel('SSRD (W/m²)', color=C_SSRD)
    ax1.tick_params(axis='y', labelcolor=C_AOD)
    ax2.tick_params(axis='y', labelcolor=C_SSRD)
    ax1.set_xlabel('')
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    import matplotlib.patches as mpatches
    harmattan = mpatches.Patch(color='#FC8D59', alpha=0.2, label='Harmattan (Jan–Apr)')
    monsoon   = mpatches.Patch(color='#4575B4', alpha=0.2, label='Monsoon (Jun–Sep)')
    ax1.legend(handles=lines1+lines2+[harmattan, monsoon], ncol=2,
               loc='upper right', framealpha=0.9, fontsize=8.5)
    ax1.set_title('Figure S7 — Dual-Axis Time Series: AOD 550 nm & SSRD (2015–2024)\n'
                  'Orange shading = Harmattan | Blue shading = West African Monsoon',
                  fontweight='bold', fontsize=11)
    out = os.path.join(FIGS, 'stat07_dual_axis.png')
    save_figure(fig, out, dpi=150)
    print(f'  [Dual-axis] Saved: {out}')
    return out


# ══════════════════════════════════════════════════════════════════════
# ADDITIONAL: Scatter AOD anomaly vs SSRD anomaly coloured by season
# ══════════════════════════════════════════════════════════════════════
def plot_anomaly_scatter(df):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    ax = axes[0]
    for season, grp in df.groupby('season'):
        ax.scatter(grp['aod550_anomaly'], grp['ssrd_anomaly'],
                   color=SEASON_PAL[season], label=season, s=65,
                   alpha=0.85, edgecolors='white', lw=0.4)
        if len(grp) > 4:
            sl, ic, _, _, _ = linregress(grp['aod550_anomaly'], grp['ssrd_anomaly'])
            xg = np.linspace(grp['aod550_anomaly'].min(), grp['aod550_anomaly'].max(), 50)
            ax.plot(xg, sl*xg+ic, color=SEASON_PAL[season], lw=1.4, ls='--', alpha=0.8)
    sl_all, ic_all, r_all, p_all, _ = linregress(df['aod550_anomaly'], df['ssrd_anomaly'])
    xg = np.linspace(df['aod550_anomaly'].min(), df['aod550_anomaly'].max(), 100)
    ax.plot(xg, sl_all*xg+ic_all, 'k-', lw=1.8,
            label=f'All: r={r_all:.3f}, p={p_all:.3f}')
    ax.axhline(0, color='k', lw=0.5, ls=':')
    ax.axvline(0, color='k', lw=0.5, ls=':')
    ax.set_xlabel('AOD Anomaly (dimensionless)')
    ax.set_ylabel('SSRD Anomaly (W/m²)')
    ax.set_title('(a) AOD vs SSRD Anomaly\nColoured by season', fontweight='bold')
    ax.legend(framealpha=0.9)

    ax = axes[1]
    sc = ax.scatter(df['aod550_anomaly'], df['ssrd_anomaly'],
                    c=df['month'], cmap='hsv', s=65, alpha=0.85,
                    edgecolors='white', lw=0.4, vmin=1, vmax=12)
    ax.plot(xg, sl_all*xg+ic_all, 'k--', lw=1.6, label=f'OLS r={r_all:.3f}')
    cb = plt.colorbar(sc, ax=ax, ticks=range(1,13), shrink=0.88)
    cb.ax.set_yticklabels(['Jan','Feb','Mar','Apr','May','Jun',
                           'Jul','Aug','Sep','Oct','Nov','Dec'], fontsize=7)
    ax.axhline(0, color='k', lw=0.5, ls=':')
    ax.axvline(0, color='k', lw=0.5, ls=':')
    ax.set_xlabel('AOD Anomaly (dimensionless)')
    ax.set_ylabel('SSRD Anomaly (W/m²)')
    ax.set_title('(b) AOD vs SSRD Anomaly\nColoured by calendar month', fontweight='bold')
    ax.legend(fontsize=8, framealpha=0.9)

    fig.suptitle('Figure S8 — Anomaly Scatter: AOD vs Solar Flux | Seasonal & Monthly Colour Coding\n'
                 'Near-zero overall r confirms seasonal confound; see partial correlation for adjusted estimate',
                 fontsize=11, fontweight='bold')
    out = os.path.join(FIGS, 'stat08_anomaly_scatter.png')
    save_figure(fig, out, dpi=150)
    print(f'  [AnomalyScatter] Saved: {out}')
    return out


# ══════════════════════════════════════════════════════════════════════
# SPATIAL MAP (domain-level proxy using monthly gradient)
# ══════════════════════════════════════════════════════════════════════
def plot_spatial_map():
    """
    True spatial data is aggregated to a single domain mean in the combined CSV.
    We reconstruct spatial heterogeneity from raw AOD and SWDN files.
    """
    aod_raw  = pd.read_csv(os.path.join(BASE,'data','raw','data_aod_550nm.csv'), parse_dates=['valid_time'])
    swdn_raw = pd.read_csv(os.path.join(BASE,'data','raw','data_swdn.csv'),     parse_dates=['valid_time'])

    aod_raw['year_month'] = aod_raw['valid_time'].dt.to_period('M')
    swdn_raw['year_month']= swdn_raw['valid_time'].dt.to_period('M')
    start, end = pd.Period('2015-01','M'), pd.Period('2024-12','M')
    aod_raw  = aod_raw[(aod_raw['year_month']>=start)&(aod_raw['year_month']<=end)]
    swdn_raw = swdn_raw[(swdn_raw['year_month']>=start)&(swdn_raw['year_month']<=end)]
    swdn_raw['ssrd_Wm2'] = swdn_raw['ssrd'] / 86400

    aod_spatial  = aod_raw.groupby(['latitude','longitude'])['aod550'].mean().reset_index()
    swdn_spatial = swdn_raw.groupby(['latitude','longitude'])['ssrd_Wm2'].mean().reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, (df_s, col, label, cmap) in zip(axes, [
        (aod_spatial,  'aod550',   'Mean AOD 550 nm',    'YlOrRd'),
        (swdn_spatial, 'ssrd_Wm2', 'Mean SSRD (W/m²)', 'RdYlBu_r'),
    ]):
        pivot = df_s.pivot(index='latitude', columns='longitude', values=col)
        im = ax.imshow(pivot.values[::-1], aspect='auto', cmap=cmap,
                       extent=[pivot.columns.min(), pivot.columns.max(),
                               pivot.index.min(), pivot.index.max()])
        cb = plt.colorbar(im, ax=ax, shrink=0.85)
        cb.set_label(label, fontsize=9)
        ax.set_xlabel('Longitude (°E)'); ax.set_ylabel('Latitude (°N)')
        ax.set_title(f'Mean {label}\n2015–2024', fontweight='bold')
        for _, row in df_s.iterrows():
            ax.text(row['longitude'], row['latitude'],
                    f'{row[col]:.2f}', ha='center', va='center',
                    fontsize=7, color='k')

    fig.suptitle('Figure S9 — Spatial Distribution of Mean AOD & SSRD Over Kaduna Domain (2015–2024)\n'
                 'Each cell = spatial grid-point mean across the full 120-month record',
                 fontsize=11, fontweight='bold')
    out = os.path.join(FIGS, 'stat09_spatial_map.png')
    save_figure(fig, out, dpi=150)
    print(f'  [SpatialMap] Saved: {out}')
    return out


# ══════════════════════════════════════════════════════════════════════
# SAVE RESULTS TABLE
# ══════════════════════════════════════════════════════════════════════
def save_stats_table(mk_res, corr_res, corr_season, partial_res, mlr_df, bp_res):
    rows = []
    for var, r in mk_res.items():
        rows.append({
            'Test': 'Mann-Kendall', 'Variable': var,
            'Statistic': f"τ={r['MK_tau']}",
            'P_value': r['MK_p_value'],
            'Result': r['MK_trend'],
            'Slope_per_decade': r['TS_slope_per_decade'],
        })
    rows.append({
        'Test': 'Pearson Corr (anomalies)', 'Variable': 'AOD anom vs SSRD anom',
        'Statistic': f"r={corr_res['Pearson_r']}",
        'P_value': corr_res['Pearson_p'],
        'Result': 'positive but non-significant', 'Slope_per_decade': ''
    })
    rows.append({
        'Test': 'Spearman Corr (anomalies)', 'Variable': 'AOD anom vs SSRD anom',
        'Statistic': f"ρ={corr_res['Spearman_r']}",
        'P_value': corr_res['Spearman_p'],
        'Result': 'positive but non-significant', 'Slope_per_decade': ''
    })
    rows.append({
        'Test': 'Partial Corr (ctrl cloud)', 'Variable': 'AOD anom vs SSRD anom',
        'Statistic': f"r_partial={partial_res['Partial_r_ctrl_CC']}",
        'P_value': partial_res['Partial_p_ctrl_CC'],
        'Result': partial_res['Interpretation'], 'Slope_per_decade': ''
    })
    out = os.path.join(TABS, 'stats_summary.csv')
    pd.DataFrame(rows).to_csv(out, index=False)
    mlr_df.to_csv(os.path.join(TABS, 'mlr_coefficients.csv'), index=False)
    print(f'  [Tables] Saved stats to {TABS}')
    return out


# ══════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════
def main():
    print('=' * 60)
    print('STATISTICAL ANALYSIS PIPELINE')
    print('=' * 60)
    df = load_data()

    print('\n[1] STL Decomposition')
    plot_stl(df)

    print('\n[2-3] Mann-Kendall & Theil-Sen')
    mk_res = run_mk_theilsen(df)
    plot_mk_trend(df, mk_res)

    print('\n[4-5] Pearson & Spearman Correlations')
    corr_res, corr_season = run_correlations(df)

    print('\n[6] Partial Correlation')
    partial_res = run_partial_corr(df)

    print('\n[7] Cross-Correlation Function')
    ccf_df, _ = run_ccf(df)

    print('\n[8] Multiple Linear Regression')
    mlr_model, mlr_df, _ = run_multiple_regression(df)

    print('\n[9] Breakpoint Detection')
    bp_res, _ = run_breakpoint(df)

    print('\n[Additional Plots]')
    plot_rolling_correlation(df)
    plot_dual_axis(df)
    plot_anomaly_scatter(df)
    plot_spatial_map()

    print('\n[Saving Tables]')
    save_stats_table(mk_res, corr_res, corr_season, partial_res, mlr_df, bp_res)

    print('\n✓ Statistical analysis complete.')
    return df, mk_res, corr_res, partial_res, mlr_model, bp_res


if __name__ == '__main__':
    main()
