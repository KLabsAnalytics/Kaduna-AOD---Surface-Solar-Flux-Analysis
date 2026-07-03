"""
ml_pipeline.py
===============
ML Modeling Pipeline — Predict monthly SSRD (W/m²) over Kaduna 2015-2024.

Models:
  1. Ridge Regression  (linear baseline)
  2. Random Forest     (non-linear, interpretable)
  3. XGBoost           (gradient boosting)
  4. ARIMAX            (classical time-series with exogenous regressors)
  5. Prophet           (Facebook Prophet with custom regressors)
  6. Ensemble Stacking (weighted average of best performers)

Split strategy (temporal, no shuffling):
  Train : 2015-01 to 2021-12  (84 months, ~70%)
  Val   : 2022-01 to 2022-12  (12 months, ~10%)
  Test  : 2023-01 to 2024-12  (24 months, ~20%)
"""

import os, warnings, joblib, json
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# scikit-learn
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                              r2_score, mean_absolute_percentage_error)
from sklearn.inspection import permutation_importance
from sklearn.model_selection import TimeSeriesSplit

# XGBoost
from xgboost import XGBRegressor

# statsmodels SARIMAX
import statsmodels.api as sm
from statsmodels.tsa.statespace.sarimax import SARIMAX

# Prophet
from prophet import Prophet

warnings.filterwarnings('ignore')

# ── Paths ──────────────────────────────────────────────────────────────
BASE   = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
DATA   = os.path.join(BASE, 'data', 'processed', 'combined_cleaned_dataset.csv')
FIGS   = os.path.join(BASE, 'outputs', 'figures')
MODELS = os.path.join(BASE, 'outputs', 'models')
TABS   = os.path.join(BASE, 'outputs', 'tables')
os.makedirs(FIGS, exist_ok=True)
os.makedirs(MODELS, exist_ok=True)
os.makedirs(TABS, exist_ok=True)

PLT_STYLE = {
    'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,
    'axes.grid':True,'grid.alpha':0.35,'grid.linestyle':'--',
    'axes.labelsize':11,'xtick.labelsize':9,'ytick.labelsize':9,
    'legend.fontsize':9,'figure.dpi':150,
    'figure.autolayout': True, 'figure.constrained_layout.use': True,
}
plt.rcParams.update(PLT_STYLE)

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ── Colour palette ─────────────────────────────────────────────────────
MODEL_COLORS = {
    'Observed'     : '#2C2C2C',
    'Ridge'        : '#808080',
    'RandomForest' : '#E05A2B',
    'XGBoost'      : '#FC8D59',
    'ARIMAX'       : '#762A83',
    'Prophet'      : '#1A9850',
    'Ensemble'     : '#000000',
}

TARGET = 'ssrd_Wm2'
C_SSRD = '#2166AC'
C_AOD  = '#E05A2B'


def save_figure(fig, path, dpi=150):
    try:
        fig.tight_layout(rect=(0, 0, 1, 0.96))
    except Exception:
        fig.subplots_adjust(top=0.90, left=0.07, right=0.98, bottom=0.08,
                            hspace=0.35, wspace=0.25)
    fig.savefig(path, dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)

FEATURE_COLS = [
    'aod550', 'cds_cc_925hPa', 'ads_relative_humidity_pct',
    'ads_temperature_K', 'cds_u_925hPa', 'cds_v_925hPa',
    'cds_q_925hPa', 'cds_r_925hPa',
    'ads_aermr04_dust_bin1', 'ads_aermr05_dust_bin2',
    'ads_aermr06_dust_bin3',
    'sin_month', 'cos_month',
]

# ══════════════════════════════════════════════════════════════════════
# DATA LOADING & FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════
def load_and_prepare():
    df = pd.read_csv(DATA, parse_dates=['date'])
    df = df.sort_values('date').reset_index(drop=True)
    df['sin_month'] = np.sin(2 * np.pi * df['month'] / 12)
    df['cos_month'] = np.cos(2 * np.pi * df['month'] / 12)
    df['month_idx'] = np.arange(len(df))

    train = df[df['date'] < '2022-01-01'].copy()
    val   = df[(df['date'] >= '2022-01-01') & (df['date'] < '2023-01-01')].copy()
    test  = df[df['date'] >= '2023-01-01'].copy()

    print(f'  Data: {len(df)} rows | Train={len(train)} Val={len(val)} Test={len(test)}')
    print(f'  Train: {train["date"].min().date()} – {train["date"].max().date()}')
    print(f'  Val  : {val["date"].min().date()} – {val["date"].max().date()}')
    print(f'  Test : {test["date"].min().date()} – {test["date"].max().date()}')
    return df, train, val, test


def metrics(y_true, y_pred, name=''):
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    mape = mean_absolute_percentage_error(y_true, y_pred) * 100
    bias = np.mean(y_pred - y_true)
    if name:
        print(f'  [{name}] MAE={mae:.3f} RMSE={rmse:.3f} R²={r2:.4f} MAPE={mape:.2f}% Bias={bias:.3f}')
    return {'model': name, 'MAE': round(mae,4), 'RMSE': round(rmse,4),
            'R2': round(r2,4), 'MAPE': round(mape,4), 'Bias': round(bias,4)}


# ══════════════════════════════════════════════════════════════════════
# 1. RIDGE REGRESSION
# ══════════════════════════════════════════════════════════════════════
def train_ridge(train, val, test):
    from sklearn.linear_model import RidgeCV
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(train[FEATURE_COLS])
    X_va = scaler.transform(val[FEATURE_COLS])
    X_te = scaler.transform(test[FEATURE_COLS])
    y_tr, y_va, y_te = train[TARGET], val[TARGET], test[TARGET]

    alphas = np.logspace(-2, 4, 50)
    model = RidgeCV(alphas=alphas, cv=TimeSeriesSplit(5))
    model.fit(X_tr, y_tr)

    pred_val  = model.predict(X_va)
    pred_test = model.predict(X_te)
    m_val  = metrics(y_va, pred_val,  'Ridge-Val')
    m_test = metrics(y_te, pred_test, 'Ridge-Test')

    joblib.dump({'model': model, 'scaler': scaler}, os.path.join(MODELS, 'ridge.pkl'))
    return pred_val, pred_test, m_val, m_test, model, scaler


# ══════════════════════════════════════════════════════════════════════
# 2. RANDOM FOREST
# ══════════════════════════════════════════════════════════════════════
def train_rf(train, val, test):
    from sklearn.model_selection import RandomizedSearchCV
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(train[FEATURE_COLS])
    X_va = scaler.transform(val[FEATURE_COLS])
    X_te = scaler.transform(test[FEATURE_COLS])
    y_tr, y_va, y_te = train[TARGET], val[TARGET], test[TARGET]

    param_dist = {
        'n_estimators': [100, 200, 300, 500],
        'max_depth'   : [None, 5, 8, 12],
        'min_samples_split': [2, 4, 6],
        'min_samples_leaf' : [1, 2, 3],
        'max_features'     : ['sqrt', 'log2', 0.8],
    }
    base_rf = RandomForestRegressor(random_state=SEED, n_jobs=-1)
    tscv = TimeSeriesSplit(n_splits=5)
    search = RandomizedSearchCV(base_rf, param_dist, n_iter=40, cv=tscv,
                                scoring='neg_root_mean_squared_error',
                                random_state=SEED, n_jobs=-1)
    search.fit(X_tr, y_tr)
    model = search.best_estimator_
    print(f'  [RF] Best params: {search.best_params_}')

    pred_val  = model.predict(X_va)
    pred_test = model.predict(X_te)
    m_val  = metrics(y_va, pred_val,  'RF-Val')
    m_test = metrics(y_te, pred_test, 'RF-Test')

    # Feature importance
    fi = pd.DataFrame({'feature': FEATURE_COLS,
                       'importance': model.feature_importances_}).sort_values('importance', ascending=False)
    fi.to_csv(os.path.join(TABS, 'rf_feature_importance.csv'), index=False)
    joblib.dump({'model': model, 'scaler': scaler}, os.path.join(MODELS, 'random_forest.pkl'))
    return pred_val, pred_test, m_val, m_test, model, scaler, fi


# ══════════════════════════════════════════════════════════════════════
# 3. XGBOOST
# ══════════════════════════════════════════════════════════════════════
def train_xgb(train, val, test):
    from sklearn.model_selection import RandomizedSearchCV
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(train[FEATURE_COLS])
    X_va = scaler.transform(val[FEATURE_COLS])
    X_te = scaler.transform(test[FEATURE_COLS])
    y_tr, y_va, y_te = train[TARGET], val[TARGET], test[TARGET]

    param_dist = {
        'n_estimators' : [100, 200, 400],
        'max_depth'    : [3, 5, 7],
        'learning_rate': [0.01, 0.05, 0.1, 0.2],
        'subsample'    : [0.7, 0.8, 1.0],
        'colsample_bytree': [0.7, 0.8, 1.0],
        'reg_alpha'    : [0, 0.1, 0.5],
        'reg_lambda'   : [1, 2, 5],
    }
    base_xgb = XGBRegressor(random_state=SEED, verbosity=0, n_jobs=-1)
    tscv = TimeSeriesSplit(n_splits=5)
    search = RandomizedSearchCV(base_xgb, param_dist, n_iter=40, cv=tscv,
                                scoring='neg_root_mean_squared_error',
                                random_state=SEED, n_jobs=-1)
    search.fit(X_tr, y_tr)
    model = search.best_estimator_
    print(f'  [XGB] Best params: {search.best_params_}')

    pred_val  = model.predict(X_va)
    pred_test = model.predict(X_te)
    m_val  = metrics(y_va, pred_val,  'XGB-Val')
    m_test = metrics(y_te, pred_test, 'XGB-Test')

    fi = pd.DataFrame({'feature': FEATURE_COLS,
                       'importance': model.feature_importances_}).sort_values('importance', ascending=False)
    fi.to_csv(os.path.join(TABS, 'xgb_feature_importance.csv'), index=False)
    joblib.dump({'model': model, 'scaler': scaler}, os.path.join(MODELS, 'xgboost.pkl'))
    return pred_val, pred_test, m_val, m_test, model, scaler, fi


# ══════════════════════════════════════════════════════════════════════
# 4. ARIMAX
# ══════════════════════════════════════════════════════════════════════
def train_arimax(train, val, test):
    exog_cols = ['aod550', 'cds_cc_925hPa', 'ads_relative_humidity_pct',
                 'cds_q_925hPa', 'ads_temperature_K']
    scaler_exog = StandardScaler()
    X_tr = scaler_exog.fit_transform(train[exog_cols])
    X_va = scaler_exog.transform(val[exog_cols])
    X_te = scaler_exog.transform(test[exog_cols])
    y_tr = train[TARGET].values

    best_aic, best_order = np.inf, (1, 0, 1)
    for p in range(0, 3):
        for d in [0, 1]:
            for q in range(0, 3):
                try:
                    m = SARIMAX(y_tr, exog=X_tr, order=(p,d,q),
                                seasonal_order=(1,0,1,12),
                                enforce_stationarity=False,
                                enforce_invertibility=False).fit(disp=False)
                    if m.aic < best_aic:
                        best_aic, best_order = m.aic, (p,d,q)
                except:
                    pass
    print(f'  [ARIMAX] Best order={best_order}, AIC={best_aic:.2f}')

    model = SARIMAX(y_tr, exog=X_tr, order=best_order,
                    seasonal_order=(1,0,1,12),
                    enforce_stationarity=False,
                    enforce_invertibility=False).fit(disp=False)

    # Val forecast
    pred_val = model.forecast(steps=len(val), exog=X_va)
    # Re-fit on train+val, forecast test
    y_tv = pd.concat([train, val])[TARGET].values
    X_tv = scaler_exog.fit_transform(pd.concat([train, val])[exog_cols])
    X_te2 = scaler_exog.transform(test[exog_cols])
    model2 = SARIMAX(y_tv, exog=X_tv, order=best_order,
                     seasonal_order=(1,0,1,12),
                     enforce_stationarity=False,
                     enforce_invertibility=False).fit(disp=False)
    pred_test = model2.forecast(steps=len(test), exog=X_te2)

    m_val  = metrics(val[TARGET],  pred_val,  'ARIMAX-Val')
    m_test = metrics(test[TARGET], pred_test, 'ARIMAX-Test')
    model2.save(os.path.join(MODELS, 'arimax_model.pkl'))
    return pred_val, pred_test, m_val, m_test, model2, scaler_exog


# ══════════════════════════════════════════════════════════════════════
# 5. PROPHET
# ══════════════════════════════════════════════════════════════════════
def train_prophet(train, val, test):
    exog_cols = ['aod550', 'cds_cc_925hPa', 'ads_relative_humidity_pct',
                 'cds_q_925hPa', 'ads_temperature_K']
    scaler_p = StandardScaler()
    # Fit scaler on train only
    scaler_p.fit(train[exog_cols])

    def make_prophet_df(df_in):
        d = pd.DataFrame({'ds': df_in['date'], 'y': df_in[TARGET]})
        scaled = pd.DataFrame(scaler_p.transform(df_in[exog_cols]),
                               columns=exog_cols, index=df_in.index)
        return pd.concat([d.reset_index(drop=True), scaled.reset_index(drop=True)], axis=1)

    tr_p = make_prophet_df(train)
    va_p = make_prophet_df(val)
    te_p = make_prophet_df(test)
    all_p = make_prophet_df(pd.concat([train, val]))

    model = Prophet(
        yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False,
        seasonality_mode='additive',
        changepoint_prior_scale=0.1,
        seasonality_prior_scale=10.0,
    )
    for col in exog_cols:
        model.add_regressor(col)

    model.fit(tr_p[['ds','y'] + exog_cols])
    pred_val  = model.predict(va_p[['ds'] + exog_cols])['yhat'].values
    m_val = metrics(val[TARGET], pred_val, 'Prophet-Val')

    # Refit on train+val, forecast test
    model2 = Prophet(
        yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False,
        seasonality_mode='additive',
        changepoint_prior_scale=0.1, seasonality_prior_scale=10.0,
    )
    for col in exog_cols:
        model2.add_regressor(col)
    model2.fit(all_p[['ds','y'] + exog_cols])
    pred_test = model2.predict(te_p[['ds'] + exog_cols])['yhat'].values
    m_test = metrics(test[TARGET], pred_test, 'Prophet-Test')

    joblib.dump({'model': model2, 'scaler': scaler_p, 'exog_cols': exog_cols},
                os.path.join(MODELS, 'prophet.pkl'))
    return pred_val, pred_test, m_val, m_test, model2, scaler_p


# ══════════════════════════════════════════════════════════════════════
# 6. WEIGHTED ENSEMBLE
# ══════════════════════════════════════════════════════════════════════
def build_ensemble(val_preds_dict, test_preds_dict, val_true, test_true):
    """Weight models by inverse val RMSE."""
    rmse_vals = {k: np.sqrt(mean_squared_error(val_true[:len(v)], v))
                 for k, v in val_preds_dict.items()}
    weights_raw = {k: 1.0 / (r + 1e-8) for k, r in rmse_vals.items()}
    total_w = sum(weights_raw.values())
    weights = {k: v / total_w for k, v in weights_raw.items()}
    print(f'  [Ensemble] Weights: {[(k,round(w,3)) for k,w in weights.items()]}')

    # Align lengths (use min length for safety)
    min_val  = min(len(v) for v in val_preds_dict.values())
    min_test = min(len(v) for v in test_preds_dict.values())
    ens_val  = sum(weights[k] * val_preds_dict[k][:min_val]   for k in weights)
    ens_test = sum(weights[k] * test_preds_dict[k][:min_test] for k in weights)

    m_val  = metrics(val_true[:min_val],   ens_val,  'Ensemble-Val')
    m_test = metrics(test_true[:min_test], ens_test, 'Ensemble-Test')
    return ens_val, ens_test, m_val, m_test, weights


# ══════════════════════════════════════════════════════════════════════
# VISUALIZATIONS
# ══════════════════════════════════════════════════════════════════════
def plot_forecast_comparison(df, train, val, test, preds_test):
    """Multi-model forecast comparison on test set."""
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.fill_between(train['date'], train[TARGET], alpha=0.08, color='gray', label='Train period')
    ax.fill_between(val['date'],   val[TARGET],   alpha=0.12, color='#FDAE61', label='Val period')
    ax.fill_between(test['date'],  test[TARGET],  alpha=0.08, color='#A6D96A', label='Test period')
    ax.plot(df['date'], df[TARGET], color=MODEL_COLORS['Observed'], lw=2,
            label='Observed SSRD', zorder=8)

    lss = ['-','--','-.',':',(0,(3,1,1,1)),'-','--','-.']
    for i, (name, pred) in enumerate(preds_test.items()):
        dates = test['date'].values[-len(pred):]
        ax.plot(dates, pred, color=MODEL_COLORS.get(name,'k'),
                lw=1.8, ls=lss[i%len(lss)], label=name, alpha=0.9, zorder=7)

    ax.set_ylabel('SSRD (W/m²)')
    ax.set_title('ML01 — Multi-Model Forecast vs Observed SSRD (2015–2024)\n'
                 'Grey=Train | Orange=Val | Green=Test | All models trained on same splits',
                 fontweight='bold', fontsize=11)
    ax.legend(ncol=3, framealpha=0.9, fontsize=8.5)
    ax.set_xlim(df['date'].min(), df['date'].max())
    out = os.path.join(FIGS, 'ml01_forecast_comparison.png')
    save_figure(fig, out, dpi=150)
    print(f'  [Plot] Saved: {out}')
    return out


def plot_metrics_comparison(all_metrics_test):
    df_m = pd.DataFrame(all_metrics_test).set_index('model')
    fig = plt.figure(figsize=(14, 7))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.5, wspace=0.38)

    metric_pairs = [
        ('RMSE', '(a) RMSE (lower = better)', C_SSRD),
        ('MAE',  '(b) MAE (lower = better)',  '#762A83'),
        ('R2',   '(c) R² (higher = better)',  '#1A9850'),
        ('MAPE', '(d) MAPE % (lower = better)','#E05A2B'),
    ]
    for i, (metric, title, color) in enumerate(metric_pairs):
        ax = fig.add_subplot(gs[i//2, i%2])
        vals = df_m[metric].sort_values(ascending=(metric != 'R2'))
        colors = [color if v == vals.min() or (metric=='R2' and v==vals.max())
                  else '#CCCCCC' for v in vals]
        bars = ax.barh(vals.index, vals.values, color=colors, alpha=0.8)
        ax.set_xlabel(metric)
        ax.set_title(title, fontweight='bold', fontsize=10)
        for bar, v in zip(bars, vals.values):
            ax.text(bar.get_width() + vals.max()*0.01, bar.get_y()+bar.get_height()/2,
                    f'{v:.3f}', va='center', fontsize=8)

    fig.suptitle('ML02 — Model Performance Comparison (Test Set)\nHighlighted bar = best performer',
                 fontsize=11, fontweight='bold')
    out = os.path.join(FIGS, 'ml02_metrics_comparison.png')
    save_figure(fig, out, dpi=150)
    print(f'  [Plot] Saved: {out}')
    return out


def plot_residual_analysis(test, preds_test):
    best_name = min(preds_test, key=lambda k: np.sqrt(mean_squared_error(
        test[TARGET].values[-len(preds_test[k]):], preds_test[k])))
    pred = preds_test[best_name]
    true = test[TARGET].values[-len(pred):]
    resid = true - pred

    fig = plt.figure(figsize=(14, 7))
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.5, wspace=0.4)

    ax1 = fig.add_subplot(gs[0, :2])
    ax1.plot(test['date'].values[-len(pred):], resid, color='#D73027', lw=1.5)
    ax1.fill_between(test['date'].values[-len(pred):], resid, 0,
                     where=resid>0, color='#D73027', alpha=0.3)
    ax1.fill_between(test['date'].values[-len(pred):], resid, 0,
                     where=resid<0, color='#4575B4', alpha=0.3)
    ax1.axhline(0, color='k', lw=0.8)
    ax1.set_ylabel('Residual (W/m²)')
    ax1.set_title(f'(a) Residuals over Time — {best_name}', fontweight='bold')

    ax2 = fig.add_subplot(gs[0, 2])
    ax2.hist(resid, bins=12, color='#762A83', alpha=0.75, edgecolor='white')
    ax2.set_xlabel('Residual (W/m²)'); ax2.set_ylabel('Count')
    ax2.set_title('(b) Residual Distribution', fontweight='bold')
    ax2.axvline(0, color='k', lw=1)

    ax3 = fig.add_subplot(gs[1, 0])
    ax3.scatter(pred, resid, color='#E05A2B', s=50, alpha=0.7, edgecolors='white')
    ax3.axhline(0, color='k', lw=0.8)
    ax3.set_xlabel('Predicted (W/m²)'); ax3.set_ylabel('Residual')
    ax3.set_title('(c) Residual vs Predicted', fontweight='bold')

    ax4 = fig.add_subplot(gs[1, 1])
    sm.qqplot(resid, line='s', ax=ax4, alpha=0.7, markersize=5)
    ax4.set_title('(d) Q-Q Plot (normality check)', fontweight='bold')

    ax5 = fig.add_subplot(gs[1, 2])
    ax5.scatter(true, pred, color='#2166AC', s=50, alpha=0.75, edgecolors='white')
    lo, hi = min(true.min(), pred.min()), max(true.max(), pred.max())
    ax5.plot([lo,hi],[lo,hi],'k--',lw=1.5, label='Perfect fit')
    r2 = r2_score(true, pred)
    ax5.set_xlabel('Observed (W/m²)'); ax5.set_ylabel('Predicted (W/m²)')
    ax5.set_title(f'(e) Observed vs Predicted (R²={r2:.3f})', fontweight='bold')
    ax5.legend()

    fig.suptitle(f'ML03 — Residual Diagnostics: {best_name} (Best Model on Test Set)',
                 fontsize=11, fontweight='bold')
    out = os.path.join(FIGS, 'ml03_residual_analysis.png')
    save_figure(fig, out, dpi=150)
    print(f'  [Plot] Saved: {out}')
    return out


def plot_feature_importance(rf_fi, xgb_fi):
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for ax, (fi, title, color) in zip(axes, [
        (rf_fi.head(10),  'Random Forest',  '#E05A2B'),
        (xgb_fi.head(10), 'XGBoost',       '#FC8D59'),
    ]):
        ax.barh(fi['feature'][::-1], fi['importance'][::-1], color=color, alpha=0.8)
        ax.set_xlabel('Feature Importance Score')
        ax.set_title(f'(a/b) {title} Feature Importance\nTop 10 features', fontweight='bold')

    fig.suptitle('ML04 — Feature Importance: Random Forest vs XGBoost\n'
                 'Measures relative contribution of each predictor to SSRD forecast accuracy',
                 fontsize=11, fontweight='bold')
    out = os.path.join(FIGS, 'ml04_feature_importance.png')
    save_figure(fig, out, dpi=150)
    print(f'  [Plot] Saved: {out}')
    return out


def plot_taylor_diagram(test, preds_test):
    """Taylor diagram: compare model vs observed statistics."""
    true = test[TARGET].values
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    ax.set_thetamax(90)
    ax.set_theta_zero_location('N')
    ax.set_theta_direction(-1)

    std_obs = np.std(true, ddof=1)
    # Correlation circles at angles
    for r_val in [0.3, 0.5, 0.7, 0.9, 0.95, 0.99]:
        angle = np.arccos(r_val)
        ax.plot([0, angle], [0, max(2.0*std_obs, 1)], color='gray',
                lw=0.6, alpha=0.4)
        ax.text(angle, max(2.0*std_obs,1)*0.95, f'r={r_val}',
                ha='center', fontsize=7, color='gray')

    # RMS contours
    angles = np.linspace(0, np.pi/2, 100)
    for rms in [10, 20, 30, 40]:
        r_vals = np.sqrt(std_obs**2 + rms**2 - 2*std_obs*rms*np.cos(angles))
        ax.plot(angles, np.full_like(angles, rms), color='gray',
                lw=0.5, ls=':', alpha=0.3)

    ax.plot(0, std_obs, 'k*', ms=14, label='Observed', zorder=10)
    ax.annotate('OBS', (0, std_obs), fontsize=8, ha='center')

    for name, pred in preds_test.items():
        aligned_true = true[-len(pred):]
        aligned_pred = pred
        r, _ = stats.pearsonr(aligned_true, aligned_pred)
        std_pred = np.std(aligned_pred, ddof=1)
        angle = np.arccos(np.clip(r, -1, 1))
        ax.plot(angle, std_pred, 'o', ms=9,
                color=MODEL_COLORS.get(name,'k'), label=name, alpha=0.9)
        ax.annotate(name[:4], (angle, std_pred), fontsize=7)

    ax.set_title('ML05 — Taylor Diagram: Model vs Observed SSRD Statistics\n'
                 'Distance from OBS = RMSE; Angle = Pearson r; Radius = σ',
                 fontweight='bold', fontsize=10, pad=18)
    ax.legend(loc='upper right', bbox_to_anchor=(1.45, 1.0), fontsize=8, framealpha=0.9)
    out = os.path.join(FIGS, 'ml05_taylor_diagram.png')
    save_figure(fig, out, dpi=150)
    print(f'  [Plot] Saved: {out}')
    return out





def plot_season_forecast_error(test, preds_test):
    """Error breakdown by season."""
    season_map = {1:'DJF',2:'DJF',3:'MAM',4:'MAM',5:'MAM',
                  6:'JJA',7:'JJA',8:'JJA',9:'SON',10:'SON',11:'SON',12:'DJF'}
    test_s = test.copy()
    test_s['season'] = pd.to_datetime(test_s['date']).dt.month.map(season_map)
    seasons = ['DJF','MAM','JJA','SON']

    n_models = len(preds_test)
    fig, axes = plt.subplots(1, n_models, figsize=(4*n_models, 5), sharey=True)
    if n_models == 1:
        axes = [axes]

    for ax, (name, pred) in zip(axes, preds_test.items()):
        true = test_s[TARGET].values[-len(pred):]
        s    = test_s['season'].values[-len(pred):]
        mae_s = []
        for season in seasons:
            mask = s == season
            if mask.sum() > 0:
                mae_s.append(mean_absolute_error(true[mask], pred[mask]))
            else:
                mae_s.append(np.nan)
        colors = ['#91BFDB','#FC8D59','#1A9850','#D9BF0D']
        ax.bar(seasons, mae_s, color=colors, alpha=0.8, edgecolor='white', width=0.6)
        ax.set_title(name, fontweight='bold', fontsize=9)
        ax.set_xlabel('Season')
        if ax == axes[0]:
            ax.set_ylabel('MAE (W/m²)')

    fig.suptitle('ML07 — Seasonal MAE Breakdown by Model (Test Set)\n'
                 'Identifies which seasons each model struggles with most',
                 fontsize=11, fontweight='bold')
    out = os.path.join(FIGS, 'ml07_seasonal_error.png')
    save_figure(fig, out, dpi=150)
    print(f'  [Plot] Saved: {out}')
    return out


# ══════════════════════════════════════════════════════════════════════
# SAVE METRICS TABLE
# ══════════════════════════════════════════════════════════════════════
def save_metrics_table(all_metrics_val, all_metrics_test):
    df_val  = pd.DataFrame(all_metrics_val).rename(
        columns={c:f'Val_{c}' for c in ['MAE','RMSE','R2','MAPE','Bias']})
    df_test = pd.DataFrame(all_metrics_test).rename(
        columns={c:f'Test_{c}' for c in ['MAE','RMSE','R2','MAPE','Bias']})
    df = df_val.merge(df_test[['model']+[c for c in df_test if c.startswith('Test_')]],
                      on='model')
    df.to_csv(os.path.join(TABS, 'model_metrics.csv'), index=False)
    print(f'  [Metrics] Saved to {TABS}/model_metrics.csv')
    return df


# ══════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════
def main():
    print('=' * 60)
    print('ML MODELING PIPELINE')
    print('=' * 60)

    df, train, val, test = load_and_prepare()
    all_val_metrics, all_test_metrics = [], []
    val_preds, test_preds = {}, {}

    print('\n[1] Ridge Regression (baseline)')
    rv, rt, mv, mt, ridge_m, ridge_s = train_ridge(train, val, test)
    val_preds['Ridge']  = rv; test_preds['Ridge']  = rt
    all_val_metrics.append(mv); all_test_metrics.append(mt)

    print('\n[2] Random Forest')
    rv, rt, mv, mt, rf_m, rf_s, rf_fi = train_rf(train, val, test)
    val_preds['RandomForest']  = rv; test_preds['RandomForest']  = rt
    all_val_metrics.append(mv); all_test_metrics.append(mt)

    print('\n[3] XGBoost')
    rv, rt, mv, mt, xgb_m, xgb_s, xgb_fi = train_xgb(train, val, test)
    val_preds['XGBoost']  = rv; test_preds['XGBoost']  = rt
    all_val_metrics.append(mv); all_test_metrics.append(mt)

    print('\n[4] ARIMAX')
    rv, rt, mv, mt, arimax_m, arimax_s = train_arimax(train, val, test)
    val_preds['ARIMAX']  = rv; test_preds['ARIMAX']  = rt
    all_val_metrics.append(mv); all_test_metrics.append(mt)

    print('\n[5] Prophet')
    exog_cols = ['aod550', 'cds_cc_925hPa', 'ads_relative_humidity_pct',
                 'cds_q_925hPa', 'ads_temperature_K']
    rv, rt, mv, mt, prophet_m, prophet_s = train_prophet(train, val, test)
    val_preds['Prophet']  = rv; test_preds['Prophet']  = rt
    all_val_metrics.append(mv); all_test_metrics.append(mt)

    print('\n[6] Weighted Ensemble')
    ens_v, ens_t, mv, mt, weights = build_ensemble(
        val_preds, test_preds, val[TARGET].values, test[TARGET].values)
    val_preds['Ensemble']  = ens_v; test_preds['Ensemble']  = ens_t
    all_val_metrics.append(mv); all_test_metrics.append(mt)

    print('\n[Saving metrics]')
    df_metrics = save_metrics_table(all_val_metrics, all_test_metrics)
    with open(os.path.join(MODELS, 'ensemble_weights.json'), 'w') as f:
        json.dump(weights, f, indent=2)

    print('\n[Generating plots]')
    plot_forecast_comparison(df, train, val, test, test_preds)
    plot_metrics_comparison(all_test_metrics)
    plot_residual_analysis(test, test_preds)
    plot_feature_importance(rf_fi, xgb_fi)
    plot_taylor_diagram(test, test_preds)
    plot_season_forecast_error(test, test_preds)

    print('\n✓ ML pipeline complete.')
    print('\nFinal test metrics:')
    print(df_metrics[['model','Test_RMSE','Test_MAE','Test_R2','Test_MAPE']].to_string(index=False))
    return df_metrics


if __name__ == '__main__':
    main()
