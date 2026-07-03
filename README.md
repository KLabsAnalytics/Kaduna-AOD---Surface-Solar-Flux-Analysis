# Kaduna AOD \& Surface Solar Flux Analysis

## Atmospheric Data Science Project

A full-stack atmospheric data science project analysing the relationship between
**Aerosol Optical Depth (AOD 550 nm)** and **Surface Solar Flux (SSRD)** over
the Kaduna metropolitan region, Nigeria, using CAMS EAC4 and ERA5 reanalysis
data for the period **January 2015 – December 2024**.

\---

## Project Structure

```
kaduna-aod-solar/
├── data/
│   └── processed/            # Processed dataset ready for modeling
├── src/
│   ├── models/               # ML pipeline (Ridge, RF, XGBoost, ARIMAX, Prophet, Ensemble)
│   ├── stats/                # Statistical analysis (STL, MK, CCF, regression)
│   └── utils/                # Shared utilities (data loader, feature engineering)
├── outputs/
│   ├── figures/              # Generated PNG figures (statistical + ML)
│   ├── models/               # Saved model artifacts (.pkl, .json)
│   └── tables/               # CSV result tables
├── streamlit\_app/
│   ├── components/           # Reusable UI components
│   ├── page\_modules/         # Individual dashboard pages
│   ├── app.py                # Interactive Streamlit dashboard entry point
│   └── theme.py              # UI theme configurations
├── tests/                    # Unit tests
├── requirements.txt          # Python dependencies
├── .gitignore                # Git ignore rules
└── README.md                 # Project documentation
```

\---

## Quickstart

### 1\. Install dependencies

```bash
python -m venv .venv
# Windows
.venv\\Scripts\\activate
# Linux/macOS
source .venv/bin/activate

pip install -r requirements.txt
```

### 2\. Run Statistical Analysis

```bash
python src/stats/statistical\_analysis.py
```

### 3\. Run Machine Learning Pipeline

```bash
python src/models/ml\_pipeline.py
```

### 4\. Launch Streamlit Dashboard

```bash
# Using the provided batch script (Windows)
run\_app.bat

# Or using the Streamlit CLI directly
streamlit run streamlit\_app/app.py
```

\---

## Data Sources

|Dataset|Source|Variables|Period|
|-|-|-|-|
|CAMS EAC4 aerosol species|ADS (Copernicus)|Dust bins 1-3, BC, OM, Sulphate|2015-2024|
|AOD 550 nm|ADS / CAMS|Aerosol Optical Depth|2014-2025|
|ERA5 Pressure Levels|CDS (Copernicus)|T, RH, cloud, wind, geopotential|2015-2025|
|ERA5 Surface Solar Radiation|CDS (Copernicus)|SSRD, SSRDC (J/m²)|2014-2024|

\---

## Key Results

|Test|Variable|Result|Significance|
|-|-|-|-|
|Mann-Kendall|AOD|τ=−0.549, Decreasing|\*\*\* p<0.001|
|Mann-Kendall|SSRD|τ=+0.349, Increasing|\*\*\* p<0.001|
|Theil-Sen slope|AOD|−0.098/decade|—|
|Theil-Sen slope|SSRD|+9.92 W/m²/decade|—|
|Pearson r|AOD anom vs SSRD anom|+0.032|ns p=0.73|
|Partial r (ctrl cloud)|AOD vs SSRD|+0.029|ns p=0.75|

### Best ML Model: **Prophet**

|Metric|Validation|Test (2023-2024)|
|-|-|-|
|RMSE|10.977 W/m²|**6.559 W/m²**|
|MAE|8.757 W/m²|**5.435 W/m²**|
|R²|0.912|**0.962**|
|MAPE|4.06%|**2.37%**|

\---

## Deployment (Streamlit Cloud)

This project is configured to run smoothly on Streamlit Community Cloud.

1. Push this repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io).
3. Connect your GitHub repo.
4. Set **Main file path** to `streamlit\_app/app.py`.
5. Click **Deploy**.

\---

## Authors \& Context

* **Region**: Kaduna Metropolitan Area, Nigeria (\~10.5°N, 7.4°E)
* **Framework**: Python 3.12 · scikit-learn · Prophet · statsmodels · Streamlit
* **Authors: KLabAnalytics**

