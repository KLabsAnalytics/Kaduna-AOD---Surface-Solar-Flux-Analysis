"""Shared configuration constants."""
import os

BASE_DIR    = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
DATA_RAW    = os.path.join(BASE_DIR, 'data', 'raw')
DATA_PROC   = os.path.join(BASE_DIR, 'data', 'processed')
FIGS_DIR    = os.path.join(BASE_DIR, 'outputs', 'figures')
MODELS_DIR  = os.path.join(BASE_DIR, 'outputs', 'models')
TABLES_DIR  = os.path.join(BASE_DIR, 'outputs', 'tables')
REPORTS_DIR = os.path.join(BASE_DIR, 'outputs', 'reports')

TARGET      = 'ssrd_Wm2'
SEED        = 42
TRAIN_END   = '2021-12-31'
VAL_END     = '2022-12-31'

FEATURE_COLS = [
    'aod550', 'cds_cc_925hPa', 'ads_relative_humidity_pct',
    'ads_temperature_K', 'cds_u_925hPa', 'cds_v_925hPa',
    'cds_q_925hPa', 'cds_r_925hPa',
    'ads_aermr04_dust_bin1', 'ads_aermr05_dust_bin2', 'ads_aermr06_dust_bin3',
    'sin_month', 'cos_month',
]

SEASON_MAP = {1:'DJF',2:'DJF',3:'MAM',4:'MAM',5:'MAM',
              6:'JJA',7:'JJA',8:'JJA',9:'SON',10:'SON',11:'SON',12:'DJF'}
