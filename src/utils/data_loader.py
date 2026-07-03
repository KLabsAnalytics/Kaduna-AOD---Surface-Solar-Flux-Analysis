"""Shared data loading and feature engineering utilities."""
import pandas as pd
import numpy as np
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SEASON_MAP = {1:"DJF",2:"DJF",3:"MAM",4:"MAM",5:"MAM",
              6:"JJA",7:"JJA",8:"JJA",9:"SON",10:"SON",11:"SON",12:"DJF"}

def load_combined(path: str = None) -> pd.DataFrame:
    if path is None:
        path = os.path.join(ROOT, "data","processed","combined_cleaned_dataset.csv")
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["year"]      = df["date"].dt.year
    df["month"]     = df["date"].dt.month
    df["season"]    = df["month"].map(SEASON_MAP)
    df["sin_month"] = np.sin(2*np.pi*df["month"]/12)
    df["cos_month"] = np.cos(2*np.pi*df["month"]/12)
    df["month_idx"] = np.arange(len(df))
    return df

def temporal_split(df, train_end="2021-12-31", val_end="2022-12-31"):
    train = df[df["date"] <= train_end].copy()
    val   = df[(df["date"] > train_end) & (df["date"] <= val_end)].copy()
    test  = df[df["date"] > val_end].copy()
    return train, val, test
