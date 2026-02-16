from __future__ import annotations
import pandas as pd
from typing import Tuple


def time_train_test_split(df: pd.DataFrame, test_frac: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df = df.sort_index()
    split = int(len(df) * (1 - test_frac))
    return df.iloc[:split].copy(), df.iloc[split:].copy()

def time_train_val_test_split(df: pd.DataFrame, test_frac: float, val_frac: float):
    """
    Split df by time order:
    - test is last test_frac
    - val is last val_frac of trainval
    """
    df = df.sort_index()
    split_test = int(len(df) * (1 - test_frac))
    trainval = df.iloc[:split_test].copy()
    test = df.iloc[split_test:].copy()

    split_val = int(len(trainval) * (1 - val_frac))
    subtrain = trainval.iloc[:split_val].copy()
    val = trainval.iloc[split_val:].copy()
    return subtrain, val, test

def multiindex_time_split_by_date(df: pd.DataFrame, test_frac: float = 0.2, val_frac: float = 0.2,
                                  date_level: str = "Date"):
    """
    MultiIndex (Ticker, Date) split using a shared date cutoff for all tickers (matches notebook).
    """
    df = df.sort_index()
    all_dates = df.index.get_level_values(date_level).unique().sort_values()

    cut_date = all_dates[int(len(all_dates) * (1 - test_frac))]
    trainval = df[df.index.get_level_values(date_level) <= cut_date].copy()
    test = df[df.index.get_level_values(date_level) > cut_date].copy()

    tv_dates = trainval.index.get_level_values(date_level).unique().sort_values()
    val_cut = tv_dates[int(len(tv_dates) * (1 - val_frac))]

    subtrain = trainval[trainval.index.get_level_values(date_level) <= val_cut].copy()
    val = trainval[trainval.index.get_level_values(date_level) > val_cut].copy()
    return subtrain, val, test
