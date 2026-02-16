from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd


LEAK_COLS = {
    "return_fwd_1d", "y",
    "r_fwd_1d_oo", "y_1d",
    "r_fwd_5d_oo", "y_5d",
    "r_oo_1d",
    "entry_open", "exit_open",
}


def add_targets_open_to_open(df: pd.DataFrame, hold_days: int = 5) -> pd.DataFrame:
    """
    Creates:
      r_oo_1d      = Open[t+1]/Open[t] - 1
      r_fwd_5d_oo  = Open[t+1+hold_days]/Open[t+1] - 1
      y_5d         = 1 if r_fwd_5d_oo > 0 else 0

    Label is aligned to info available by close of day t (trade starts next open).
    """
    df = df.copy()
    df["r_oo_1d"] = df["Open"].shift(-1) / df["Open"] - 1
    df["r_fwd_5d_oo"] = df["Open"].shift(-(1 + hold_days)) / df["Open"].shift(-1) - 1
    df["y_5d"] = (df["r_fwd_5d_oo"] > 0).astype(int)
    return df


def add_technical_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """
    Technical features similar to your notebook.
    Shifts are applied where needed to avoid peeking into the future.
    """
    df = df.copy()

    # Returns / vol
    df["ret_1d"] = df["Close"].pct_change()
    df["ret_lag1"] = df["ret_1d"].shift(1)
    df["ret_lag5"] = df["Close"].pct_change(5).shift(1)
    df["ret_lag20"] = df["Close"].pct_change(20).shift(1)
    df["ret_lag60"] = df["Close"].pct_change(60).shift(1)

    df["vol10"] = df["ret_1d"].rolling(10).std()
    df["vol20"] = df["ret_1d"].rolling(20).std()
    df["vol_ratio_10_20"] = df["vol10"] / df["vol20"]

    # Gap + intraday + range
    df["ret_gap"] = df["Open"] / df["Close"].shift(1) - 1
    df["ret_intraday"] = df["Close"] / df["Open"] - 1
    df["hl_range"] = (df["High"] - df["Low"]) / df["Open"]

    # ATR14
    prev_close = df["Close"].shift(1)
    tr1 = df["High"] - df["Low"]
    tr2 = (df["High"] - prev_close).abs()
    tr3 = (df["Low"] - prev_close).abs()
    df["true_range"] = np.maximum(tr1, np.maximum(tr2, tr3))
    df["atr14"] = df["true_range"].rolling(14).mean()

    # Volume z-score
    vol = df["Volume"].replace(0, np.nan)
    df["vol_log"] = np.log(vol)
    df["vol_z20"] = (df["vol_log"] - df["vol_log"].rolling(20).mean()) / df["vol_log"].rolling(20).std()

    # MA gaps
    px = df["Close"].astype(float)
    ma20 = px.rolling(20).mean()
    ma60 = px.rolling(60).mean()
    df["ma20_ma60_gap"] = ((ma20 - ma60) / ma60).shift(1)

    features = [
        "ret_1d", "ret_lag1", "ret_lag5", "ret_lag20", "ret_lag60",
        "vol10", "vol_ratio_10_20", "vol_z20",
        "ma20_ma60_gap",
        "ret_gap", "ret_intraday", "hl_range", "atr14",
    ]
    return df, features


def _signed_log1p(x: pd.Series) -> pd.Series:
    return np.sign(x) * np.log1p(np.abs(x))


def clean_features_past_only(
    df: pd.DataFrame,
    feature_cols: List[str],
    heavy_tail_kurtosis: float = 10.0,
    clip_window: int = 252,
    q_low: float = 0.01,
    q_high: float = 0.99,
) -> pd.DataFrame:
    """
    Time-safe cleaning:
      - ffill
      - expanding median impute (shifted by 1)
      - signed log transform for heavy tails
      - rolling quantile clip (shifted by 1) + expanding fallback
    """
    if any(c in LEAK_COLS for c in feature_cols):
        bad = sorted(set(feature_cols) & LEAK_COLS)
        raise ValueError(f"Leakage columns found in features: {bad}")

    df = df.copy().sort_index()
    df = df.replace([np.inf, -np.inf], np.nan)

    # Past-only impute
    df[feature_cols] = df[feature_cols].ffill()
    exp_med = df[feature_cols].expanding(min_periods=30).median().shift(1)
    df[feature_cols] = df[feature_cols].fillna(exp_med).fillna(0.0)

    # Heavy tail transform (based on in-sample distribution; ok as a heuristic)
    kurt = df[feature_cols].kurtosis(numeric_only=True)
    heavy_cols = kurt[kurt > heavy_tail_kurtosis].index.tolist()
    for c in heavy_cols:
        df[c] = _signed_log1p(df[c])

    # Past-only clipping
    lo = df[feature_cols].rolling(clip_window, min_periods=clip_window // 2).quantile(q_low).shift(1)
    hi = df[feature_cols].rolling(clip_window, min_periods=clip_window // 2).quantile(q_high).shift(1)

    lo2 = df[feature_cols].expanding(min_periods=30).quantile(q_low).shift(1)
    hi2 = df[feature_cols].expanding(min_periods=30).quantile(q_high).shift(1)

    lo = lo.fillna(lo2).fillna(-np.inf)
    hi = hi.fillna(hi2).fillna(+np.inf)

    df[feature_cols] = df[feature_cols].clip(lower=lo, upper=hi, axis=1)
    return df


def build_lr_5d_dataset(df: pd.DataFrame, hold_days: int = 5) -> Tuple[pd.DataFrame, List[str]]:
    """
    One call to produce df_model + feature list for LR SPY 5d target.
    """
    df = add_targets_open_to_open(df, hold_days=hold_days)
    df, features = add_technical_features(df)
    df = clean_features_past_only(df, features)

    # final drop (keep index time order)
    df_model = df.dropna(subset=features + ["y_5d", "r_oo_1d"]).copy()
    return df_model, features

def add_targets_open_to_open_1d(df: pd.DataFrame) -> pd.DataFrame:
    """
    Daily target:
      r_oo_1d      = Open[t+1]/Open[t] - 1     (used for strategy realized returns)
      r_fwd_1d_oo  = Open[t+2]/Open[t+1] - 1   (used for label y_1d at time t)
      y_1d         = 1 if r_fwd_1d_oo > 0 else 0
    """
    df = df.copy()
    df["r_oo_1d"] = df["Open"].shift(-1) / df["Open"] - 1
    df["r_fwd_1d_oo"] = df["Open"].shift(-2) / df["Open"].shift(-1) - 1
    df["y_1d"] = (df["r_fwd_1d_oo"] > 0).astype(int)
    return df


def build_lstm_1d_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Matches your notebook:
    - same technical feature columns
    - time-safe cleaning (ffill, expanding median, heavy-tail log, rolling quantile clip)
    - outputs df_model (indexed by Date) with y_1d, r_oo_1d and cleaned features
    """
    df = add_targets_open_to_open_1d(df)

    # reuse your existing feature creator (it already builds these cols)
    df, _all_features = add_technical_features(df)

    # match notebook feature list
    FEATURES = [
        "ret_lag1", "ret_lag5", "ret_lag20", "ret_lag60",
        "vol10", "ma20_ma60_gap", "ret_gap", "ret_intraday", "hl_range",
        "atr14", "vol_ratio_10_20", "vol_z20",
    ]

    df = clean_features_past_only(df, FEATURES, heavy_tail_kurtosis=10.0, clip_window=252, q_low=0.01, q_high=0.99)
    df_model = df.dropna(subset=FEATURES + ["y_1d", "r_oo_1d"]).copy()
    return df_model, FEATURES

def add_targets_open_to_open_1d_multi(df: pd.DataFrame) -> pd.DataFrame:
    """
    MultiIndex df indexed by (Ticker, Date)
    Creates:
      r_oo_1d      = Open[t+1]/Open[t] - 1
      entry_open   = Open[t+1]
      exit_open    = Open[t+2]
      r_fwd_1d_oo   = exit_open/entry_open - 1
      y_1d         = 1 if r_fwd_1d_oo > 0 else 0
    """
    df = df.copy().sort_index()
    g = df.groupby(level="Ticker", group_keys=False)

    df["r_oo_1d"] = g["Open"].transform(lambda x: x.shift(-1) / x - 1)
    df["entry_open"] = g["Open"].transform(lambda x: x.shift(-1))
    df["exit_open"]  = g["Open"].transform(lambda x: x.shift(-2))
    df["r_fwd_1d_oo"] = df["exit_open"] / df["entry_open"] - 1
    df["y_1d"] = (df["r_fwd_1d_oo"] > 0).astype(int)
    return df


def add_technical_features_multi(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Matches your 5-ticker notebook feature engineering.
    """
    df = df.copy().sort_index()
    g = df.groupby(level="Ticker", group_keys=False)

    # Returns
    df["ret_1d"]    = g["Close"].pct_change()
    df["ret_lag1"]  = g["ret_1d"].shift(1)
    df["ret_lag5"]  = g["Close"].pct_change(5).shift(1)
    df["ret_lag20"] = g["Close"].pct_change(20).shift(1)
    df["ret_lag60"] = g["Close"].pct_change(60).shift(1)

    # Volatility
    df["vol10"] = g["ret_1d"].rolling(10).std().reset_index(level=0, drop=True)
    df["vol20"] = g["ret_1d"].rolling(20).std().reset_index(level=0, drop=True)
    df["vol_ratio_10_20"] = df["vol10"] / df["vol20"]

    # Overnight gap & intraday
    df["ret_gap"] = df["Open"] / g["Close"].shift(1) - 1
    df["ret_intraday"] = df["Close"] / df["Open"] - 1
    df["hl_range"] = (df["High"] - df["Low"]) / df["Open"]

    # ATR14 (normalized by Close like notebook)
    prev_close = g["Close"].shift(1)
    tr1 = df["High"] - df["Low"]
    tr2 = (df["High"] - prev_close).abs()
    tr3 = (df["Low"] - prev_close).abs()
    df["true_range"] = np.maximum(tr1, np.maximum(tr2, tr3))
    df["atr14"] = g["true_range"].rolling(14).mean().reset_index(level=0, drop=True) / df["Close"]

    # Volume z-score
    vol = df["Volume"].replace(0, np.nan)
    df["vol_log"] = np.log(vol)
    roll_mean = g["vol_log"].rolling(20).mean().reset_index(level=0, drop=True)
    roll_std  = g["vol_log"].rolling(20).std().reset_index(level=0, drop=True)
    df["vol_z20"] = (df["vol_log"] - roll_mean) / roll_std

    # Trend
    df["ma20"] = g["Close"].rolling(20).mean().reset_index(level=0, drop=True)
    df["ma60"] = g["Close"].rolling(60).mean().reset_index(level=0, drop=True)
    ma_gap = (df["ma20"] - df["ma60"]) / df["ma60"]
    df["ma20_ma60_gap"] = ma_gap.groupby(level="Ticker").shift(1)

    FEATURES = [
        "ret_lag1", "ret_lag5", "ret_lag20", "ret_lag60",
        "vol10", "ma20_ma60_gap", "ret_gap", "ret_intraday", "hl_range",
        "atr14", "vol_ratio_10_20", "vol_z20"
    ]
    return df, FEATURES


def clean_features_past_only_multi(df: pd.DataFrame, feature_cols: list[str],
                                  window: int = 252, q_low: float = 0.01, q_high: float = 0.99) -> pd.DataFrame:
    """
    Past-only cleaning within each ticker (matches notebook):
    ffill -> expanding median (shifted) -> rolling quantile clip (shifted) with expanding fallback
    """
    df = df.copy().sort_index()
    g = df.groupby(level="Ticker", group_keys=False)

    df[feature_cols] = g[feature_cols].ffill()

    exp_med = g[feature_cols].apply(lambda x: x.expanding(min_periods=30).median().shift(1))
    df[feature_cols] = df[feature_cols].fillna(exp_med).fillna(0.0)

    lo = g[feature_cols].apply(lambda x: x.rolling(window, min_periods=window//2).quantile(q_low).shift(1))
    hi = g[feature_cols].apply(lambda x: x.rolling(window, min_periods=window//2).quantile(q_high).shift(1))

    lo2 = g[feature_cols].apply(lambda x: x.expanding(min_periods=30).quantile(q_low).shift(1))
    hi2 = g[feature_cols].apply(lambda x: x.expanding(min_periods=30).quantile(q_high).shift(1))

    lo = lo.fillna(lo2).fillna(-np.inf)
    hi = hi.fillna(hi2).fillna(+np.inf)

    df[feature_cols] = df[feature_cols].clip(lower=lo, upper=hi)
    return df


def build_lstm_5stocks_dataset(df: pd.DataFrame, rebalance_every: int = 1) -> tuple[pd.DataFrame, list[str]]:
    """
    End-to-end dataset builder for the 5-stock LSTM notebook.
    Returns df_rb (MultiIndex: Ticker, Date) and FEATURES list.
    """
    df = df.copy().sort_index()

    # rebalance flag
    df["pos"] = df.groupby(level="Ticker").cumcount()
    df["rebalance"] = (df["pos"] % rebalance_every == 0)

    df = add_targets_open_to_open_1d_multi(df)
    df, FEATURES = add_technical_features_multi(df)
    df = clean_features_past_only_multi(df, FEATURES)

    LABEL_COL = "y_1d"
    RET_COL = "r_oo_1d"

    df_model = df.dropna(subset=FEATURES + [LABEL_COL, RET_COL]).copy()
    df_rb = df_model[df_model["rebalance"]].copy()
    return df_rb, FEATURES
