from __future__ import annotations
import numpy as np
import pandas as pd


def prob_to_weight(p: float, delta: float = 0.02) -> float:
    """
    Long-only mapping p -> w in [0, 1] with dead zone above 0.5.
    If p <= 0.5 + delta => w = 0
    Else scale linearly to 1 at p=1.
    """
    if p is None or np.isnan(p):
        return np.nan
    p = float(np.clip(p, 1e-6, 1 - 1e-6))

    thr = 0.5 + delta
    if p <= thr:
        return 0.0

    w = (p - thr) / (0.5 - delta)
    return float(np.clip(w, 0.0, 1.0))

def prob_to_weight_sigmoid(p: float, delta: float = 0.005, k: float = 12.0, w_floor: float = 0.0) -> float:
    if p is None or np.isnan(p):
        return np.nan
    p = float(np.clip(p, 1e-6, 1 - 1e-6))
    thr = 0.5 + delta
    z = k * (p - thr)
    s = 1.0 / (1.0 + np.exp(-z))
    w = w_floor + (1.0 - w_floor) * s
    return float(np.clip(w, 0.0, 1.0))

def build_weights_daily(
    df: pd.DataFrame,
    p_col: str = "p_up",
    delta: float = 0.02,
    eps: float = 0.02,
    sizing: str = "linear",
    k: float = 12.0,
    w_floor: float = 0.0,
) -> pd.Series:
    w_dec = np.zeros(len(df), dtype=float)
    w_prev = 0.0

    for i, p in enumerate(df[p_col].values):
        if sizing == "sigmoid":
            w_target = prob_to_weight_sigmoid(float(p), delta=delta, k=k, w_floor=w_floor)
        else:
            w_target = prob_to_weight(float(p), delta=delta)

        if np.isnan(w_target):
            w_target = w_prev

        if abs(w_target - w_prev) >= eps:
            w_prev = w_target
        w_dec[i] = w_prev

    return pd.Series(w_dec, index=df.index, name="w_decision")

def backtest_daily(
    df: pd.DataFrame,
    r_col: str = "r_oo_1d",
    p_col: str = "p_up",
    delta: float = 0.02,
    eps: float = 0.02,
    tc: float = 0.0003,
    rf_annual: float = 0.04,
    apply_exec_shift: int = 1,
    include_bh_entry_cost: bool = True,
    sizing: str = "linear",
    k: float = 12.0,
    w_floor: float = 0.0,   
    ) -> pd.DataFrame:
    """
    Daily rebalance backtest.
    r_col: daily open->open return
    p_col: daily probability signal
    apply_exec_shift=1 means: signal today executes at next open.
    """
    df = df.copy().sort_index()

    rf_daily = (1.0 + rf_annual) ** (1.0 / 252.0) - 1.0

    df["w_decision"] = build_weights_daily(
    df, p_col=p_col, delta=delta, eps=eps, sizing=sizing, k=k, w_floor=w_floor
    )

    df["w_exec"] = df["w_decision"].shift(apply_exec_shift).fillna(0.0)

    w_const = float(df["w_exec"].mean())
    df["w_const"] = w_const

    df["w_base_ret"] = w_const * df[r_col] + (1.0 - w_const) * rf_daily

    # optional: one-time entry cost on the SPY portion only
    if include_bh_entry_cost and len(df) > 0:
        df.iloc[0, df.columns.get_loc("w_base_ret")] = df.iloc[0]["w_base_ret"] - tc * w_const

    df["w_base_equity"] = (1.0 + df["w_base_ret"]).cumprod()

    df["dw"] = df["w_exec"].diff().abs().fillna(df["w_exec"].abs())
    df["tc_cost"] = tc * df["dw"]

    df["strat_ret"] = df["w_exec"] * df[r_col] + (1.0 - df["w_exec"]) * rf_daily - df["tc_cost"]

    df["bh_ret"] = df[r_col].copy()
    if include_bh_entry_cost and len(df) > 0:
        df.iloc[0, df.columns.get_loc("bh_ret")] = df.iloc[0][r_col] - tc

    df["strat_equity"] = (1.0 + df["strat_ret"]).cumprod()
    df["bh_equity"] = (1.0 + df["bh_ret"]).cumprod()

    return df
