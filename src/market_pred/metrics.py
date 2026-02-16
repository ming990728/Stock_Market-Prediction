from __future__ import annotations
import numpy as np
import pandas as pd


def perf_summary(df_bt: pd.DataFrame, rf_annual: float = 0.04) -> dict:
    rf_daily = (1.0 + rf_annual) ** (1.0 / 252.0) - 1.0

    def stats(rets: pd.Series):
        rets = rets.dropna()
        n = len(rets)

        equity = (1.0 + rets).prod()
        total_return = equity - 1.0
        cagr = equity ** (252.0 / n) - 1.0

        excess = rets - rf_daily
        vol = excess.std(ddof=1)
        sharpe = np.sqrt(252.0) * excess.mean() / vol if vol > 0 else np.nan

        curve = (1.0 + rets).cumprod()
        max_dd = (curve / curve.cummax() - 1.0).min()

        return {
            "n_days": int(n),
            "total_return": float(total_return),
            "cagr": float(cagr),
            "sharpe": float(sharpe),
            "max_drawdown": float(max_dd),
        }

    out = {
        "strategy": stats(df_bt["strat_ret"]),
        "buy_hold": stats(df_bt["bh_ret"]),
        "avg_weight": float(df_bt["w_exec"].mean()),
        "turnover_sum_abs_dw": float(df_bt["dw"].sum()),
        "trades_count": int((df_bt["dw"] > 0).sum()),
        "pct_days_in_market": float((df_bt["w_exec"] > 0).mean()),
    }
    return out
