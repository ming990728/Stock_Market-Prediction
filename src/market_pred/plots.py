from __future__ import annotations
import matplotlib.pyplot as plt
import pandas as pd


def plot_equity_curves(df_bt: pd.DataFrame, title: str = "Equity Curves"):
    x = df_bt.index
    plt.figure(figsize=(12, 5))
    plt.plot(x, df_bt["strat_equity"], label="Strategy")
    plt.plot(x, df_bt["bh_equity"], label="Buy & Hold")

    # NEW: weighted baseline (if present)
    if "w_base_equity" in df_bt.columns:
        w_const = df_bt["w_const"].iloc[0] if "w_const" in df_bt.columns else None
        label = f"Weighted Baseline (const w={w_const:.2f})" if w_const is not None else "Weighted Baseline"
        plt.plot(x, df_bt["w_base_equity"], label=label)

    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()