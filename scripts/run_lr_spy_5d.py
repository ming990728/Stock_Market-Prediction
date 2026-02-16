from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from market_pred.data import load_or_download_ohlcv
from market_pred.features import build_lr_5d_dataset
from market_pred.splits import time_train_test_split
from market_pred.models.lr import fit_lr_timeseries_cv
from market_pred.backtest import backtest_daily
from market_pred.metrics import perf_summary


def main(cfg_path: str):
    cfg = yaml.safe_load(Path(cfg_path).read_text())

    ticker = cfg["ticker"]
    start = cfg["start"]
    end = cfg.get("end", None)
    auto_adjust = bool(cfg.get("auto_adjust", True))

    hold_days = int(cfg["hold_days"])
    test_frac = float(cfg["test_frac"])

    lr_cfg = cfg["lr"]
    sig_cfg = cfg["signal"]
    bt_cfg = cfg["backtest"]

    # cache optional (keeps reruns fast)
    cache_path = f"data/raw/{ticker}_{start}_{end or 'latest'}_adj{int(auto_adjust)}.csv"

    df = load_or_download_ohlcv(
        ticker=ticker, start=start, end=end,
        auto_adjust=auto_adjust, cache_path=cache_path
    )

    df_model, features = build_lr_5d_dataset(df, hold_days=hold_days)

    train_df, test_df = time_train_test_split(df_model, test_frac=test_frac)

    X_train = train_df[features]
    y_train = train_df["y_5d"].astype(int)

    X_test = test_df[features]
    y_test = test_df["y_5d"].astype(int)

    model, gs = fit_lr_timeseries_cv(
        X_train, y_train,
        n_splits=int(lr_cfg["n_splits"]),
        C_grid=list(lr_cfg["C"]),
        max_iter=int(lr_cfg.get("max_iter", 5000)),
        scoring="roc_auc",
        verbose=1,
    )

    test_df = test_df.copy()
    test_df["p_up"] = model.predict_proba(X_test)[:, 1]

    bt = backtest_daily(
        test_df,
        r_col="r_oo_1d",
        p_col="p_up",
        delta=float(sig_cfg["delta"]),
        eps=float(sig_cfg["eps"]),
        tc=float(bt_cfg["tc"]),
        rf_annual=float(bt_cfg["rf_annual"]),
        apply_exec_shift=int(sig_cfg.get("apply_exec_shift", 1)),
        include_bh_entry_cost=bool(bt_cfg.get("include_bh_entry_cost", True)),
    )

    summary = perf_summary(bt, rf_annual=float(bt_cfg["rf_annual"]))
    summary["best_params"] = getattr(gs, "best_params_", None)
    summary["best_cv_score"] = float(getattr(gs, "best_score_", float("nan")))

    Path("reports/results").mkdir(parents=True, exist_ok=True)
    out_path = Path("reports/results/lr_spy_5d_summary.json")
    out_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/lr_spy_5d.yaml")
    args = ap.parse_args()
    main(args.config)
