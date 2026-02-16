from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss

from market_pred.data import load_or_download_ohlcv
from market_pred.features import build_lstm_1d_dataset
from market_pred.splits import time_train_val_test_split
from market_pred.models.lstm import make_sequences, fit_lstm_classifier
from market_pred.backtest import backtest_daily
from market_pred.metrics import perf_summary


def main(cfg_path: str):
    cfg = yaml.safe_load(Path(cfg_path).read_text())

    cache_path = f"data/raw/{cfg['ticker']}_{cfg['start']}_{cfg.get('end','latest')}_adj{int(cfg.get('auto_adjust', True))}.csv"
    df = load_or_download_ohlcv(
        ticker=cfg["ticker"],
        start=cfg["start"],
        end=cfg.get("end", None),
        auto_adjust=cfg.get("auto_adjust", True),
        cache_path=cache_path,
    )

    df_model, features = build_lstm_1d_dataset(df)

    # rebalance filter (daily => keep all)
    re = int(cfg.get("rebalance_every", 1))
    if re > 1:
        pos = np.arange(len(df_model))
        df_model = df_model[(pos % re) == 0].copy()

    subtrain_df, val_df, test_df = time_train_val_test_split(
        df_model,
        test_frac=float(cfg["splits"]["test_frac"]),
        val_frac=float(cfg["splits"]["val_frac"]),
    )

    # scale based on subtrain only
    scaler = StandardScaler()
    scaler.fit(subtrain_df[features].values)

    def apply_scaler(d):
        out = d.copy()
        out[features] = scaler.transform(out[features].values)
        return out

    subtrain_s = apply_scaler(subtrain_df)
    val_s = apply_scaler(val_df)
    test_s = apply_scaler(test_df)

    seq_len = int(cfg["sequence"]["seq_len"])
    label_col = "y_1d"

    X_tr, y_tr, idx_tr = make_sequences(subtrain_s, features, label_col, seq_len)
    X_va, y_va, idx_va = make_sequences(val_s,      features, label_col, seq_len)
    X_te, y_te, idx_te = make_sequences(test_s,     features, label_col, seq_len)

    model, history = fit_lstm_classifier(
        X_tr, y_tr, X_va, y_va,
        lr=float(cfg["model"]["lr"]),
        epochs=int(cfg["train"]["epochs"]),
        batch_size=int(cfg["train"]["batch_size"]),
        patience=int(cfg["train"]["patience"]),
        verbose=1,
    )

    # predict + align
    p_te = model.predict(X_te, batch_size=256).ravel()
    p_up_te = pd.Series(p_te, index=idx_te, name="p_up")

    test_df = test_df.copy()
    test_df["p_up"] = p_up_te.reindex(test_df.index).fillna(0.5)

    span = int(cfg["signal"]["smooth_span"])
    test_df["p_sig"] = test_df["p_up"].ewm(span=span, adjust=False).mean()

    # evaluate on days where we truly have predictions
    mask = p_up_te.index
    y_true = test_df.loc[mask, label_col].astype(int)
    p_hat = test_df.loc[mask, "p_up"].astype(float)

    eval_metrics = {
        "auc": float(roc_auc_score(y_true, p_hat)),
        "logloss": float(log_loss(y_true, p_hat)),
        "brier": float(brier_score_loss(y_true, p_hat)),
    }

    bt = backtest_daily(
        test_df,
        r_col="r_oo_1d",
        p_col="p_sig",
        delta=float(cfg["signal"]["delta"]),
        eps=float(cfg["signal"]["eps"]),
        tc=float(cfg["backtest"]["tc"]),
        rf_annual=float(cfg["backtest"]["rf_annual"]),
        apply_exec_shift=int(cfg["signal"]["apply_exec_shift"]),
        include_bh_entry_cost=bool(cfg["backtest"]["include_bh_entry_cost"]),
        sizing=str(cfg["signal"]["sizing"]),
        k=float(cfg["signal"]["k"]),
        w_floor=float(cfg["signal"]["w_floor"]),
    )

    summary = perf_summary(bt, rf_annual=float(cfg["backtest"]["rf_annual"]))
    summary["eval"] = eval_metrics

    Path("reports/results").mkdir(parents=True, exist_ok=True)
    out_path = Path("reports/results/lstm_spy_daily_summary.json")
    out_path.write_text(json.dumps(summary, indent=2))

    print(json.dumps(summary, indent=2))
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/lstm_spy_daily.yaml")
    args = ap.parse_args()
    main(args.config)
