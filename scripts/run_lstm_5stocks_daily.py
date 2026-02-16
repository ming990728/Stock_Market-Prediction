from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss

from market_pred.data import load_or_download_ohlcv_multi
from market_pred.features import build_lstm_5stocks_dataset
from market_pred.splits import multiindex_time_split_by_date
from market_pred.models.lstm import fit_lstm_classifier, make_sequences_multi
from market_pred.backtest import backtest_daily
from market_pred.metrics import perf_summary


def main(cfg_path: str):
    cfg = yaml.safe_load(Path(cfg_path).read_text())

    seed = int(cfg["train"].get("seed", 42))
    tf.random.set_seed(seed)
    np.random.seed(seed)

    tickers = list(cfg["tickers"])
    start = cfg["start"]
    end = cfg.get("end", None)
    auto_adjust = bool(cfg.get("auto_adjust", True))
    rebalance_every = int(cfg.get("rebalance_every", 1))

    cache_path = f"data/raw/5stocks_{start}_{end or 'latest'}_adj{int(auto_adjust)}.parquet"
    df = load_or_download_ohlcv_multi(
        tickers=tickers,
        start=start,
        end=end,
        auto_adjust=auto_adjust,
        cache_path=cache_path,
    )

    df_rb, FEATURES = build_lstm_5stocks_dataset(df, rebalance_every=rebalance_every)

    subtrain_df, val_df, test_df = multiindex_time_split_by_date(
        df_rb,
        test_frac=float(cfg["splits"]["test_frac"]),
        val_frac=float(cfg["splits"]["val_frac"]),
        date_level="Date",
    )

    # scale on subtrain across ALL tickers (matches notebook)
    scaler = StandardScaler()
    scaler.fit(subtrain_df[FEATURES].values)

    def apply_scaler(d):
        out = d.copy()
        out[FEATURES] = scaler.transform(out[FEATURES].values)
        return out

    subtrain_s = apply_scaler(subtrain_df)
    val_s = apply_scaler(val_df)
    test_s = apply_scaler(test_df)

    SEQ_LEN = int(cfg["sequence"]["seq_len"])
    LABEL_COL = "y_1d"

    X_tr, y_tr, idx_tr = make_sequences_multi(subtrain_s, FEATURES, LABEL_COL, SEQ_LEN)
    X_va, y_va, idx_va = make_sequences_multi(val_s,      FEATURES, LABEL_COL, SEQ_LEN)
    X_te, y_te, idx_te = make_sequences_multi(test_s,     FEATURES, LABEL_COL, SEQ_LEN)

    model, history = fit_lstm_classifier(
        X_tr, y_tr, X_va, y_va,
        lr=float(cfg["model"]["lr"]),
        epochs=int(cfg["train"]["epochs"]),
        batch_size=int(cfg["train"]["batch_size"]),
        patience=int(cfg["train"]["patience"]),
        verbose=1,
    )

    # Predict and align to test_df MultiIndex
    p_te = model.predict(X_te, batch_size=256).ravel()
    p_up_te = pd.Series(p_te, index=idx_te, name="p_up")

    test_df = test_df.copy()
    test_df["p_up"] = p_up_te.reindex(test_df.index).fillna(0.5)

    span = int(cfg["signal"]["smooth_span"])
    test_df["p_sig"] = test_df.groupby(level="Ticker")["p_up"].transform(
        lambda s: s.ewm(span=span, adjust=False).mean()
    )

    # Global eval over indices where we truly have predictions
    mask = p_up_te.index
    y_true = test_df.loc[mask, LABEL_COL].astype(int)
    p_hat = test_df.loc[mask, "p_up"].astype(float)

    eval_metrics = {
        "auc": float(roc_auc_score(y_true, p_hat)),
        "logloss": float(log_loss(y_true, p_hat)),
        "brier": float(brier_score_loss(y_true, p_hat)),
    }

    # Backtest each ticker separately (matches notebook)
    per_ticker = {}
    bt_paths = {}
    for t in tickers:
        dft = test_df.xs(t).copy()  # Date index
        bt = backtest_daily(
            dft,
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
        per_ticker[t] = perf_summary(bt, rf_annual=float(cfg["backtest"]["rf_annual"]))["strategy"]

    # Save results
    Path("reports/results").mkdir(parents=True, exist_ok=True)
    out = {
        "eval": eval_metrics,
        "per_ticker_strategy": per_ticker,
        "tickers": tickers,
        "seq_len": SEQ_LEN,
    }
    out_path = Path("reports/results/lstm_5stocks_daily_summary.json")
    out_path.write_text(json.dumps(out, indent=2))

    print(json.dumps(out, indent=2))
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/lstm_5stocks_daily.yaml")
    args = ap.parse_args()
    main(args.config)
