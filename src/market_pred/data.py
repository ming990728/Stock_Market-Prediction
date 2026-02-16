from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd
import yfinance as yf


def download_ohlcv_yf(
    ticker: str,
    start: str,
    end: Optional[str] = None,
    auto_adjust: bool = True,
) -> pd.DataFrame:
    """
    Download OHLCV from yfinance and return a clean DataFrame indexed by Date.
    """
    df = yf.Ticker(ticker).history(start=start, end=end, auto_adjust=auto_adjust)
    df = df.reset_index()

    # Standardize date column name
    if "Date" not in df.columns:
        # yfinance sometimes returns 'Datetime'
        if "Datetime" in df.columns:
            df = df.rename(columns={"Datetime": "Date"})
        else:
            raise ValueError("Could not find Date column from yfinance output.")

    df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)
    df = df.sort_values("Date").set_index("Date")

    # Keep only real trading rows
    df = df.dropna(subset=["Open", "Close"])
    if "Volume" in df.columns:
        df = df[df["Volume"].fillna(0) > 0]

    df = df[~df.index.duplicated(keep="first")]
    return df


def load_or_download_ohlcv(
    ticker: str,
    start: str,
    end: Optional[str],
    auto_adjust: bool,
    cache_path: Optional[str] = None,
) -> pd.DataFrame:
    """
    Optional caching to CSV/Parquet so runs are repeatable + faster.
    """
    if cache_path:
        p = Path(cache_path)
        if p.exists():
            if p.suffix.lower() == ".parquet":
                return pd.read_parquet(p).set_index("Date")
            return pd.read_csv(p, parse_dates=["Date"]).set_index("Date")

    df = download_ohlcv_yf(ticker, start=start, end=end, auto_adjust=auto_adjust)

    if cache_path:
        p = Path(cache_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        out = df.reset_index()
        if p.suffix.lower() == ".parquet":
            out.to_parquet(p, index=False)
        else:
            out.to_csv(p, index=False)

    return df

def download_ohlcv_yf_multi(
    tickers: list[str],
    start: str,
    end: Optional[str] = None,
    auto_adjust: bool = True,
) -> pd.DataFrame:
    """
    Download multiple tickers and return MultiIndex df indexed by (Ticker, Date).
    """
    dfs = []
    for t in tickers:
        tmp = yf.Ticker(t).history(start=start, end=end, auto_adjust=auto_adjust).reset_index()
        if "Date" not in tmp.columns and "Datetime" in tmp.columns:
            tmp = tmp.rename(columns={"Datetime": "Date"})
        tmp["Date"] = pd.to_datetime(tmp["Date"]).dt.tz_localize(None)
        tmp["Ticker"] = t
        dfs.append(tmp)

    df = pd.concat(dfs, ignore_index=True)
    df = df.sort_values(["Ticker", "Date"]).set_index(["Ticker", "Date"])
    df.index.names = ["Ticker", "Date"]

    # basic cleaning like your notebook
    df = df.dropna(subset=["Open", "Close"])
    if "Volume" in df.columns:
        df = df[df["Volume"].fillna(0) > 0]
    df = df[~df.index.duplicated(keep="first")]
    return df


def load_or_download_ohlcv_multi(
    tickers: list[str],
    start: str,
    end: Optional[str],
    auto_adjust: bool,
    cache_path: Optional[str] = None,
) -> pd.DataFrame:
    """
    Optional caching. Recommended to use Parquet for MultiIndex data.
    """
    if cache_path:
        p = Path(cache_path)
        if p.exists():
            if p.suffix.lower() == ".parquet":
                df = pd.read_parquet(p)
            else:
                df = pd.read_csv(p, parse_dates=["Date"])
            df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)
            df = df.sort_values(["Ticker", "Date"]).set_index(["Ticker", "Date"])
            df.index.names = ["Ticker", "Date"]
            return df

    df = download_ohlcv_yf_multi(tickers, start=start, end=end, auto_adjust=auto_adjust)

    if cache_path:
        p = Path(cache_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        out = df.reset_index()
        if p.suffix.lower() == ".parquet":
            out.to_parquet(p, index=False)
        else:
            out.to_csv(p, index=False)

    return df
