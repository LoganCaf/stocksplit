from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


@dataclass
class Dataset:
    features: pd.DataFrame
    target: pd.Series
    prices: pd.Series


def normalize_close_prices(data: pd.DataFrame, ticker: str) -> pd.Series:
    """Return one close-price series across yfinance column formats."""
    close = data["Close"]
    if isinstance(close, pd.DataFrame):
        if ticker in close.columns:
            close = close[ticker]
        elif len(close.columns) == 1:
            close = close.iloc[:, 0]
        else:
            raise ValueError(f"Could not select close prices for {ticker}.")
    return close.dropna().rename(ticker)


def build_features(close: pd.Series, lookback: int = 10) -> Dataset:
    """
    Build simple features from a close-price series.

    Features:
    - lagged daily returns for the last `lookback` days
    - rolling volatility
    Target:
    - next-day return direction (1 if up, 0 if down/flat)
    """
    returns = close.pct_change().fillna(0.0)
    feats = {}
    for i in range(1, lookback + 1):
        feats[f"ret_lag_{i}"] = returns.shift(i)
    feats["vol_5"] = returns.rolling(5).std()
    feats["vol_20"] = returns.rolling(20).std()

    X = pd.DataFrame(feats).dropna()
    next_ret = returns.shift(-1).reindex(X.index)
    valid_target = next_ret.notna()
    X = X.loc[valid_target]
    next_ret = next_ret.loc[valid_target]
    y = (next_ret > 0).astype(int)
    return Dataset(features=X, target=y, prices=close.reindex(X.index))


def backtest(close: pd.Series, prob_up: pd.Series, threshold: float = 0.55) -> pd.Series:
    """
    Toy backtest:
    - If P(up) >= threshold -> invest fully
    - Else stay in cash
    """
    daily_ret = close.pct_change().fillna(0.0)
    position = (prob_up >= threshold).astype(float)
    strategy_ret = position.shift(1).fillna(0.0) * daily_ret
    equity = (1.0 + strategy_ret).cumprod()
    return equity


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--ticker", default="SPY")
    p.add_argument("--start", default="2018-01-01")
    p.add_argument("--end", default=None)
    p.add_argument("--lookback", type=int, default=10)
    p.add_argument("--train-split", type=float, default=0.8)
    p.add_argument("--threshold", type=float, default=0.55)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    end = args.end or datetime.now().date().isoformat()
    df = yf.download(args.ticker, start=args.start, end=end, progress=False)
    if df.empty:
        raise SystemExit("No data returned from yfinance.")

    close = normalize_close_prices(df, args.ticker)
    dataset = build_features(close, lookback=args.lookback)

    X = dataset.features.to_numpy(dtype=np.float32)
    y = dataset.target.to_numpy(dtype=np.int64)
    split = int(len(X) * args.train_split)
    split = max(50, min(split, len(X) - 20))

    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    model = LogisticRegression(max_iter=2000)
    model.fit(X_train, y_train)
    prob_up = model.predict_proba(X_test)[:, 1]
    pred = (prob_up >= 0.5).astype(int)
    acc = accuracy_score(y_test, pred)

    prob_series = pd.Series(prob_up, index=dataset.features.index[split:])
    equity = backtest(dataset.prices.reindex(prob_series.index), prob_series, threshold=args.threshold)
    buy_hold = (1.0 + dataset.prices.pct_change().reindex(prob_series.index).fillna(0.0)).cumprod()

    print(f"{args.ticker} test accuracy: {acc:.3f}")
    print(f"Strategy final equity: {equity.iloc[-1]:.3f}")
    print(f"Buy & hold final equity: {buy_hold.iloc[-1]:.3f}")


if __name__ == "__main__":
    main()
