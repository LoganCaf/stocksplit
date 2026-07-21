# StockSplitML

Reproducible machine-learning baseline for exploring event-driven trading signals with historical market data.

The workflow:

- Downloads historical prices with `yfinance`.
- Builds lagged-return and rolling-volatility features.
- Uses a chronological train/test split to avoid training on future observations.
- Trains logistic regression to estimate next-day direction.
- Compares a confidence-threshold strategy with buy-and-hold performance.

## Run

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python train_and_backtest.py --ticker SPY --start 2018-01-01 --end 2024-01-01
```

The command reports held-out classification accuracy, final strategy equity, and final buy-and-hold equity.

Run the data-preparation tests with:

```bash
python -m unittest -v
```

## Scope

This is a research baseline for evaluating the data and backtesting workflow. It is not financial advice or a live-trading system.
