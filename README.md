# StockSplitML (Public)

Public-safe, lightweight version of a larger research project exploring ML signals for event-driven trading.

The original private project used large precomputed feature tensors and model checkpoints that are not appropriate to publish. This repo provides a **reproducible baseline** that:

- Downloads historical price data via `yfinance`
- Builds simple time-series features (returns + volatility)
- Trains a small classifier to predict next-day direction
- Runs a toy backtest that allocates between cash and the asset

## Run

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python train_and_backtest.py --ticker SPY --start 2018-01-01 --end 2024-01-01
```

## Notes

- This is **not** financial advice and is not intended for live trading.
- Replace the baseline model/feature set with your own research for real work.

