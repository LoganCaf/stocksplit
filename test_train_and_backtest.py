import unittest

import numpy as np
import pandas as pd

from train_and_backtest import build_features, normalize_close_prices


class DataPreparationTests(unittest.TestCase):
    def test_normalizes_yfinance_multi_index_close(self) -> None:
        index = pd.date_range("2024-01-01", periods=3)
        columns = pd.MultiIndex.from_tuples([("Close", "SPY")])
        frame = pd.DataFrame([[100.0], [101.0], [102.0]], index=index, columns=columns)

        close = normalize_close_prices(frame, "SPY")

        self.assertEqual(close.name, "SPY")
        self.assertEqual(close.tolist(), [100.0, 101.0, 102.0])

    def test_feature_target_excludes_unknown_final_direction(self) -> None:
        index = pd.date_range("2024-01-01", periods=80)
        close = pd.Series(np.linspace(100.0, 120.0, 80), index=index, name="SPY")

        dataset = build_features(close, lookback=5)

        self.assertNotEqual(dataset.features.index[-1], close.index[-1])
        self.assertEqual(len(dataset.features), len(dataset.target))


if __name__ == "__main__":
    unittest.main()
