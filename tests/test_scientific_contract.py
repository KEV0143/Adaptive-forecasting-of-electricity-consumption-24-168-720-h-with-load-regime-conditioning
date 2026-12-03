import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from energy_forecasting.article_ensembles import static_mae_ensemble
from energy_forecasting.backtesting import generate_origins, run_backtest
from energy_forecasting.data_utils import load_dataset
from energy_forecasting.ensemble import build_all_ensembles, build_mean_ensemble
from energy_forecasting.feature_engineering import (
    FeatureSpec,
    build_feature_frame,
    build_feature_row,
)
from energy_forecasting.intervals import (
    apply_prediction_intervals,
    build_interval_calibration_map,
)
from energy_forecasting.regime_segmentation import RegimeSegmenter


def panel():
    records = []
    for o in range(3):
        for h in range(1, 3):
            for model, error in [("A", 1.0), ("B", 3.0)]:
                origin = pd.Timestamp("2020-01-01") + pd.Timedelta(days=o)
                records.append(
                    dict(
                        split="validation",
                        horizon_name="24h",
                        horizon_hours=2,
                        origin_timestamp=origin,
                        issue_time=origin - pd.Timedelta(hours=1),
                        lead_hours=h,
                        target_timestamp=origin + pd.Timedelta(hours=h - 1),
                        issue_regime="stable",
                        target_regime="stable",
                        y_true=10.0,
                        y_pred=10.0 + error,
                        model=model,
                    )
                )
    return pd.DataFrame(records)


class ScientificContract(unittest.TestCase):
    def test_missing_history_does_not_use_future_observations(self):
        with tempfile.TemporaryDirectory() as tmp:
            ts = pd.date_range("2020-01-01", periods=4, freq="h")
            a = pd.DataFrame(
                {
                    "start": ts,
                    "end": ts + pd.Timedelta(hours=1),
                    "load": [10.0, np.nan, 20.0, 30.0],
                    "temp": [1.0, np.nan, 2.0, 3.0],
                }
            )
            b = a.copy()
            b.loc[2:, "load"] = 1000.0
            b.loc[2:, "temp"] = 1000.0
            for label, frame in [("a", a), ("b", b)]:
                frame.to_excel(Path(tmp) / (label + ".xlsx"), index=False)
            left = load_dataset(Path(tmp) / "a.xlsx")
            right = load_dataset(Path(tmp) / "b.xlsx")
            self.assertEqual(left.loc[1, "load"], 10.0)
            pd.testing.assert_frame_equal(left.iloc[:2], right.iloc[:2])

    def test_partial_model_panel_is_rejected(self):
        a = panel().drop(index=0)
        with self.assertRaisesRegex(ValueError, "same forecast events"):
            build_mean_ensemble(a)

    def test_unseen_regime_weights_remain_convex(self):
        v = panel()
        t = v.copy()
        t["split"] = "test"
        t["issue_regime"] = "peak"
        e, _ = build_all_ensembles(v, t)
        self.assertTrue(np.isfinite(e.y_pred).all())
        self.assertTrue(e.y_pred.between(11.0, 13.0).all())

    def test_unseen_interval_context_uses_pooled_calibration(self):
        v = panel()
        c = build_interval_calibration_map(v)
        t = v.copy()
        t["issue_regime"] = "peak"
        t["lead_hours"] = 20
        got = apply_prediction_intervals(t, c)
        self.assertTrue(np.isfinite(got.radius_95).all())
        self.assertTrue((got.upper_95 >= got.lower_95).all())

    def test_static_mae_benchmark_selects_better_systematic_forecast(self):
        v = panel()
        got, weights = static_mae_ensemble(v, v)
        np.testing.assert_allclose(got.y_pred, 11.0, atol=1e-7)
        self.assertAlmostEqual(
            float(weights.set_index("model").loc["A", "weight"]), 1.0
        )

    def test_training_and_recursive_features_agree(self):
        n = 600
        ts = pd.date_range("2019-01-01", periods=n, freq="h")
        x = np.arange(n)
        load = 100 + 10 * np.sin(x / 8) + x / 100
        frame = pd.DataFrame(
            {"timestamp": ts, "load": load, "temperature": 10 + np.sin(x / 24)}
        )
        segmented = RegimeSegmenter().fit_transform(frame, ts[400])
        spec = FeatureSpec((1, 2, 24, 168, 336), (24, 168), True, None)
        batch, cols = build_feature_frame(segmented, spec)
        i = 500
        row = build_feature_row(
            load[:i].tolist(),
            frame.temperature.iloc[:i].tolist(),
            ts[i],
            frame.temperature.iloc[i],
            spec,
        )
        expected = batch.loc[batch.timestamp == ts[i], cols].iloc[0].to_numpy(float)
        actual = np.array([row[c] for c in cols])
        np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-9)

    def test_backtest_does_not_silently_truncate_model_output(self):
        class Bad:
            name = "bad"

            def forecast(self, **kwargs):
                return [1.0]

        ts = pd.date_range("2020-01-01", periods=5, freq="h")
        d = pd.DataFrame(
            {"timestamp": ts, "load": 1.0, "temperature": 1.0, "regime": "stable"}
        )
        with self.assertRaisesRegex(ValueError, "invalid prediction trajectory"):
            run_backtest(Bad(), d, "test", ts[2], ts[4], "24h", 2, 1, True)

    def test_origin_trajectory_stays_within_evaluation(self):
        a = pd.Timestamp("2020-01-01")
        b = a + pd.Timedelta(hours=9)
        origins = generate_origins(a, b, 4, 2)
        self.assertEqual(origins[-1] + pd.Timedelta(hours=3), b)
        with self.assertRaises(ValueError):
            generate_origins(a, b, 4, 0)


if __name__ == "__main__":
    unittest.main()
