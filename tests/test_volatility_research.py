import unittest
import numpy as np
import pandas as pd
import tempfile
import json
from pathlib import Path

from factor_pipeline.volatility_research import (
    volatility_targets, make_samples, matured_history, LogExpansionRidge,
    walk_forward, similar_history,
)


class VolatilityResearchTests(unittest.TestCase):
    def fixture(self):
        rng = np.random.default_rng(8)
        dates = pd.bdate_range("2020-01-01", periods=180)
        returns = rng.normal(0, .015, (180, 12))
        close = pd.DataFrame(100*np.exp(returns.cumsum(axis=0)), index=dates,
                             columns=[str(i) for i in range(12)])
        factors = {"momentum": close/close.shift(5)-1, "size": close}
        return make_samples(factors, close, close.gt(0), 5)

    def test_forward_window_and_tail(self):
        r = np.arange(1, 31)/1000
        close = pd.DataFrame({"A": 100*np.exp(np.r_[0, r].cumsum())},
                             index=pd.bdate_range("2020-01-01", periods=31))
        result = volatility_targets(close, 5)
        self.assertAlmostEqual(result["rv_future"].iloc[20, 0], np.sqrt(252*np.mean(r[20:25]**2)))
        self.assertTrue(result["rv_future"].tail(5).isna().all().all())
        close.iloc[23, 0] = np.nan
        self.assertTrue(np.isnan(volatility_targets(close, 5)["rv_future"].iloc[20, 0]))

    def test_future_price_change_does_not_change_past_features(self):
        close = pd.DataFrame({"A": np.exp(np.arange(50)*.01)}, index=pd.bdate_range("2020-01-01", periods=50))
        before = volatility_targets(close, 5)
        close.iloc[35:] *= 5
        after = volatility_targets(close, 5)
        pd.testing.assert_frame_equal(before["rv_past"].iloc[:35], after["rv_past"].iloc[:35])
        self.assertNotEqual(before["rv_future"].iloc[32, 0], after["rv_future"].iloc[32, 0])

    def test_purge_and_unlabeled_latest(self):
        samples, features = self.fixture()
        result = walk_forward(samples, {"full": features}, min_train_sessions=70, test_sessions=20)
        self.assertTrue((result.max_training_label_end < result.fit_cutoff).all())
        self.assertEqual(result.date.nunique(), 110)
        self.assertEqual(len(result), 110 * 12)
        self.assertTrue(samples.loc[samples.session.eq(179), "log_expansion"].isna().all())

    def test_training_only_preprocessing_and_target_guard(self):
        samples, features = self.fixture()
        train = matured_history(samples, samples.date.max(), 5)
        model = LogExpansionRidge().fit(train, features)
        median = model.median.copy()
        query = samples.tail(1).copy()
        query[features[0]] = 1e20
        self.assertTrue(np.isfinite(model.predict(query)).all())
        pd.testing.assert_series_equal(median, model.median)
        with self.assertRaises(ValueError):
            LogExpansionRidge().fit(train, features + ["rv_future"])

    def test_neighbors_mature_diverse_and_not_positive_only(self):
        samples, features = self.fixture()
        query = samples.tail(1)
        train = matured_history(samples, query.date.iloc[0], 5)
        train["log_expansion"] = -1.
        train["expansion_ratio"] = np.exp(-1.)
        model = LogExpansionRidge().fit(train, features)
        hits = similar_history(model, samples.assign(log_expansion=-1., expansion_ratio=np.exp(-1.)), query, k=30)
        self.assertGreater(len(hits), 0)
        self.assertTrue((hits.label_end < query.date.iloc[0]).all())
        self.assertFalse(hits.security.eq(query.security.iloc[0]).any())
        self.assertEqual(hits.security.nunique(), len(hits))
        self.assertTrue(hits.expansion_ratio.lt(1).all())

    def test_offline_runner_outputs_daily_predictions(self):
        from scripts.run_volatility_research import run
        rng = np.random.default_rng(11)
        dates = pd.bdate_range("2020-01-01", periods=180)
        ids = [str(i) for i in range(12)]
        close = 100*np.exp(rng.normal(0, .02, (180, 12)).cumsum(axis=0))
        bars = pd.DataFrame({"date": np.repeat(dates, 12), "ticker": ids*180,
                             "close": close.ravel(), "adj_close": close.ravel(),
                             "open": close.ravel(), "raw_close": close.ravel(),
                             "high": (close*1.01).ravel(), "low": (close*.99).ravel(),
                             "volume": 10000., "market_cap": np.tile(np.arange(1,13)*1e9,180),
                             "source": "compustat_wrds"})
        financials = pd.DataFrame({"ticker":ids, "available_date":dates[0],
                                  "revenues": np.arange(1,13)*1e7, "assets":1e8,
                                  "net_income":1e6, "equity":5e7})
        membership = pd.DataFrame({"ticker":ids, "from_date":dates[0],
                                   "thru_date":pd.NaT, "source":"compustat_wrds"})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)/"input"
            root.mkdir()
            (root/"pipeline_summary.json").write_text(json.dumps({"data_policy":{"source":"compustat_wrds"}}))
            pd.DataFrame({"ticker":ids, "symbol":["S"+x for x in ids]}).to_csv(root/"tickers.csv",index=False)
            pd.DataFrame({"date":dates}).to_csv(root/"dates.csv",index=False)
            bars.to_parquet(root/"daily_bars.parquet",index=False)
            membership.to_parquet(root/"nasdaq_membership.parquet",index=False)
            financials.to_parquet(root/"financials_ttm.parquet",index=False)
            out = Path(directory)/"result"
            manifest = run(root,out,min_train_sessions=70,test_sessions=20,top_n=3)
            prediction = pd.read_csv(out/"walk_forward_predictions.csv")
            ranking = pd.read_csv(out/"latest_research_ranking.csv")
            self.assertEqual(prediction.date.nunique(),110)
            self.assertEqual(len(ranking),9)  # bottom ceil(20%) excluded each day
            self.assertEqual(manifest["status"],"RESEARCH_ONLY_NO_OPTION_BACKTEST")
            self.assertTrue(np.isfinite(ranking.pred_geometric_expansion).all())
            last = prediction.loc[prediction.date.eq(prediction.date.max())].sort_values("security")
            np.testing.assert_allclose(last.pred_full, ranking.sort_values("security").pred_log_expansion)
            self.assertTrue((out/"historical_neighbors.csv").exists())


if __name__ == "__main__":
    unittest.main()
