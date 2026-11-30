"""Offline volatility experiment using the existing WRDS pipeline artifacts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from factor_pipeline.panel import bars_long_to_panel, build_tradable_mask, delisting_dates
from factor_pipeline.universe import load_wrds_universe_mask
from factor_pipeline.price_volume_factors import build_price_volume_factors
from factor_pipeline.fundamental_factors import fundamentals_to_daily, build_fundamental_factors
from factor_pipeline.volatility_research import (
    make_samples, matured_history, LogExpansionRidge, walk_forward, evaluate, similar_history,
)


def run(input_dir, output_dir, horizon=5, min_train_sessions=252,
        test_sessions=21, alpha=.01, top_n=10, neighbors=30,
        lookback=20, min_coverage=.5, expansion_threshold=1.5):
    root, out = Path(input_dir), Path(output_dir)
    if root.resolve() == out.resolve():
        raise ValueError("Use a separate research output directory")
    if top_n < 1 or neighbors < 1:
        raise ValueError("top_n and neighbors must be positive")
    if expansion_threshold <= 1:
        raise ValueError("Expansion threshold must be greater than one")
    summary = json.loads((root / "pipeline_summary.json").read_text())
    if summary.get("data_policy", {}).get("source") != "compustat_wrds":
        raise ValueError("Rebuild WRDS artifacts; legacy source caches are not supported")
    metadata = pd.read_csv(root / "tickers.csv", dtype={"ticker": str})
    dates = pd.DatetimeIndex(pd.to_datetime(pd.read_csv(root / "dates.csv")["date"]))
    bars = pd.read_parquet(root / "daily_bars.parquet")
    bars["ticker"] = bars.ticker.astype(str)
    if bars.duplicated(["date", "ticker"]).any():
        raise ValueError("Duplicate security/date bars")
    panel = bars_long_to_panel(bars, metadata.ticker.tolist())
    if not panel["adj_close"].index.equals(dates):
        raise ValueError("dates.csv and daily bars disagree")
    eligible = build_tradable_mask(panel) & load_wrds_universe_mask(root, dates, metadata.ticker.tolist())
    for security, event in delisting_dates(metadata, metadata.ticker.tolist()).dropna().items():
        eligible.loc[dates >= event, security] = False
        # No invented terminal volatility from the equity backtest's 50% recovery.
        panel["adj_close"].loc[dates >= event, security] = np.nan
    price_factors = build_price_volume_factors(panel)
    financials = pd.read_parquet(root / "financials_ttm.parquet")
    if financials.empty:
        raise ValueError("Fundamental ablation requires nonempty financials_ttm.parquet")
    financials["ticker"] = financials.ticker.astype(str)
    # Date-only releases are conservatively first usable on the next session.
    financials["available_date"] = pd.to_datetime(financials.available_date) + pd.Timedelta(days=1)
    daily = fundamentals_to_daily(financials, dates, metadata.ticker.tolist())
    fundamental_factors = build_fundamental_factors(daily, panel["raw_close"], panel["market_cap"])
    samples, features = make_samples({**price_factors, **fundamental_factors}, panel["adj_close"], eligible, horizon, lookback)
    samples["symbol"] = samples.security.map(metadata.set_index("ticker").get("symbol", metadata.set_index("ticker").index.to_series()))
    price_features = [f for f in features if f.removeprefix("x__") not in fundamental_factors]
    feature_sets = {"price": price_features, "full": features}
    predictions = walk_forward(samples, feature_sets, horizon, min_train_sessions, test_sessions, alpha, min_coverage)
    metrics = evaluate(predictions, expansion_threshold)
    if metrics.empty:
        raise ValueError("No evaluable out-of-sample labels; extend the data range")
    out.mkdir(parents=True, exist_ok=True)
    predictions[[c for c in predictions if not c.startswith("x__")]].to_csv(out / "walk_forward_predictions.csv", index=False)
    metrics.to_csv(out / "metrics_by_date.csv", index=False)
    metrics.groupby("model").mean(numeric_only=True).to_csv(out / "metrics_summary.csv")
    audit = samples.assign(label_complete=np.isfinite(samples.log_expansion),
                           window_mature=samples.label_end.notna(),
                           past_available=np.isfinite(samples.rv_past),
                           future_available=np.isfinite(samples.rv_future))
    audit.groupby("date")[["label_complete", "window_mature", "past_available", "future_available"]].agg(["sum", "count"]).to_csv(out / "label_coverage.csv")
    cutoff = samples.date.max()
    # Latest scoring must use the same refit schedule as walk-forward evaluation.
    fit_cutoff = predictions.fit_cutoff.max()
    train = matured_history(samples, fit_cutoff, horizon)
    model = LogExpansionRidge(alpha, min_coverage).fit(train, features)
    latest = samples.loc[samples.date.eq(cutoff) & np.isfinite(samples.rv_past)].copy()
    latest["pred_log_expansion"] = model.predict(latest)
    latest["pred_geometric_expansion"] = np.exp(latest.pred_log_expansion)
    latest["pred_geometric_rv"] = latest.rv_past.clip(lower=.01) * latest.pred_geometric_expansion
    latest["feature_observed_fraction"] = latest[model.features].notna().mean(axis=1)
    latest = latest.sort_values("pred_log_expansion", ascending=False)
    neighbor_frames = []
    for idx in latest.head(top_n).index:
        hits = similar_history(model, train, latest.loc[[idx]], horizon, neighbors)
        latest.loc[idx, "neighbor_count"] = len(hits)
        latest.loc[idx, "neighbor_expansion_frequency"] = hits.expansion_ratio.ge(expansion_threshold).mean()
        latest.loc[idx, "neighbor_median_expansion"] = hits.expansion_ratio.median()
        hits["query_security"] = latest.loc[idx, "security"]
        neighbor_frames.append(hits)
    columns = ["date", "security", "symbol", "rv_past", "pred_log_expansion",
               "pred_geometric_expansion", "pred_geometric_rv", "feature_observed_fraction",
               "neighbor_count", "neighbor_expansion_frequency", "neighbor_median_expansion"]
    latest.reindex(columns=columns).to_csv(out / "latest_research_ranking.csv", index=False)
    if neighbor_frames:
        pd.concat(neighbor_frames, ignore_index=True).to_csv(out / "historical_neighbors.csv", index=False)
    coefficient_names = model.features + [f + "__missing" for f in model.features]
    pd.DataFrame({"feature": coefficient_names, "coefficient": model.coef}).to_csv(out / "latest_coefficients.csv", index=False)
    manifest = dict(horizon=horizon, lookback=lookback, min_coverage=min_coverage,
                    expansion_threshold=expansion_threshold, data_frequency="daily",
                    prediction_frequency="each eligible daily close", min_train_sessions=min_train_sessions,
                    test_sessions=test_sessions, alpha=alpha, as_of=str(cutoff.date()),
                    latest_fit_cutoff=str(fit_cutoff.date()),
                    source="compustat_wrds", target=f"log(future RMS vol / past {lookback}-session RMS vol)",
                    input_features=features, latest_selected_features=model.features,
                    latest_max_training_label_end=str(train.label_end.max()),
                    labeled_rows=int(audit.label_complete.sum()),
                    mature_missing_future=int((audit.window_mature & ~audit.future_available).sum()),
                    missing_past=int((~audit.past_available).sum()),
                    status="RESEARCH_ONLY_NO_OPTION_BACKTEST",
                    limitations=["Compustat restatements: not vintage PIT", "No option quotes or execution",
                                 "Missing/terminal windows excluded from fit; inspect coverage",
                                 "Neighbor frequencies are descriptive, not calibrated probabilities",
                                 "Feature clipping may hide extremes; audit tail robustness",
                                 "Growth factors retain existing 252-session lag approximation"])
    (out / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--horizon", type=int, choices=[5, 20], default=5)
    p.add_argument("--min-train-sessions", type=int, default=252)
    p.add_argument("--test-sessions", type=int, default=21)
    p.add_argument("--alpha", type=float, default=.01)
    p.add_argument("--top-n", type=int, default=10)
    p.add_argument("--neighbors", type=int, default=30)
    p.add_argument("--lookback", type=int, default=20)
    p.add_argument("--min-coverage", type=float, default=.5)
    p.add_argument("--expansion-threshold", type=float, default=1.5)
    a = p.parse_args()
    print(json.dumps(run(**vars(a)), indent=2))
