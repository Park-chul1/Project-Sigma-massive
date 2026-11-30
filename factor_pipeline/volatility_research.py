"""Research-only forward-volatility regression; no broker or option execution.

Features at close t predict returns ending t+1,...,t+h. Predictions are
conditional geometric levels (log-space regression), not expected option P&L.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def volatility_targets(close: pd.DataFrame, horizon: int = 5, lookback: int = 20):
    """Annualized RMS log returns; require complete windows, never fill prices."""
    if horizon < 1 or lookback < 2:
        raise ValueError("horizon >= 1 and lookback >= 2 required")
    if not close.index.is_monotonic_increasing or close.index.has_duplicates:
        raise ValueError("Dates must be unique and increasing on a trading-session grid")
    prices = close.where(np.isfinite(close) & close.gt(0))
    squared = np.log(prices).diff().pow(2)
    past = np.sqrt(252 * squared.rolling(lookback, min_periods=lookback).mean())
    future = np.sqrt(252 * squared.rolling(horizon, min_periods=horizon).mean().shift(-horizon))
    # A fixed 1% annualized floor avoids unstable ratios for nearly stale prices.
    ratio = future.clip(lower=.01) / past.clip(lower=.01)
    return {"rv_past": past, "rv_future": future,
            "log_expansion": np.log(ratio), "expansion_ratio": ratio}


def make_samples(factors: dict[str, pd.DataFrame], close: pd.DataFrame,
                 eligible: pd.DataFrame, horizon: int = 5, lookback: int = 20):
    """Keep unlabeled eligible rows for live research scoring and coverage audit."""
    labels = volatility_targets(close, horizon, lookback)
    mask = eligible.reindex_like(close).fillna(False).to_numpy(dtype=bool)
    ti, ni = np.where(mask)
    frame = pd.DataFrame({"date": close.index.to_numpy()[ti],
                          "security": close.columns.to_numpy()[ni], "session": ti})
    ends = np.full(len(ti), np.datetime64("NaT"), dtype="datetime64[ns]")
    known = ti + horizon < len(close)
    ends[known] = close.index.to_numpy()[ti[known] + horizon]
    frame["label_end"] = ends
    for name, values in labels.items():
        frame[name] = values.to_numpy()[ti, ni]
    features = []
    for name, values in factors.items():
        key = "x__" + name
        frame[key] = values.reindex_like(close).to_numpy()[ti, ni]
        features.append(key)
    frame["x__log_rv_past"] = np.log(frame.rv_past.clip(lower=.01))
    features.append("x__log_rv_past")
    # Retain an absolute market-state feature; cross-sectional z-scores erase it.
    market = labels["rv_past"].where(eligible).median(axis=1)
    frame["x__market_median_rv"] = frame.date.map(market)
    features.append("x__market_median_rv")
    return frame.replace([np.inf, -np.inf], np.nan), features


class LogExpansionRidge:
    """Training-only coverage, clipping, imputation and scaling; fixed L2 penalty."""

    def __init__(self, alpha: float = .01, min_coverage: float = .5):
        if alpha <= 0 or not 0 < min_coverage <= 1:
            raise ValueError("alpha > 0 and 0 < min_coverage <= 1 required")
        self.alpha, self.min_coverage = alpha, min_coverage

    def fit(self, train: pd.DataFrame, features: list[str]):
        if not features or any(not c.startswith("x__") for c in features):
            raise ValueError("Use only explicitly named x__ features, never outcomes")
        train = train.loc[np.isfinite(train.log_expansion)]
        if len(train) < 10:
            raise ValueError("Insufficient matured training labels")
        x = train[features].replace([np.inf, -np.inf], np.nan)
        self.features = x.columns[x.notna().mean().ge(self.min_coverage)].tolist()
        if not self.features:
            raise ValueError("No features meet training coverage")
        x = x[self.features]
        self.lo, self.hi = x.quantile(.01), x.quantile(.99)
        x = x.clip(self.lo, self.hi, axis=1)
        self.median = x.median()
        filled = x.fillna(self.median)
        self.mean = filled.mean()
        self.scale = filled.std(ddof=0).where(lambda v: v > 1e-12, 1.)
        z = self.transform(train)
        self.center = z.mean(axis=0)
        self.intercept = float(train.log_expansion.mean())
        y = train.log_expansion.to_numpy() - self.intercept
        a = np.vstack([z - self.center, np.sqrt(len(z) * self.alpha) * np.eye(z.shape[1])])
        b = np.r_[y, np.zeros(z.shape[1])]
        self.coef = np.linalg.lstsq(a, b, rcond=None)[0]
        return self

    def transform(self, frame: pd.DataFrame):
        x = frame[self.features].replace([np.inf, -np.inf], np.nan)
        missing = x.isna().to_numpy(dtype=float)
        z = (x.clip(self.lo, self.hi, axis=1).fillna(self.median) - self.mean) / self.scale
        return np.column_stack([z.to_numpy(), missing])

    def predict(self, frame: pd.DataFrame):
        return self.intercept + (self.transform(frame) - self.center) @ self.coef


def matured_history(samples: pd.DataFrame, cutoff, horizon: int):
    """Strictly earlier label endpoints; fixed h-session sampling reduces overlap."""
    return samples.loc[
        samples.label_end.lt(pd.Timestamp(cutoff))
        & samples.session.mod(horizon).eq(0)
        & np.isfinite(samples.log_expansion)
    ].copy()


def walk_forward(samples, feature_sets, horizon=5, min_train_sessions=252,
                 test_sessions=21, alpha=.01, min_coverage=.5):
    """Expanding training windows; refit at each test block, purge immature labels."""
    if horizon < 1 or min_train_sessions < 1 or test_sessions < 1:
        raise ValueError("Session counts must be positive")
    sessions = samples[["session", "date"]].drop_duplicates().sort_values("session")
    outputs = []
    for start in range(min_train_sessions, int(samples.session.max()) + 1, test_sessions):
        block = sessions.loc[sessions.session.ge(start) & sessions.session.lt(start + test_sessions)]
        if block.empty:
            continue
        cutoff = block.date.iloc[0]
        train = matured_history(samples, cutoff, horizon)
        # Predict every daily close. Only the training library is thinned.
        test = samples.loc[samples.session.isin(block.session)].copy()
        if len(train) < 10 or test.empty:
            continue
        test["fit_cutoff"] = cutoff
        test["max_training_label_end"] = train.label_end.max()
        test["pred_persistence"] = 0.
        for name, features in feature_sets.items():
            model = LogExpansionRidge(alpha, min_coverage).fit(train, features)
            test["pred_" + name] = model.predict(test)
        outputs.append(test)
    if not outputs:
        raise ValueError("Not enough sessions for walk-forward evaluation")
    return pd.concat(outputs, ignore_index=True)


def evaluate(predictions: pd.DataFrame, expansion_threshold=1.5):
    """Macro-average daily metrics; incomplete labels remain in separate audit."""
    rows = []
    for date, group in predictions.groupby("date"):
        valid = group.loc[np.isfinite(group.log_expansion)]
        if len(valid) < 2:
            continue
        for name in [c for c in group if c.startswith("pred_")]:
            g = valid.loc[np.isfinite(valid[name])]
            if len(g) < 2:
                continue
            y, p = g.log_expansion, g[name]
            tied = p.nunique() < 2
            top = g.nlargest(max(1, int(np.ceil(.1 * len(g)))), name)
            rows.append({"date": date, "model": name, "n": len(g),
                         "log_mae": float((p-y).abs().mean()),
                         "rank_ic": np.nan if tied or y.nunique() < 2 else float(p.rank().corr(y.rank())),
                         "top_decile_expansion_rate": np.nan if tied else float(top.expansion_ratio.ge(expansion_threshold).mean()),
                         "universe_expansion_rate": float(g.expansion_ratio.ge(expansion_threshold).mean())})
    return pd.DataFrame(rows)


def similar_history(model, history, query, horizon=5, k=30):
    """Search ALL historical outcomes, excluding the query's own security.

    Output frequency is descriptive, not a calibrated probability. Return raw
    neighbors so same-date/sector concentration can be audited before trading.
    """
    if k < 1 or horizon < 1 or len(query) != 1:
        raise ValueError("One query, k >= 1 and horizon >= 1 required")
    q = query.iloc[0]
    pool = history.loc[history.label_end.lt(q.date)
                       & history.security.ne(q.security)
                       & history.session.mod(horizon).eq(0)
                       & np.isfinite(history.log_expansion)].copy()
    if pool.empty:
        return pool.assign(distance=pd.Series(dtype=float))
    z, zq = model.transform(pool), model.transform(query)[0]
    pool["distance"] = np.sqrt(np.mean((z - zq) ** 2, axis=1))
    # Take at most one observation per security; no repeated adjacent episodes.
    return pool.sort_values("distance", kind="stable").drop_duplicates("security").head(k)
