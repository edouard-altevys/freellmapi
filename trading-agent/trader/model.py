"""Estimation de P(hausse à 3 jours), entraînée uniquement sur le passé."""
import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import features


class Ensemble:
    """Arbres (non linéaire) + régression logistique (stable), moyennés."""

    def fit(self, X, y):
        self.columns = list(X.columns)
        self.trees = HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.03, max_iter=200, min_samples_leaf=500,
            l2_regularization=10.0, early_stopping=False, random_state=0).fit(X, y)
        self.linear = make_pipeline(SimpleImputer(), StandardScaler(),
                                    LogisticRegression(alpha=100, max_iter=500)).fit(X, y)
        return self

    def predict(self, X):
        X = X[self.columns]
        return (self.trees.predict_proba(X)[:, 1] + self.linear.predict_proba(X)[:, 1]) / 2


def training_set(X, y, cutoff, cfg):
    """Exemples dont le RÉSULTAT était déjà connu à `cutoff` (pas seulement l'entrée)."""
    t = X.index.get_level_values("time")
    known = t + pd.Timedelta(hours=cfg.bar_hours * cfg.horizon) <= cutoff
    bar = pd.factorize(t)[0]
    ok = known & (bar % cfg.train_stride == 0) & y.notna().to_numpy()
    return X[ok], y[ok]


def _long(bars, cfg):
    X = features.to_long(features.build(bars, cfg))
    y = features.target(bars["close"], cfg).stack(future_stack=True).reindex(X.index)
    return X, y


def walk_forward(bars, cfg, start):
    """Probabilités hors échantillon : réentraîne tous les `refit_days`, prédit la suite."""
    X, y = _long(bars, cfg)
    t = X.index.get_level_values("time")
    cuts = pd.date_range(start, bars["close"].index[-1], freq=f"{cfg.refit_days}D")
    out = []
    for i, cut in enumerate(cuts):
        end = cuts[i + 1] if i + 1 < len(cuts) else t.max() + pd.Timedelta(hours=1)
        test = X[(t >= cut) & (t < end)]
        if len(test):
            m = Ensemble().fit(*training_set(X, y, cut, cfg))
            out.append(pd.Series(m.predict(test), index=test.index))
    return pd.concat(out).unstack("coin").reindex(columns=list(cfg.universe))


def train_latest(bars, cfg, path):
    X, y = _long(bars, cfg)
    now = bars["close"].index[-1]
    m = Ensemble().fit(*training_set(X, y, now, cfg))
    m.trained_at = now
    path.parent.mkdir(exist_ok=True)
    joblib.dump(m, path)
    return m


def combine(prob, trend, cfg):
    """Signal final entre -1 (baisse) et 1 (hausse)."""
    prob = prob.reindex(index=trend.index, columns=trend.columns)
    ml = ((prob - 0.5) / cfg.prob_scale).clip(-1, 1).fillna(0)
    return (cfg.trend_share * trend + (1 - cfg.trend_share) * ml).clip(-1, 1)
