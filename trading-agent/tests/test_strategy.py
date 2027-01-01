import numpy as np
import pandas as pd
import pytest

from trader import backtest, features, model, risk
from trader.config import Config

CFG = Config()


@pytest.fixture(scope="module")
def bars():
    rng = np.random.default_rng(1)
    idx = pd.date_range("2020-01-01", periods=3000, freq="4h", tz="UTC")
    coins = list(CFG.universe)
    r = rng.normal(0, 0.012, (3000, len(coins))) + rng.normal(0, 0.008, (3000, 1))
    c = pd.DataFrame(100 * np.exp(r.cumsum(0)), idx, coins)
    o = c.shift().fillna(100)
    wick = np.abs(rng.normal(0, 0.004, c.shape))
    vol = pd.DataFrame(rng.lognormal(10, 1, c.shape), idx, coins)
    return {"open": o, "close": c, "high": np.maximum(o, c) * (1 + wick),
            "low": np.minimum(o, c) * (1 - wick), "volume": vol, "taker": vol * 0.5}


@pytest.fixture(scope="module")
def no_funding(bars):
    return bars["close"] * 0


def test_no_indicator_sees_the_future(bars):
    """Couper l'avenir ne doit changer aucun indicateur passé (principe de lookahead-analysis)."""
    full = features.build(bars, CFG)
    for cut in (1200, 1999, 2700):
        part = features.build({k: v.iloc[:cut] for k, v in bars.items()}, CFG)
        for name in full:
            np.testing.assert_allclose(part[name].iloc[-1].to_numpy(float),
                                       full[name].iloc[cut - 1].to_numpy(float), rtol=1e-9, err_msg=name)


def test_training_uses_only_known_outcomes(bars):
    X = features.to_long(features.build(bars, CFG))
    y = features.target(bars["close"], CFG).stack(future_stack=True).reindex(X.index)
    cut = bars["close"].index[2000]
    Xt, _ = model.training_set(X, y, cut, CFG)
    last = Xt.index.get_level_values("time").max()
    assert last + pd.Timedelta(hours=CFG.horizon * CFG.bar_hours) <= cut


def test_backtest_past_unchanged_by_future(bars, no_funding):
    score = features.trend_score(bars["close"], features.volatility(bars["close"]))
    a = backtest.run(bars, no_funding, score, CFG, "2020-06-01")["equity"]
    cut = {k: v.iloc[:2500] for k, v in bars.items()}
    b = backtest.run(cut, no_funding, score.iloc[:2500], CFG, "2020-06-01")["equity"]
    np.testing.assert_allclose(a.iloc[:len(b)], b, rtol=1e-12)


def test_backtest_accounting(bars, no_funding):
    """Sans signal, rien ne bouge ; les coûts réduisent toujours le résultat."""
    zero = bars["close"] * 0
    assert (backtest.run(bars, no_funding, zero, CFG, "2020-06-01")["equity"] == 1).all()
    rng = np.random.default_rng(0)
    noise = pd.DataFrame(rng.uniform(-1, 1, zero.shape), zero.index, zero.columns)
    r = backtest.run(bars, no_funding, noise, CFG, "2020-06-01", kill=False)
    assert r["fees"] > 0 and r["equity"].iloc[-1] < 1  # le hasard perd les frais


def test_weights_respect_limits():
    rng = np.random.default_rng(0)
    for _ in range(300):
        n = 10
        vol = rng.uniform(1e-4, 0.05, n)
        A = rng.normal(size=(n, n)) * 0.01
        w = risk.target_weights(rng.uniform(-1, 1, n), vol, A @ A.T, CFG)
        assert np.abs(w).max() <= CFG.max_weight + 1e-9
        assert np.abs(w).sum() <= CFG.max_gross + 1e-9
    w = risk.target_weights(np.full(3, np.nan), np.ones(3), np.eye(3), CFG)
    assert (w == 0).all()


def test_guard_daily_loss_and_kill():
    g = risk.Guard(CFG)
    assert g.update(0, 1000) == "ok"
    assert g.update(3600, 961) == "ok"
    assert g.update(7200, 959) == "pause"          # -4 % en 24 h
    assert g.update(7200 + 86000, 959) == "pause"
    assert g.update(7200 + 86401, 959) == "ok"
    g = risk.Guard(CFG, g.state())                  # survit à un redémarrage
    assert g.update(200000, 799) == "kill"          # -20 % depuis le plus haut
    assert g.update(9e9, 5000) == "kill"            # définitif


def test_average_entry():
    assert risk.new_entry(0, 0, 2, 100) == 100
    assert risk.new_entry(2, 100, 2, 200) == 150
    assert risk.new_entry(4, 150, -1, 300) == 150
    assert risk.new_entry(1, 100, -3, 90) == 90
    assert risk.new_entry(1, 100, -1, 90) == 0
