"""Rejeu du passé, bougie par bougie, avec frais, glissement, financement et stops."""
import numpy as np
import pandas as pd

from . import features, risk


def rolling_cov(returns, i, n=540):
    r = returns[max(0, i - n + 1):i + 1]
    r = np.where(np.isfinite(r), r, 0.0)
    return r.T @ r / len(r)


def run(bars, funding, score, cfg, start, end=None, kill=True):
    """La décision prise à la clôture t s'exécute au prix de t et rapporte de t à t+1."""
    c = bars["close"]
    vol = features.volatility(c).to_numpy()
    atr = features.atr(bars).to_numpy()
    rets = np.log(c).diff().to_numpy()
    sc = score.reindex(c.index).to_numpy(dtype=float)
    P, O, H, L = (bars[k].to_numpy() for k in ("close", "open", "high", "low"))
    F = funding.reindex(c.index).to_numpy()
    idx = c.index
    lo = idx.searchsorted(pd.Timestamp(start, tz="UTC"))
    hi = idx.searchsorted(pd.Timestamp(end, tz="UTC")) if end else len(idx)
    n = P.shape[1]
    equity, qty, entry = 1.0, np.zeros(n), np.zeros(n)
    stop, cool = np.full(n, np.nan), np.zeros(n, int)
    guard = risk.Guard(cfg)
    cost_rate = cfg.fee + cfg.slippage
    curve, gross, net, fees, orders, stops, pauses, killed = [], [], [], 0.0, 0, 0, 0, None

    def trade(j, new_qty, price):
        nonlocal equity, fees, orders
        d = new_qty - qty[j]
        entry[j] = risk.new_entry(qty[j], entry[j], d, price)
        cost = abs(d) * price * cost_rate
        equity -= cost
        fees += cost
        orders += 1
        qty[j] = new_qty

    for i in range(lo, hi):
        if i > lo:
            for j in np.flatnonzero(qty):
                side, px = np.sign(qty[j]), P[i, j]
                hit = L[i, j] <= stop[j] if side > 0 else H[i, j] >= stop[j]
                if hit:  # en cas de saut, on sort au prix d'ouverture, pire que le stop
                    px = min(stop[j], O[i, j]) if side > 0 else max(stop[j], O[i, j])
                equity += qty[j] * (px - P[i - 1, j]) - qty[j] * px * F[i, j]
                if hit:
                    trade(j, 0.0, px)
                    stops += 1
                    cool[j] = cfg.stop_cooldown
        cool = np.maximum(cool - 1, 0)
        was_paused = guard.paused_until
        status = guard.update(idx[i].timestamp(), equity)
        if status == "kill":
            killed = killed or idx[i]
            if not kill:
                guard.killed, guard.peak, status = False, equity, "ok"
        pauses += guard.paused_until != was_paused
        if status == "ok":
            want = risk.target_weights(np.where(cool > 0, np.nan, sc[i]), vol[i],
                                       rolling_cov(rets, i), cfg)
        else:
            want = np.zeros(n)
        for j in range(n):
            if np.isfinite(P[i, j]) and risk.should_trade(qty[j] * P[i, j] / equity, want[j], cfg):
                trade(j, want[j] * equity / P[i, j], P[i, j])
            if qty[j]:
                stop[j] = risk.stop_price(entry[j], np.sign(qty[j]), atr[i, j], cfg)
        e = np.where(qty != 0, qty * np.nan_to_num(P[i]), 0) / equity
        curve.append(equity)
        gross.append(np.abs(e).sum())
        net.append(e.sum())
    return {"equity": pd.Series(curve, idx[lo:hi]), "gross": np.mean(gross), "net": np.mean(net),
            "fees": fees, "orders": orders, "stops": stops, "pauses": pauses, "killed": killed}


def stats(eq, cfg):
    r = eq.pct_change().dropna()
    years = len(r) / cfg.bars_per_year
    ann = np.sqrt(cfg.bars_per_year)
    return {"total": eq.iloc[-1] / eq.iloc[0] - 1,
            "cagr": (eq.iloc[-1] / eq.iloc[0]) ** (1 / years) - 1,
            "vol": r.std() * ann,
            "sharpe": r.mean() / r.std() * ann if r.std() > 0 else 0.0,
            "max_dd": (eq / eq.cummax() - 1).min()}


def sharpe_interval(eq, cfg, n=2000, block=30, seed=0):
    """Intervalle à 90 % du Sharpe par rééchantillonnage de blocs de 30 jours."""
    d = eq.resample("1D").last().pct_change().dropna().to_numpy()
    rng = np.random.default_rng(seed)
    k = int(np.ceil(len(d) / block))
    starts = rng.integers(0, max(len(d) - block, 1), (n, k))
    s = d[(starts[:, :, None] + np.arange(block)).reshape(n, -1)]
    sh = s.mean(1) / s.std(1) * np.sqrt(365.25)
    return np.percentile(sh, [5, 95])


def buy_hold(bars, start, end=None, coins=None):
    c = bars["close"].loc[start:end]
    c = c[coins] if coins else c.dropna(axis=1, how="any")
    return (c / c.iloc[0]).mean(axis=1)
