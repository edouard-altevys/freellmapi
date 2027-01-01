"""Indicateurs et figures. Règle absolue : la ligne t n'utilise que des données <= t."""
import numpy as np
import pandas as pd


def volatility(close, span=180):
    return np.log(close).diff().ewm(span=span, min_periods=60).std()


def atr(bars, span=42):
    c1 = bars["close"].shift()
    tr = np.maximum(bars["high"] - bars["low"],
                    np.maximum((bars["high"] - c1).abs(), (bars["low"] - c1).abs()))
    return tr.ewm(span=span, min_periods=20).mean()


def trend_score(close, vol):
    """Suivi de tendance classique, de 1 semaine à 4 mois. Entre -1 et 1."""
    logp = np.log(close)
    parts = [np.tanh((logp - logp.shift(n)) / (vol * np.sqrt(n))) for n in (42, 84, 168, 360, 720)]
    return sum(parts) / len(parts)


def build(bars, cfg):
    o, h, l, c = (bars[k] for k in ("open", "high", "low", "close"))
    logp, vol, a = np.log(c), volatility(c), atr(bars)
    r = logp.diff()
    f = {}

    # Élan et tendance
    for n in (1, 3, 6, 18, 42, 84, 180, 360):
        f[f"ret_{n}"] = (logp - logp.shift(n)) / (vol * np.sqrt(n))
    for fast, slow in ((6, 24), (24, 96), (96, 384)):
        f[f"ema_{fast}_{slow}"] = (c.ewm(span=fast).mean() - c.ewm(span=slow).mean()) / a
    macd = c.ewm(span=12).mean() - c.ewm(span=26).mean()
    f["macd_hist"] = (macd - macd.ewm(span=9).mean()) / a

    # Cassures : place du prix dans son couloir
    for n in (30, 120, 330):
        hi, lo = h.rolling(n).max(), l.rolling(n).min()
        f[f"channel_{n}"] = (c - lo) / (hi - lo)

    # Excès (surachat / survente)
    up = r.clip(lower=0).ewm(alpha=1 / 14).mean()
    dn = (-r.clip(upper=0)).ewm(alpha=1 / 14).mean()
    f["rsi"] = up / (up + dn)
    sd = c.rolling(20).std()
    f["bollinger"] = (c - c.rolling(20).mean()) / sd

    # Volatilité et volume
    f["vol_ratio"] = r.rolling(18).std() / vol
    width = sd / c
    f["squeeze"] = width / width.rolling(180).mean()
    f["volume"] = np.log((bars["volume"].rolling(6).mean() + 1)
                         / (bars["volume"].rolling(180).mean() + 1))
    f["buy_pressure"] = bars["taker"].rolling(18).sum() / bars["volume"].rolling(18).sum() - 0.5

    # Figures en chandeliers
    rng = (h - l).where(h > l)
    body = c - o
    f["body"] = body / rng
    f["upper_wick"] = (h - np.maximum(o, c)) / rng
    f["lower_wick"] = (np.minimum(o, c) - l) / rng
    o1, c1, b1 = o.shift(), c.shift(), body.shift()
    f["engulfing"] = (((body > 0) & (b1 < 0) & (c >= o1) & (o <= c1)).astype(float)
                      - ((body < 0) & (b1 > 0) & (c <= o1) & (o >= c1)).astype(float))
    small = body.abs() < 0.35 * rng
    f["hammer"] = ((small & (f["lower_wick"] > 0.6) & (f["ret_18"] < 0)).astype(float)
                   - (small & (f["upper_wick"] > 0.6) & (f["ret_18"] > 0)).astype(float))
    f["three_in_row"] = np.sign(body).rolling(3).sum() / 3

    # Doubles creux / sommets : retour près d'un extrême vieux d'au moins 2 jours
    old_lo, old_hi = l.shift(12).rolling(120).min(), h.shift(12).rolling(120).max()
    f["near_old_low"] = ((c - old_lo) / a).clip(-10, 10)
    f["near_old_high"] = ((old_hi - c) / a).clip(-10, 10)

    # Contexte de marché
    f["rel_strength"] = f["ret_180"].rank(axis=1, pct=True)
    live = c.notna()
    for name, s in {
        "btc_42": f["ret_42"]["BTC"], "btc_180": f["ret_180"]["BTC"],
        "breadth": f["ret_84"].gt(0).where(live).mean(axis=1),
    }.items():
        f[name] = pd.DataFrame({k: s for k in c.columns})
    return {k: v.where(live).replace([np.inf, -np.inf], np.nan) for k, v in f.items()}


def to_long(feats):
    """Dict de tableaux -> une ligne par (heure, actif)."""
    ref = next(iter(feats.values()))
    idx = pd.MultiIndex.from_product([ref.index, ref.columns], names=["time", "coin"])
    X = pd.DataFrame({k: v.to_numpy(dtype=float).ravel() for k, v in feats.items()}, index=idx)
    return X[X["ret_360"].notna()]


def target(close, cfg):
    """1 si le prix est plus haut dans `horizon` bougies ; vide si l'avenir est inconnu."""
    fwd = close.shift(-cfg.horizon) / close - 1
    return (fwd > 0).astype(float).where(fwd.notna())
