"""Banc d'essai hors ligne de règles à court terme. Aucun ordre, aucune clé, aucun état partagé.

Usage : python experiments/short_term/bench.py
Lit les bougies 4 h déjà en cache (trader/data). Chaque règle donne -1, 0 ou +1 à la clôture t ;
le rendement est pris de t à t+1, avec frais et glissement sur chaque changement de position.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[2] / "data"
COINS = ("BTC", "ETH", "SOL", "XRP", "ADA", "LTC", "LINK", "DOGE", "AVAX", "BCH")
COST = 0.0010           # frais + glissement par changement de position (ordre taker)
LEVERAGE = 1.0          # exposition brute par actif, avant volatilité
BARS_PER_YEAR = 365.25 * 6


def load():
    px = {}
    for c in COINS:
        df = pd.read_pickle(DATA / f"{c}_4h.pkl")
        px[c] = df["close"]
    return pd.DataFrame(px).sort_index().ffill()


def rule_breakout(p, n=30):
    """Cassure de plus haut / plus bas sur n bougies (suivi de tendance)."""
    hi, lo = p.rolling(n).max().shift(1), p.rolling(n).min().shift(1)
    return pd.DataFrame(np.where(p > hi, 1, np.where(p < lo, -1, np.nan)), p.index, p.columns).ffill().fillna(0)


def rule_reversion(p, n=20, k=2.0):
    """Retour vers la moyenne : entre sous la bande basse ou au-dessus de la haute, sort à z = 0."""
    m, s = p.rolling(n).mean(), p.rolling(n).std()
    z = ((p - m) / s).to_numpy()
    out = np.zeros_like(z)
    for j in range(z.shape[1]):
        pos = 0
        for i in range(z.shape[0]):
            if np.isnan(z[i, j]):
                continue
            if pos == 0:
                pos = 1 if z[i, j] < -k else (-1 if z[i, j] > k else 0)
            elif (pos == 1 and z[i, j] >= 0) or (pos == -1 and z[i, j] <= 0):
                pos = 0
            out[i, j] = pos
    return pd.DataFrame(out, p.index, p.columns)


def rule_trend(p, fast=10, slow=50):
    """Croisement de moyennes mobiles."""
    return np.sign(p.rolling(fast).mean() - p.rolling(slow).mean()).fillna(0)


def ensemble(*signals):
    """Vote à la majorité des règles : n'agit que si au moins deux règles sont d'accord."""
    s = sum(np.sign(x) for x in signals)
    return np.sign(s).where(s.abs() >= 2, 0)


def backtest(p, sig, label, start=None):
    r = p.pct_change().shift(-1).fillna(0)                    # rendement simple de t à t+1
    vol = r.rolling(42).std().shift(1).fillna(r.std())        # volatilité réalisée, sans regarder le futur
    w = (sig * LEVERAGE * (0.02 / vol.replace(0, np.nan))).clip(-0.25, 0.25).fillna(0)
    turnover = w.diff().abs().fillna(w.abs())
    pnl = (w * r - turnover * COST).mean(axis=1)              # portefeuille à poids égaux, pas une somme
    if start:
        pnl = pnl[pnl.index >= pd.Timestamp(start, tz="UTC")]
    eq = (1 + pnl).cumprod()
    dd = (eq / eq.cummax() - 1).min()
    years = len(pnl) / BARS_PER_YEAR
    cagr = eq.iloc[-1] ** (1 / years) - 1
    sharpe = pnl.mean() / pnl.std() * np.sqrt(BARS_PER_YEAR) if pnl.std() else 0
    per_day = pnl.mean() * 6                                    # rendement moyen par jour
    return dict(regle=label, rendement_total=f"{eq.iloc[-1]-1:+.1%}", cagr=f"{cagr:+.1%}",
                pire_baisse=f"{dd:.1%}", sharpe=round(sharpe, 2), moyenne_par_jour=f"{per_day:+.3%}")


def holdout(p, start="2025-07-01"):
    """Règles figées avant de regarder cette période : aucun réglage n'est refait ici."""
    b, m, t = rule_breakout(p), rule_reversion(p), rule_trend(p)
    return pd.DataFrame([
        backtest(p, b, "cassure 30 (hors échantillon)", start),
        backtest(p, m, "retour moyenne (hors échantillon)", start),
        backtest(p, t, "croisement 10/50 (hors échantillon)", start),
        backtest(p, ensemble(b, m, t), "vote (hors échantillon)", start),
    ])


if __name__ == "__main__":
    p = load()
    print(holdout(p).to_string(index=False))
    print()
    b = rule_breakout(p)
    m = rule_reversion(p)
    t = rule_trend(p)
    rows = [
        backtest(p, b, "cassure 30 bougies"),
        backtest(p, m, "retour moyenne 20 bougies"),
        backtest(p, t, "croisement 10/50"),
        backtest(p, ensemble(b, m, t), "vote des 3 règles"),
    ]
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\nPériode : {p.index[0]:%Y-%m-%d} -> {p.index[-1]:%Y-%m-%d}, {len(p)} bougies de 4 h, {len(COINS)} actifs.")
    print(f"Objectif 100 EUR/jour sur 1000 EUR = 10 %/jour, soit environ {(1.10**365)-1:.1e} par an en composé.")
