"""Taille des positions et coupe-circuits. Le même code sert au backtest et au réel."""
import numpy as np


def target_weights(score, vol, cov, cfg):
    """Part signée du capital par actif. vol et cov sont par bougie."""
    ann = np.sqrt(cfg.bars_per_year)
    ok = np.isfinite(score) & np.isfinite(vol) & (vol > 0)
    w = np.zeros(len(score))
    if not ok.any():
        return w
    w[ok] = score[ok] * cfg.target_vol / (vol[ok] * ann) / np.sqrt(ok.sum())
    port_vol = np.sqrt(max(w @ np.nan_to_num(cov) @ w, 0)) * ann
    if port_vol > cfg.target_vol:
        w *= cfg.target_vol / port_vol
    w = np.clip(w, -cfg.max_weight, cfg.max_weight)
    gross = np.abs(w).sum()
    return w * cfg.max_gross / gross if gross > cfg.max_gross else w


def should_trade(current, target, cfg):
    """Évite de payer des frais pour de petits ajustements, sauf pour sortir ou s'inverser."""
    if target == 0 or current * target < 0:
        return abs(target - current) > 1e-9
    return abs(target - current) > cfg.trade_band


def stop_price(entry, side, atr, cfg):
    return max(entry - side * cfg.stop_atr * atr, entry * 0.01)


def new_entry(qty, entry, traded, price):
    """Prix moyen d'entrée après un ordre."""
    after = qty + traded
    if after == 0:
        return 0.0
    if qty == 0 or qty * after < 0:
        return price
    if abs(after) > abs(qty):
        return (abs(qty) * entry + abs(traded) * price) / abs(after)
    return entry


class Guard:
    """Coupe-circuits sur le capital : perte sur 24 h et baisse maximale."""

    def __init__(self, cfg, state=None):
        self.cfg = cfg
        s = state or {}
        self.peak = s.get("peak", 0.0)
        self.history = [tuple(x) for x in s.get("history", [])]
        self.paused_until = s.get("paused_until", 0.0)
        self.killed = s.get("killed", False)

    def state(self):
        return {"peak": self.peak, "history": self.history,
                "paused_until": self.paused_until, "killed": self.killed}

    def update(self, now, equity):
        """Retourne 'ok', 'pause' ou 'kill'. now est en secondes."""
        self.peak = max(self.peak, equity)
        self.history = [(t, e) for t, e in self.history if t >= now - 86400] + [(now, equity)]
        if self.killed or equity <= self.peak * (1 - self.cfg.max_drawdown):
            self.killed = True
            return "kill"
        if now < self.paused_until:
            return "pause"
        if equity <= max(e for _, e in self.history) * (1 - self.cfg.daily_loss):
            self.paused_until = now + 86400
            self.history = []
            return "pause"
        return "ok"
