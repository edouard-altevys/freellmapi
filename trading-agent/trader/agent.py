"""Boucle autonome : lit le marché, décide, exécute, protège, note tout."""
import hashlib
import json
import logging
import os
import time
from dataclasses import asdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import backtest, data, features, model, risk

ROOT = Path(__file__).resolve().parent.parent
STATE, MODEL = ROOT / "state", ROOT / "models" / "model.pkl"
STOP_FILE, PAUSE_FILE = STATE / "STOP", STATE / "PAUSE"
log = logging.getLogger("trader")


def fingerprint(cfg):
    """Change dès qu'un réglage ou une règle change : l'essai repart alors de zéro."""
    h = hashlib.sha256(json.dumps(asdict(cfg), sort_keys=True).encode())
    for name in ("features", "model", "risk"):
        h.update((Path(__file__).parent / f"{name}.py").read_bytes())
    return h.hexdigest()[:12]


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else {}


def write_json(path, obj):
    """Écriture atomique : une coupure de courant ne corrompt pas l'état."""
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def market_signal(cfg):
    """Score, volatilité, covariance, ATR et prix à la dernière bougie close."""
    bars = data.load_bars(cfg)
    close = bars["close"]
    now = close.index[-1]
    m = joblib.load(MODEL) if MODEL.exists() else None
    if m is None or now - m.trained_at > pd.Timedelta(days=cfg.refit_days):
        log.info("entraînement du modèle sur les données jusqu'à %s", now)
        m = model.train_latest(bars, cfg, MODEL)
    vol = features.volatility(close)
    X = features.to_long(features.build(bars, cfg)).loc[[now]]
    prob = pd.Series(m.predict(X), index=X.index).unstack("coin")
    score = model.combine(prob, features.trend_score(close, vol).loc[[now]], cfg).iloc[0]
    rets = np.log(close).diff().to_numpy()
    return {"time": now, "score": score, "prob": prob.iloc[0], "vol": vol.iloc[-1],
            "atr": features.atr(bars).iloc[-1], "close": close.iloc[-1],
            "cov": backtest.rolling_cov(rets, len(rets) - 1)}


class Agent:
    def __init__(self, cfg, broker, state, path, cap, signal=market_signal, clock=time.time):
        self.cfg, self.broker, self.s, self.path, self.cap = cfg, broker, state, path, cap
        self.signal, self.clock = signal, clock
        self.guard = risk.Guard(cfg, state.get("guard"))
        self.id = fingerprint(cfg)

    def save(self):
        self.s["guard"] = self.guard.state()
        write_json(self.path, self.s)

    def note(self, **event):
        event = {"time": self.clock(), "strategy": self.id, **event}
        with open(self.path.with_suffix(".jsonl"), "a") as f:
            f.write(json.dumps(event) + "\n")
        log.info("%s", {k: v for k, v in event.items() if k not in ("time", "strategy")})

    def flatten(self, reason, quotes):
        failed = []
        for coin, (q, _) in self.broker.positions().items():
            try:  # un échec sur un actif ne doit pas empêcher de fermer les autres
                price = self.broker.order(coin, -q, quotes.get(coin, (0, 0)), reduce_only=True)
                self.note(event="order", coin=coin, qty=-q, price=price, reason=reason)
            except Exception as e:
                failed.append(f"{coin} ({e})")
        self.s["expected"] = {}
        if failed:
            raise RuntimeError("fermeture à refaire : " + ", ".join(failed))

    def protect(self):
        """Contrôle rapide, à chaque passage. Vrai si le trading reste permis."""
        now = self.clock()
        quotes = self.broker.quotes()
        self.broker.sync(quotes, now)
        held = self.broker.positions()
        for coin, q in self.s.get("expected", {}).items():
            if abs(held.get(coin, (0,))[0]) < abs(q) * 0.5:  # fermée sans nous : stop touché
                self.s.setdefault("cooldown", {})[coin] = now + self.cfg.stop_cooldown * self.cfg.bar_hours * 3600
                self.note(event="stop", coin=coin, qty=q)
        self.s["expected"] = {c: q for c, (q, _) in held.items()}

        equity = self.broker.equity(quotes)
        status = self.guard.update(now, equity)
        if STOP_FILE.exists():
            status = "stop"
        elif status == "ok" and PAUSE_FILE.exists():
            if now < float(PAUSE_FILE.read_text()):
                status = "pause"
            else:
                PAUSE_FILE.unlink()
        if status != self.s.get("status"):
            self.note(event="status", status=status, equity=equity)
            self.s["status"] = status
        if status != "ok" and held:
            self.flatten(status, quotes)
        self.save()
        return status == "ok", quotes, equity

    def step(self):
        """Décision complète, une fois par bougie de 4 h."""
        ok, quotes, equity = self.protect()
        cfg, now = self.cfg, self.clock()
        if not ok:
            return self.finish(now, equity)
        sig = self.signal(cfg)
        age = now - sig["time"].timestamp()
        if not 0 <= age < cfg.bar_hours * 3600 + 600:
            raise RuntimeError(f"données périmées ({age / 3600:.1f} h) : aucune décision")

        coins = list(cfg.universe)
        score = sig["score"].reindex(coins).to_numpy(dtype=float).copy()
        for i, c in enumerate(coins):
            ref = sig["close"][c]
            # Prix absent, ou qui diverge entre deux sources indépendantes : on ne touche à rien.
            if c not in quotes or abs(sum(quotes[c]) / 2 / ref - 1) > 0.03:
                quotes.pop(c, None)
                score[i] = np.nan
            if now < self.s.get("cooldown", {}).get(c, 0):
                score[i] = 0.0
        base = min(equity, self.cap)
        want = dict(zip(coins, risk.target_weights(
            score, sig["vol"].reindex(coins).to_numpy(dtype=float), sig["cov"], cfg)))

        held = self.broker.positions()
        # D'abord les réductions, ensuite les augmentations : l'exposition ne déborde jamais.
        def grows(c):
            q = held.get(c, (0.0, 0.0))[0]
            return abs(want[c]) - abs(q * sum(quotes[c]) / 2 / base)
        for c in sorted(quotes, key=grows):
            q, _ = held.get(c, (0.0, 0.0))
            mid = sum(quotes[c]) / 2
            if risk.should_trade(q * mid / base, want[c], cfg):
                delta = self.broker.round(c, want[c] * base / mid - q)
                if want[c] == 0:
                    delta = -q
                if delta:
                    shrink = q * delta < 0 and abs(delta) <= abs(q)
                    price = self.broker.order(c, delta, quotes[c], reduce_only=shrink)
                    self.note(event="order", coin=c, qty=delta, price=price, weight=round(want[c], 4),
                              score=round(float(sig["score"][c]), 3), prob_up=round(float(sig["prob"].get(c, np.nan)), 3))
        self.secure(sig["atr"], quotes)
        return self.finish(now, self.broker.equity(quotes))

    def secure(self, atr, quotes):
        """Chaque position a son stop. Si la pose échoue, la position est fermée."""
        held = self.broker.positions()
        self.s["expected"] = {c: q for c, (q, _) in held.items()}
        for c, (q, entry) in held.items():
            try:
                self.broker.set_stop(c, q, risk.stop_price(entry, np.sign(q), float(atr[c]), self.cfg))
            except Exception as e:
                self.note(event="error", error=f"stop impossible sur {c}, fermeture : {e}")
                self.broker.order(c, -q, quotes.get(c, (0, 0)), reduce_only=True)
                self.s["expected"].pop(c, None)

    def finish(self, now, equity):
        bar = self.cfg.bar_hours * 3600
        self.s["last_bar"] = int(now // bar)
        self.note(event="step", equity=round(equity, 2), status=self.s.get("status"),
                  positions={c: q for c, (q, _) in self.broker.positions().items()})
        self.save()

    def due(self):
        bar = self.cfg.bar_hours * 3600
        now = self.clock()
        return int(now // bar) != self.s.get("last_bar") and now % bar > 60

    def run(self, every=300, sleep=time.sleep):
        failures = 0
        while True:
            try:
                self.step() if self.due() else self.protect()
                failures = 0
            except Exception as e:
                # Rien n'est rejoué à l'aveugle : le passage suivant relit les positions réelles.
                failures += 1
                self.note(event="error", error=f"{type(e).__name__}: {e}"[:300], failures=failures)
            sleep(60 if failures else every)
