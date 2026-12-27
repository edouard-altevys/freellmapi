"""python -m trader {backtest,paper,step,check,live,status,pause,stop,resume}"""
import argparse
import logging
import os
import sys
import time

import pandas as pd

from . import agent, backtest, broker, data, features, gate, model
from .config import Config

STATE = agent.STATE


def lock(name):
    """Empêche deux agents de piloter le même compte."""
    STATE.mkdir(exist_ok=True)
    f = open(STATE / f"{name}.lock", "w")
    try:
        import fcntl
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except ImportError:
        pass  # Windows
    except OSError:
        sys.exit(f"Un agent « {name} » tourne déjà.")
    return f


def make_paper(cfg, capital):
    path = STATE / "paper.json"
    s = agent.read_json(path)
    capital = s.setdefault("capital", capital)
    b = broker.Paper(cfg, broker.connect(), s, capital)
    return agent.Agent(cfg, b, s, path, cap=float("inf"))


def make_live(cfg, capital):
    key, secret = os.environ.get("KRAKEN_FUTURES_KEY"), os.environ.get("KRAKEN_FUTURES_SECRET")
    if not key or not secret:
        sys.exit("Clés absentes : définissez KRAKEN_FUTURES_KEY et KRAKEN_FUTURES_SECRET.")
    path = STATE / "live.json"
    s = agent.read_json(path)
    first = not s
    if s.get("capital", capital) != capital:
        sys.exit(f"L'agent a démarré avec {s['capital']} $. Relancez avec ce montant.")
    s["capital"] = capital
    b = broker.Live(cfg, broker.connect(key, secret), s, capital)
    checks = (gate.track_record(cfg) if first else []) + gate.account(b, capital, first)
    if not show(checks):
        sys.exit("Refusé : aucun ordre réel n'a été envoyé.")
    return agent.Agent(cfg, b, s, path, cap=capital)


def make_demo(cfg, capital):
    path = STATE / "demo.json"
    s = agent.read_json(path)
    capital = s.setdefault("capital", capital)
    b = broker.Demo(cfg, broker.connect_demo(), s, capital)
    if b.account_value() <= 0:
        sys.exit("Le compte de test est vide : ajoutez des USDC fictifs.")
    return agent.Agent(cfg, b, s, path, cap=capital)


def show(checks):
    for name, ok, detail in checks:
        print(f"  {'OK ' if ok else 'NON'}  {name} : {detail}")
    return all(ok for _, ok, _ in checks)


def cmd_backtest(cfg):
    print("Téléchargement des données (la première fois est longue)...")
    bars = data.load_bars(cfg)
    funding = data.load_funding(cfg, bars["close"].index)
    print("Entraînement glissant : chaque prévision n'utilise que le passé...")
    prob = model.walk_forward(bars, cfg, pd.Timestamp("2020-01-01", tz="UTC"))
    score = model.combine(prob, features.trend_score(bars["close"], features.volatility(bars["close"])), cfg)
    for title, a, b in (("Mise au point 2020 -> juin 2025", "2020-01-01", "2025-07-01"),
                        ("Contrôle, juillet 2025 -> aujourd'hui", "2025-07-01", None)):
        print(f"\n{title}")
        r = backtest.run(bars, funding, score, cfg, a, b)
        for name, eq in (("Agent", r["equity"]), ("Bitcoin conservé", backtest.buy_hold(bars, a, b, ["BTC"]))):
            s = backtest.stats(eq, cfg)
            lo, hi = backtest.sharpe_interval(eq, cfg)
            print(f"  {name:17s} total {s['total']:+8.1%}  par an {s['cagr']:+7.1%}  pire baisse {s['max_dd']:7.1%}"
                  f"  Sharpe {s['sharpe']:.2f} [{lo:.2f} ; {hi:.2f}]")


def cmd_status(cfg):
    for name in ("paper", "demo", "live"):
        s = agent.read_json(STATE / f"{name}.json")
        if s:
            hist = s["guard"]["history"]
            print(f"{name} : {s.get('status')}  capital {hist[-1][1] if hist else float('nan'):.2f} $"
                  f"  départ {s['capital']:.2f} $  positions {s.get('expected')}")


def main():
    p = argparse.ArgumentParser(prog="trader")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("backtest", help="rejoue le passé")
    for c, h in (("paper", "simulation en continu"), ("step", "une seule décision simulée"),
                 ("demo", "une décision sur le compte démo Deribit")):
        sub.add_parser(c, help=h).add_argument("--capital", type=float, default=1000)
    sub.add_parser("check", help="l'agent est-il prêt pour l'argent réel ?")
    sub.add_parser("live", help="ARGENT RÉEL").add_argument("--capital", type=float, required=True)
    sub.add_parser("status", help="état des comptes")
    sub.add_parser("pause", help="ferme tout et attend").add_argument("--hours", type=float, default=24)
    sub.add_parser("stop", help="ferme tout et s'arrête de trader")
    sub.add_parser("resume", help="lève un arrêt ou une pause")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = Config()
    STATE.mkdir(exist_ok=True)
    if a.cmd == "backtest":
        cmd_backtest(cfg)
    elif a.cmd == "status":
        cmd_status(cfg)
    elif a.cmd == "check":
        print("PRÊT" if show(gate.track_record(cfg)) else "PAS PRÊT")
    elif a.cmd == "pause":
        agent.PAUSE_FILE.write_text(str(time.time() + a.hours * 3600))
    elif a.cmd == "stop":
        agent.STOP_FILE.touch()
        print("Tout sera fermé au prochain passage (5 minutes au plus si l'agent tourne).")
    elif a.cmd == "resume":
        agent.STOP_FILE.unlink(missing_ok=True)
        agent.PAUSE_FILE.unlink(missing_ok=True)
        for name in ("paper", "demo", "live"):
            path = STATE / f"{name}.json"
            if agent.read_json(path).get("guard", {}).get("killed"):
                held = lock(name)  # l'agent doit être arrêté pour lever un arrêt définitif
                s = agent.read_json(path)
                s["guard"] = {}
                agent.write_json(path, s)
                held.close()
    else:
        name = a.cmd if a.cmd in ("live", "demo") else "paper"
        held = lock(name)
        bot = {"live": make_live, "demo": make_demo, "paper": make_paper}[name](cfg, a.capital)
        bot.step() if a.cmd in ("step", "demo") else bot.run()
        held.close()


if __name__ == "__main__":
    main()
