"""Verrou avant l'argent réel : l'agent doit avoir fait ses preuves en simulation."""
import json
import time

from .agent import STATE, fingerprint

MIN_DAYS, MIN_COVERAGE, MAX_PAPER_DD, MIN_CAPITAL = 30, 0.90, 0.10, 200


def track_record(cfg, now=None):
    """[(libellé, réussi, détail)] à partir du journal de simulation."""
    now = now or time.time()
    path = STATE / "paper.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    rows = [r for r in rows if r["strategy"] == fingerprint(cfg)]
    steps = [r for r in rows if r["event"] == "step"]
    if not steps:
        return [("Simulation avec la stratégie actuelle", False, "aucune")]
    days = (steps[-1]["time"] - steps[0]["time"]) / 86400
    slots = {int(r["time"] // (cfg.bar_hours * 3600)) for r in steps}
    coverage = len(slots) / (max(slots) - min(slots) + 1)
    peak, dd = 0.0, 0.0
    for r in steps:
        peak = max(peak, r["equity"])
        dd = max(dd, 1 - r["equity"] / peak)
    fresh = now - steps[-1]["time"] < 86400
    return [
        ("Durée de la simulation", days >= MIN_DAYS, f"{days:.1f} jours sur {MIN_DAYS}"),
        ("Régularité", coverage >= MIN_COVERAGE, f"{coverage:.0%} des bougies traitées"),
        ("Baisse maximale en simulation", dd <= MAX_PAPER_DD, f"{dd:.1%} (max {MAX_PAPER_DD:.0%})"),
        ("Simulation récente", fresh, "moins de 24 h" if fresh else "interrompue"),
        ("Aucun arrêt d'urgence", not any(r.get("status") == "kill" for r in rows), ""),
    ]


def account(broker, capital, first_start):
    """Contrôles du compte réel. Aucun ordre n'est envoyé."""
    value = broker.account_value()
    out = [("Capital confié", capital >= MIN_CAPITAL, f"{capital:.0f} $ (minimum {MIN_CAPITAL} $)"),
           ("Fonds sur le compte", value >= capital or not first_start, f"{value:.2f} $")]
    if first_start:
        orders = broker.ex.fetch_open_orders()
        out.append(("Compte vide de positions et d'ordres",
                    not broker.positions() and not orders, "utilisez un compte dédié"))
    return out
