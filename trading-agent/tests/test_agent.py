import json

import ccxt
import numpy as np
import pandas as pd
import pytest

from trader import agent as ag, broker, gate, risk
from trader.config import Config

CFG = Config()
COINS = list(CFG.universe)
T0 = 1_800_000_000 // 14400 * 14400 + 120.0  # 2 minutes après une clôture


class FakeKraken:
    """Imite Kraken Futures : positions, stops, valeur du compte et pannes."""

    def __init__(self, value=1000.0):
        self.price = {s: 100.0 for s in CFG.universe.values()}
        self.value, self.pos, self.stops, self.sent = value, {}, {}, []
        self.fail_order = self.fail_stop = self.lose_reply = False
        self.n = 0

    def load_markets(self): pass
    def amount_to_precision(self, s, q): return f"{int(q * 1000) / 1000}"
    def fetch_ticker(self, s): return {"bid": self.price[s] * 0.9999, "ask": self.price[s] * 1.0001}
    def fetch_ohlcv(self, *a, **k): return []

    def fetch_balance(self):
        pnl = sum(q * (self.price[s] - e) for s, (q, e) in self.pos.items())
        return {"info": {"accounts": {"flex": {"portfolioValue": str(self.value + pnl)}}}}

    def fetch_positions(self):
        return [{"symbol": s, "contracts": abs(q), "side": "long" if q > 0 else "short", "entryPrice": e}
                for s, (q, e) in self.pos.items()]

    def fetch_open_orders(self, s=None):
        return [{"id": i, "symbol": o[0]} for i, o in self.stops.items() if s in (None, o[0])]

    def cancel_order(self, i, s):
        if i not in self.stops:
            raise ccxt.OrderNotFound("x")
        del self.stops[i]

    def create_order(self, s, type_, side, amount, price=None, params={}):
        d = amount if side == "buy" else -amount
        if "stopLossPrice" in params:
            if self.fail_stop:
                raise ccxt.InvalidOrder("stop refusé")
            self.n += 1
            self.stops[self.n] = (s, d, params["stopLossPrice"])
            return {"status": "open"}
        if self.fail_order:
            raise ccxt.InsufficientFunds("refusé")
        q, e = self.pos.get(s, (0.0, 0.0))
        if params.get("reduceOnly"):
            assert q * d < 0 and abs(d) <= abs(q) + 1e-9
        self.sent.append((s, d))
        new = round(q + d, 9)
        self.value += (min(abs(q), abs(d)) * (self.price[s] - e) * np.sign(q)) if q * d < 0 else 0
        self.pos[s] = (new, risk.new_entry(q, e, d, self.price[s]))
        if not new:
            del self.pos[s]
        if self.lose_reply:
            raise ccxt.RequestTimeout("réponse perdue")
        return {"status": "closed", "average": self.price[s]}


class World:
    def __init__(self, tmp_path, live=True, cap=1000.0):
        self.t, self.score, self.age, self.ref = T0, 0.8, 120.0, 100.0
        self.ex = FakeKraken()
        self.dir, self.live, self.cap = tmp_path, live, cap
        self.start()

    def start(self):
        path = self.dir / "acc.json"
        s = ag.read_json(path)
        s.setdefault("capital", self.cap)
        cls = broker.Live if self.live else broker.Paper
        self.bot = ag.Agent(CFG, cls(CFG, self.ex, s, self.cap), s, path, self.cap,
                            signal=self.signal, clock=lambda: self.t)
        if not self.live:
            s["checked"] = self.t

    def signal(self, cfg):
        f = lambda v: pd.Series(v, index=COINS, dtype=float)
        return {"time": pd.Timestamp(self.t - self.age, unit="s", tz="UTC"), "score": f(self.score),
                "prob": f(0.5), "vol": f(0.01), "atr": f(1.0), "close": f(self.ref),
                "cov": np.eye(len(COINS)) * 1e-4}

    def gross(self):
        return sum(abs(q) * self.ex.price[s] for s, (q, _) in self.ex.pos.items())


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(ag, "STOP_FILE", tmp_path / "STOP")
    monkeypatch.setattr(ag, "PAUSE_FILE", tmp_path / "PAUSE")
    monkeypatch.setattr(gate, "STATE", tmp_path)


@pytest.fixture
def w(tmp_path):
    return World(tmp_path)


def test_opens_long_and_short_with_stops(w):
    w.bot.step()
    assert len(w.ex.pos) == 10 and all(q > 0 for q, _ in w.ex.pos.values())
    w.t += 14400
    w.score = -0.8
    w.bot.step()
    assert all(q < 0 for q, _ in w.ex.pos.values())
    assert len(w.ex.stops) == 10  # un seul stop par position, dans le bon sens
    assert all(d > 0 and stop > 100 for _, d, stop in w.ex.stops.values())


def test_never_uses_more_than_entrusted_capital(tmp_path):
    w = World(tmp_path, cap=300.0)
    w.ex.value = 50_000
    w.start()
    w.score = 1.0
    w.bot.step()
    assert 0 < w.gross() <= 300 * CFG.max_gross


def test_lost_reply_does_not_double_the_position(w):
    w.ex.lose_reply = True
    with pytest.raises(ccxt.RequestTimeout):
        w.bot.step()
    w.ex.lose_reply = False
    w.start()  # redémarrage complet
    w.bot.step()
    assert max(abs(q) * 100 for q, _ in w.ex.pos.values()) <= 1000 * CFG.max_weight
    assert len(w.ex.sent) == 10 and len(w.ex.stops) == 10


def test_position_closed_if_stop_cannot_be_placed(w):
    w.ex.fail_stop = True
    w.bot.step()
    assert not w.ex.pos


def test_stop_hit_starts_cooldown(w):
    w.bot.step()
    s = CFG.universe["BTC"]
    del w.ex.pos[s]  # le stop s'est exécuté chez Kraken
    w.t += 300
    w.bot.protect()
    w.t += 14100
    w.bot.step()
    assert s not in w.ex.pos
    w.t += 14400 * CFG.stop_cooldown
    w.bot.step()
    assert s in w.ex.pos


def test_crash_closes_everything_and_stays_closed(w):
    w.score = 1.0
    w.bot.step()
    w.ex.value -= 250
    w.t += 300
    w.bot.protect()
    assert not w.ex.pos and w.bot.s["status"] == "kill"
    w.t += 14400 * 30
    w.start()
    w.bot.step()
    assert not w.ex.pos


def test_daily_loss_pauses_then_resumes(w):
    w.bot.step()
    w.ex.value -= 50
    w.t += 300
    w.bot.protect()
    assert not w.ex.pos and w.bot.s["status"] == "pause"
    w.t += 86400 + 14400
    w.bot.step()
    assert w.ex.pos


def test_stop_and_pause_commands(w):
    w.bot.step()
    ag.STOP_FILE.touch()
    w.bot.protect()
    assert not w.ex.pos
    ag.STOP_FILE.unlink()
    ag.PAUSE_FILE.write_text(str(w.t + 1000))
    w.t += 14400
    w.bot.step()
    assert w.ex.pos and not ag.PAUSE_FILE.exists()


def test_refuses_stale_data_and_bad_prices(w):
    w.age = 6 * 3600
    with pytest.raises(RuntimeError, match="périmées"):
        w.bot.step()
    assert not w.ex.sent
    w.age = 120
    w.ex.price[CFG.universe["ETH"]] = 110.0  # 10 % d'écart entre les deux sources
    w.bot.step()
    assert CFG.universe["ETH"] not in w.ex.pos and len(w.ex.pos) == 9


def test_loop_survives_errors(w):
    w.ex.fail_order = True
    sleeps = []

    def sleep(s):
        sleeps.append(s)
        w.t += s
        if len(sleeps) == 3:
            w.ex.fail_order = False
        if len(sleeps) == 5:
            raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        w.bot.run(sleep=sleep)
    assert sleeps == [60, 60, 60, 300, 300] and len(w.ex.pos) == 10


def test_paper_sends_nothing_and_simulates_stops(tmp_path):
    w = World(tmp_path, live=False)
    w.bot.step()
    assert not w.ex.sent and len(w.bot.broker.positions()) == 10
    before = w.bot.broker.equity({})
    assert before < 1000  # frais et glissement
    s = CFG.universe["BTC"]
    qty = w.bot.broker.positions()["BTC"][0]
    w.ex.price[s] = 90.0  # sous le stop (100 - 8 ATR)
    w.t += 300
    w.bot.protect()
    assert "BTC" not in w.bot.broker.positions()
    assert w.bot.broker.equity({}) == pytest.approx(before - qty * 10, abs=qty * 0.5)


def test_gate(tmp_path):
    assert not all(ok for _, ok, _ in gate.track_record(CFG, T0))

    def journal(days, every=14400, drop=0.0, strategy=None):
        rows = [{"event": "step", "status": "ok", "time": T0 - days * 86400 + i * every,
                 "equity": 1000 * (1 - drop * (i > 50)), "strategy": strategy or ag.fingerprint(CFG)}
                for i in range(int(days * 86400 / every) + 1)]
        (tmp_path / "paper.jsonl").write_text("\n".join(map(json.dumps, rows)))
        return all(ok for _, ok, _ in gate.track_record(CFG, T0))
    assert journal(31)
    assert not journal(10)
    assert not journal(31, every=14400 * 3)
    assert not journal(31, drop=0.12)
    assert not journal(31, strategy="ancienne")


def test_account_gate(w):
    assert all(ok for _, ok, _ in gate.account(w.bot.broker, 500, True))
    assert not all(ok for _, ok, _ in gate.account(w.bot.broker, 5000, True))
    assert not all(ok for _, ok, _ in gate.account(w.bot.broker, 50, True))
    w.bot.step()
    assert not all(ok for _, ok, _ in gate.account(w.bot.broker, 500, True))


def test_demo_can_only_reach_the_test_exchange():
    ex = broker.connect_demo()
    url = ex.sign("get_positions", ["private"], "GET", {"currency": "USDC"})["url"]
    assert url.startswith("https://test.deribit.com/")
    ex.set_sandbox_mode(False)
    with pytest.raises(ccxt.PermissionDenied):
        ex.sign("buy", ["private"], "GET", {})
