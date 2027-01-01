"""Exécution : simulateur, compte démo Deribit et compte réel Kraken Futures."""
import base64
import os
import time

import ccxt

from . import risk


def connect(key="", secret=""):
    return ccxt.krakenfutures({
        "apiKey": key, "secret": secret, "enableRateLimit": True, "timeout": 20000,
        "requests_trust_env": True, "verify": os.environ.get("REQUESTS_CA_BUNDLE") or True})


class Quotes:
    """Prix et arrondis de Kraken, communs à la simulation et au réel."""

    def __init__(self, cfg, exchange):
        self.cfg, self.ex = cfg, exchange
        self.symbols = self.symbol_map(cfg)
        self.ex.load_markets()

    @staticmethod
    def symbol_map(cfg):
        return cfg.universe

    def tickers(self):
        return {c: self.ex.fetch_ticker(s) for c, s in self.symbols.items()}

    def quotes(self):
        """{actif: (achat, vente)} ; un actif sans prix fiable est absent."""
        out = {}
        for coin, t in self.tickers().items():
            bid, ask = t.get("bid"), t.get("ask")
            if bid and ask and 0 < bid <= ask and ask / bid - 1 < 0.01:
                out[coin] = (bid, ask)
        return out

    def round(self, coin, qty):
        try:
            q = float(self.ex.amount_to_precision(self.symbols[coin], abs(qty)))
        except ccxt.InvalidOrder:  # sous la taille minimale
            return 0.0
        return q if qty > 0 else -q


class Paper(Quotes):
    """Aucun ordre n'est envoyé. Frais, glissement, financement et stops sont simulés."""

    def __init__(self, cfg, exchange, state, capital):
        super().__init__(cfg, exchange)
        self.s = state
        if "cash" not in state:
            state.update(cash=capital, pos={}, stops={}, checked=time.time())

    def positions(self):
        return {c: tuple(v) for c, v in self.s["pos"].items()}

    def equity(self, quotes):
        mids = self.s.setdefault("mids", {})  # garde le dernier prix connu si un prix manque
        mids.update({c: sum(q) / 2 for c, q in quotes.items()})
        return self.s["cash"] + sum(q * (mids.get(c, e) - e) for c, (q, e) in self.positions().items())

    def _fill(self, coin, delta, price):
        q, e = self.s["pos"].get(coin, (0.0, 0.0))
        after = round(q + delta, 10)
        closed = min(abs(q), abs(delta)) if q * delta < 0 else 0.0
        self.s["cash"] += closed * (price - e) * (1 if q > 0 else -1) - abs(delta) * price * self.cfg.fee
        if after:
            self.s["pos"][coin] = [after, risk.new_entry(q, e, delta, price)]
        else:
            self.s["pos"].pop(coin, None)
            self.s["stops"].pop(coin, None)

    def order(self, coin, delta, quote, reduce_only=False):
        side = 1 if delta > 0 else -1
        mid = sum(quote) / 2
        if mid <= 0:
            raise RuntimeError(f"pas de prix pour {coin}")
        price = max(quote[1], mid * (1 + self.cfg.slippage)) if side > 0 \
            else min(quote[0], mid * (1 - self.cfg.slippage))
        self._fill(coin, delta, price)
        return price

    def set_stop(self, coin, qty, stop):
        self.s["stops"][coin] = stop

    def sync(self, quotes, now):
        """Financement et stops touchés depuis le dernier passage."""
        hours = max(now - self.s["checked"], 0) / 3600
        for coin, (q, _) in self.positions().items():
            if coin not in quotes:
                continue
            bid, ask = quotes[coin]
            if q > 0:
                self.s["cash"] -= q * bid * self.cfg.paper_funding_8h * hours / 8
            lows, highs = [bid], [ask]
            if hours > 0.3:
                for t, _, h, l, *_ in self.ex.fetch_ohlcv(
                        self.symbols[coin], "15m", since=int(self.s["checked"] * 1000)):
                    if t >= self.s["checked"] * 1000:
                        lows.append(l)
                        highs.append(h)
            stop = self.s["stops"].get(coin)
            if stop and (min(lows) <= stop if q > 0 else max(highs) >= stop):
                worst = min(stop, bid) if q > 0 else max(stop, ask)
                self._fill(coin, -q, worst * (1 - self.cfg.slippage if q > 0 else 1 + self.cfg.slippage))
        self.s["checked"] = now


class Live(Quotes):
    """Compte réel. La bourse fait foi : positions et capital sont relus à chaque passage."""

    STOP_PARAMS = {"triggerSignal": "mark"}

    def __init__(self, cfg, exchange, state, capital):
        super().__init__(cfg, exchange)
        self.s, self.capital = state, capital
        self.by_symbol = {s: c for c, s in self.symbols.items()}
        state.setdefault("start_value", self.account_value())

    def account_value(self):
        flex = self.ex.fetch_balance()["info"]["accounts"]["flex"]
        return float(flex["portfolioValue"])

    def equity(self, quotes=None):
        """Capital confié + gains et pertes depuis le départ. Le reste du compte est ignoré."""
        return self.capital + self.account_value() - self.s["start_value"]

    def positions(self):
        out = {}
        for p in self.ex.fetch_positions():
            coin, size = self.by_symbol.get(p["symbol"]), float(p["contracts"] or 0)
            if coin and size:
                out[coin] = (size if p["side"] == "long" else -size, float(p["entryPrice"]))
        return out

    def order(self, coin, delta, quote, reduce_only=False):
        params = {"reduceOnly": True} if reduce_only else {}
        o = self.ex.create_order(self.symbols[coin], "market",
                                 "buy" if delta > 0 else "sell", abs(delta), None, params)
        if o.get("status") in ("rejected", "canceled", "expired"):
            raise ccxt.InvalidOrder(f"ordre {coin} refusé : {o.get('info')}")
        return o.get("average") or sum(quote) / 2

    def _stops(self, coin):
        return [o["id"] for o in self.ex.fetch_open_orders(self.symbols[coin])]

    def set_stop(self, coin, qty, stop):
        """Pose le nouveau stop AVANT de retirer l'ancien : jamais de position sans protection."""
        old = self._stops(coin)
        self.ex.create_order(self.symbols[coin], "market", "sell" if qty > 0 else "buy",
                             abs(qty), None, {"stopLossPrice": stop, **self.STOP_PARAMS})
        for oid in old:
            self._cancel(coin, oid)

    def _cancel(self, coin, oid):
        try:
            self.ex.cancel_order(oid, self.symbols[coin])
        except ccxt.OrderNotFound:
            pass  # déjà exécuté ou annulé

    def sync(self, quotes, now):
        """Retire les stops orphelins des positions fermées."""
        held = self.positions()
        for coin in self.symbols:
            if coin not in held:
                for oid in self._stops(coin):
                    self._cancel(coin, oid)


TESTNET = "https://test.deribit.com"


class DeribitTest(ccxt.deribit):
    """Bourse de TEST de Deribit : argent fictif, vrais ordres."""

    def sign(self, path, api=["public"], method="GET", params={}):
        out = super().sign(path, api, method, params)
        if not out["url"].startswith(TESTNET + "/"):
            raise ccxt.PermissionDenied("le mode démo ne parle qu'à la bourse de test")
        if api[0] == "private":  # identifiants simples, remplaçables par le coffre de l'environnement
            pair = base64.b64encode(f"{self.apiKey}:{self.secret}".encode()).decode()
            out["headers"] = {"Authorization": f"Basic {pair}"}
        return out


def connect_demo():
    ex = DeribitTest({
        "apiKey": os.environ.get("DERIBIT_TEST_ID", "coffre"),
        "secret": os.environ.get("DERIBIT_TEST_SECRET", "coffre"),
        "enableRateLimit": True, "rateLimit": 400, "timeout": 20000,
        "requests_trust_env": True, "verify": os.environ.get("REQUESTS_CA_BUNDLE") or True})
    ex.set_sandbox_mode(True)
    return ex


class Demo(Live):
    """Même code que le réel, sur la bourse de test. Sert à vérifier les ordres, pas les gains."""

    STOP_PARAMS = {"trigger": "mark_price", "reduceOnly": True}

    @staticmethod
    def symbol_map(cfg):
        return {c: f"{c}/USDC:USDC" for c in cfg.universe}

    def tickers(self):
        t = self.ex.fetch_tickers(None, {"code": "USDC"})
        return {c: t[s] for c, s in self.symbols.items() if s in t}

    def account_value(self):
        return float(self.ex.fetch_balance({"code": "USDC"})["USDC"]["total"] or 0)
