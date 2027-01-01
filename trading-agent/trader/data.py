"""Données de marché publiques (Binance) : bougies et taux de financement."""
import io
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

API = "https://data-api.binance.vision/api/v3/klines"
ARCHIVE = "https://data.binance.vision/data/futures/um/monthly/fundingRate"
FIELDS = ["open", "high", "low", "close", "volume", "taker"]
CACHE = Path(__file__).resolve().parent.parent / "data"


def _get(url, params=None, tries=5):
    for i in range(tries):
        try:
            r = requests.get(url, params=params, timeout=30)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r
        except requests.RequestException:
            if i == tries - 1:
                raise
            time.sleep(2 ** i)


def _klines(coin, hours, start_ms, now_ms):
    rows = []
    while True:
        batch = _get(API, {"symbol": f"{coin}USDT", "interval": f"{hours}h",
                           "startTime": start_ms, "limit": 1000}).json()
        rows += batch
        if len(batch) < 1000:
            break
        start_ms = batch[-1][0] + 1
    # Une bougie en cours changerait encore : on ne garde que les bougies closes.
    rows = [[r[6] + 1, *map(float, (r[1], r[2], r[3], r[4], r[7], r[10]))]
            for r in rows if r[6] < now_ms]
    df = pd.DataFrame(rows, columns=["time", *FIELDS])
    df["time"] = pd.to_datetime(df["time"], unit="ms", utc=True)
    return df.set_index("time")


def load_bars(cfg, refresh=True, start="2017-08-01", now=None):
    """Dict champ -> tableau temps x actif. L'index est l'heure de CLÔTURE de la bougie."""
    CACHE.mkdir(exist_ok=True)
    now_ms = int((now or time.time()) * 1000)

    def one(coin):
        path = CACHE / f"{coin}_{cfg.bar_hours}h.pkl"
        old = pd.read_pickle(path) if path.exists() else None
        if old is not None and not refresh:
            return old
        since = old.index[-1] if old is not None else pd.Timestamp(start, tz="UTC")
        new = _klines(coin, cfg.bar_hours, int(since.timestamp() * 1000), now_ms)
        df = new if old is None else pd.concat([old, new])
        df = df[~df.index.duplicated(keep="last")].sort_index().astype(float)
        df.to_pickle(path)
        return df

    with ThreadPoolExecutor(5) as ex:
        frames = dict(zip(cfg.universe, ex.map(one, cfg.universe)))
    index = pd.date_range(min(f.index[0] for f in frames.values()),
                          max(f.index[-1] for f in frames.values()),
                          freq=f"{cfg.bar_hours}h")
    bars = {k: pd.DataFrame({c: f[k] for c, f in frames.items()}).reindex(index) for k in FIELDS}
    # Trous (maintenances de la bourse) : prix figé, volume nul.
    bars["close"] = bars["close"].ffill()
    for k in ("open", "high", "low"):
        bars[k] = bars[k].fillna(bars["close"])
    for k in ("volume", "taker"):
        bars[k] = bars[k].fillna(0).where(bars["close"].notna())
    return bars


def load_funding(cfg, index):
    """Taux de financement réellement payés (somme par bougie)."""
    path = CACHE / "funding.pkl"
    if path.exists():
        raw = pd.read_pickle(path)
    else:
        months = pd.period_range("2020-01", index[-1].strftime("%Y-%m"), freq="M")

        def one(job):
            coin, m = job
            r = _get(f"{ARCHIVE}/{coin}USDT/{coin}USDT-fundingRate-{m}.zip")
            if r is None:
                return None
            with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                d = pd.read_csv(z.open(z.namelist()[0]))
            t = pd.to_datetime(d["calc_time"], unit="ms", utc=True).dt.round("h")
            return pd.DataFrame({"time": t, "coin": coin, "rate": d["last_funding_rate"]})

        with ThreadPoolExecutor(8) as ex:
            parts = [p for p in ex.map(one, [(c, m) for c in cfg.universe for m in months])
                     if p is not None]
        raw = pd.concat(parts)
        raw.to_pickle(path)
    raw = raw.assign(time=raw["time"].dt.ceil(f"{cfg.bar_hours}h"))
    f = raw.pivot_table(index="time", columns="coin", values="rate", aggfunc="sum")
    # Mois manquants : on facture le taux de référence du marché.
    known = f.reindex(index).ffill(limit=6).notna()
    f = f.reindex(index).reindex(columns=list(cfg.universe))
    default = 0.0001 * cfg.bar_hours / 8
    return f.where(f.notna(), 0).where(known.reindex(columns=f.columns), default)
