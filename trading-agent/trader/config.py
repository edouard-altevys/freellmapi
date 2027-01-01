"""Réglages. Tout ce qui limite le risque est ici."""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Config:
    # pièce -> contrat perpétuel Kraken Futures
    universe: dict = field(default_factory=lambda: {
        c: f"{c}/USD:USD"
        for c in ("BTC", "ETH", "SOL", "XRP", "ADA", "LTC", "LINK", "DOGE", "AVAX", "BCH")
    })
    bar_hours: int = 4

    # Modèle
    horizon: int = 18           # prévision à 3 jours (18 bougies de 4 h)
    refit_days: int = 90        # réentraînement
    train_stride: int = 3       # une bougie sur 3 : les cibles se chevauchent
    trend_share: float = 0.75   # part de la règle de tendance face au modèle statistique
    prob_scale: float = 0.08    # écart à 50 % qui donne un signal maximal

    # Taille des positions
    target_vol: float = 0.20    # volatilité annuelle visée pour le portefeuille
    max_weight: float = 0.25    # exposition max par actif (part du capital)
    max_gross: float = 1.0      # exposition totale max : jamais plus que le capital
    trade_band: float = 0.02    # ignore les ajustements inférieurs à 2 % du capital

    # Protections
    stop_atr: float = 8.0       # stop à 8 ATR de 4 h de l'entrée
    stop_cooldown: int = 6      # bougies sans reprise après un stop
    daily_loss: float = 0.04    # perte sur 24 h -> tout fermer, pause de 24 h
    max_drawdown: float = 0.20  # baisse depuis le plus haut -> arrêt définitif

    # Coûts simulés
    fee: float = 0.0005         # commission taker Kraken Futures
    slippage: float = 0.0005    # glissement par ordre
    paper_funding_8h: float = 0.0001  # payé par les positions acheteuses en simulation

    @property
    def bars_per_year(self) -> float:
        return 365.25 * 24 / self.bar_hours

    @property
    def bars_per_day(self) -> int:
        return 24 // self.bar_hours
