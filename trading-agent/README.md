# Agent de trading autonome

Il analyse 10 cryptos toutes les 4 heures, parie à la hausse ou à la baisse et gère le risque sans demander d'autorisation. Il démarre en **simulation** (vrais prix, argent fictif). L'argent réel reste verrouillé tant qu'il n'a pas fait ses preuves.

> Aucun système ne garantit un gain. N'y mettez que de l'argent que vous pouvez perdre en entier.

## Résultats mesurés

Frais, glissement et coût de financement compris.

| Période | Agent | Pire baisse | Bitcoin conservé | Sharpe (intervalle à 90 %) |
|---|---|---|---|---|
| Mise au point, 2020 à juin 2025 | +240 % (25 %/an) | -16 % | +1365 % | 1,46 (0,88 à 2,32) |
| **Contrôle, juillet 2025 à décembre 2026** | **+15,9 % (10 %/an)** | **-13 %** | -53 % | **0,70 (-0,75 à 1,85)** |

Seule la deuxième ligne compte vraiment : la stratégie a été figée dans git avant que cette période soit regardée. L'intervalle passe sous zéro, donc 18 mois ne suffisent pas à écarter la chance.

À savoir :

- Une dizaine de variantes ont été comparées sur la période de mise au point, ce qui embellit son résultat.
- Les 10 cryptos sont des survivantes, choisies aujourd'hui. Cela embellit aussi le passé.
- Les figures et chandeliers seuls prédisent à peine mieux que le hasard (AUC 0,52) et perdent de l'argent une fois les frais payés. Ils ne pèsent que 25 % de la décision, la tendance 75 %.

## Utilisation

```bash
cd trading-agent
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

python -m trader backtest              # rejoue le passé
python -m trader paper --capital 1000  # simulation en continu
python -m trader status                # capital et positions
python -m trader check                 # prêt pour l'argent réel ?
python -m trader pause --hours 24      # ferme tout et attend
python -m trader stop                  # ferme tout et reste arrêté
python -m trader resume                # lève l'arrêt ou la pause
```

L'agent doit tourner sur une machine allumée en permanence (petit serveur, Raspberry Pi). `pause` et `stop` agissent au passage suivant, 5 minutes au plus, et seulement si l'agent tourne.

## Protections

| Risque | Réponse |
|---|---|
| Trop miser | Jamais plus que le capital confié, 25 % maximum par crypto |
| Mauvaise position | Stop posé chez Kraken, actif même si l'agent tombe en panne |
| Stop impossible à poser | La position est fermée aussitôt |
| Mauvaise journée | -4 % en 24 h : tout est fermé, pause de 24 h |
| Stratégie qui ne marche plus | -20 % depuis le plus haut : arrêt jusqu'à votre `resume` |
| Données fausses ou périmées | Prix comparé entre Binance et Kraken ; en cas de doute, aucun ordre |
| Coupure réseau pendant un ordre | Les positions réelles sont relues avant toute nouvelle décision |

Un stop limite la perte, il ne la garantit pas : lors d'un krach, il peut s'exécuter bien plus bas.

## Compte démo Deribit

`python -m trader demo --capital 1000` passe une décision avec de vrais ordres et de l'argent fictif sur [test.deribit.com](https://test.deribit.com). Ce mode refuse toute autre adresse.

Il vérifie le mécanisme : ordres, stops, lecture des positions. Il ne mesure pas les gains, car les prix de cette bourse de test sont peu réalistes. Les cryptos dont le prix n'y est pas fiable sont ignorées. Pour juger la stratégie, utilisez `paper`.

Il lui faut une clé de test, avec les droits `account:read` et `trade:read_write` et sans accès au portefeuille (`wallet:none`), dans `DERIBIT_TEST_ID` et `DERIBIT_TEST_SECRET`.

## Passer en argent réel

`live` refuse de démarrer sans au moins 30 jours de simulation régulière, avec une baisse sous 10 % et sans arrêt d'urgence. Changer un réglage ou une règle remet ce compteur à zéro.

1. Ouvrez un compte Kraken Futures **réservé à l'agent**, après avoir vérifié que vous y avez droit dans votre pays.
2. Créez une clé API qui autorise le trading mais **pas les retraits**.
3. Mettez-la dans les variables `KRAKEN_FUTURES_KEY` et `KRAKEN_FUTURES_SECRET`, jamais dans un fichier du dépôt ni dans une conversation.
4. Lancez `python -m trader live --capital 200`. Ce lancement vaut autorisation : l'agent trade ensuite seul.

Pendant qu'il tourne, ne tradez pas à la main sur ce compte. Un retrait est compté comme une perte et un dépôt comme un gain.

**Limite connue :** les ordres réels n'ont été testés que contre une fausse bourse, jamais sur un vrai compte. Surveillez de près les premiers jours, avec le montant minimal.

## Pourquoi un modèle de langage ne décide pas

- Ses décisions passées ne peuvent pas être testées honnêtement : il connaît déjà l'histoire.
- [StockBench](https://arxiv.org/abs/2510.02209) conclut que la plupart des agents de ce type peinent à battre un simple achat conservé. Dans [LiveTradeBench](https://arxiv.org/abs/2511.03628), les résultats varient fortement d'un marché à l'autre.

Un assistant comme Claude peut en revanche surveiller le journal et utiliser `pause` ou `stop`.

Les protections et le test anti-triche des indicateurs s'inspirent de [Freqtrade](https://www.freqtrade.io/). Aucun code n'en a été copié.

## Tests

```bash
python -m pytest -q
```
