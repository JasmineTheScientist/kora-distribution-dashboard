"""
Prévision simple du CA mensuel.

Trois modèles volontairement simples sont comparés par validation glissante
(« backtest ») sur les derniers mois connus :

1. Naïf saisonnier : le mois M vaut le mois M de l'année précédente.
2. Naïf saisonnier + tendance : idem, multiplié par la croissance des
   12 derniers mois par rapport aux 12 précédents.
3. Holt-Winters (lissage exponentiel) : tendance amortie additive,
   saisonnalité multiplicative de période 12.

Le modèle dont l'erreur moyenne (MAPE) est la plus faible sur le backtest
est retenu. L'intervalle affiché est empirique : il vient des erreurs
relatives observées pendant le backtest, pas d'une hypothèse théorique.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

SAISON = 12


def _naif_saisonnier(y: pd.Series, h: int) -> np.ndarray:
    return np.array([y.iloc[len(y) - SAISON + (i % SAISON)] for i in range(h)])


def _naif_tendance(y: pd.Series, h: int) -> np.ndarray:
    croissance = y.iloc[-12:].sum() / y.iloc[-24:-12].sum() if len(y) >= 24 else 1.0
    return _naif_saisonnier(y, h) * croissance


def _holt_winters(y: pd.Series, h: int) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        modele = ExponentialSmoothing(
            y, trend="add", damped_trend=True, seasonal="mul",
            seasonal_periods=SAISON, initialization_method="estimated",
        ).fit(optimized=True)
    return np.asarray(modele.forecast(h))


MODELES = {
    "Naïf saisonnier": _naif_saisonnier,
    "Naïf saisonnier + tendance": _naif_tendance,
    "Holt-Winters": _holt_winters,
}


@dataclass
class ResultatPrevision:
    modele: str
    prevision: pd.DataFrame          # mois, prevision, borne_basse, borne_haute
    scores: pd.DataFrame             # modele, MAPE, biais
    backtest: pd.DataFrame           # mois, reel, prevision, modele


def backtest(y: pd.Series, h: int = 3, n_origines: int = 6) -> pd.DataFrame:
    """Validation glissante : pour chaque origine, on entraîne sur le passé
    et on prévoit les h mois suivants, qu'on compare au réel."""
    lignes = []
    n = len(y)
    for k in range(n_origines):
        fin_train = n - h - k
        if fin_train < 2 * SAISON:
            break
        train, test = y.iloc[:fin_train], y.iloc[fin_train:fin_train + h]
        for nom, f in MODELES.items():
            prev = f(train, len(test))
            for j, (mois, reel) in enumerate(test.items()):
                lignes.append({"origine": train.index[-1], "horizon": j + 1, "mois": mois,
                               "modele": nom, "reel": reel, "prevision": prev[j]})
    bt = pd.DataFrame(lignes)
    bt["erreur_rel"] = (bt["prevision"] - bt["reel"]) / bt["reel"]
    return bt


def prevoir(serie_mensuelle: pd.Series, h: int = 3) -> ResultatPrevision:
    """`serie_mensuelle` : CA indexé par le 1er jour de chaque mois, sans trou."""
    y = serie_mensuelle.asfreq("MS").fillna(0)
    bt = backtest(y, h=min(h, 3))
    scores = (bt.groupby("modele")
              .agg(MAPE=("erreur_rel", lambda e: e.abs().mean()),
                   biais=("erreur_rel", "mean"))
              .reset_index().sort_values("MAPE"))
    meilleur = scores.iloc[0]["modele"]

    prev = MODELES[meilleur](y, h)
    # Intervalle empirique à ~80 % : quantiles 10 % / 90 % des erreurs relatives
    err = bt.loc[bt["modele"] == meilleur, "erreur_rel"]
    q_bas, q_haut = err.quantile(0.10), err.quantile(0.90)
    # prévision = réel × (1 + e)  ⇒  réel = prévision / (1 + e)
    mois = pd.date_range(y.index[-1] + pd.offsets.MonthBegin(1), periods=h, freq="MS")
    out = pd.DataFrame({
        "mois": mois,
        "prevision": prev,
        "borne_basse": prev / (1 + q_haut),
        "borne_haute": prev / (1 + q_bas),
    })
    return ResultatPrevision(meilleur, out, scores, bt)
