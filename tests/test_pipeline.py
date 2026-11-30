import numpy as np
import pandas as pd
import pytest

from src.cleaning import (detecter_aberrantes, nettoyer, normaliser_canal,
                          normaliser_ville, parser_dates, parser_prix)
from src.forecast import prevoir
from src.kpis import kpis


def test_dates_trois_formats_sans_inversion_jour_mois():
    s = pd.Series(["2025-03-04 10:00", "04/03/2025", "2025/03/04 10:00:00", "n'importe quoi"])
    d = parser_dates(s)
    assert (d.iloc[:3].dt.month == 3).all() and (d.iloc[:3].dt.day == 4).all()
    assert pd.isna(d.iloc[3])


def test_villes_et_canaux():
    v = normaliser_ville(pd.Series([" COTONOU ", "Cotonu", "Abomey Calavi", "Calavi", "porto novo", "Paris"]))
    assert v.tolist()[:5] == ["Cotonou", "Cotonou", "Abomey-Calavi", "Abomey-Calavi", "Porto-Novo"]
    assert pd.isna(v.iloc[5])
    assert normaliser_canal(pd.Series(["Web", "Gros", "MAGASIN"])).tolist() == ["En ligne", "Grossiste", "Boutique"]


def test_prix():
    assert parser_prix(pd.Series(["1 250", "1250 FCFA", "1250"])).tolist() == [1250, 1250, 1250]


def test_aberrantes_ne_touche_pas_les_grosses_commandes_normales():
    df = pd.DataFrame({"produit": "Riz", "canal": "Grossiste",
                       "quantite": [10, 12, 15, 20, 25, 28, 18, 2000]})
    assert detecter_aberrantes(df).tolist() == [False] * 7 + [True]


def _brut_minimal():
    base = dict(client_id="C1", ville="Cotonou", canal="Boutique", produit="Riz",
                categorie="Épicerie", prix_unitaire="1000", remise=0.0, statut="Livrée")
    lignes = [dict(base, commande_id=f"CMD{i}", date_commande="2025-01-0%d 10:00" % (i + 1), quantite=2.0)
              for i in range(5)]
    lignes.append(dict(lignes[0]))                                       # doublon
    lignes.append(dict(base, commande_id="T", date_commande="2025-01-01 10:00",
                       quantite=1.0, client_id="TEST", produit="Produit test"))
    lignes.append(dict(base, commande_id="F", date_commande="2027-03-15 10:00", quantite=1.0))
    lignes.append(dict(base, commande_id="N", date_commande="2025-01-02 10:00", quantite=np.nan))
    lignes.append(dict(base, commande_id="V", date_commande="2025-01-02 10:00", quantite=1.0, ville=None))
    return pd.DataFrame(lignes)


def test_nettoyage_bout_en_bout():
    propre, rapport = nettoyer(_brut_minimal())
    assert len(propre) == 6                      # 5 normales + celle à ville imputée
    assert (propre["ville"] == "Cotonou").all()  # imputation par la ville du client
    assert propre["ca_net"].sum() == 5 * 2000 + 1000
    assert rapport.lignes_brutes == 10 and rapport.lignes_finales == 6


def test_kpis_ignore_annulees():
    df = pd.DataFrame({"commande_id": ["A", "B", "C"], "client_id": ["1", "2", "1"],
                       "statut": ["Livrée", "Annulée", "Livrée"], "ca_net": [100.0, 999.0, 300.0]})
    k = kpis(df)
    assert k["ca_net"] == 400 and k["commandes"] == 2 and k["panier_moyen"] == 200
    assert k["clients_actifs"] == 1 and k["taux_annulation"] == pytest.approx(1 / 3)


def test_prevision_serie_saisonniere():
    mois = pd.date_range("2023-01-01", periods=36, freq="MS")
    saison = np.tile([1, 1, 1, 1, 1, 1, 0.9, 0.9, 1.1, 1, 1, 1.4], 3)
    y = pd.Series(100 * (1.01 ** np.arange(36)) * saison, index=mois)
    res = prevoir(y, 3)
    assert len(res.prevision) == 3
    assert res.scores["MAPE"].min() < 0.05
    p = res.prevision
    assert (p["borne_basse"] <= p["prevision"]).all() and (p["prevision"] <= p["borne_haute"]).all()
