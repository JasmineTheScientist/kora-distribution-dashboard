"""
Génération d'un jeu de données de ventes SIMULÉ pour « Kora Distribution »,
une PME fictive de distribution de produits de grande consommation au Bénin.

⚠️ Toutes les données produites ici sont fictives. Le générateur injecte
volontairement des défauts typiques d'un export réel (doublons, formats de
date mélangés, fautes de saisie, valeurs manquantes, valeurs aberrantes…)
afin que l'étape de nettoyage ait un vrai travail à faire.

Usage :
    python -m src.generate_data
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
DATE_DEBUT = "2024-01-01"
DATE_FIN = "2026-10-31"  # date d'extraction fictive : 31 octobre 2026

RAW_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "ventes_brutes.csv"

# --------------------------------------------------------------------------- #
# Référentiels
# --------------------------------------------------------------------------- #
# (produit, catégorie, prix unitaire de base en FCFA)
PRODUITS = [
    ("Eau minérale 1,5 L (pack 6)", "Boissons", 1800),
    ("Jus de bissap 1 L", "Boissons", 1200),
    ("Soda orange 33 cl (pack 12)", "Boissons", 4800),
    ("Café soluble 200 g", "Boissons", 3500),
    ("Lait en poudre 400 g", "Boissons", 2900),
    ("Riz parfumé 25 kg", "Épicerie", 17500),
    ("Huile végétale 5 L", "Épicerie", 7500),
    ("Sucre en morceaux 1 kg", "Épicerie", 900),
    ("Pâtes alimentaires 500 g", "Épicerie", 450),
    ("Concentré de tomate 400 g", "Épicerie", 650),
    ("Gari 5 kg", "Épicerie", 3000),
    ("Savon de ménage (lot 4)", "Entretien", 1000),
    ("Lessive en poudre 1 kg", "Entretien", 1500),
    ("Eau de javel 1 L", "Entretien", 600),
    ("Liquide vaisselle 750 ml", "Entretien", 900),
    ("Savon de toilette (lot 3)", "Hygiène & beauté", 1100),
    ("Dentifrice 75 ml", "Hygiène & beauté", 800),
    ("Beurre de karité 250 g", "Hygiène & beauté", 2000),
    ("Couches bébé (paquet 30)", "Hygiène & beauté", 5500),
    ("Biscuits secs (carton 24)", "Snacks", 6000),
    ("Chocolat en tablette 100 g", "Snacks", 1000),
    ("Arachides grillées 250 g", "Snacks", 700),
]

VILLES = {  # ville: poids de base
    "Cotonou": 0.42,
    "Abomey-Calavi": 0.20,
    "Porto-Novo": 0.15,
    "Parakou": 0.12,
    "Bohicon": 0.11,
}

CANAUX = ["Boutique", "Grossiste", "En ligne"]

# Saisonnalité mensuelle du nombre de commandes (rentrée, fêtes, saison des pluies)
SAISON = {1: 0.92, 2: 0.90, 3: 0.98, 4: 1.00, 5: 0.97, 6: 0.94,
          7: 0.87, 8: 0.85, 9: 1.08, 10: 1.00, 11: 1.06, 12: 1.32}
JOUR_SEMAINE = {0: 1.00, 1: 0.95, 2: 0.98, 3: 1.00, 4: 1.10, 5: 1.25, 6: 0.55}

COMMANDES_PAR_JOUR_BASE = 17
CROISSANCE_ANNUELLE = 0.16       # +16 %/an de commandes
INFLATION_ANNUELLE = 0.035       # hausse des prix chaque 1er janvier
N_CLIENTS = 1400


def _canal_probas(t: float) -> np.ndarray:
    """Le canal en ligne passe d'environ 7 % à 20 % des commandes sur la période."""
    en_ligne = 0.07 + 0.13 * t
    grossiste = 0.18
    return np.array([1 - grossiste - en_ligne, grossiste, en_ligne])


def _ville_probas(date: pd.Timestamp) -> np.ndarray:
    """Ouverture fictive d'un dépôt à Parakou en juillet 2025 : la ville accélère."""
    poids = dict(VILLES)
    if date >= pd.Timestamp("2025-07-01"):
        poids["Parakou"] *= 1.8
    p = np.array(list(poids.values()))
    return p / p.sum()


def generer_ventes_propres(rng: np.random.Generator) -> pd.DataFrame:
    """Construit d'abord une table « vérité terrain » sans défaut."""
    jours = pd.date_range(DATE_DEBUT, DATE_FIN, freq="D")
    n_jours_total = len(jours)

    # Clients : chacun a une ville et un canal habituels
    clients = pd.DataFrame({
        "client_id": [f"C{i:05d}" for i in range(1, N_CLIENTS + 1)],
        "ville_hab": rng.choice(list(VILLES), size=N_CLIENTS, p=list(VILLES.values())),
    })
    # Poids d'activité très inégal (quelques gros clients)
    clients["activite"] = rng.pareto(1.6, N_CLIENTS) + 0.2

    # Pré-calcul par ville (évite de filtrer un DataFrame à chaque commande)
    clients_par_ville = {}
    for v in VILLES:
        sous = clients[clients["ville_hab"] == v]
        w = sous["activite"].to_numpy()
        clients_par_ville[v] = (sous["client_id"].to_numpy(), w / w.sum())

    lignes = []
    num_commande = 100000
    produits_idx = np.arange(len(PRODUITS))
    popularite = rng.dirichlet(np.ones(len(PRODUITS)) * 2.0)

    for i, jour in enumerate(jours):
        t = i / n_jours_total
        annees = (jour - pd.Timestamp(DATE_DEBUT)).days / 365.25
        lam = (COMMANDES_PAR_JOUR_BASE
               * (1 + CROISSANCE_ANNUELLE) ** annees
               * SAISON[jour.month]
               * JOUR_SEMAINE[jour.dayofweek])
        n_cmd = rng.poisson(lam)
        if n_cmd == 0:
            continue

        villes_p = _ville_probas(jour)
        canaux_p = _canal_probas(t)
        facteur_prix = (1 + INFLATION_ANNUELLE) ** (jour.year - 2024)

        for _ in range(n_cmd):
            num_commande += 1
            ville = rng.choice(list(VILLES), p=villes_p)
            # client de la ville choisie, tiré selon son activité
            ids, poids = clients_par_ville[ville]
            client = ids[rng.choice(len(ids), p=poids)]
            canal = rng.choice(CANAUX, p=canaux_p)
            statut = rng.choice(["Livrée", "Annulée", "Retournée"], p=[0.94, 0.04, 0.02])
            heure = int(rng.integers(8, 21))
            minute = int(rng.integers(0, 60))
            horodatage = jour + pd.Timedelta(hours=heure, minutes=minute)

            n_lignes = rng.choice([1, 2, 3, 4], p=[0.45, 0.30, 0.17, 0.08])
            for p_idx in rng.choice(produits_idx, size=n_lignes, replace=False, p=popularite):
                nom, cat, prix = PRODUITS[p_idx]
                if canal == "Grossiste":
                    qte = int(rng.integers(6, 30))
                    remise = float(rng.choice([0.05, 0.08, 0.10]))
                else:
                    qte = int(rng.choice([1, 1, 1, 2, 2, 3, 4, 6]))
                    remise = float(rng.choice([0.0, 0.0, 0.0, 0.05]))
                # Pic de fin d'année plus marqué sur boissons et snacks
                if jour.month == 12 and cat in ("Boissons", "Snacks"):
                    qte = int(np.ceil(qte * 1.35))
                prix_u = round(prix * facteur_prix * rng.uniform(0.97, 1.03) / 25) * 25
                lignes.append((f"CMD{num_commande}", horodatage, client, ville, canal,
                               nom, cat, qte, prix_u, remise, statut))

    return pd.DataFrame(lignes, columns=[
        "commande_id", "date_commande", "client_id", "ville", "canal",
        "produit", "categorie", "quantite", "prix_unitaire", "remise", "statut",
    ])


def injecter_defauts(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Dégrade la table propre pour imiter un export réel."""
    df = df.copy()
    n = len(df)

    def echantillon(frac: float) -> np.ndarray:
        return rng.choice(n, size=max(1, int(n * frac)), replace=False)

    # 1. Dates : trois formats mélangés (export de plusieurs logiciels de caisse)
    dates = df["date_commande"]
    texte = dates.dt.strftime("%Y-%m-%d %H:%M")
    idx = echantillon(0.15)
    texte.iloc[idx] = dates.iloc[idx].dt.strftime("%d/%m/%Y")
    idx = echantillon(0.05)
    texte.iloc[idx] = dates.iloc[idx].dt.strftime("%Y/%m/%d %H:%M:%S")
    df["date_commande"] = texte

    # 2. Villes mal orthographiées / casse / espaces
    variantes = {
        "Cotonou": ["cotonou", "COTONOU", " Cotonou ", "Cotonu"],
        "Abomey-Calavi": ["Abomey Calavi", "Calavi", "abomey-calavi"],
        "Porto-Novo": ["Porto Novo", "porto-novo", "PORTO-NOVO"],
        "Parakou": ["parakou", "Parakou ", "PARAKOU"],
        "Bohicon": ["bohicon", "Bohicon "],
    }
    for i in echantillon(0.08):
        v = df.at[i, "ville"]
        df.at[i, "ville"] = rng.choice(variantes[v])

    # 3. Canaux libellés différemment
    variantes_canal = {"Boutique": ["boutique", "BOUTIQUE", "Magasin"],
                       "Grossiste": ["grossiste", "Gros"],
                       "En ligne": ["en ligne", "Web", "Online"]}
    for i in echantillon(0.05):
        c = df.at[i, "canal"]
        df.at[i, "canal"] = rng.choice(variantes_canal[c])

    # 4. Prix en texte : séparateur de milliers, suffixe « FCFA »
    prix_txt = df["prix_unitaire"].astype(str)
    idx = echantillon(0.06)
    prix_txt.iloc[idx] = df["prix_unitaire"].iloc[idx].map(lambda x: f"{x:,}".replace(",", " "))
    idx = echantillon(0.03)
    prix_txt.iloc[idx] = df["prix_unitaire"].iloc[idx].map(lambda x: f"{x} FCFA")
    df["prix_unitaire"] = prix_txt

    # 5. Valeurs manquantes
    df["quantite"] = df["quantite"].astype("Float64")
    df.loc[echantillon(0.004), "quantite"] = pd.NA
    df.loc[echantillon(0.02), "ville"] = np.nan

    # 6. Fautes de frappe sur les quantités (×100) et quantités négatives
    idx = echantillon(0.0015)
    df.loc[idx, "quantite"] = df.loc[idx, "quantite"] * 100
    idx = echantillon(0.002)
    df.loc[idx, "quantite"] = -df.loc[idx, "quantite"]

    # 7. Lignes de test laissées dans la base
    test = df.sample(12, random_state=SEED).copy()
    test["client_id"] = "TEST"
    test["produit"] = "Produit test"
    test["commande_id"] = [f"CMDTEST{i}" for i in range(len(test))]

    # 8. Dates dans le futur (faute de saisie d'année)
    futur = df.sample(8, random_state=SEED + 1).copy()
    futur["date_commande"] = "2027-03-15 10:00"

    df = pd.concat([df, test, futur], ignore_index=True)

    # 9. Doublons exacts (double export)
    doublons = df.sample(frac=0.012, random_state=SEED + 2)
    df = pd.concat([df, doublons], ignore_index=True)

    # Mélange de l'ordre des lignes
    return df.sample(frac=1, random_state=SEED + 3).reset_index(drop=True)


def main() -> None:
    rng = np.random.default_rng(SEED)
    propre = generer_ventes_propres(rng)
    brut = injecter_defauts(propre, rng)
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    brut.to_csv(RAW_PATH, index=False)
    print(f"{len(brut):,} lignes brutes écrites dans {RAW_PATH}".replace(",", " "))


if __name__ == "__main__":
    main()
