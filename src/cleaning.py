"""
Nettoyage du fichier de ventes brut.

Chaque étape est tracée dans un rapport (nombre de lignes touchées,
décision prise et justification) affiché dans l'onglet « Qualité des données »
du tableau de bord. Le principe : ne jamais corriger en silence.

Usage :
    python -m src.cleaning
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "ventes_brutes.csv"
CLEAN_PATH = ROOT / "data" / "processed" / "ventes_propres.csv"
REPORT_PATH = ROOT / "data" / "processed" / "rapport_nettoyage.json"

DATE_EXTRACTION = pd.Timestamp("2026-10-31 23:59")

VILLES_CANONIQUES = ["Cotonou", "Abomey-Calavi", "Porto-Novo", "Parakou", "Bohicon"]
CORRECTIONS_VILLE = {"cotonu": "Cotonou", "calavi": "Abomey-Calavi"}
CORRECTIONS_CANAL = {
    "boutique": "Boutique", "magasin": "Boutique",
    "grossiste": "Grossiste", "gros": "Grossiste",
    "en ligne": "En ligne", "web": "En ligne", "online": "En ligne",
}


@dataclass
class Etape:
    nom: str
    lignes_touchees: int
    decision: str
    justification: str


@dataclass
class Rapport:
    lignes_brutes: int = 0
    lignes_finales: int = 0
    etapes: list[Etape] = field(default_factory=list)

    def ajouter(self, nom: str, n: int, decision: str, justification: str) -> None:
        self.etapes.append(Etape(nom, int(n), decision, justification))

    def to_dict(self) -> dict:
        return {"lignes_brutes": self.lignes_brutes,
                "lignes_finales": self.lignes_finales,
                "etapes": [asdict(e) for e in self.etapes]}


# --------------------------------------------------------------------------- #
# Fonctions unitaires (testées dans tests/test_cleaning.py)
# --------------------------------------------------------------------------- #
def parser_dates(serie: pd.Series) -> pd.Series:
    """Gère les trois formats rencontrés : ISO, JJ/MM/AAAA et AAAA/MM/JJ HH:MM:SS.

    Le format JJ/MM est traité explicitement pour éviter l'inversion
    jour/mois que ferait un parseur « automatique ».
    """
    s = serie.astype("string").str.strip()
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    formats = [
        (r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$", "%Y-%m-%d %H:%M"),
        (r"^\d{2}/\d{2}/\d{4}$", "%d/%m/%Y"),
        (r"^\d{4}/\d{2}/\d{2} \d{2}:\d{2}:\d{2}$", "%Y/%m/%d %H:%M:%S"),
    ]
    for motif, fmt in formats:
        masque = s.str.match(motif, na=False)
        out[masque] = pd.to_datetime(s[masque], format=fmt, errors="coerce")
    return out


def normaliser_ville(serie: pd.Series) -> pd.Series:
    """Casse, espaces, tirets et fautes connues → nom canonique (NaN si inconnu)."""
    cle = (serie.astype("string").str.strip().str.lower()
           .str.replace(r"[\s\-]+", "-", regex=True))
    table = {v.lower(): v for v in VILLES_CANONIQUES}
    table.update(CORRECTIONS_VILLE)
    return cle.map(table)


def normaliser_canal(serie: pd.Series) -> pd.Series:
    cle = serie.astype("string").str.strip().str.lower()
    return cle.map(CORRECTIONS_CANAL)


def parser_prix(serie: pd.Series) -> pd.Series:
    """'1 250', '1250 FCFA', '1250' → 1250.0"""
    nettoye = serie.astype("string").str.replace(r"[^\d.]", "", regex=True)
    return pd.to_numeric(nettoye, errors="coerce")


def detecter_aberrantes(df: pd.DataFrame, facteur: float = 10.0) -> pd.Series:
    """Quantité > `facteur` × la médiane du couple (produit, canal) ET au-delà
    de la barrière haute de Tukey (Q3 + 3·IQR). Les deux conditions évitent
    d'écarter les vraies grosses commandes de grossistes."""
    g = df.groupby(["produit", "canal"])["quantite"]
    med = g.transform("median")
    q1, q3 = g.transform(lambda x: x.quantile(0.25)), g.transform(lambda x: x.quantile(0.75))
    barriere = q3 + 3 * (q3 - q1)
    return (df["quantite"] > facteur * med) & (df["quantite"] > barriere)


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
def nettoyer(brut: pd.DataFrame) -> tuple[pd.DataFrame, Rapport]:
    r = Rapport(lignes_brutes=len(brut))
    df = brut.copy()

    # 1. Doublons exacts
    n = df.duplicated().sum()
    df = df.drop_duplicates()
    r.ajouter("Doublons exacts", n, "Supprimés",
              "Lignes strictement identiques, issues d'un double export.")

    # 2. Lignes de test
    masque = (df["client_id"] == "TEST") | df["produit"].str.contains("test", case=False, na=False)
    r.ajouter("Lignes de test", masque.sum(), "Supprimées",
              "Saisies de test (client « TEST », produit « Produit test »), pas de vraies ventes.")
    df = df[~masque]

    # 3. Dates
    df["date_commande"] = parser_dates(df["date_commande"])
    non_iso = brut["date_commande"].astype(str).str.match(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$").eq(False).sum()
    r.ajouter("Formats de date hétérogènes", non_iso, "Convertis",
              "Trois formats coexistent (ISO, JJ/MM/AAAA, AAAA/MM/JJ). Le format "
              "JJ/MM est lu explicitement pour éviter l'inversion jour/mois.")
    masque = df["date_commande"].isna() | (df["date_commande"] > DATE_EXTRACTION)
    r.ajouter("Dates invalides ou futures", masque.sum(), "Supprimées",
              "Dates postérieures à l'extraction (31/10/2026) : faute de saisie d'année "
              "impossible à corriger avec certitude.")
    df = df[~masque]

    # 4. Prix
    avant = df["prix_unitaire"].astype(str)
    df["prix_unitaire"] = parser_prix(df["prix_unitaire"])
    n = (~avant.str.fullmatch(r"\d+(\.\d+)?")).sum()
    r.ajouter("Prix au format texte", n, "Convertis",
              "Séparateurs de milliers et suffixe « FCFA » retirés.")

    # 5. Canal
    canal_brut = df["canal"]
    df["canal"] = normaliser_canal(df["canal"])
    n = (canal_brut != df["canal"]).sum()
    r.ajouter("Libellés de canal", n, "Harmonisés",
              "« Web », « Online », « Magasin », « Gros »… ramenés à 3 canaux.")

    # 6. Ville : harmonisation puis imputation par la ville habituelle du client
    ville_brute = df["ville"]
    df["ville"] = normaliser_ville(df["ville"])
    n = (ville_brute.notna() & (ville_brute != df["ville"])).sum()
    r.ajouter("Orthographe des villes", n, "Harmonisée",
              "Casse, espaces et fautes (« Cotonu », « Calavi »…) corrigés.")

    manquantes = df["ville"].isna()
    ville_hab = (df[~manquantes].groupby("client_id")["ville"]
                 .agg(lambda x: x.mode().iat[0]))
    df.loc[manquantes, "ville"] = df.loc[manquantes, "client_id"].map(ville_hab)
    reste = df["ville"].isna().sum()
    df["ville"] = df["ville"].fillna("Inconnue")
    r.ajouter("Ville manquante", manquantes.sum(), "Imputée",
              "Remplacée par la ville la plus fréquente du même client "
              f"({reste} ligne(s) restée(s) « Inconnue »).")

    # 7. Quantités manquantes, négatives, aberrantes
    masque = df["quantite"].isna()
    r.ajouter("Quantité manquante", masque.sum(), "Supprimées",
              "Sans quantité, le chiffre d'affaires de la ligne est incalculable ; "
              "aucune base fiable pour imputer.")
    df = df[~masque]

    masque = df["quantite"] <= 0
    r.ajouter("Quantité négative ou nulle", masque.sum(), "Supprimées",
              "Les retours sont déjà portés par le statut « Retournée » ; une quantité "
              "négative sur une commande livrée est une erreur de saisie.")
    df = df[~masque]

    masque = detecter_aberrantes(df)
    r.ajouter("Quantités aberrantes", masque.sum(), "Supprimées",
              "Quantité > 10× la médiane du produit sur ce canal et au-delà de "
              "Q3 + 3·IQR : faute de frappe probable (zéros en trop).")
    df = df[~masque]

    # 8. Colonnes dérivées
    df["quantite"] = df["quantite"].astype(int)
    df["ca_brut"] = df["quantite"] * df["prix_unitaire"]
    df["ca_net"] = (df["ca_brut"] * (1 - df["remise"])).round(0)
    df["mois"] = df["date_commande"].dt.to_period("M").dt.to_timestamp()

    df = df.sort_values("date_commande").reset_index(drop=True)
    r.lignes_finales = len(df)
    return df, r


def main() -> None:
    brut = pd.read_csv(RAW_PATH, dtype={"prix_unitaire": str, "date_commande": str})
    propre, rapport = nettoyer(brut)
    CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    propre.to_csv(CLEAN_PATH, index=False)
    REPORT_PATH.write_text(json.dumps(rapport.to_dict(), ensure_ascii=False, indent=2),
                           encoding="utf-8")
    print(f"{rapport.lignes_brutes} → {rapport.lignes_finales} lignes")
    for e in rapport.etapes:
        print(f"  - {e.nom:<30} {e.lignes_touchees:>6}  {e.decision}")


if __name__ == "__main__":
    main()
