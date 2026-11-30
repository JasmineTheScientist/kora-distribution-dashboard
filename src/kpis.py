"""
Indicateurs clés. Définitions (reprises dans le README) :

- Chiffre d'affaires (CA) net : quantité × prix unitaire × (1 − remise),
  commandes au statut « Livrée » uniquement.
- Commandes : nombre de commandes livrées distinctes.
- Panier moyen : CA net / commandes.
- Clients actifs : clients distincts ayant au moins une commande livrée.
- Taux de retour : commandes « Retournée » / (livrées + retournées).
- Taux d'annulation : commandes « Annulée » / toutes les commandes.
"""
from __future__ import annotations

import pandas as pd


def livrees(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["statut"] == "Livrée"]


def kpis(df: pd.DataFrame) -> dict[str, float]:
    liv = livrees(df)
    cmd = df.drop_duplicates("commande_id")
    n_liv = liv["commande_id"].nunique()
    n_ret = (cmd["statut"] == "Retournée").sum()
    n_ann = (cmd["statut"] == "Annulée").sum()
    ca = liv["ca_net"].sum()
    return {
        "ca_net": float(ca),
        "commandes": int(n_liv),
        "panier_moyen": float(ca / n_liv) if n_liv else 0.0,
        "clients_actifs": int(liv["client_id"].nunique()),
        "taux_retour": float(n_ret / (n_liv + n_ret)) if (n_liv + n_ret) else 0.0,
        "taux_annulation": float(n_ann / len(cmd)) if len(cmd) else 0.0,
    }


def periode_precedente(df_total: pd.DataFrame, debut: pd.Timestamp, fin: pd.Timestamp) -> pd.DataFrame:
    """Même période un an plus tôt (comparaison N-1, neutralise la saisonnalité)."""
    d0, d1 = debut - pd.DateOffset(years=1), fin - pd.DateOffset(years=1)
    m = (df_total["date_commande"] >= d0) & (df_total["date_commande"] <= d1)
    return df_total[m]


def variation(actuel: float, precedent: float) -> float | None:
    if not precedent:
        return None
    return (actuel - precedent) / precedent


def ca_mensuel(df: pd.DataFrame, par: str | None = None) -> pd.DataFrame:
    cols = ["mois"] + ([par] if par else [])
    return (livrees(df).groupby(cols, as_index=False)["ca_net"].sum()
            .sort_values(cols))


def top_produits(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    return (livrees(df).groupby(["produit", "categorie"], as_index=False)
            .agg(ca_net=("ca_net", "sum"), quantite=("quantite", "sum"))
            .sort_values("ca_net", ascending=False).head(n))


def repartition(df: pd.DataFrame, par: str) -> pd.DataFrame:
    out = livrees(df).groupby(par, as_index=False)["ca_net"].sum()
    out["part"] = out["ca_net"] / out["ca_net"].sum()
    return out.sort_values("ca_net", ascending=False)


def croissance_par(df: pd.DataFrame, par: str, fin: pd.Timestamp) -> pd.DataFrame:
    """CA des 12 derniers mois vs les 12 mois précédents, par modalité."""
    liv = livrees(df)
    d12 = fin - pd.DateOffset(months=12)
    d24 = fin - pd.DateOffset(months=24)
    recent = liv[(liv["date_commande"] > d12) & (liv["date_commande"] <= fin)].groupby(par)["ca_net"].sum()
    avant = liv[(liv["date_commande"] > d24) & (liv["date_commande"] <= d12)].groupby(par)["ca_net"].sum()
    out = pd.DataFrame({"ca_12m": recent, "ca_12m_prec": avant}).fillna(0)
    out["croissance"] = out["ca_12m"] / out["ca_12m_prec"].where(out["ca_12m_prec"] > 0) - 1
    return out.reset_index().sort_values("croissance", ascending=False)
