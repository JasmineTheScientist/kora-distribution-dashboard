"""
Tableau de bord des ventes — Kora Distribution (PME fictive, données simulées).

Lancer en local :
    streamlit run app.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import cleaning, generate_data
from src.forecast import prevoir
from src.kpis import (ca_mensuel, croissance_par, kpis, periode_precedente,
                      repartition, top_produits, variation)

ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Kora Distribution · Ventes",
    page_icon=str(ROOT / "assets" / "kora-dashboard.svg"),
    layout="wide",
)

# --------------------------------------------------------------------------- #
# Couleurs : chaque entité garde sa couleur, quel que soit le filtre actif
# --------------------------------------------------------------------------- #
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
COULEURS = {
    "categorie": dict(zip(["Boissons", "Épicerie", "Entretien", "Hygiène & beauté", "Snacks"], PALETTE)),
    "ville": dict(zip(["Cotonou", "Abomey-Calavi", "Porto-Novo", "Parakou", "Bohicon", "Inconnue"], PALETTE)),
    "canal": dict(zip(["Boutique", "Grossiste", "En ligne"], PALETTE)),
}
LIBELLES = {"categorie": "Catégorie", "ville": "Ville", "canal": "Canal", "ca_net": "CA net (FCFA)",
            "mois": "Mois", "produit": "Produit", "quantite": "Quantité"}
BLEU, BLEU_CLAIR = PALETTE[0], "rgba(37,125,224,0.18)"
MODE_SOMBRE = False


def fcfa(x: float, court: bool = True) -> str:
    if court and abs(x) >= 1e9:
        return f"{x / 1e9:,.2f} Md FCFA".replace(",", " ").replace(".", ",")
    if court and abs(x) >= 1e6:
        return f"{x / 1e6:,.1f} M FCFA".replace(",", " ").replace(".", ",")
    return f"{x:,.0f} FCFA".replace(",", " ")


def pct(x: float | None, signe: bool = True) -> str | None:
    if x is None or pd.isna(x):
        return None
    return (f"{x:+.1%}" if signe else f"{x:.1%}").replace(".", ",")


def style(fig: go.Figure, hauteur: int = 360) -> go.Figure:
    fig.update_layout(height=hauteur, margin=dict(l=8, r=8, t=48, b=8),
                      legend=dict(orientation="h", yanchor="top", y=-0.12, x=0, title=None),
                      hovermode="x unified", separators=", ",
                      template="plotly_dark" if MODE_SOMBRE else "plotly",
                      paper_bgcolor="#0e1117" if MODE_SOMBRE else "#ffffff",
                      plot_bgcolor="#0e1117" if MODE_SOMBRE else "#ffffff",
                      font_color="#e6edf3" if MODE_SOMBRE else "#2b2b2b")
    fig.update_xaxes(showgrid=False, title=None)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.15)", zeroline=False, rangemode="tozero")
    return fig


# --------------------------------------------------------------------------- #
# Données
# --------------------------------------------------------------------------- #
@st.cache_data
def charger() -> tuple[pd.DataFrame, dict]:
    if not cleaning.CLEAN_PATH.exists():
        if not cleaning.RAW_PATH.exists():
            generate_data.main()
        cleaning.main()
    df = pd.read_csv(cleaning.CLEAN_PATH, parse_dates=["date_commande", "mois"])
    rapport = json.loads(cleaning.REPORT_PATH.read_text(encoding="utf-8"))
    return df, rapport


df_total, rapport = charger()
date_min, date_max = df_total["date_commande"].min().date(), df_total["date_commande"].max().date()

# --------------------------------------------------------------------------- #
# Filtres
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("Filtres")
    periode = st.date_input("Période", value=(pd.Timestamp("2026-01-01").date(), date_max),
                            min_value=date_min, max_value=date_max, format="DD/MM/YYYY")
    villes = st.multiselect("Villes", sorted(df_total["ville"].unique()), placeholder="Toutes")
    canaux = st.multiselect("Canaux", list(COULEURS["canal"]), placeholder="Tous")
    categories = st.multiselect("Catégories", list(COULEURS["categorie"]), placeholder="Toutes")
    st.divider()
    MODE_SOMBRE = st.toggle("Mode sombre", key="mode_sombre")
    st.caption("**Données simulées.** Kora Distribution est une entreprise fictive ; "
               "le jeu de données est généré par `src/generate_data.py`.")

if MODE_SOMBRE:
    st.markdown(
        """
        <style>
        .stApp {
            --primary-color: #58a6ff;
            --background-color: #0e1117;
            --secondary-background-color: #161b22;
            --text-color: #e6edf3;
            color-scheme: dark;
            background-color: var(--background-color);
            color: var(--text-color);
        }
        [data-testid="stAppViewContainer"],
        [data-testid="stHeader"] {
            background-color: #0e1117;
        }
        [data-testid="stSidebar"] {
            background-color: #161b22;
        }
        [data-testid="stAppViewContainer"] p,
        [data-testid="stAppViewContainer"] h1,
        [data-testid="stAppViewContainer"] h2,
        [data-testid="stAppViewContainer"] h3,
        [data-testid="stAppViewContainer"] h4,
        [data-testid="stAppViewContainer"] label,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] [data-testid="stWidgetLabel"],
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
            color: #e6edf3 !important;
        }
        [data-testid="stSidebar"] input,
        [data-testid="stSidebar"] [data-baseweb="select"] > div {
            background-color: #0d1117;
            border-color: #30363d;
            color: #e6edf3;
        }
        [data-testid="stMetric"] {
            background-color: #161b22;
            border: 1px solid #30363d;
            border-radius: 0.75rem;
            padding: 0.75rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

if not isinstance(periode, tuple) or len(periode) != 2:
    st.info("Choisissez une date de fin dans le calendrier.")
    st.stop()
debut, fin = pd.Timestamp(periode[0]), pd.Timestamp(periode[1]) + pd.Timedelta(hours=23, minutes=59)

segment = df_total
if villes:
    segment = segment[segment["ville"].isin(villes)]
if canaux:
    segment = segment[segment["canal"].isin(canaux)]
if categories:
    segment = segment[segment["categorie"].isin(categories)]
df = segment[(segment["date_commande"] >= debut) & (segment["date_commande"] <= fin)]

# --------------------------------------------------------------------------- #
# En-tête et indicateurs clés
# --------------------------------------------------------------------------- #
st.title("Ventes de Kora Distribution")
st.markdown("**Question métier :** quels produits, canaux et villes portent la croissance, "
            "et quel chiffre d'affaires attendre sur les trois prochains mois pour "
            "dimensionner les achats et les stocks ?")

if df.empty:
    st.warning("Aucune vente pour cette combinaison de filtres.")
    st.stop()

k = kpis(df)
prec = periode_precedente(segment, debut, fin)
kp = kpis(prec) if not prec.empty and debut - pd.DateOffset(years=1) >= pd.Timestamp(date_min) else None

def delta(cle: str) -> str | None:
    return pct(variation(k[cle], kp[cle])) if kp else None


def points(cle: str) -> str | None:
    return f"{(k[cle] - kp[cle]) * 100:+.1f} pt".replace(".", ",") if kp else None

c = st.columns([1.2, 1, 1.1, 1, 1, 1])
c[0].metric("CA net (M FCFA)", f"{k['ca_net'] / 1e6:,.1f}".replace(",", " ").replace(".", ","),
            delta("ca_net"), help="Commandes livrées, remises déduites.")
c[1].metric("Commandes", f"{k['commandes']:,}".replace(",", " "), delta("commandes"))
c[2].metric("Panier moyen (FCFA)", f"{k['panier_moyen']:,.0f}".replace(",", " "), delta("panier_moyen"))
c[3].metric("Clients actifs", f"{k['clients_actifs']:,}".replace(",", " "), delta("clients_actifs"))
c[4].metric("Taux de retour", pct(k["taux_retour"], signe=False), points("taux_retour"),
            delta_color="inverse")
c[5].metric("Taux d'annulation", pct(k["taux_annulation"], signe=False), points("taux_annulation"),
            delta_color="inverse")
st.caption("Variations : même période un an plus tôt (N-1). Pour les taux, l'écart est en points."
           + ("" if kp else " — N-1 indisponible : la période commence moins d'un an après le début des données."))

onglets = st.tabs(["Vue d'ensemble", "Produits et segments", "Prévision", "Qualité des données", "Données"])

# --------------------------------------------------------------------------- #
# 1. Vue d'ensemble
# --------------------------------------------------------------------------- #
with onglets[0]:
    m = ca_mensuel(df)
    fig = px.line(m, x="mois", y="ca_net", markers=True, labels=LIBELLES,
                  title="CA net mensuel", color_discrete_sequence=[BLEU])
    fig.update_traces(line_width=2, marker_size=8, hovertemplate="%{y:,.0f} FCFA")
    fig.update_xaxes(tickformat="%m/%Y")
    st.plotly_chart(style(fig), width="stretch")
    if fin.date() < date_max or fin.day < fin.days_in_month:
        st.caption("Le dernier mois peut être incomplet selon la date de fin choisie.")

    dim = st.radio("Ventiler par", ["canal", "ville", "categorie"], horizontal=True,
                   format_func=LIBELLES.get)
    g, d = st.columns(2)
    mv = ca_mensuel(df, dim)
    fig = px.line(mv, x="mois", y="ca_net", color=dim, labels=LIBELLES,
                  color_discrete_map=COULEURS[dim], title=f"CA net mensuel par {LIBELLES[dim].lower()}")
    fig.update_traces(line_width=2, hovertemplate="%{y:,.0f} FCFA")
    fig.update_xaxes(tickformat="%m/%Y")
    g.plotly_chart(style(fig), width="stretch")

    cr = croissance_par(segment, dim, fin).dropna(subset=["croissance"])
    fig = px.bar(cr.sort_values("croissance"), x="croissance", y=dim, orientation="h",
                 color=dim, color_discrete_map=COULEURS[dim], labels=LIBELLES,
                 title=f"Croissance du CA : 12 mois au {fin:%d/%m/%Y} vs 12 mois précédents",
                 text=cr.sort_values("croissance")["croissance"].map(lambda v: pct(v)))
    fig.update_traces(hovertemplate="%{x:+.1%}", textposition="outside", cliponaxis=False,
                      marker_cornerradius=4)
    fig.update_layout(showlegend=False, hovermode="closest")
    fig.update_xaxes(tickformat="+.0%", title=None,
                     range=[min(0, cr["croissance"].min() * 1.3), cr["croissance"].max() * 1.3])
    fig.update_yaxes(title=None)
    d.plotly_chart(style(fig), width="stretch")

# --------------------------------------------------------------------------- #
# 2. Produits et segments
# --------------------------------------------------------------------------- #
with onglets[1]:
    g, d = st.columns([3, 2])
    tp = top_produits(df, 10).sort_values("ca_net")
    fig = px.bar(tp, x="ca_net", y="produit", color="categorie", orientation="h",
                 color_discrete_map=COULEURS["categorie"], labels=LIBELLES,
                 title="Top 10 produits par CA net")
    fig.update_traces(hovertemplate="%{x:,.0f} FCFA", marker_cornerradius=4)
    fig.update_layout(hovermode="closest", yaxis={"categoryorder": "total ascending"})
    fig.update_yaxes(title=None)
    g.plotly_chart(style(fig, 440), width="stretch")

    with d:
        for dim in ["canal", "ville"]:
            rp = repartition(df, dim)
            fig = px.bar(rp, x="ca_net", y=dim, orientation="h", color=dim,
                         color_discrete_map=COULEURS[dim], labels=LIBELLES,
                         title=f"Répartition du CA par {LIBELLES[dim].lower()}",
                         text=rp["part"].map(lambda v: pct(v, signe=False)))
            fig.update_traces(hovertemplate="%{x:,.0f} FCFA", textposition="outside",
                              cliponaxis=False, marker_cornerradius=4)
            fig.update_layout(showlegend=False, hovermode="closest",
                              yaxis={"categoryorder": "total ascending"})
            fig.update_yaxes(title=None)
            fig.update_xaxes(range=[0, rp["ca_net"].max() * 1.22])
            st.plotly_chart(style(fig, 210 if dim == "canal" else 250), width="stretch")

    # Heatmap catégorie × mois de l'année : la saisonnalité en un coup d'œil.
    # Calculée sur tout l'historique du segment (le filtre de période ne s'applique pas) :
    # moyenne du CA de chaque mois calendaire / moyenne de tous les mois.
    mens = ca_mensuel(segment, "categorie")
    mens["m"] = mens["mois"].dt.month
    pivot = mens.groupby(["categorie", "m"])["ca_net"].mean().unstack("m")
    pivot = pivot.div(pivot.mean(axis=1), axis=0)
    mois_fr = ["jan", "fév", "mar", "avr", "mai", "juin", "juil", "août", "sep", "oct", "nov", "déc"]
    pivot.columns = [mois_fr[i - 1] for i in pivot.columns]
    fig = px.imshow(pivot, color_continuous_scale=["#efefef", "#9dc8f7", "#257de0", "#0e3d7e"],
                    aspect="auto", text_auto=".2f", labels=dict(color="Indice", x="", y=""),
                    title="Saisonnalité par catégorie (tout l'historique)")
    fig.update_traces(hovertemplate="%{y} · %{x} : %{z:.2f}<extra></extra>")
    st.plotly_chart(style(fig, 300), width="stretch")
    st.caption("Indice = CA moyen de ce mois calendaire / CA mensuel moyen de la catégorie. "
               "> 1 : mois plus fort que la moyenne. Le filtre de période ne s'applique pas à ce graphique.")

# --------------------------------------------------------------------------- #
# 3. Prévision
# --------------------------------------------------------------------------- #
with onglets[2]:
    st.markdown("Prévision du **CA net mensuel** sur l'historique complet du segment filtré "
                "(villes, canaux, catégories). Le filtre de période ne s'applique pas ici : "
                "le modèle a besoin de tout l'historique.")
    horizon = st.slider("Horizon (mois)", 1, 6, 3)
    serie = ca_mensuel(segment).set_index("mois")["ca_net"]
    if len(serie) < 27:
        st.warning("Historique trop court pour une prévision saisonnière (27 mois minimum).")
    else:
        res = prevoir(serie, horizon)
        p = res.prevision
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=list(p["mois"]) + list(p["mois"][::-1]),
                                 y=list(p["borne_haute"]) + list(p["borne_basse"][::-1]),
                                 fill="toself", fillcolor=BLEU_CLAIR, line_width=0, mode="lines",
                                 name="Intervalle ~80 %", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=serie.index, y=serie.values, name="Réalisé", mode="lines+markers",
                                 line=dict(color=BLEU, width=2), marker_size=7,
                                 hovertemplate="%{y:,.0f} FCFA"))
        fig.add_trace(go.Scatter(x=[serie.index[-1]] + list(p["mois"]),
                                 y=[serie.iloc[-1]] + list(p["prevision"]), name="Prévision",
                                 mode="lines+markers", line=dict(color=BLEU, width=2, dash="dash"),
                                 marker=dict(size=8, symbol="circle-open"),
                                 hovertemplate="%{y:,.0f} FCFA"))
        fig.update_xaxes(tickformat="%m/%Y")
        fig.update_layout(title=f"CA net mensuel : réalisé et prévision ({res.modele})")
        st.plotly_chart(style(fig, 420), width="stretch")

        meilleur = res.scores.iloc[0]
        c1, c2, c3 = st.columns(3)
        c1.metric(f"Prévision cumulée ({horizon} mois)", fcfa(p["prevision"].sum()))
        c2.metric("Erreur moyenne en backtest (MAPE)", pct(meilleur["MAPE"], signe=False))
        c3.metric("Biais moyen", pct(meilleur["biais"]),
                  help="Positif : le modèle a tendance à surestimer ; négatif : à sous-estimer.")
        if meilleur["MAPE"] > 0.20:
            st.warning("Erreur de backtest élevée : segment trop petit ou trop irrégulier. "
                       "Utiliser cette prévision comme un ordre de grandeur seulement.")

        tableau = p.assign(mois=p["mois"].dt.strftime("%m/%Y"))
        for col in ["prevision", "borne_basse", "borne_haute"]:
            tableau[col] = tableau[col].map(lambda v: fcfa(v, court=False))
        st.dataframe(tableau.rename(columns={"mois": "Mois", "prevision": "Prévision",
                                             "borne_basse": "Borne basse", "borne_haute": "Borne haute"}),
                     hide_index=True, width="stretch")

        with st.expander("Comment le modèle a été choisi"):
            st.markdown(
                "Trois modèles simples sont testés en **validation glissante** : on se place "
                "6 fois dans le passé, on prévoit les 3 mois suivants avec les seules données "
                "disponibles à ce moment-là, et on compare au réel. Le modèle à l'erreur "
                "absolue moyenne en pourcentage (MAPE) la plus faible est retenu. "
                "L'intervalle est tiré des erreurs observées (quantiles 10 % et 90 %)."
            )
            sc = res.scores.copy()
            sc["MAPE"] = sc["MAPE"].map(lambda v: pct(v, signe=False))
            sc["biais"] = sc["biais"].map(pct)
            st.dataframe(sc.rename(columns={"modele": "Modèle", "biais": "Biais"}),
                         hide_index=True, width="stretch")

# --------------------------------------------------------------------------- #
# 4. Qualité des données
# --------------------------------------------------------------------------- #
with onglets[3]:
    a, b, c_ = st.columns(3)
    a.metric("Lignes brutes", f"{rapport['lignes_brutes']:,}".replace(",", " "))
    b.metric("Lignes après nettoyage", f"{rapport['lignes_finales']:,}".replace(",", " "))
    c_.metric("Lignes écartées", pct(1 - rapport["lignes_finales"] / rapport["lignes_brutes"], signe=False))
    et = pd.DataFrame(rapport["etapes"]).rename(columns={
        "nom": "Problème", "lignes_touchees": "Lignes", "decision": "Décision",
        "justification": "Justification"})
    st.table(et.set_index("Problème"))
    st.caption("Tous ces défauts ont été injectés volontairement par le générateur pour "
               "reproduire un export réel. Le code est dans `src/cleaning.py`.")

# --------------------------------------------------------------------------- #
# 5. Données
# --------------------------------------------------------------------------- #
with onglets[4]:
    st.dataframe(df.drop(columns=["mois"]).sort_values("date_commande", ascending=False).head(1000),
                 hide_index=True, width="stretch")
    st.caption(f"1 000 lignes les plus récentes affichées sur {len(df):,} ".replace(",", " ")
               + "pour la sélection.")
    st.download_button("Télécharger la sélection (CSV)", df.to_csv(index=False).encode("utf-8"),
                       "ventes_kora_selection.csv", "text/csv")
