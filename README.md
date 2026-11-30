# Tableau de bord des ventes : Kora Distribution

Tableau de bord interactif (Python, pandas, Plotly, Streamlit) pour une PME fictive de
distribution de produits de grande consommation au Bénin : nettoyage d'un export de ventes
brut, indicateurs clés et prévision simple du chiffre d'affaires.

> ⚠️ **Données simulées.** Kora Distribution n'existe pas. Le jeu de données (≈ 40 000 lignes,
> janvier 2024 à octobre 2026, montants en FCFA) est généré par `src/generate_data.py` avec une
> graine fixe, donc reproductible. Je n'ai pas trouvé de données de ventes réelles d'une PME
> qui soient à la fois détaillées, récentes et librement réutilisables. J'ai préféré une
> simulation transparente à un jeu « réel » dont je ne pourrais pas garantir l'origine.

**Démo en ligne :** _à compléter après déploiement sur Streamlit Cloud_

Le mode sombre peut être activé depuis la barre latérale du tableau de bord.

![Capture du tableau de bord](docs/capture_vue_ensemble.png)

---

## 1. La question métier

> **Quels produits, canaux et villes portent la croissance de l'entreprise, et quel chiffre
> d'affaires attendre sur les trois prochains mois pour dimensionner les achats et les stocks ?**

Le gérant d'une PME de distribution a besoin de deux choses : savoir *où* concentrer ses efforts
commerciaux, et *combien* commander auprès de ses fournisseurs avant le pic de fin d'année.
Le tableau de bord répond aux deux.

### Ce que montrent les données (12 mois au 31/10/2026 vs 12 mois précédents)

| Constat | Chiffre |
|---|---|
| Croissance du CA net | **+20 %** (231,5 M FCFA contre 192,9 M) |
| Ville la plus dynamique | **Parakou, +52 %** (ouverture d'un dépôt en juillet 2025) |
| Canal le plus dynamique | **En ligne, +61 %**, mais encore 9 % du CA seulement |
| Canal principal | Grossiste, 58 % du CA |
| Catégories à la traîne | Entretien (+4 %), Hygiène & beauté (+10 %) |
| Prévision nov. 2026 → janv. 2027 | ≈ 74 M FCFA, dont **≈ 34 M en décembre** |

Pour être honnête : ces tendances ont été **injectées par le générateur** (dépôt de Parakou,
essor du canal en ligne, pic de décembre). Que le tableau de bord les retrouve après nettoyage
montre que la chaîne fonctionne de bout en bout. Ce n'est pas une découverte.

---

## 2. Méthode

```
data/raw/ventes_brutes.csv  ──►  src/cleaning.py  ──►  data/processed/ventes_propres.csv
        ▲                              │                         │
src/generate_data.py           rapport_nettoyage.json     src/kpis.py, src/forecast.py
                                                                 │
                                                              app.py (Streamlit)
```

### 2.1 Données

Une ligne = un produit dans une commande. Colonnes : `commande_id`, `date_commande`,
`client_id`, `ville`, `canal`, `produit`, `categorie`, `quantite`, `prix_unitaire`, `remise`,
`statut` (Livrée / Annulée / Retournée).

Le générateur reproduit des comportements plausibles : croissance d'environ 16 %/an des
commandes, hausse des prix d'environ 3,5 % chaque janvier, saisonnalité (rentrée en septembre,
pic des fêtes en décembre, creux de la saison des pluies en juillet-août), samedi fort et
dimanche faible, clients très inégaux (loi de Pareto), remises sur le canal grossiste.

### 2.2 Nettoyage

Le générateur dégrade ensuite volontairement la table pour imiter un export réel. Chaque
correction est **tracée** (lignes touchées, décision, justification) dans
`data/processed/rapport_nettoyage.json` et dans l'onglet *Qualité des données*.

| Problème | Lignes | Décision |
|---|---:|---|
| Doublons exacts (double export) | 476 | Supprimés |
| Lignes de test | 12 | Supprimées |
| Trois formats de date mélangés | 7 729 | Convertis (JJ/MM lu explicitement, pas de devinette) |
| Dates dans le futur | 8 | Supprimées |
| Prix en texte (« 1 250 », « 1250 FCFA ») | 2 822 | Convertis |
| Libellés de canal (« Web », « Gros »…) | 1 980 | Harmonisés |
| Orthographe des villes (« Cotonu », « Calavi »…) | 3 101 | Harmonisée |
| Ville manquante | 792 | Imputée par la ville habituelle du client |
| Quantité manquante | 158 | Supprimées |
| Quantité négative ou nulle | 78 | Supprimées |
| Quantités aberrantes (×100) | 58 | Supprimées |

**Résultat : 40 109 → 39 319 lignes (2 % écartées).**

Deux choix méritent d'être expliqués :
- **Valeurs aberrantes** : une quantité n'est écartée que si elle dépasse *à la fois* 10 fois la
  médiane du produit sur son canal *et* la barrière de Tukey (Q3 + 3·IQR). Une règle unique
  aurait supprimé de vraies grosses commandes de grossistes.
- **Ville manquante** : plutôt que de supprimer la ligne (et perdre du CA) ou de mettre
  « Inconnue », j'utilise la ville la plus fréquente du même client, une information fiable
  puisque les clients achètent presque toujours depuis la même ville.

### 2.3 Indicateurs clés

| Indicateur | Définition |
|---|---|
| CA net | Σ quantité × prix unitaire × (1 − remise), commandes **livrées** uniquement |
| Commandes | Nombre de commandes livrées distinctes |
| Panier moyen | CA net / commandes |
| Clients actifs | Clients distincts avec au moins une commande livrée |
| Taux de retour | Retournées / (livrées + retournées) |
| Taux d'annulation | Annulées / toutes les commandes |

Les variations sont calculées par rapport à **la même période un an plus tôt** (N-1), ce qui
neutralise la saisonnalité. Comparer octobre à septembre n'aurait pas de sens ici.

### 2.4 Prévision

Cible : le CA net mensuel. Trois modèles volontairement simples sont comparés :

1. **Naïf saisonnier** : le mois M vaut le mois M de l'an dernier.
2. **Naïf saisonnier + tendance** : idem, multiplié par la croissance des 12 derniers mois.
3. **Holt-Winters** : lissage exponentiel, tendance amortie, saisonnalité multiplicative (période 12).

Le choix se fait par **validation glissante** : on se place 6 fois dans le passé, on prévoit
les 3 mois suivants avec les seules données disponibles à ce moment-là, et on compare au réel.

| Modèle | MAPE (erreur moyenne) | Biais |
|---|---:|---:|
| **Naïf saisonnier + tendance** ✅ | **6,8 %** | +2,2 % |
| Holt-Winters | 8,6 % | −5,5 % |
| Naïf saisonnier | 16,8 % | −16,8 % |

Le modèle le plus simple l'emporte. Avec 34 mois d'historique, Holt-Winters a peu de cycles
pour estimer ses paramètres. L'intervalle affiché (~80 %) est **empirique** : il vient des
quantiles 10 % et 90 % des erreurs observées pendant le backtest.

La prévision se recalcule pour n'importe quel segment (une ville, un canal, une catégorie).
Un avertissement s'affiche si l'erreur de backtest dépasse 20 %.

---

## 3. Limites

- **Données simulées.** Les conclusions décrivent le générateur, pas une vraie entreprise. Les
  vraies données seraient plus désordonnées : ruptures de stock, promotions, changements de
  tarif en cours d'année, erreurs que je n'ai pas imaginées.
- **Historique court.** 34 mois, soit moins de 3 cycles saisonniers. Le backtest repose sur
  18 points de comparaison par modèle : la MAPE est indicative, pas précise.
- **Prévision sans variables explicatives.** Aucun effet des prix, des promotions, du calendrier
  (Tabaski, Ramadan, dont la date se décale chaque année) ni de la concurrence.
  Un événement inédit ne sera pas anticipé.
- **Intervalle approximatif.** Tiré de peu d'erreurs passées, il sous-estime probablement
  l'incertitude réelle, surtout au-delà de 3 mois.
- **Retours simplifiés.** Une commande « Retournée » est considérée comme entièrement
  retournée et sort du CA. Les retours partiels ne sont pas modélisés.
- **Suppressions plutôt que corrections.** Les quantités manquantes ou aberrantes sont
  écartées (≈ 0,7 % des lignes). Dans un vrai projet, je les ferais vérifier par l'équipe
  commerciale avant de décider.
- **Pas de marge.** Sans coût d'achat, le tableau de bord parle de chiffre d'affaires, pas de
  rentabilité. Un produit qui « porte la croissance » peut être peu rentable.

### Pistes d'amélioration
Ajouter les coûts pour suivre la marge, prévoir par produit pour piloter les stocks, ajouter
les jours fériés et fêtes mobiles comme variables, analyser la rétention des clients (cohortes).

---

## 4. Lancer le projet

```bash
git clone <url-du-depot>
cd tableau-de-bord-pme
python -m venv .venv && source .venv/bin/activate   # Windows : .venv\Scripts\activate
pip install -r requirements.txt

# (facultatif) régénérer les données et le nettoyage. Les fichiers sont déjà dans le dépôt
python -m src.generate_data
python -m src.cleaning

streamlit run app.py
# ou
python -m streamlit run app.py
pytest          # 7 tests : dates, villes, prix, aberrantes, nettoyage, KPI, prévision
```

### Déployer gratuitement sur Streamlit Community Cloud
1. Pousser le dépôt sur GitHub (public).
2. Sur [share.streamlit.io](https://share.streamlit.io), *Create app* → choisir le dépôt,
   la branche `main` et le fichier `app.py`.
3. Coller l'URL obtenue en haut de ce README.

## Structure

```
├── app.py                      # application Streamlit
├── src/
│   ├── generate_data.py        # simulation des ventes + injection des défauts
│   ├── cleaning.py             # nettoyage tracé
│   ├── kpis.py                 # indicateurs
│   └── forecast.py             # backtest et prévision
├── data/
│   ├── raw/ventes_brutes.csv
│   └── processed/              # ventes_propres.csv, rapport_nettoyage.json
├── tests/test_pipeline.py
└── docs/                       # captures d'écran
```
