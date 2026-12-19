
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler

# -----------------------------
# CONFIGURATION
# -----------------------------

st.set_page_config(
    page_title="Recherche produits similaires",
    page_icon="🔎",
    layout="wide"
)

st.title("🔎 Recherche de produits similaires")

st.write(
    "Saisis les caractéristiques de ton produit "
    "pour trouver les 5 produits les plus proches."
)

CSV_FILE = "PN - produit.csv"

# 14 caractéristiques
FEATURES = [
    "Prix", "VAR", "VOL",
    "VAR-1", "VAR-2", "VAR-3", "VAR-4",
    "VOL-1", "VOL-2", "VOL-3", "VOL-4",
    "W", "M", "3M"
]

# Caractéristiques transformées logarithmiquement
LOG_FEATURES = [
    "Prix", "VOL",
    "VOL-1", "VOL-2", "VOL-3", "VOL-4"
]

# -----------------------------
# CHARGEMENT DU CSV
# -----------------------------

@st.cache_data
def load_data():
    data = pd.read_csv(CSV_FILE)

    # Nettoyer les noms des colonnes
    data.columns = data.columns.str.strip()

    missing = [
        c for c in FEATURES
        if c not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Colonnes manquantes : {missing}"
        )

    data = data.dropna(subset=FEATURES).copy()

    data[FEATURES] = data[FEATURES].apply(
        pd.to_numeric,
        errors="raise"
    )

    return data


try:
    df = load_data()

except Exception as e:
    st.error(f"Erreur de chargement du CSV : {e}")
    st.stop()

st.success(
    f"Base chargée : {len(df)} produits"
)

# -----------------------------
# PREPARATION DES DONNEES
# -----------------------------

X = df[FEATURES].astype(float).copy()

X[LOG_FEATURES] = np.log1p(
    X[LOG_FEATURES].clip(lower=0)
)

scaler = RobustScaler()

X_scaled = scaler.fit_transform(X)

# -----------------------------
# FORMULAIRE DE SAISIE
# -----------------------------

st.subheader(
    "Caractéristiques de ton nouveau produit"
)

with st.form("product_form"):

    valeurs = {}

    col1, col2, col3 = st.columns(3)

    for i, feature in enumerate(FEATURES):

        with [col1, col2, col3][i % 3]:

            valeurs[feature] = st.number_input(
                feature,
                value=0.0,
                format="%.4f"
            )

    rechercher = st.form_submit_button(
        "🔍 Rechercher les 5 produits similaires",
        use_container_width=True
    )

# -----------------------------
# CALCUL DE SIMILARITE
# -----------------------------

if rechercher:

    nouveau = pd.DataFrame(
        [valeurs]
    )[FEATURES]

    nouveau[LOG_FEATURES] = np.log1p(
        nouveau[LOG_FEATURES].clip(lower=0)
    )

    nouveau_scaled = scaler.transform(nouveau)

    # Calcul des différences
    distances = np.abs(
        X_scaled - nouveau_scaled
    )

    # Poids égal pour les 14 caractéristiques
    distance_moyenne = distances.mean(axis=1)

    # Calcul du pourcentage de similarité
    similarites = (
        100 * np.exp(-distance_moyenne)
    )

    # -----------------------------
    # CLASSEMENT DES RESULTATS
    # -----------------------------

    resultats = df[["produit"]].copy()

    resultats["Similarité (%)"] = similarites

    resultats = resultats.sort_values(
        "Similarité (%)",
        ascending=False
    ).head(5)

    resultats["Similarité (%)"] = (
        resultats["Similarité (%)"].round(2)
    )

    # -----------------------------
    # AFFICHAGE
    # -----------------------------

    st.divider()

    st.subheader(
        "🏆 Les 5 produits les plus similaires"
    )

    for _, row in resultats.iterrows():

        nom = row["produit"]
        score = row["Similarité (%)"]

        st.write(f"**Produit {nom}**")

        st.progress(
            int(round(score)),
            text=f"{score:.2f} % de similarité"
        )

    st.divider()

    st.subheader("Tableau des résultats")

    st.dataframe(
        resultats,
        use_container_width=True,
        hide_index=True
    )
