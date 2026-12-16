import io
import os
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import (
    ExtraTreesClassifier,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC, SVR

# Configuration de la page
st.set_page_config(
    page_title="Outil d'Aide à la Décision — Électrification Rurale",
    page_icon="⚡",
    layout="wide",
)

st.title("⚡ Outil d'Aide à la Décision — Électrification Rurale (CAPEX / LCOE)")
st.markdown(
    "Évaluation comparative des modèles de Machine Learning, simulation unitaire "
    "et **planification par lot sur liste de villages**."
)

# Fichiers d'entraînement par défaut
DEFAULT_FILES = {
    "Base CAPEX (Base entrainement selon CAPEX.xlsx)": "Base entrainement selon CAPEX.xlsx",
    "Base LCOE (Base entrainement selon LCOE.xlsx)": "Base entrainement selon LCOE.xlsx",
}

# --- BARRE LATÉRALE : CHARGEMENT DE LA BASE D'ENTRAÎNEMENT & HYPERPARAMÈTRES ---
with st.sidebar:
    st.header("📁 1. Base d'entraînement (Modèles)")
    mode_source = st.radio(
        "Source de la base d'entraînement :",
        ["Fichiers du dépôt GitHub", "Importer une base Excel (.xlsx)"],
    )

    df = None
    nom_base = ""

    if mode_source == "Fichiers du dépôt GitHub":
        choix_base = st.selectbox("Sélectionner la base :", list(DEFAULT_FILES.keys()))
        chemin_fichier = DEFAULT_FILES[choix_base]
        nom_base = "CAPEX" if "CAPEX" in choix_base else "LCOE"

        if os.path.exists(chemin_fichier):
            xls = pd.ExcelFile(chemin_fichier)
            feuille = st.selectbox("Feuille Excel :", xls.sheet_names)
            df = pd.read_excel(chemin_fichier, sheet_name=feuille)
        else:
            st.warning(
                f"Le fichier `{chemin_fichier}` est introuvable dans le répertoire. "
                "Importez-le via l'option ci-dessus."
            )
    else:
        uploaded_train = st.file_uploader(
            "Choisir le fichier d'entraînement", type=["xlsx", "xls"], key="train_file"
        )
        if uploaded_train is not None:
            xls = pd.ExcelFile(uploaded_train)
            feuille = st.selectbox("Feuille Excel :", xls.sheet_names)
            df = pd.read_excel(uploaded_train, sheet_name=feuille)
            nom_base = uploaded_train.name

    st.divider()
    st.header("⚙️ 2. Hyperparamètres ML")
    n_estimators = st.slider("Nombre d'arbres (RF / ExtraTrees)", 50, 500, 200, step=50)
    max_depth = st.slider("Profondeur maximale (max_depth)", 2, 20, 6)
    svc_c = st.number_input("Paramètre C (SVC)", min_value=0.1, max_value=100.0, value=10.0)
    svr_c = st.number_input("Paramètre C (SVR)", min_value=1.0, max_value=500.0, value=100.0)


def construire_modeles_clf(n_est, m_depth, c_svc):
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=n_est,
            max_depth=m_depth,
            class_weight="balanced",
            random_state=42,
        ),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=n_est,
            max_depth=m_depth,
            class_weight="balanced",
            random_state=42,
        ),
        "SVC (RBF)": make_pipeline(
            StandardScaler(),
            SVC(
                C=c_svc,
                gamma="scale",
                class_weight="balanced",
                random_state=42,
            ),
        ),
    }


def construire_modeles_reg(n_est, m_depth, c_svr):
    return {
        "Random Forest": RandomForestRegressor(
            n_estimators=n_est, max_depth=m_depth, random_state=42
        ),
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "SVR (RBF)": make_pipeline(
            StandardScaler(), SVR(kernel="rbf", C=c_svr, epsilon=0.1)
        ),
    }


@st.cache_data(show_spinner="Évaluation des modèles en cours (Validation croisée)...")
def evaluer_modeles(dataframe, n_est, m_depth, c_svc, c_svr):
    """Exécute la validation croisée et identifie les meilleurs modèles par cible."""
    X = dataframe.iloc[:, [1, 2, 3]]
    resultats_clf = []
    resultats_reg = []
    meilleurs_clf = {}
    meilleurs_reg = {}

    # 1) Classification : Col 5 (indice 4) et Col 13 (indice 12)
    indices_clf = [i for i in [4, 12] if i < dataframe.shape[1]]
    for idx_col in indices_clf:
        cible = dataframe.columns[idx_col]
        y = LabelEncoder().fit_transform(dataframe.iloc[:, idx_col].astype(str))
        min_classe = pd.Series(y).value_counts().min()
        n_splits = min(5, int(min_classe)) if min_classe >= 2 else 2
        cv = (
            StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            if min_classe >= 2
            else KFold(n_splits=3, shuffle=True, random_state=42)
        )

        modeles_clf = construire_modeles_clf(n_est, m_depth, c_svc)
        scores_cible = {}

        for nom, clf in modeles_clf.items():
            f1 = cross_val_score(clf, X, y, cv=cv, scoring="f1_weighted")
            mean_f1 = float(f1.mean())
            scores_cible[nom] = mean_f1
            resultats_clf.append(
                {
                    "Variable Cible": cible,
                    "Modèle": nom,
                    "F1_pondéré (Moyenne)": round(mean_f1, 4),
                    "Écart-type (+/-)": round(float(f1.std()), 4),
                }
            )
        meilleurs_clf[cible] = max(scores_cible, key=scores_cible.get)

    # 2) Régression : colonnes numériques à partir de la colonne 6 (indice 5)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    for idx_col in range(5, dataframe.shape[1]):
        if not pd.api.types.is_numeric_dtype(dataframe.iloc[:, idx_col]):
            continue
        cible = dataframe.columns[idx_col]
        y = dataframe.iloc[:, idx_col].astype(float)

        modeles_reg = construire_modeles_reg(n_est, m_depth, c_svr)
        scores = {
            nom: float(cross_val_score(reg, X, y, cv=kf, scoring="r2").mean())
            for nom, reg in modeles_reg.items()
        }
        meilleur = max(scores, key=scores.get)
        meilleurs_reg[cible] = meilleur
        resultats_reg.append(
            {
                "Variable Cible": cible,
                "Meilleur Modèle": meilleur,
                "Meilleur R²": round(scores[meilleur], 4),
                "R² Random Forest": round(scores["Random Forest"], 4),
                "R² Ridge": round(scores["Ridge"], 4),
                "R² SVR (RBF)": round(scores["SVR (RBF)"], 4),
            }
        )

    return (
        pd.DataFrame(resultats_clf),
        pd.DataFrame(resultats_reg),
        meilleurs_clf,
        meilleurs_reg,
    )


def executer_predictions_lot(
    df_train,
    df_villages_in,
    col_village,
    col_pop,
    col_menage,
    col_dist,
    meilleurs_clf,
    meilleurs_reg,
    strategie_modele,
    n_est,
    m_depth,
    c_svc,
    c_svr,
):
    """Entraîne les modèles sur df_train et prédit toutes les sorties pour df_villages_in."""
    X_train = df_train.iloc[:, [1, 2, 3]].copy()
    noms_features = list(X_train.columns)

    # Préparation de la matrice d'entrée alignée sur les noms de colonnes d'entraînement
    X_pred = pd.DataFrame(
        {
            noms_features[0]: pd.to_numeric(df_villages_in[col_pop], errors="coerce"),
            noms_features[1]: pd.to_numeric(df_villages_in[col_menage], errors="coerce"),
            noms_features[2]: pd.to_numeric(df_villages_in[col_dist], errors="coerce"),
        }
    )

    df_out = pd.DataFrame(
        {
            "Nom village": df_villages_in[col_village].astype(str),
            "Population": X_pred[noms_features[0]],
            "Ménage": X_pred[noms_features[1]],
            "Distance au réseau": X_pred[noms_features[2]],
        }
    )

    # Vérifier les valeurs manquantes
    masque_valide = ~X_pred.isna().any(axis=1)
    if not masque_valide.all():
        st.warning(
            f"⚠️ {(~masque_valide).sum()} ligne(s) contiennent des valeurs non numériques ou manquantes "
            "et seront ignorées lors de la prédiction."
        )

    X_pred_valide = X_pred[masque_valide]
    if X_pred_valide.empty:
        return df_out

    # 1) Classification : Col 5 (indice 4) et Col 13 (indice 12)
    indices_clf = [i for i in [4, 12] if i < df_train.shape[1]]
    for idx_col in indices_clf:
        cible = df_train.columns[idx_col]
        le = LabelEncoder()
        y_enc = le.fit_transform(df_train.iloc[:, idx_col].astype(str))

        modeles_clf = construire_modeles_clf(n_est, m_depth, c_svc)
        nom_choisi = (
            meilleurs_clf.get(cible, "Random Forest")
            if strategie_modele == "Meilleur modèle par cible (Auto)"
            else "Random Forest"
        )
        clf = modeles_clf[nom_choisi]
        clf.fit(X_train, y_enc)
        preds = le.inverse_transform(clf.predict(X_pred_valide))
        df_out.loc[masque_valide, f"{cible} [{nom_choisi}]"] = preds

    # 2) Régression : colonnes numériques à partir de la colonne 6 (indice 5)
    for idx_col in range(5, df_train.shape[1]):
        if not pd.api.types.is_numeric_dtype(df_train.iloc[:, idx_col]):
            continue
        cible = df_train.columns[idx_col]
        y_reg = df_train.iloc[:, idx_col].astype(float)

        modeles_reg = construire_modeles_reg(n_est, m_depth, c_svr)
        nom_choisi = (
            meilleurs_reg.get(cible, "Random Forest")
            if strategie_modele == "Meilleur modèle par cible (Auto)"
            else "Random Forest"
        )
        reg = modeles_reg[nom_choisi]
        reg.fit(X_train, y_reg)
        preds_num = reg.predict(X_pred_valide)
        df_out.loc[masque_valide, f"{cible} [{nom_choisi}]"] = np.round(preds_num, 4)

    return df_out


# --- CORPS PRINCIPAL DE L'APPLICATION ---
if df is not None:
    if df.shape[1] < 5:
        st.error("La base d'entraînement sélectionnée doit contenir au moins 5 colonnes.")
        st.stop()

    cols_entree = list(df.columns[[1, 2, 3]])
    st.info(
        f"**Base active :** `{nom_base}` ({df.shape[0]} lignes, {df.shape[1]} colonnes) | "
        f"**Variables d'entrée (X) :** `{cols_entree[0]}`, `{cols_entree[1]}`, `{cols_entree[2]}`"
    )

    # Évaluation en cache pour alimenter à la fois le benchmark et le choix auto des meilleurs modèles
    df_clf, df_reg, meilleurs_clf, meilleurs_reg = evaluer_modeles(
        df, n_estimators, max_depth, svc_c, svr_c
    )

    tab_batch, tab_sim, tab_bench, tab_data = st.tabs(