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
    page_title="Benchmark & Prédiction Électrification (CAPEX / LCOE)",
    page_icon="⚡",
    layout="wide",
)

st.title("⚡ Outil d'Aide à la Décision — Électrification & Dimensionnement")
st.markdown(
    "Évaluation comparative des modèles de Machine Learning (Classification & Régression) "
    "et simulation prédictive sur les bases **CAPEX** et **LCOE**."
)

# Fichiers par défaut présents dans le dépôt
DEFAULT_FILES = {
    "Base CAPEX (Base entrainement selon CAPEX.xlsx)": "Base entrainement selon CAPEX.xlsx",
    "Base LCOE (Base entrainement selon LCOE.xlsx)": "Base entrainement selon LCOE.xlsx",
}

# --- BARRE LATÉRALE : CHARGEMENT & PARAMÈTRES ---
with st.sidebar:
    st.header("📁 1. Source des données")
    mode_source = st.radio(
        "Mode de chargement :",
        ["Fichiers du dépôt GitHub", "Importer un fichier Excel (.xlsx)"],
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
                f"Le fichier `{chemin_fichier}` est introuvable dans le répertoire courant. "
                "Veuillez l'ajouter au dépôt ou utiliser l'option d'importation ci-dessus."
            )
    else:
        uploaded_file = st.file_uploader("Choisir un fichier Excel", type=["xlsx", "xls"])
        if uploaded_file is not None:
            xls = pd.ExcelFile(uploaded_file)
            feuille = st.selectbox("Feuille Excel :", xls.sheet_names)
            df = pd.read_excel(uploaded_file, sheet_name=feuille)
            nom_base = uploaded_file.name

    st.divider()
    st.header("⚙️ 2. Hyperparamètres")
    n_estimators = st.slider("Nombre d'arbres (RF / ExtraTrees)", 50, 500, 200, step=50)
    max_depth = st.slider("Profondeur maximale (max_depth)", 2, 20, 6)
    svc_c = st.number_input("Paramètre C (SVC)", min_value=0.1, max_value=100.0, value=10.0)
    svr_c = st.number_input("Paramètre C (SVR)", min_value=1.0, max_value=500.0, value=100.0)


@st.cache_data(show_spinner="Évaluation des modèles en cours (Validation croisée)...")
def evaluer_modeles(dataframe, n_est, m_depth, c_svc, c_svr):
    """Exécute la validation croisée pour la classification et la régression."""
    X = dataframe.iloc[:, [1, 2, 3]]
    resultats_clf = []
    resultats_reg = []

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

        modeles_clf = {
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

        for nom, clf in modeles_clf.items():
            f1 = cross_val_score(clf, X, y, cv=cv, scoring="f1_weighted")
            resultats_clf.append(
                {
                    "Variable Cible": cible,
                    "Modèle": nom,
                    "F1_pondéré (Moyenne)": round(float(f1.mean()), 4),
                    "Écart-type (+/-)": round(float(f1.std()), 4),
                }
            )

    # 2) Régression : colonnes numériques à partir de la colonne 6 (indice 5)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    for idx_col in range(5, dataframe.shape[1]):
        if not pd.api.types.is_numeric_dtype(dataframe.iloc[:, idx_col]):
            continue
        cible = dataframe.columns[idx_col]
        y = dataframe.iloc[:, idx_col].astype(float)

        modeles_reg = {
            "Random Forest": RandomForestRegressor(
                n_estimators=n_est, max_depth=m_depth, random_state=42
            ),
            "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
            "SVR (RBF)": make_pipeline(
                StandardScaler(), SVR(kernel="rbf", C=c_svr, epsilon=0.1)
            ),
        }

        scores = {
            nom: float(cross_val_score(reg, X, y, cv=kf, scoring="r2").mean())
            for nom, reg in modeles_reg.items()
        }
        meilleur = max(scores, key=scores.get)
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

    return pd.DataFrame(resultats_clf), pd.DataFrame(resultats_reg)


# --- CORPS PRINCIPAL DE L'APPLICATION ---
if df is not None:
    if df.shape[1] < 5:
        st.error("Le fichier sélectionné doit contenir au moins 5 colonnes.")
        st.stop()

    cols_entree = list(df.columns[[1, 2, 3]])
    st.info(
        f"**Base active :** `{nom_base}` ({df.shape[0]} lignes, {df.shape[1]} colonnes) | "
        f"**Variables d'entrée (X) :** `{cols_entree[0]}`, `{cols_entree[1]}`, `{cols_entree[2]}`"
    )

    tab_bench, tab_sim, tab_data = st.tabs(
        [
            "📊 Benchmark & Évaluation (CV)",
            "🔮 Simulateur / Prédiction",
            "📋 Aperçu des données",
        ]
    )

    # =========================================================================
    # ONGLET 1 : BENCHMARK & ÉVALUATION
    # =========================================================================
    with tab_bench:
        df_clf, df_reg = evaluer_modeles(df, n_estimators, max_depth, svc_c, svr_c)

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("🎯 Classification (Technologie & Puissance)")
            if not df_clf.empty:
                st.dataframe(df_clf, use_container_width=True, hide_index=True)
                pivot_clf = df_clf.pivot(
                    index="Variable Cible",
                    columns="Modèle",
                    values="F1_pondéré (Moyenne)",
                )
                st.bar_chart(pivot_clf)
            else:
                st.warning("Colonnes cibles de classification (indices 4 et 12) non trouvées.")

        with col2:
            st.subheader("📈 Régression (Variables techniques & économiques)")
            if not df_reg.empty:
                st.dataframe(df_reg, use_container_width=True, hide_index=True)
                chart_reg = df_reg.set_index("Variable Cible")[
                    ["R² Random Forest", "R² Ridge", "R² SVR (RBF)"]
                ]
                st.bar_chart(chart_reg)
            else:
                st.warning("Aucune colonne numérique trouvée à partir de la colonne 6.")

        # Bouton d'exportation Excel des résultats du benchmark
        buffer = io.BytesIO()
        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
            if not df_clf.empty:
                df_clf.to_excel(writer, sheet_name="Classification", index=False)
            if not df_reg.empty:
                df_reg.to_excel(writer, sheet_name="Regression", index=False)

        st.download_button(
            label="📥 Télécharger le rapport complet d'évaluation (.xlsx)",
            data=buffer.getvalue(),
            file_name=f"Resultats_Benchmark_{nom_base}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

    # =========================================================================
    # ONGLET 2 : SIMULATEUR / PRÉDICTION EN DIRECT
    # =========================================================================
    with tab_sim:
        st.subheader("🔮 Prédiction sur un nouveau cas d'étude")
        st.markdown(
            "Renseignez les trois paramètres d'entrée pour obtenir les prédictions "
            "à partir des modèles entraînés sur l'ensemble de la base active."
        )

        X_full = df.iloc[:, [1, 2, 3]]
        valeurs_saisies = {}

        with st.form("form_prediction"):
            c_in1, c_in2, c_in3 = st.columns(3)
            for idx, (col_ui, col_name) in enumerate(zip([c_in1, c_in2, c_in3], cols_entree)):
                serie = X_full[col_name]
                with col_ui:
                    if pd.api.types.is_numeric_dtype(serie):
                        val_med = float(serie.median())
                        valeurs_saisies[col_name] = st.number_input(
                            f"{col_name}",
                            value=val_med,
                            format="%.2f",
                        )
                    else:
                        options = sorted(serie.dropna().astype(str).unique().tolist())
                        valeurs_saisies[col_name] = st.selectbox(f"{col_name}", options)

            lancer_pred = st.form_submit_button("Lancer la prédiction", type="primary")

        if lancer_pred:
            X_new = pd.DataFrame([valeurs_saisies])

            st.markdown("### Résultats de la prédiction")
            # 1. Prédictions de classification
            indices_clf = [i for i in [4, 12] if i < df.shape[1]]
            if indices_clf:
                cols_res_clf = st.columns(len(indices_clf))
                for col_ui, idx_col in zip(cols_res_clf, indices_clf):
                    cible = df.columns[idx_col]
                    le = LabelEncoder()
                    y_enc = le.fit_transform(df.iloc[:, idx_col].astype(str))
                    clf = RandomForestClassifier(
                        n_estimators=n_estimators,
                        max_depth=max_depth,
                        class_weight="balanced",
                        random_state=42,
                    )
                    clf.fit(X_full, y_enc)
                    pred_label = le.inverse_transform(clf.predict(X_new))[0]
                    col_ui.metric(label=cible, value=str(pred_label))

            # 2. Prédictions de régression
            res_reg_pred = []
            for idx_col in range(5, df.shape[1]):
                if not pd.api.types.is_numeric_dtype(df.iloc[:, idx_col]):
                    continue
                cible = df.columns[idx_col]
                y_reg = df.iloc[:, idx_col].astype(float)
                reg = RandomForestRegressor(
                    n_estimators=n_estimators, max_depth=max_depth, random_state=42
                )
                reg.fit(X_full, y_reg)
                pred_val = float(reg.predict(X_new)[0])
                res_reg_pred.append({"Indicateur": cible, "Valeur Prédite": round(pred_val, 4)})

            if res_reg_pred:
                st.dataframe(
                    pd.DataFrame(res_reg_pred), use_container_width=True, hide_index=True
                )

    # =========================================================================
    # ONGLET 3 : APERÇU DES DONNÉES
    # =========================================================================
    with tab_data:
        st.subheader("📋 Données sources")
        st.dataframe(df, use_container_width=True)
        st.subheader("📊 Statistiques descriptives")
        st.dataframe(df.describe(), use_container_width=True)

else:
    st.info(
        "👈 Veuillez sélectionner une base de données existante ou importer un fichier Excel "
        "dans le panneau latéral pour démarrer l'analyse."
    )