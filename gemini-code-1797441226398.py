import io
import os
import numpy as np
import pandas as pd
import streamlit as st
import /usr/local/bin/python -m pip install --upgrade pip
/usr/local/bin/python -m pip install streamlit pandas numpy scikit-learn openpyxl as sk
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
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

DEFAULT_FILES = {
    "Base CAPEX (Base entrainement selon CAPEX.xlsx)": "Base entrainement selon CAPEX.xlsx",
    "Base LCOE (Base entrainement selon LCOE.xlsx)": "Base entrainement selon LCOE.xlsx",
}


@st.cache_data
def generer_base_demo(mode_demo: str) -> pd.DataFrame:
    """Génère une base d'entraînement synthétique cohérente pour tester l'application sans fichier."""
    rng = np.random.default_rng(42)
    n = 120
    population = rng.integers(250, 4000, size=n)
    menage = np.maximum(25, (population / rng.uniform(8.2, 9.8, size=n)).astype(int))
    distance = np.round(rng.uniform(0.5, 28.0, size=n), 2)

    techno = []
    puissance_kva = []
    for pop, dist in zip(population, distance):
        if dist <= 4.0 and pop >= 800:
            techno.append("Extension réseau HTA")
            puissance_kva.append("100 kVA")
        elif pop >= 1200:
            techno.append("Mini-réseau solaire PV + BESS")
            puissance_kva.append("63 kVA")
        else:
            techno.append("Système solaire décentralisé / SHG")
            puissance_kva.append("25 kVA")

    facteur_cout = 1.0 if mode_demo == "CAPEX" else 1.15
    cout_investissement = np.round(
        (menage * 1450 + distance * 8500 + population * 45) * facteur_cout, 2
    )
    lcoe_ou_capex_unitaire = np.round(
        (0.14 + distance * 0.004 + (1000.0 / np.maximum(population, 100)) * 0.08)
        * facteur_cout,
        4,
    )

    return pd.DataFrame(
        {
            "Code_Localite": [f"LOC_{i+1:03d}" for i in range(n)],
            "Population": population,
            "Ménage": menage,
            "Distance au réseau": distance,
            "Technologie Optimale": techno,
            "Coût total estimé": cout_investissement,
            "Indicateur unitaire": lcoe_ou_capex_unitaire,
            "Col_7_Demo": np.round(menage * 1.8, 2),
            "Col_8_Demo": np.round(population * 0.12, 2),
            "Col_9_Demo": np.round(distance * 120.0, 2),
            "Col_10_Demo": np.round(menage * 0.65, 2),
            "Col_11_Demo": np.round(population * 0.05, 2),
            "Puissance (kVA)": puissance_kva,
        }
    )


@st.cache_data
def generer_fichier_exemple_villages() -> pd.DataFrame:
    """Retourne un fichier d'exemple réaliste de 15 villages avec les 4 colonnes de base."""
    return pd.DataFrame(
        {
            "Nom village": [
                "Ndindy",
                "Keur Moussa",
                "Thiès Peulh",
                "Mbodiène",
                "Guinguinéo Sud",
                "Kaffrine Nord",
                "Podor Est",
                "Bignona Ouest",
                "Tambacounda Centre",
                "Linguère Nord",
                "Mbour Sud",
                "Fatick Est",
                "Sédhiou Nord",
                "Kédougou Est",
                "Matam Sud",
            ],
            "Population": [
                420,
                1350,
                2850,
                640,
                890,
                1720,
                510,
                1120,
                3400,
                760,
                2150,
                980,
                1490,
                580,
                1920,
            ],
            "Ménage": [
                48,
                152,
                315,
                72,
                98,
                195,
                58,
                128,
                380,
                85,
                240,
                110,
                168,
                65,
                215,
            ],
            "Distance au réseau": [
                14.5,
                3.2,
                1.1,
                9.8,
                16.4,
                6.5,
                22.0,
                11.3,
                0.8,
                19.5,
                2.4,
                8.7,
                13.1,
                24.6,
                5.4,
            ],
        }
    )


def _preparer_X(df_in: pd.DataFrame) -> pd.DataFrame:
    """Extrait les colonnes d'entrée (indices 1, 2, 3) et convertit proprement les nombres/textes."""
    X_raw = df_in.iloc[:, [1, 2, 3]].copy()
    X_raw.columns = [f"{str(c).strip()}_{i}" for i, c in enumerate(X_raw.columns)]

    for col in X_raw.columns:
        if pd.api.types.is_numeric_dtype(X_raw[col]):
            X_raw[col] = pd.to_numeric(X_raw[col], errors="coerce").replace(
                [np.inf, -np.inf], np.nan
            )
        else:
            converted = pd.to_numeric(
                X_raw[col]
                .astype(str)
                .str.replace("\u00a0", "", regex=False)
                .str.replace(" ", "", regex=False)
                .str.replace(",", ".", regex=False)
                .str.strip(),
                errors="coerce",
            )
            non_null_orig = X_raw[col].notna().sum()
            if non_null_orig > 0 and converted.notna().sum() / non_null_orig >= 0.7:
                X_raw[col] = converted.replace([np.inf, -np.inf], np.nan)
            else:
                X_raw[col] = X_raw[col].fillna("Inconnu").astype(str)
    return X_raw


def _construire_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Construit un préprocesseur robuste (imputation + encodage + mise à l'échelle)."""
    cols_num = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cols_cat = [c for c in X.columns if c not in cols_num]

    transformers = []
    if cols_num:
        transformers.append(
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                cols_num,
            )
        )
    if cols_cat:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cols_cat,
            )
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")


def construire_modeles_clf(X_ref: pd.DataFrame, n_est: int, m_depth: int, c_svc: float):
    prep = _construire_preprocessor(X_ref)
    return {
        "Random Forest": Pipeline(
            [
                ("prep", prep),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=n_est,
                        max_depth=m_depth,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
        "ExtraTrees": Pipeline(
            [
                ("prep", prep),
                (
                    "clf",
                    ExtraTreesClassifier(
                        n_estimators=n_est,
                        max_depth=m_depth,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
        "SVC (RBF)": Pipeline(
            [
                ("prep", prep),
                (
                    "clf",
                    SVC(
                        C=c_svc,
                        gamma="scale",
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
    }


def construire_modeles_reg(X_ref: pd.DataFrame, n_est: int, m_depth: int, c_svr: float):
    prep = _construire_preprocessor(X_ref)
    return {
        "Random Forest": Pipeline(
            [
                ("prep", prep),
                (
                    "reg",
                    RandomForestRegressor(
                        n_estimators=n_est, max_depth=m_depth, random_state=42
                    ),
                ),
            ]
        ),
        "Ridge": Pipeline(
            [
                ("prep", prep),
                ("reg", Ridge(alpha=1.0)),
            ]
        ),
        "SVR (RBF)": Pipeline(
            [
                ("prep", prep),
                ("reg", SVR(kernel="rbf", C=c_svr, epsilon=0.1)),
            ]
        ),
    }


# --- BARRE LATÉRALE : CHARGEMENT DE LA BASE D'ENTRAÎNEMENT & HYPERPARAMÈTRES ---
with st.sidebar:
    st.header("📁 1. Base d'entraînement (Modèles)")
    mode_source = st.radio(
        "Source de la base d'entraînement :",
        [
            "Fichiers du dépôt GitHub",
            "Importer une base Excel (.xlsx)",
            "Jeu de données d'exemple intégré (Démo)",
        ],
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
                f"Le fichier `{chemin_fichier}` est introuvable dans le dépôt. "
                "Importez-le ou activez le mode Démo."
            )
    elif mode_source == "Importer une base Excel (.xlsx)":
        uploaded_train = st.file_uploader(
            "Choisir le fichier d'entraînement", type=["xlsx", "xls"], key="train_file"
        )
        if uploaded_train is not None:
            xls = pd.ExcelFile(uploaded_train)
            feuille = st.selectbox("Feuille Excel :", xls.sheet_names)
            df = pd.read_excel(uploaded_train, sheet_name=feuille)
            nom_base = uploaded_train.name
    else:
        type_demo = st.selectbox("Type de base démo :", ["CAPEX", "LCOE"])
        df = generer_base_demo(type_demo)
        nom_base = f"DEMO_{type_demo}"
        st.caption("Base synthétique chargée pour simulation rapide.")

    st.divider()
    st.header("⚙️ 2. Hyperparamètres ML")
    n_estimators = st.slider("Nombre d'arbres (RF / ExtraTrees)", 50, 500, 200, step=50)
    max_depth = st.slider("Profondeur maximale (max_depth)", 2, 20, 6)
    svc_c = st.number_input("Paramètre C (SVC)", min_value=0.1, max_value=100.0, value=10.0)
    svr_c = st.number_input("Paramètre C (SVR)", min_value=1.0, max_value=500.0, value=100.0)


@st.cache_data(show_spinner="Évaluation des modèles en cours (Validation croisée)...")
def evaluer_modeles_v2(
    dataframe: pd.DataFrame, n_est: int, m_depth: int, c_svc: float, c_svr: float
):
    """Exécute la validation croisée sans crash et identifie les meilleurs modèles."""
    X = _preparer_X(dataframe)
    resultats_clf = []
    resultats_reg = []
    meilleurs_clf = {}
    meilleurs_reg = {}
    avertissements = []

    masque_x_valide = ~X.isna().all(axis=1)

    # 1) Classification : Col 5 (indice 4) et Col 13 (indice 12)
    indices_clf = [i for i in [4, 12] if i < dataframe.shape[1]]
    for idx_col in indices_clf:
        cible = str(dataframe.columns[idx_col])
        serie_y = dataframe.iloc[:, idx_col]
        masque_y = (
            masque_x_valide
            & serie_y.notna()
            & (serie_y.astype(str).str.strip() != "")
            & (serie_y.astype(str).str.lower() != "nan")
        )
        if masque_y.sum() < 4:
            avertissements.append(f"Classification `{cible}` ignorée (moins de 4 lignes valides).")
            continue

        X_sub = X.loc[masque_y].reset_index(drop=True)
        y_raw = serie_y.loc[masque_y].astype(str).str.strip().reset_index(drop=True)
        if y_raw.nunique() < 2:
            avertissements.append(f"Classification `{cible}` ignorée (une seule classe présente).")
            continue

        y = LabelEncoder().fit_transform(y_raw)
        min_classe = int(pd.Series(y).value_counts().min())
        n_splits = min(5, min_classe) if min_classe >= 2 else min(3, len(y))
        if n_splits < 2:
            continue

        cv = (
            StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            if min_classe >= 2
            else KFold(n_splits=n_splits, shuffle=True, random_state=42)
        )

        modeles_clf = construire_modeles_clf(X_sub, n_est, m_depth, c_svc)
        scores_cible = {}

        for nom, clf in modeles_clf.items():
            try:
                f1 = cross_val_score(clf, X_sub, y, cv=cv, scoring="f1_weighted", error_score="raise")
                mean_f1 = float(np.nanmean(f1))
                std_f1 = float(np.nanstd(f1))
            except Exception as err:
                mean_f1, std_f1 = 0.0, 0.0
                avertissements.append(f"Modèle `{nom}` sur `{cible}` : {err}")

            scores_cible[nom] = mean_f1
            resultats_clf.append(
                {
                    "Variable Cible": cible,
                    "Modèle": nom,
                    "F1_pondéré (Moyenne)": round(mean_f1, 4),
                    "Écart-type (+/-)": round(std_f1, 4),
                }
            )
        meilleurs_clf[cible] = max(scores_cible, key=scores_cible.get)

    # 2) Régression : colonnes numériques à partir de la colonne 6 (indice 5)
    for idx_col in range(5, dataframe.shape[1]):
        cible = str(dataframe.columns[idx_col])
        y_serie = pd.to_numeric(
            dataframe.iloc[:, idx_col]
            .astype(str)
            .str.replace(",", ".", regex=False)
            .str.strip(),
            errors="coerce",
        ).replace([np.inf, -np.inf], np.nan)

        masque_y = masque_x_valide & y_serie.notna()
        if masque_y.sum() < 4:
            continue

        X_sub = X.loc[masque_y].reset_index(drop=True)
        y = y_serie.loc[masque_y].astype(float).reset_index(drop=True)
        n_splits_reg = min(5, len(y))
        kf = KFold(n_splits=n_splits_reg, shuffle=True, random_state=42)

        modeles_reg = construire_modeles_reg(X_sub, n_est, m_depth, c_svr)
        scores = {}

        for nom, reg in modeles_reg.items():
            try:
                r2_vals = cross_val_score(reg, X_sub, y, cv=kf, scoring="r2", error_score="raise")
                scores[nom] = float(np.nanmean(r2_vals))
            except Exception as err:
                scores[nom] = -999.0
                avertissements.append(f"Régression `{nom}` sur `{cible}` : {err}")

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
        avertissements,
    )


def executer_predictions_lot(
    df_train: pd.DataFrame,
    df_villages_in: pd.DataFrame,
    col_village: str,
    col_pop: str,
    col_menage: str,
    col_dist: str,
    meilleurs_clf: dict,
    meilleurs_reg: dict,
    strategie_modele: str,
    n_est: int,
    m_depth: int,
    c_svc: float,
    c_svr: float,
) -> pd.DataFrame:
    """Entraîne les modèles sur df_train et prédit toutes les sorties pour df_villages_in."""
    X_train = _preparer_X(df_train)
    noms_features = list(X_train.columns)

    def _to_num(s: pd.Series) -> pd.Series:
        return pd.to_numeric(
            s.astype(str).str.replace(",", ".", regex=False).str.strip(),
            errors="coerce",
        )

    pop_num = _to_num(df_villages_in[col_pop])
    men_num = _to_num(df_villages_in[col_menage])
    dist_num = _to_num(df_villages_in[col_dist])

    X_pred = pd.DataFrame(
        {
            noms_features[0]: pop_num,
            noms_features[1]: men_num,
            noms_features[2]: dist_num,
        }
    )

    df_out = pd.DataFrame(
        {
            "Nom village": df_villages_in[col_village].astype(str),
            "Population": pop_num,
            "Ménage": men_num,
            "Distance au réseau": dist_num,
        }
    )

    masque_valide = ~X_pred.isna().any(axis=1)
    if not masque_valide.all():
        st.warning(
            f"⚠️ {(~masque_valide).sum()} ligne(s) contiennent des valeurs non numériques ou manquantes "
            "et seront ignorées lors de la prédiction."
        )

    X_pred_valide = X_pred.loc[masque_valide]
    if X_pred_valide.empty:
        return df_out

    # 1) Classification
    indices_clf = [i for i in [4, 12] if i < df_train.shape[1]]
    for idx_col in indices_clf:
        cible = str(df_train.columns[idx_col])
        serie_y = df_train.iloc[:, idx_col]
        masque_y = (
            ~X_train.isna().all(axis=1)
            & serie_y.notna()
            & (serie_y.astype(str).str.strip() != "")
            & (serie_y.astype(str).str.lower() != "nan")
        )
        y_raw = serie_y.loc[masque_y].astype(str).str.strip()
        if y_raw.nunique() < 1:
            continue

        le = LabelEncoder()
        y_enc = le.fit_transform(y_raw)
        X_tr_sub = X_train.loc[masque_y]

        modeles_clf = construire_modeles_clf(X_tr_sub, n_est, m_depth, c_svc)
        nom_choisi = (
            meilleurs_clf.get(cible, "Random Forest")
            if strategie_modele == "Meilleur modèle par cible (Auto)"
            else "Random Forest"
        )
        clf = modeles_clf[nom_choisi]
        clf.fit(X_tr_sub, y_enc)
        preds = le.inverse_transform(clf.predict(X_pred_valide))
        df_out.loc[masque_valide, f"{cible} [{nom_choisi}]"] = preds

    # 2) Régression
    for idx_col in range(5, df_train.shape[1]):
        cible = str(df_train.columns[idx_col])
        y_serie = pd.to_numeric(
            df_train.iloc[:, idx_col]
            .astype(str)
            .str.replace(",", ".", regex=False)
            .str.strip(),
            errors="coerce",
        ).replace([np.inf, -np.inf], np.nan)

        masque_y = ~X_train.isna().all(axis=1) & y_serie.notna()
        if masque_y.sum() < 2:
            continue

        y_reg = y_serie.loc[masque_y].astype(float)
        X_tr_sub = X_train.loc[masque_y]

        modeles_reg = construire_modeles_reg(X_tr_sub, n_est, m_depth, c_svr)
        nom_choisi = (
            meilleurs_reg.get(cible, "Random Forest")
            if strategie_modele == "Meilleur modèle par cible (Auto)"
            else "Random Forest"
        )
        reg = modeles_reg[nom_choisi]
        reg.fit(X_tr_sub, y_reg)
        preds_num = reg.predict(X_pred_valide)
        df_out.loc[masque_valide, f"{cible} [{nom_choisi}]"] = np.round(preds_num, 4)

    return df_out


# --- CORPS PRINCIPAL ---
if df is not None:
    if df.shape[1] < 5:
        st.error("La base d'entraînement sélectionnée doit contenir au moins 5 colonnes.")
        st.stop()

    cols_entree = [str(c) for c in df.columns[[1, 2, 3]]]
    st.info(
        f"**Base active :** `{nom_base}` ({df.shape[0]} lignes, {df.shape[1]} colonnes) | "
        f"**Variables d'entrée (X) :** `{cols_entree[0]}`, `{cols_entree[1]}`, `{cols_entree[2]}`"
    )

    df_clf, df_reg, meilleurs_clf, meilleurs_reg, avertissements = evaluer_modeles_v2(
        df, n_estimators, max_depth, svc_c, svr_c
    )

    if avertissements:
        with st.expander("⚠️ Détails techniques / Avertissements sur certaines colonnes", expanded=False):
            for msg in avertissements:
                st.write(f"- {msg}")

    tab_batch, tab_sim, tab_bench, tab_data = st.tabs(
        [
            "📂 Prédiction par lot (Fichier Villages)",
            "🔮 Simulateur Unitaire",
            "📊 Benchmark & Évaluation (CV)",
            "📋 Base d'entraînement",
        ]
    )

    # =========================================================================
    # ONGLET 1 : PRÉDICTION PAR LOT (NOM VILLAGE ; POPULATION ; MÉNAGE ; DISTANCE)
    # =========================================================================
    with tab_batch:
        st.subheader("📂 Chargement d'une liste de villages à électrifier")
        st.markdown(
            "Téléchargez le **fichier exemple** (15 villages, 4 colonnes : `Nom village`, "
            "`Population`, `Ménage`, `Distance au réseau`), chargez-le directement ou "
            "importez votre propre fichier `.xlsx` / `.csv`."
        )

        df_exemple = generer_fichier_exemple_villages()
        buf_ex = io.BytesIO()
        with pd.ExcelWriter(buf_ex, engine="openpyxl") as writer:
            df_exemple.to_excel(writer, sheet_name="Villages", index=False)

        if "utiliser_exemple_villages" not in st.session_state:
            st.session_state["utiliser_exemple_villages"] = False

        c_dl, c_load, c_strat = st.columns([1.2, 1.2, 1.6])
        with c_dl:
            st.download_button(
                label="📥 Télécharger le fichier exemple (.xlsx)",
                data=buf_ex.getvalue(),
                file_name="Exemple_Villages_Simulation.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                type="primary",
            )
        with c_load:
            if st.button("⚡ Charger l'exemple pour simuler"):
                st.session_state["utiliser_exemple_villages"] = True
        with c_strat:
            strategie_modele = st.radio(
                "Stratégie de sélection des modèles :",
                ["Meilleur modèle par cible (Auto)", "Random Forest uniquement"],
                horizontal=True,
            )

        fichier_villages = st.file_uploader(
            "Ou importer votre fichier des villages (.xlsx, .xls, .csv)",
            type=["xlsx", "xls", "csv"],
            key="villages_uploader",
        )

        df_villages = None
        source_villages = ""

        if fichier_villages is not None:
            st.session_state["utiliser_exemple_villages"] = False
            source_villages = fichier_villages.name
            if fichier_villages.name.lower().endswith(".csv"):
                df_villages = pd.read_csv(fichier_villages, sep=None, engine="python")
            else:
                xls_v = pd.ExcelFile(fichier_villages)
                feuille_v = (
                    st.selectbox(
                        "Sélectionner la feuille du fichier villages :",
                        xls_v.sheet_names,
                        key="sheet_villages",
                    )
                    if len(xls_v.sheet_names) > 1
                    else xls_v.sheet_names[0]
                )
                df_villages = pd.read_excel(fichier_villages, sheet_name=feuille_v)
        elif st.session_state["utiliser_exemple_villages"]:
            df_villages = df_exemple.copy()
            source_villages = "Exemple_Villages_Simulation.xlsx (15 villages)"

        if df_villages is not None:
            st.success(
                f"Source active : **{source_villages}** — **{len(df_villages)} villages** chargés."
            )

            if df_villages.shape[1] < 4:
                st.error(
                    "Le fichier doit contenir au moins 4 colonnes : "
                    "Nom village, Population, Ménage et Distance au réseau."
                )
            else:
                cols_v = [str(c) for c in df_villages.columns]

                def trouver_col(mots_cles, defaut_idx):
                    for i, c in enumerate(cols_v):
                        c_low = c.lower()
                        if any(m in c_low for m in mots_cles):
                            return i
                    return min(defaut_idx, len(cols_v) - 1)

                idx_vil = trouver_col(["village", "localit", "nom"], 0)
                idx_pop = trouver_col(["pop"], 1)
                idx_men = trouver_col(["menage", "ménage", "foyer"], 2)
                idx_dist = trouver_col(["dist", "reseau", "réseau", "hta"], 3)

                with st.expander(
                    "🔗 Vérifier / Ajuster la correspondance des 4 colonnes",
                    expanded=False,
                ):
                    m1, m2, m3, m4 = st.columns(4)
                    col_village = m1.selectbox("Colonne 'Nom village'", cols_v, index=idx_vil)
                    col_pop = m2.selectbox(
                        f"Colonne 'Population' (→ {cols_entree[0]})", cols_v, index=idx_pop
                    )
                    col_menage = m3.selectbox(
                        f"Colonne 'Ménage' (→ {cols_entree[1]})", cols_v, index=idx_men
                    )
                    col_dist = m4.selectbox(
                        f"Colonne 'Distance au réseau' (→ {cols_entree[2]})",
                        cols_v,
                        index=idx_dist,
                    )

                df_resultats_villages = executer_predictions_lot(
                    df_train=df,
                    df_villages_in=df_villages,
                    col_village=col_village,
                    col_pop=col_pop,
                    col_menage=col_menage,
                    col_dist=col_dist,
                    meilleurs_clf=meilleurs_clf,
                    meilleurs_reg=meilleurs_reg,
                    strategie_modele=strategie_modele,
                    n_est=n_estimators,
                    m_depth=max_depth,
                    c_svc=svc_c,
                    c_svr=svr_c,
                )

                st.markdown("### 📊 Synthèse des résultats")
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Villages analysés", f"{len(df_resultats_villages):,}".replace(",", " "))
                k2.metric(
                    "Population totale",
                    f"{int(df_resultats_villages['Population'].fillna(0).sum()):,}".replace(
                        ",", " "
                    ),
                )
                k3.metric(
                    "Ménages totaux",
                    f"{int(df_resultats_villages['Ménage'].fillna(0).sum()):,}".replace(
                        ",", " "
                    ),
                )
                k4.metric(
                    "Distance moyenne réseau",
                    f"{df_resultats_villages['Distance au réseau'].mean():.2f} km",
                )

                if df_resultats_villages.shape[1] > 4:
                    col_tech_pred = df_resultats_villages.columns[4]
                    st.markdown(f"**Répartition des solutions ({col_tech_pred}) :**")
                    st.bar_chart(df_resultats_villages[col_tech_pred].value_counts())

                st.markdown("### 📋 Tableau détaillé des prédictions par village")
                st.dataframe(df_resultats_villages, use_container_width=True, hide_index=True)

                buf_res_v = io.BytesIO()
                with pd.ExcelWriter(buf_res_v, engine="openpyxl") as writer:
                    df_resultats_villages.to_excel(
                        writer, sheet_name="Predictions_Villages", index=False
                    )

                st.download_button(
                    label="📥 Télécharger les résultats de simulation (.xlsx)",
                    data=buf_res_v.getvalue(),
                    file_name=f"Predictions_Villages_{nom_base}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )

    # =========================================================================
    # ONGLET 2 : SIMULATEUR UNITAIRE
    # =========================================================================
    with tab_sim:
        st.subheader("🔮 Simulation sur un village unique")
        X_full = _preparer_X(df)
        noms_prep = list(X_full.columns)
        valeurs_saisies = {}

        with st.form("form_prediction"):
            c_nom, c_in1, c_in2, c_in3 = st.columns(4)
            nom_vil_sim = c_nom.text_input("Nom village", value="Village Test")

            for col_ui, col_prep, col_label in zip(
                [c_in1, c_in2, c_in3], noms_prep, cols_entree
            ):
                serie = X_full[col_prep]
                with col_ui:
                    if pd.api.types.is_numeric_dtype(serie):
                        val_med = float(serie.median()) if serie.notna().any() else 0.0
                        valeurs_saisies[col_prep] = st.number_input(
                            f"{col_label}",
                            value=val_med,
                            format="%.2f",
                        )
                    else:
                        options = sorted(serie.dropna().astype(str).unique().tolist())
                        valeurs_saisies[col_prep] = st.selectbox(f"{col_label}", options)

            lancer_pred = st.form_submit_button("Lancer la prédiction", type="primary")

        if lancer_pred:
            X_new = pd.DataFrame([valeurs_saisies])
            st.markdown(f"### Résultats pour **{nom_vil_sim}**")

            indices_clf = [i for i in [4, 12] if i < df.shape[1]]
            if indices_clf:
                cols_res_clf = st.columns(len(indices_clf))
                for col_ui, idx_col in zip(cols_res_clf, indices_clf):
                    cible = str(df.columns[idx_col])
                    serie_y = df.iloc[:, idx_col]
                    masque_y = (
                        ~X_full.isna().all(axis=1)
                        & serie_y.notna()
                        & (serie_y.astype(str).str.strip() != "")
                    )
                    y_raw = serie_y.loc[masque_y].astype(str).str.strip()
                    le = LabelEncoder()
                    y_enc = le.fit_transform(y_raw)
                    nom_choisi = meilleurs_clf.get(cible, "Random Forest")
                    clf = construire_modeles_clf(
                        X_full.loc[masque_y], n_estimators, max_depth, svc_c
                    )[nom_choisi]
                    clf.fit(X_full.loc[masque_y], y_enc)
                    pred_label = le.inverse_transform(clf.predict(X_new))[0]
                    col_ui.metric(label=f"{cible} ({nom_choisi})", value=str(pred_label))

            res_reg_pred = []
            for idx_col in range(5, df.shape[1]):
                cible = str(df.columns[idx_col])
                y_serie = pd.to_numeric(
                    df.iloc[:, idx_col]
                    .astype(str)
                    .str.replace(",", ".", regex=False)
                    .str.strip(),
                    errors="coerce",
                ).replace([np.inf, -np.inf], np.nan)
                masque_y = ~X_full.isna().all(axis=1) & y_serie.notna()
                if masque_y.sum() < 2:
                    continue
                y_reg = y_serie.loc[masque_y].astype(float)
                nom_choisi = meilleurs_reg.get(cible, "Random Forest")
                reg = construire_modeles_reg(
                    X_full.loc[masque_y], n_estimators, max_depth, svr_c
                )[nom_choisi]
                reg.fit(X_full.loc[masque_y], y_reg)
                pred_val = float(reg.predict(X_new)[0])
                res_reg_pred.append(
                    {
                        "Indicateur": cible,
                        "Modèle utilisé": nom_choisi,
                        "Valeur Prédite": round(pred_val, 4),
                    }
                )

            if res_reg_pred:
                st.dataframe(
                    pd.DataFrame(res_reg_pred), use_container_width=True, hide_index=True
                )

    # =========================================================================
    # ONGLET 3 : BENCHMARK & ÉVALUATION (CV)
    # =========================================================================
    with tab_bench:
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

        with col2:
            st.subheader("📈 Régression (Variables techniques & économiques)")
            if not df_reg.empty:
                st.dataframe(df_reg, use_container_width=True, hide_index=True)
                chart_reg = df_reg.set_index("Variable Cible")[
                    ["R² Random Forest", "R² Ridge", "R² SVR (RBF)"]
                ]
                st.bar_chart(chart_reg)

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
    # ONGLET 4 : APERÇU DE LA BASE D'ENTRAÎNEMENT
    # =========================================================================
    with tab_data:
        st.subheader("📋 Données d'entraînement")
        st.dataframe(df, use_container_width=True)
        st.subheader("📊 Statistiques descriptives")
        st.dataframe(df.describe(), use_container_width=True)

else:
    st.info(
        "👈 Veuillez sélectionner une base d'entraînement, importer un fichier Excel "
        "ou activer le mode **Jeu de données d'exemple intégré (Démo)** dans le panneau latéral."
    )