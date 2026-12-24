import io
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

# Modèles optionnels : XGBoost & LightGBM
try:
    from xgboost import XGBClassifier, XGBRegressor

    HAS_XGB = True
except ImportError:
    XGBClassifier = None
    XGBRegressor = None
    HAS_XGB = False

try:
    from lightgbm import LGBMClassifier, LGBMRegressor

    HAS_LGBM = True
except ImportError:
    LGBMClassifier = None
    LGBMRegressor = None
    HAS_LGBM = False

# Identifiants d'accès pour ajouter/importer de nouvelles données d'entraînement
LOGIN_AUTORISE = "Madiop"
MDP_AUTORISE = "Madiop@"

# Indices 0-based correspondant aux colonnes Excel 2, 3 et 4
INPUT_COL_INDICES = [1, 2, 3]
DEFAULT_SHEET_NAME = "Feuil1"

# Configuration de la page
st.set_page_config(
    page_title="Outil d'Aide à la Décision — Électrification Rurale",
    page_icon="⚡",
    layout="wide",
)

st.title("⚡ Outil d'Aide à la Décision — Électrification Rurale (CAPEX / LCOE / TRI)")
st.markdown(
    "Évaluation comparative des modèles de Machine Learning (RF, ExtraTrees, SVC/SVR, "
    "Linéaire / Régression Logistique, KNN, Arbre de Décision, **XGBoost**, **LightGBM**), "
    "métriques détaillées du meilleur modèle, simulation unitaire, **planification par lot**, "
    "**distributions par technologie** et **analyse croisée / sensibilité**."
)

if not HAS_XGB or not HAS_LGBM:
    manquants = [
        name
        for name, ok in [("xgboost", HAS_XGB), ("lightgbm", HAS_LGBM)]
        if not ok
    ]
    st.warning(
        f"Dépendance(s) manquante(s) : `{', '.join(manquants)}`. "
        "Installez-les (`pip install xgboost lightgbm`) pour activer tous les modèles du benchmark."
    )

DEFAULT_FILES = {
    "Base CAPEX (BDD_KNN_CAPEX.xlsx)": "BDD_KNN_CAPEX.xlsx",
    "Base LCOE (BDD_KNN_LCOE.xlsx)": "BDD_KNN_LCOE.xlsx",
    "Base TRI (BDD_KNN_TRI.xlsx)": "BDD_KNN_TRI.xlsx",
}


def charger_feuille_excel(source) -> tuple[pd.DataFrame, str]:
    """Charge 'Feuil1' par défaut si présente, sinon la première feuille disponible."""
    xls = pd.ExcelFile(source)
    feuille_cible = (
        DEFAULT_SHEET_NAME if DEFAULT_SHEET_NAME in xls.sheet_names else xls.sheet_names[0]
    )
    if len(xls.sheet_names) > 1:
        idx_def = xls.sheet_names.index(feuille_cible)
        feuille_choisie = st.selectbox(
            "Feuille Excel :", xls.sheet_names, index=idx_def
        )
    else:
        feuille_choisie = feuille_cible
    return pd.read_excel(source, sheet_name=feuille_choisie), feuille_choisie


def nettoyer_base_entrainement(dataframe: pd.DataFrame) -> tuple[pd.DataFrame, str | None]:
    """Supprime la dernière colonne si c'est un doublon de 'Subv. Max solaire' (ou doublon final)."""
    if dataframe is None or dataframe.shape[1] <= 5:
        return dataframe, None

    df_clean = dataframe.copy()
    derniere_col = str(df_clean.columns[-1])
    derniere_norm = derniere_col.strip().lower()

    a_doublon_subv = "subv. max solaire" in derniere_norm or "subv max solaire" in derniere_norm
    a_doublon_nom = derniere_col in [str(c) for c in df_clean.columns[:-1]]
    a_doublon_contenu = any(
        df_clean.iloc[:, -1].equals(df_clean.iloc[:, idx])
        for idx in range(df_clean.shape[1] - 1)
    )

    if a_doublon_subv or a_doublon_nom or a_doublon_contenu:
        df_clean = df_clean.iloc[:, :-1]
        return df_clean, derniere_col

    return df_clean, None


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
            techno.append("Réseau MT")
            puissance_kva.append("100 kVA")
        elif pop >= 1200:
            techno.append("Centrale Solaire")
            puissance_kva.append("63 kVA")
        else:
            techno.append("SHS")
            puissance_kva.append("25 kVA")

    facteur_map = {"CAPEX": 1.0, "LCOE": 1.15, "TRI": 0.92}
    facteur_cout = facteur_map.get(mode_demo, 1.0)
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
            "Village": [f"LOC_{i+1:03d}" for i in range(n)],
            "Pop": population,
            "Ménage": menage,
            "Distance MT (km)": distance,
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
            "Village": [
                "Ndindy", "Keur Moussa", "Thiès Peulh", "Mbodiène", "Guinguinéo Sud",
                "Kaffrine Nord", "Podor Est", "Bignona Ouest", "Tambacounda Centre", "Linguère Nord",
                "Mbour Sud", "Fatick Est", "Sédhiou Nord", "Kédougou Est", "Matam Sud",
            ],
            "Pop": [420, 1350, 2850, 640, 890, 1720, 510, 1120, 3400, 760, 2150, 980, 1490, 580, 1920],
            "Ménage": [48, 152, 315, 72, 98, 195, 58, 128, 380, 85, 240, 110, 168, 65, 215],
            "Distance MT (km)": [14.5, 3.2, 1.1, 9.8, 16.4, 6.5, 22.0, 11.3, 0.8, 19.5, 2.4, 8.7, 13.1, 24.6, 5.4],
        }
    )


def _preparer_X(df_in: pd.DataFrame) -> pd.DataFrame:
    """Extrait les colonnes d'entrée (colonnes Excel 2, 3 et 4 -> indices [1, 2, 3])."""
    X_raw = df_in.iloc[:, INPUT_COL_INDICES].copy()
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


def construire_modeles_clf(
    X_ref: pd.DataFrame,
    n_est: int,
    m_depth: int,
    c_svc: float,
    k_neighbors: int = 5,
    n_classes: int = 2,
):
    prep = _construire_preprocessor(X_ref)
    modeles = {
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
        "Régression Logistique": Pipeline(
            [
                ("prep", prep),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
        "KNN": Pipeline(
            [
                ("prep", prep),
                ("clf", KNeighborsClassifier(n_neighbors=k_neighbors)),
            ]
        ),
        "Arbre de Décision": Pipeline(
            [
                ("prep", prep),
                (
                    "clf",
                    DecisionTreeClassifier(
                        max_depth=m_depth,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
    }

    if HAS_XGB:
        objective_xgb = "binary:logistic" if n_classes <= 2 else "multi:softprob"
        eval_metric_xgb = "logloss" if n_classes <= 2 else "mlogloss"
        xgb_kwargs = {
            "n_estimators": n_est,
            "max_depth": m_depth,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "objective": objective_xgb,
            "eval_metric": eval_metric_xgb,
            "random_state": 42,
            "n_jobs": -1,
        }
        if n_classes > 2:
            xgb_kwargs["num_class"] = n_classes

        modeles["XGBoost"] = Pipeline(
            [
                ("prep", prep),
                ("clf", XGBClassifier(**xgb_kwargs)),
            ]
        )

    if HAS_LGBM:
        modeles["LightGBM"] = Pipeline(
            [
                ("prep", prep),
                (
                    "clf",
                    LGBMClassifier(
                        n_estimators=n_est,
                        max_depth=m_depth,
                        learning_rate=0.05,
                        class_weight="balanced",
                        random_state=42,
                        verbose=-1,
                        n_jobs=-1,
                    ),
                ),
            ]
        )

    return modeles


def construire_modeles_reg(
    X_ref: pd.DataFrame,
    n_est: int,
    m_depth: int,
    c_svr: float,
    k_neighbors: int = 5,
):
    prep = _construire_preprocessor(X_ref)
    modeles = {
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
        "Modèle Linéaire": Pipeline(
            [
                ("prep", prep),
                ("reg", LinearRegression()),
            ]
        ),
        "KNN": Pipeline(
            [
                ("prep", prep),
                ("reg", KNeighborsRegressor(n_neighbors=k_neighbors)),
            ]
        ),
        "Arbre de Décision": Pipeline(
            [
                ("prep", prep),
                (
                    "reg",
                    DecisionTreeRegressor(max_depth=m_depth, random_state=42),
                ),
            ]
        ),
    }

    if HAS_XGB:
        modeles["XGBoost"] = Pipeline(
            [
                ("prep", prep),
                (
                    "reg",
                    XGBRegressor(
                        n_estimators=n_est,
                        max_depth=m_depth,
                        learning_rate=0.05,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        )

    if HAS_LGBM:
        modeles["LightGBM"] = Pipeline(
            [
                ("prep", prep),
                (
                    "reg",
                    LGBMRegressor(
                        n_estimators=n_est,
                        max_depth=m_depth,
                        learning_rate=0.05,
                        random_state=42,
                        verbose=-1,
                        n_jobs=-1,
                    ),
                ),
            ]
        )

    return modeles


# --- BARRE LATÉRALE : CHARGEMENT DE LA BASE D'ENTRAÎNEMENT & HYPERPARAMÈTRES ---
if "auth_ajout_donnees" not in st.session_state:
    st.session_state["auth_ajout_donnees"] = False

with st.sidebar:
    st.header("📁 1. Base d'entraînement (Modèles)")
    mode_source = st.radio(
        "Source de la base d'entraînement :",
        [
            "Sélectionner la base",
            "Importer une base Excel (.xlsx)",
            "Jeu de données d'exemple intégré (Démo)",
        ],
    )

    df = None
    nom_base = ""
    feuille_active = ""
    col_supprimee = None

    if mode_source == "Sélectionner la base":
        choix_base = st.selectbox("Sélectionner la base :", list(DEFAULT_FILES.keys()))
        chemin_fichier = DEFAULT_FILES[choix_base]
        if "CAPEX" in choix_base:
            nom_base = "CAPEX"
        elif "LCOE" in choix_base:
            nom_base = "LCOE"
        else:
            nom_base = "TRI"

        if os.path.exists(chemin_fichier):
            df_raw, feuille_active = charger_feuille_excel(chemin_fichier)
            df, col_supprimee = nettoyer_base_entrainement(df_raw)
        else:
            st.warning(
                f"Le fichier `{chemin_fichier}` est introuvable dans le dépôt. "
                "Importez-le (après authentification) ou activez le mode Démo."
            )
    elif mode_source == "Importer une base Excel (.xlsx)":
        if not st.session_state["auth_ajout_donnees"]:
            st.info("🔒 Authentification requise pour ajouter de nouvelles données d'entraînement.")
            login_saisi = st.text_input("Login", key="login_input")
            mdp_saisi = st.text_input("Mot de passe", type="password", key="mdp_input")
            if st.button("🔓 Se connecter", type="primary"):
                if login_saisi == LOGIN_AUTORISE and mdp_saisi == MDP_AUTORISE:
                    st.session_state["auth_ajout_donnees"] = True
                    st.success("Connexion réussie.")
                    st.rerun()
                else:
                    st.error("Login ou mot de passe incorrect.")
        else:
            c_auth1, c_auth2 = st.columns([2, 1])
            c_auth1.success(f"Connecté : **{LOGIN_AUTORISE}**")
            if c_auth2.button("Déconnexion"):
                st.session_state["auth_ajout_donnees"] = False
                st.rerun()

            uploaded_train = st.file_uploader(
                "Choisir le fichier d'entraînement", type=["xlsx", "xls"], key="train_file"
            )
            if uploaded_train is not None:
                df_raw, feuille_active = charger_feuille_excel(uploaded_train)
                df, col_supprimee = nettoyer_base_entrainement(df_raw)
                nom_base = uploaded_train.name
    else:
        type_demo = st.selectbox("Type de base démo :", ["CAPEX", "LCOE", "TRI"])
        df_raw = generer_base_demo(type_demo)
        df, col_supprimee = nettoyer_base_entrainement(df_raw)
        feuille_active = "Synthétique"
        nom_base = f"DEMO_{type_demo}"
        st.caption("Base synthétique chargée pour simulation rapide.")

    st.divider()
    st.header("⚙️ 2. Hyperparamètres ML")
    n_estimators = st.slider(
        "Nombre d'arbres (RF / ExtraTrees / XGB / LGBM)", 50, 500, 200, step=50
    )
    max_depth = st.slider("Profondeur maximale (max_depth)", 2, 20, 6)
    k_neighbors = st.slider("Nombre de voisins (KNN)", 1, 25, 5)
    svc_c = st.number_input("Paramètre C (SVC)", min_value=0.1, max_value=100.0, value=10.0)
    svr_c = st.number_input("Paramètre C (SVR)", min_value=1.0, max_value=500.0, value=100.0)


@st.cache_data(show_spinner="Évaluation des modèles en cours (Validation croisée)...")
def evaluer_modeles_final(
    dataframe: pd.DataFrame,
    n_est: int,
    m_depth: int,
    c_svc: float,
    c_svr: float,
    k_nn: int,
    has_xgb: bool,
    has_lgbm: bool,
):
    """Exécute la validation croisée, calcule F1/Accuracy (CLF) et R2/RMSE/MAE (REG)."""
    X = _preparer_X(dataframe)
    resultats_clf = []
    resultats_reg = []
    meilleurs_clf = {}
    meilleurs_reg = {}
    metriques_clf = {}
    metriques_reg = {}
    avertissements = []

    masque_x_valide = ~X.isna().all(axis=1)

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
        n_classes = int(y_raw.nunique())
        if n_classes < 2:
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
        k_eff = min(k_nn, max(1, len(y) - n_splits))

        modeles_clf = construire_modeles_clf(
            X_sub, n_est, m_depth, c_svc, k_neighbors=k_eff, n_classes=n_classes
        )
        scores_cible = {}
        metrics_par_modele = {}

        for nom, clf in modeles_clf.items():
            try:
                y_pred_cv = cross_val_predict(clf, X_sub, y, cv=cv, method="predict")
                f1_w = float(f1_score(y, y_pred_cv, average="weighted", zero_division=0))
                acc = float(accuracy_score(y, y_pred_cv))
                f1_folds = cross_val_score(
                    clf, X_sub, y, cv=cv, scoring="f1_weighted", error_score="raise"
                )
                std_f1 = float(np.nanstd(f1_folds))
            except Exception as err:
                f1_w, acc, std_f1 = 0.0, 0.0, 0.0
                avertissements.append(f"Modèle `{nom}` sur `{cible}` : {err}")

            scores_cible[nom] = f1_w
            metrics_par_modele[nom] = {"f1_score": f1_w, "accuracy": acc}
            resultats_clf.append(
                {
                    "Variable Cible": cible,
                    "Modèle": nom,
                    "F1-score (pondéré)": round(f1_w, 4),
                    "Accuracy": round(acc, 4),
                    "Écart-type F1 (+/-)": round(std_f1, 4),
                }
            )

        meilleur_nom = max(scores_cible, key=scores_cible.get)
        meilleurs_clf[cible] = meilleur_nom
        metriques_clf[cible] = {
            "modele": meilleur_nom,
            "f1_score": round(metrics_par_modele[meilleur_nom]["f1_score"], 4),
            "accuracy": round(metrics_par_modele[meilleur_nom]["accuracy"], 4),
        }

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
        k_eff = min(k_nn, max(1, len(y) - n_splits_reg))

        modeles_reg = construire_modeles_reg(
            X_sub, n_est, m_depth, c_svr, k_neighbors=k_eff
        )
        scores = {}
        metrics_reg_modele = {}

        for nom, reg in modeles_reg.items():
            try:
                y_pred_cv = cross_val_predict(reg, X_sub, y, cv=kf, method="predict")
                r2_val = float(r2_score(y, y_pred_cv))
                rmse_val = float(root_mean_squared_error(y, y_pred_cv))
                mae_val = float(mean_absolute_error(y, y_pred_cv))
            except Exception as err:
                r2_val, rmse_val, mae_val = -999.0, np.nan, np.nan
                avertissements.append(f"Régression `{nom}` sur `{cible}` : {err}")

            scores[nom] = r2_val
            metrics_reg_modele[nom] = {"r2": r2_val, "rmse": rmse_val, "mae": mae_val}

        meilleur = max(scores, key=scores.get)
        meilleurs_reg[cible] = meilleur
        metriques_reg[cible] = {
            "modele": meilleur,
            "r2": round(metrics_reg_modele[meilleur]["r2"], 4),
            "rmse": round(metrics_reg_modele[meilleur]["rmse"], 4),
            "mae": round(metrics_reg_modele[meilleur]["mae"], 4),
        }

        row_reg = {
            "Variable Cible": cible,
            "Meilleur Modèle": meilleur,
            "R²": round(metrics_reg_modele[meilleur]["r2"], 4),
            "RMSE": round(metrics_reg_modele[meilleur]["rmse"], 4),
            "MAE": round(metrics_reg_modele[meilleur]["mae"], 4),
            "R² RF": round(metrics_reg_modele.get("Random Forest", {}).get("r2", np.nan), 4),
            "R² Linéaire": round(metrics_reg_modele.get("Modèle Linéaire", {}).get("r2", np.nan), 4),
            "R² Ridge": round(metrics_reg_modele.get("Ridge", {}).get("r2", np.nan), 4),
            "R² SVR": round(metrics_reg_modele.get("SVR (RBF)", {}).get("r2", np.nan), 4),
            "R² KNN": round(metrics_reg_modele.get("KNN", {}).get("r2", np.nan), 4),
            "R² Arbre": round(metrics_reg_modele.get("Arbre de Décision", {}).get("r2", np.nan), 4),
        }
        if has_xgb and "XGBoost" in metrics_reg_modele:
            row_reg["R² XGBoost"] = round(metrics_reg_modele["XGBoost"]["r2"], 4)
        if has_lgbm and "LightGBM" in metrics_reg_modele:
            row_reg["R² LightGBM"] = round(metrics_reg_modele["LightGBM"]["r2"], 4)

        resultats_reg.append(row_reg)

    return (
        pd.DataFrame(resultats_clf),
        pd.DataFrame(resultats_reg),
        meilleurs_clf,
        meilleurs_reg,
        metriques_clf,
        metriques_reg,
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
    k_nn: int,
) -> pd.DataFrame:
    """Entraîne les modèles sur df_train et prédit toutes les sorties pour df_villages_in,
    en conservant le nom exact et les valeurs de la colonne 1 de la base d'entraînement."""
    X_train = _preparer_X(df_train)
    noms_features = list(X_train.columns)
    nom_col_1_train = str(df_train.columns[0])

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
            nom_col_1_train: df_villages_in[col_village].values,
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
        k_eff = min(k_nn, max(1, len(X_tr_sub) - 1))

        modeles_clf = construire_modeles_clf(
            X_tr_sub, n_est, m_depth, c_svc, k_neighbors=k_eff, n_classes=len(le.classes_)
        )
        nom_choisi = (
            meilleurs_clf.get(cible, "Random Forest")
            if strategie_modele == "Meilleur modèle par cible (Auto)"
            else "Random Forest"
        )
        if nom_choisi not in modeles_clf:
            nom_choisi = "Random Forest"

        clf = modeles_clf[nom_choisi]
        clf.fit(X_tr_sub, y_enc)
        preds = le.inverse_transform(clf.predict(X_pred_valide).astype(int))
        df_out.loc[masque_valide, f"{cible} [{nom_choisi}]"] = preds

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
        k_eff = min(k_nn, max(1, len(X_tr_sub) - 1))

        modeles_reg = construire_modeles_reg(
            X_tr_sub, n_est, m_depth, c_svr, k_neighbors=k_eff
        )
        nom_choisi = (
            meilleurs_reg.get(cible, "Random Forest")
            if strategie_modele == "Meilleur modèle par cible (Auto)"
            else "Random Forest"
        )
        if nom_choisi not in modeles_reg:
            nom_choisi = "Random Forest"

        reg = modeles_reg[nom_choisi]
        reg.fit(X_tr_sub, y_reg)
        preds_num = reg.predict(X_pred_valide)
        df_out.loc[masque_valide, f"{cible} [{nom_choisi}]"] = np.round(preds_num, 4)

    return df_out


@st.cache_data(show_spinner="Entraînement des modèles pour l'analyse croisée et de sensibilité...")
def preparer_modele_sensibilite(
    dataframe: pd.DataFrame,
    cible_col: str,
    est_classification: bool,
    n_est: int,
    m_depth: int,
    c_svc: float,
    c_svr: float,
    k_nn: int,
    meilleur_nom: str,
):
    """Entraîne le modèle sélectionné sur la variable cible choisie et retourne les données utiles."""
    X_full = _preparer_X(dataframe)
    cols_prep = list(X_full.columns)
    col_pop_p, col_men_p, col_dist_p = cols_prep[0], cols_prep[1], cols_prep[2]

    pop_s = pd.to_numeric(X_full[col_pop_p], errors="coerce")
    men_s = pd.to_numeric(X_full[col_men_p], errors="coerce")
    dist_s = pd.to_numeric(X_full[col_dist_p], errors="coerce")

    valid_ratio = (pop_s > 0) & men_s.notna()
    ratio_men_pop = (
        float((men_s[valid_ratio] / pop_s[valid_ratio]).median())
        if valid_ratio.any()
        else 0.11
    )

    serie_y = dataframe[cible_col]
    if est_classification:
        masque = (
            ~X_full.isna().all(axis=1)
            & serie_y.notna()
            & (serie_y.astype(str).str.strip() != "")
            & (serie_y.astype(str).str.lower() != "nan")
        )
        X_tr = X_full.loc[masque]
        y_raw = serie_y.loc[masque].astype(str).str.strip()
        le = LabelEncoder()
        y_enc = le.fit_transform(y_raw)
        k_eff = min(k_nn, max(1, len(X_tr) - 1))
        modeles_clf = construire_modeles_clf(
            X_tr, n_est, m_depth, c_svc, k_neighbors=k_eff, n_classes=len(le.classes_)
        )
        nom_effectif = meilleur_nom if meilleur_nom in modeles_clf else "Random Forest"
        model = modeles_clf[nom_effectif]
        model.fit(X_tr, y_enc)
    else:
        y_num = pd.to_numeric(
            serie_y.astype(str).str.replace(",", ".", regex=False).str.strip(),
            errors="coerce",
        ).replace([np.inf, -np.inf], np.nan)
        masque = ~X_full.isna().all(axis=1) & y_num.notna()
        X_tr = X_full.loc[masque]
        y_enc = y_num.loc[masque].astype(float)
        le = None
        k_eff = min(k_nn, max(1, len(X_tr) - 1))
        modeles_reg = construire_modeles_reg(
            X_tr, n_est, m_depth, c_svr, k_neighbors=k_eff
        )
        nom_effectif = meilleur_nom if meilleur_nom in modeles_reg else "Random Forest"
        model = modeles_reg[nom_effectif]
        model.fit(X_tr, y_enc)

    return {
        "model": model,
        "nom_effectif": nom_effectif,
        "le": le,
        "X_full": X_full,
        "cols_prep": cols_prep,
        "pop_s": pop_s,
        "men_s": men_s,
        "dist_s": dist_s,
        "y_clean": serie_y.loc[masque],
        "ratio_men_pop": ratio_men_pop,
    }


# --- CORPS PRINCIPAL ---
if df is not None:
    if df.shape[1] < 5:
        st.error("La base d'entraînement sélectionnée doit contenir au moins 5 colonnes.")
        st.stop()

    nom_col_1_train = str(df.columns[0])
    cols_entree = [str(c) for c in df.columns[INPUT_COL_INDICES]]
    msg_supp = f" | Colonne doublon supprimée : `{col_supprimee}`" if col_supprimee else ""
    st.info(
        f"**Base active :** `{nom_base}` ({feuille_active}, {df.shape[0]} lignes, {df.shape[1]} colonnes) | "
        f"**Colonne 1 conservée :** `{nom_col_1_train}` | "
        f"**Entrées (colonnes 2, 3, 4) :** `{cols_entree[0]}`, `{cols_entree[1]}`, `{cols_entree[2]}`{msg_supp}"
    )

    (
        df_clf,
        df_reg,
        meilleurs_clf,
        meilleurs_reg,
        metriques_clf,
        metriques_reg,
        avertissements,
    ) = evaluer_modeles_final(
        df, n_estimators, max_depth, svc_c, svr_c, k_neighbors, HAS_XGB, HAS_LGBM
    )

    if avertissements:
        with st.expander("⚠️ Détails techniques / Avertissements sur certaines colonnes", expanded=False):
            for msg in avertissements:
                st.write(f"- {msg}")

    tab_batch, tab_sim, tab_croise, tab_dist, tab_bench, tab_data = st.tabs(
        [
            "📂 Prédiction par lot (Fichier Villages)",
            "🔮 Simulateur Unitaire",
            "📈 Graphiques Croisés & Sensibilité",
            "📉 Distributions Pop & HTA",
            "📊 Benchmark & Évaluation (CV)",
            "📋 Base d'entraînement",
        ]
    )

    df_resultats_villages = None
    source_villages = ""

    # =========================================================================
    # ONGLET 1 : PRÉDICTION PAR LOT
    # =========================================================================
    with tab_batch:
        st.subheader("📂 Chargement d'une liste de villages à électrifier")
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
                    f"Le fichier doit contenir au moins 4 colonnes : "
                    f"{nom_col_1_train}, {cols_entree[0]}, {cols_entree[1]} et {cols_entree[2]}."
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
                idx_dist = trouver_col(["dist", "reseau", "réseau", "hta", "mt"], 3)

                with st.expander(
                    "🔗 Vérifier / Ajuster la correspondance des 4 colonnes",
                    expanded=False,
                ):
                    m1, m2, m3, m4 = st.columns(4)
                    col_village = m1.selectbox(
                        f"Colonne identifiant (sortie : {nom_col_1_train})", cols_v, index=idx_vil
                    )
                    col_pop = m2.selectbox(
                        f"Colonne Population (→ {cols_entree[0]})", cols_v, index=idx_pop
                    )
                    col_menage = m3.selectbox(
                        f"Colonne Ménage (→ {cols_entree[1]})", cols_v, index=idx_men
                    )
                    col_dist = m4.selectbox(
                        f"Colonne Distance réseau (→ {cols_entree[2]})",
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
                    k_nn=k_neighbors,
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
            nom_vil_sim = c_nom.text_input(nom_col_1_train, value="Village Test")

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
                        valeurs_saisies[col_prep] = st.selectbox(
                            f"{col_label}", options=options if options else ["Inconnu"]
                        )

            strat_sim = st.radio(
                "Stratégie de modèle pour la simulation :",
                ["Meilleur modèle par cible (Auto)", "Random Forest uniquement"],
                horizontal=True,
            )
            submit_sim = st.form_submit_button("🚀 Lancer la prédiction", type="primary")

        if submit_sim:
            df_unitaire = pd.DataFrame(
                [
                    {
                        nom_col_1_train: nom_vil_sim,
                        cols_entree[0]: valeurs_saisies[noms_prep[0]],
                        cols_entree[1]: valeurs_saisies[noms_prep[1]],
                        cols_entree[2]: valeurs_saisies[noms_prep[2]],
                    }
                ]
            )
            res_unit = executer_predictions_lot(
                df_train=df,
                df_villages_in=df_unitaire,
                col_village=nom_col_1_train,
                col_pop=cols_entree[0],
                col_menage=cols_entree[1],
                col_dist=cols_entree[2],
                meilleurs_clf=meilleurs_clf,
                meilleurs_reg=meilleurs_reg,
                strategie_modele=strat_sim,
                n_est=n_estimators,
                m_depth=max_depth,
                c_svc=svc_c,
                c_svr=svr_c,
                k_nn=k_neighbors,
            )

            st.success(f"Résultats de la simulation pour **{nom_vil_sim}** :")
            cols_res = list(res_unit.columns[4:])
            for i in range(0, len(cols_res), 3):
                grid = st.columns(3)
                for j, col_name in enumerate(cols_res[i : i + 3]):
                    val = res_unit.iloc[0][col_name]
                    if isinstance(val, (int, float, np.number)):
                        grid[j].metric(label=col_name, value=f"{val:,.4f}".replace(",", " "))
                    else:
                        grid[j].metric(label=col_name, value=str(val))

            st.dataframe(res_unit, use_container_width=True, hide_index=True)

    # =========================================================================
    # ONGLET 3 : GRAPHIQUES CROISÉS & SENSIBILITÉ
    # =========================================================================
    with tab_croise:
        st.subheader("📈 Analyse croisée & Sensibilité des prédictions")
        cibles_clf_dispo = list(meilleurs_clf.keys())
        cibles_reg_dispo = list(meilleurs_reg.keys())
        toutes_cibles = [f"[CLF] {c}" for c in cibles_clf_dispo] + [
            f"[REG] {c}" for c in cibles_reg_dispo
        ]

        if not toutes_cibles:
            st.warning("Aucune variable cible exploitable pour l'analyse de sensibilité.")
        else:
            c_sel1, c_sel2, c_sel3 = st.columns([2, 1.5, 1.5])
            choix_cible_str = c_sel1.selectbox("Variable cible à analyser :", toutes_cibles)
            est_clf = choix_cible_str.startswith("[CLF]")
            cible_nom = choix_cible_str.split("] ", 1)[1]
            meilleur_nom = (
                meilleurs_clf[cible_nom] if est_clf else meilleurs_reg[cible_nom]
            )

            axe_x = c_sel2.selectbox(
                "Variable à faire varier (Axe X) :",
                ["Distance au réseau", "Population"],
            )
            ajuster_menage = c_sel3.checkbox(
                "Ajuster Ménages proportionnellement à la Population",
                value=True,
            )

            pack = preparer_modele_sensibilite(
                dataframe=df,
                cible_col=cible_nom,
                est_classification=est_clf,
                n_est=n_estimators,
                m_depth=max_depth,
                c_svc=svc_c,
                c_svr=svr_c,
                k_nn=k_neighbors,
                meilleur_nom=meilleur_nom,
            )
            nom_modele_aff = pack["nom_effectif"]

            pop_min, pop_max = float(pack["pop_s"].min()), float(pack["pop_s"].max())
            dist_min, dist_max = float(pack["dist_s"].min()), float(pack["dist_s"].max())
            pop_med = float(pack["pop_s"].median())
            men_med = float(pack["men_s"].median())
            dist_med = float(pack["dist_s"].median())

            col_p1, col_p2, col_p3 = st.columns(3)
            if axe_x == "Distance au réseau":
                pop_fixe = col_p1.slider("Population fixée", pop_min, pop_max, pop_med)
                men_fixe = col_p2.number_input(
                    "Ménages fixés",
                    value=float(round(pop_fixe * pack["ratio_men_pop"]))
                    if ajuster_menage
                    else men_med,
                )
                dist_grid = np.linspace(dist_min, dist_max, 60)
                df_grid = pd.DataFrame(
                    {
                        pack["cols_prep"][0]: pop_fixe,
                        pack["cols_prep"][1]: men_fixe,
                        pack["cols_prep"][2]: dist_grid,
                    }
                )
                x_vals = dist_grid
                x_label = f"{cols_entree[2]} (Distance)"
            else:
                dist_fixe = col_p1.slider("Distance réseau fixée", dist_min, dist_max, dist_med)
                pop_grid = np.linspace(pop_min, pop_max, 60)
                men_grid = (
                    np.maximum(1, pop_grid * pack["ratio_men_pop"])
                    if ajuster_menage
                    else np.full_like(pop_grid, men_med)
                )
                df_grid = pd.DataFrame(
                    {
                        pack["cols_prep"][0]: pop_grid,
                        pack["cols_prep"][1]: men_grid,
                        pack["cols_prep"][2]: dist_fixe,
                    }
                )
                x_vals = pop_grid
                x_label = f"{cols_entree[0]} (Population)"

            preds_grid = pack["model"].predict(df_grid)

            fig, ax = plt.subplots(figsize=(9, 4.5))
            if est_clf:
                labels_classes = pack["le"].inverse_transform(preds_grid.astype(int))
                uniques = list(pack["le"].classes_)
                mapping_idx = {c: i for i, c in enumerate(uniques)}
                y_idx = [mapping_idx[c] for c in labels_classes]
                ax.step(x_vals, y_idx, where="post", linewidth=2.5, color="#1f77b4")
                ax.set_yticks(range(len(uniques)))
                ax.set_yticklabels(uniques)
                ax.set_title(
                    f"Transition de solution — {cible_nom} (Modèle : {nom_modele_aff})"
                )
            else:
                ax.plot(x_vals, preds_grid, linewidth=2.5, color="#2ca02c")
                ax.fill_between(x_vals, preds_grid, alpha=0.12, color="#2ca02c")
                ax.set_ylabel(cible_nom)
                ax.set_title(
                    f"Courbe de sensibilité — {cible_nom} (Modèle : {nom_modele_aff})"
                )

            ax.set_xlabel(x_label)
            ax.grid(True, linestyle="--", alpha=0.5)
            st.pyplot(fig)
            plt.close(fig)

    # =========================================================================
    # ONGLET 4 : DISTRIBUTIONS POPULATION & DISTANCE HTA (PAR TECHNOLOGIE)
    # =========================================================================
    with tab_dist:
        st.subheader("📉 Distribution des populations et des distances au réseau HTA")

        X_dist = _preparer_X(df)
        cols_prep_dist = list(X_dist.columns)

        pop_train = pd.to_numeric(X_dist[cols_prep_dist[0]], errors="coerce")
        dist_train = pd.to_numeric(X_dist[cols_prep_dist[2]], errors="coerce")
        if "Technologie Optimale" in df.columns:
            tech_train = df["Technologie Optimale"].fillna("Non renseigné").astype(str).str.strip()
        elif df.shape[1] > 4:
            tech_train = df.iloc[:, 4].fillna("Non renseigné").astype(str).str.strip()
        else:
            tech_train = pd.Series("Non renseigné", index=df.index)

        source_choices = [f"Base d'entraînement ({nom_base})"]
        has_batch = df_resultats_villages is not None and not df_resultats_villages.empty
        if has_batch:
            source_choices.append("Fichier villages simulé (lot)")

        c_opt1, c_opt2, c_opt3, c_opt4 = st.columns([2, 1.2, 1.2, 1.2])
        source_dist = c_opt1.selectbox("Données à visualiser :", source_choices)
        nb_bins = c_opt2.slider("Nombre de classes (bins)", 10, 80, 30, step=5)
        log_pop = c_opt3.checkbox("Échelle log (Population)", value=False)
        afficher_stats = c_opt4.checkbox("Moyenne / Médiane globale", value=True)

        if source_dist.startswith("Fichier villages") and has_batch:
            pop_vals = pd.to_numeric(df_resultats_villages["Population"], errors="coerce")
            dist_vals = pd.to_numeric(
                df_resultats_villages["Distance au réseau"], errors="coerce"
            )
            cols_tech_batch = [
                c for c in df_resultats_villages.columns if "technologie optimale" in c.lower()
            ]
            if cols_tech_batch:
                tech_vals = (
                    df_resultats_villages[cols_tech_batch[0]]
                    .fillna("Non renseigné")
                    .astype(str)
                    .str.strip()
                )
            elif df_resultats_villages.shape[1] > 4:
                tech_vals = (
                    df_resultats_villages.iloc[:, 4]
                    .fillna("Non renseigné")
                    .astype(str)
                    .str.strip()
                )
            else:
                tech_vals = pd.Series("Non renseigné", index=df_resultats_villages.index)
            titre_pop = f"Population par Technologie Optimale — {source_villages}"
            titre_dist = f"Distance HTA par Technologie Optimale — {source_villages}"
        else:
            pop_vals = pop_train
            dist_vals = dist_train
            tech_vals = tech_train
            titre_pop = f"Population par Technologie Optimale ({cols_entree[0]}) — {nom_base}"
            titre_dist = f"Distance HTA par Technologie Optimale ({cols_entree[2]}) — {nom_base}"

        df_dist = pd.DataFrame(
            {
                "pop": pop_vals,
                "dist": dist_vals,
                "tech": tech_vals,
            }
        )

        classes_dispo = sorted(df_dist["tech"].dropna().unique().tolist())
        classes_filtrees = st.multiselect(
            "Filtrer les technologies affichées :",
            options=classes_dispo,
            default=classes_dispo,
        )
        if classes_filtrees:
            df_dist = df_dist[df_dist["tech"].isin(classes_filtrees)]

        pop_clean = df_dist["pop"].dropna()
        dist_clean = df_dist["dist"].dropna()

        s1, s2, s3, s4 = st.columns(4)
        s1.metric(
            "Pop. médiane",
            f"{pop_clean.median():,.0f}".replace(",", " ") if len(pop_clean) else "N/A",
        )
        s2.metric(
            "Pop. moyenne",
            f"{pop_clean.mean():,.0f}".replace(",", " ") if len(pop_clean) else "N/A",
        )
        s3.metric(
            "Distance HTA médiane",
            f"{dist_clean.median():.2f} km" if len(dist_clean) else "N/A",
        )
        s4.metric(
            "Distance HTA max",
            f"{dist_clean.max():.2f} km" if len(dist_clean) else "N/A",
        )

        palette = plt.get_cmap("tab10").colors
        color_map = {tech: palette[i % len(palette)] for i, tech in enumerate(classes_dispo)}

        col_g1, col_g2 = st.columns(2)

        with col_g1:
            fig_pop, ax_pop = plt.subplots(figsize=(7.5, 4.5))
            df_pop_plot = df_dist.dropna(subset=["pop"]).copy()
            if not df_pop_plot.empty:
                val_pop_plot = (
                    np.log10(np.clip(df_pop_plot["pop"].to_numpy(dtype=float), 1.0, None))
                    if log_pop
                    else df_pop_plot["pop"].to_numpy(dtype=float)
                )
                df_pop_plot["val_plot"] = val_pop_plot
                bins_pop = np.histogram_bin_edges(val_pop_plot, bins=nb_bins)

                for tech in classes_filtrees:
                    sub = df_pop_plot.loc[df_pop_plot["tech"] == tech, "val_plot"]
                    if len(sub) > 0:
                        ax_pop.hist(
                            sub,
                            bins=bins_pop,
                            color=color_map[tech],
                            edgecolor="white",
                            linewidth=0.5,
                            alpha=0.52,
                            label=f"{tech} (n={len(sub)})",
                        )

                if afficher_stats:
                    mean_p = float(df_pop_plot["val_plot"].mean())
                    med_p = float(np.median(df_pop_plot["val_plot"]))
                    ax_pop.axvline(
                        mean_p, color="#111111", linestyle="--", linewidth=1.6, label=f"Moy.: {mean_p:.1f}"
                    )
                    ax_pop.axvline(
                        med_p, color="#444444", linestyle="-.", linewidth=1.6, label=f"Méd.: {med_p:.1f}"
                    )

                ax_pop.set_xlabel("log10(Population)" if log_pop else cols_entree[0])
                ax_pop.set_ylabel("Nombre de localités")
                ax_pop.set_title(titre_pop)
                ax_pop.legend(fontsize=8, loc="best")
                ax_pop.grid(True, linestyle="--", alpha=0.35)
            else:
                ax_pop.text(0.5, 0.5, "Aucune donnée population valide", ha="center", va="center")
            st.pyplot(fig_pop)
            plt.close(fig_pop)

        with col_g2:
            fig_dist, ax_dist = plt.subplots(figsize=(7.5, 4.5))
            df_dist_plot = df_dist.dropna(subset=["dist"]).copy()
            if not df_dist_plot.empty:
                bins_dist = np.histogram_bin_edges(
                    df_dist_plot["dist"].to_numpy(dtype=float), bins=nb_bins
                )

                for tech in classes_filtrees:
                    sub = df_dist_plot.loc[df_dist_plot["tech"] == tech, "dist"]
                    if len(sub) > 0:
                        ax_dist.hist(
                            sub,
                            bins=bins_dist,
                            color=color_map[tech],
                            edgecolor="white",
                            linewidth=0.5,
                            alpha=0.52,
                            label=f"{tech} (n={len(sub)})",
                        )

                if afficher_stats:
                    mean_d = float(df_dist_plot["dist"].mean())
                    med_d = float(df_dist_plot["dist"].median())
                    ax_dist.axvline(
                        mean_d,
                        color="#111111",
                        linestyle="--",
                        linewidth=1.6,
                        label=f"Moy.: {mean_d:.2f} km",
                    )
                    ax_dist.axvline(
                        med_d,
                        color="#444444",
                        linestyle="-.",
                        linewidth=1.6,
                        label=f"Méd.: {med_d:.2f} km",
                    )

                ax_dist.set_xlabel(f"{cols_entree[2]} (km)")
                ax_dist.set_ylabel("Nombre de localités")
                ax_dist.set_title(titre_dist)
                ax_dist.legend(fontsize=8, loc="best")
                ax_dist.grid(True, linestyle="--", alpha=0.35)
            else:
                ax_dist.text(0.5, 0.5, "Aucune donnée distance valide", ha="center", va="center")
            st.pyplot(fig_dist)
            plt.close(fig_dist)

        if not df_dist.empty:
            st.markdown("#### Synthèse par Technologie Optimale")
            resume_tech = (
                df_dist.groupby("tech", dropna=False)
                .agg(
                    Localités=("tech", "count"),
                    Pop_médiane=("pop", "median"),
                    Pop_moyenne=("pop", "mean"),
                    Dist_HTA_médiane_km=("dist", "median"),
                    Dist_HTA_max_km=("dist", "max"),
                )
                .reset_index()
                .rename(columns={"tech": "Technologie Optimale"})
            )
            resume_tech["Pop_médiane"] = resume_tech["Pop_médiane"].round(0)
            resume_tech["Pop_moyenne"] = resume_tech["Pop_moyenne"].round(1)
            resume_tech["Dist_HTA_médiane_km"] = resume_tech["Dist_HTA_médiane_km"].round(2)
            resume_tech["Dist_HTA_max_km"] = resume_tech["Dist_HTA_max_km"].round(2)
            st.dataframe(resume_tech, use_container_width=True, hide_index=True)

    # =========================================================================
    # ONGLET 5 : BENCHMARK & ÉVALUATION (CV)
    # =========================================================================
    with tab_bench:
        st.subheader("📊 Comparatif des performances & Métriques du meilleur modèle (CV)")

        st.markdown("### 🏆 Synthèse des meilleurs modèles retenus")
        col_m1, col_m2 = st.columns(2)
        with col_m1:
            st.markdown("**Classification (F1-score & Accuracy)**")
            if metriques_clf:
                df_best_clf = pd.DataFrame(
                    [
                        {
                            "Variable cible": k,
                            "Meilleur modèle": v["modele"],
                            "F1-score": v["f1_score"],
                            "Accuracy": v["accuracy"],
                        }
                        for k, v in metriques_clf.items()
                    ]
                )
                st.dataframe(df_best_clf, use_container_width=True, hide_index=True)
            else:
                st.info("Aucune cible de classification.")

        with col_m2:
            st.markdown("**Régression (R², RMSE & MAE)**")
            if metriques_reg:
                df_best_reg = pd.DataFrame(
                    [
                        {
                            "Variable cible": k,
                            "Meilleur modèle": v["modele"],
                            "R²": v["r2"],
                            "RMSE": v["rmse"],
                            "MAE": v["mae"],
                        }
                        for k, v in metriques_reg.items()
                    ]
                )
                st.dataframe(df_best_reg, use_container_width=True, hide_index=True)
            else:
                st.info("Aucune cible de régression.")

        st.divider()
        col_b1, col_b2 = st.columns(2)
        with col_b1:
            st.markdown("### Détails Classification (tous modèles)")
            if not df_clf.empty:
                st.dataframe(df_clf, use_container_width=True, hide_index=True)
            else:
                st.info("Aucun résultat de classification disponible.")

        with col_b2:
            st.markdown("### Détails Régression (tous modèles)")
            if not df_reg.empty:
                st.dataframe(df_reg, use_container_width=True, hide_index=True)
            else:
                st.info("Aucun résultat de régression disponible.")

    # =========================================================================
    # ONGLET 6 : BASE D'ENTRAÎNEMENT
    # =========================================================================
    with tab_data:
        st.subheader(f"📋 Aperçu de la base d'entraînement : `{nom_base}` ({feuille_active})")
        st.dataframe(df, use_container_width=True)
        st.caption(f"Dimensions : {df.shape[0]} lignes × {df.shape[1]} colonnes")

else:
    st.info(
        "👈 Veuillez sélectionner une base dans **Sélectionner la base**, vous connecter "
        "(`Madiop` / `Madiop@`) pour importer un fichier, ou activer le **Jeu de données d'exemple intégré (Démo)**."
    )