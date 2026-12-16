import numpy as np
import pandas as pd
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

FILES = {
    "CAPEX": "Base entrainement selon CAPEX.xlsx",
    "LCOE": "Base entrainement selon LCOE.xlsx",
}

for nom_base, chemin in FILES.items():
  xls = pd.ExcelFile(chemin)
  df = pd.read_excel(chemin, sheet_name=xls.sheet_names[0])

  # Colonnes 2, 3 et 4 (indices 1, 2, 3) en entrée
  X = df.iloc[:, [1, 2, 3]]

  print(f"\n==================== BASE : {nom_base} ====================")

  # 1) Classification : Col 5 ('Technologie Optimale') et Col 13 ('Puissance (kVA)')
  for idx_col in [4, 12]:
    cible = df.columns[idx_col]
    y = LabelEncoder().fit_transform(df.iloc[:, idx_col].astype(str))
    min_classe = pd.Series(y).value_counts().min()
    n_splits = min(5, int(min_classe)) if min_classe >= 2 else 2
    cv = (
        StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        if min_classe >= 2
        else KFold(n_splits=3, shuffle=True, random_state=42)
    )

    modeles_clf = {
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=6,
            class_weight="balanced",
            random_state=42,
        ),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=200,
            max_depth=6,
            class_weight="balanced",
            random_state=42,
        ),
        "SVC (RBF)": make_pipeline(
            StandardScaler(),
            SVC(
                C=10.0,
                gamma="scale",
                class_weight="balanced",
                random_state=42,
            ),
        ),
    }

    print(f"\n[Classification] {cible}")
    for nom, clf in modeles_clf.items():
      f1 = cross_val_score(clf, X, y, cv=cv, scoring="f1_weighted")
      print(f"  - {nom:15s} : F1_pondéré = {f1.mean():.4f} (+/- {f1.std():.4f})")

  # 2) Régression : colonnes numériques à partir de la colonne 6 (indice 5)
  kf = KFold(n_splits=5, shuffle=True, random_state=42)
  for idx_col in range(5, df.shape[1]):
    if not pd.api.types.is_numeric_dtype(df.iloc[:, idx_col]):
      continue
    cible = df.columns[idx_col]
    y = df.iloc[:, idx_col].astype(float)

    modeles_reg = {
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=6, random_state=42
        ),
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "SVR (RBF)": make_pipeline(
            StandardScaler(), SVR(kernel="rbf", C=100.0, epsilon=0.1)
        ),
    }

    scores = {
        nom: cross_val_score(reg, X, y, cv=kf, scoring="r2").mean()
        for nom, reg in modeles_reg.items()
    }
    meilleur = max(scores, key=scores.get)
    print(
        f"  [Régression] {cible:36s} -> Meilleur: {meilleur:13s} (R² ="
        f" {scores[meilleur]:.4f})"
    )