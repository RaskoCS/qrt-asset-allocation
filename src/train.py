from pathlib import Path
import sys

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupKFold

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))

from src.features import construire_features
from src.allocation import encodage_train, encodage_test

DATA = RACINE / "data"
PARAMS = {
    "objective": "binary",
    "learning_rate": 0.01,
    "max_depth": 3,
    "seed": 42,
    "verbosity": -1,
}
N_ARBRES = 500


def entrainer(F, lab):
    return lgb.train(PARAMS, lgb.Dataset(F, label=lab), num_boost_round=N_ARBRES)


def validation_croisee(F, y, allocations, dates):
    lab = (y > 0).astype(int)
    scores, scores_base = [], []
    for idx_t, idx_v in GroupKFold(n_splits=5).split(F, lab, dates):
        F_t = F.iloc[idx_t].copy()
        F_v = F.iloc[idx_v].copy()
        F_t["ALLOC_TAUX"] = encodage_train(allocations[idx_t], y[idx_t], dates[idx_t])
        F_v["ALLOC_TAUX"] = encodage_test(allocations[idx_t], y[idx_t], allocations[idx_v])
        modele = entrainer(F_t, lab[idx_t])
        proba = modele.predict(F_v)
        scores.append((lab[idx_v] == (proba > 0.5)).mean())
        scores_base.append((lab[idx_v] == int(lab[idx_t].mean() > 0.5)).mean())
        print(f"pli {len(scores)} : {scores[-1]:.4f}  (baseline {scores_base[-1]:.4f})")
    print(f"CV : {np.mean(scores):.4f} ± {np.std(scores):.4f}  |  baseline : {np.mean(scores_base):.4f}")


def soumission(F, y, allocations, dates, F_test, alloc_test, index_test):
    lab = (y > 0).astype(int)
    F = F.copy()
    F_test = F_test.copy()
    F["ALLOC_TAUX"] = encodage_train(allocations, y, dates)
    F_test["ALLOC_TAUX"] = encodage_test(allocations, y, alloc_test)
    modele = entrainer(F, lab)
    proba = modele.predict(F_test)
    sortie = pd.DataFrame({"prediction": (proba > 0.5).astype(int)}, index=index_test)
    chemin = RACINE / "submissions" / "classif_allocation.csv"
    sortie.to_csv(chemin)
    print(f"Soumission écrite : {chemin}  |  part de 1 : {sortie['prediction'].mean():.3f}")

if __name__ == "__main__":
    X = pd.read_csv(DATA / "X_train.csv", index_col="ROW_ID")
    y = pd.read_csv(DATA / "y_train.csv", index_col="ROW_ID")["target"].values
    F = construire_features(X)
    validation_croisee(F, y, X["ALLOCATION"].values, X["TS"].values)
    print("Fin de la validation croisée.")
    X_test = pd.read_csv(DATA / "X_test.csv", index_col="ROW_ID")
    F_test = construire_features(X_test)
    soumission(F, y, X["ALLOCATION"].values, X["TS"].values,
               F_test, X_test["ALLOCATION"].values, X_test.index)