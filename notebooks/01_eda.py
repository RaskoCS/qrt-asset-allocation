from pathlib import Path
import sys
import pandas as pd

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))

from src.features import construire_features
from src.allocation import encodage_train, encodage_test

DATA = RACINE / "data"

X_train = pd.read_csv(DATA / "X_train.csv", index_col="ROW_ID")
y_train = pd.read_csv(DATA / "y_train.csv", index_col="ROW_ID")
X_test = pd.read_csv(DATA / "X_test.csv", index_col="ROW_ID")

print("X_train :", X_train.shape)
print("y_train :", y_train.shape)
print("X_test  :", X_test.shape)
print("Index identiques :", X_train.index.equals(y_train.index))
print("Baseline (part de rendements positifs) :", round((y_train["target"] > 0).mean(), 4))
print("Dates train / test :", X_train["TS"].nunique(), "/", X_test["TS"].nunique())
print("Dates en commun :", len(set(X_train["TS"]) & set(X_test["TS"])))
print("Valeurs manquantes (top 3) :")
print(X_train.isna().mean().sort_values(ascending=False).head(3).round(3))



F = construire_features(X_train)
print(F.shape)
print(F[["AP_3", "AAP_3", "SP", "ASP"]].head())



A = X_train["ALLOCATION"].values
y = y_train["target"].values
enc = encodage_train(A, y, X_train["TS"].values)
enc_test = encodage_test(A, y, X_test["ALLOCATION"].values)
print("train : min", enc.min().round(3), "max", enc.max().round(3))
print("test  : min", enc_test.min().round(3), "max", enc_test.max().round(3))