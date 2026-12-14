import pandas as pd

RET = [f"RET_{i}" for i in range(1, 21)]
SV = [f"SIGNED_VOLUME_{i}" for i in range(1, 21)]


def construire_features(X):
    F = X[RET + SV + ["MEDIAN_DAILY_TURNOVER"]].copy()
    for k in [3, 5, 10, 15, 20]:
        F[f"AP_{k}"] = X[RET[:k]].mean(axis=1)
        F[f"AAP_{k}"] = F[f"AP_{k}"].groupby(X["TS"]).transform("mean")
    F["SP"] = X[RET].std(axis=1)
    F["ASP"] = F["SP"].groupby(X["TS"]).transform("mean")
    return F