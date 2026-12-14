import pandas as pd
from sklearn.model_selection import GroupKFold

K = 200


def taux_allocation(allocations, y):
    lab = (y > 0).astype(float)
    df = pd.DataFrame({"A": allocations, "lab": lab})
    groupes = df.groupby("A")["lab"]
    n = groupes.size()
    taux = groupes.mean()
    taux_global = df["lab"].mean()
    taux_retreci = (taux*n + taux_global*K) / (n + K)
    return taux_retreci, taux_global


def encodage_test(alloc_train, y_train, alloc_test):
    taux, taux_global = taux_allocation(alloc_train, y_train)
    return pd.Series(alloc_test).map(taux).fillna(taux_global).values


def encodage_train(allocations, y, dates):
    sortie = pd.Series(0.0, index=range(len(allocations)))
    for idx_calcul, idx_encode in GroupKFold(n_splits=5).split(allocations, y, dates):
        sortie.iloc[idx_encode] = encodage_test(
            allocations[idx_calcul], y[idx_calcul], allocations[idx_encode]
        )
    return sortie.values