import numpy as np
from sklearn.model_selection import GroupKFold


def creer_plis(X, y, groups, n_splits=5):
    gkf = GroupKFold(n_splits=n_splits)
    return list(gkf.split(X, y, groups))


def score_baseline(y, plis):
    scores = []
    for idx_train, idx_val in plis:
        classe = int(y[idx_train].mean() > 0.5)
        scores.append((y[idx_val] == classe).mean())
    return scores


def plis_gagnes(scores, scores_baseline):
    return int(sum(s > b for s, b in zip(scores, scores_baseline)))


def resume(nom, scores, scores_baseline):
    return {
        "modele": nom,
        "moyenne": np.mean(scores),
        "ecart_type": np.std(scores),
        "plis_gagnes": plis_gagnes(scores, scores_baseline),
    }