import numpy as np
import lightgbm as lgb
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge


PARAMS_LGBM = dict(
    n_estimators=2000,
    learning_rate=0.02,
    num_leaves=8,
    min_child_samples=500,
    reg_lambda=5,
    subsample=0.7,
    subsample_freq=1,
    colsample_bytree=0.7,
    verbose=-1,
    random_state=4,
)


def cv_logistique(X, y, plis, C):
    scores = []
    for idx_train, idx_val in plis:
        modele = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000))
        modele.fit(X[idx_train], y[idx_train])
        scores.append(modele.score(X[idx_val], y[idx_val]))
    return scores


def cv_ridge(X, r, y, plis, alpha):
    scores = []
    for idx_train, idx_val in plis:
        modele = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        modele.fit(X[idx_train], r[idx_train])
        pred_label = (modele.predict(X[idx_val]) > 0).astype(int)
        scores.append((pred_label == y[idx_val]).mean())
    return scores


def separer_early_stopping(idx_train, groups, part=0.2, seed=4):
    dates_train = np.unique(groups[idx_train])
    rng = np.random.default_rng(seed)
    dates_es = rng.choice(dates_train, size=int(len(dates_train) * part), replace=False)
    masque_es = np.isin(groups[idx_train], dates_es)
    return idx_train[~masque_es], idx_train[masque_es]


def cv_lgbm(X, y, groups, plis, params=PARAMS_LGBM):
    scores, arbres = [], []
    for idx_train, idx_val in plis:
        idx_fit, idx_es = separer_early_stopping(idx_train, groups)
        modele = lgb.LGBMClassifier(**params)
        modele.fit(
            X[idx_fit], y[idx_fit],
            eval_X=X[idx_es], eval_y=y[idx_es],
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
        scores.append(modele.score(X[idx_val], y[idx_val]))
        arbres.append(modele.best_iteration_)
    return scores, arbres