"""Photo appeal (Pawpularity) models on frozen image embeddings: teacher, student, distillation."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression, Ridge, RidgeCV
from sklearn.metrics import mean_squared_error, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVR

from common import ART, PAWP, PAWP_FLAGS

SEED = 42
ALPHAS = np.logspace(-1, 3, 13)


def load_core():
    core = pd.read_csv(ART / "img_core.csv")
    pawp = pd.read_csv(PAWP / "train.csv")
    m = (core.source == "pawp").values
    assert (core.key[m].values == pawp.Id.values).all()
    return core, pawp, m


def emb(name):
    return np.load(ART / "emb" / f"core_{name}.npy").astype(np.float32)


def pawp_folds(y, n=5):
    bins = pd.qcut(y, 10, labels=False, duplicates="drop")
    return list(StratifiedKFold(n, shuffle=True, random_state=SEED).split(np.zeros(len(y)), bins))


def rmse(a, b):
    return float(np.sqrt(mean_squared_error(a, b)))


def fit_ridge(X, y, w=None):
    r = RidgeCV(alphas=ALPHAS)
    r.fit(X, y, sample_weight=w)
    return r


def fit_svr(X, y):
    return SVR(C=2.0, epsilon=0.05, gamma="scale", cache_size=500).fit(X, y / 100.0)


def svr_predict(m, X):
    return m.predict(X) * 100.0


def cv_head(X, y, fi, kind="ridge"):
    oof = np.zeros(len(y))
    for a, b in fi:
        if kind == "ridge":
            oof[b] = fit_ridge(X[a], y[a]).predict(X[b])
        else:
            oof[b] = svr_predict(fit_svr(X[a], y[a]), X[b])
    return np.clip(oof, 1, 100)


def pairwise_acc(pred, y, min_gap=10, n=200000, seed=SEED):
    """Share of photo pairs (true gap >= min_gap) that the model orders correctly."""
    rng = np.random.RandomState(seed)
    i, j = rng.randint(0, len(y), n), rng.randint(0, len(y), n)
    k = np.abs(y[i] - y[j]) >= min_gap
    i, j = i[k], j[k]
    return float(np.mean(np.sign(pred[i] - pred[j]) == np.sign(y[i] - y[j])))


def flag_effects(pawp):
    """Mean Pawpularity difference (flag=1 minus flag=0) with Welch t-test p-values."""
    rows = []
    for f in PAWP_FLAGS:
        a, b = pawp.Pawpularity[pawp[f] == 1], pawp.Pawpularity[pawp[f] == 0]
        t = stats.ttest_ind(a, b, equal_var=False)
        rows.append(dict(flag=f, prevalence=float(pawp[f].mean()), effect=float(a.mean() - b.mean()),
                         p_value=float(t.pvalue)))
    return pd.DataFrame(rows)


def cv_flags(X, pawp, fi):
    out = {}
    for f in PAWP_FLAGS:
        y = pawp[f].values
        if y.mean() < 0.01 or y.mean() > 0.99:
            continue
        oof = np.zeros(len(y))
        for a, b in fi:
            m = LogisticRegression(C=1.0, max_iter=2000).fit(X[a], y[a])
            oof[b] = m.predict_proba(X[b])[:, 1]
        out[f] = float(roc_auc_score(y, oof))
    return out
