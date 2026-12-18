"""Care-need forecaster: data loading, CV, metrics. Used by experiments and the notebook."""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from common import ADOPT, CLASS_DAYS, TAB_COLS, desc_stats

SEED = 42


def load_adoption():
    tr = pd.read_csv(ADOPT / "train" / "train.csv")
    te = pd.read_csv(ADOPT / "test" / "test.csv")
    allr = pd.concat([tr.RescuerID, te.RescuerID])
    cnt = allr.value_counts()
    tr["rescuer_listings"] = tr.RescuerID.map(cnt).astype(float)
    te["rescuer_listings"] = te.RescuerID.map(cnt).astype(float)
    return tr, te


def sentiment(df, split):
    out = []
    for pid in df.PetID:
        f = ADOPT / f"{split}_sentiment" / f"{pid}.json"
        if f.exists():
            d = json.load(open(f, encoding="utf-8"))
            ds = d.get("documentSentiment", {})
            sents = d.get("sentences", [])
            out.append((ds.get("score", 0.0), ds.get("magnitude", 0.0), len(sents), 1.0))
        else:
            out.append((0.0, 0.0, 0.0, 0.0))
    return pd.DataFrame(out, columns=["sent_score", "sent_mag", "sent_n", "sent_has"], index=df.index)


def folds(df, n=5):
    sgk = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=SEED)
    return list(sgk.split(df, df.AdoptionSpeed, df.RescuerID))


PARAMS = dict(objective="multiclass", num_class=5, learning_rate=0.03, num_leaves=24, min_data_in_leaf=40,
              feature_fraction=0.6, bagging_fraction=0.8, bagging_freq=1, lambda_l2=2.0, verbose=-1, seed=SEED,
              num_threads=8)


def cv_lgb(X, y, fold_idx, params=PARAMS, max_rounds=3000):
    """OOF class probabilities. Early stopping uses an inner 10% split of the training part only."""
    oof = np.zeros((len(X), 5))
    best = []
    rng = np.random.RandomState(SEED)
    for tr_i, va_i in fold_idx:
        tr_i = rng.permutation(tr_i)
        cut = int(len(tr_i) * 0.9)
        fit_i, es_i = tr_i[:cut], tr_i[cut:]
        dtr = lgb.Dataset(X.iloc[fit_i], y[fit_i])
        des = lgb.Dataset(X.iloc[es_i], y[es_i])
        m = lgb.train(params, dtr, max_rounds, valid_sets=[des],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        best.append(m.best_iteration)
        oof[va_i] = m.predict(X.iloc[va_i], num_iteration=m.best_iteration)
    return oof, best


def dist_thresholds(y_train):
    """Cut points on expected class value that reproduce the training class distribution."""
    return np.cumsum(np.bincount(y_train, minlength=5) / len(y_train))[:-1]


def to_class(probs, y_ref):
    ev = probs @ np.arange(5)
    q = np.quantile(ev, dist_thresholds(y_ref))
    return np.digitize(ev, q)


def metrics(probs, y):
    p = np.clip(probs, 1e-7, 1)
    p = p / p.sum(1, keepdims=True)
    qwk_argmax = cohen_kappa_score(y, p.argmax(1), weights="quadratic")
    qwk_dist = cohen_kappa_score(y, to_class(p, y), weights="quadratic")
    long_true = (y >= 3).astype(int)
    exp_days = np.minimum(p @ CLASS_DAYS, 90)
    true_days = np.minimum(CLASS_DAYS[y], 90)
    return dict(logloss=log_loss(y, p, labels=range(5)), qwk=qwk_dist, qwk_argmax=qwk_argmax,
                auc_long=roc_auc_score(long_true, p[:, 3] + p[:, 4]),
                auc_100=roc_auc_score((y == 4).astype(int), p[:, 4]),
                mae_days=np.abs(exp_days - true_days).mean())


def ece(prob, outcome, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(prob, edges) - 1, 0, bins - 1)
    e = 0.0
    rows = []
    for b in range(bins):
        m = idx == b
        if m.sum() == 0:
            continue
        e += m.mean() * abs(prob[m].mean() - outcome[m].mean())
        rows.append((edges[b], edges[b + 1], int(m.sum()), prob[m].mean(), outcome[m].mean()))
    return e, pd.DataFrame(rows, columns=["lo", "hi", "n", "pred", "obs"])


def base_tab(df):
    X = df[TAB_COLS].astype(float).copy()
    X["is_mixed"] = ((df.Breed1 == 307) | ((df.Breed2 > 0) & (df.Breed2 != df.Breed1))).astype(float)
    X["n_colors"] = (df[["Color1", "Color2", "Color3"]] > 0).sum(1).astype(float)
    X["fee_per_pet"] = df.Fee / df.Quantity.clip(lower=1)
    X["has_name"] = df.Name.fillna("").astype(str).str.strip().str.len().gt(1).astype(float)
    return X


def with_desc(df, X):
    return pd.concat([X, desc_stats(df.Description).set_index(X.index)], axis=1)
