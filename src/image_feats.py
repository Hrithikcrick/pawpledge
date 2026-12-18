"""Final appeal heads (trained on all Pawpularity data) and image features for adoption listings."""
import numpy as np
from sklearn.decomposition import PCA

from appeal_lib import emb, fit_ridge, fit_svr, load_core, svr_predict
from common import N_IMG_PCA


def appeal_models(teacher, student, pseudo_w=0.5):
    """Returns dict with final teacher/student heads and per-row appeal predictions for all core images."""
    core, pawp, m = load_core()
    y = pawp.Pawpularity.values.astype(float)
    T, S = emb(teacher), emb(student)
    t_r, t_s = fit_ridge(T[m], y), fit_svr(T[m], y)
    t_all = np.clip(0.5 * t_r.predict(T) + 0.5 * svr_predict(t_s, T), 1, 100)
    unl = ~m
    X = np.vstack([S[m], S[unl]])
    Y = np.concatenate([y, t_all[unl]])
    w = np.concatenate([np.ones(m.sum()), np.full(unl.sum(), pseudo_w)])
    s_head = fit_ridge(X, Y, w)
    s_all = np.clip(s_head.predict(S), 1, 100)
    return dict(core=core, T=T, S=S, t_all=t_all, s_all=s_all, s_head=s_head, y_mean=float(y.mean()))


def listing_image_features(df, split, A, n_pca=N_IMG_PCA, which="S", pca=None):
    """Appeal + PCA of the first photo for each listing. Listings without photos get the
    defaults the browser uses before a photo is added (appeal = Pawpularity mean, PCA = 0)."""
    core = A["core"]
    sel = core.source == f"adopt_{split}"
    idx = dict(zip(core.key[sel], np.where(sel)[0]))
    rows = np.array([idx.get(p, -1) for p in df.PetID])
    has = rows >= 0
    E = A[which]
    app = A["s_all"] if which == "S" else A["t_all"]
    if pca is None:
        pca = PCA(n_pca, random_state=42).fit(E[rows[has]])
    Z = np.zeros((len(df), n_pca), dtype=np.float32)
    Z[has] = pca.transform(E[rows[has]])
    appeal = np.full(len(df), A["y_mean"], dtype=np.float32)
    appeal[has] = app[rows[has]]
    return appeal, Z, pca
