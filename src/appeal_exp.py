"""Photo appeal experiments: baselines, teacher, students, distillation, tips evidence.

python src/appeal_exp.py --teacher siglip2_b16 --students pe_t pe_s
"""
import argparse
import json

import numpy as np
import pandas as pd

from appeal_lib import (cv_flags, cv_head, emb, fit_ridge, fit_svr, flag_effects, load_core, pairwise_acc,
                        pawp_folds, rmse, svr_predict)
from common import ART, PAWP_FLAGS

ap = argparse.ArgumentParser()
ap.add_argument("--teacher", default="siglip2_b16")
ap.add_argument("--students", nargs="+", default=["pe_t"])
ap.add_argument("--pseudo_w", type=float, default=0.5)
a = ap.parse_args()

core, pawp, m = load_core()
y = pawp.Pawpularity.values.astype(float)
fi = pawp_folds(y)
res, oofs = {}, {}

res["baseline: predict mean"] = rmse(y, np.full_like(y, y.mean()))
res["baseline: ridge on 12 hand-labelled flags"] = rmse(y, cv_head(pawp[PAWP_FLAGS].values.astype(float), y, fi))

T = emb(a.teacher)
Tp = T[m]
for kind in ["ridge", "svr"]:
    oofs[f"teacher_{kind}"] = cv_head(Tp, y, fi, kind)
    res[f"teacher {a.teacher} {kind}"] = rmse(y, oofs[f"teacher_{kind}"])
oofs["teacher_blend"] = 0.5 * oofs["teacher_ridge"] + 0.5 * oofs["teacher_svr"]
res[f"teacher {a.teacher} ridge+svr blend"] = rmse(y, oofs["teacher_blend"])

unl = ~m  # adoption photos: unlabeled, used only for distillation
# teacher pseudo-labels per fold, from a teacher that never saw that fold (computed once, reused per student)
soft_by_fold = []
for tr_i, va_i in fi:
    tr_r = fit_ridge(Tp[tr_i], y[tr_i])
    tr_s = fit_svr(Tp[tr_i], y[tr_i])
    soft_by_fold.append(0.5 * tr_r.predict(T[unl]) + 0.5 * svr_predict(tr_s, T[unl]))
for s in a.students:
    Sx = emb(s)
    Sp, Su = Sx[m], Sx[unl]
    oofs[f"{s}_direct"] = cv_head(Sp, y, fi, "ridge")
    res[f"student {s} ridge (direct)"] = rmse(y, oofs[f"{s}_direct"])
    # distillation: teacher (trained on train folds only) labels the unlabeled adoption photos
    oof = np.zeros(len(y))
    for k, (tr_i, va_i) in enumerate(fi):
        soft = soft_by_fold[k]
        X = np.vstack([Sp[tr_i], Su])
        Y = np.concatenate([y[tr_i], soft])
        w = np.concatenate([np.ones(len(tr_i)), np.full(len(soft), a.pseudo_w)])
        oof[va_i] = fit_ridge(X, Y, w).predict(Sp[va_i])
    oofs[f"{s}_distilled"] = np.clip(oof, 1, 100)
    res[f"student {s} ridge + distillation (+{unl.sum()} teacher-labelled photos)"] = rmse(y, oofs[f"{s}_distilled"])

table = pd.Series(res, name="rmse").to_frame()
print(table.round(3).to_string())
pair = {k: pairwise_acc(v, y) for k, v in oofs.items()}
print("pairwise acc (gap>=10):", {k: round(v, 3) for k, v in pair.items()})
fe = flag_effects(pawp)
print(fe.round(4).to_string())
fl = {"teacher": cv_flags(Tp, pawp, fi)}
for s in a.students:
    fl[s] = cv_flags(emb(s)[m], pawp, fi)
print("flag AUCs:", json.dumps(fl, indent=1))

table.to_csv(ART / "appeal_exp.csv")
fe.to_csv(ART / "appeal_flag_effects.csv", index=False)
np.savez(ART / "appeal_oofs.npz", y=y, **oofs)
json.dump({"pairwise": pair, "flag_auc": fl}, open(ART / "appeal_extra.json", "w"), indent=1)
