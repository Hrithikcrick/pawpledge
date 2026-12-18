"""Care-need forecaster with image features: ablation, calibration, error analysis, final model export.

python src/need_final.py --teacher siglip2_b16 --student pe_t
"""
import argparse
import json
import pickle

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import confusion_matrix

from common import ART, CLASS_DAYS, deploy_features
from image_feats import appeal_models, listing_image_features
from need_lib import PARAMS, base_tab, cv_lgb, ece, folds, load_adoption, metrics, with_desc

ap = argparse.ArgumentParser()
ap.add_argument("--teacher", default="siglip2_b16")
ap.add_argument("--student", default="pe_t")
a = ap.parse_args()

tr, te = load_adoption()
y = tr.AdoptionSpeed.values
fi = folds(tr)
A = appeal_models(a.teacher, a.student)
s_app, s_pca, pca_s = listing_image_features(tr, "train", A, which="S")
t_app, t_pca, _ = listing_image_features(tr, "train", A, n_pca=32, which="T")

X3 = with_desc(tr, base_tab(tr).assign(rescuer_listings=tr.rescuer_listings.values))
Xd = deploy_features(tr, tr.rescuer_listings, s_app, s_pca)
assert list(Xd.columns[:len(X3.columns)]) != [], "deploy features empty"
Xr = X3.assign(appeal_teacher=t_app).join(pd.DataFrame(t_pca, columns=[f"timg_{i}" for i in range(32)], index=X3.index))
X4 = pd.read_parquet(ART / "need_X4.parquet")
Xr_all = X4.join(Xr[["appeal_teacher"] + [f"timg_{i}" for i in range(32)]])

prev = pd.read_csv(ART / "need_exp1.csv", index_col=0)
res = {k: prev.loc[k].to_dict() for k in prev.index}
oof_d, best_d = cv_lgb(Xd, y, fi)
res[f"M5 DEPLOY: M3 + in-browser {a.student} appeal + photo PCA16"] = metrics(oof_d, y)
oof_r, _ = cv_lgb(Xr, y, fi)
res[f"M6 research: M3 + {a.teacher} appeal + photo PCA32"] = metrics(oof_r, y)
oof_ra, _ = cv_lgb(Xr_all, y, fi)
res["M7 research: M6 + TF-IDF + sentiment"] = metrics(oof_ra, y)
abl = pd.DataFrame(res).T
print(abl.round(4).to_string())
abl.to_csv(ART / "need_ablation.csv")
np.save(ART / "oof_need_deploy.npy", oof_d)

# ---- calibration & error analysis of the deployed model ----
p_long = oof_d[:, 3] + oof_d[:, 4]
e, rel = ece(p_long, (y >= 3).astype(float))
print("ECE p_long", round(e, 4)); print(rel.round(3).to_string())
true_days = np.minimum(CLASS_DAYS[y], 90)
base_mae = np.abs(true_days - true_days.mean()).mean()
print("baseline days MAE", round(base_mae, 2))
cm = confusion_matrix(y, oof_d.argmax(1))
print("confusion (rows=true):\n", cm)
seg = []
rs = pd.cut(tr.rescuer_listings, [0, 1, 10, 1e9], labels=["1 listing", "2-10", "11+"])
for name, mask in [("dogs", tr.Type == 1), ("cats", tr.Type == 2), ("no photo", tr.PhotoAmt == 0),
                   ("rescuer 1 listing", rs == "1 listing"), ("rescuer 2-10", rs == "2-10"), ("rescuer 11+", rs == "11+")]:
    mm = mask.values
    if mm.sum() > 100 and len(set(y[mm])) == 5:
        d = metrics(oof_d[mm], y[mm]); d.update(n=int(mm.sum())); seg.append(pd.Series(d, name=name))
seg = pd.DataFrame(seg)
print(seg.round(3).to_string())
seg.to_csv(ART / "need_segments.csv")

# sensitivity of the class-4 day assumption on goals
sens = {}
for d4 in [100, 120, 180]:
    cd = CLASS_DAYS.copy(); cd[4] = d4
    sens[d4] = float(np.minimum(oof_d @ cd, 90).mean())
print("mean funded days by class-4 assumption", sens)

# appeal vs adoption outcome (cross-dataset check of the photo model)
has = tr.PhotoAmt.values > 0
rho = stats.spearmanr(s_app[has], y[has])
print("spearman(student appeal, AdoptionSpeed)", rho)

# evidence for form tips
words = tr.Description.fillna("").str.split().str.len().fillna(0)
tips = dict(
    long_rate_short_story=float((y[words < 40] >= 3).mean()), long_rate_long_story=float((y[words >= 40] >= 3).mean()),
    long_rate_lt3_photos=float((y[tr.PhotoAmt < 3] >= 3).mean()), long_rate_ge3_photos=float((y[tr.PhotoAmt >= 3] >= 3).mean()),
)
print("tip evidence", tips)

# ---- final deploy model on all data ----
rounds = int(np.mean(best_d) * 1.1)
final = lgb.train(PARAMS, lgb.Dataset(Xd, y), rounds)
imp = pd.Series(final.feature_importance("gain"), index=Xd.columns).sort_values(ascending=False)
print("rounds", rounds); print((imp / imp.sum()).head(15).round(3).to_string())
final.save_model(str(ART / "need_deploy.txt"))
Xd.to_parquet(ART / "deploy_X.parquet")
pickle.dump(dict(pca=pca_s, s_head=A["s_head"], y_mean=A["y_mean"], columns=list(Xd.columns)), open(ART / "deploy_aux.pkl", "wb"))

m = metrics(oof_d, y)
summary = dict(need=dict(qwk=m["qwk"], auc_long=m["auc_long"], auc_100=m["auc_100"], logloss=m["logloss"],
                         mae_days=m["mae_days"], baseline_mae_days=float(base_mae), ece_long=float(e), n_train=int(len(y)),
                         rounds=rounds, spearman_appeal_speed=float(rho.correlation), spearman_p=float(rho.pvalue),
                         class4_sensitivity=sens, tips=tips,
                         importance=[[k, float(v)] for k, v in (imp / imp.sum()).head(12).items()]),
               reliability=rel.to_dict(orient="list"), confusion=cm.tolist())
json.dump(summary, open(ART / "need_summary.json", "w"), indent=1)
