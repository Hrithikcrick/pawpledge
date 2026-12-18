"""Stage 1 ablation for the care-need forecaster (no image features yet)."""
import time

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

from common import ART
from need_lib import base_tab, cv_lgb, folds, load_adoption, metrics, sentiment, with_desc

tr, te = load_adoption()
y = tr.AdoptionSpeed.values
fi = folds(tr)
res = {}

prior = np.bincount(y, minlength=5) / len(y)
res["B0 class prior"] = metrics(np.tile(prior, (len(y), 1)), y)

# B1: multinomial logistic regression on one-hot categoricals + scaled numerics
cat = ["Type", "Breed1", "Gender", "Color1", "MaturitySize", "FurLength", "Vaccinated", "Dewormed",
       "Sterilized", "Health", "State"]
num = ["Age", "Quantity", "Fee", "PhotoAmt", "VideoAmt"]
oof = np.zeros((len(y), 5))
for a, b in fi:
    pipe = make_pipeline(ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore", min_frequency=10), cat),
                                            ("n", StandardScaler(), num)]),
                         LogisticRegression(max_iter=2000, C=0.5))
    pipe.fit(tr.iloc[a], y[a])
    oof[b] = pipe.predict_proba(tr.iloc[b])
res["B1 logistic regression (tabular)"] = metrics(oof, y)

X = base_tab(tr)
t = time.time(); o, _ = cv_lgb(X, y, fi); res["M1 LightGBM tabular"] = metrics(o, y)
X2 = X.assign(rescuer_listings=tr.rescuer_listings.values)
o, _ = cv_lgb(X2, y, fi); res["M2 + rescuer listing count"] = metrics(o, y)
X3 = with_desc(tr, X2)
o3, b3 = cv_lgb(X3, y, fi); res["M3 + description stats"] = metrics(o3, y)
np.save(ART / "oof_need_m3.npy", o3)

# research-only text features: TF-IDF SVD + Google NL sentiment (paid API in production)
txt = tr.Description.fillna("").astype(str)
svd_oof = np.zeros((len(y), 32))
for a, b in fi:   # fit text transforms inside each fold
    tf = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=60000, sublinear_tf=True)
    s = TruncatedSVD(32, random_state=42)
    s.fit(tf.fit_transform(txt.iloc[a]))
    svd_oof[b] = s.transform(tf.transform(txt.iloc[b]))
X4 = pd.concat([X3, pd.DataFrame(svd_oof, columns=[f"tfidf_{i}" for i in range(32)], index=X3.index),
                sentiment(tr, "train")], axis=1)
o4, _ = cv_lgb(X4, y, fi); res["M4 + TF-IDF SVD + sentiment (research)"] = metrics(o4, y)
np.save(ART / "oof_need_m4.npy", o4)
X4.to_parquet(ART / "need_X4.parquet")

out = pd.DataFrame(res).T
print(out.round(4).to_string())
out.to_csv(ART / "need_exp1.csv")
print("best iters M3", b3)
