"""Shared paths and the deployable feature definition.

The deployable features are exactly the ones the browser app can compute from what a
shelter types into the campaign form plus the cover photo. `web/js/forecaster.js`
re-implements `deploy_features` line for line; keep the two in sync.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _find_raw():
    """Competition data root: Kaggle's mount (its exact path has varied) or data/raw locally."""
    k = Path("/kaggle/input")
    if k.exists():
        for pat in ("petfinder-ai-fur-good", "*", "*/*"):
            for d in sorted(k.glob(pat)):
                if (d / "petfinder-adoption-prediction").is_dir():
                    return d
    return ROOT / "data" / "raw"


RAW = _find_raw()   # same code runs locally and on Kaggle
ART = ROOT / "artifacts"
ADOPT = RAW / "petfinder-adoption-prediction"
PAWP = RAW / "petfinder-pawpularity-score"

# AdoptionSpeed classes -> representative days in care (class 4 = "not adopted after 100 days";
# we budget it at 120 days and test the sensitivity of that choice in the notebook).
CLASS_DAYS = np.array([0.5, 4.0, 19.0, 60.0, 120.0])
CLASS_LABELS = ["Same day", "1-7 days", "8-30 days", "31-90 days", "100+ days"]

PAWP_FLAGS = ["Subject Focus", "Eyes", "Face", "Near", "Action", "Accessory",
              "Group", "Collage", "Human", "Occlusion", "Info", "Blur"]

TAB_COLS = ["Type", "Age", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3",
            "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health",
            "Quantity", "Fee", "State", "VideoAmt", "PhotoAmt"]

N_IMG_PCA = 16


def desc_stats(desc: pd.Series) -> pd.DataFrame:
    d = desc.fillna("").astype(str)
    chars = d.str.len()
    words = d.str.split().str.len().fillna(0)
    nonascii = d.apply(lambda s: sum(ord(c) > 127 for c in s) / max(len(s), 1))
    return pd.DataFrame({"desc_chars": chars, "desc_words": words, "desc_nonascii": nonascii})


def deploy_features(df: pd.DataFrame, rescuer_listings: pd.Series, appeal: np.ndarray,
                    img_pca: np.ndarray) -> pd.DataFrame:
    """Features the in-browser forecaster uses. All numeric, no missing values."""
    X = df[TAB_COLS].astype(float).copy()
    X["is_mixed"] = ((df["Breed1"] == 307) | ((df["Breed2"] > 0) & (df["Breed2"] != df["Breed1"]))).astype(float)
    X["n_colors"] = (df[["Color1", "Color2", "Color3"]] > 0).sum(axis=1).astype(float)
    X["fee_per_pet"] = df["Fee"] / df["Quantity"].clip(lower=1)
    X = pd.concat([X, desc_stats(df["Description"]).set_index(X.index)], axis=1)
    X["has_name"] = df["Name"].fillna("").astype(str).str.strip().str.len().gt(1).astype(float)
    X["rescuer_listings"] = np.asarray(rescuer_listings, dtype=float)
    X["appeal"] = np.asarray(appeal, dtype=float)
    for k in range(img_pca.shape[1]):
        X[f"img_pca_{k}"] = img_pca[:, k]
    return X
