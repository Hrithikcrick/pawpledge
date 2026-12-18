"""Build web/data: meta.json (labels, costs, metrics, model config), catalog.json (demo campaigns), photos.

Demo campaigns come from the Adoption Prediction *test* split, which no model was trained on.
"""
import argparse
import json
import pickle
import shutil

import lightgbm as lgb
import numpy as np
import open_clip
import pandas as pd
import torch
from PIL import Image, ImageOps

from appeal_lib import emb, load_core
from common import ADOPT, ART, CLASS_DAYS, CLASS_LABELS, PAWP_FLAGS, ROOT, deploy_features
from need_lib import load_adoption

ap = argparse.ArgumentParser()
ap.add_argument("--student", default="pe_t")
ap.add_argument("--clip_name", default="PE-Core-T-16-384")
ap.add_argument("--n", type=int, default=48)
a = ap.parse_args()
WEB = ROOT / "web"
IMG = WEB / "data" / "img"
SMP = WEB / "data" / "samples"
for d in (IMG, SMP):
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)

tr, te = load_adoption()
aux = pickle.load(open(ART / "deploy_aux.pkl", "rb"))
bst = lgb.Booster(model_file=str(ART / "need_deploy.txt"))
core, pawp, m = load_core()
S = emb(a.student)

# ---------- candidate pets (test split) ----------
words = te.Description.fillna("").str.split().str.len().fillna(0)
nonascii = te.Description.fillna("").apply(lambda s: sum(ord(c) > 127 for c in s) / max(len(s), 1))
name_ok = te.Name.fillna("").str.len().between(2, 18) & ~te.Name.fillna("").str.contains(r"no name|unknown|\d", case=False)
cand = te[(te.PhotoAmt >= 2) & words.between(25, 170) & (nonascii < 0.02) & name_ok & (te.Quantity <= 2)].copy()

# features for candidates: first photo -> student appeal + PCA, as in training
sel = core.source == "adopt_test"
idx = dict(zip(core.key[sel], np.where(sel)[0]))
rows = np.array([idx.get(p, -1) for p in cand.PetID])
cand = cand[rows >= 0]
rows = rows[rows >= 0]
E = S[rows]
app = np.clip(aux["s_head"].predict(E), 1, 100)
Z = aux["pca"].transform(E)
X = deploy_features(cand, cand.rescuer_listings, app, Z)[aux["columns"]]
P = bst.predict(X)
cand["p_long"] = P[:, 3] + P[:, 4]
cand["probs"] = list(np.round(P, 4))
cand["risk"] = pd.cut(cand.p_long, [0, 0.35, 0.6, 1], labels=["Low", "Medium", "High"])

rng = np.random.RandomState(7)
pick = []
for risk, k in [("High", a.n // 2), ("Medium", a.n // 3), ("Low", a.n - a.n // 2 - a.n // 3)]:
    for t in (1, 2):
        pool = cand[(cand.risk == risk) & (cand.Type == t)]
        pick.append(pool.sample(min(len(pool), k // 2), random_state=rng))
cat = pd.concat(pick).sample(frac=1, random_state=rng)
sample_pet = cand[~cand.PetID.isin(cat.PetID) & (cand.PhotoAmt >= 3)].sample(1, random_state=rng).iloc[0]
print("catalog", len(cat), cat.risk.value_counts().to_dict(), "dogs", int((cat.Type == 1).sum()))

# ---------- photo coach on each catalog pet's photos (up to 3) ----------
dev = "cuda" if torch.cuda.is_available() else "cpu"
model, _, pre = open_clip.create_model_and_transforms(a.clip_name, pretrained="meta")
vis = model.visual.eval().to(dev)


def score(path):
    x = pre(Image.open(path).convert("RGB")).unsqueeze(0).to(dev)
    with torch.no_grad():
        e = torch.nn.functional.normalize(vis(x).float(), dim=-1).cpu().numpy()
    return float(np.clip(aux["s_head"].predict(e)[0], 1, 100))


def save_img(src, dst, max_side=640):
    im = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
    im.thumbnail((max_side, max_side))
    im.save(dst, "JPEG", quality=80, optimize=True, progressive=True)


pets = []
for _, r in cat.iterrows():
    n = int(min(3, r.PhotoAmt))
    srcs = [ADOPT / "test_images" / f"{r.PetID}-{k}.jpg" for k in range(1, n + 1)]
    srcs = [s for s in srcs if s.exists()]
    scores = [round(score(s), 1) for s in srcs]
    photos = []
    for k, s in enumerate(srcs):
        out = IMG / f"{r.PetID}-{k + 1}.jpg"
        save_img(s, out)
        photos.append(f"data/img/{out.name}")
    cover = int(np.argmax(scores))
    rec = {c: (int(r[c]) if c not in ("Name", "Description") else str(r[c])) for c in
           ["Type", "Age", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3", "MaturitySize", "FurLength",
            "Vaccinated", "Dewormed", "Sterilized", "Health", "Quantity", "Fee", "State", "VideoAmt", "PhotoAmt",
            "Name", "Description"]}
    rec.update(id=r.PetID, photos=photos, photo_scores=scores, cover=cover, appeal=scores[cover],
               probs=[float(v) for v in r.probs], rescuer_listings=int(r.rescuer_listings),
               seed_frac=round(float(rng.uniform(0.05, 0.7)), 3))
    pets.append(rec)

catalog = dict(note="Demo campaigns built from the PetFinder.my Adoption Prediction test split (Kaggle). "
                    "Funding progress (seed_frac) is synthetic.", pets=pets)
(WEB / "data" / "catalog.json").write_text(json.dumps(catalog, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

# sample pet for the "Try sample photos" button
samples = []
for k in range(1, 4):
    s = ADOPT / "test_images" / f"{sample_pet.PetID}-{k}.jpg"
    if s.exists():
        save_img(s, SMP / f"sample-{k}.jpg", 800)
        samples.append(f"data/samples/sample-{k}.jpg")
form = {c: int(sample_pet[c]) for c in ["Type", "Age", "Breed1", "Gender", "Color1", "Color2", "MaturitySize", "FurLength",
                                         "Vaccinated", "Dewormed", "Sterilized", "Health", "Quantity", "Fee", "State"]}
form.update(Name=str(sample_pet.Name), Description=str(sample_pet.Description), rescuer_listings=int(sample_pet.rescuer_listings))

# ---------- meta ----------
breeds = pd.read_csv(ADOPT / "breed_labels.csv")
colors = pd.read_csv(ADOPT / "color_labels.csv")
states = pd.read_csv(ADOPT / "state_labels.csv")
need = json.load(open(ART / "need_summary.json"))
ex = json.load(open(ART / "export_summary.json"))
appeal_tab = pd.read_csv(ART / "appeal_exp.csv", index_col=0)["rmse"]
appeal_x = json.load(open(ART / "appeal_extra.json"))
rank = json.load(open(ART / "ranking_sim.json")) if (ART / "ranking_sim.json").exists() else {"table": [], "chosen": {}}
fe = pd.read_csv(ART / "appeal_flag_effects.csv")
abl = pd.read_csv(ART / "need_ablation.csv", index_col=0)
cfg = json.load(open(ROOT / "src" / "web_cfg.json"))

def ver(path):
    """Short content hash so long-lived caches (see web/_headers) pick up new model files."""
    import hashlib
    return hashlib.sha1(path.read_bytes()).hexdigest()[:10]


TIP_TEXT = {
    "Blur": ("", "This photo looks blurry. A sharper shot usually scores higher."),
    "Eyes": ("Try a shot where the pet's eyes are clearly visible.", ""),
    "Face": ("Try a shot that shows the pet's face.", ""),
    "Near": ("Get closer: the pet should fill most of the frame.", ""),
    "Collage": ("", "Collages score lower than single shots. Upload the photos separately."),
    "Info": ("", "Text or logos on the photo score lower. Use a clean photo."),
    "Group": ("", "Several animals in one photo: give this pet its own shot too."),
    "Human": ("", "A person is prominent in this photo. Keep the focus on the pet."),
    "Occlusion": ("", "Something blocks part of the pet. Try a clearer angle."),
    "Accessory": ("", ""), "Action": ("", ""), "Subject Focus": ("", ""),
}
tips = []
for _, r in fe.iterrows():
    good = 1 if r.effect > 0 else 0
    txt_missing, txt_present = TIP_TEXT[r.flag]
    usable = (r.p_value < 0.05 and abs(r.effect) >= 1.0
              and appeal_x["flag_auc"][a.student].get(r.flag, 0) >= 0.7
              and ((good == 1 and txt_missing) or (good == 0 and txt_present)))
    if usable:
        tips.append(dict(flag=r.flag, good=good, effect=round(float(r.effect), 2), p=float(r.p_value),
                         auc=round(appeal_x["flag_auc"][a.student][r.flag], 3),
                         text_missing=txt_missing, text_present=txt_present))
print("tips kept:", [(t["flag"], t["effect"]) for t in tips])

stu_key = [k for k in appeal_tab.index if k.startswith(f"student {a.student}") and "distillation" in k][0]
tea_key = [k for k in appeal_tab.index if k.startswith("teacher") and "blend" in k][0]
pair_key = f"{a.student}_distilled"
meta = dict(
    breeds={str(int(r.BreedID)): dict(name=r.BreedName, type=int(r.Type)) for _, r in breeds.iterrows()},
    colors={str(int(r.ColorID)): r.ColorName for _, r in colors.iterrows()},
    states={str(int(r.StateID)): r.StateName for _, r in states.iterrows()},
    class_days=CLASS_DAYS.tolist(), class_labels=CLASS_LABELS,
    costs=cfg["costs"], ranking=rank.get("chosen", cfg["ranking"]), cost_model=cfg["cost_model"], limitations=cfg["limitations"],
    forecaster_url=f"models/forecaster.json?v={ver(WEB / 'models' / 'forecaster.json')}",
    vision=dict(url=f"models/vision.onnx?v={ver(WEB / 'models' / 'vision.onnx')}", size_mb=ex["parity"]["size_mb"], input_size=384, flags=PAWP_FLAGS, tips=tips),
    samples=[dict(url=u, form=form) for u in samples],
    metrics=dict(
        need={**need["need"], "ablation": [dict(name=k, qwk=float(v.qwk), auc_long=float(v.auc_long), mae_days=float(v.mae_days),
                                                  logloss=float(v.logloss)) for k, v in abl.iterrows()]},
        appeal=dict(teacher_name=cfg["teacher_name"], student_name=cfg["student_name"],
                    teacher_rmse=float(appeal_tab[tea_key]), student_rmse=float(appeal_tab[stu_key]),
                    baseline_rmse=float(appeal_tab["baseline: predict mean"]), mean=float(pawp.Pawpularity.mean()),
                    pairwise_acc=float(appeal_x["pairwise"][pair_key]), cpu_ms=ex["parity"]["cpu_ms"]),
        ranking=dict(table=rank["table"]),
    ),
)
(WEB / "data" / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
print("meta.json + catalog.json written;", sum(f.stat().st_size for f in IMG.iterdir()) / 1e6, "MB photos")
