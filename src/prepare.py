"""Build image lists for embedding extraction.

artifacts/img_core.csv      Pawpularity train photos + first photo of every adoption profile
artifacts/img_adopt_all.csv every adoption train photo (for the best-photo analysis, student only)
"""
import pandas as pd

from common import ADOPT, ART, PAWP

ART.mkdir(exist_ok=True)
rows = []
p = pd.read_csv(PAWP / "train.csv")
rows += [dict(path=str(PAWP / "train" / f"{i}.jpg"), source="pawp", key=i, photo=1) for i in p.Id]
for split in ["train", "test"]:
    df = pd.read_csv(ADOPT / split / f"{split}.csv")
    for pid, n in zip(df.PetID, df.PhotoAmt):
        if n >= 1:
            rows.append(dict(path=str(ADOPT / f"{split}_images" / f"{pid}-1.jpg"), source=f"adopt_{split}", key=pid, photo=1))
core = pd.DataFrame(rows)
core.to_csv(ART / "img_core.csv", index=False)
print("core", core.source.value_counts().to_dict())

df = pd.read_csv(ADOPT / "train" / "train.csv")
allrows = []
for pid, n in zip(df.PetID, df.PhotoAmt):
    for k in range(1, int(n) + 1):
        f = ADOPT / "train_images" / f"{pid}-{k}.jpg"
        if f.exists():
            allrows.append(dict(path=str(f), source="adopt_train", key=pid, photo=k))
allp = pd.DataFrame(allrows)
allp.to_csv(ART / "img_adopt_all.csv", index=False)
print("adopt_all", len(allp))
