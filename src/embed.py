"""Extract L2-normalised image embeddings with an open_clip model.

Usage:
    python -I src/embed.py --list artifacts/images.csv --model ViT-SO400M-14-SigLIP2-378 \
        --pretrained webli --out artifacts/emb/siglip2_so400m.npy [--bs 32] [--tta]

`--list` is a CSV with a `path` column. Rows keep their order in the output array.
"""
import argparse
import os
import time

import numpy as np
import open_clip
import pandas as pd
import torch
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset

ImageFile.LOAD_TRUNCATED_IMAGES = True


class ImgDS(Dataset):
    def __init__(self, paths, tf):
        self.paths, self.tf = paths, tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            img = Image.open(self.paths[i]).convert("RGB")
        except Exception:
            img = Image.new("RGB", (384, 384), (127, 127, 127))
        return self.tf(img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--pretrained", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bs", type=int, default=32)
    # 0 = decode in the main process. On Windows every worker is a full process that re-imports
    # torch (~1 GB each), which overflows an 8 GB machine.
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--tta", action="store_true", help="average with horizontal flip")
    ap.add_argument("--weights", default=None, help="local timm weights file (skips the hub download)")
    a = ap.parse_args()

    paths = pd.read_csv(a.list)["path"].tolist()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if a.pretrained == "timm":
        import timm

        overlay = dict(file=a.weights) if a.weights else None
        model = timm.create_model(a.model, pretrained=True, num_classes=0, pretrained_cfg_overlay=overlay)
        pre = timm.data.create_transform(**timm.data.resolve_data_config({}, model=model))
    else:
        model, _, pre = open_clip.create_model_and_transforms(a.model, pretrained=a.pretrained)
        model = model.visual
    print(pre)
    model = model.eval().to(dev).half() if dev == "cuda" else model.eval()

    dl = DataLoader(ImgDS(paths, pre), batch_size=a.bs, num_workers=a.workers, pin_memory=True)
    out, t0 = [], time.time()
    with torch.inference_mode():
        for bi, x in enumerate(dl):
            x = x.to(dev, non_blocking=True)
            x = x.half() if dev == "cuda" else x
            f = model(x).float()
            if a.tta:
                f = f + model(torch.flip(x, dims=[3])).float()
            f = torch.nn.functional.normalize(f, dim=-1)
            out.append(f.cpu().numpy().astype(np.float16))
            if bi % 50 == 0:
                done = (bi + 1) * a.bs
                print(f"{done}/{len(paths)}  {done / (time.time() - t0):.1f} img/s", flush=True)
    emb = np.concatenate(out)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.save(a.out, emb)
    print("saved", a.out, emb.shape, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
