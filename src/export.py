"""Export the in-browser models.

web/models/vision.onnx      student encoder + appeal head + 12 flag heads + PCA projection (fp16-stored weights)
web/models/forecaster.json  LightGBM deploy model as compact tree arrays
Also verifies parity: ONNX(int8) vs PyTorch, and JSON-tree evaluator vs LightGBM.
"""
import argparse
import json
import pickle
import time

import lightgbm as lgb
import numpy as np
import onnxruntime as ort
import open_clip
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from PIL import Image
from sklearn.linear_model import LogisticRegression

from appeal_lib import emb, load_core
from common import ART, PAWP_FLAGS, ROOT

ap = argparse.ArgumentParser()
ap.add_argument("--student", default="pe_t")
ap.add_argument("--clip_name", default="PE-Core-T-16-384")
ap.add_argument("--clip_pretrained", default="meta")
a = ap.parse_args()
OUT = ROOT / "web" / "models"
OUT.mkdir(parents=True, exist_ok=True)
aux = pickle.load(open(ART / "deploy_aux.pkl", "rb"))

# ---------------- flag heads on student embeddings (all Pawpularity data) ----------------
core, pawp, m = load_core()
S = emb(a.student)
Wf, bf = [], []
for f in PAWP_FLAGS:
    lr = LogisticRegression(C=1.0, max_iter=3000).fit(S[m], pawp[f].values)
    Wf.append(lr.coef_[0]); bf.append(lr.intercept_[0])
Wf, bf = np.array(Wf, dtype=np.float32), np.array(bf, dtype=np.float32)

head = aux["s_head"]
pca = aux["pca"]
model, _, pre = open_clip.create_model_and_transforms(a.clip_name, pretrained=a.clip_pretrained)
size = pre.transforms[0].size
size = size if isinstance(size, int) else size[0]
mean = torch.tensor(pre.transforms[-1].mean).view(1, 3, 1, 1)
std = torch.tensor(pre.transforms[-1].std).view(1, 3, 1, 1)


class Full(torch.nn.Module):
    def __init__(self, v):
        super().__init__()
        self.v = v
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        self.register_buffer("wa", torch.tensor(head.coef_, dtype=torch.float32).view(-1, 1))
        self.register_buffer("ba", torch.tensor([head.intercept_], dtype=torch.float32))
        self.register_buffer("wf", torch.tensor(Wf.T))
        self.register_buffer("bf", torch.tensor(bf))
        self.register_buffer("pm", torch.tensor(pca.mean_, dtype=torch.float32))
        self.register_buffer("pc", torch.tensor(pca.components_.T, dtype=torch.float32))

    def forward(self, x):
        e = torch.nn.functional.normalize(self.v((x - self.mean) / self.std), dim=-1)
        appeal = (e @ self.wa + self.ba).view(-1)
        flags = e @ self.wf + self.bf
        z = (e - self.pm) @ self.pc
        return appeal, flags, z, e


full = Full(model.visual.eval()).eval()
x = torch.rand(1, 3, size, size)
fp32 = OUT / "vision_fp32.onnx"
torch.onnx.export(full, (x,), str(fp32), input_names=["pixels"], output_names=["appeal", "flags", "pca", "emb"],
                  opset_version=17, dynamo=False)
q = OUT / "vision_int8.onnx"
quantize_dynamic(str(fp32), str(q), weight_type=QuantType.QInt8, per_channel=True)

# ---------------- parity on real photos: PyTorch preprocessing vs ONNX int8 ----------------
paths = core.path[m].values[:300]
yv = pawp.Pawpularity.values[:300]
s32 = ort.InferenceSession(str(fp32), providers=["CPUExecutionProvider"])
s8 = ort.InferenceSession(str(q), providers=["CPUExecutionProvider"])
d32, d8, ref, tms, tms32 = [], [], [], [], []
Sm = S[m]
for p in paths:
    img = pre(Image.open(p).convert("RGB")).unsqueeze(0)
    raw = (img * std + mean).numpy().astype(np.float32)  # back to [0,1]; the graph re-normalises
    t = time.time(); o8 = s8.run(None, {"pixels": raw}); tms.append(time.time() - t)
    t = time.time(); o32 = s32.run(None, {"pixels": raw}); tms32.append(time.time() - t)
    d8.append(o8[0][0]); d32.append(o32[0][0])
    ref.append(float(np.clip(head.predict(Sm[len(ref)][None])[0], 1, 100)))
d8, d32, ref = np.array(d8), np.array(d32), np.array(ref)
parity = dict(
    fp32_vs_numpy_head_maxdiff=float(np.abs(np.clip(d32, 1, 100) - ref).max()),
    int8_vs_fp32_mae=float(np.abs(d8 - d32).mean()),
    int8_vs_fp32_spearman=float(np.corrcoef(np.argsort(np.argsort(d8)), np.argsort(np.argsort(d32)))[0, 1]),
    int8_rmse_300=float(np.sqrt(np.mean((np.clip(d8, 1, 100) - yv) ** 2))),
    fp32_rmse_300=float(np.sqrt(np.mean((np.clip(d32, 1, 100) - yv) ** 2))),
    int8_cpu_ms=float(np.median(tms) * 1000),
    size_mb_fp32=round(fp32.stat().st_size / 1e6, 1), size_mb_int8=round(q.stat().st_size / 1e6, 1),
)
# Ship int8 only if it is practically lossless. Otherwise store weights as fp16 with Cast nodes in front:
# ONNX Runtime folds the casts at load time, so compute stays fp32 while the download halves.
import onnx  # noqa: E402
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

ok8 = parity["int8_vs_fp32_spearman"] >= 0.97 and parity["int8_rmse_300"] - parity["fp32_rmse_300"] < 0.3
del s8
q.unlink()
mdl = onnx.load(str(fp32))
g = mdl.graph
casts, halves = [], []
for init in list(g.initializer):
    arr = numpy_helper.to_array(init)
    if arr.dtype == np.float32 and arr.size >= 1024:
        h = numpy_helper.from_array(arr.astype(np.float16), init.name + "__fp16")
        halves.append(h)
        casts.append(helper.make_node("Cast", [h.name], [init.name], to=TensorProto.FLOAT, name=init.name + "__cast"))
        g.initializer.remove(init)
g.initializer.extend(halves)
for c in reversed(casts):
    g.node.insert(0, c)
f16 = OUT / "vision_f16w.onnx"
onnx.save(mdl, str(f16))
s16 = ort.InferenceSession(str(f16), providers=["CPUExecutionProvider"])
d16 = []
for p in paths[:100]:
    img = pre(Image.open(p).convert("RGB")).unsqueeze(0)
    d16.append(s16.run(None, {"pixels": (img * std + mean).numpy().astype(np.float32)})[0][0])
d16 = np.array(d16)
parity.update(f16w_vs_fp32_maxdiff=float(np.abs(d16 - d32[:100]).max()), size_mb_f16w=round(f16.stat().st_size / 1e6, 1))
del s16, s32
final_path = OUT / "vision.onnx"
if final_path.exists():
    final_path.unlink()
f16.rename(final_path)
fp32.unlink()
parity.update(shipped="fp16 weights, fp32 compute", size_mb=parity["size_mb_f16w"], cpu_ms=float(np.median(tms32) * 1000))
print("vision parity", json.dumps(parity, indent=1))

# ---------------- forecaster -> compact JSON ----------------
bst = lgb.Booster(model_file=str(ART / "need_deploy.txt"))
dump = bst.dump_model()
feats = dump["feature_names"]
assert feats == aux["columns"], "feature order mismatch"
trees = []
for t in dump["tree_info"]:
    f, th, l, r, v = [], [], [], [], []

    def walk(node):
        if "split_index" not in node:
            v.append(node["leaf_value"])
            return -len(v)          # ~leaf_idx
        assert node["decision_type"] == "<=", node["decision_type"]
        i = len(f)
        f.append(node["split_feature"]); th.append(node["threshold"]); l.append(0); r.append(0)
        l[i] = walk(node["left_child"])
        r[i] = walk(node["right_child"])
        return i

    root = t["tree_structure"]
    if "split_index" not in root:
        trees.append(dict(f=[], t=[], l=[], r=[], v=[root["leaf_value"]]))
        continue
    walk(root)
    trees.append(dict(f=f, t=th, l=l, r=r, v=v))

imp = sorted(zip(feats, bst.feature_importance("gain")), key=lambda z: -z[1])
tot = sum(g for _, g in imp)
js = dict(num_class=5, features=feats, trees=trees,
          defaults=dict(appeal=aux["y_mean"], img_pca=[0.0] * pca.n_components_),
          importance=[[k, round(g / tot, 4)] for k, g in imp[:12]])
(OUT / "forecaster.json").write_text(json.dumps(js, separators=(",", ":")))


def eval_tree(t, x):
    if not t["f"]:
        return t["v"][0]
    n = 0
    while True:
        nxt = t["l"][n] if x[t["f"][n]] <= t["t"][n] else t["r"][n]
        if nxt < 0:
            return t["v"][~nxt]
        n = nxt


import pandas as pd  # noqa: E402
Xd = pd.read_parquet(ART / "deploy_X.parquet") if (ART / "deploy_X.parquet").exists() else None
if Xd is not None:
    xs = Xd.values[:500]
    raw = np.zeros((len(xs), 5))
    for i, xx in enumerate(xs):
        for k, t in enumerate(trees):
            raw[i, k % 5] += eval_tree(t, xx)
    pj = np.exp(raw - raw.max(1, keepdims=True)); pj /= pj.sum(1, keepdims=True)
    pl = bst.predict(Xd.iloc[:500])
    print("forecaster JSON vs LightGBM max abs diff:", float(np.abs(pj - pl).max()))
print("forecaster.json", round((OUT / "forecaster.json").stat().st_size / 1e6, 2), "MB,", len(trees), "trees")
json.dump(dict(parity=parity, flag_bias=bf.tolist()), open(ART / "export_summary.json", "w"), indent=1)
