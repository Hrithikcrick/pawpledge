"""Check that an open_clip vision tower exports to ONNX and matches PyTorch."""
import sys
import time

import numpy as np
import onnxruntime as ort
import open_clip
import torch

name, pt, out = sys.argv[1], sys.argv[2], sys.argv[3]
m, _, pre = open_clip.create_model_and_transforms(name, pretrained=pt)
v = m.visual.eval()
size = pre.transforms[0].size
size = size if isinstance(size, int) else size[0]
mean = torch.tensor(pre.transforms[-1].mean).view(1, 3, 1, 1)
std = torch.tensor(pre.transforms[-1].std).view(1, 3, 1, 1)


class Wrap(torch.nn.Module):
    """Takes RGB in [0,1], NCHW, already resized/cropped; returns L2-normalised embedding."""

    def __init__(self, v):
        super().__init__()
        self.v = v
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def forward(self, x):
        f = self.v((x - self.mean) / self.std)
        return torch.nn.functional.normalize(f, dim=-1)


w = Wrap(v).eval()
x = torch.rand(1, 3, size, size)
with torch.no_grad():
    ref = w(x).numpy()
t = time.time()
torch.onnx.export(w, (x,), out, input_names=["pixels"], output_names=["emb"], opset_version=17, dynamo=False)
print("export ok %.0fs" % (time.time() - t), "size", size, "mean", mean.flatten().tolist(), "std", std.flatten().tolist())
s = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
t = time.time()
o = s.run(None, {"pixels": x.numpy()})[0]
print("ort cpu %.0f ms" % ((time.time() - t) * 1000), "max abs diff", float(np.abs(o - ref).max()), "dim", o.shape)
