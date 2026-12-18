// In-browser photo model (ONNX Runtime Web, WASM). One forward pass returns:
//   appeal  - predicted Pawpularity-style attention score (0-100)
//   flags   - probabilities for the 12 Pawpularity composition flags
//   pca     - 16-d projection of the image embedding, fed to the care-need forecaster
// Nothing is uploaded: the image never leaves the browser.

let session = null, ort = null, cfg = null;

export async function loadVision(visionCfg, onStatus = () => {}) {
  if (session) return session;
  cfg = visionCfg;
  onStatus('Loading in-browser model runtime');
  ort = await import('../vendor/ort/ort.wasm.min.mjs');
  ort.env.wasm.wasmPaths = new URL('../vendor/ort/', import.meta.url).href;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;
  onStatus(`Downloading photo model (${cfg.size_mb} MB, cached after first use)`);
  session = await ort.InferenceSession.create(cfg.url, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
  onStatus('Model ready');
  return session;
}

export async function fileToBitmap(file) {
  if ('createImageBitmap' in self) {
    try { return await createImageBitmap(file, { imageOrientation: 'from-image' }); } catch { /* fall through */ }
  }
  const url = URL.createObjectURL(file);
  const img = new Image();
  img.src = url;
  await img.decode();
  return img;
}

// Resize shortest side to S, centre crop SxS, RGB in [0,1], NCHW (mean/std are inside the graph).
function preprocess(bitmap, S) {
  const w = bitmap.width, h = bitmap.height, s = S / Math.min(w, h);
  const cw = Math.round(w * s), ch = Math.round(h * s);
  const c = document.createElement('canvas');
  c.width = S; c.height = S;
  const g = c.getContext('2d', { willReadFrequently: true });
  g.imageSmoothingEnabled = true;
  g.imageSmoothingQuality = 'high';
  g.drawImage(bitmap, Math.round((S - cw) / 2), Math.round((S - ch) / 2), cw, ch);
  const d = g.getImageData(0, 0, S, S).data, n = S * S;
  const out = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    out[i] = d[4 * i] / 255;
    out[n + i] = d[4 * i + 1] / 255;
    out[2 * n + i] = d[4 * i + 2] / 255;
  }
  return out;
}

const sigmoid = z => 1 / (1 + Math.exp(-z));

export async function analyse(bitmap) {
  const S = cfg.input_size;
  const t0 = performance.now();
  const x = new ort.Tensor('float32', preprocess(bitmap, S), [1, 3, S, S]);
  const o = await session.run({ pixels: x });
  const appeal = Math.max(1, Math.min(100, o.appeal.data[0]));
  const flags = {};
  cfg.flags.forEach((name, i) => { flags[name] = sigmoid(o.flags.data[i]); });
  return { appeal, flags, pca: Array.from(o.pca.data), ms: performance.now() - t0 };
}

// Tips are shown only for flags whose effect on appeal was measurable in the notebook
// (meta.vision.tips lists each flag, the direction that helps and the measured effect).
export function tipsFor(res) {
  const tips = [];
  for (const t of cfg.tips) {
    const p = res.flags[t.flag];
    if (t.good === 1 && p < 0.4) tips.push(t.text_missing);
    if (t.good === 0 && p > 0.6) tips.push(t.text_present);
  }
  return tips.slice(0, 2);
}
