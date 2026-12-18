// In-browser care-need forecaster: a LightGBM multiclass model exported to compact JSON.
// Feature construction mirrors src/common.py::deploy_features exactly.

let MODEL = null;

export async function loadForecaster(url = 'models/forecaster.json') {
  if (!MODEL) MODEL = await fetch(url).then(r => r.json());
  return MODEL;
}

const TAB = ['Type', 'Age', 'Breed1', 'Breed2', 'Gender', 'Color1', 'Color2', 'Color3', 'MaturitySize',
  'FurLength', 'Vaccinated', 'Dewormed', 'Sterilized', 'Health', 'Quantity', 'Fee', 'State', 'VideoAmt', 'PhotoAmt'];

export function buildFeatures(pet, vision, rescuerListings) {
  const f = {};
  for (const k of TAB) f[k] = Number(pet[k] ?? 0);
  f.is_mixed = (f.Breed1 === 307 || (f.Breed2 > 0 && f.Breed2 !== f.Breed1)) ? 1 : 0;
  f.n_colors = [f.Color1, f.Color2, f.Color3].filter(c => c > 0).length;
  f.fee_per_pet = f.Fee / Math.max(f.Quantity, 1);
  const desc = String(pet.Description ?? '');
  const cps = [...desc];                                  // code points, like Python len()
  f.desc_chars = cps.length;
  f.desc_words = desc.trim() ? desc.trim().split(/\s+/).length : 0;
  f.desc_nonascii = cps.filter(c => c.codePointAt(0) > 127).length / Math.max(cps.length, 1);
  f.has_name = String(pet.Name ?? '').trim().length > 1 ? 1 : 0;
  f.rescuer_listings = Number(rescuerListings ?? 1);
  f.appeal = vision?.appeal ?? MODEL.defaults.appeal;
  const pca = vision?.pca ?? MODEL.defaults.img_pca;
  for (let k = 0; k < pca.length; k++) f[`img_pca_${k}`] = pca[k];
  return MODEL.features.map(name => {
    const v = f[name];
    if (v === undefined || Number.isNaN(v)) throw new Error('missing feature ' + name);
    return v;
  });
}

function evalTree(t, x) {
  if (t.f.length === 0) return t.v[0];
  let n = 0;
  for (;;) {
    const next = x[t.f[n]] <= t.t[n] ? t.l[n] : t.r[n];
    if (next < 0) return t.v[~next];
    n = next;
  }
}

export function predictProba(x) {
  const K = MODEL.num_class;
  const raw = new Array(K).fill(0);
  MODEL.trees.forEach((t, i) => { raw[i % K] += evalTree(t, x); });
  const m = Math.max(...raw);
  const e = raw.map(r => Math.exp(r - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map(v => v / s);
}

// Global feature importance (gain) shipped with the model, for the "why this goal" panel.
export function topDrivers(n = 5) {
  return (MODEL.importance || []).slice(0, n);
}
