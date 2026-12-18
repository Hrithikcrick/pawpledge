// Need-aware Thompson-sampling feed ranker.
// score = sampled conversion rate (Beta posterior, prior centred on photo appeal)
//         x need weight (long-stay risk, low-appeal exposure boost, finish-what-is-started bonus) ^ lambda
// lambda trades total funds raised against getting long-stay pets funded; the notebook's
// simulation picks the default (meta.ranking.lambda).

function randn(rng) {
  let u = 0, v = 0;
  while (u === 0) u = rng();
  while (v === 0) v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}
function gammaSample(k, rng) { // Marsaglia-Tsang
  if (k < 1) return gammaSample(k + 1, rng) * Math.pow(rng(), 1 / k);
  const d = k - 1 / 3, c = 1 / Math.sqrt(9 * d);
  for (;;) {
    let x, v;
    do { x = randn(rng); v = 1 + c * x; } while (v <= 0);
    v = v * v * v;
    const u = rng();
    if (u < 1 - 0.0331 * x ** 4 || Math.log(u) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v;
  }
}
export function betaSample(a, b, rng = Math.random) {
  const x = gammaSample(a, rng), y = gammaSample(b, rng);
  return x / (x + y);
}

// Long-stay risk x funding gap x an exposure boost for pets whose photos draw fewer views.
// Same formula as need_weight() in the notebook's ranking simulation.
export function needWeight(pet, raised, fair = 0.6, finish = 1.0) {
  const frac = Math.min(1, raised / Math.max(1, pet.goal));
  const appeal = (pet.appeal ?? 35) / 100;
  return (0.25 + (pet.forecast?.p_long ?? 0.5)) * (1 + fair * (0.4 - appeal)) * (1 + finish * frac);
}

export function rankFeed(pets, raisedOf, events, cfg, rng = Math.random) {
  const lambda = cfg?.lambda ?? 1;
  const strength = cfg?.prior_strength ?? 20;
  const base = cfg?.base_rate ?? 0.04;
  return pets.map(p => {
    const appeal = (p.appeal ?? 35) / 100;
    const prior = Math.min(0.5, base * appeal / 0.38);  // prior scales with photo appeal (0.38 = mean Pawpularity)
    const a0 = prior * strength, b0 = (1 - prior) * strength;
    const ev = events[p.id] || { views: 0, donations: 0 };
    const conv = betaSample(a0 + ev.donations, b0 + Math.max(0, ev.views - ev.donations), rng);
    const raised = raisedOf(p);
    const need = needWeight(p, raised, cfg?.fair ?? 0.6, cfg?.finish ?? 1.0);
    return { pet: p, score: conv * Math.pow(need, lambda), conv, need, frac: raised / Math.max(1, p.goal) };
  }).sort((x, y) => y.score - x.score);
}

export function whyText(r) {
  const p = r.pet, bits = [];
  if ((p.forecast?.p_long ?? 0) >= 0.5) bits.push(`likely to wait ~${Math.round(p.forecast.expected_days)} days`);
  if (r.frac >= 0.6 && r.frac < 1) bits.push('close to finishing');
  if ((p.appeal ?? 50) < 30) bits.push('gets fewer views, so we boost them');
  if (!bits.length) bits.push('good match for donors like you');
  return 'Shown because: ' + bits.join(', ');
}
