// Local-first state: catalog (static JSON) + this browser's simulated donations, campaigns,
// sponsor pools and feed events. In production these would live behind a small serverless API.

const LS = {
  get(k, d) { try { return JSON.parse(localStorage.getItem(k)) ?? d; } catch { return d; } },
  set(k, v) { localStorage.setItem(k, JSON.stringify(v)); },
};

let META = null, CATALOG = null;

export async function loadStatic() {
  if (META) return { meta: META, catalog: CATALOG };
  const [m, c] = await Promise.all([
    fetch('data/meta.json').then(r => r.json()),
    fetch('data/catalog.json').then(r => r.json()),
  ]);
  META = m; CATALOG = c;
  return { meta: META, catalog: CATALOG };
}
export const meta = () => META;

// ---------- campaigns ----------
export function campaigns() {
  const own = LS.get('pp.campaigns', []);
  return [...own, ...CATALOG.pets];
}
export function campaign(id) { return campaigns().find(p => p.id === id); }
export function addCampaign(p) {
  const own = LS.get('pp.campaigns', []);
  own.unshift(p);
  LS.set('pp.campaigns', own);
}

// ---------- ledger ----------
export function ledger() { return LS.get('pp.ledger', []); }
export function raised(pet) {
  const own = ledger().filter(d => d.petId === pet.id).reduce((s, d) => s + d.amount + (d.matched || 0), 0);
  return seedRaised(pet) + own;
}
// Demo catalog pets start part-funded (synthetic, clearly labelled) so the feed is not all zeros.
function seedRaised(pet) {
  if (pet.seed_raised != null) return pet.seed_raised;
  return pet.goal ? Math.round((pet.seed_frac || 0) * pet.goal) : 0;
}
export function donorsCount(pet) {
  const seed = pet.seed_donors ?? Math.round(seedRaised(pet) / 32);
  return seed + ledger().filter(d => d.petId === pet.id).length;
}
export function recordDonation(d) {
  const all = ledger();
  all.unshift(d);
  LS.set('pp.ledger', all);
  const ev = events();
  ev[d.petId] = ev[d.petId] || { views: 0, donations: 0 };
  ev[d.petId].donations += 1;
  LS.set('pp.events', ev);
}

// ---------- feed events (for the Thompson-sampling ranker) ----------
export function events() { return LS.get('pp.events', {}); }
export function logView(petId) {
  const ev = events();
  ev[petId] = ev[petId] || { views: 0, donations: 0 };
  ev[petId].views += 1;
  LS.set('pp.events', ev);
}

// ---------- sponsor pools ----------
const DEFAULT_POOLS = [
  { id: 'pool-kibble', name: 'Kibble & Co. (fictional sponsor)', budget: 5000, spent: 1240, ratio: 1,
    rule: { species: 'any', minLongStay: 0.5, medical: false }, note: 'Matches every ringgit for pets likely to wait 30+ days.' },
  { id: 'pool-vet', name: 'Klinik Haiwan Ceria (fictional sponsor)', budget: 3000, spent: 610, ratio: 0.5,
    rule: { species: 'any', minLongStay: 0, medical: true }, note: 'Adds 50% to gifts for pets that need vet care.' },
];
export function pools() { return LS.get('pp.pools', DEFAULT_POOLS); }
export function savePools(p) { LS.set('pp.pools', p); }
export function eligiblePool(pet, amount) {
  for (const pool of pools()) {
    const left = pool.budget - pool.spent;
    if (left <= 0) continue;
    const r = pool.rule;
    if (r.species !== 'any' && r.species !== pet.species) continue;
    if ((pet.forecast?.p_long ?? 0) < r.minLongStay) continue;
    if (r.medical && !pet.basket?.some(i => i.medical && !i.funded)) continue;
    return { pool, match: Math.min(Math.round(amount * pool.ratio * 100) / 100, left) };
  }
  return null;
}
export function applyMatch(poolId, amount) {
  const p = pools();
  const pool = p.find(x => x.id === poolId);
  if (pool) { pool.spent = Math.round((pool.spent + amount) * 100) / 100; savePools(p); }
}

// ---------- abuse guard (client mirror of the server-side rules) ----------
export function abuseCheck(amount, honeypot) {
  const now = Date.now();
  const log = LS.get('pp.attempts', []).filter(a => now - a.t < 10 * 60 * 1000);
  log.push({ t: now, a: amount });
  LS.set('pp.attempts', log);
  const flags = LS.get('pp.flags', []);
  let verdict = { ok: true };
  if (honeypot) verdict = { ok: false, reason: 'Bot trap field was filled in.' };
  else if (!(amount >= 1 && amount <= 5000)) verdict = { ok: false, reason: 'Amount must be between RM 1 and RM 5,000.' };
  else if (log.filter(a => now - a.t < 60 * 1000).length > 5) verdict = { ok: false, challenge: true, reason: 'More than 5 checkouts in a minute: verification needed.' };
  else if (log.filter(a => a.a < 2).length >= 3) verdict = { ok: false, reason: 'Repeated sub-RM2 payments look like card testing: blocked and flagged for review.' };
  if (!verdict.ok) { flags.unshift({ t: now, amount, reason: verdict.reason }); LS.set('pp.flags', flags.slice(0, 50)); }
  return verdict;
}
export function abuseFlags() { return LS.get('pp.flags', []); }

export function resetDemo() {
  ['pp.ledger', 'pp.events', 'pp.pools', 'pp.campaigns', 'pp.attempts', 'pp.flags'].forEach(k => localStorage.removeItem(k));
}
