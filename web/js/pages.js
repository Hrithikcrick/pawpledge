// Sponsor console, impact & cost page, and the model card ("How it works").
import * as S from './store.js';
import { esc, rm, pct, $, $$, toast } from './util.js';

// ---------------- sponsors ----------------
export function renderSponsor(el, { pets }) {
  const all = pets();
  const pools = S.pools();
  const eligible = pool => all.filter(p => {
    const r = pool.rule;
    if (r.species !== 'any' && r.species !== p.species) return false;
    if (p.forecast.p_long < r.minLongStay) return false;
    if (r.medical && !p.basket.some(i => i.medical && !i.funded)) return false;
    return S.raised(p) < p.goal;
  });
  el.innerHTML = `
    <h1>Sponsor matching pools</h1>
    <p class="muted" style="max-width:52em">Pet-food brands, clinics and employers fund a pool that matches donors' gifts under rules they choose,
      for example "double every gift to a pet likely to wait 30+ days". In a large field experiment, announcing a 1:1 match raised the share
      of people who gave by about a fifth, and bigger ratios added nothing more (Karlan &amp; List, 2007), so 1:1 is the default here.
      Sponsors get placement on campaign pages and a monthly impact report.</p>
    <div class="grid two" style="margin-top:18px">
      <div class="stack">
        ${pools.map(p => {
          const el2 = eligible(p);
          const left = p.budget - p.spent;
          return `<div class="panel">
            <div class="spread"><h3 style="margin:0">${esc(p.name)}</h3><span class="chip gold">${p.ratio === 1 ? '1:1 match' : `${pct(p.ratio)} match`}</span></div>
            <p class="small muted" style="margin:6px 0 10px">${esc(p.note || '')}</p>
            <div class="progress"><i style="width:${Math.min(100, 100 * p.spent / p.budget).toFixed(1)}%"></i></div>
            <div class="spread small" style="margin-top:6px"><span class="num">${rm(p.spent)} matched of ${rm(p.budget)}</span><span class="muted">${rm(left)} left</span></div>
            <div class="row small" style="margin-top:10px">
              <span class="chip">${p.rule.species === 'any' ? 'Dogs & cats' : p.rule.species === 'dog' ? 'Dogs only' : 'Cats only'}</span>
              ${p.rule.minLongStay > 0 ? `<span class="chip warm">Long-stay risk &ge; ${pct(p.rule.minLongStay)}</span>` : ''}
              ${p.rule.medical ? '<span class="chip">Vet items only</span>' : ''}
              <span class="chip brand">${el2.length} pets eligible now</span>
            </div></div>`;
        }).join('')}
      </div>
      <div class="stack">
        <form class="panel" id="newpool" autocomplete="off">
          <h3>Create a pool (sandbox)</h3>
          <div class="form-grid">
            <label class="field span3">Sponsor name<input name="name" required maxlength="60" placeholder="Your company"></label>
            <label class="field">Budget (RM)<input name="budget" type="number" min="100" max="100000" value="2000" required></label>
            <label class="field">Match<select name="ratio"><option value="0.5">50%</option><option value="1" selected>1:1</option><option value="2">2:1</option></select></label>
            <label class="field">Species<select name="species"><option value="any">Dogs & cats</option><option value="dog">Dogs</option><option value="cat">Cats</option></select></label>
            <label class="field span3">Only pets with long-stay risk of at least <b id="lsv">50%</b><input name="minLongStay" type="range" min="0" max="0.9" step="0.05" value="0.5"></label>
            <label class="field span3" style="font-weight:500"><input type="checkbox" name="medical" style="display:inline;width:auto;margin-right:6px">Only match gifts to pets with open vet items</label>
          </div>
          <p class="small" id="poolpreview" style="margin-top:10px"></p>
          <button class="btn block" type="submit">Launch pool</button>
        </form>
        <div class="panel soft small">
          <b>Why sponsors pay.</b> A pool is a marketing budget with a measurable outcome: the report shows gifts unlocked,
          meals and vaccines funded and pets later adopted. The long-stay rule uses the same forecaster as the goals,
          so sponsor money goes where it changes outcomes, not to pets who would be adopted in a week anyway.
        </div>
      </div>
    </div>`;
  const f = $('#newpool', el);
  const preview = () => {
    const fd = new FormData(f);
    const pool = { rule: { species: fd.get('species'), minLongStay: Number(fd.get('minLongStay')), medical: !!fd.get('medical') } };
    $('#lsv', el).textContent = pct(pool.rule.minLongStay);
    const e = eligible(pool);
    const gap = e.reduce((s, p) => s + Math.max(0, p.goal - S.raised(p)), 0);
    $('#poolpreview', el).textContent = `${e.length} pets match today, with ${rm(gap)} still to raise between them.`;
  };
  f.addEventListener('input', preview);
  preview();
  f.onsubmit = e => {
    e.preventDefault();
    const fd = new FormData(f);
    const p = S.pools();
    p.push({ id: 'pool-' + Date.now().toString(36), name: String(fd.get('name')).slice(0, 60), budget: Number(fd.get('budget')), spent: 0,
      ratio: Number(fd.get('ratio')), rule: { species: fd.get('species'), minLongStay: Number(fd.get('minLongStay')), medical: !!fd.get('medical') },
      note: 'Created in this browser.' });
    S.savePools(p);
    toast('Pool launched (sandbox)');
    renderSponsor(el, { pets });
  };
}

// ---------------- impact & cost ----------------
export function renderImpact(el, { pets }) {
  const M = S.meta();
  const L = S.ledger();
  const flags = S.abuseFlags();
  const total = L.reduce((s, d) => s + d.amount, 0), matched = L.reduce((s, d) => s + (d.matched || 0), 0);
  const C = M.cost_model;
  el.innerHTML = `
    <h1>Impact &amp; costs</h1>
    <div class="grid two">
      <div class="stack">
        <div class="panel">
          <h3>Cost per 1,000 active users vs funds raised</h3>
          <p class="small muted">Every number is an editable assumption. Defaults are deliberately conservative; see the writeup for sources and reasoning.</p>
          <div class="form-grid" id="cm">
            ${C.inputs.map(i => `<label class="field">${esc(i.label)}<input name="${i.key}" type="number" step="${i.step}" value="${i.value}"></label>`).join('')}
          </div>
          <div id="cmout" style="margin-top:14px"></div>
        </div>
        <div class="panel">
          <h3>Your simulated gifts</h3>
          ${L.length ? `<table class="data"><tr><th>When</th><th>Pet</th><th>Type</th><th class="r">Gift</th><th class="r">Matched</th></tr>
            ${L.slice(0, 30).map(d => `<tr><td>${new Date(d.ts).toLocaleString()}</td><td><a href="#/pet/${esc(d.petId)}">${esc(d.petName || d.petId)}</a></td>
            <td>${d.kind === 'monthly' ? 'Monthly' : 'Once'}</td><td class="r">${rm(d.amount)}</td><td class="r">${rm(d.matched || 0, 2)}</td></tr>`).join('')}
            <tr><td colspan="3"><b>Total</b></td><td class="r"><b>${rm(total)}</b></td><td class="r"><b>${rm(matched, 2)}</b></td></tr></table>`
            : '<p class="muted small">No gifts yet in this browser. Pick a pet and try the sandbox checkout.</p>'}
          <button class="btn ghost small" id="reset" style="margin-top:12px">Reset demo data</button>
        </div>
      </div>
      <div class="stack">
        <div class="panel">
          <h3>Safeguards against bots and abuse</h3>
          <ul class="small" style="padding-left:18px;margin:0">
            <li><b>Bot trap</b>: a hidden field that only bots fill. Checkouts that fill it are rejected.</li>
            <li><b>Velocity limit</b>: more than 5 checkouts a minute from one browser triggers a human check (Turnstile in production; a checkbox stand-in here).</li>
            <li><b>Card-testing rule</b>: three or more payments under RM 2 within 10 minutes are blocked and flagged.</li>
            <li><b>No money held</b>: gifts go straight to the shelter's own gateway account, so there is no platform balance to steal.</li>
            <li><b>Shelter verification</b>: campaigns publish only from verified rescuer accounts. Receipts for vet items are posted back to the campaign.</li>
            <li><b>Model abuse</b>: the forecaster only sets goals. A shelter cannot pump a goal by editing fields, because every item is tied to a health field that donors can see and that judges can audit.</li>
          </ul>
          <h3 style="margin-top:16px">Flag log (this browser)</h3>
          ${flags.length ? `<table class="data">${flags.slice(0, 8).map(f => `<tr><td class="tiny">${new Date(f.t).toLocaleTimeString()}</td><td class="small">${esc(f.reason)}</td></tr>`).join('')}</table>`
            : '<p class="small muted">Nothing flagged yet. Try six quick sandbox gifts, or three under RM 2.</p>'}
        </div>
      </div>
    </div>`;
  const calc = () => {
    const v = Object.fromEntries($$('#cm input', el).map(i => [i.name, Number(i.value)]));
    const donors = v.users * v.conv / 100;
    const gross = donors * v.gift + donors * v.guardian_share / 100 * v.guardian_amt + (donors * v.gift) * v.match_rate / 100;
    const fees = gross * v.fee_pct / 100;
    const shelterMb = v.users * v.shelter_share / 100 * v.model_mb;
    const donorMb = v.users * v.pages * v.page_mb;
    const gb = (shelterMb + donorMb) / 1024;
    const hostingUsd = v.base_usd + Math.max(0, gb - v.free_gb) * v.usd_per_gb + v.users * v.api_calls / 1e6 * v.usd_per_m_calls;
    const hostingRm = hostingUsd * v.fx;
    const net = gross - fees - hostingRm;
    $('#cmout', el).innerHTML = `
      <table class="data">
        <tr><td>Donors (${v.conv}% of users)</td><td class="r">${donors.toFixed(1)}</td></tr>
        <tr><td>Gross funds incl. guardians and sponsor matches</td><td class="r">${rm(gross)}</td></tr>
        <tr><td>Payment gateway fees (${v.fee_pct}%)</td><td class="r">-${rm(fees)}</td></tr>
        <tr><td>Data transfer (${gb.toFixed(1)} GB)</td><td class="r"></td></tr>
        <tr><td>Hosting + API + inference</td><td class="r">-${rm(hostingRm, 2)} <span class="tiny">($${hostingUsd.toFixed(2)})</span></td></tr>
        <tr><td>ML inference (runs on users' devices)</td><td class="r">RM 0.00</td></tr>
        <tr><td><b>Net to shelters per 1,000 users / month</b></td><td class="r"><b>${rm(net)}</b></td></tr>
        <tr><td>Cost as share of funds raised</td><td class="r">${gross > 0 ? pct(hostingRm / gross, 2) : '-'}</td></tr>
      </table>`;
  };
  $$('#cm input', el).forEach(i => i.addEventListener('input', calc));
  calc();
  $('#reset', el).onclick = () => { if (confirm('Clear all simulated gifts, campaigns and pools in this browser?')) { S.resetDemo(); renderImpact(el, { pets }); toast('Demo data reset'); } };
}

// ---------------- how it works / model card ----------------
export function renderHow(el) {
  const M = S.meta();
  const n = M.metrics.need, a = M.metrics.appeal, r = M.metrics.ranking;
  el.innerHTML = `
    <h1>How PawPledge works</h1>
    <p class="muted" style="max-width:52em">Three small models do real work in the product. All were trained and validated in the public Kaggle notebook;
      the numbers below come from that notebook, using cross-validation that keeps each rescuer's listings in a single fold.</p>
    <div class="grid three" style="margin:18px 0">
      <div class="panel"><span class="chip warm">1 · Goal setting</span><h3 style="margin-top:10px">Care-need forecaster</h3>
        <p class="small">LightGBM on 14,993 PetFinder.my listings predicts the chance of each adoption-speed band. The expected wait sets how many days of care a campaign asks for, and the long-stay probability drives ranking and sponsor rules.</p>
        <dl class="kv small"><dt>Long-stay AUC</dt><dd>${n.auc_long.toFixed(3)} (baseline 0.5)</dd><dt>Quadratic kappa</dt><dd>${n.qwk.toFixed(3)}</dd>
        <dt>Care-days error</dt><dd>${n.mae_days.toFixed(1)} vs ${n.baseline_mae_days.toFixed(1)} days</dd><dt>Calibration error</dt><dd>${n.ece_long.toFixed(3)}</dd></dl></div>
      <div class="panel"><span class="chip brand">2 · Photo coach</span><h3 style="margin-top:10px">Appeal model</h3>
        <p class="small">A ${esc(a.teacher_name)} teacher learns photo appeal from 9,912 Pawpularity photos. It is distilled into a ${esc(a.student_name)} student that runs in the browser (${M.vision.size_mb} MB) and picks each campaign's cover photo.</p>
        <dl class="kv small"><dt>Teacher RMSE</dt><dd>${a.teacher_rmse.toFixed(2)}</dd><dt>In-browser RMSE</dt><dd>${a.student_rmse.toFixed(2)}</dd>
        <dt>Guess-the-mean</dt><dd>${a.baseline_rmse.toFixed(2)}</dd><dt>Picks better of 2 photos</dt><dd>${pct(a.pairwise_acc, 1)}</dd></dl></div>
      <div class="panel"><span class="chip gold">3 · Feed</span><h3 style="margin-top:10px">Need-aware ranking</h3>
        <p class="small">Thompson sampling learns which campaigns convert, weighted by long-stay risk, a boost for pets whose photos draw fewer views and a nudge for campaigns close to finishing. A simulation in the notebook compares it with sorting by appeal.</p>
        <table class="data"><tr><th>Simulated feed</th><th class="r">Funds</th><th class="r">To long-stayers</th></tr>
          ${r.table.map(t => `<tr><td class="small">${esc(t.policy.replace('PawPledge: ', 'PawPledge '))}</td><td class="r">${t.rel_funds != null ? pct(t.rel_funds) : '-'}</td><td class="r">${pct(t.long_share)}</td></tr>`).join('')}</table>
        <p class="tiny" style="margin-top:6px">Funds relative to sorting by appeal; synthetic donors, see notebook section 6. In the ablation, the finish nudge mattered most; the low-appeal boost had no measurable effect.</p></div>
    </div>
    <div class="grid two">
      <div class="panel">
        <h3>Forecaster ablation (rescuer-grouped 5-fold CV)</h3>
        <table class="data"><tr><th>Model</th><th class="r">QWK</th><th class="r">AUC 30+ d</th><th class="r">Days MAE</th></tr>
          ${n.ablation.map(x => `<tr><td>${esc(x.name)}</td><td class="r">${x.qwk.toFixed(3)}</td><td class="r">${x.auc_long.toFixed(3)}</td><td class="r">${x.mae_days.toFixed(1)}</td></tr>`).join('')}</table>
        <p class="tiny" style="margin-top:8px">The original 2019 competition's best scores (about 0.45 QWK) used random splits, where the same rescuer appears in train and test. Grouping by rescuer is stricter and matches how a new shelter would see the model.</p>
      </div>
      <div class="panel">
        <h3>Limitations we know about</h3>
        <ul class="small" style="padding-left:18px">
          ${M.limitations.map(l => `<li>${esc(l)}</li>`).join('')}
        </ul>
        <h3>Privacy &amp; cost</h3>
        <p class="small">Photos and form fields are processed by ONNX Runtime Web on the user's device. The site is static files plus a tiny payments API, so hosting stays in the free tier of common static hosts at hackathon scale.</p>
      </div>
    </div>
    <div class="panel" style="margin-top:18px">
      <h3>Default cost table (editable per shelter)</h3>
      <table class="data"><tr><th>Item</th><th class="r">Dog</th><th class="r">Cat</th></tr>
        <tr><td>Food per day (medium dog)</td><td class="r">${rm(M.costs.food_per_day.dog['2'], 2)}</td><td class="r">${rm(M.costs.food_per_day.cat, 2)}</td></tr>
        <tr><td>Shelter overhead per day</td><td class="r" colspan="2">${rm(M.costs.overhead_per_day, 2)}</td></tr>
        <tr><td>Core vaccinations</td><td class="r">${rm(M.costs.vaccination.dog)}</td><td class="r">${rm(M.costs.vaccination.cat)}</td></tr>
        <tr><td>Sterilisation (male / female)</td><td class="r">${rm(M.costs.sterilization.dog.m)} / ${rm(M.costs.sterilization.dog.f)}</td><td class="r">${rm(M.costs.sterilization.cat.m)} / ${rm(M.costs.sterilization.cat.f)}</td></tr>
        <tr><td>Deworming · vet check</td><td class="r" colspan="2">${rm(M.costs.deworming)} · ${rm(M.costs.vet_check)}</td></tr>
        <tr><td>Minor / serious treatment</td><td class="r" colspan="2">${rm(M.costs.minor_injury)} / ${rm(M.costs.serious_injury)}</td></tr></table>
      <p class="tiny" style="margin-top:8px">${esc(M.costs.note)}</p>
    </div>`;
}
