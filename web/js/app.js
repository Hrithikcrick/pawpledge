import * as S from './store.js';
import { forecastSummary, buildBasket, fundedState, giftOptions } from './goal.js';
import { rankFeed, whyText } from './ranking.js';
import { esc, rm, pct, $, $$, toast, modal, ageText, distBars } from './util.js';
import { renderCreate } from './create.js';
import { renderSponsor, renderImpact, renderHow } from './pages.js';

const app = document.getElementById('app');
let M = null;

// ---------- hydrate: every pet gets forecast, basket and goal from the same code path ----------
export function hydrate(p) {
  const meta = S.meta();
  p.species = p.species || (Number(p.Type) === 2 ? 'cat' : 'dog');
  p.forecast = forecastSummary(p.probs, meta.class_days, meta.costs.cap_days);
  p.basketDef = buildBasket(p, p.forecast, meta.costs);
  p.goal = p.basketDef.total;
  p.basket = fundedState(p.basketDef, S.raised(p));
  return p;
}
function pets() { return S.campaigns().map(hydrate); }
export function breedName(id) { return M.breeds[id]?.name || (Number(id) === 307 ? 'Mixed breed' : 'Unknown breed'); }
export function stateName(id) { return M.states[id] || 'Malaysia'; }

// ---------- router ----------
const routes = {
  '': renderFeed,
  pet: renderPet,
  create: (el) => renderCreate(el, { hydrate, goPet: id => { location.hash = `#/pet/${id}`; } }),
  sponsor: (el) => renderSponsor(el, { pets }),
  impact: (el) => renderImpact(el, { pets }),
  how: (el) => renderHow(el),
};

async function route() {
  const [, name = '', arg] = location.hash.replace(/^#/, '').split('/');
  $$('#nav a').forEach(a => a.classList.toggle('active',
    a.dataset.route === (name || 'feed') || (name === 'pet' && a.dataset.route === 'feed')));
  window.scrollTo(0, 0);
  try {
    await (routes[name] || renderFeed)(app, arg);
  } catch (e) {
    console.error(e);
    app.innerHTML = `<div class="empty">Something went wrong: ${esc(e.message)}</div>`;
  }
}

// ---------- feed ----------
let filter = 'all';
function renderFeed(el) {
  const all = pets();
  const ranked = rankFeed(all, S.raised, S.events(), M.ranking);
  const shown = ranked.filter(r => {
    const p = r.pet;
    if (filter === 'dog' || filter === 'cat') return p.species === filter;
    if (filter === 'long') return p.forecast.p_long >= 0.5;
    if (filter === 'vet') return p.basket.some(i => i.medical && !i.funded);
    return true;
  });
  const totalRaised = all.reduce((s, p) => s + S.raised(p), 0);
  const funded = all.filter(p => S.raised(p) >= p.goal).length;
  const matched = S.pools().reduce((s, p) => s + p.spent, 0);

  el.innerHTML = `
    <section class="hero">
      <div>
        <span class="chip brand">Fundraising for rescues, priced at almost zero</span>
        <h1 style="margin-top:12px">Every rescue pet runs up a bill. Help pay it off.</h1>
        <p class="lead">PawPledge turns each pet's real care needs into a small, itemised goal: meals, vaccines, sterilisation.
          It shows you first the pets our model expects to wait longest, because the longer the wait, the bigger the bill.</p>
        <div class="row"><a class="btn warm" href="#feed">Find a pet to help</a><a class="btn ghost" href="#/create">I run a shelter</a></div>
      </div>
      <div class="stack">
        <div class="statstrip">
          <div class="stat"><b class="num">${rm(totalRaised)}</b><span>raised in this demo</span></div>
          <div class="stat"><b class="num">${funded}/${all.length}</b><span>pets fully funded</span></div>
          <div class="stat"><b class="num">${rm(matched)}</b><span>added by sponsors</span></div>
        </div>
        <div class="panel soft small">
          <b>How the order works.</b> A forecaster trained on 14,993 past PetFinder.my listings estimates how long each pet will wait.
          Pets with a long expected wait rise to the top, campaigns close to finishing get a nudge, and a fairness boost lifts pets whose photos draw fewer views.
          <a href="#/how">Details and accuracy</a>
        </div>
      </div>
    </section>
    <div class="spread" id="feed" style="margin-bottom:14px">
      <h2 style="margin:0">Pets who need you most</h2>
      <div class="filters" role="group" aria-label="Filter pets">
        ${[['all', 'All'], ['dog', 'Dogs'], ['cat', 'Cats'], ['long', 'Likely long stay'], ['vet', 'Needs vet care']]
          .map(([k, l]) => `<button data-f="${k}" class="${filter === k ? 'on' : ''}">${l}</button>`).join('')}
      </div>
    </div>
    <div class="grid cards">${shown.map(r => card(r)).join('') || '<div class="empty">No pets match this filter.</div>'}</div>`;

  $$('.filters button', el).forEach(b => b.onclick = () => { filter = b.dataset.f; renderFeed(el); });
  const seen = JSON.parse(sessionStorage.getItem('pp.seen') || '[]');
  shown.slice(0, 12).forEach(r => { if (!seen.includes(r.pet.id)) { S.logView(r.pet.id); seen.push(r.pet.id); } });
  sessionStorage.setItem('pp.seen', JSON.stringify(seen));
  const a = $('a[href="#feed"]', el);
  if (a) a.onclick = e => { e.preventDefault(); $('#feed').scrollIntoView({ behavior: 'smooth' }); };
}

function card(r) {
  const p = r.pet, raised = S.raised(p), frac = Math.min(1, raised / p.goal);
  const next = p.basket.find(i => !i.funded);
  const risk = p.forecast.risk;
  return `<a class="pet-card" href="#/pet/${esc(p.id)}">
    <div class="pet-photo"><img loading="lazy" src="${esc(p.photos[p.cover || 0])}" alt="Photo of ${esc(p.Name)}">
      <div class="badges">
        ${risk === 'High' ? '<span class="chip warm">Long-stay risk</span>' : ''}
        ${p.basket.some(i => i.medical && !i.funded) ? '<span class="chip">Vet care</span>' : ''}
        ${p.created ? '<span class="chip brand">New</span>' : ''}
      </div></div>
    <div class="pet-body">
      <div class="spread"><h3>${esc(p.Name || 'No name yet')}</h3><span class="tiny">${esc(stateName(p.State))}</span></div>
      <div class="pet-meta">${p.species === 'cat' ? 'Cat' : 'Dog'} · ${esc(ageText(p.Age))} · ${esc(breedName(p.Breed1))}${p.Quantity > 1 ? ` · group of ${p.Quantity}` : ''}</div>
      <div class="progress"><i style="width:${(frac * 100).toFixed(1)}%"></i></div>
      <div class="spread small"><b class="num">${rm(raised)} <span class="muted" style="font-weight:400">of ${rm(p.goal)}</span></b>
        <span class="muted">~${Math.round(p.forecast.expected_days)} day wait</span></div>
      ${next ? `<div class="need-line">Next: ${esc(next.label)} (${rm(next.amount - next.got)} to go)</div>` : '<div class="need-line">Fully funded. Thank you!</div>'}
      <div class="why">${esc(whyText(r))}</div>
    </div></a>`;
}

// ---------- pet campaign ----------
function renderPet(el, id) {
  const p0 = S.campaign(decodeURIComponent(id || ''));
  if (!p0) { el.innerHTML = '<div class="empty">This campaign was not found. <a href="#/">Back to all pets</a></div>'; return; }
  const p = hydrate(p0);
  const raised = S.raised(p), frac = Math.min(1, raised / p.goal);
  const gifts = giftOptions(p.basketDef);
  const match = S.eligiblePool(p, 10);
  const yn = v => ({ 1: 'Yes', 2: 'No', 3: 'Not sure' }[v] || '-');
  const health = { 1: 'Healthy', 2: 'Minor injury', 3: 'Serious injury' }[p.Health] || '-';
  const size = { 1: 'Small', 2: 'Medium', 3: 'Large', 4: 'Extra large' }[p.MaturitySize] || '-';
  const f = p.forecast;
  let mode = 'once', amount = gifts[1]?.amount || gifts[0].amount;

  el.innerHTML = `
    <p class="small"><a href="#/">&larr; All pets</a></p>
    <div class="grid two">
      <div class="stack">
        <div class="gallery"><img id="main-photo" src="${esc(p.photos[p.cover || 0])}" alt="Photo of ${esc(p.Name)}"></div>
        ${p.photos.length > 1 ? `<div class="thumbs">${p.photos.map((s, i) => `<img src="${esc(s)}" data-i="${i}" class="${i === (p.cover || 0) ? 'on' : ''}" alt="Photo ${i + 1}">`).join('')}</div>` : ''}
        <div class="panel">
          <h2>${esc(p.Name || 'No name yet')}</h2>
          <div class="row" style="margin-bottom:10px">
            <span class="chip">${p.species === 'cat' ? 'Cat' : 'Dog'}</span><span class="chip">${esc(ageText(p.Age))}</span>
            <span class="chip">${esc(breedName(p.Breed1))}</span><span class="chip">${esc(stateName(p.State))}</span>
          </div>
          <p class="story" style="white-space:pre-line">${esc(p.Description || 'The rescuer has not written a story yet.')}</p>
          <dl class="kv">
            <dt>Gender</dt><dd>${{ 1: 'Male', 2: 'Female', 3: 'Mixed group' }[p.Gender] || '-'}</dd>
            <dt>Size when grown</dt><dd>${size}</dd>
            <dt>Vaccinated</dt><dd>${yn(p.Vaccinated)}</dd><dt>Dewormed</dt><dd>${yn(p.Dewormed)}</dd>
            <dt>Sterilised</dt><dd>${yn(p.Sterilized)}</dd><dt>Health</dt><dd>${health}</dd>
            <dt>Adoption fee</dt><dd>${p.Fee ? rm(p.Fee) : 'Free'}</dd>
          </dl>
          <p class="tiny" style="margin-top:12px">Profile from the public PetFinder.my Kaggle dataset${p.created ? ' (created in this browser)' : ''}. Adopting? Contact the rescuer on PetFinder.my.</p>
        </div>
        <div class="panel">
          <h3>How we set this goal</h3>
          <p class="small muted">Our forecaster's estimate of how long ${esc(p.Name || 'this pet')} will wait for a home:</p>
          ${distBars(f.probs, M.class_labels)}
          <p class="small" style="margin-top:12px">Expected wait <b>~${Math.round(f.expected_days)} days</b>; a <b>${pct(f.p_long)}</b> chance of more than a month.
            We fund <b>${f.fund_days} days</b> of care (capped at ${M.costs.cap_days}) plus the vet items the profile says are missing.
            If ${esc(p.Name || 'the pet')} is adopted sooner, leftover funds go to the next pet in the same shelter.</p>
          <p class="tiny">The model separates long and short stays correctly ${Math.round(M.metrics.need.auc_long * 100)}% of the time (AUC ${M.metrics.need.auc_long.toFixed(2)}, rescuer-grouped CV). It is a budgeting aid, not a verdict on the pet. <a href="#/how">Model card</a></p>
        </div>
      </div>
      <div class="stack" style="position:sticky;top:80px;align-self:start">
        <div class="panel">
          <div class="spread"><b class="num" style="font-size:1.5rem">${rm(raised)}</b><span class="muted small">of ${rm(p.goal)} goal · ${S.donorsCount(p)} donors</span></div>
          <div class="progress big" style="margin:8px 0 14px"><i style="width:${(frac * 100).toFixed(1)}%"></i></div>
          ${match ? `<div class="match-banner" style="margin-bottom:14px"><span style="font-size:1.3rem" aria-hidden="true">&#x1F91D;</span><div><b>${esc(match.pool.name)}</b> adds ${pct(match.pool.ratio)} to your gift (${rm(match.pool.budget - match.pool.spent)} left in the pool).</div></div>` : ''}
          <div class="seg" role="tablist" style="margin-bottom:12px"><button data-m="once" class="on">Give once</button><button data-m="monthly">Monthly guardian</button></div>
          <div class="amounts" id="amounts">${gifts.map(g => `<button data-a="${g.amount}" title="${esc(g.label)}">${rm(g.amount)}</button>`).join('')}</div>
          <p class="small muted" id="gift-label" style="margin:8px 0"></p>
          <label class="field">Or enter an amount (RM)<input id="custom" type="number" min="1" max="5000" step="1" inputmode="numeric" placeholder="e.g. 25"></label>
          <button class="btn warm block" id="give" style="margin-top:12px">Give</button>
          <p class="tiny" style="margin-top:8px">Sandbox checkout. In production the money goes straight to the shelter's own payment account; PawPledge never holds funds.</p>
        </div>
        <div class="panel">
          <h3>What your gift pays for</h3>
          <table class="basket">${p.basket.map(i => `<tr>
            <td>${i.funded ? '<span class="chip ok">Funded</span>' : i.got > 0 ? `<span class="chip gold">${Math.round(100 * i.got / i.amount)}%</span>` : '<span class="chip">Open</span>'}</td>
            <td>${esc(i.label)}${i.detail ? `<div class="tiny">${esc(i.detail)}</div>` : ''}</td>
            <td class="price">${rm(i.amount)}</td></tr>`).join('')}
            <tr><td></td><td><b>Goal (rounded up)</b></td><td class="price"><b>${rm(p.goal)}</b></td></tr></table>
          <p class="tiny" style="margin-top:8px">Prices are editable shelter defaults (see How it works), not quotes.</p>
        </div>
        <button class="btn ghost" id="share">Share this campaign</button>
      </div>
    </div>`;

  $$('.thumbs img', el).forEach(t => t.onclick = () => {
    $('#main-photo', el).src = t.src;
    $$('.thumbs img', el).forEach(x => x.classList.toggle('on', x === t));
  });
  const setAmount = a => {
    amount = a;
    $$('#amounts button', el).forEach(b => b.classList.toggle('on', Number(b.dataset.a) === a));
    const g = gifts.find(x => x.amount === a);
    const days = a / p.basketDef.daily;
    $('#gift-label', el).textContent = g ? `${g.label}${mode === 'monthly' ? ', every month' : ''}.`
      : `Covers about ${days.toFixed(1)} days of care${mode === 'monthly' ? ' each month' : ''}.`;
    $('#give', el).textContent = `Give ${rm(a)}${mode === 'monthly' ? ' / month' : ''}`;
  };
  $$('#amounts button', el).forEach(b => b.onclick = () => { $('#custom', el).value = ''; setAmount(Number(b.dataset.a)); });
  $('#custom', el).oninput = e => { const v = Math.round(Number(e.target.value)); if (v > 0) setAmount(v); };
  $$('.seg button', el).forEach(b => b.onclick = () => {
    mode = b.dataset.m;
    $$('.seg button', el).forEach(x => x.classList.toggle('on', x === b));
    setAmount(amount);
  });
  setAmount(amount);
  $('#give', el).onclick = () => checkout(p, amount, mode, () => renderPet(el, id));
  $('#share', el).onclick = async () => {
    const text = `${p.Name || 'A rescue pet'} may wait ~${Math.round(f.expected_days)} days for a home. ${rm(Math.max(0, p.goal - raised))} still needed for food and vet care.`;
    const url = location.href;
    try {
      if (navigator.share) await navigator.share({ title: 'PawPledge', text, url });
      else { await navigator.clipboard.writeText(`${text} ${url}`); toast('Link and message copied'); }
    } catch { /* user cancelled */ }
  };
}

function checkout(p, amount, mode, done) {
  const m = S.eligiblePool(p, amount);
  modal(`
    <h2>Checkout <span class="chip gold" style="vertical-align:middle">Sandbox</span></h2>
    <p class="muted small">${rm(amount)}${mode === 'monthly' ? ' every month' : ''} for ${esc(p.Name || 'this pet')}${m ? `, plus ${rm(m.match, 2)} from ${esc(m.pool.name)}` : ''}.</p>
    <form id="co" class="stack" autocomplete="off">
      <label class="field">Name shown to the shelter <span class="hint">(optional)</span><input name="donor" maxlength="40" placeholder="Anonymous"></label>
      <label class="field">Message <span class="hint">(optional)</span><input name="msg" maxlength="120" placeholder="Get well soon!"></label>
      <div class="hp" aria-hidden="true"><label>Website<input name="website" tabindex="-1" autocomplete="off"></label></div>
      <fieldset style="border:1px solid var(--line);border-radius:9px;padding:10px 12px">
        <legend class="small muted">Pay with (simulated)</legend>
        <label class="small"><input type="radio" name="pm" value="fpx" checked> Online banking (FPX)</label><br>
        <label class="small"><input type="radio" name="pm" value="card"> Card</label><br>
        <label class="small"><input type="radio" name="pm" value="ewallet"> E-wallet</label>
      </fieldset>
      <div id="challenge"></div>
      <div id="co-err" class="callout warn" style="display:none"></div>
      <button class="btn warm block" type="submit">Confirm ${rm(amount)}</button>
      <p class="tiny">No real payment is taken. Production uses a licensed payment gateway, a bot check and server-side rate limits.</p>
    </form>`, (box, close) => {
    let challenged = false;
    $('#co', box).onsubmit = e => {
      e.preventDefault();
      const fd = new FormData(e.target);
      if (challenged && !$('#human', box)?.checked) return;
      const v = challenged ? { ok: true } : S.abuseCheck(amount, fd.get('website'));
      if (!v.ok && v.challenge) {
        challenged = true;
        $('#challenge', box).innerHTML = `<div class="callout warn">${esc(v.reason)}<br><label class="small"><input type="checkbox" id="human"> I'm a human (stand-in for a Turnstile/hCaptcha check)</label></div>`;
        return;
      }
      if (!v.ok) { const er = $('#co-err', box); er.style.display = 'block'; er.textContent = v.reason; return; }
      const mm = S.eligiblePool(p, amount);
      const d = { id: 'd' + Date.now(), petId: p.id, petName: p.Name, amount, kind: mode, ts: Date.now(),
        donor: String(fd.get('donor') || 'Anonymous').slice(0, 40), msg: String(fd.get('msg') || '').slice(0, 120),
        method: fd.get('pm'), matched: mm ? mm.match : 0, poolId: mm?.pool.id || null };
      S.recordDonation(d);
      if (mm) S.applyMatch(mm.pool.id, mm.match);
      box.innerHTML = `<h2>Thank you!</h2>
        <p>${rm(amount)}${d.matched ? ` + ${rm(d.matched, 2)} matched` : ''} is now on ${esc(p.Name || 'this pet')}'s tab.
        ${mode === 'monthly' ? 'You are now a monthly guardian (simulated subscription).' : ''}</p>
        <p class="small muted">Receipt ${esc(d.id)} · ${new Date(d.ts).toLocaleString()} · sandbox</p>
        <button class="btn block" id="ok">Done</button>`;
      $('#ok', box).onclick = () => { close(); done(); };
    };
  });
}

// ---------- boot ----------
(async () => {
  const { meta } = await S.loadStatic();
  M = meta;
  window.addEventListener('hashchange', route);
  route();
})();
