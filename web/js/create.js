// Shelter campaign builder: photo coach + live care-need forecast, entirely in the browser.
import * as S from './store.js';
import { loadVision, fileToBitmap, analyse, tipsFor } from './vision.js';
import { loadForecaster, buildFeatures, predictProba } from './forecaster.js';
import { forecastSummary, buildBasket } from './goal.js';
import { esc, rm, pct, $, $$, toast, distBars } from './util.js';

const MAX_PHOTOS = 6;
let photos = [];      // {name, url, bitmap, res}
let cover = 0;
let form = null;

function defaults() {
  return { Name: '', Type: 2, Age: 3, Breed1: 266, Breed2: 0, Gender: 1, Color1: 1, Color2: 0, Color3: 0,
    MaturitySize: 2, FurLength: 1, Vaccinated: 2, Dewormed: 2, Sterilized: 2, Health: 1, Quantity: 1,
    Fee: 0, State: 41326, VideoAmt: 0, Description: '', rescuer_listings: 5 };
}

function opts(list, sel) {
  return list.map(([v, l]) => `<option value="${esc(v)}" ${String(v) === String(sel) ? 'selected' : ''}>${esc(l)}</option>`).join('');
}

export async function renderCreate(el) {
  const M = S.meta();
  form = form || defaults();
  const breedsFor = t => Object.entries(M.breeds).filter(([, b]) => b.type === Number(t))
    .sort((a, b) => a[1].name.localeCompare(b[1].name)).map(([id, b]) => [id, b.name]);
  const colors = [[0, 'None'], ...Object.entries(M.colors)];
  const states = Object.entries(M.states).sort((a, b) => a[1].localeCompare(b[1]));
  const ynn = [[1, 'Yes'], [2, 'No'], [3, 'Not sure']];

  el.innerHTML = `
    <div class="spread" style="margin-bottom:6px"><h1 style="margin:0">Start a campaign</h1>
      <span class="chip brand">Runs on your device · photos are never uploaded</span></div>
    <p class="muted" style="max-width:52em">Add photos and a few details. PawPledge picks your strongest cover photo, forecasts how long this pet is likely to wait,
      and turns that into an itemised goal donors can understand. Takes about a minute.</p>
    <div class="grid two" style="margin-top:18px">
      <div class="stack">
        <div class="panel">
          <div class="spread"><h3 style="margin:0">1. Photos</h3><button class="btn ghost small" id="samples">Try sample photos</button></div>
          <p class="small muted" id="vstatus">The photo model (${M.vision.size_mb} MB) loads when you add your first photo.</p>
          <label class="drop" id="drop">
            <input type="file" id="files" accept="image/*" multiple hidden>
            <b>Drop photos here or click to choose</b><div class="small muted">Up to ${MAX_PHOTOS} JPG/PNG/WebP photos</div>
          </label>
          <div class="coach-grid" id="coach"></div>
          <p class="tiny" style="margin-top:10px">Appeal is a 0-100 score from a model trained on 9,912 PetFinder.my photos and their page-view-based Pawpularity.
            It is most useful for comparing your own photos (CV RMSE ${M.metrics.appeal.student_rmse.toFixed(1)} vs ${M.metrics.appeal.baseline_rmse.toFixed(1)} for guessing the average).</p>
        </div>
        <div class="panel">
          <h3>2. About the pet</h3>
          <form id="pf" class="form-grid" autocomplete="off">
            <label class="field span2">Name<input name="Name" maxlength="40" value="${esc(form.Name)}" placeholder="e.g. Milo"></label>
            <label class="field">Species<select name="Type">${opts([[1, 'Dog'], [2, 'Cat']], form.Type)}</select></label>
            <label class="field">Age (months)<input name="Age" type="number" min="0" max="255" value="${esc(form.Age)}"></label>
            <label class="field span2">Breed<select name="Breed1">${opts(breedsFor(form.Type), form.Breed1)}</select></label>
            <label class="field">Gender<select name="Gender">${opts([[1, 'Male'], [2, 'Female'], [3, 'Mixed group']], form.Gender)}</select></label>
            <label class="field">Main colour<select name="Color1">${opts(colors.slice(1), form.Color1)}</select></label>
            <label class="field">Second colour<select name="Color2">${opts(colors, form.Color2)}</select></label>
            <label class="field">Size when grown<select name="MaturitySize">${opts([[1, 'Small'], [2, 'Medium'], [3, 'Large'], [4, 'Extra large']], form.MaturitySize)}</select></label>
            <label class="field">Fur length<select name="FurLength">${opts([[1, 'Short'], [2, 'Medium'], [3, 'Long']], form.FurLength)}</select></label>
            <label class="field">Vaccinated<select name="Vaccinated">${opts(ynn, form.Vaccinated)}</select></label>
            <label class="field">Dewormed<select name="Dewormed">${opts(ynn, form.Dewormed)}</select></label>
            <label class="field">Sterilised<select name="Sterilized">${opts(ynn, form.Sterilized)}</select></label>
            <label class="field">Health<select name="Health">${opts([[1, 'Healthy'], [2, 'Minor injury'], [3, 'Serious injury']], form.Health)}</select></label>
            <label class="field">How many pets<input name="Quantity" type="number" min="1" max="20" value="${esc(form.Quantity)}"></label>
            <label class="field">Adoption fee (RM)<input name="Fee" type="number" min="0" max="3000" value="${esc(form.Fee)}"></label>
            <label class="field">State<select name="State">${opts(states, form.State)}</select></label>
            <label class="field span2">Pets your shelter has listed so far <span class="hint">(from your account)</span><input name="rescuer_listings" type="number" min="1" max="500" value="${esc(form.rescuer_listings)}"></label>
            <label class="field span3">Story<textarea name="Description" maxlength="3000" placeholder="Personality, how they were rescued, what home suits them...">${esc(form.Description)}</textarea></label>
          </form>
        </div>
      </div>
      <div class="stack" style="position:sticky;top:80px;align-self:start">
        <div class="panel" id="fc"></div>
        <button class="btn warm block" id="publish">3. Publish campaign</button>
        <p class="tiny">Publishing saves the campaign in this browser (demo). In production it goes to the shelter's PawPledge page and can be embedded on its PetFinder.my listing.</p>
      </div>
    </div>`;

  const pf = $('#pf', el);
  pf.addEventListener('input', e => {
    const t = e.target;
    form[t.name] = t.tagName === 'TEXTAREA' || t.name === 'Name' ? t.value : Number(t.value);
    if (t.name === 'Type') {
      const list = breedsFor(form.Type);
      form.Breed1 = Number(form.Type) === 2 ? 266 : 307;
      pf.Breed1.innerHTML = opts(list, form.Breed1);
    }
    update();
  });

  const files = $('#files', el), drop = $('#drop', el);
  files.onchange = () => addFiles([...files.files]);
  drop.addEventListener('dragover', e => { e.preventDefault(); drop.classList.add('over'); });
  drop.addEventListener('dragleave', () => drop.classList.remove('over'));
  drop.addEventListener('drop', e => { e.preventDefault(); drop.classList.remove('over'); addFiles([...e.dataTransfer.files]); });
  $('#samples', el).onclick = async () => {
    const blobs = await Promise.all(M.samples.map(async s => {
      const b = await fetch(s.url).then(r => r.blob());
      return new File([b], s.url.split('/').pop(), { type: b.type || 'image/jpeg' });
    }));
    const s0 = M.samples[0];
    Object.assign(form, s0.form);
    renderCreate(el).then(() => addFiles(blobs));
  };
  $('#publish', el).onclick = () => publish();

  await loadForecaster(M.forecaster_url);
  renderCoach();
  update();

  async function addFiles(list) {
    const imgs = list.filter(f => f.type.startsWith('image/')).slice(0, MAX_PHOTOS - photos.length);
    if (!imgs.length) { toast(photos.length >= MAX_PHOTOS ? `Up to ${MAX_PHOTOS} photos` : 'Please choose image files'); return; }
    const status = $('#vstatus', el);
    try {
      await loadVision(M.vision, s => { status.innerHTML = `<span class="spinner"></span> ${esc(s)}`; });
    } catch (e) {
      status.textContent = 'Could not load the photo model in this browser: ' + e.message;
      return;
    }
    for (const f of imgs) {
      const item = { name: f.name, url: URL.createObjectURL(f), bitmap: null, res: null };
      photos.push(item);
      renderCoach();
      try {
        item.bitmap = await fileToBitmap(f);
        item.res = await analyse(item.bitmap);
      } catch (e) {
        item.error = 'Could not read this image';
      }
      status.textContent = `Analysed ${photos.filter(p => p.res).length} photo(s) on this device in ${Math.round(item.res?.ms ?? 0)} ms each.`;
      pickBest();
      renderCoach();
      update();
    }
  }

  function pickBest() {
    let best = -1, bi = 0;
    photos.forEach((p, i) => { if (p.res && p.res.appeal > best) { best = p.res.appeal; bi = i; } });
    cover = bi;
  }

  function renderCoach() {
    const box = $('#coach', el);
    if (!box) return;
    const mean = M.metrics.appeal.mean;
    box.innerHTML = photos.map((p, i) => {
      const r = p.res;
      const tips = r ? tipsFor(r) : [];
      return `<div class="coach-item ${i === cover && r ? 'best' : ''}">
        <img src="${esc(p.url)}" alt="">
        ${i === cover && r ? '<span class="chip brand crown">Best cover</span>' : ''}
        <button class="rm" data-i="${i}" title="Remove photo" aria-label="Remove photo">&times;</button>
        <div class="cb">${p.error ? esc(p.error) : r ? `<div class="spread"><span class="score">${Math.round(r.appeal)}</span>
          <span class="tiny">${r.appeal >= mean ? '+' : ''}${Math.round(r.appeal - mean)} vs avg</span></div>
          ${tips.map(t => `<div class="tip">&#x2022; ${esc(t)}</div>`).join('') || '<div class="tip">Looks good</div>'}
          ${i !== cover ? `<button class="btn ghost small" data-cover="${i}" style="margin-top:6px">Use as cover</button>` : ''}`
          : '<span class="spinner"></span> analysing'}</div></div>`;
    }).join('');
    $$('.rm', box).forEach(b => b.onclick = () => { photos.splice(Number(b.dataset.i), 1); pickBest(); renderCoach(); update(); });
    $$('[data-cover]', box).forEach(b => b.onclick = () => { cover = Number(b.dataset.cover); renderCoach(); update(); });
  }

  function current() {
    const pet = { ...form, Breed2: 0, Color3: 0, VideoAmt: 0, PhotoAmt: photos.length };
    pet.species = Number(pet.Type) === 2 ? 'cat' : 'dog';
    const v = photos[cover]?.res || null;
    const x = buildFeatures(pet, v, form.rescuer_listings);
    pet.probs = predictProba(x);
    pet.appeal = v ? v.appeal : null;
    pet.forecast = forecastSummary(pet.probs, M.class_days, M.costs.cap_days);
    pet.basketDef = buildBasket(pet, pet.forecast, M.costs);
    return pet;
  }

  function update() {
    const fc = $('#fc', el);
    if (!fc) return;
    const p = current(), f = p.forecast;
    fc.innerHTML = `
      <h3>Live forecast &amp; goal</h3>
      ${photos.some(x => x.res) ? '' : '<div class="callout" style="margin-bottom:10px">Add a photo to refine the forecast: the model also looks at the cover photo.</div>'}
      <p class="small muted" style="margin-bottom:2px">How long ${esc(p.Name || 'this pet')} is likely to wait for a home</p>
      ${distBars(f.probs, M.class_labels)}
      <div class="row" style="margin:14px 0 6px">
        <span class="chip ${f.risk === 'High' ? 'warm' : f.risk === 'Medium' ? 'gold' : 'ok'}">${f.risk} long-stay risk</span>
        <span class="chip">~${Math.round(f.expected_days)} day expected wait</span>
        <span class="chip">${pct(f.p_long)} chance of 30+ days</span>
      </div>
      <table class="basket">${p.basketDef.items.map(i => `<tr><td>${esc(i.label)}</td><td class="price">${rm(i.amount)}</td></tr>`).join('')}
        <tr><td><b>Campaign goal</b></td><td class="price"><b>${rm(p.basketDef.total)}</b></td></tr></table>
      ${tipsForm(p).map(t => `<div class="callout warn small" style="margin-top:8px">${esc(t)}</div>`).join('')}`;
  }

  // Correlations measured on the 14,993 training listings (need_final.py), not causal claims.
  function tipsForm(p) {
    const t = [], T = M.metrics.need.tips;
    const words = String(p.Description || '').trim().split(/\s+/).filter(Boolean).length;
    // only surface a tip when the measured gap is at least 3 percentage points
    if (words < 40 && T.long_rate_short_story - T.long_rate_long_story >= 0.03)
      t.push(`In past listings, ${pct(T.long_rate_short_story)} of pets with stories under 40 words waited over a month, vs ${pct(T.long_rate_long_story)} with longer stories. This story has ${words} words.`);
    if (photos.length < 3 && T.long_rate_lt3_photos - T.long_rate_ge3_photos >= 0.03)
      t.push(`${pct(T.long_rate_lt3_photos)} of past listings with fewer than 3 photos waited over a month, vs ${pct(T.long_rate_ge3_photos)} with 3 or more.`);
    return t;
  }

  async function publish() {
    if (!photos.some(p => p.res)) { toast('Add at least one photo first'); return; }
    if (!String(form.Name).trim()) { toast('Give the pet a name'); pf.Name.focus(); return; }
    const p = current();
    const order = [cover, ...photos.map((_, i) => i).filter(i => i !== cover)].slice(0, 3);
    const dataUrls = order.map(i => downscale(photos[i].bitmap, 640)).filter(Boolean);
    const pet = {
      id: 'own-' + Date.now().toString(36), created: true, ...form, Breed2: 0, Color3: 0, VideoAmt: 0,
      PhotoAmt: photos.length, photos: dataUrls, cover: 0, appeal: p.appeal, probs: p.probs,
      seed_raised: 0, seed_donors: 0,
    };
    try { S.addCampaign(pet); } catch { toast('Browser storage is full: remove a demo campaign first'); return; }
    photos = []; cover = 0; form = null;
    toast('Campaign published');
    location.hash = `#/pet/${pet.id}`;
  }
}

function downscale(bitmap, max) {
  if (!bitmap) return null;
  const s = Math.min(1, max / Math.max(bitmap.width, bitmap.height));
  const c = document.createElement('canvas');
  c.width = Math.round(bitmap.width * s); c.height = Math.round(bitmap.height * s);
  c.getContext('2d').drawImage(bitmap, 0, 0, c.width, c.height);
  return c.toDataURL('image/jpeg', 0.8);
}
