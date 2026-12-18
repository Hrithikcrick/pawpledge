export const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
export const rm = (n, dp = 0) => 'RM ' + Number(n).toLocaleString('en-MY', { minimumFractionDigits: dp, maximumFractionDigits: dp });
export const pct = (x, dp = 0) => (100 * x).toFixed(dp) + '%';
export const $ = (sel, root = document) => root.querySelector(sel);
export const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

export function toast(msg, ms = 2600) {
  const t = document.createElement('div');
  t.className = 'toast';
  t.textContent = msg;
  document.body.appendChild(t);
  setTimeout(() => t.remove(), ms);
}

export function modal(html, onMount) {
  const back = document.createElement('div');
  back.className = 'modal-back';
  back.innerHTML = `<div class="modal" role="dialog" aria-modal="true">${html}</div>`;
  const close = () => { back.remove(); document.removeEventListener('keydown', onKey); };
  const onKey = e => { if (e.key === 'Escape') close(); };
  back.addEventListener('click', e => { if (e.target === back) close(); });
  document.addEventListener('keydown', onKey);
  document.body.appendChild(back);
  onMount?.(back.firstElementChild, close);
  return close;
}

export function mulberry32(a) {
  return function () {
    a |= 0; a = a + 0x6D2B79F5 | 0;
    let t = Math.imul(a ^ a >>> 15, 1 | a);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
    return ((t ^ t >>> 14) >>> 0) / 4294967296;
  };
}

export function ageText(months) {
  const m = Number(months);
  if (m < 12) return `${m} month${m === 1 ? '' : 's'}`;
  const y = Math.floor(m / 12), r = m % 12;
  return r ? `${y} yr ${r} mo` : `${y} year${y === 1 ? '' : 's'}`;
}

export function distBars(probs, labels, hiFrom = 3) {
  const max = Math.max(...probs, 0.01);
  return `<div class="dist">${probs.map((p, i) =>
    `<div class="bar ${i >= hiFrom ? 'hi' : ''}" style="height:${Math.max(3, 100 * p / max)}%"><b>${Math.round(p * 100)}%</b></div>`).join('')}</div>
    <div class="dist-labels">${labels.map(l => `<span>${esc(l)}</span>`).join('')}</div>`;
}
