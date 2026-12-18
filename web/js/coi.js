// Registers coi-sw.js when the host did not send cross-origin isolation headers, then reloads once so
// the page is served through it. Without isolation the app still works, with single-threaded inference.
(function () {
  if (window.crossOriginIsolated || !window.isSecureContext || !('serviceWorker' in navigator)) return;
  const KEY = 'pawpledge-coi-reload';
  navigator.serviceWorker.register('coi-sw.js').then(function (reg) {
    if (navigator.serviceWorker.controller) { sessionStorage.removeItem(KEY); return; }  // already served by it
    if (sessionStorage.getItem(KEY)) return;  // tried once this session; stay single-threaded
    sessionStorage.setItem(KEY, '1');
    const sw = reg.installing || reg.waiting || reg.active;
    if (!sw || sw.state === 'activated') { location.reload(); return; }
    sw.addEventListener('statechange', function () { if (sw.state === 'activated') location.reload(); });
  }).catch(function () { /* unsupported: single-threaded fallback */ });
})();
