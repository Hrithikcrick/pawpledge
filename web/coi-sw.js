// Cross-origin isolation for static hosts that cannot set response headers (for example GitHub Pages).
// ONNX Runtime Web needs SharedArrayBuffer for multithreaded WASM, and browsers only allow that when the
// page is served with COOP/COEP headers. This service worker re-serves this site's own responses with
// those headers. Hosts that can set headers (see _headers) do not need it, and the app falls back to a
// single thread whenever isolation is unavailable. MIT licence, part of PawPledge.
self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', (e) => e.waitUntil(self.clients.claim()));

self.addEventListener('fetch', (e) => {
  const req = e.request;
  if (req.cache === 'only-if-cached' && req.mode !== 'same-origin') return;
  if (new URL(req.url).origin !== self.location.origin) return;  // the app loads nothing cross-origin
  e.respondWith(fetch(req).then((res) => {
    if (res.status === 0 || res.type === 'opaque') return res;
    const h = new Headers(res.headers);
    h.set('Cross-Origin-Embedder-Policy', 'require-corp');
    h.set('Cross-Origin-Opener-Policy', 'same-origin');
    h.set('Cross-Origin-Resource-Policy', 'same-origin');
    return new Response(res.body, { status: res.status, statusText: res.statusText, headers: h });
  }));
});
