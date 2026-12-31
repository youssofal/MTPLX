// The dashboard's service worker. Two rules keep it honest:
//
// 1. Live data is never cached. Everything the page polls or streams —
//    /v1, /admin, /metrics, /health, /chat, /mtplx — goes straight to the
//    network. A cached snapshot of a running server is a lie.
// 2. The shell stays fresh. Navigations are network-first, so a new build
//    (new hashed asset names) is picked up on the next reload instead of
//    being stranded behind a stale index.html; the cache is only the
//    offline fallback. Hashed static assets are immutable and cached
//    first, which is what makes an offline reload instant.
//
// Served from the bundle root, so its scope covers exactly the SPA (the
// panel answers both at `/` and under `/dashboard/`).

const CACHE = "mtplx-dashboard-v1";

// Request paths that always mean live data. Matched on the first segment.
const LIVE_PREFIXES = ["/v1", "/admin", "/metrics", "/health", "/chat", "/mtplx"];

function isLive(url) {
  // Same-origin live paths; the panel may be mounted under /dashboard, so
  // the segment may sit behind that prefix.
  if (url.origin !== self.location.origin) return true;
  const path = url.pathname;
  return LIVE_PREFIXES.some((prefix) => {
    if (path.startsWith(prefix + "/") || path === prefix) return true;
    const mounted = "/dashboard" + prefix;
    return path.startsWith(mounted + "/") || path === mounted;
  });
}

self.addEventListener("install", (event) => {
  // The shell only: everything else arrives at runtime, on demand.
  event.waitUntil(
    caches.open(CACHE).then((cache) => cache.addAll(["./", "./index.html"])).catch(() => undefined)
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(keys.filter((key) => key !== CACHE).map((key) => caches.delete(key))))
      .then(() => self.clients.claim())
  );
});

self.addEventListener("fetch", (event) => {
  const request = event.request;
  if (request.method !== "GET") return;
  const url = new URL(request.url);
  if (isLive(url)) return; // Network only; the browser handles the response.

  if (request.mode === "navigate") {
    // Network-first shell: fresh build wins, cache catches an offline load.
    event.respondWith(
      fetch(request)
        .then((response) => {
          const copy = response.clone();
          caches.open(CACHE).then((cache) => cache.put("./index.html", copy)).catch(() => undefined);
          return response;
        })
        .catch(() => caches.match("./index.html").then((cached) => cached || Response.error()))
    );
    return;
  }

  // Static assets (hashed names, icons, manifest): cache-first, and a
  // successful network answer joins the cache for the next offline load.
  event.respondWith(
    caches.match(request).then((cached) => {
      if (cached) return cached;
      return fetch(request).then((response) => {
        if (response.ok && url.origin === self.location.origin) {
          const copy = response.clone();
          caches.open(CACHE).then((cache) => cache.put(request, copy)).catch(() => undefined);
        }
        return response;
      });
    })
  );
});