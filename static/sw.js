const CACHE_NAME = "ehon-shell-v3";
const SHELL = [
  "/static/app.html",
  "/static/app/app.css",
  "/static/app/core.js",
  "/static/app/main.js",
  "/static/app/talk.js",
  "/static/app/kami.js",
  "/static/app/tales.js",
  "/static/terms.html",
  "/static/privacy.html",
  "/static/beta-guide.html",
  "/static/legal.css",
  "/static/manifest.webmanifest",
  "/static/app-icon.svg",
  "/static/app-icon-192.png",
  "/static/app-icon-512.png"
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(SHELL))
  );
  self.skipWaiting();
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys().then((keys) => Promise.all(
      keys.filter((key) => key !== CACHE_NAME).map((key) => caches.delete(key))
    ))
  );
  self.clients.claim();
});

self.addEventListener("fetch", (event) => {
  const request = event.request;
  if (request.method !== "GET") return;
  const url = new URL(request.url);
  if (url.origin !== self.location.origin) return;

  // Never cache private APIs, uploaded images, or generated family audio.
  if (
    url.pathname.startsWith("/api/")
    || url.pathname.startsWith("/static/audio/")
  ) {
    return;
  }

  if (!SHELL.includes(url.pathname)) return;
  event.respondWith(
    fetch(request)
      .then((response) => {
        const copy = response.clone();
        caches.open(CACHE_NAME).then((cache) => cache.put(request, copy));
        return response;
      })
      .catch(() => caches.match(request))
  );
});
