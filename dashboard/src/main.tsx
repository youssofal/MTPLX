import React from "react";
import ReactDOM from "react-dom/client";
import App from "./App";
import "./styles/index.css";

const root = document.getElementById("root");
if (!root) {
  throw new Error("MTPLX dashboard mount point #root is missing from index.html");
}

ReactDOM.createRoot(root).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
);

// The service worker lives next to the bundle (relative to the page, so it
// resolves the same at `/` and under `/dashboard/`), and only in production:
// the dev server's hot reload and a cached shell do not mix.
if (import.meta.env.PROD && "serviceWorker" in navigator) {
  window.addEventListener("load", () => {
    navigator.serviceWorker
      .register(new URL("sw.js", document.baseURI).href)
      .catch(() => undefined);
  });
}
