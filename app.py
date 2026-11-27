"""Run with python app.py, then open http://127.0.0.1:8000."""
import argparse
import json
import threading
import time
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import requests

from recommender import Catalog, MODEL_ID

ROOT = Path(__file__).resolve().parent
STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}


class SteamImages:
    def __init__(self):
        self.lock = threading.Lock()
        self.retry_after = 0.0

    @lru_cache(maxsize=2048)
    def _header(self, appid):
        response = requests.get(
            "https://store.steampowered.com/api/appdetails",
            params={"appids": appid, "l": "english"}, timeout=(2, 3),
        )
        response.raise_for_status()
        entry = response.json().get(str(appid), {})
        url = entry.get("data", {}).get("header_image") if entry.get("success") else None
        return url if isinstance(url, str) and url.startswith("https://") else None

    def lookup(self, appid):
        # Serialize upstream requests and temporarily back off after service failures.
        with self.lock:
            if time.monotonic() < self.retry_after:
                return None
            try:
                return self._header(appid)
            except (requests.RequestException, ValueError):
                self.retry_after = time.monotonic() + 30
                return None


class Handler(BaseHTTPRequestHandler):
    def send_bytes(self, status, content_type, body, cache="no-store"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def send_json(self, payload, status=200, cache="no-store"):
        self.send_bytes(status, "application/json; charset=utf-8",
                        json.dumps(payload, ensure_ascii=False).encode(), cache)

    def do_GET(self):
        request = urlsplit(self.path)
        if request.path in STATIC:
            filename, content_type = STATIC[request.path]
            self.send_bytes(200, content_type, (ROOT / "static" / filename).read_bytes())
            return

        params = parse_qs(request.query)
        catalog = self.server.catalog
        if request.path == "/api/search":
            self.send_json(catalog.search(params.get("q", [""])[0][:120]))
            return
        if request.path in {"/api/recommendations", "/api/image"}:
            raw_id = params.get("appid", [""])[0]
            if not raw_id.isascii() or not raw_id.isdecimal() or len(raw_id) > 10:
                self.send_json({"error": "AppID inválido."}, 400)
                return
            appid = int(raw_id)
            if appid not in catalog.index:
                self.send_json({"error": "Jogo fora do catálogo."}, 404)
                return
            if request.path == "/api/recommendations":
                self.send_json(catalog.recommendations(appid))
            else:
                url = self.server.images.lookup(appid)
                self.send_json({"url": url}, cache="public, max-age=86400" if url else "no-store")
            return
        self.send_json({"error": "Página não encontrada."}, 404)


def main():
    parser = argparse.ArgumentParser(description="Recomendador local de jogos Steam.")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    try:
        catalog = Catalog(ROOT / "data" / "steam.csv")
    except (OSError, ValueError) as error:
        parser.exit(1, f"SteamML: {error}\n")
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.catalog = catalog
        server.images = SteamImages()
        print(
            f"SteamML · {len(catalog.games):,} jogos · {MODEL_ID} · "
            f"http://127.0.0.1:{server.server_port}", flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
