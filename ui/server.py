import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from mimetypes import guess_type
from pathlib import Path
from zipfile import ZipFile

UI = Path(__file__).parent


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, body, mime):
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            return self.send(self.server.page, "text/html; charset=utf-8")
        if self.path == "/style.css":
            return self.send((UI / "style.css").read_bytes(), "text/css; charset=utf-8")
        name = self.path.removeprefix("/art/")
        if self.path.startswith("/art/") and name in self.server.art.namelist():
            return self.send(self.server.art.read(name), guess_type(name)[0])
        self.send_error(404)

    def do_POST(self):
        if self.path != "/api/search":
            return self.send_error(404)
        body = self.rfile.read(int(self.headers["Content-Length"]))
        query = json.loads(body)["q"].strip()
        rows = self.server.engine.search(query)
        self.send(json.dumps({"results": rows}).encode(), "application/json")


def serve(engine, port=8765, open_browser=True):
    versions = sorted(engine.versions)
    n = len(versions)
    noun = {1: "патч", 2: "патча", 3: "патча", 4: "патча"}.get(n % 10, "патчей")
    if 11 <= n % 100 <= 14:
        noun = "патчей"
    label = f"{n} {noun} · {versions[0]}–{versions[-1]}"
    html = (UI / "index.html").read_text(encoding="utf-8")
    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server, ZipFile(UI / "patches.zip") as art:
        server.page = html.replace("{{COVERAGE}}", label).encode()
        server.engine = engine
        server.art = art
        url = f"http://127.0.0.1:{server.server_port}/"
        print(url, flush=True)
        if open_browser:
            webbrowser.open(url)
        server.serve_forever()
