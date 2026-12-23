"""Local-only tender finder. Start with python3 app.py [--demo] [--open]."""
import argparse
import csv
import io
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from gemini import ApiError
from notices import ROOT, fetch, normalize, prepare, today
from search import overview, run

# 例文は、サーバーなしで開いたとき（公開ページ）と同じファイルを使う。
DEMO = json.loads((ROOT / "demo" / "config.json").read_text(encoding="utf8"))
EXAMPLES = DEMO["examples"]
busy = threading.Lock()


def get_key():
    key = os.getenv("GEMINI_API_KEY", "").strip()
    path = ROOT / ".env"
    if not key and path.is_file():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "GEMINI_API_KEY":
                return value.strip().strip("\"'")
    return key


def csv_cell(value):
    text = str(value)
    if normalize(text).lstrip("\ufeff \t\r\n").startswith(("=", "+", "-", "@")):
        return "'" + text
    return text


def to_csv(rows):
    output = io.StringIO(newline="")
    writer = csv.writer(output, quoting=csv.QUOTE_ALL)
    for row in rows:
        writer.writerow(csv_cell(v) for v in row)
    return output.getvalue().encode("utf-8-sig")


def demo_data(name):
    if name not in DEMO["demos"]:
        raise ValueError()
    return json.loads((ROOT / "demo" / (name + ".json")).read_text(encoding="utf8"))


def replay(data, send):
    send("start", data["start"])
    hits = {c["id"]: [c["score"], c["original"][:90]] for c in data["cards"]}
    for i in range(0, len(data["order"]), 15):
        for idx in data["order"][i:i + 15]:
            send("read", [idx, *hits.get(idx, [0])])
        time.sleep(.046)
    send("detail", list(hits))
    for card in data["cards"]:
        time.sleep(.32)
        send("card", card)
    send("done", data["done"])


def event(name, value):
    content = json.dumps(value, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    return f"event: {name}\ndata: {content}\n\n".encode("utf8")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def allowed(self):
        host = "127.0.0.1:" + str(self.server.server_port)
        return self.headers.get("Host") == host and self.headers.get("Origin", "http://" + host) == "http://" + host

    def headers_for(self, mime, length=None, status=200):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'")
        if length is not None:
            self.send_header("Content-Length", str(length))
        self.end_headers()

    def reply(self, data, mime="application/json; charset=utf-8", status=200):
        if not isinstance(data, bytes):
            data = json.dumps(data, ensure_ascii=False).encode("utf8")
        self.headers_for(mime, len(data), status)
        self.wfile.write(data)

    def do_GET(self):
        if not self.allowed():
            text = f"http://127.0.0.1:{self.server.server_port}/ を開いてください。"
            return self.reply(text.encode("utf8"), "text/plain; charset=utf-8", 403)
        if self.path == "/":
            return self.reply((ROOT / "index.html").read_bytes(), "text/html; charset=utf-8")
        if self.path == "/config":
            return self.reply(dict(demo=self.server.demo, examples=EXAMPLES, demos=DEMO["demos"],
                                   ready=self.server.demo or bool(get_key())))
        self.reply({}, status=404)

    def do_POST(self):
        if not self.allowed() or self.headers.get_content_type() != "application/json":
            return self.reply({}, status=403)
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 2000000:
                raise ValueError()
            req = json.loads(self.rfile.read(size))
            if self.path == "/csv":
                return self.reply(to_csv(req["rows"]), "text/csv; charset=utf-8")
            if self.path not in ("/search", "/list"):
                return self.reply({}, status=404)
            profile = {k: normalize(req.get(k)) for k in ("company", "location", "license")}
            if self.path == "/search" and not 1 <= len(profile["company"]) <= 500:
                raise ValueError()
        except (ValueError, TypeError, KeyError, AttributeError):
            return self.reply({}, status=400)
        if not busy.acquire(False):
            return self.reply({}, status=409)
        try:
            self.headers_for("text/event-stream; charset=utf-8")
            self.dispatch(req, profile)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except ApiError as exc:
            self.emit("error", f"Gemini API に接続できません（{exc.status}）。キーと利用枠を確認してください。")
        except Exception:
            self.emit("error", "データを読み込めませんでした。接続と保存先を確認して再度お試しください。")
        finally:
            busy.release()

    def emit(self, name, payload):
        self.wfile.write(event(name, payload))
        self.wfile.flush()

    def dispatch(self, req, profile):
        if self.server.demo:
            data = demo_data(req.get("example", "event"))
            if self.path == "/list":
                return self.emit("start", data["start"])
            return replay(data, self.emit)
        day = today()
        key = get_key()
        if self.path == "/search" and not key:
            return self.emit("error", "Gemini API キーを設定してください。")
        construction = req.get("construction") is True
        refresh = req.get("refresh") is True
        cached = getattr(self.server, "cached", None)
        if refresh or not cached or cached[0] != day:
            rows = fetch(day, lambda n, total: self.emit("fetch", [n, total]), refresh)
            self.server.cached = (day, rows, {})
        _, source, prepared = self.server.cached
        if construction not in prepared:
            prepared[construction] = prepare(source, construction)
        rows = prepared[construction]
        if self.path == "/list":
            return self.emit("start", overview(rows, day))
        run(key, rows, profile, day, self.emit)


class LocalServer(ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        # Do not log untrusted input or upstream errors.
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--open", action="store_true")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    with LocalServer(("127.0.0.1", args.port), Handler) as server:
        server.demo = args.demo
        url = f"http://127.0.0.1:{server.server_port}/"
        print(url, flush=True)
        if args.open:
            import webbrowser
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
