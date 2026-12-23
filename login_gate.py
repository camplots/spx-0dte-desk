# login_gate.py -- password page in front of autofeed.py for browsers that never show the Basic-auth box. Env: DESK_PASSWORD, DESK_USER (desk), DESK_UPSTREAM, GATE_PORT (8080)
import base64, hashlib, hmac, os, threading, time, urllib.error, urllib.parse, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PW = os.environ["DESK_PASSWORD"]; USER = os.getenv("DESK_USER", "desk"); UP = os.environ["DESK_UPSTREAM"]
TOKEN = hmac.new(hashlib.sha256(PW.encode()).digest(), b"desk-session", hashlib.sha256).hexdigest()
SLOW = threading.Lock()
BASIC = "Basic " + base64.b64encode(f"{USER}:{PW}".encode()).decode()
FORM = """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SPX 0DTE desk</title>
<style>body{{font-family:system-ui,sans-serif;background:#0d1117;color:#e6edf3;display:grid;place-items:center;min-height:90vh;margin:0}}
form{{display:grid;gap:12px;width:min(320px,90vw)}}input,button{{font-size:18px;padding:12px;border-radius:8px;border:1px solid #30363d;background:#161b22;color:#e6edf3}}
button{{background:#238636;border:0}}p{{color:#f85149;margin:0}}</style>
<form method="post" action="/login"><h2>SPX 0DTE desk</h2>{err}<label for="pw">Desk password</label><input id="pw" type="password" name="password" placeholder="Desk password" autofocus data-testid="desk-password-input">
<button type="submit" data-testid="desk-login-button">Open desk</button></form>"""

class Gate(BaseHTTPRequestHandler):
    def _authed(self):
        if os.getenv("DESK_PUBLIC") == "yes": return True
        for part in self.headers.get("Cookie", "").split(";"):
            k, _, v = part.strip().partition("=")
            if k == "desk_session" and hmac.compare_digest(v, TOKEN): return True
        return False

    def _send(self, code, body=b"", headers=()):
        self.send_response(code)
        for k, v in headers: self.send_header(k, v)
        self.send_header("Content-Length", str(len(body))); self.end_headers()
        if self.command != "HEAD": self.wfile.write(body)

    def _form(self, err=""):
        self._send(200, FORM.format(err=err).encode(), [("Content-Type", "text/html; charset=utf-8"), ("Cache-Control", "no-store")])

    def do_GET(self):
        if self.path.startswith("/login"): return self._form()
        if not self._authed(): return self._send(303, headers=[("Location", "/login")])
        req = urllib.request.Request(UP + self.path, headers={"Authorization": BASIC})
        try:
            with urllib.request.urlopen(req, timeout=60) as r: code, body, ctype = r.status, r.read(), r.headers.get("Content-Type", "text/html")
        except urllib.error.HTTPError as e: code, body, ctype = e.code, e.read(), "text/plain"
        except Exception: code, body, ctype = 502, b"Desk is starting, try again in a minute.", "text/plain"
        self._send(code, body, [("Content-Type", ctype), ("Cache-Control", "no-store")])

    do_HEAD = do_GET

    def do_POST(self):
        if not self.path.startswith("/login"): return self._send(404)
        try: data = urllib.parse.parse_qs(self.rfile.read(min(int(self.headers.get("Content-Length") or 0), 4096)).decode())
        except ValueError: return self._send(400)
        if hmac.compare_digest(data.get("password", [""])[0].encode(), PW.encode()):
            return self._send(303, headers=[("Location", "/"), ("Set-Cookie", f"desk_session={TOKEN}; Path=/; Max-Age=2592000; HttpOnly; Secure; SameSite=Lax")])
        
        with SLOW: time.sleep(2)
        self._form('<p data-testid="desk-login-error">Wrong password</p>')

if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", int(os.getenv("GATE_PORT", "8080"))), Gate).serve_forever()
