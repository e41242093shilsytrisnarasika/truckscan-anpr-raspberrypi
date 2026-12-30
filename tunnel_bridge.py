import os
import re
import shutil
import subprocess
import threading
import time
import urllib.parse
import urllib.request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TUNNEL_FILE = os.path.join(BASE_DIR, "tunnel_url.txt")
HOSTINGER_API = "https://anpr.pbltifnganjuk.com/api.php"
TUNNEL_RE = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")

_lock = threading.Lock()
_current_url = ""
_started = False


def get_url():
    with _lock:
        return _current_url


def push_url(url):
    if not url:
        return False, "URL kosong"
    try:
        q = urllib.parse.urlencode({"action": "update_pi", "pi_url": url})
        req = urllib.request.Request(
            f"{HOSTINGER_API}?{q}",
            data=q.encode("utf-8"),
            headers={
                "Content-Type": "application/x-www-form-urlencoded",
                "User-Agent": "Mozilla/5.0 (X11; Linux aarch64) AppleWebKit/537.36 Chrome/124.0 Safari/537.36",
                "Accept": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=8.0) as resp:
            txt = resp.read().decode("utf-8", errors="ignore")
            ok = '"ok":true' in txt.replace(" ", "").lower()
            return ok, txt[:140]
    except Exception as e:
        return False, str(e)


def _tunnel_worker():
    global _current_url
    cf_bin = shutil.which("cloudflared") or "/usr/local/bin/cloudflared"
    if not os.path.exists(cf_bin):
        print("[ERROR] cloudflared tidak ditemukan di Raspberry Pi!", flush=True)
        return

    while True:
        try:
            proc = subprocess.Popen(
                [
                    cf_bin,
                    "tunnel",
                    "--url",
                    "http://127.0.0.1:5000",
                    "--protocol",
                    "http2",
                    "--no-autoupdate",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            for line in iter(proc.stdout.readline, ""):
                m = TUNNEL_RE.search(line)
                if m:
                    url = m.group(0).rstrip("/")
                    with _lock:
                        changed = (url != _current_url)
                        _current_url = url
                    try:
                        with open(TUNNEL_FILE, "w", encoding="utf-8") as f:
                            f.write(url)
                    except Exception:
                        pass
                    if changed:
                        ok, info = push_url(url)
                        print(f"[TUNNEL AKTIF] {url} | Hostinger sync={ok} ({info})", flush=True)
            proc.wait()
        except Exception as e:
            print(f"[TUNNEL] Restarting cloudflared: {e}", flush=True)
        time.sleep(3.0)


def _heartbeat_worker():
    while True:
        url = get_url()
        if url:
            push_url(url)
        time.sleep(12.0)


def start():
    global _started
    if _started:
        return
    _started = True
    threading.Thread(target=_tunnel_worker, daemon=True).start()
    threading.Thread(target=_heartbeat_worker, daemon=True).start()
