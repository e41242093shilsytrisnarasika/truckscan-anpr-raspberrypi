import atexit
import json
import re
import shutil
import subprocess
import threading
import time
import urllib.parse
import urllib.request

API_URL = "https://anpr.pbltifnganjuk.com/api.php"
WEB_URL = "https://anpr.pbltifnganjuk.com/"
TOKEN = "truckscan_pi_secret_2026"
URL_RE = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")

def _post_api(payload):
    data = urllib.parse.urlencode(payload).encode("utf-8")
    req = urllib.request.Request(
        API_URL,
        data=data,
        headers={"User-Agent": "Mozilla/5.0"}
    )
    with urllib.request.urlopen(req, timeout=10) as r:
        return r.read().decode("utf-8", errors="ignore")

def _verify_public_api(expected_url):
    req = urllib.request.Request(
        API_URL,
        headers={"User-Agent": "Mozilla/5.0"}
    )
    with urllib.request.urlopen(req, timeout=10) as r:
        data = json.loads(r.read().decode("utf-8", errors="ignore"))
        return data.get("pi_url", "").strip() == expected_url

def _sync_tunnel_url(url):
    for i in range(1, 15):
        try:
            res = _post_api({
                "action": "update_pi",
                "token": TOKEN,
                "pi_url": url
            })
            if '"ok":true' in res.replace(" ", ""):
                ok_db = _verify_public_api(url)
                st = "TERVERIFIKASI AKTIF" if ok_db else "TERKIRIM"
                print("\n" + "=" * 66, flush=True)
                print(f"[BUKTI TERHUBUNG] Website Utama : {WEB_URL}", flush=True)
                print(f"[TUNNEL CLOUDFLARE] Link Aktif  : {url}", flush=True)
                print(f"[DATABASE HOSTINGER] Status     : {st}", flush=True)
                print("=" * 66 + "\n", flush=True)
                return
        except Exception as e:
            print(f"[Hostinger] Menghubungkan ({i}/14): {e}", flush=True)
        time.sleep(2)

def start_hostinger_tunnel():
    cf = shutil.which("cloudflared") or "/usr/local/bin/cloudflared"
    proc = subprocess.Popen(
        [cf, "tunnel", "--url", "http://localhost:5000"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1
    )
    atexit.register(lambda: proc.poll() is None and proc.terminate())

    def _reader():
        synced = False
        for line in proc.stdout:
            if not synced:
                m = URL_RE.search(line)
                if m:
                    synced = True
                    _sync_tunnel_url(m.group(0))

    threading.Thread(target=_reader, daemon=True).start()

def push_plate(plat):
    p = str(plat).strip()[:15]
    if not p or p == "---":
        return

    def _worker():
        try:
            res = _post_api({
                "action": "sync_plate",
                "token": TOKEN,
                "plat_nomor": p
            })
            if '"ok":true' in res.replace(" ", ""):
                print(f"[HOSTINGER DB] Plat {p} tersimpan ke {WEB_URL}riwayat.php", flush=True)
        except Exception as e:
            print(f"[HOSTINGER DB ERROR] {p}: {e}", flush=True)

    threading.Thread(target=_worker, daemon=True).start()
