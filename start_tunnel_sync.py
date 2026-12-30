import re, shutil, subprocess, time, urllib.parse, urllib.request

URL_RE = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")

def push_url(url):
    data = urllib.parse.urlencode({
        "action": "update_pi",
        "token": "truckscan_pi_secret_2026",
        "pi_url": url
    }).encode("utf-8")
    for i in range(1, 15):
        try:
            req = urllib.request.Request(
                "https://anpr.pbltifnganjuk.com/api.php",
                data=data,
                headers={"User-Agent": "Mozilla/5.0"}
            )
            with urllib.request.urlopen(req, timeout=10) as r:
                res = r.read().decode("utf-8", errors="ignore")
                if '"ok":true' in res.replace(" ", ""):
                    print(f"[AutoSync] SUKSES tersimpan: {url}", flush=True)
                    return True
                print(f"[AutoSync] Respon ditolak: {res[:120]}", flush=True)
        except Exception as e:
            print(f"[AutoSync] Gagal ke-{i}: {e}", flush=True)
        time.sleep(3)
    return False

cf = shutil.which("cloudflared") or "/usr/local/bin/cloudflared"
p = subprocess.Popen([cf, "tunnel", "--url", "http://localhost:5000"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in p.stdout:
    print(line, end="", flush=True)
    m = URL_RE.search(line)
    if m:
        push_url(m.group(0))
p.wait()
