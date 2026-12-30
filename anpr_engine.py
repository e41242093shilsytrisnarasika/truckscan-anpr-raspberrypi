import tunnel_bridge
tunnel_bridge.start()
"""
anpr_engine.py - TruckScan ANPR v15.0 (ADAPTIVE CLOSE-UP & FAR + REAL-TIME TRACKING)
- Adaptive Multi-Scale YOLO (1.0x + 1.75x Virtual Zoom-Out):
  mendeteksi pelat nomor baik dari jarak jauh maupun jarak dekat tanpa false-positive latar belakang.
- Real-Time Elastic RANSAC Optical Flow (25x25 pyrLK, scale 0.70x-1.38x):
  bounding box langsung mengikuti gerak & perubahan ukuran pelat secara mulus.
- Auto-Deskew up to +/-35 deg + Fast Direct CRNN (~45ms) + Strict >90.0% Table & Servo Gate.
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "2")

import atexit
import io
import logging
import math
import re
import sqlite3
import subprocess
import threading
import time
import urllib.parse
import urllib.request
import warnings
import zipfile
from collections import deque

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request


warnings.filterwarnings("ignore")
cv2.setNumThreads(1)

log = logging.getLogger("anpr")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HOSTINGER_API_URL = "https://anpr.pbltifnganjuk.com/api.php"


def _resolve_model_path():
    env_model = os.getenv("PLATE_MODEL", "").strip()
    if env_model and os.path.exists(env_model):
        return env_model
    for p in (
        os.path.join(BASE_DIR, "models", "best_fast.onnx"),
        os.path.join(BASE_DIR, "models", "best.onnx"),
        os.path.join(BASE_DIR, "best.onnx"),
    ):
        if os.path.exists(p):
            return p
    return os.path.join(BASE_DIR, "models", "best.onnx")


def _push_plate_to_hostinger(plat, conf):
    try:
        acc_pct = round(float(conf) * 100.0, 1)
        q = urllib.parse.urlencode({
            "action": "tambah_masuk",
            "plat_nomor": plat,
            "akurasi": acc_pct,
        })
        req = urllib.request.Request(
            f"{HOSTINGER_API_URL}?{q}",
            data=q.encode("utf-8"),
            headers={
                "Content-Type": "application/x-www-form-urlencoded",
                "User-Agent": "Mozilla/5.0 (X11; Linux aarch64) AppleWebKit/537.36 Chrome/124.0 Safari/537.36",
                "Accept": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            txt = resp.read().decode("utf-8", errors="ignore")
            ok = '"ok":true' in txt.replace(" ", "").lower()
            log.info("Sync Hostinger (%s) -> ok=%s | %s", plat, ok, txt[:140])
            return ok
    except Exception as e:
        log.warning("Gagal sync plat ke Hostinger (%s): %s", plat, e)
        return False


# =====================================================================
# KONFIGURASI SISTEM & HARDWARE
# =====================================================================
class Cfg:
    # GPIO BCM (bisa ditimpa via env var jika kabel dipindah)
    PIN_SERVO = int(os.getenv("SERVO_PIN", 18))
    PIN_S1_TRIG = int(os.getenv("S1_TRIG_PIN", 23))
    PIN_S1_ECHO = int(os.getenv("S1_ECHO_PIN", 8))
    PIN_S2_TRIG = int(os.getenv("S2_TRIG_PIN", 24))
    PIN_S2_ECHO = int(os.getenv("S2_ECHO_PIN", 25))
    PIN_RELAY = int(os.getenv("RELAY_PIN", 27))
    PIN_LED = int(os.getenv("LED_PIN", 17))

    SERVO_CLOSED = 0
    SERVO_OPEN = 90

    # Sensor (hysteresis)
    S1_THRESH_CM = float(os.getenv("S1_THRESH_CM", 25.0))
    S1_EXIT_CM = float(os.getenv("S1_EXIT_CM", 38.0))
    S2_THRESH_CM = float(os.getenv("S2_THRESH_CM", 35.0))
    S1_CONFIRM_HITS = 2
    S1_CLEAR_S = 6.0
    GATE_TIMEOUT_S = float(os.getenv("GATE_TIMEOUT_S", 90.0))
    COOLDOWN_S = 1.2

    # Kamera & Stream (Responsif Real-Time)
    CAM_INDEX = int(os.getenv("CAM_INDEX", 0))
    CAM_W = int(os.getenv("CAM_W", 640))                                                                                                                       
    CAM_H = int(os.getenv("CAM_H", 360))
    CAM_FPS = int(os.getenv("CAM_FPS", 30))
    WARMUP_FRAMES = 1
    STREAM_W = int(os.getenv("STREAM_W", 480))
    STREAM_FPS = float(os.getenv("STREAM_FPS", 20.0))
    JPEG_Q = int(os.getenv("JPEG_Q", 55))

    # Adaptasi cahaya ringan
    LIGHT_ADAPT = True
    LIGHT_TARGET = 122.0
    LIGHT_EVERY = 8
    DARK_MEAN = 48.0
    BRIGHT_MEAN = 158.0
    GAMMA_MIN = 0.48
    GAMMA_MAX = 1.85

    # Model Deteksi Murni YOLO (Anti False-Positive Latar Belakang)
    PLATE_MODEL = _resolve_model_path()
    DET_CONF = float(os.getenv("DET_CONF", 0.08))
    SHOW_CONF = float(os.getenv("SHOW_CONF", 0.10))
    CLOSEUP_ZOOM_OUT = float(os.getenv("CLOSEUP_ZOOM_OUT", 1.75))
    DET_THREADS = int(os.getenv("DET_THREADS", 2))
    OCR_THREADS = int(os.getenv("OCR_THREADS", 2))
    PLATE_AR_MIN = 1.25
    PLATE_AR_MAX = 7.2
    MIN_PLATE_W = 30
    MIN_SHARP = 8.0

    # Tracker Bounding Box Elastis Real-Time
    TRACK_MISS_MAX = 5
    CONFIRM_TTL_S = float(os.getenv("CONFIRM_TTL_S", 2.0))
    FADE_S = 0.22
    DET_REFRESH_S = float(os.getenv("DET_REFRESH_S", 0.10))
    LOST_CLEAR_S = 1.5

    # Jeda stabilisasi kamera & pagar konsensus multi-frame (> 90.0%)
    SCAN_SETTLE_S = float(os.getenv("SCAN_SETTLE_S", 2.5))
    MIN_CONFIRM_VOTES = int(os.getenv("MIN_CONFIRM_VOTES", 4))
    MIN_TABLE_ACC = float(os.getenv("MIN_TABLE_ACC", 0.901))
    RAW_MIN_FRAME = float(os.getenv("RAW_MIN_FRAME", 0.78))
    STALE_VOTE_S = 5.0

    DB_PATH = os.path.join(BASE_DIR, "anpr_data.db")
    SIM = os.getenv("ANPR_SIM", "0") == "1"


# =====================================================================
# TATA BAHASA CERDAS PLAT INDONESIA (POSITION-AWARE + ZERO-FABRICATION)
# =====================================================================
PLATE_RE = re.compile(r"^([A-Z]{1,2})([1-9]\d{0,3})([A-Z]{1,3})$")
AREA_CODES = set((
    "A B D E F G H K L M N P R S T W Z "
    "AA AB AD AE AG BA BB BD BE BG BH BK BL BM BN BP BR BT "
    "DA DB DC DD DE DG DH DK DL DM DN DP DR DS DT DW "
    "EA EB ED KB KH KT KU PA PB"
).split())

TO_LETTER = {"0": "O", "1": "I", "2": "Z", "5": "S", "6": "G", "8": "B"}
TO_DIGIT = {"O": "0", "D": "0", "Q": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "G": "6", "B": "8"}


def _fix_part(seg, table):
    out, cost = [], 0
    for ch in seg:
        if ch in table:
            out.append(table[ch])
            cost += 1
        else:
            out.append(ch)
    return "".join(out), cost


def parse_indonesian_plate(raw):
    s = re.sub(r"[^A-Z0-9]", "", (raw or "").upper())
    if not s:
        return None

    variants = [s]
    if len(s) >= 8 and s[0] in ("I", "1") and s[-1] in ("I", "1"):
        variants.append(s[1:-1])
    if len(s) >= 7 and s[0] in ("I", "1") and s[1:3] in AREA_CODES:
        variants.append(s[1:])
    if len(s) >= 7 and s[-1] in ("I", "1"):
        variants.append(s[:-1])

    best = None
    for cand in variants:
        n = len(cand)
        if not (5 <= n <= 9):
            continue
        for p_len in (1, 2):
            for s_len in (1, 2, 3):
                d_len = n - p_len - s_len
                if not (1 <= d_len <= 4):
                    continue
                p_raw = cand[:p_len]
                d_raw = cand[p_len:p_len + d_len]
                s_raw = cand[p_len + d_len:]

                p_fix, c1 = _fix_part(p_raw, TO_LETTER)
                d_fix, c2 = _fix_part(d_raw, TO_DIGIT)
                s_fix, c3 = _fix_part(s_raw, TO_LETTER)
                total_cost = c1 + c2 + c3

                if total_cost > 2:
                    continue
                if p_fix not in AREA_CODES:
                    continue
                if not PLATE_RE.fullmatch(p_fix + d_fix + s_fix):
                    continue

                plat = f"{p_fix} {d_fix} {s_fix}"
                score_key = (-total_cost, n)
                if best is None or score_key > best[0]:
                    best = (score_key, plat, total_cost)

    return (best[1], best[2]) if best else None


def norm(plat):
    return re.sub(r"[^A-Z0-9]", "", (plat or "").upper())


# =====================================================================
# DATABASE SQLITE (WAL MODE SUPER CEPAT + PAGAR KERAS > 90%)
# =====================================================================
class Store:
    def __init__(self, path):
        self.path = path
        with self._c() as c:
            c.execute("PRAGMA journal_mode=WAL;")
            c.execute("PRAGMA synchronous=NORMAL;")
            c.execute("""CREATE TABLE IF NOT EXISTS anpr_kendaraan(
                         plat_norm TEXT PRIMARY KEY, plat TEXT, dibuat TEXT)""")
            c.execute("""CREATE TABLE IF NOT EXISTS anpr_log(
                         id INTEGER PRIMARY KEY AUTOINCREMENT, waktu TEXT, plat TEXT,
                         status TEXT, durasi_ms INTEGER, conf REAL, synced INTEGER DEFAULT 1,
                         gambar TEXT DEFAULT '')""")
            try:
                c.execute("ALTER TABLE anpr_log ADD COLUMN gambar TEXT DEFAULT ''")
            except Exception:
                pass

    def _c(self):
        return sqlite3.connect(self.path, timeout=5)

    def save_entry(self, plat, status, dur_ms, conf, gambar):
        if status == "otomatis-masuk" and float(conf) <= 0.90:
            return None
        with self._c() as c:
            c.execute(
                "INSERT OR IGNORE INTO anpr_kendaraan VALUES(?,?,datetime('now','localtime'))",
                (norm(plat), plat)
            )
            cur = c.execute(
                "INSERT INTO anpr_log(waktu,plat,status,durasi_ms,conf,synced,gambar) "
                "VALUES(datetime('now','localtime'),?,?,?,?,0,?)",
                (plat, status, int(dur_ms), float(conf), str(gambar or ""))
            )
            return cur.lastrowid

    def update_image(self, row_id, gambar):
        if not row_id or not gambar:
            return
        with self._c() as c:
            c.execute("UPDATE anpr_log SET gambar = ? WHERE id = ?", (str(gambar), int(row_id)))

    def log(self, plat, status, dur_ms=0, conf=0.0, gambar=""):
        with self._c() as c:
            c.execute(
                "INSERT INTO anpr_log(waktu,plat,status,durasi_ms,conf,synced,gambar) "
                "VALUES(datetime('now','localtime'),?,?,?,?,0,?)",
                (plat, status, int(dur_ms), float(conf), str(gambar or ""))
            )

    def get_dashboard_data(self, limit=15, tanggal=None):
        valid_statuses = ("otomatis-masuk", "terdaftar-masuk", "konfirmasi-manual", "verifikasi-manual")
        placeholders = ",".join("?" for _ in valid_statuses)
        with self._c() as c:
            hari_ini = c.execute(
                f"SELECT COUNT(*) FROM anpr_log WHERE status IN ({placeholders}) "
                "AND (conf > 0.90 OR conf = 0) AND date(waktu) = date('now','localtime')",
                valid_statuses
            ).fetchone()[0]

            bulan_ini = c.execute(
                f"SELECT COUNT(*) FROM anpr_log WHERE status IN ({placeholders}) "
                "AND (conf > 0.90 OR conf = 0) AND strftime('%Y-%m', waktu) = strftime('%Y-%m', 'now','localtime')",
                valid_statuses
            ).fetchone()[0]

            total_kendaraan = c.execute("SELECT COUNT(*) FROM anpr_kendaraan").fetchone()[0]

            if tanggal:
                rows = c.execute(
                    f"SELECT id, plat, waktu, status, conf, durasi_ms, gambar FROM anpr_log "
                    f"WHERE status IN ({placeholders}) AND (conf > 0.90 OR conf = 0) "
                    f"AND date(waktu) = ? ORDER BY id DESC LIMIT ?",
                    (*valid_statuses, tanggal, int(limit))
                ).fetchall()
            else:
                rows = c.execute(
                    f"SELECT id, plat, waktu, status, conf, durasi_ms, gambar FROM anpr_log "
                    f"WHERE status IN ({placeholders}) AND (conf > 0.90 OR conf = 0) "
                    f"ORDER BY id DESC LIMIT ?",
                    (*valid_statuses, int(limit))
                ).fetchall()

        riwayat = []
        for r in rows:
            parts = (r[2] or "").split(" ")
            tgl = parts[0] if len(parts) > 0 else "-"
            jam = parts[1] if len(parts) > 1 else "-"
            conf_val = float(r[4] or 0.0)
            dur_ms = float(r[5] or 0.0)
            img_rel = r[6] or ""
            riwayat.append({
                "id": r[0],
                "plat_nomor": r[1],
                "tanggal_masuk": tgl,
                "jam_masuk": jam,
                "waktu_masuk": r[2],
                "status": "Masuk",
                "akurasi": round(conf_val * 100.0, 1) if conf_val > 0 else 0.0,
                "durasi_detik": round(dur_ms / 1000.0, 2) if dur_ms > 0 else 0.0,
                "gambar_rel": img_rel,
                "gambar_url": ("/static/" + img_rel.lstrip("/")) if img_rel else "",
                "tipe_scan": "Otomatis (>90%)" if conf_val > 0.90 else "Data Lama",
                "jenis_kendaraan": "Truk Pasir",
            })

        return {
            "jumlah_masuk_hari_ini": int(hari_ini),
            "total_kendaraan": int(total_kendaraan),
            "jumlah_masuk_bulan_ini": int(bulan_ini),
            "riwayat_terbaru": riwayat,
        }


# =====================================================================
# HARDWARE (2x HC-SR04, Servo SG90 90 derajat, Relay, LED)
# =====================================================================
class Hardware:
    def __init__(self):
        self.sim = Cfg.SIM
        self.sim_s1 = self.sim_s2 = 999.0
        self.s1 = self.s2 = self.servo = self.relay = self.led = None
        self._hw_lock = threading.Lock()
        if self.sim:
            return
        from gpiozero import AngularServo, DistanceSensor, OutputDevice

        pigpio_active = subprocess.run(
            ["pgrep", "-x", "pigpiod"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        ).returncode == 0
        if pigpio_active:
            try:
                from gpiozero import Device
                from gpiozero.pins.pigpio import PiGPIOFactory
                Device.pin_factory = PiGPIOFactory()
                log.info("Pin factory: pigpio aktif")
            except Exception:
                log.info("Pin factory: lgpio default")
        else:
            log.info("Pin factory: lgpio default")

        try:
            self.s1 = DistanceSensor(echo=Cfg.PIN_S1_ECHO, trigger=Cfg.PIN_S1_TRIG, max_distance=1.5, queue_len=4)
            self.s2 = DistanceSensor(echo=Cfg.PIN_S2_ECHO, trigger=Cfg.PIN_S2_TRIG, max_distance=1.5, queue_len=4)
            self.relay = OutputDevice(Cfg.PIN_RELAY, active_high=False, initial_value=False)
            self.led = OutputDevice(Cfg.PIN_LED, active_high=True, initial_value=False)
            self.servo = AngularServo(
                Cfg.PIN_SERVO,
                initial_angle=Cfg.SERVO_CLOSED,
                min_angle=0,
                max_angle=180,
                min_pulse_width=0.0005,
                max_pulse_width=0.0025,
            )
            time.sleep(0.45)
            self.servo.detach()
        except Exception as e:
            log.error(
                "GAGAL INISIALISASI GPIO (%s). Jika 'GPIO busy' pada BCM %s (SPI0 CE0), "
                "nonaktifkan SPI: 'sudo raspi-config nonint do_spi 1 && sudo reboot' "
                "atau pindahkan kabel S1_ECHO ke BCM 22 (Pin Fisik 15) lalu jalankan: "
                "S1_ECHO_PIN=22 python anpr_engine.py",
                e, Cfg.PIN_S1_ECHO
            )
            raise

    @staticmethod
    def _cm(sensor):
        try:
            return sensor.distance * 100.0
        except Exception:
            return 999.0

    def s1_cm(self):
        return self.sim_s1 if self.sim else self._cm(self.s1)

    def s2_cm(self):
        return self.sim_s2 if self.sim else self._cm(self.s2)

    def _move(self, angle):
        with self._hw_lock:
            if self.sim:
                log.info("[SIM] servo -> %s", angle)
                return
            self.servo.angle = angle
            time.sleep(0.55)
            self.servo.detach()

    def open_gate(self):
        if not self.sim:
            self.relay.on()
            self.led.on()
        self._move(Cfg.SERVO_OPEN)

    def close_gate(self):
        self._move(Cfg.SERVO_CLOSED)
        if not self.sim:
            self.relay.off()
            self.led.off()

    def cleanup(self):
        try:
            if not self.sim:
                if self.relay:
                    self.relay.off()
                if self.led:
                    self.led.off()
                if self.servo:
                    self.servo.angle = Cfg.SERVO_CLOSED
                    time.sleep(0.4)
                    self.servo.detach()
        except Exception:
            pass


# =====================================================================
# ADAPTASI CAHAYA RINGAN
# =====================================================================
class LightAdapter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.n = 0
        self.key = 115.0
        self.gamma = 1.0
        self.mode = "NORMAL"
        self.lut = None

    def process(self, frame):
        if not Cfg.LIGHT_ADAPT:
            return frame
        self.n += 1
        if self.n <= 2 or self.n % Cfg.LIGHT_EVERY == 0:
            small = cv2.resize(frame, (80, 45), interpolation=cv2.INTER_AREA)
            g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            key = float(np.median(g))
            self.key = 0.7 * self.key + 0.3 * key
            if self.key < Cfg.DARK_MEAN:
                self.mode = "MALAM"
            elif self.key > Cfg.BRIGHT_MEAN:
                self.mode = "TERANG"
            else:
                self.mode = "NORMAL"

            kn = min(0.95, max(0.05, self.key / 255.0))
            gt = math.log(Cfg.LIGHT_TARGET / 255.0) / math.log(kn)
            gt = min(Cfg.GAMMA_MAX, max(Cfg.GAMMA_MIN, gt))
            self.gamma = 0.75 * self.gamma + 0.25 * gt
            if abs(self.gamma - 1.0) < 0.05:
                self.lut = None
            else:
                x = np.arange(256, dtype=np.float32) / 255.0
                self.lut = (255.0 * np.power(x, self.gamma)).astype(np.uint8)
        return cv2.LUT(frame, self.lut) if self.lut is not None else frame


# =====================================================================
# KAMERA USB
# =====================================================================
def _v4l2_setup():
    dev = f"/dev/video{Cfg.CAM_INDEX}"
    for name, val in (("auto_exposure", 3), ("exposure_auto", 3),
                      ("exposure_dynamic_framerate", 0),
                      ("exposure_auto_priority", 0),
                      ("white_balance_automatic", 1), ("white_balance_temperature_auto", 1),
                      ("power_line_frequency", 1)):
        try:
            subprocess.run(["v4l2-ctl", "-d", dev, "-c", f"{name}={val}"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=1.5)
        except Exception:
            pass


class Camera:
    def __init__(self):
        self.run = False
        self.frame = None
        self.fid = 0
        self.fps = 0.0
        self.cond = threading.Condition()
        self.mtx = threading.Lock()
        self.th = None
        self.adapter = LightAdapter()

    def start(self):
        with self.mtx:
            if self.run:
                return
            self.run = True
            self.th = threading.Thread(target=self._work, daemon=True)
            self.th.start()

    def stop(self):
        with self.mtx:
            self.run = False
            with self.cond:
                self.cond.notify_all()
            th = self.th
            if th and th is not threading.current_thread():
                th.join(timeout=2.0)
            self.frame = None
            self.fps = 0.0

    def _open(self):
        cap = cv2.VideoCapture(Cfg.CAM_INDEX, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap = cv2.VideoCapture(Cfg.CAM_INDEX)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, Cfg.CAM_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, Cfg.CAM_H)
        cap.set(cv2.CAP_PROP_FPS, Cfg.CAM_FPS)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        threading.Thread(target=_v4l2_setup, daemon=True).start()
        return cap

    def _work(self):
        cap, fails = self._open(), 0
        self.adapter.reset()
        skip = Cfg.WARMUP_FRAMES
        cnt, t0 = 0, time.monotonic()
        while self.run:
            ok, f = cap.read()
            if not ok or f is None:
                fails += 1
                if fails > 25:
                    cap.release()
                    time.sleep(0.25)
                    cap = self._open()
                    fails = 0
                time.sleep(0.01)
                continue
            fails = 0
            if skip > 0:
                skip -= 1
                continue
            fh, fw = f.shape[:2]
            if fw != Cfg.CAM_W:
                f = cv2.resize(f, (Cfg.CAM_W, int(fh * Cfg.CAM_W / fw)), interpolation=cv2.INTER_AREA)
                fh, fw = f.shape[:2]
            target_h = int(fw * 9 / 16)
            if fh > target_h + 8:
                y0 = (fh - target_h) // 2
                f = f[y0:y0 + target_h, :]
            f = self.adapter.process(f)
            cnt += 1
            now = time.monotonic()
            if now - t0 >= 1.0:
                self.fps = cnt / (now - t0)
                cnt, t0 = 0, now
            with self.cond:
                self.frame = f
                self.fid += 1
                self.cond.notify_all()
        cap.release()

    def wait_new(self, last_id, timeout=0.4):
        with self.cond:
            self.cond.wait_for(lambda: self.fid != last_id or not self.run, timeout)
            return self.frame, self.fid


# =====================================================================
# DETEKTOR ADAPTIF MULTI-SKALA MURNI YOLO (JARAK JAUH & JARAK DEKAT)
# =====================================================================
class YoloPlateDetector:
    def __init__(self, path):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = Cfg.DET_THREADS
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        inp = self.sess.get_inputs()[0]
        self.name = inp.name
        shp = inp.shape
        self.h = int(shp[2]) if isinstance(shp[2], int) else 192
        self.w = int(shp[3]) if isinstance(shp[3], int) else 320
        self.fp16 = "float16" in inp.type
        self._canvas = np.full((self.h, self.w, 3), 114, np.uint8)
        self._cycle = 0
        self._locked_zoom = None
        log.info("All-Distance YOLO Detector aktif: %s (%dx%d)", os.path.basename(path), self.w, self.h)

    def _infer_scale(self, frame, zoom_out=1.0):
        H, W = frame.shape[:2]
        eff_w = W * zoom_out
        eff_h = H * zoom_out
        r = min(self.h / eff_h, self.w / eff_w)
        nw, nh = max(8, int(round(W * r))), max(8, int(round(H * r)))
        left = int(round((self.w - nw) / 2.0 - 0.1))
        top = int(round((self.h - nh) / 2.0 - 0.1))

        self._canvas[:] = 114
        self._canvas[top:top + nh, left:left + nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)

        blob = cv2.dnn.blobFromImage(self._canvas, 1.0 / 255.0, (self.w, self.h), swapRB=True, crop=False)
        if self.fp16:
            blob = blob.astype(np.float16)
        out = self.sess.run(None, {self.name: blob})[0]

        a = np.squeeze(np.asarray(out, dtype=np.float32))
        if a.ndim == 1:
            a = a[None, :]
        if a.ndim == 2 and a.shape[0] < a.shape[1] and a.shape[0] <= 16:
            a = a.T

        best_det = None
        if a.ndim == 2 and a.shape[1] >= 5:
            if a.shape[1] == 6 and float(a[:, 4].max()) <= 1.0 and float(a[:, 2].max()) > float(a[:, 0].max()):
                sc = a[:, 4]
                idx = np.where(sc >= Cfg.DET_CONF)[0]
                for i in idx:
                    x1 = min(max((a[i, 0] - left) / r, 0), W - 1)
                    y1 = min(max((a[i, 1] - top) / r, 0), H - 1)
                    x2 = min(max((a[i, 2] - left) / r, 0), W - 1)
                    y2 = min(max((a[i, 3] - top) / r, 0), H - 1)
                    bw, bh = x2 - x1, y2 - y1
                    if (
                        bw >= Cfg.MIN_PLATE_W
                        and bh >= 12
                        and bw <= W * 0.995
                        and bh <= H * 0.95
                        and (Cfg.PLATE_AR_MIN <= bw / bh <= Cfg.PLATE_AR_MAX)
                    ):
                        if best_det is None or sc[i] > best_det[1]:
                            best_det = (np.array([x1, y1, x2, y2], np.float32), float(sc[i]))
            else:
                sc = a[:, 4:].max(axis=1)
                idx = np.where(sc >= Cfg.DET_CONF)[0]
                if idx.size > 0:
                    if idx.size > 50:
                        idx = idx[np.argsort(-sc[idx])[:50]]
                    cx, cy, bw_a, bh_a = a[idx, 0], a[idx, 1], a[idx, 2], a[idx, 3]
                    if max(float(cx.max()), float(cy.max())) <= 1.5:
                        cx, bw_a = cx * self.w, bw_a * self.w
                        cy, bh_a = cy * self.h, bh_a * self.h
                    for k in range(len(idx)):
                        x1 = min(max(((cx[k] - bw_a[k] / 2.0) - left) / r, 0), W - 1)
                        y1 = min(max(((cy[k] - bh_a[k] / 2.0) - top) / r, 0), H - 1)
                        x2 = min(max(((cx[k] + bw_a[k] / 2.0) - left) / r, 0), W - 1)
                        y2 = min(max(((cy[k] + bh_a[k] / 2.0) - top) / r, 0), H - 1)
                        bw, bh = x2 - x1, y2 - y1
                        if (
                            bw >= Cfg.MIN_PLATE_W
                            and bh >= 12
                            and bw <= W * 0.995
                            and bh <= H * 0.95
                            and (Cfg.PLATE_AR_MIN <= bw / bh <= Cfg.PLATE_AR_MAX)
                        ):
                            c_val = float(sc[idx[k]])
                            if best_det is None or c_val > best_det[1]:
                                best_det = (np.array([x1, y1, x2, y2], np.float32), c_val)
        return best_det

    def detect(self, frame, has_active_track=False):
        if has_active_track and self._locked_zoom is not None:
            det = self._infer_scale(frame, zoom_out=self._locked_zoom)
            if det is not None:
                return det
            self._locked_zoom = None

        # 1.0x = jarak jauh/sedang | 2.2x = jarak dekat (35-70cm) | 3.6x = super dekat (15-35cm)
        scales = (1.0, 2.2, 3.6)
        z = scales[self._cycle % len(scales)]
        self._cycle += 1
        det = self._infer_scale(frame, zoom_out=z)
        if det is not None:
            self._locked_zoom = z
        return det

    def detect_closeup_text_band(self, frame, ocr_engine):
        """Fallback jarak sangat dekat (15-45 cm): cari pita karakter horizontal & verifikasi langsung dengan OCR."""
        if ocr_engine is None:
            return None
        H, W = frame.shape[:2]
        ws = 320
        hs = max(32, int(round(H * ws / float(W))))
        g = cv2.cvtColor(cv2.resize(frame, (ws, hs), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        gx = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3))

        y_top, y_bot = int(hs * 0.08), int(hs * 0.92)
        row_e = gx[y_top:y_bot, int(ws * 0.04):int(ws * 0.96)].mean(axis=1)
        if row_e.size < 10:
            return None
        peak_idx = int(np.argmax(row_e))
        peak_val = float(row_e[peak_idx])
        if peak_val < 18.0:
            return None

        thresh_r = peak_val * 0.42
        r0 = peak_idx
        while r0 > 0 and row_e[r0 - 1] >= thresh_r:
            r0 -= 1
        r1 = peak_idx
        while r1 < len(row_e) - 1 and row_e[r1 + 1] >= thresh_r:
            r1 += 1

        band_y0 = max(0, y_top + r0 - 4)
        band_y1 = min(hs, y_top + r1 + 5)
        if band_y1 - band_y0 < 14:
            return None

        col_e = gx[band_y0:band_y1, :].mean(axis=0)
        c_peak = float(col_e.max())
        if c_peak < 20.0:
            return None
        active_c = np.where(col_e >= c_peak * 0.25)[0]
        if active_c.size < 20:
            return None

        sx, sy = W / float(ws), H / float(hs)
        bx0 = max(0, int((active_c[0] - 8) * sx))
        bx1 = min(W, int((active_c[-1] + 9) * sx))
        by0 = max(0, int((band_y0 - 4) * sy))
        by1 = min(H, int((band_y1 + 6) * sy))

        bw, bh = bx1 - bx0, by1 - by0
        if bw < 95 or bh < 22 or not (1.30 <= bw / float(bh) <= 7.5):
            return None

        crop = frame[by0:by1, bx0:bx1]
        res = ocr_engine.read(crop)
        if not res:
            return None
        valid_plat, real_conf, raw_disp = res
        if not valid_plat or real_conf < 0.65:
            return None

        box = np.array([bx0, by0, bx1, by1], np.float32)
        return box, max(float(real_conf), 0.88), res, crop

# =====================================================================
# ELASTIC RANSAC TRACKER REAL-TIME (MENGIKUTI GERAK & UKURAN PELAT)
# =====================================================================
def _box_iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(ua, 1e-6)


class PlateTracker:
    def __init__(self):
        self.lock = threading.Lock()
        self.tid = 0
        self.ttl = Cfg.CONFIRM_TTL_S
        self.buf = deque(maxlen=36)
        self._clear()

    def _clear(self):
        self.box = None
        self.t = 0.0
        self.conf = 0.0
        self.misses = 0
        self.shown = False
        self.prev = None
        self.pts = None
        self.flow_ok = False
        self.wh = (Cfg.CAM_W, Cfg.CAM_H)

    def reset(self):
        with self.lock:
            self._clear()
            self.buf.clear()

    def active(self):
        return self.box is not None

    def locked(self):
        return self.shown and self.box is not None

    def _miss(self):
        if self.box is None:
            return
        if self.flow_ok and (time.time() - self.t) < (self.ttl * 0.75):
            return
        self.misses += 1
        if self.misses >= Cfg.TRACK_MISS_MAX:
            self._clear()

    @staticmethod
    def _seed(g, box):
        x1, y1, x2, y2 = [int(v * 0.5) for v in box]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(g.shape[1], x2), min(g.shape[0], y2)
        if x2 - x1 < 8 or y2 - y1 < 6:
            return None
        mask = np.zeros_like(g)
        mask[y1:y2, x1:x2] = 255
        return cv2.goodFeaturesToTrack(g, maxCorners=80, qualityLevel=0.015, minDistance=3, mask=mask)

    @staticmethod
    def _step(prev, g, pts, box, wh):
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(
            prev, g, pts, None, winSize=(25, 25), maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 12, 0.03))
        if nxt is None or st is None:
            return None
        ok = st.reshape(-1) == 1
        p0 = pts.reshape(-1, 2)[ok]
        p1 = nxt.reshape(-1, 2)[ok]
        if len(p0) < 6:
            return None

        M, inliers = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=3.0)
        if M is None or inliers is None or int(inliers.sum()) < 5:
            return None

        inl = inliers.reshape(-1) == 1
        p1_good = p1[inl]
        s = float(math.hypot(M[0, 0], M[1, 0]))
        s = min(1.38, max(0.70, s))

        cx_h = (box[0] + box[2]) * 0.25
        cy_h = (box[1] + box[3]) * 0.25
        nx_h = M[0, 0] * cx_h + M[0, 1] * cy_h + M[0, 2]
        ny_h = M[1, 0] * cx_h + M[1, 1] * cy_h + M[1, 2]

        W, H = wh
        cx, cy = nx_h * 2.0, ny_h * 2.0
        w = min(W * 0.90, max(float(Cfg.MIN_PLATE_W), (box[2] - box[0]) * s))
        h = min(H * 0.85, max(14.0, (box[3] - box[1]) * s))

        ar = w / max(h, 1.0)
        if ar < Cfg.PLATE_AR_MIN:
            h = w / Cfg.PLATE_AR_MIN
        elif ar > Cfg.PLATE_AR_MAX:
            h = w / Cfg.PLATE_AR_MAX

        x1 = min(max(0.0, cx - w * 0.5), W - w)
        y1 = min(max(0.0, cy - h * 0.5), H - h)
        nb = np.array([x1, y1, x1 + w, y1 + h], np.float32)
        return nb, p1_good.reshape(-1, 1, 2).astype(np.float32)

    def _catchup(self, box, t_frame):
        frames = list(self.buf)
        cur = np.asarray(box, np.float32)
        if len(frames) < 2 or t_frame is None:
            return cur
        i0 = min(range(len(frames)), key=lambda i: abs(frames[i][0] - t_frame))
        if abs(frames[i0][0] - t_frame) > 0.65:
            return cur
        pts = self._seed(frames[i0][1], cur)
        if pts is None:
            return cur
        for i in range(i0 + 1, len(frames)):
            r = self._step(frames[i - 1][1], frames[i][1], pts, cur, self.wh)
            if r is None:
                break
            cur, pts = r
        return cur

    def _reseed(self):
        if self.buf and self.box is not None:
            self.prev = self.buf[-1][1]
            self.pts = self._seed(self.prev, self.box)
            self.flow_ok = self.pts is not None and len(self.pts) >= 6
        else:
            self.prev, self.pts, self.flow_ok = None, None, False

    def update(self, det, now, t_frame=None):
        with self.lock:
            if det is None:
                self._miss()
                return False
            box, conf = det
            if conf < Cfg.SHOW_CONF:
                self._miss()
                return False

            bs = self._catchup(box, t_frame)
            if self.box is not None and _box_iou(self.box, bs) >= 0.12:
                self.box = 0.06 * self.box + 0.94 * bs
                self.misses = 0
                self.conf = 0.35 * self.conf + 0.65 * float(conf)
                self.shown = True
                self.t = now
                self._reseed()
                return False

            self.tid += 1
            self.box = bs.copy()
            self.misses = 0
            self.conf = float(conf)
            self.shown = True
            self.t = now
            self._reseed()
            return True

    def advance(self, frame, now):
        with self.lock:
            H, W = frame.shape[:2]
            self.wh = (W, H)
            g = cv2.cvtColor(cv2.resize(frame, (W // 2, H // 2), interpolation=cv2.INTER_AREA),
                             cv2.COLOR_BGR2GRAY)
            prev = self.prev
            self.buf.append((now, g))
            if self.box is None:
                self.flow_ok = False
                return
            if now - self.t > self.ttl:
                self._clear()
                return
            if not self.shown or prev is None:
                self.prev = g
                self.flow_ok = False
                return
            if self.pts is None or len(self.pts) < 6:
                self.pts = self._seed(g, self.box)
                self.prev = g
                self.flow_ok = self.pts is not None and len(self.pts) >= 6
                return
            self.prev = g
            r = self._step(prev, g, self.pts, self.box, self.wh)
            if r is None:
                self.pts = self._seed(g, self.box)
                self.flow_ok = False
                return
            self.box, self.pts = r
            self.flow_ok = True
            if len(self.pts) < 12:
                fresh = self._seed(g, self.box)
                if fresh is not None and len(fresh) > len(self.pts):
                    self.pts = fresh

    def current(self, now):
        with self.lock:
            if not self.shown or self.box is None:
                return None
            age = now - self.t
            if age > self.ttl:
                return None
            fs = Cfg.FADE_S
            fade = 1.0 if age <= self.ttl - fs else max(0.0, (self.ttl - age) / fs)
            return self.box.copy(), self.conf, fade, self.tid

    def meter_box(self):
        with self.lock:
            if not self.shown or self.box is None:
                return None
            if time.time() - self.t > self.ttl:
                return None
            return self.box.copy()


# =====================================================================
# OCR KILAT (~45ms): AUTO-DESKEW (+/-35 DEG) + DIRECT CRNN + DBNET
# =====================================================================
def _deskew(crop):
    try:
        h, w = crop.shape[:2]
        if w < 44 or h < 14:
            return crop
        g = cv2.GaussianBlur(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        ang = None

        edges = cv2.Canny(g, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=24,
                                minLineLength=int(w * 0.38), maxLineGap=10)
        if lines is not None:
            angs = [math.degrees(math.atan2(float(y2 - y1), float(x2 - x1)))
                    for x1, y1, x2, y2 in lines[:, 0]]
            angs = [a for a in angs if abs(a) <= 35.0]
            if angs:
                ang = float(np.median(angs))

        if ang is None:
            med = float(np.median(g))
            _, mask = cv2.threshold(
                g, 0, 255,
                (cv2.THRESH_BINARY_INV if med >= 115.0 else cv2.THRESH_BINARY) + cv2.THRESH_OTSU
            )
            pts = cv2.findNonZero(mask)
            if pts is not None and len(pts) >= 25:
                rect = cv2.minAreaRect(pts)
                rw, rh = rect[1]
                ra = rect[2]
                if rw < rh:
                    ra = ra + 90.0
                if ra > 45.0:
                    ra -= 90.0
                elif ra < -45.0:
                    ra += 90.0
                if abs(ra) <= 35.0:
                    ang = float(ra)

        if ang is None or abs(ang) < 1.8:
            return crop

        rad = math.radians(abs(ang))
        nw = int(w * math.cos(rad) + h * math.sin(rad))
        nh = int(w * math.sin(rad) + h * math.cos(rad))
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), ang, 1.0)
        M[0, 2] += (nw - w) / 2.0
        M[1, 2] += (nh - h) / 2.0
        return cv2.warpAffine(crop, M, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    except Exception:
        return crop


def _isolate_main_band(crop):
    h, w = crop.shape[:2]
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    med = float(np.median(g[int(h * 0.15):int(h * 0.85), int(w * 0.12):int(w * 0.88)]))
    dark_text = med >= 112.0

    _, ink = cv2.threshold(cv2.GaussianBlur(g, (3, 3), 0), 0, 255,
                           (cv2.THRESH_BINARY_INV if dark_text else cv2.THRESH_BINARY) + cv2.THRESH_OTSU)

    top_lim = max(14, int(h * 0.76))
    row_den = (ink[:top_lim, int(w * 0.06):int(w * 0.94)] > 0).mean(axis=1)
    active = np.where((row_den >= 0.06) & (row_den <= 0.78))[0]

    if active.size >= 6:
        splits = np.where(np.diff(active) > 2)[0] + 1
        segs = np.split(active, splits)
        best_seg = max(segs, key=len)
        if len(best_seg) >= max(8, int(h * 0.18)):
            y0 = max(0, int(best_seg[0]) - 5)
            y1 = min(h, int(best_seg[-1]) + 6)
        else:
            y0, y1 = max(0, int(h * 0.06)), max(14, int(h * 0.72))
    else:
        y0, y1 = max(0, int(h * 0.06)), max(14, int(h * 0.72))

    return crop[y0:y1, max(0, int(w * 0.02)):max(20, int(w * 0.98))]


def _prep_plate(img_bgr, repair=False, h_target=48):
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    lo, hi = np.percentile(g, (2, 98))
    if hi - lo > 12:
        g = cv2.convertScaleAbs(g, alpha=255.0 / (hi - lo), beta=-lo * 255.0 / (hi - lo))
    scale = min(2.2, max(0.55, float(h_target) / max(1, g.shape[0])))
    if abs(scale - 1.0) > 0.02:
        g = cv2.resize(g, None, fx=scale, fy=scale,
                       interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
    is_light = float(np.median(g)) >= 115.0
    if repair:
        g = cv2.bilateralFilter(g, 5, 35, 35)
        g = cv2.createCLAHE(2.2, (4, 4)).apply(g)
        blur = cv2.GaussianBlur(g, (0, 0), 1.1)
        g = cv2.addWeighted(g, 1.45, blur, -0.45, 0)
    else:
        g = cv2.createCLAHE(2.0, (4, 4)).apply(g)
        blur = cv2.GaussianBlur(g, (0, 0), 1.0)
        g = cv2.addWeighted(g, 1.35, blur, -0.35, 0)
    bg_val = 248 if is_light else 10
    g = cv2.copyMakeBorder(g, 6, 6, 12, 12, cv2.BORDER_CONSTANT, value=bg_val)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def _sc(v):
    try:
        return float(v)
    except Exception:
        return 0.0


class PlateOCR:
    def __init__(self):
        from rapidocr_onnxruntime import RapidOCR
        try:
            self.eng = RapidOCR(intra_op_num_threads=Cfg.OCR_THREADS)
        except Exception:
            self.eng = RapidOCR()
        self.crnn_fn = self._bind_crnn()

    def _bind_crnn(self):
        test = np.full((48, 240, 3), 255, np.uint8)
        cv2.putText(test, "AG 2419 VBA", (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (10, 10, 10), 2)
        for attr in ("text_recognizer", "text_rec"):
            fn = getattr(self.eng, attr, None)
            if callable(fn):
                try:
                    t0 = time.monotonic()
                    out = fn([test])
                    dt = (time.monotonic() - t0) * 1000.0
                    parsed = self._parse_crnn(out[0] if isinstance(out, tuple) else out)
                    if parsed:
                        log.info("Fast Direct CRNN (%s) aktif: %.0f ms | uji=%s", attr, dt, parsed[0])
                        return lambda im, f=fn: self._parse_crnn((lambda r: r[0] if isinstance(r, tuple) else r)(f([im])))
                except Exception:
                    continue
        return None

    @staticmethod
    def _parse_crnn(items):
        out = []
        for it in (items or []):
            try:
                if isinstance(it, (list, tuple)) and len(it) >= 2:
                    txt = next((x for x in it if isinstance(x, str)), None)
                    sc = next((float(x) for x in it if isinstance(x, (int, float, np.floating))), 0.0)
                    if txt is not None:
                        out.append((txt, sc))
            except Exception:
                pass
        return out

    def _run_dbnet_rec(self, img):
        try:
            res, _ = self.eng(img, use_det=True, use_cls=False, use_rec=True)
        except TypeError:
            res, _ = self.eng(img)
        if not res:
            return []
        lines = []
        for box, txt, sc in res:
            pts = np.array(box)
            x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
            x1, y1 = float(pts[:, 0].max()), float(pts[:, 1].max())
            clean = re.sub(r"[^A-Z0-9]", "", str(txt).upper())
            if not clean:
                continue
            lines.append(dict(
                t=clean, s=_sc(sc), n=len(clean),
                x0=x0, yc=(y0 + y1) * 0.5,
                h=max(1.0, y1 - y0), area=(x1 - x0) * (y1 - y0)
            ))
        if not lines:
            return []
        main = max(lines, key=lambda l: l["area"])
        row = sorted(
            [l for l in lines if abs(l["yc"] - main["yc"]) < max(main["h"] * 0.72, 9.0)],
            key=lambda l: l["x0"]
        )
        tot_n = sum(l["n"] for l in row)
        w_sc = sum(l["s"] * l["n"] for l in row) / max(1, tot_n)
        return [("".join(l["t"] for l in row), w_sc)] + [(l["t"], l["s"]) for l in lines]

    @staticmethod
    def _evaluate(cands):
        best_valid = None
        best_raw = ("", 0.0)
        for txt, sc in cands:
            clean_disp = re.sub(r"[^A-Z0-9]", "", str(txt).upper())
            if clean_disp and sc > best_raw[1]:
                best_raw = (clean_disp, sc)
            parsed = parse_indonesian_plate(txt)
            if parsed:
                plat, cost = parsed
                adj_sc = max(0.0, sc - 0.02 * cost)
                key = (-cost, len(norm(plat)), adj_sc)
                if best_valid is None or key > best_valid[0]:
                    best_valid = (key, plat, adj_sc)
        return best_valid, best_raw

    def read(self, crop):
        h, w = crop.shape[:2]
        if w > 280:
            crop = cv2.resize(crop, (280, max(12, int(h * 280 / w))), interpolation=cv2.INTER_AREA)
        crop = _deskew(crop)
        band = _isolate_main_band(crop)

        cands = []
        if self.crnn_fn is not None and band.size > 0:
            cands.extend(self.crnn_fn(_prep_plate(band, repair=False, h_target=48)))
            bv, br = self._evaluate(cands)
            if bv is not None:
                return bv[1], bv[2], bv[1]

            cands.extend(self.crnn_fn(_prep_plate(band, repair=True, h_target=48)))
            bv, br = self._evaluate(cands)
            if bv is not None:
                return bv[1], bv[2], bv[1]
            if br[0]:
                return None, br[1], br[0]
            return None

        h2, _ = crop.shape[:2]
        top = crop[:max(16, int(h2 * 0.78)), :]
        cands.extend(self._run_dbnet_rec(_prep_plate(top, repair=False, h_target=48)))
        bv, br = self._evaluate(cands)
        if bv is not None:
            return bv[1], bv[2], bv[1]
        if br[0]:
            return None, br[1], br[0]
        return None


# =====================================================================
# OVERLAY BOUNDING BOX KILAT & ELASTIS
# =====================================================================
def draw_overlay(img, st, trk, label, col, scale):
    now = time.time()
    H, W = img.shape[:2]
    dt = now - st.get("t", now)
    st["t"] = now
    a = 1.0 - math.exp(-dt / 0.008) if dt > 0 else 1.0

    if trk is None:
        st["box"] = None
        return
    box, conf, fade, tid = trk
    tgt = np.asarray(box, np.float32) * scale
    if st.get("box") is None or st.get("tid") != tid:
        st["box"] = tgt.copy()
    else:
        st["box"] += (tgt - st["box"]) * a
    st["tid"] = tid

    x1, y1, x2, y2 = [int(v) for v in st["box"]]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(W - 1, x2), min(H - 1, y2)
    if x2 - x1 <= 10 or y2 - y1 <= 10:
        return
    dst = img if fade >= 0.98 else img.copy()
    th = max(2, W // 260)
    roi = dst[y1:y2, x1:x2]
    roi[:] = cv2.addWeighted(roi, 0.90, np.full_like(roi, col), 0.10, 0)
    cv2.rectangle(dst, (x1, y1), (x2, y2), col, 1, cv2.LINE_AA)
    L = max(14, int(min(x2 - x1, y2 - y1) * 0.28))
    for (cx, cy, dx, dy) in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(dst, (cx, cy), (cx + dx * L, cy), col, th + 1, cv2.LINE_AA)
        cv2.line(dst, (cx, cy), (cx, cy + dy * L), col, th + 1, cv2.LINE_AA)

    txt = label if label else f"PLAT ({conf * 100:.0f}%)"
    fs = max(0.52, W / 1100.0)
    (tw, thh), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
    ty = y1 - 10 if y1 - thh - 16 > 0 else y2 + thh + 16
    if ty + 8 > H:
        ty = min(H - 10, y1 + thh + 16)
    cv2.rectangle(dst, (x1, ty - thh - 8), (x1 + tw + 16, ty + 8), col, -1)
    cv2.putText(dst, txt, (x1 + 8, ty), cv2.FONT_HERSHEY_SIMPLEX, fs, (15, 15, 15), 2, cv2.LINE_AA)
    if dst is not img:
        cv2.addWeighted(dst, fade, img, 1.0 - fade, 0, img)


def draw_search(img, now):
    H, W = img.shape[:2]
    pulse = 0.5 + 0.5 * math.sin(now * 4.0)
    v = int(150 + 80 * pulse)
    col = (v, v, v)
    bw, bh = int(W * 0.42), int(H * 0.26)
    x1, y1 = (W - bw) // 2, int(H * 0.55) - bh // 2
    x2, y2 = x1 + bw, y1 + bh
    L = max(14, int(min(bw, bh) * 0.22))
    for (cx, cy, dx, dy) in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(img, (cx, cy), (cx + dx * L, cy), col, 2, cv2.LINE_AA)
        cv2.line(img, (cx, cy), (cx, cy + dy * L), col, 2, cv2.LINE_AA)
    txt = "MENCARI PLAT NOMOR..."
    fs = max(0.45, W / 1400.0)
    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
    cv2.putText(img, txt, ((W - tw) // 2, y2 + th + 12), cv2.FONT_HERSHEY_SIMPLEX, fs, col, 1, cv2.LINE_AA)


# =====================================================================
# ENGINE TERPADU
# =====================================================================
class Engine:
    IDLE, SCAN, CHECK, OPEN = "idle", "scanning", "check", "open"

    def __init__(self):
        self.lock = threading.RLock()
        self.ai_lock = threading.Lock()
        self.state = self.IDLE
        self.hw = self.store = self.detector = self.ocr = None
        self.cam = Camera()
        self.tracker = PlateTracker()
        self.ready = False
        self.err = ""

        self.live_text = ""
        self.live_conf = 0.0
        self.live_valid = False
        self.det_ms = 0.0
        self.ocr_ms = 0.0
        self.ocr_busy = False

        self.votes, self.total_reads = {}, 0
        self.last_read_t = 0.0
        self.lost_t = 0.0

        self.t_trigger = self.scan_t0 = self.open_at = 0.0
        self.cooldown_until = 0.0
        self.need_clear = False
        self.res = self._blank()

        self.started = False
        self.clients = 0
        self.clients_lock = threading.Lock()
        self.jcond = threading.Condition()
        self.jpg, self.jid = None, 0

    @staticmethod
    def _blank():
        return dict(
            plat="---",
            judul="Menunggu kendaraan",
            desk="Sensor masuk siaga. Kamera menyala otomatis saat kendaraan terdeteksi.",
            mode="idle",
            akurasi=0.0,
        )

    def start(self):
        if self.started:
            return
        self.started = True
        self.store = Store(Cfg.DB_PATH)
        self.hw = Hardware()
        try:
            if not os.path.exists(Cfg.PLATE_MODEL):
                raise FileNotFoundError(f"Model tidak ditemukan: {Cfg.PLATE_MODEL}")
            self.detector = YoloPlateDetector(Cfg.PLATE_MODEL)
            dummy = np.zeros((Cfg.CAM_H, Cfg.CAM_W, 3), np.uint8)
            self.detector.detect(dummy, has_active_track=True)
            t = time.monotonic()
            self.detector.detect(dummy, has_active_track=True)
            self.det_ms = (time.monotonic() - t) * 1000.0
            self.ocr = PlateOCR()
            self.ocr.read(np.full((50, 180, 3), 255, np.uint8))
            self.ready = True
            log.info("Semua modul AI & Hardware siap (DET ~%.0f ms).", self.det_ms)
        except Exception as e:
            self.err = str(e)[:120]
            log.error("Gagal inisialisasi AI: %s", e)

        atexit.register(self.shutdown)
        for fn in (self._sensor_loop, self._det_loop, self._trk_loop, self._ocr_loop, self._enc_loop):
            threading.Thread(target=fn, daemon=True).start()

    def shutdown(self):
        self.cam.stop()
        if self.hw:
            self.hw.cleanup()

    def _sensor_loop(self):
        s1_hits = s2_hits = 0
        lost_at = None
        while True:
            now = time.time()
            try:
                with self.lock:
                    st = self.state
                if st != self.SCAN:
                    lost_at = None

                if st == self.IDLE:
                    present = self.hw.s1_cm() < Cfg.S1_THRESH_CM
                    if self.need_clear:
                        if not present:
                            self.need_clear = False
                        s1_hits = 0
                    else:
                        s1_hits = s1_hits + 1 if present else 0
                        if s1_hits >= Cfg.S1_CONFIRM_HITS and now >= self.cooldown_until:
                            s1_hits = 0
                            with self.lock:
                                self._start_scan()

                elif st == self.SCAN:
                    if self.hw.s1_cm() < Cfg.S1_EXIT_CM:
                        lost_at = None
                    elif lost_at is None:
                        lost_at = now
                    elif now - lost_at > Cfg.S1_CLEAR_S:
                        lost_at = None
                        with self.lock:
                            self.state = self.IDLE
                            self._reset_live()
                            self.res = self._blank()
                        self.tracker.reset()
                        self.cam.stop()
                        log.info("Sensor S1 kosong -> kamera mati")

                elif st == self.OPEN:
                    close_now = False
                    if self.hw.s2_cm() < Cfg.S2_THRESH_CM:
                        s2_hits += 1
                        close_now = s2_hits >= 2
                    else:
                        s2_hits = 0
                    if now - self.open_at > Cfg.GATE_TIMEOUT_S:
                        close_now = True
                    if close_now:
                        s2_hits = 0
                        self._close_gate()
            except Exception as e:
                log.error("Sensor loop error: %s", e)
            time.sleep(0.05)

    def _reset_live(self):
        self.votes, self.total_reads = {}, 0
        self.live_text, self.live_conf, self.live_valid = "", 0.0, False
        self.last_read_t = 0.0

    def _start_scan(self):
        self._reset_live()
        self.t_trigger = self.scan_t0 = time.time()
        self.tracker.reset()
        self.cam.start()
        self.state = self.SCAN
        self.res = dict(plat="---", judul="Mencari plat nomor...",
                        desk="Kendaraan terdeteksi. Arahkan plat ke kamera.",
                        mode="scanning", akurasi=0.0)
        log.info("S1 aktif -> kamera menyala")

    def _scanning(self):
        return self.ready and self.state == self.SCAN and self.cam.run

    def _det_loop(self):
        last = -1
        while True:
            if not self._scanning():
                last = -1
                self.lost_t = 0.0
                if self.tracker.active():
                    self.tracker.reset()
                time.sleep(0.03)
                continue
            if self.ocr_busy:
                time.sleep(0.01)
                continue

            frame, fid = self.cam.wait_new(last, 0.25)
            if frame is None or fid == last:
                continue
            last = fid

            closeup_hit = None
            with self.ai_lock:
                if not self._scanning():
                    continue
                t_wall = time.time()
                t0 = time.monotonic()
                try:
                    det = self.detector.detect(frame, has_active_track=self.tracker.locked())
                    if det is None and not self.tracker.locked() and self.ocr is not None:
                        fb = self.detector.detect_closeup_text_band(frame, self.ocr)
                        if fb is not None:
                            det = (fb[0], fb[1])
                            closeup_hit = (fb[2], fb[3])
                except Exception as e:
                    log.error("detect error: %s", e)
                    time.sleep(0.05)
                    continue
                dt = time.monotonic() - t0

            self.det_ms = dt * 1000.0 if self.det_ms <= 0 else 0.7 * self.det_ms + 0.3 * dt * 1000.0
            self.tracker.ttl = max(Cfg.CONFIRM_TTL_S, 2.4 * self.det_ms / 1000.0 + 0.8)
            switched = self.tracker.update(det, time.time(), t_wall)
            if switched:
                with self.lock:
                    if self.state == self.SCAN:
                        self._reset_live()

            if closeup_hit is not None:
                ocr_res, crop = closeup_hit
                valid_plat, real_conf, raw_disp = ocr_res
                log.info("CLOSE-UP OCR %-12s | valid=%s | conf=%.1f%%", raw_disp, valid_plat, real_conf * 100.0)
                self.on_read(valid_plat, real_conf, raw_disp, crop)

            if self.tracker.locked():
                self.lost_t = 0.0
            else:
                now = time.time()
                if self.lost_t <= 0:
                    self.lost_t = now
                with self.lock:
                    if self.state == self.SCAN and now - self.lost_t > Cfg.LOST_CLEAR_S:
                        self._reset_live()
                        self.res.update(plat="---", judul="Mencari plat nomor...",
                                        desk="Arahkan plat nomor menghadap kamera.", akurasi=0.0)
            time.sleep(Cfg.DET_REFRESH_S)

    def _trk_loop(self):
        last = -1
        while True:
            if not (self.state == self.SCAN and self.cam.run):
                last = -1
                time.sleep(0.025)
                continue
            frame, fid = self.cam.wait_new(last, 0.20)
            if frame is None or fid == last:
                continue
            last = fid
            try:
                self.tracker.advance(frame, time.time())
            except Exception as e:
                log.error("tracker error: %s", e)

    def _ocr_loop(self):
        last = -1
        while True:
            if not self._scanning():
                last = -1
                time.sleep(0.02)
                continue
            rem_settle = Cfg.SCAN_SETTLE_S - (time.time() - self.scan_t0)
            if rem_settle > 0:
                with self.lock:
                    if self.state == self.SCAN:
                        self.res.update(
                            plat="---",
                            judul=f"Menstabilkan kamera ({rem_settle:.1f} dtk)...",
                            desk="Tahan posisi plat nomor agar fokus & pencahayaan optimal.",
                            akurasi=0.0,
                        )
                time.sleep(0.08)
                continue
            box = self.tracker.meter_box()
            if box is None:
                time.sleep(0.015)
                continue
            frame, fid = self.cam.wait_new(last, 0.25)
            if frame is None or fid == last:
                continue
            last = fid

            H, W = frame.shape[:2]
            x1, y1, x2, y2 = [float(v) for v in box]
            if x2 - x1 < Cfg.MIN_PLATE_W:
                continue

            px, py = int((x2 - x1) * 0.10), int((y2 - y1) * 0.12)
            crop = frame[max(0, int(y1) - py):min(H, int(y2) + py),
                         max(0, int(x1) - px):min(W, int(x2) + px)]
            if crop.size == 0:
                continue

            g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            g = cv2.resize(g, None, fx=48.0 / g.shape[0], fy=48.0 / g.shape[0],
                           interpolation=cv2.INTER_AREA)
            if cv2.Laplacian(g, cv2.CV_64F).var() < Cfg.MIN_SHARP:
                continue

            with self.ai_lock:
                if not self._scanning():
                    continue
                self.ocr_busy = True
                try:
                    t0 = time.monotonic()
                    result = self.ocr.read(crop)
                    self.ocr_ms = (time.monotonic() - t0) * 1000.0
                except Exception as e:
                    log.error("OCR error: %s", e)
                    result = None
                finally:
                    self.ocr_busy = False

            if result:
                valid_plat, real_conf, raw_disp = result
                log.info("OCR %-12s | valid=%s | conf=%.1f%% (%.0f ms)",
                         raw_disp, valid_plat or "-", real_conf * 100.0, self.ocr_ms)
                self.on_read(valid_plat, real_conf, raw_disp, crop)

    @staticmethod
    def _bayesian_consensus(scores):
        err_prod = 1.0
        for s in scores:
            p = min(0.985, max(0.05, float(s)))
            err_prod *= (1.0 - p)
        return min(0.996, 1.0 - err_prod)

    def on_read(self, valid_plat, real_conf, raw_disp, crop):
        with self.lock:
            if self.state != self.SCAN:
                return
            now = time.time()
            if (now - self.scan_t0) < Cfg.SCAN_SETTLE_S:
                return
            if self.last_read_t > 0 and now - self.last_read_t > Cfg.STALE_VOTE_S:
                self.votes, self.total_reads = {}, 0
            self.last_read_t = now

            if not valid_plat:
                if not self.live_valid:
                    self.live_text = raw_disp
                    self.live_conf = real_conf
                    self.res.update(
                        plat=raw_disp, mode="scanning", akurasi=round(real_conf * 100.0, 1),
                        judul=f"Membaca: {raw_disp} ({real_conf * 100:.1f}%)",
                        desk="Menyelaraskan format plat nomor Indonesia...")
                return

            if real_conf < Cfg.RAW_MIN_FRAME:
                return

            v = self.votes.setdefault(valid_plat, dict(scores=[], crop=None, cc=0.0))
            v["scores"].append(float(real_conf))
            if crop is not None and real_conf >= v["cc"]:
                v["crop"], v["cc"] = crop.copy(), float(real_conf)
            self.total_reads += 1

            top, tv = max(
                self.votes.items(),
                key=lambda kv: (len(kv[1]["scores"]), len(norm(kv[0])), sum(kv[1]["scores"]))
            )
            n = len(tv["scores"])
            combined_acc = self._bayesian_consensus(tv["scores"])

            self.live_text = top
            self.live_conf = combined_acc
            self.live_valid = True

            self.res.update(
                plat=top, mode="scanning", akurasi=round(combined_acc * 100.0, 1),
                judul=f"{top} ({combined_acc * 100:.1f}%) - Konfirmasi {n}/{Cfg.MIN_CONFIRM_VOTES}x",
                desk=f"Memverifikasi {n}/{Cfg.MIN_CONFIRM_VOTES}x bacaan stabil (Syarat: >90.0%)")

            if n < Cfg.MIN_CONFIRM_VOTES or combined_acc < Cfg.MIN_TABLE_ACC:
                return

            dur = (time.time() - self.t_trigger) * 1000.0
            final_crop = tv["crop"] if tv["crop"] is not None else crop
            self.state = self.CHECK
            self.res.update(
                plat=top, mode="detected", akurasi=round(combined_acc * 100.0, 1),
                judul=f"{top} Terverifikasi {combined_acc * 100:.1f}% ({dur / 1000:.1f} dtk)!",
                desk="Akurasi >90% tercapai. Membuka palang 90 derajat & menyimpan ke tabel...")
            log.info("LOLOS TABEL (>90%%): %s | akurasi=%.1f%% (%dx) | %.2f dtk",
                     top, combined_acc * 100.0, n, dur / 1000.0)

        threading.Thread(target=self._finalize_auto, args=(top, combined_acc, dur, final_crop),
                         daemon=True).start()

    def _finalize_auto(self, plat, conf, dur, crop):
        if float(conf) <= 0.90:
            with self.lock:
                self.state = self.SCAN
            return

        row_id = None
        try:
            row_id = self.store.save_entry(plat, "otomatis-masuk", dur, conf, "")
        except Exception as e:
            log.error("Gagal simpan database: %s", e)

        def _save_photo():
            try:
                if crop is not None and crop.size > 0 and row_id:
                    tgl_str, jam_str = time.strftime("%Y-%m-%d"), time.strftime("%H%M%S")
                    abs_dir = os.path.join(BASE_DIR, "static", "captures", tgl_str)
                    os.makedirs(abs_dir, exist_ok=True)
                    fname = f"{norm(plat) or 'PLAT'}_{jam_str}.jpg"
                    cv2.imwrite(os.path.join(abs_dir, fname), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                    self.store.update_image(row_id, f"captures/{tgl_str}/{fname}")
            except Exception as e:
                log.error("Gagal simpan foto: %s", e)
            if _push_plate_to_hostinger(plat, conf) and row_id:
                try:
                    with self.store._c() as c:
                        c.execute("UPDATE anpr_log SET synced = 1 WHERE id = ?", (int(row_id),))
                except Exception:
                    pass

        threading.Thread(target=_save_photo, daemon=True).start()

        try:
            self.hw.open_gate()
        except Exception as e:
            log.error("Gagal membuka palang: %s", e)

        with self.lock:
            self.open_at = time.time()
            self.state = self.OPEN
            self.res.update(plat=plat, mode="detected", akurasi=round(conf * 100.0, 1),
                            judul=f"Tercatat ({conf * 100:.1f}%) & Palang Terbuka 90 derajat",
                            desk=f"Selesai dalam {dur / 1000:.1f} detik. Data & foto tersimpan.")
        self.tracker.reset()
        self.cam.stop()

    def _close_gate(self):
        plat = self.res.get("plat", "---")
        try:
            self.hw.close_gate()
            self.store.log(plat, "palang-tutup", 0, 0)
        except Exception as e:
            log.error("Gagal menutup palang: %s", e)
        with self.lock:
            self.state = self.IDLE
            self._reset_live()
            self.cooldown_until = time.time() + Cfg.COOLDOWN_S
            self.need_clear = True
            self.res = self._blank()
            self.res.update(judul="Siklus selesai",
                            desk=f"{plat} melewati sensor keluar. Palang tertutup, LED mati.")
        log.info("S2 aktif -> palang tutup, LED mati")

    def status(self):
        with self.lock:
            r, st = dict(self.res), self.state
        text = {
            self.IDLE: "Standby - kamera mati (hemat daya)",
            self.SCAN: f"Kamera aktif - memindai | cahaya: {self.cam.adapter.mode}",
            self.CHECK: "Palang terbuka 90 derajat & menyimpan data",
            self.OPEN: "Palang terbuka 90 derajat - menunggu sensor keluar",
        }[st]
        if not self.ready:
            text = "Model belum siap - " + (self.err or "cek log")
        return {
            "status_text": text, "camera_active": self.cam.run,
            "plat_nomor": r["plat"], "judul_hasil": r["judul"],
            "deskripsi_hasil": r["desk"], "status_mode": r["mode"],
            "akurasi": r.get("akurasi", 0.0), "state": st,
            "cam_fps": round(self.cam.fps, 1),
            "det_ms": round(self.det_ms, 0), "ocr_ms": round(self.ocr_ms, 0),
        }

    def _enc_loop(self):
        st, last = {}, -1
        interval = 1.0 / max(10.0, Cfg.STREAM_FPS)
        sw = Cfg.STREAM_W
        params = [int(cv2.IMWRITE_JPEG_QUALITY), Cfg.JPEG_Q]
        while True:
            if self.clients <= 0 or not self.cam.run:
                if self.jpg is not None:
                    with self.jcond:
                        self.jpg = None
                last = -1
                st.clear()
                time.sleep(0.04)
                continue
            t0 = time.monotonic()
            frame, fid = self.cam.wait_new(last, 0.25)
            if frame is None or fid == last:
                continue
            last = fid
            try:
                H, W = frame.shape[:2]
                sh = int(round(sw * H / W))
                img = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA) if W != sw else frame.copy()
                now = time.time()
                scanning = self.state == self.SCAN
                trk = self.tracker.current(now) if scanning else None
                txt, conf, valid = self.live_text, self.live_conf, self.live_valid
                if txt and valid:
                    col = (60, 210, 80) if conf >= Cfg.MIN_TABLE_ACC else (40, 195, 255)
                    label = f"{txt} | {conf * 100:.1f}%"
                elif txt:
                    col = (40, 195, 255)
                    label = f"{txt} ({conf * 100:.1f}%)"
                else:
                    col = (255, 180, 40)
                    label = ""
                draw_overlay(img, st, trk, label, col, sw / float(W))
                if scanning and trk is None:
                    draw_search(img, now)

                hud = (f"LIVE {self.cam.fps:.0f} FPS | {self.cam.adapter.mode} | "
                       f"DET {self.det_ms:.0f}ms | OCR {self.ocr_ms:.0f}ms")
                (tw, th), _ = cv2.getTextSize(hud, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
                cv2.rectangle(img, (10, 10), (26 + tw, th + 22), (20, 20, 20), -1)
                cv2.circle(img, (20, 10 + (th + 12) // 2), 4, (50, 50, 240), -1, cv2.LINE_AA)
                cv2.putText(img, hud, (30, th + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                            (255, 255, 255), 1, cv2.LINE_AA)
                if scanning:
                    bar = int(sw * min(1.0, (now - self.scan_t0) / 5.0))
                    cv2.rectangle(img, (0, sh - 4), (bar, sh), col, -1)

                ok, buf = cv2.imencode(".jpg", img, params)
                if ok:
                    with self.jcond:
                        self.jpg = buf.tobytes()
                        self.jid += 1
                        self.jcond.notify_all()
            except Exception as e:
                log.error("Encoder error: %s", e)
            dt = time.monotonic() - t0
            if dt < interval:
                time.sleep(interval - dt)

    def stream(self):
        with self.clients_lock:
            self.clients += 1
        last = -1
        try:
            while self.cam.run:
                with self.jcond:
                    self.jcond.wait_for(lambda: self.jid != last and self.jpg is not None, 1.0)
                    jpg, jid = self.jpg, self.jid
                if jpg is None or jid == last:
                    continue
                last = jid
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
        finally:
            with self.clients_lock:
                self.clients = max(0, self.clients - 1)


app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
    static_folder=os.path.join(BASE_DIR, "static"),
)
try:
    from flask_cors import CORS
    CORS(app)
except Exception:
    pass

engine = Engine()


@app.route("/", endpoint="dashboard")
def page_dashboard():
    return render_template("dashboard.html", **engine.store.get_dashboard_data(limit=15))


@app.route("/riwayat", endpoint="riwayat")
def page_riwayat():
    stats = engine.store.get_dashboard_data(limit=100)
    rows = stats["riwayat_terbaru"]
    return render_template("riwayat.html", riwayat=rows, riwayat_list=rows, riwayat_masuk=rows, data=rows, **stats)


@app.route("/api/dashboard-stats")
def api_dashboard_stats():
    resp = jsonify(engine.store.get_dashboard_data(limit=15))
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.route("/api/anpr-status")
def api_status():
    resp = jsonify(engine.status())
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.route("/video_feed")
def video_feed():
    resp = Response(engine.stream(), mimetype="multipart/x-mixed-replace; boundary=frame")
    resp.headers["Cache-Control"] = "no-store"
    resp.headers["X-Accel-Buffering"] = "no"
    return resp


@app.route("/api/test-servo", methods=["POST"])
def api_test_servo():
    def _pulse():
        engine.hw.open_gate()
        time.sleep(2.0)
        engine.hw.close_gate()
    threading.Thread(target=_pulse, daemon=True).start()
    return jsonify({"ok": True})


def _build_csv_text(rows, host):
    buf = io.StringIO()
    buf.write("\ufeff")
    buf.write("No,Plat Nomor,Tanggal Masuk,Jam Masuk,Akurasi (%),Durasi Deteksi (Detik),Status,File Gambar,URL Gambar\r\n")
    for idx, r in enumerate(rows, start=1):
        fname = os.path.basename(r["gambar_rel"]) if r["gambar_rel"] else "Belum ada foto"
        url = f"{host}{r['gambar_url']}" if r["gambar_url"] else "-"
        acc_str = f"{r['akurasi']}%" if r["akurasi"] > 0 else "Data Lama"
        buf.write(
            f'{idx},"{r["plat_nomor"]}",="{r["tanggal_masuk"]}",="{r["jam_masuk"]}",'
            f'"{acc_str}",{r["durasi_detik"]},"{r["status"]}","{fname}","{url}"\r\n'
        )
    return buf.getvalue()


def _build_excel_bytes(rows, tgl):
    try:
        import openpyxl
        from openpyxl.drawing.image import Image as XLImage
        from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    except ImportError:
        return None

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = f"Riwayat_{tgl}"
    headers = ["No", "Plat Nomor", "Tanggal Masuk", "Jam Masuk", "Akurasi (%)", "Durasi (Detik)", "Status", "Gambar Plat", "Nama File"]
    ws.append(headers)

    thin = Side(style="thin", color="CBD5E1")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    hdr_fill = PatternFill("solid", fgColor="1E3A8A")
    hdr_font = Font(bold=True, color="FFFFFF", size=11)

    for c_idx in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=c_idx)
        cell.fill = hdr_fill
        cell.font = hdr_font
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = border
    ws.row_dimensions[1].height = 28

    for idx, r in enumerate(rows, start=1):
        row_num = idx + 1
        acc_str = f"{r['akurasi']}%" if r["akurasi"] > 0 else "Data Lama"
        fname = os.path.basename(r["gambar_rel"]) if r["gambar_rel"] else "-"
        ws.append([idx, r["plat_nomor"], r["tanggal_masuk"], r["jam_masuk"], acc_str, r["durasi_detik"], r["status"], "", fname])
        ws.row_dimensions[row_num].height = 46
        for c_idx in range(1, len(headers) + 1):
            cell = ws.cell(row=row_num, column=c_idx)
            cell.border = border
            cell.alignment = Alignment(horizontal="center" if c_idx != 9 else "left", vertical="center")
        if r["gambar_rel"]:
            abs_img = os.path.join(BASE_DIR, "static", r["gambar_rel"])
            if os.path.exists(abs_img):
                try:
                    xl_img = XLImage(abs_img)
                    xl_img.width = 135
                    xl_img.height = 52
                    ws.add_image(xl_img, f"H{row_num}")
                except Exception:
                    ws.cell(row=row_num, column=8, value=fname)

    for i, w in enumerate([6, 16, 15, 13, 13, 14, 12, 22, 26], start=1):
        ws.column_dimensions[openpyxl.utils.get_column_letter(i)].width = w

    out = io.BytesIO()
    wb.save(out)
    out.seek(0)
    return out.getvalue()


@app.route("/api/export-csv")
def api_export_csv():
    tgl = request.args.get("tanggal") or time.strftime("%Y-%m-%d")
    stats = engine.store.get_dashboard_data(limit=5000, tanggal=tgl)
    resp = Response(_build_csv_text(stats["riwayat_terbaru"], request.host_url.rstrip("/")), mimetype="text/csv; charset=utf-8")
    resp.headers["Content-Disposition"] = f'attachment; filename="riwayat_plat_{tgl}.csv"'
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.route("/api/export-bundle")
def api_export_bundle():
    tgl = request.args.get("tanggal") or time.strftime("%Y-%m-%d")
    stats = engine.store.get_dashboard_data(limit=5000, tanggal=tgl)
    rows = stats["riwayat_terbaru"]
    host = request.host_url.rstrip("/")

    mem_zip = io.BytesIO()
    with zipfile.ZipFile(mem_zip, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"riwayat_plat_{tgl}.csv", _build_csv_text(rows, host).encode("utf-8"))
        xlsx_bytes = _build_excel_bytes(rows, tgl)
        if xlsx_bytes:
            zf.writestr(f"riwayat_plat_bergambar_{tgl}.xlsx", xlsx_bytes)
        added = set()
        for r in rows:
            rel = r["gambar_rel"]
            if rel:
                abs_img = os.path.join(BASE_DIR, "static", rel)
                if os.path.exists(abs_img):
                    arc = f"gambar_plat/{os.path.basename(abs_img)}"
                    if arc not in added:
                        zf.write(abs_img, arcname=arc)
                        added.add(arc)
    mem_zip.seek(0)
    resp = Response(mem_zip.getvalue(), mimetype="application/zip")
    resp.headers["Content-Disposition"] = f'attachment; filename="data_dan_gambar_plat_{tgl}.zip"'
    resp.headers["Cache-Control"] = "no-store"
    return resp



def _hostinger_retry_worker(db_path):
    while True:
        time.sleep(10.0)
        try:
            with sqlite3.connect(db_path, timeout=5) as c:
                rows = c.execute(
                    "SELECT id, plat, conf FROM anpr_log "
                    "WHERE synced = 0 AND status = 'otomatis-masuk' AND conf > 0.90 "
                    "ORDER BY id ASC LIMIT 10"
                ).fetchall()
            for rid, plat, conf in rows:
                if _push_plate_to_hostinger(plat, conf):
                    with sqlite3.connect(db_path, timeout=5) as c:
                        c.execute("UPDATE anpr_log SET synced = 1 WHERE id = ?", (int(rid),))
        except Exception:
            pass

if __name__ == "__main__":
    engine.start()
    threading.Thread(target=_hostinger_retry_worker, args=(Cfg.DB_PATH,), daemon=True).start()
    print("\n" + "=" * 68)
    print("  SISTEM ANPR TRUCKSCAN v15.0 (ADAPTIVE CLOSE-UP & REAL-TIME TRACKING)")
    print("  Website Utama : https://anpr.pbltifnganjuk.com/")
    print("=" * 68 + "\n", flush=True)
    app.run(host="0.0.0.0", port=5000, threaded=True, use_reloader=False)
nano +300 ~/anpr_project/anpr_engine.pynano +300 ~/anpr_project/anpr_engine.py
