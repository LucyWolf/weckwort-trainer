#!/usr/bin/env python3
"""Weckwort-Trainer

Ein Container, zwei Aufgaben:
  * Weboberflaeche (Port 8750): eigene Stimme aufnehmen, trainieren, Aufnahmen
    vom Echo/Satelliten nachhoeren und einsortieren.
  * Weckwort-Dienst fuer Home Assistant (Wyoming, Port 10400): erkennt das
    Weckwort mit dem vortrainierten openWakeWord-Modell plus dem auf die eigene
    Stimme trainierten Verifier.

Alles bleibt lokal: Aufnahmen und Modell liegen nur im Datenordner (/data).
"""
import asyncio, base64, collections, glob, hmac, io, json, logging, os, pickle, re
import threading, time, urllib.parse, wave
import http.server, socketserver, ssl

import numpy as np
import openwakeword
from openwakeword import Model
from openwakeword.custom_verifier_model import get_reference_clip_features, train_verifier_model
from wyoming.audio import AudioChunk, AudioChunkConverter, AudioStart, AudioStop
from wyoming.event import Event
from wyoming.info import Attribution, Describe, Info, WakeModel, WakeProgram
from wyoming.server import AsyncEventHandler, AsyncServer
from wyoming.wake import Detect, Detection, NotDetected

# ---------------------------------------------------------------- Einstellungen
def env(name, default):
    return os.environ.get(name, default)

DATA = env("DATA_DIR", "/data")
POS, NEG, DOT = (os.path.join(DATA, d) for d in ("positive", "negative", "echo"))
MODELS = os.path.join(DATA, "models")
VERIFIER = os.path.join(MODELS, "verifier.joblib")
TRAIN_INFO = os.path.join(MODELS, "training.json")

BASE_WORDS = {"hey_jarvis": "Hey Jarvis", "alexa": "Alexa",
              "hey_mycroft": "Hey Mycroft", "hey_rhasspy": "Hey Rhasspy"}
BASE = env("BASE_WAKE_WORD", "hey_jarvis")
if BASE not in BASE_WORDS:
    raise SystemExit("BASE_WAKE_WORD muss eines davon sein: " + ", ".join(BASE_WORDS))
PHRASE = BASE_WORDS[BASE]
KEY = BASE + "_v0.1"
RES = os.path.join(os.path.dirname(openwakeword.__file__), "resources", "models")
BASE_MODEL = os.path.join(RES, KEY + ".onnx")
WAKE_NAME = env("WAKE_NAME", BASE + "_eigene_stimme")

THRESHOLD = float(env("THRESHOLD", "0.5"))
# Ab welchem Wert des Grundmodells der Verifier gefragt wird. Niedrig, damit auch
# Rufe ankommen, die das Grundmodell wegen ungewohnter Aussprache schwach bewertet.
VER_THRESHOLD = float(env("VERIFIER_THRESHOLD", "0.15"))
# Ab welchem Wert ein Stueck einer positiven Aufnahme ins Training geht.
# openWakeWord nimmt hier 0.5 - dann lernt der Verifier nur, was ohnehin erkannt wird.
POS_FEATURE_THRESHOLD = float(env("TRAIN_POSITIVE_THRESHOLD", "0.1"))
WYOMING_PORT = int(env("WYOMING_PORT", "10400"))
WEB_PORT = int(env("WEB_PORT", "8750"))
HTTPS = env("HTTPS", "1") == "1"
UI_PASSWORD = env("UI_PASSWORD", "")
SAVE_CLIPS = env("SAVE_CLIPS", "1") == "1"
MAX_ECHO_CLIPS = int(env("MAX_ECHO_CLIPS", "300"))
NEAR_MISS = float(env("NEAR_MISS", "0.15"))

FRAME = 1280          # 80 ms bei 16 kHz
REFRACTORY = 2.0      # Sekunden Pause nach einer Erkennung
MIN_POS, MIN_NEG = 10, 5

log = logging.getLogger("weckwort")
for d in (POS, NEG, DOT, MODELS):
    os.makedirs(d, exist_ok=True)


# ---------------------------------------------------------------- Modelle
# Home Assistant verbindet sich bei jedem Durchlauf neu. Modelle werden deshalb
# wiederverwendet; nach einem Training bekommt jede Verbindung beim naechsten
# Ton-Strom das neue.
_pool_lock = threading.Lock()
_version = 0
_idle = []


def make_model(with_verifier=True):
    kw = {}
    if with_verifier and os.path.exists(VERIFIER):
        kw = dict(custom_verifier_models={KEY: VERIFIER}, custom_verifier_threshold=VER_THRESHOLD)
    return Model(wakeword_models=[BASE_MODEL], inference_framework="onnx", **kw)


def take_model():
    with _pool_lock:
        while _idle:
            v, m = _idle.pop()
            if v == _version:
                return v, m
        v = _version
    log.info("Lade Modell (Stand %d, Verifier: %s)", v, "ja" if os.path.exists(VERIFIER) else "nein")
    return v, make_model()


def give_back(v, m):
    with _pool_lock:
        if v == _version:
            _idle.append((v, m))


def new_version():
    global _version
    with _pool_lock:
        _version += 1
        _idle.clear()


# ---------------------------------------------------------------- Dateien
NAME_RE = re.compile(r"^[a-z]+_\d+(_[0-9.]+)?\.wav$")
DIRS = {"positive": POS, "negative": NEG, "echo": DOT}


def wavs(d):
    return sorted(glob.glob(os.path.join(d, "*.wav")))


def write_wav(path, samples):
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
        w.writeframes(samples.astype(np.int16).tobytes())


def save_echo_clip(samples, kind, score):
    write_wav(os.path.join(DOT, "%s_%d_%.2f.wav" % (kind, int(time.time() * 1000), score)), samples)
    old = wavs(DOT)
    old.sort(key=os.path.getmtime)
    for f in old[:-MAX_ECHO_CLIPS]:
        os.remove(f)


# ---------------------------------------------------------------- Training
_train_lock = threading.Lock()


def best_score(model, path):
    with wave.open(path) as w:
        dat = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    model.reset()
    best = 0.0
    for i in range(0, len(dat) - FRAME, FRAME):
        best = max(best, float(model.predict(dat[i:i + FRAME])[KEY]))
    return best


def train():
    pos, neg = wavs(POS), wavs(NEG)
    if len(pos) < MIN_POS or len(neg) < MIN_NEG:
        return {"ok": False, "error": "Zu wenig Aufnahmen: mindestens %d × „%s“ und %d andere."
                % (MIN_POS, PHRASE, MIN_NEG)}
    if not _train_lock.acquire(blocking=False):
        return {"ok": False, "error": "Es läuft schon ein Training."}
    try:
        t0 = time.time()
        oww = make_model(with_verifier=False)
        pos_feats, used = [], 0
        for c in pos:
            f = get_reference_clip_features(c, oww, KEY, threshold=POS_FEATURE_THRESHOLD, N=5)
            if len(f):
                used += 1
                pos_feats.append(f)
        if not pos_feats:
            return {"ok": False, "error": "In keiner Aufnahme war das Weckwort zu finden. "
                    "Sind es wirklich Aufnahmen von „%s“?" % PHRASE}
        neg_feats = [get_reference_clip_features(c, oww, KEY, threshold=0.0, N=1) for c in neg]
        P, N = np.vstack(pos_feats), np.vstack(neg_feats)
        clf = train_verifier_model(np.vstack((P, N)), np.array([1] * len(P) + [0] * len(N)))
        tmp = VERIFIER + ".neu"
        with open(tmp, "wb") as f:
            pickle.dump(clf, f)

        # Selbsttest auf den eigenen Aufnahmen, vorher und nachher
        test = Model(wakeword_models=[BASE_MODEL], inference_framework="onnx",
                     custom_verifier_models={KEY: tmp}, custom_verifier_threshold=VER_THRESHOLD)
        before = {"pos": sum(best_score(oww, c) >= THRESHOLD for c in pos),
                  "neg": sum(best_score(oww, c) >= THRESHOLD for c in neg)}
        after = {"pos": sum(best_score(test, c) >= THRESHOLD for c in pos),
                 "neg": sum(best_score(test, c) >= THRESHOLD for c in neg)}
        os.replace(tmp, VERIFIER)
        info = {"ok": True, "time": int(time.time()), "seconds": round(time.time() - t0, 1),
                "positive": len(pos), "positive_used": used, "negative": len(neg),
                "before": before, "after": after}
        with open(TRAIN_INFO, "w") as f:
            json.dump(info, f)
        new_version()
        log.info("Training fertig: %s", info)
        return info
    except Exception as e:  # noqa: BLE001 - Fehler soll in der Oberflaeche stehen
        log.exception("Training fehlgeschlagen")
        return {"ok": False, "error": str(e)}
    finally:
        _train_lock.release()


# ---------------------------------------------------------------- Wyoming
class WakeHandler(AsyncEventHandler):
    def __init__(self, info_event, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.info_event = info_event
        self.converter = AudioChunkConverter(rate=16000, width=2, channels=1)
        self.version, self.model = take_model()
        self.peer = self.writer.get_extra_info("peername")
        self.chunks = 0
        self._reset()

    def _reset(self):
        if self.version != _version:      # inzwischen neu trainiert
            give_back(self.version, self.model)
            self.version, self.model = take_model()
        self.model.reset()
        self.buf = np.zeros(0, dtype=np.int16)
        self.ring = collections.deque(maxlen=int(3 * 16000 / FRAME))
        self.detected = False
        self.last_detect = 0.0
        self.peak, self.peak_at = 0.0, 0.0

    async def disconnect(self):
        if self.chunks:
            log.info("Verbindung von %s beendet (%d Audio-Stücke)", self.peer, self.chunks)
        if self.model is not None:
            give_back(self.version, self.model)
            self.model = None

    async def handle_event(self, event: Event) -> bool:
        if Describe.is_type(event.type):
            await self.write_event(self.info_event)
        elif Detect.is_type(event.type):
            pass
        elif AudioStart.is_type(event.type):
            log.info("Ton-Strom von %s beginnt", self.peer)
            self._reset()
        elif AudioChunk.is_type(event.type):
            self.chunks += 1
            chunk = self.converter.convert(AudioChunk.from_event(event))
            self.buf = np.concatenate([self.buf, np.frombuffer(chunk.audio, dtype=np.int16)])
            while len(self.buf) >= FRAME:
                frame, self.buf = self.buf[:FRAME], self.buf[FRAME:]
                self.ring.append(frame)
                score = float(self.model.predict(frame)[KEY])
                now = time.monotonic()
                if score > self.peak:
                    self.peak, self.peak_at = score, now
                if score >= THRESHOLD and now - self.last_detect > REFRACTORY:
                    self.last_detect, self.detected = now, True
                    log.info("ERKANNT (%.2f)", score)
                    await self.write_event(Detection(name=WAKE_NAME, timestamp=chunk.timestamp).event())
                    if SAVE_CLIPS:
                        save_echo_clip(np.concatenate(list(self.ring)), "treffer", score)
                    self.peak = 0.0
                elif self.peak >= NEAR_MISS and now - self.peak_at > 1.0:
                    if SAVE_CLIPS and now - self.last_detect > REFRACTORY:
                        log.info("knapp daneben (%.2f)", self.peak)
                        save_echo_clip(np.concatenate(list(self.ring)), "knapp", self.peak)
                    self.peak = 0.0
        elif AudioStop.is_type(event.type):
            if not self.detected:
                await self.write_event(NotDetected().event())
        return True


def info_event():
    attr = Attribution(name="openWakeWord + Weckwort-Trainer",
                       url="https://github.com/LucyWolf/weckwort-trainer")
    return Info(wake=[WakeProgram(
        name="weckwort-trainer", description="%s, auf die eigene Stimme trainiert" % PHRASE,
        attribution=attr, installed=True, version="1.0.0",
        models=[WakeModel(name=WAKE_NAME, description="%s (eigene Stimme)" % PHRASE,
                          attribution=attr, installed=True, version="1.0.0",
                          languages=["de", "en"], phrase=PHRASE)])]).event()


# ---------------------------------------------------------------- Weboberflaeche
WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")


def status():
    info = None
    if os.path.exists(TRAIN_INFO):
        with open(TRAIN_INFO) as f:
            info = json.load(f)
    return {"phrase": PHRASE, "wake_name": WAKE_NAME, "trained": os.path.exists(VERIFIER),
            "training": info, "threshold": THRESHOLD, "min_pos": MIN_POS, "min_neg": MIN_NEG,
            "counts": {k: len(wavs(d)) for k, d in DIRS.items()}}


class Web(http.server.BaseHTTPRequestHandler):
    server_version = "weckwort-trainer"

    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body)
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _auth(self):
        if not UI_PASSWORD:
            return True
        h = self.headers.get("Authorization", "")
        if h.startswith("Basic "):
            try:
                pw = base64.b64decode(h[6:]).decode("utf-8").split(":", 1)[1]
                if hmac.compare_digest(pw, UI_PASSWORD):
                    return True
            except Exception:  # noqa: BLE001
                pass
        self.send_response(401)
        self.send_header("WWW-Authenticate", 'Basic realm="Weckwort-Trainer"')
        self.send_header("Content-Length", "0")
        self.end_headers()
        return False

    def _file(self, label, name):
        if label not in DIRS or not NAME_RE.match(name or ""):
            return None
        p = os.path.join(DIRS[label], name)
        return p if os.path.exists(p) else None

    def do_GET(self):
        if not self._auth():
            return
        u = urllib.parse.urlparse(self.path)
        q = urllib.parse.parse_qs(u.query)
        if u.path in ("/", "/index.html"):
            with open(os.path.join(WEB_DIR, "index.html"), "rb") as f:
                self._send(200, f.read(), "text/html; charset=utf-8")
        elif u.path == "/api/status":
            self._send(200, status())
        elif u.path == "/api/list":
            label = q.get("label", [""])[0]
            if label not in DIRS:
                return self._send(400, {"error": "label"})
            files = sorted(wavs(DIRS[label]), key=os.path.getmtime, reverse=True)
            self._send(200, [os.path.basename(f) for f in files])
        elif u.path == "/api/audio":
            p = self._file(q.get("label", [""])[0], q.get("name", [""])[0])
            if not p:
                return self._send(404, {"error": "nicht gefunden"})
            with open(p, "rb") as f:
                self._send(200, f.read(), "audio/wav")
        else:
            self._send(404, {"error": "nicht gefunden"})

    def do_POST(self):
        if not self._auth():
            return
        u = urllib.parse.urlparse(self.path)
        q = urllib.parse.parse_qs(u.query)
        length = int(self.headers.get("Content-Length", 0) or 0)
        if length > 5_000_000:
            return self._send(413, {"error": "zu groß"})
        body = self.rfile.read(length)
        if u.path == "/api/upload":
            label = q.get("label", [""])[0]
            if label not in ("positive", "negative"):
                return self._send(400, {"error": "label"})
            try:
                with wave.open(io.BytesIO(body)) as w:
                    if (w.getnchannels(), w.getsampwidth(), w.getframerate()) != (1, 2, 16000):
                        raise ValueError("WAV muss 16 kHz, 16 Bit, mono sein")
                    if w.getnframes() < 8000:
                        raise ValueError("zu kurz")
            except Exception as e:  # noqa: BLE001
                return self._send(400, {"error": str(e)})
            name = "%s_%d.wav" % (label, int(time.time() * 1000))
            with open(os.path.join(DIRS[label], name), "wb") as f:
                f.write(body)
            self._send(200, {"ok": True, "name": name, "counts": status()["counts"]})
        elif u.path == "/api/train":
            res = train()
            self._send(200 if res.get("ok") else 400, res)
        elif u.path == "/api/move":
            src = self._file(q.get("label", [""])[0], q.get("name", [""])[0])
            to = q.get("to", [""])[0]
            if not src or to not in ("positive", "negative", "delete"):
                return self._send(400, {"error": "ungültig"})
            if to == "delete":
                os.remove(src)
            else:
                os.replace(src, os.path.join(DIRS[to], "%s_%d.wav" % (to, int(time.time() * 1000))))
            self._send(200, {"ok": True, "counts": status()["counts"]})
        else:
            self._send(404, {"error": "nicht gefunden"})


class ThreadingServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


def tls_context():
    """Mikrofon im Browser gibt es nur ueber HTTPS (oder localhost).
    Ohne eigenes Zertifikat wird einmalig ein selbst signiertes erzeugt."""
    d = os.path.join(DATA, "tls")
    cert, key = os.path.join(d, "cert.pem"), os.path.join(d, "key.pem")
    if not (os.path.exists(cert) and os.path.exists(key)):
        os.makedirs(d, exist_ok=True)
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.x509.oid import NameOID
        import datetime
        k = ec.generate_private_key(ec.SECP256R1())
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "weckwort-trainer")])
        now = datetime.datetime.now(datetime.timezone.utc)
        c = (x509.CertificateBuilder().subject_name(name).issuer_name(name)
             .public_key(k.public_key()).serial_number(x509.random_serial_number())
             .not_valid_before(now).not_valid_after(now + datetime.timedelta(days=3650))
             .sign(k, hashes.SHA256()))
        with open(key, "wb") as f:
            f.write(k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                    serialization.NoEncryption()))
        os.chmod(key, 0o600)
        with open(cert, "wb") as f:
            f.write(c.public_bytes(serialization.Encoding.PEM))
        log.info("Selbst signiertes Zertifikat erzeugt")
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(cert, key)
    return ctx


def run_web():
    srv = ThreadingServer(("0.0.0.0", WEB_PORT), Web)
    if HTTPS:
        srv.socket = tls_context().wrap_socket(srv.socket, server_side=True)
    log.info("Weboberfläche: %s://<server>:%d", "https" if HTTPS else "http", WEB_PORT)
    srv.serve_forever()


# ---------------------------------------------------------------- Start
async def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    threading.Thread(target=run_web, daemon=True).start()
    ev = info_event()
    log.info("Weckwort-Dienst „%s“ (%s) auf Port %d – Schwelle %.2f, Verifier ab %.2f, trainiert: %s",
             WAKE_NAME, PHRASE, WYOMING_PORT, THRESHOLD, VER_THRESHOLD,
             "ja" if os.path.exists(VERIFIER) else "nein (nur Grundmodell)")
    server = AsyncServer.from_uri("tcp://0.0.0.0:%d" % WYOMING_PORT)
    await server.run(lambda r, w: WakeHandler(ev, r, w))


if __name__ == "__main__":
    asyncio.run(main())
