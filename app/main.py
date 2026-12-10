#!/usr/bin/env python3
"""Weckwort-Trainer

Ein Container, zwei Aufgaben:
  * Weboberflaeche (Port 8750): Personen anlegen, ihre Stimme aufnehmen,
    trainieren, Aufnahmen vom Echo/Satelliten nachhoeren und einsortieren.
  * Weckwort-Dienst fuer Home Assistant (Wyoming, Port 10400): erkennt das
    Weckwort mit dem vortrainierten openWakeWord-Modell plus einem Verifier je
    Person und merkt sich, wer gerufen hat.

Alles bleibt lokal: Aufnahmen und Modelle liegen nur im Datenordner (/data).
"""
import asyncio, base64, collections, glob, hmac, io, json, logging, os, pickle, re, shutil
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
PEOPLE = os.path.join(DATA, "personen")     # personen/<id>/{name, positive/, verifier.joblib, training.json}
NEG = os.path.join(DATA, "negative")         # "etwas anderes" - fuer alle Personen gemeinsam
DOT = os.path.join(DATA, "echo")             # vom Lautsprecher gehoert
TRAIN_INFO = os.path.join(DATA, "training.json")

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
# Ab welchem Wert des Grundmodells die Verifier gefragt werden. Niedrig, damit auch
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
FIRST_PERSON = env("FIRST_PERSON", "Ich")   # Name fuer Aufnahmen aus der Fassung ohne Personen

FRAME = 1280          # 80 ms bei 16 kHz
REFRACTORY = 2.0      # Sekunden Pause nach einer Erkennung
MIN_POS, MIN_NEG = 10, 5

log = logging.getLogger("weckwort")
for d in (PEOPLE, NEG, DOT):
    os.makedirs(d, exist_ok=True)


# ---------------------------------------------------------------- Personen
ID_RE = re.compile(r"^[a-z0-9]{1,24}$")


def person_dir(pid, *sub):
    return os.path.join(PEOPLE, pid, *sub)


def people():
    """{id: Anzeigename}, nach Name sortiert."""
    out = {}
    for d in sorted(glob.glob(os.path.join(PEOPLE, "*"))):
        pid = os.path.basename(d)
        if ID_RE.match(pid) and os.path.isdir(d):
            try:
                with open(os.path.join(d, "name"), encoding="utf-8") as f:
                    out[pid] = f.read().strip() or pid
            except OSError:
                out[pid] = pid
    return dict(sorted(out.items(), key=lambda kv: kv[1].lower()))


def clean_name(name):
    name = " ".join((name or "").split())
    if not 1 <= len(name) <= 30 or any(ord(c) < 32 for c in name):
        raise ValueError("Der Name muss 1 bis 30 Zeichen lang sein.")
    return name


def add_person(name):
    name = clean_name(name)
    if name.lower() in (n.lower() for n in people().values()):
        raise ValueError("„%s“ gibt es schon." % name)
    base = name.lower()
    for a, b in (("ä", "ae"), ("ö", "oe"), ("ü", "ue"), ("ß", "ss")):
        base = base.replace(a, b)
    base = re.sub(r"[^a-z0-9]", "", base)[:20] or "person"
    pid, n = base, 2
    while os.path.exists(person_dir(pid)):
        pid, n = "%s%d" % (base, n), n + 1
    os.makedirs(person_dir(pid, "positive"))
    with open(person_dir(pid, "name"), "w", encoding="utf-8") as f:
        f.write(name)
    return pid


def rename_person(pid, name):
    name = clean_name(name)
    if any(n.lower() == name.lower() and p != pid for p, n in people().items()):
        raise ValueError("„%s“ gibt es schon." % name)
    with open(person_dir(pid, "name"), "w", encoding="utf-8") as f:
        f.write(name)


def migrate():
    """Fassung 1 hatte nur eine Person: data/positive + data/models/verifier.joblib."""
    old_pos, old_models = os.path.join(DATA, "positive"), os.path.join(DATA, "models")
    if not os.path.isdir(old_pos) or people():
        return
    pid = add_person(FIRST_PERSON)
    for f in glob.glob(os.path.join(old_pos, "*.wav")):
        os.replace(f, person_dir(pid, "positive", os.path.basename(f)))
    if not os.listdir(old_pos):
        os.rmdir(old_pos)
    old_ver = os.path.join(old_models, "verifier.joblib")
    if os.path.exists(old_ver):
        os.replace(old_ver, person_dir(pid, "verifier.joblib"))
    shutil.rmtree(old_models, ignore_errors=True)
    log.info("Bisherige Aufnahmen und Training gehören jetzt zu „%s“", FIRST_PERSON)


# ---------------------------------------------------------------- Erkennung
class Detector:
    """Grundmodell + ein Verifier je Person. Liefert (Wert, Person).

    Wie openWakeWord selbst: Unter VER_THRESHOLD zaehlt der Wert des Grundmodells,
    darueber entscheidet der Verifier - hier der von der Person, die am besten passt."""

    def __init__(self, verifiers):
        self.model = Model(wakeword_models=[BASE_MODEL], inference_framework="onnx")
        self.verifiers = verifiers

    def reset(self):
        self.model.reset()

    def predict(self, frame):
        base = float(self.model.predict(frame)[KEY])
        if not self.verifiers or base < VER_THRESHOLD:
            return base, None
        feats = self.model.preprocessor.get_features(self.model.model_inputs[KEY])
        best, who = 0.0, None
        for pid, clf in self.verifiers.items():
            p = float(clf.predict_proba(feats)[0][-1])
            if p > best:
                best, who = p, pid
        return best, who


def load_verifiers(paths=None):
    out = {}
    for pid in people():
        p = (paths or {}).get(pid) or person_dir(pid, "verifier.joblib")
        if os.path.exists(p):
            with open(p, "rb") as f:
                out[pid] = pickle.load(f)
    return out


# Home Assistant verbindet sich bei jedem Durchlauf neu. Modelle werden deshalb
# wiederverwendet; nach einem Training bekommt jede Verbindung beim naechsten
# Ton-Strom das neue.
_pool_lock = threading.Lock()
_version = 0
_verifiers = None
_idle = []


def take_model():
    global _verifiers
    with _pool_lock:
        while _idle:
            v, m = _idle.pop()
            if v == _version:
                return v, m
        v = _version
        if _verifiers is None:
            _verifiers = load_verifiers()
            log.info("Verifier geladen: %s", ", ".join(people()[p] for p in _verifiers) or "keine")
        ver = _verifiers
    return v, Detector(ver)


def give_back(v, m):
    with _pool_lock:
        if v == _version:
            _idle.append((v, m))


def new_version():
    global _version, _verifiers
    with _pool_lock:
        _version += 1
        _verifiers = None
        _idle.clear()


recent = collections.deque(maxlen=20)        # zuletzt erkannt: wer, wann, Wert


# ---------------------------------------------------------------- Dateien
NAME_RE = re.compile(r"^[a-z]+_\d+(_[0-9.]+)?(_[a-z0-9]+)?\.wav$")


def wavs(d):
    return sorted(glob.glob(os.path.join(d, "*.wav")))


def write_wav(path, samples):
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
        w.writeframes(samples.astype(np.int16).tobytes())


def save_echo_clip(samples, kind, score, who=None):
    name = "%s_%d_%.2f%s.wav" % (kind, int(time.time() * 1000), score, "_" + who if who else "")
    write_wav(os.path.join(DOT, name), samples)
    old = wavs(DOT)
    old.sort(key=os.path.getmtime)
    for f in old[:-MAX_ECHO_CLIPS]:
        os.remove(f)


def label_dir(label, pid=None):
    """Ordner zu einer Liste. positive gibt es nur je Person."""
    if label == "positive":
        return person_dir(pid, "positive") if pid in people() else None
    return {"negative": NEG, "echo": DOT}.get(label)


# ---------------------------------------------------------------- Training
_train_lock = threading.Lock()


def best_detect(det, path):
    """Hoechster Wert in einer Aufnahme und wer da erkannt wurde."""
    with wave.open(path) as w:
        dat = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    det.reset()
    best, who = 0.0, None
    for i in range(0, len(dat) - FRAME, FRAME):
        s, p = det.predict(dat[i:i + FRAME])
        if s > best:
            best, who = s, p
    return best, who


def train():
    names = people()
    pos = {pid: wavs(person_dir(pid, "positive")) for pid in names}
    ready = [pid for pid in names if len(pos[pid]) >= MIN_POS]
    neg = wavs(NEG)
    if not ready or len(neg) < MIN_NEG:
        return {"ok": False, "error": "Zu wenig Aufnahmen: mindestens eine Person mit %d × „%s“ "
                "und %d andere Aufnahmen." % (MIN_POS, PHRASE, MIN_NEG)}
    if not _train_lock.acquire(blocking=False):
        return {"ok": False, "error": "Es läuft schon ein Training."}
    tmp = {}
    try:
        t0 = time.time()
        oww = Model(wakeword_models=[BASE_MODEL], inference_framework="onnx")
        N = np.vstack([get_reference_clip_features(c, oww, KEY, threshold=0.0, N=1) for c in neg])
        used, skipped = {}, {}
        for pid in ready:
            feats = []
            for c in pos[pid]:
                f = get_reference_clip_features(c, oww, KEY, threshold=POS_FEATURE_THRESHOLD, N=5)
                if len(f):
                    feats.append(f)
            used[pid] = len(feats)
            if not feats:
                skipped[pid] = "In keiner Aufnahme war „%s“ zu finden." % PHRASE
                continue
            P = np.vstack(feats)
            clf = train_verifier_model(np.vstack((P, N)), np.array([1] * len(P) + [0] * len(N)))
            tmp[pid] = person_dir(pid, "verifier.joblib.neu")
            with open(tmp[pid], "wb") as f:
                pickle.dump(clf, f)
        if not tmp:
            return {"ok": False, "error": "In keiner Aufnahme war das Weckwort zu finden. "
                    "Sind es wirklich Aufnahmen von „%s“?" % PHRASE}

        # Selbsttest auf den eigenen Aufnahmen: vorher (nur Grundmodell) und nachher (alle Verifier)
        before_det, after_det = Detector({}), Detector(load_verifiers(tmp))
        persons = {}
        for pid in names:
            if not pos[pid]:
                continue
            b = sum(best_detect(before_det, c)[0] >= THRESHOLD for c in pos[pid])
            hits = [best_detect(after_det, c) for c in pos[pid]]
            a = [h for h in hits if h[0] >= THRESHOLD]
            persons[pid] = {"positive": len(pos[pid]), "positive_used": used.get(pid, 0),
                            "trained": pid in tmp or os.path.exists(person_dir(pid, "verifier.joblib")),
                            "skipped": skipped.get(pid) or ("" if pid in ready else
                                       "Noch zu wenig Aufnahmen (mindestens %d)." % MIN_POS),
                            "before": b, "after": len(a), "right": sum(h[1] == pid for h in a)}
        neg_before = sum(best_detect(before_det, c)[0] >= THRESHOLD for c in neg)
        neg_after = sum(best_detect(after_det, c)[0] >= THRESHOLD for c in neg)

        for pid, p in tmp.items():
            os.replace(p, person_dir(pid, "verifier.joblib"))
        tmp = {}
        info = {"ok": True, "time": int(time.time()), "seconds": round(time.time() - t0, 1),
                "negative": len(neg), "neg_before": neg_before, "neg_after": neg_after,
                "persons": persons}
        with open(TRAIN_INFO, "w") as f:
            json.dump(info, f)
        new_version()
        log.info("Training fertig: %s", info)
        return info
    except Exception as e:  # noqa: BLE001 - Fehler soll in der Oberflaeche stehen
        log.exception("Training fehlgeschlagen")
        return {"ok": False, "error": str(e)}
    finally:
        for p in tmp.values():
            if os.path.exists(p):
                os.remove(p)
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
                score, who = self.model.predict(frame)
                now = time.monotonic()
                if score > self.peak:
                    self.peak, self.peak_at = score, now
                if score >= THRESHOLD and now - self.last_detect > REFRACTORY:
                    self.last_detect, self.detected = now, True
                    name = people().get(who, "") if who else ""
                    log.info("ERKANNT (%.2f)%s", score, " – " + name if name else "")
                    recent.appendleft({"time": int(time.time()), "person": who, "score": round(score, 2)})
                    await self.write_event(Detection(name=WAKE_NAME, timestamp=chunk.timestamp).event())
                    if SAVE_CLIPS:
                        save_echo_clip(np.concatenate(list(self.ring)), "treffer", score, who)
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
        attribution=attr, installed=True, version="1.1.0",
        models=[WakeModel(name=WAKE_NAME, description="%s (eigene Stimme)" % PHRASE,
                          attribution=attr, installed=True, version="1.1.0",
                          languages=["de", "en"], phrase=PHRASE)])]).event()


# ---------------------------------------------------------------- Weboberflaeche
WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")


def status():
    info = None
    if os.path.exists(TRAIN_INFO):
        with open(TRAIN_INFO) as f:
            info = json.load(f)
    names = people()
    plist = [{"id": pid, "name": n, "count": len(wavs(person_dir(pid, "positive"))),
              "trained": os.path.exists(person_dir(pid, "verifier.joblib")),
              "training": (info or {}).get("persons", {}).get(pid)} for pid, n in names.items()]
    return {"phrase": PHRASE, "wake_name": WAKE_NAME, "threshold": THRESHOLD,
            "min_pos": MIN_POS, "min_neg": MIN_NEG, "persons": plist, "training": info,
            "counts": {"negative": len(wavs(NEG)), "echo": len(wavs(DOT))},
            "recent": [dict(r, name=names.get(r["person"], "")) for r in recent]}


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

    def _file(self, q):
        d = label_dir(q.get("label", [""])[0], q.get("person", [""])[0])
        name = q.get("name", [""])[0]
        if not d or not NAME_RE.match(name or ""):
            return None
        p = os.path.join(d, name)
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
            d = label_dir(q.get("label", [""])[0], q.get("person", [""])[0])
            if not d:
                return self._send(400, {"error": "unbekannte Liste"})
            files = sorted(wavs(d), key=os.path.getmtime, reverse=True)
            self._send(200, [os.path.basename(f) for f in files])
        elif u.path == "/api/audio":
            p = self._file(q)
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
        arg = lambda k: q.get(k, [""])[0]  # noqa: E731
        if u.path == "/api/upload":
            label = arg("label")
            d = label_dir(label, arg("person")) if label in ("positive", "negative") else None
            if not d:
                return self._send(400, {"error": "Erst eine Person auswählen."})
            try:
                with wave.open(io.BytesIO(body)) as w:
                    if (w.getnchannels(), w.getsampwidth(), w.getframerate()) != (1, 2, 16000):
                        raise ValueError("WAV muss 16 kHz, 16 Bit, mono sein")
                    if w.getnframes() < 8000:
                        raise ValueError("zu kurz")
            except Exception as e:  # noqa: BLE001
                return self._send(400, {"error": str(e)})
            name = "%s_%d.wav" % (label, int(time.time() * 1000))
            with open(os.path.join(d, name), "wb") as f:
                f.write(body)
            self._send(200, {"ok": True, "name": name})
        elif u.path == "/api/train":
            res = train()
            self._send(200 if res.get("ok") else 400, res)
        elif u.path == "/api/move":
            # Aufnahme einsortieren: to=positive (mit target=<Person>), negative oder delete
            src = self._file(q)
            to, target = arg("to"), arg("target")
            dest = None
            if to == "positive":
                dest = label_dir("positive", target)
            elif to == "negative":
                dest = NEG
            if not src or (to != "delete" and not dest):
                return self._send(400, {"error": "ungültig"})
            if to == "delete":
                os.remove(src)
            else:
                os.replace(src, os.path.join(dest, "%s_%d.wav" % (to, int(time.time() * 1000))))
            self._send(200, {"ok": True})
        elif u.path == "/api/person":
            action, pid = arg("action"), arg("id")
            try:
                if action == "add":
                    return self._send(200, {"ok": True, "id": add_person(arg("name"))})
                if pid not in people():
                    return self._send(404, {"error": "Person nicht gefunden"})
                if action == "rename":
                    rename_person(pid, arg("name"))
                elif action == "delete":
                    shutil.rmtree(person_dir(pid))
                    new_version()
                else:
                    return self._send(400, {"error": "unbekannte Aktion"})
                self._send(200, {"ok": True})
            except ValueError as e:
                self._send(400, {"error": str(e)})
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
    migrate()
    threading.Thread(target=run_web, daemon=True).start()
    ev = info_event()
    trained = [n for pid, n in people().items() if os.path.exists(person_dir(pid, "verifier.joblib"))]
    log.info("Weckwort-Dienst „%s“ (%s) auf Port %d – Schwelle %.2f, Verifier ab %.2f, trainiert: %s",
             WAKE_NAME, PHRASE, WYOMING_PORT, THRESHOLD, VER_THRESHOLD,
             ", ".join(trained) or "niemand (nur Grundmodell)")
    server = AsyncServer.from_uri("tcp://0.0.0.0:%d" % WYOMING_PORT)
    await server.run(lambda r, w: WakeHandler(ev, r, w))


if __name__ == "__main__":
    asyncio.run(main())
