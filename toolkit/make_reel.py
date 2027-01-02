"""Dastak-e-Darr reel maker.

Usage:  python3 make_reel.py stories/partNN.json [voice] [speed]
Builds a 1080x1920 Hindi horror reel: knock intro, narrated story with
word-by-word subtitles, drawn night scenes, sound design and end card.
"""
import json, math, os, random, re, subprocess, sys, unicodedata
import numpy as np, soundfile as sf
from PIL import Image, ImageDraw, ImageFilter
from kokoro_onnx import Kokoro

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TTS_DIR = os.environ.get("TTS_DIR", os.path.join(ROOT, ".models"))
story_path = sys.argv[1]
STORY = json.load(open(story_path, encoding="utf-8"))
# Page profiles: a story file picks its page with "page" (default: Dastak-e-Darr).
PAGES = {
    "dastak": {"logo": "dastak_e_darr_profile.png", "handle": "@dastak_e_darr", "brand": "दस्तक-ए-डर",
               "voice": "hm_omega", "out": "reels", "intro": "knock", "drone": "horror"},
    "bharat": {"logo": "rahasya_bharat_ke_profile.png", "handle": "@rahasya_bharat_ke", "brand": "रहस्य भारत के",
               "voice": "hm_psi", "out": "bharat/reels", "intro": "bell", "drone": "tanpura"},
}
PAGE = PAGES[STORY.get("page", "dastak")]
LOGO_PATH = os.path.join(ROOT, "brand", PAGE["logo"])
HANDLE = os.environ.get("HANDLE", PAGE["handle"])
OUT_DIR = os.environ.get("OUT_DIR", os.path.join(ROOT, PAGE["out"]))
VOICE = sys.argv[2] if len(sys.argv) > 2 else PAGE["voice"]   # dastak: hm_omega (male 1); bharat: hm_psi (male 2)
SPEED = float(sys.argv[3]) if len(sys.argv) > 3 else 1.08   # ~175 words/min
LINES = STORY["lines"]
W, H, FPS, SR = 1080, 1920, 24, 24000
random.seed(11); np.random.seed(11)

# ================= PRONUNCIATION =================
def _nfd(x): return unicodedata.normalize("NFD", x)
# whole-sound replacements, in the voice model's decomposed character format
PHONEME_FIXES = {
    _nfd("ɡˈãnʋ"): _nfd("ɡˈaːõ"),          # गाँव -> gaa-on
    _nfd("kʊˈaːn"): _nfd("kʊˈãː"),         # कुआँ -> kua~
    _nfd("ˌĩtzˈaːɾ"): _nfd("ˌɪntəzˈaːɾ"),  # इंतज़ार -> in-ta-zaar
}
# chandrabindu words (काँपते, झाँका, पहुँचा) get an extra hard "n": make it a soft nasal vowel
NASAL_N = re.compile("([aeiouɪʊəɛɔʌ]̃)n(?=[ptkcɟbdɡʈɖ])")
# Voice-text tip: write a halant where Hindi drops the inner "a" (कह्ते, पह्ले, चेह्रा, काँप्ते).

k = Kokoro(os.path.join(TTS_DIR, "kokoro.onnx"), os.path.join(TTS_DIR, "voices.bin"))
RETRO_R = re.compile(r"r\.(?=[^\s.])")
def phonemes(text):
    ph = _nfd(k.tokenizer.phonemize(text, "hi"))
    for bad, good in PHONEME_FIXES.items(): ph = ph.replace(bad, good)
    ph = RETRO_R.sub("ɽ", ph)   # ड़ comes out as "r." (a stop mid-word: "ghar. i"); say it as the flap ɽ (घड़ी, पकड़ा)
    return NASAL_N.sub("\\1ː", ph)

# ================= VOICE =================
def trim(a, thr=0.01):
    idx = np.where(np.abs(a) > thr)[0]
    return a[max(0, idx[0] - 240): idx[-1] + 2400] if len(idx) else a

# "intro": false in a story skips the logo/knock intro: narration starts at once, the hook text shows from frame 1
# and the brand knocks play softly under the first line (test from Dec 2026: viewers leave within 5-12 s).
NO_INTRO = STORY.get("intro", True) is False
INTRO = 0.0 if NO_INTRO else 1.6
lead = 0.15 if NO_INTRO else INTRO + 0.2
def kokoro_line(ln):
    s, sr = k.create(phonemes(ln.get("tts") or ln["text"]), voice=VOICE, speed=SPEED * ln.get("pace", 1.0), lang="hi", is_phonemes=True)
    return s

# Voice engine: toolkit/voice_config.json picks Sarvam AI per page; Kokoro is the free fallback.
# A line's "tts_sarvam" field overrides its text for Sarvam (the "tts" field holds Kokoro-only spelling tricks).
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sarvam_tts
VOICE_USED = f"kokoro {VOICE}"
SARVAM = None if len(sys.argv) > 2 else sarvam_tts.load_config(STORY.get("page", "dastak"))
line_audio = None
if SARVAM:
    try:
        line_audio = [sarvam_tts.speak(ln.get("tts_sarvam") or ln["text"], SARVAM["model"], SARVAM["speaker"],
                                       SARVAM["pace"] * ln.get("pace", 1.0), SR) for ln in LINES]
        chars = sum(len(ln.get("tts_sarvam") or ln["text"]) for ln in LINES)
        VOICE_USED = f"sarvam {SARVAM['model']} {SARVAM['speaker']} ({chars} characters)"
    except sarvam_tts.SarvamError as e:
        VOICE_USED = f"kokoro {VOICE} (FALLBACK: Sarvam failed: {e})"
        line_audio = None
if line_audio is None:
    line_audio = [kokoro_line(ln) for ln in LINES]
print("VOICE:", VOICE_USED)
open(os.path.join(OUT_DIR, f".voice_{STORY['id']}.txt"), "w").write(VOICE_USED + "\n")

chunks, timings, t = [np.zeros(int(lead * SR))], [], lead
for ln, s in zip(LINES, line_audio):
    s = trim(s)
    timings.append((t, t + len(s) / SR))
    g = ln.get("gap", 0.38)
    chunks += [s, np.zeros(int(g * SR))]
    t += len(s) / SR + g
voice = np.concatenate(chunks)
dur = len(voice) / SR + 1.0
print("DURATION:", round(dur, 1), flush=True)   # known before the slow render starts
n = int(dur * SR)
voice = np.pad(voice, (0, n - len(voice)))
rv = voice.copy()
for d_ms, gain in [(37, 0.22), (61, 0.15), (97, 0.10), (149, 0.06)]:
    d = int(d_ms / 1000 * SR); rv[d:] += voice[:-d] * gain
voice = rv

# ================= SOUND DESIGN =================
tt = np.arange(n) / SR
def at(sec): return int(sec * SR)
def pluck(f, sec=3.6, bright=0.996):
    """Karplus-Strong string (tanpura-like) with a little jawari buzz."""
    N = int(SR / f); buf = np.random.uniform(-1, 1, N); out = np.zeros(int(sec * SR))
    for i in range(len(out)):
        j = i % N; nxt = (j + 1) % N
        out[i] = buf[j]; buf[j] = bright * 0.5 * (buf[j] + buf[nxt])
    return np.tanh(out * 1.8) * np.linspace(1, 0.2, len(out))
def tanpura(total):
    sa = 138.6                                       # Sa = C#3
    notes = [pluck(sa * 1.5 / 2), pluck(sa), pluck(sa), pluck(sa / 2)]   # Pa Sa Sa Sa(low)
    out = np.zeros(total); x = 0.0; i = 0
    while x * SR < total:
        s0 = int(x * SR); seg = notes[i % 4][: total - s0]; out[s0:s0 + len(seg)] += seg
        x += 0.95 if i % 4 != 3 else 1.6; i += 1
    return out / (np.abs(out).max() + 1e-9)
def bell_snd(f=520, sec=4.5, level=0.5):
    L = int(sec * SR); ph = np.arange(L) / SR; out = np.zeros(L)
    for ratio, amp, dec in [(0.5, .5, 1.0), (1, 1, 1.6), (1.183, .5, 2.2), (1.506, .4, 2.8), (2, .35, 3.2), (2.514, .25, 4), (3.011, .15, 5)]:
        out += amp * np.sin(2 * np.pi * f * ratio * ph) * np.exp(-dec * ph)
    out[: int(0.004 * SR)] *= np.linspace(0, 1, int(0.004 * SR))
    return out / np.abs(out).max() * level
MUSIC = os.environ.get("MUSIC", STORY.get("music", "santoor+drone"))   # bharat: tanpura | flute | santoor | drone, join with +
if PAGE["drone"] == "tanpura":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import bharat_music as bm
    LEVEL = {"tanpura": 0.11, "flute": 0.07, "santoor": 0.10, "drone": 0.08}
    parts = MUSIC.split("+"); amb = np.zeros(n)
    for m in parts:
        sig = {"tanpura": lambda: tanpura(n), "flute": lambda: bm.flute(n, SR),
               "santoor": lambda: bm.santoor(n, SR), "drone": lambda: bm.pad(n, SR)}[m]()
        amb += sig * LEVEL[m] * (0.65 if len(parts) > 1 and m == "drone" else 1.0)
    amb += 0.02 * np.sin(2 * np.pi * 69.3 * tt)
else:
    amb = 0.045 * np.sin(2 * np.pi * 55 * tt) + 0.025 * np.sin(2 * np.pi * 82.4 * tt + 0.5 * np.sin(0.3 * tt))
    wind = np.convolve(np.random.randn(n), np.ones(400) / 400, mode="same")
    amb += wind / np.abs(wind).max() * 0.10 * (0.6 + 0.4 * np.sin(2 * np.pi * 0.11 * tt))
def add(sig, start):
    s = at(start); e = min(n, s + len(sig))
    if 0 <= s < n: amb[s:e] += sig[: e - s]
SOUND_DIR = os.path.join(ROOT, "sounds")
_cache = {}
def load_sound(name):
    """Decode sounds/<name>.mp3 to mono at SR and normalise its loudness (RMS of the active part to -20 dBFS)."""
    if name not in _cache:
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", os.path.join(SOUND_DIR, name + ".mp3"), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout
        a = np.frombuffer(raw, np.float32).astype(np.float64)
        act = a[np.abs(a) > np.abs(a).max() * 0.05]
        rms = np.sqrt(np.mean(act ** 2)) if len(act) else 1.0
        _cache[name] = a * (0.1 / max(rms, 1e-6))
    return _cache[name]
def file_clip(name, src_at, length, gain_db, fade=0.35):
    a = load_sound(name); L = int(length * SR); s0 = int(src_at * SR) % max(1, len(a))
    reps = int(np.ceil((s0 + L) / len(a))) + 1
    seg = np.tile(a, reps)[s0:s0 + L].copy()
    f = min(int(fade * SR), L // 2)
    if f: seg[:f] *= np.linspace(0, 1, f); seg[-f:] *= np.linspace(1, 0, f)
    return seg * 10 ** (gain_db / 20)

def knock_snd():
    L = at(0.16); e = np.exp(-np.linspace(0, 10, L)); ph = np.arange(L) / SR
    return (0.9 * np.sin(2 * np.pi * 105 * ph) + 0.5 * np.sin(2 * np.pi * 230 * ph)
            + np.convolve(np.random.randn(L), np.ones(8) / 8, "same") * 1.2) * e * 0.55
def click_snd():
    L = at(0.03); e = np.exp(-np.linspace(0, 12, L))
    return (np.diff(np.random.randn(L + 1)) * 0.5 + 0.3 * np.sin(2 * np.pi * 1800 * np.arange(L) / SR)) * e * 0.35
def step_snd():
    L = at(0.12); e = np.exp(-np.linspace(0, 9, L))
    return (np.convolve(np.random.randn(L), np.ones(30) / 30, "same") * 3.5 + 0.4 * np.sin(2 * np.pi * 70 * np.arange(L) / SR)) * e * 0.35
def beat_snd():
    L = at(0.18); e = np.exp(-np.linspace(0, 7, L))
    return np.sin(2 * np.pi * 48 * np.arange(L) / SR) * e * 0.55
def sting_snd(level=1.0):
    L = at(2.8); e = np.exp(-np.linspace(0, 4.5, L))
    return (0.4 * np.sin(2 * np.pi * 38 * np.arange(L) / SR) + 0.18 * np.random.randn(L)) * e * level
def hiss_snd(sec=1.6, level=0.22):   # snake hiss: bright filtered noise with a quick swell
    L = at(sec); nz = np.random.randn(L); hp = nz - np.convolve(nz, np.ones(6) / 6, "same")
    env = np.minimum(1, np.linspace(0, 6, L)) * np.exp(-np.linspace(0, 2.2, L))
    return hp * env * level
def fire_snd(sec, level=0.18):   # yagna fire: low roar plus random crackles
    L = at(sec); roar = np.convolve(np.random.randn(L), np.ones(240) / 240, "same") * 9
    cr = np.zeros(L)
    for _ in range(int(sec * 9)):
        p = random.randrange(L - 400); c = np.random.randn(300) * np.exp(-np.linspace(0, 9, 300)); cr[p:p + 300] += c * random.uniform(0.3, 1)
    f = min(at(0.4), L // 2); env = np.ones(L); env[:f] = np.linspace(0, 1, f); env[-f:] = np.linspace(1, 0, f)
    return (roar + cr * 0.5) * env * level
def crash_snd(level=0.5):   # a china cup breaking: sharp burst, then ringing shards
    L = at(0.9); ph = np.arange(L) / SR; out = np.diff(np.random.randn(L + 1)) * np.exp(-ph * 38)
    for _ in range(22):
        s0 = int(abs(random.gauss(0, 0.13)) * SR); q = ph[: L - s0]
        out[s0:] += random.uniform(0.1, 0.35) * np.sin(2 * np.pi * random.uniform(2200, 6800) * q) * np.exp(-q * random.uniform(18, 45))
    return out / np.abs(out).max() * level
def whoosh_snd():
    L = at(0.9); env = np.sin(np.linspace(0, np.pi, L)) ** 2
    return np.convolve(np.random.randn(L), np.ones(60) / 60, "same") * 4 * env * 0.45
def train_snd(sec, level=0.35):   # moving train: low rumble plus the double clack of wheels over rail joints
    L = at(sec); rum = np.convolve(np.random.randn(L), np.ones(300) / 300, "same") * 10
    out = rum * (0.8 + 0.2 * np.sin(2 * np.pi * 0.7 * np.arange(L) / SR))
    x = 0.2
    while at(x) < L:
        for dt in (0.0, 0.13):
            s0 = at(x + dt); c = (np.convolve(np.random.randn(at(0.07)), np.ones(12) / 12, "same") * 3 + np.sin(2 * np.pi * 90 * np.arange(at(0.07)) / SR)) * np.exp(-np.linspace(0, 8, at(0.07)))
            e = min(L, s0 + len(c)); out[s0:e] += c[: e - s0] * 0.5 if s0 < L else 0
        x += 0.95
    f = min(at(0.4), L // 2); env = np.ones(L); env[:f] = np.linspace(0, 1, f); env[-f:] = np.linspace(1, 0, f)
    return out * env * level
def wail_snd(length):
    L = at(length); ph = np.arange(L) / SR
    f = 520 + 90 * np.sin(2 * np.pi * 0.35 * ph) + 12 * np.sin(2 * np.pi * 5.5 * ph)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.linspace(0, np.pi, L)) * 0.05

if PAGE["intro"] == "bell": add(bell_snd(), 0.15)    # temple bell intro
elif NO_INTRO:
    for kt in (0.05, 0.35, 0.65): add(knock_snd() * 0.55, kt)   # soft brand knocks under the first line
else:
    for kt in (0.25, 0.55, 0.85): add(knock_snd(), kt)   # brand intro knocks
KNOCK_TIMES, LANTERN_OFF = [], None
for i, ln in enumerate(LINES):
    a, b = timings[i]
    for fx in ln.get("sfx", []):
        if fx in ("footsteps", "run"):
            step = 0.62 if fx == "footsteps" else 0.31
            x = a + 0.1
            while x < b + ln.get("gap", 0.45): add(step_snd(), x); x += step
        elif fx == "whoosh": LANTERN_OFF = a + (b - a) * 0.62; add(whoosh_snd(), LANTERN_OFF - 0.45)
        elif fx == "wail": add(wail_snd(max(1.0, b - a + 0.3)), a + 0.6)
        elif fx == "heartbeat":
            x = a
            while x < b + 1.5: add(beat_snd(), x); add(beat_snd() * 0.7, x + 0.22); x += 0.85
        elif fx == "typing":   # fast keyboard clicks from a third into the line until its end
            x = a + (b - a) * 0.35
            while x < b + 0.3: add(click_snd() * random.uniform(0.6, 1.0), x); x += random.uniform(0.07, 0.16)
        elif fx == "sting": add(sting_snd(), a)
        elif fx == "train": add(train_snd(b - a + ln.get("gap", 0.38) + 0.35), a - 0.15)
        elif fx == "hiss": add(hiss_snd(), a + (b - a) * 0.5)
        elif fx == "fire": add(fire_snd(b - a + ln.get("gap", 0.38) + 0.3), a - 0.1)
        elif fx == "crash": add(crash_snd(), b + 0.05)
        elif fx == "bell": add(bell_snd(level=0.35), a)
        elif fx == "bell_end": add(bell_snd(level=0.3), b + 0.1)
        elif fx == "sting_soft": add(sting_snd(0.5), b - 0.3)
        elif isinstance(fx, dict) and "file" in fx:
            # {"file": name, "offset": sec from line start (or "end"), "dur": sec or "line", "src": sec into file, "gain": dB,
            #  "fade": fade in/out sec (default 0.35; use ~0.01 for sharp hits), "shake": [sec after start, ...] camera shakes}
            base = b if fx.get("anchor") == "end" else a
            length = (b - a + ln.get("gap", 0.45)) if fx.get("dur", "line") == "line" else fx["dur"]
            st = base + fx.get("offset", 0)
            add(file_clip(fx["file"], fx.get("src", 0), length, fx.get("gain", -12), fade=fx.get("fade", 0.35)), st)
            KNOCK_TIMES.extend(st + s for s in fx.get("shake", []))
        elif fx == "knock":
            for kt in (0.0, 0.35, 0.7):
                KNOCK_TIMES.append(b + 0.15 + kt); add(knock_snd() * 1.3, b + 0.15 + kt)
# continuous background beds per scene type (from the story file)
line_start = [max(INTRO, timings[i][0] - 0.25) if i else INTRO for i in range(len(LINES))]
for bed in STORY.get("beds", []):
    i = 0
    while i < len(LINES):
        if LINES[i]["scene"] in bed["scenes"]:
            j = i
            while j + 1 < len(LINES) and LINES[j + 1]["scene"] in bed["scenes"]: j += 1
            st0 = line_start[i]; en0 = line_start[j + 1] if j + 1 < len(LINES) else dur
            add(file_clip(bed["file"], bed.get("src", 0) + st0, en0 - st0 + 0.4, bed.get("gain", -20), fade=0.6), st0)
            i = j + 1
        else: i += 1
mix = voice * 0.95 + amb * 0.6
mix /= max(1.0, np.abs(mix).max() * 1.05)
fd = at(0.9); mix[-fd:] *= np.linspace(1, 0, fd)
os.makedirs(OUT_DIR, exist_ok=True)
AUDIO = os.path.join(OUT_DIR, f".audio_{STORY['id']}.wav"); sf.write(AUDIO, mix, SR)
if os.environ.get("AUDIO_ONLY"):   # swap the soundtrack of an already rendered reel (video frames are unchanged)
    src = os.environ["AUDIO_ONLY"]; dst = os.environ.get("AUDIO_OUT", src)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", src, "-i", AUDIO, "-map", "0:v", "-map", "1:a", "-c:v", "copy",
                    "-c:a", "aac", "-b:a", "192k", "-shortest", dst], check=True)
    print("audio replaced ->", dst); sys.exit(0)

# ================= DRAWING HELPERS =================
def sky(top=(8, 12, 28), bot=(2, 3, 6), stars=160):
    y = np.linspace(0, 1, H)[:, None]
    g = (np.array(top) * (1 - y)[..., None] + np.array(bot) * y[..., None]).repeat(W, 1)
    img = Image.fromarray(g.astype(np.uint8)); d = ImageDraw.Draw(img)
    for _ in range(stars):
        b = random.randint(60, 160); d.point((random.randrange(W), random.randrange(int(H * 0.5))), fill=(b, b, b + 10))
    return img
def add_glow(img, cx, cy, r, col):
    g = Image.new("RGB", (W, H)); ImageDraw.Draw(g).ellipse((cx - r, cy - r, cx + r, cy + r), fill=col)
    g = g.filter(ImageFilter.GaussianBlur(r * 0.45))
    return Image.fromarray(np.clip(np.asarray(img, np.int16) + np.asarray(g, np.int16), 0, 255).astype(np.uint8))
def moon(img, cx, cy, r):
    img = add_glow(img, cx, cy, r * 3, (40, 45, 60)); d = ImageDraw.Draw(img)
    d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(205, 208, 195))
    for _ in range(6):
        a, rr, cr = random.random() * 6.28, random.random() * r * 0.6, random.randint(6, 18)
        x, y = cx + math.cos(a) * rr, cy + math.sin(a) * rr
        d.ellipse((x - cr, y - cr, x + cr, y + cr), fill=(180, 183, 172))
    return img
def branch(d, x, y, ang, ln, w, depth, col=(0, 0, 0)):
    if depth == 0 or ln < 6: return
    x2, y2 = x + math.cos(ang) * ln, y - math.sin(ang) * ln
    d.line((x, y, x2, y2), fill=col, width=max(1, int(w)))
    for _ in range(random.choice([2, 2, 3])):
        branch(d, x2, y2, ang + random.uniform(-0.7, 0.7), ln * random.uniform(0.6, 0.78), w * 0.68, depth - 1, col)
def tree(d, x, base, h, col=(0, 0, 0)): branch(d, x, base, math.pi / 2 + random.uniform(-0.08, 0.08), h * 0.35, h * 0.06, 8, col)
def person(d, x, y, s, lantern_side=1, leg=0.0, col=(0, 0, 0), arm_up=False):
    hh = 330 * s
    d.ellipse((x - 22 * s, y - hh, x + 22 * s, y - hh + 46 * s), fill=col)
    d.polygon([(x - 34 * s, y - hh + 50 * s), (x + 34 * s, y - hh + 50 * s), (x + 40 * s, y - hh * 0.42), (x - 40 * s, y - hh * 0.42)], fill=col)
    sw = leg * 26 * s
    d.line((x - 14 * s, y - hh * 0.44, x - 14 * s + sw, y), fill=col, width=int(24 * s) + 1)
    d.line((x + 14 * s, y - hh * 0.44, x + 14 * s - sw, y), fill=col, width=int(24 * s) + 1)
    ax = x + lantern_side * 40 * s
    d.line((x + lantern_side * 30 * s, y - hh + 60 * s, ax, y - hh * (0.75 if arm_up else 0.5)), fill=col, width=int(16 * s) + 1)
    return ax, y - hh * 0.5 + 30 * s
def well(d, cx, top, bot, rw, frame=True):
    d.rectangle((cx - rw, top, cx + rw, bot), fill=(14, 13, 12))
    for row in range(top, bot, 38):
        off = 0 if (row // 38) % 2 else 35
        for xb in range(cx - rw + off, cx + rw, 70):
            d.rectangle((xb, row, min(xb + 64, cx + rw), row + 33), fill=(24, 21, 19))
    d.ellipse((cx - rw, top - 70, cx + rw, top + 70), fill=(20, 18, 16))
    d.ellipse((cx - rw + 30, top - 48, cx + rw - 30, top + 48), fill=(0, 0, 0))
    if frame:
        d.line((cx - rw + 20, top, cx - rw + 20, top - 370), fill=(0, 0, 0), width=22)
        d.line((cx + rw - 20, top, cx + rw - 20, top - 370), fill=(0, 0, 0), width=22)
        d.line((cx - rw, top - 360, cx + rw, top - 360), fill=(0, 0, 0), width=26)

# ================= SCENES =================
def scene_A():   # village at night
    img = moon(sky(), 760, 420, 95); d = ImageDraw.Draw(img)
    d.polygon([(x, 1380 + 40 * math.sin(x / 170)) for x in range(0, W + 20, 20)] + [(W, H), (0, H)], fill=(0, 0, 0))
    d.polygon([(380, 1395), (380, 1300), (470, 1230), (560, 1300), (560, 1395)], fill=(0, 0, 0))
    d.rectangle((455, 1320, 485, 1350), fill=(120, 80, 30))
    tree(d, 170, 1400, 1000); tree(d, 900, 1395, 850); tree(d, 680, 1390, 380)
    return img
def scene_P():   # forest road (walker drawn per frame)
    img = moon(sky((6, 10, 24)), 540, 330, 70); d = ImageDraw.Draw(img)
    hz = 1050
    d.rectangle((0, hz, W, H), fill=(4, 4, 5))
    d.polygon([(500, hz), (580, hz), (W + 250, H), (-250, H)], fill=(14, 12, 11))
    for i in range(7):
        yb = hz + (H - hz) * (i / 7) ** 1.7 + 10; sc = 0.25 + 1.3 * (i / 7) ** 1.7
        tree(d, 470 - 420 * (i / 7) ** 1.2 - 60, yb, 600 * sc); tree(d, 610 + 420 * (i / 7) ** 1.2 + 60, yb, 600 * sc)
    return img
def scene_B():   # the well at night
    img = moon(sky(), 300, 360, 80); d = ImageDraw.Draw(img)
    d.rectangle((0, 1330, W, H), fill=(3, 3, 4)); well(d, 600, 1130, 1480, 280); tree(d, 1000, 1340, 700)
    return img
def scene_C():   # looking down into the well: eyes in the water
    y, x = np.mgrid[0:H, 0:W]; cx, cy = W / 2, H / 2
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2); base = np.zeros((H, W, 3))
    wall = (r > 470) & (r < 560)
    brick = (np.floor(np.arctan2(y - cy, x - cx) * 18) % 2) * 6 + 18
    base[wall] = np.stack([brick, brick * 0.9, brick * 0.8], -1)[wall]
    water = r <= 470
    rip = 8 + 6 * np.sin(r / 14.0) * np.exp(-r / 300)
    base[water] = np.stack([rip * 0.5, rip * 0.8, rip], -1)[water]
    face = np.exp(-(((x - cx) / 170) ** 2 + ((y - cy - 10) / 230) ** 2))
    base += (face * 22)[..., None] * water[..., None]
    for ex in (-70, 70):
        e = np.exp(-(((x - cx - ex) / 22) ** 2 + ((y - cy + 40) / 12) ** 2))
        base[..., 0] += e * 230; base[..., 1] += e * 225; base[..., 2] += e * 215
    return Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
def scene_M():   # grey dawn: villagers around Ramu near the well (kept above the subtitle area)
    img = sky((70, 78, 92), (150, 130, 115), stars=0)
    img = add_glow(img, 820, 920, 260, (90, 50, 20)); d = ImageDraw.Draw(img)
    S = (22, 22, 26); G = 1020
    d.polygon([(x, G + 25 * math.sin(x / 140)) for x in range(0, W + 20, 20)] + [(W, H), (0, H)], fill=(30, 30, 34))
    tree(d, 120, G + 20, 900, S); tree(d, 1000, G + 10, 650, S)
    well(d, 820, G, G + 180, 140, frame=False)
    d.rounded_rectangle((300, G + 230, 640, G + 270), radius=20, fill=S); d.ellipse((620, G + 218, 670, G + 268), fill=S)  # Ramu lying
    for px, sc in [(250, 1.0), (380, 0.92), (560, 0.95), (700, 1.05), (470, 0.85)]:
        person(d, px, G + 220 - (1 - sc) * 60, sc, lantern_side=-1 if px > 470 else 1, col=S)
    return img
def scene_E():   # inside a mud hut: old man by an oil lamp
    y = np.linspace(0, 1, H)[:, None]
    g = (np.array([30, 18, 10]) * (1 - y)[..., None] + np.array([8, 5, 3]) * y[..., None]).repeat(W, 1)
    img = Image.fromarray(g.astype(np.uint8)); d = ImageDraw.Draw(img)
    d.rectangle((0, 1380, W, H), fill=(14, 9, 6))
    for i in range(0, W, 90): d.line((i, 0, i + 40, 1380), fill=(26, 16, 9), width=3)
    d.rectangle((760, 600, 940, 860), fill=(8, 6, 5)); d.line((850, 600, 850, 860), fill=(30, 20, 12), width=6)  # window
    S = (4, 3, 2)
    d.ellipse((360, 820, 470, 940), fill=S)                       # head
    d.polygon([(300, 940), (520, 940), (600, 1380), (240, 1380)], fill=S)   # shawl body
    d.line((560, 900, 640, 1390), fill=S, width=16)               # walking stick
    d.ellipse((610, 1340, 700, 1380), fill=(60, 40, 20))          # diya
    return img
def scene_K():   # inside Ramu's hut: the door, light under it, two shadows
    img = Image.fromarray(np.full((H, W, 3), (10, 7, 5), np.uint8)); d = ImageDraw.Draw(img)
    d.rectangle((230, 430, 850, 1530), fill=(4, 3, 2))
    d.rectangle((260, 460, 820, 1500), fill=(40, 24, 14))
    for i in range(6): d.line((280 + i * 92, 470, 280 + i * 92, 1490), fill=(28, 16, 9), width=5)
    d.rectangle((280, 760, 800, 790), fill=(30, 18, 10)); d.rectangle((280, 1170, 800, 1200), fill=(30, 18, 10))
    d.rectangle((720, 960, 760, 1000), fill=(90, 70, 40))         # latch
    d.rectangle((0, 1530, W, H), fill=(12, 8, 5))
    return img

# ---------- Rahasya Bharat Ke scenes (warm dusk / dawn palette, same silhouette style) ----------
def woman(d, x, y, s, col=(0, 0, 0), step=0.0):
    hh = 320 * s
    d.ellipse((x - 20 * s, y - hh, x + 20 * s, y - hh + 44 * s), fill=col)
    d.ellipse((x + 6 * s, y - hh + 2 * s, x + 30 * s, y - hh + 26 * s), fill=col)          # hair bun
    d.polygon([(x - 30 * s, y - hh + 48 * s), (x + 30 * s, y - hh + 48 * s), (x + 22 * s, y - hh * 0.55),
               (x + 60 * s + step * 10 * s, y), (x - 60 * s - step * 10 * s, y), (x - 22 * s, y - hh * 0.55)], fill=col)
    d.polygon([(x + 28 * s, y - hh + 52 * s), (x + 70 * s, y - hh * 0.35), (x + 52 * s, y - hh * 0.3), (x + 20 * s, y - hh * 0.6)], fill=col)  # pallu
def sage(d, x, y, s, col=(0, 0, 0)):
    person(d, x, y, s, -1, 0, col)
    hh = 330 * s
    d.ellipse((x - 14 * s, y - hh - 30 * s, x + 14 * s, y - hh + 4 * s), fill=col)           # jata
    d.polygon([(x - 14 * s, y - hh + 34 * s), (x + 14 * s, y - hh + 34 * s), (x, y - hh + 95 * s)], fill=col)  # beard
    d.line((x - 60 * s, y - hh - 20 * s, x - 60 * s, y), fill=col, width=int(10 * s) + 1)   # staff
def kneeling(d, x, y, s, col=(0, 0, 0), bow=0.0):
    d.ellipse((x - 70 * s, y - 70 * s, x + 90 * s, y), fill=col)                            # folded legs
    hx, hy = x + 10 * s + bow * 60 * s, y - 210 * s + bow * 70 * s
    d.polygon([(x - 40 * s, y - 40 * s), (x + 50 * s, y - 40 * s), (hx + 34 * s, hy + 50 * s), (hx - 34 * s, hy + 50 * s)], fill=col)
    d.ellipse((hx - 24 * s, hy - 4 * s, hx + 24 * s, hy + 48 * s), fill=col)
    d.ellipse((hx - 12 * s, hy - 26 * s, hx + 12 * s, hy), fill=col)                          # jata
def hut(d, x, base, w, col=(0, 0, 0)):
    d.rectangle((x - w // 2, base - w * 0.55, x + w // 2, base), fill=col)
    d.polygon([(x - w * 0.7, base - w * 0.5), (x, base - w * 1.05), (x + w * 0.7, base - w * 0.5)], fill=col)
def palm(d, x, base, h, col=(0, 0, 0)):
    d.line([(x + 18 * math.sin(i / 10) , base - h * i / 30) for i in range(31)], fill=col, width=int(h * 0.035))
    tx, ty = x + 18 * math.sin(3), base - h
    for a in range(0, 360, 40):
        r = h * 0.28; ex, ey = tx + math.cos(math.radians(a)) * r, ty + math.sin(math.radians(a)) * r * 0.45 + r * 0.25
        d.line((tx, ty, (tx + ex) / 2, min(ty, ey) - r * 0.12, ex, ey), fill=col, width=int(h * 0.02) + 2)
def scene_T():   # an old manuscript (pothi) by a diya - the "story" frame
    y = np.linspace(0, 1, H)[:, None]
    g = (np.array([46, 16, 8]) * (1 - y)[..., None] + np.array([10, 4, 3]) * y[..., None]).repeat(W, 1)
    img = Image.fromarray(g.astype(np.uint8)); d = ImageDraw.Draw(img)
    d.rectangle((0, 1250, W, H), fill=(24, 10, 6))
    for i, yy in enumerate((1080, 1130, 1180)):                   # stacked palm-leaf pages
        d.rounded_rectangle((120 + i * 6, yy, 900 - i * 6, yy + 70), radius=30, fill=(150 - i * 25, 110 - i * 20, 60 - i * 10))
        for k in range(5): d.line((200, yy + 18 + k * 10, 820, yy + 18 + k * 10), fill=(90 - i * 15, 60 - i * 10, 30), width=3)
        d.ellipse((490, yy + 26, 510, yy + 44), fill=(40, 20, 10))   # binding hole
    d.line((500, 1060, 500, 1250), fill=(110, 30, 20), width=6)     # thread
    d.ellipse((800, 1210, 920, 1260), fill=(120, 70, 30)); d.polygon([(860, 1215), (845, 1170), (860, 1120), (875, 1170)], fill=(255, 190, 80))  # diya + flame
    return img
def scene_J():   # rishi ashram at golden dusk by a river
    img = sky((120, 52, 24), (24, 10, 8), stars=0)
    img = add_glow(img, 540, 900, 260, (120, 60, 15)); d = ImageDraw.Draw(img)
    d.ellipse((440, 800, 640, 1000), fill=(250, 170, 80))           # setting sun
    G = 1240
    d.rectangle((0, G, W, H), fill=(6, 3, 2))
    d.rectangle((0, G - 60, W, G), fill=(60, 26, 12))               # river
    for k in range(6): d.line((300 + k * 30, G - 50 + k * 9, 780 - k * 30, G - 50 + k * 9), fill=(200, 120, 50), width=3)
    S = (6, 3, 2)
    d.polygon([(x, G + 15 * math.sin(x / 90)) for x in range(0, W + 20, 20)] + [(W, H), (0, H)], fill=S)
    hut(d, 230, G + 10, 260, S); hut(d, 860, G + 20, 200, S)
    palm(d, 80, G + 10, 900, S); tree(d, 1000, G, 700, S)
    sage(d, 620, G + 60, 1.0, S)
    d.polygon([(470, G + 90), (510, G + 40), (550, G + 90)], fill=S)   # havan kund
    return img
def scene_G():   # forest path near the ashram, day turning to evening: the snake on the path
    img = sky((150, 92, 50), (60, 30, 16), stars=0); d = ImageDraw.Draw(img)
    G = 1280; S = (10, 6, 4)
    d.rectangle((0, G, W, H), fill=(26, 14, 8))
    d.polygon([(380, G), (700, G), (W + 200, H), (-200, H)], fill=(64, 36, 20))
    tree(d, 130, G + 20, 1000, S); tree(d, 960, G + 10, 900, S); palm(d, 820, G, 700, S)
    for fx in (250, 330):                                         # friends at a distance
        woman(d, fx, G + 40, 0.6, S)
    return img
def scene_F():   # Ruru alone in the dark forest, grieving
    img = moon(sky((14, 10, 22), (3, 2, 4), stars=90), 760, 420, 60)
    img = add_glow(img, 520, 1250, 330, (75, 62, 88)); d = ImageDraw.Draw(img)   # moonlit clearing behind Ruru
    G = 1360
    d.rectangle((0, G, W, H), fill=(2, 2, 3))
    for i in range(8): tree(d, 60 + i * 140 + random.randint(-30, 30), G + random.randint(0, 40), random.randint(500, 1000))
    kneeling(d, 520, G + 40, 1.3, bow=0.6)
    return img
def scene_V():   # the devaduta appears as light; Ruru kneels before it
    img = add_glow(sky((16, 12, 26), (4, 3, 6), stars=120), 360, 1260, 300, (80, 58, 34)); d = ImageDraw.Draw(img)
    G = 1380
    d.rectangle((0, G, W, H), fill=(3, 2, 4))
    for i in range(7): tree(d, 40 + i * 170, G + 20, random.randint(500, 900))
    kneeling(d, 330, G + 40, 1.15, bow=0.3)
    return img
def scene_L():   # dawn: Pramadvara breathes again
    img = sky((70, 40, 60), (210, 120, 60), stars=0); d = ImageDraw.Draw(img)
    G = 1300; S = (12, 6, 6)
    d.rectangle((0, G, W, H), fill=S)
    tree(d, 120, G, 800, S); palm(d, 980, G, 750, S)
    d.rounded_rectangle((300, G - 40, 760, G + 10), radius=18, fill=(40, 30, 10))   # bed of leaves
    d.rounded_rectangle((330, G - 74, 690, G - 36), radius=18, fill=S); d.ellipse((680, G - 88, 730, G - 38), fill=S)  # lying figure
    kneeling(d, 210, G + 20, 1.35, S, bow=0.2)
    return img
def scene_W():   # the well at night with the bride (red outfit, veil) standing beside it
    img = scene_B(); d = ImageDraw.Draw(img)
    bx, by = 930, 1440                                   # bride's feet
    R1, R2 = (48, 5, 8), (70, 9, 13)
    d.polygon([(bx - 95, by), (bx + 95, by), (bx + 40, by - 260), (bx - 40, by - 260)], fill=R1)      # lehenga
    d.polygon([(bx - 38, by - 255), (bx + 38, by - 255), (bx + 30, by - 400), (bx - 30, by - 400)], fill=R1)  # body
    d.ellipse((bx - 24, by - 455, bx + 24, by - 400), fill=(20, 4, 6))                                   # face (dark)
    d.polygon([(bx, by - 480), (bx - 60, by - 410), (bx - 75, by - 230), (bx - 30, by - 250),
               (bx + 30, by - 250), (bx + 75, by - 230), (bx + 60, by - 410)], fill=R2)                 # veil (ghoonghat)
    d.ellipse((bx - 24, by - 455, bx + 24, by - 400), fill=(20, 4, 6))
    return img

# ---------- Series 2: hostel room 304 ----------
def scene_H():   # old hostel block at night, one window on the third floor faintly lit
    img = moon(sky(), 860, 300, 70); d = ImageDraw.Draw(img)
    G = 1380; S = (5, 5, 7)
    d.rectangle((90, 560, 990, G), fill=(12, 12, 16))                       # building
    d.rectangle((70, 540, 1010, 575), fill=S)                              # roof ledge
    for fl, yy in enumerate((640, 800, 960, 1120)):
        for xx in range(150, 960, 150):
            d.rectangle((xx, yy, xx + 70, yy + 95), fill=(4, 4, 6))
    d.rectangle((600, 640, 670, 735), fill=(70, 95, 120))                  # the lit window (3rd floor = top row)
    d.rectangle((0, G, W, H), fill=S); d.rectangle((440, 1180, 640, G), fill=(3, 3, 4))   # entrance
    tree(d, 40, G + 10, 800, S); tree(d, 1050, G + 10, 700, S)
    return img
def scene_Y():   # hostel corridor: tube light, doors on both sides, door 304 with a number plate
    img = Image.fromarray(np.full((H, W, 3), (14, 16, 18), np.uint8)); d = ImageDraw.Draw(img)
    vx, vy = 540, 820
    d.polygon([(0, 1500), (W, 1500), (vx + 70, vy + 60), (vx - 70, vy + 60)], fill=(22, 22, 24))     # floor
    d.polygon([(0, 150), (W, 150), (vx + 70, vy - 60), (vx - 70, vy - 60)], fill=(10, 11, 13))       # ceiling
    d.rectangle((vx - 70, vy - 60, vx + 70, vy + 60), fill=(2, 2, 3))                             # far dark end
    for k2 in range(4):                                                                         # doors
        f = 0.25 + k2 * 0.2; top = 150 + (vy - 60 - 150) * f + 120 * (1 - f); bot = 1500 - (1500 - vy - 60) * f
        xl = vx - 70 - (vx - 70) * (1 - f); w2 = 90 * (1 - f) + 20
        d.rectangle((xl + 10, top, xl + 10 + w2, bot), fill=(30, 22, 16))
        xr = vx + 70 + (W - vx - 70) * (1 - f); d.rectangle((xr - 10 - w2, top, xr - 10, bot), fill=(30, 22, 16))
    d.rectangle((20, 360, 230, 1480), fill=(40, 28, 18))                                          # near door: 304
    d.rectangle((70, 520, 180, 580), fill=(150, 140, 110))
    try:
        from PIL import ImageFont
        fnt = ImageFont.truetype(subprocess.run(["fc-match", "-f", "%{file}", "Noto Sans:bold"], capture_output=True, text=True).stdout, 46)
        d.text((125, 550), "304", fill=(20, 16, 12), font=fnt, anchor="mm")
    except Exception: pass
    d.rectangle((vx - 160, 175, vx + 160, 195), fill=(200, 215, 210))                             # tube light
    S = (2, 2, 3)
    person(d, 470, 1140, 0.75, -1, 0, S); person(d, 610, 1150, 0.8, 1, 0, S)                     # two people far away
    return img
def room(laptop_open=False):   # hostel room 304: cupboard, Aman's bed, desk with laptop, the empty dusty bed
    y = np.linspace(0, 1, H)[:, None]
    g = (np.array([16, 20, 30]) * (1 - y)[..., None] + np.array([6, 7, 10]) * y[..., None]).repeat(W, 1)
    img = Image.fromarray(g.astype(np.uint8)); d = ImageDraw.Draw(img)
    d.rectangle((0, 1300, W, H), fill=(8, 8, 10))                                                 # floor
    d.rectangle((520, 430, 800, 760), fill=(22, 30, 48)); d.ellipse((690, 470, 750, 530), fill=(150, 155, 150))  # window + moon
    d.line((660, 430, 660, 760), fill=(6, 7, 10), width=10); d.line((520, 595, 800, 595), fill=(6, 7, 10), width=10)
    d.rectangle((30, 520, 250, 1320), fill=(10, 10, 12)); d.line((140, 540, 140, 1300), fill=(26, 26, 30), width=4)   # almirah
    d.rectangle((118, 880, 132, 940), fill=(60, 60, 60)); d.rectangle((148, 880, 162, 940), fill=(60, 60, 60))
    S = (3, 3, 5)
    d.rectangle((270, 1130, 520, 1170), fill=S); d.rectangle((270, 1170, 290, 1300), fill=S); d.rectangle((500, 1170, 520, 1300), fill=S)
    d.rounded_rectangle((290, 1088, 500, 1132), radius=18, fill=(14, 16, 24)); d.ellipse((290, 1070, 345, 1125), fill=S)   # Aman asleep
    d.rectangle((560, 1060, 760, 1085), fill=S); d.rectangle((575, 1085, 595, 1300), fill=S); d.rectangle((725, 1085, 745, 1300), fill=S)  # desk
    d.rectangle((790, 1130, 1060, 1170), fill=S); d.rectangle((790, 1170, 810, 1300), fill=S); d.rectangle((1040, 1170, 1060, 1300), fill=S)
    d.rectangle((805, 1110, 1045, 1130), fill=(46, 44, 40))                                       # dusty empty mattress
    for _ in range(140): d.point((random.randint(805, 1045), random.randint(1110, 1129)), fill=(70, 66, 60))
    if laptop_open:
        d.polygon([(610, 1058), (710, 1058), (722, 945), (622, 945)], fill=(150, 185, 235))           # glowing screen
        for k2 in range(3): d.line((636, 975 + k2 * 22, 700 - k2 * 15, 975 + k2 * 22), fill=(40, 60, 100), width=5)
        d.rectangle((600, 1052, 720, 1060), fill=(30, 30, 36))
    else:
        d.rectangle((605, 1048, 715, 1060), fill=(30, 30, 36))
    return img
def scene_Q(): return room(False)
def scene_Z(): return room(True)
def scene_almirah():   # close-up: the almirah in room 304 standing open, an old dusty notebook on the middle shelf
    y = np.linspace(0, 1, H)[:, None]
    g = (np.array([14, 16, 22]) * (1 - y)[..., None] + np.array([5, 5, 8]) * y[..., None]).repeat(W, 1)
    img = Image.fromarray(g.astype(np.uint8)); d = ImageDraw.Draw(img)
    d.rectangle((270, 260, 810, 1280), fill=(26, 24, 22))                                         # almirah body
    d.rectangle((300, 290, 780, 1250), fill=(4, 4, 5))                                            # dark inside
    d.polygon([(270, 260), (110, 330), (110, 1210), (270, 1280)], fill=(18, 17, 16))             # left door swung open
    d.polygon([(810, 260), (970, 330), (970, 1210), (810, 1280)], fill=(18, 17, 16))             # right door
    d.rectangle((140, 740, 152, 800), fill=(60, 60, 60)); d.rectangle((928, 740, 940, 800), fill=(60, 60, 60))
    for sy in (560, 860): d.rectangle((300, sy, 780, sy + 16), fill=(30, 28, 26))                # shelves
    glow = Image.new("L", (W, H), 0); ImageDraw.Draw(glow).ellipse((330, 650, 750, 980), fill=110)
    glow = glow.filter(ImageFilter.GaussianBlur(70))
    img = Image.composite(Image.new("RGB", (W, H), (120, 110, 85)), img, glow); d = ImageDraw.Draw(img)
    d.polygon([(420, 860), (660, 860), (640, 815), (440, 815)], fill=(95, 82, 60))               # notebook lying flat
    d.line((440, 838, 640, 838), fill=(60, 50, 38), width=3)
    for _ in range(90): d.point((random.randint(440, 640), random.randint(816, 858)), fill=(130, 120, 100))   # dust
    for _ in range(60): d.point((random.randint(300, 780), random.randint(300, 1240)), fill=(50, 48, 44))
    return img
def scene_rohit_room():   # senior Rohit's room: empty, door open to the corridor light, the same notebook on his bed
    img = Image.fromarray(np.full((H, W, 3), (9, 10, 13), np.uint8)); d = ImageDraw.Draw(img)
    d.rectangle((0, 1250, W, H), fill=(6, 6, 8))                                                  # floor
    d.rectangle((700, 380, 940, 1250), fill=(150, 160, 150))                                      # open door: corridor light
    d.polygon([(700, 1250), (940, 1250), (1080, 1500), (520, 1500)], fill=(40, 42, 40))           # light spill on floor
    d.polygon([(700, 380), (620, 420), (620, 1220), (700, 1250)], fill=(24, 18, 12))              # door leaf
    S2 = (3, 3, 5)
    d.rectangle((90, 1000, 560, 1050), fill=S2); d.rectangle((90, 1050, 112, 1250), fill=S2); d.rectangle((538, 1050, 560, 1250), fill=S2)  # bed
    d.rounded_rectangle((100, 975, 550, 1003), radius=8, fill=(20, 20, 26))                       # empty, made bed
    d.rounded_rectangle((110, 945, 220, 980), radius=14, fill=(26, 26, 32))                       # pillow
    d.polygon([(300, 975), (440, 975), (428, 950), (312, 950)], fill=(95, 82, 60))                # the same notebook
    d.line((312, 962, 428, 962), fill=(60, 50, 38), width=3)
    return img
def scene_warden():   # warden Mishra ji's office at night: desk lamp, shelves of old registers, Mishra ji seated, Aman standing
    img = Image.fromarray(np.full((H, W, 3), (12, 11, 10), np.uint8)); d = ImageDraw.Draw(img)
    d.rectangle((0, 1250, W, H), fill=(6, 5, 5))                                                  # floor
    d.rectangle((620, 300, 1040, 1000), fill=(20, 16, 12))                                        # shelf
    for sy in range(360, 1000, 160):
        d.rectangle((620, sy + 120, 1040, sy + 132), fill=(8, 6, 5))
        xb = 640
        while xb < 1010:
            bw = random.randint(26, 46); d.rectangle((xb, sy + random.randint(10, 40), xb + bw, sy + 120), fill=random.choice([(46, 30, 20), (36, 28, 22), (52, 40, 26)])); xb += bw + 6
    d.rectangle((90, 520, 330, 760), fill=(22, 20, 18)); d.rectangle((110, 540, 310, 740), fill=(30, 28, 25))   # old notice board
    S2 = (3, 3, 4)
    d.rectangle((120, 1080, 820, 1120), fill=S2); d.rectangle((140, 1120, 170, 1300), fill=S2); d.rectangle((770, 1120, 800, 1300), fill=S2)  # desk
    person(d, 330, 1250, 1.0, 1, 0, S2)                                                          # Mishra ji seated behind desk
    d.line((560, 1078, 600, 960), fill=S2, width=8); d.polygon([(560, 960), (640, 960), (620, 920), (580, 920)], fill=S2)   # desk lamp
    d.polygon([(420, 1078), (560, 1078), (550, 1062), (430, 1062)], fill=(150, 135, 100))         # open register on desk
    person(d, 930, 1330, 1.25, -1, 0, S2)                                                        # Aman standing, holding the notebook
    return img
def scene_register():   # close-up: 2016 hostel register, entry for room 304 with a small passport photo
    img = Image.fromarray(np.full((H, W, 3), (10, 8, 6), np.uint8))
    img = add_glow(img, 540, 760, 520, (70, 55, 30)); d = ImageDraw.Draw(img)
    d.polygon([(120, 300), (960, 300), (1000, 1260), (80, 1260)], fill=(170, 150, 112))            # open register pages
    d.line((540, 300, 540, 1260), fill=(110, 95, 70), width=6)
    for ry in range(380, 1240, 70): d.line((110, ry, 975, ry), fill=(140, 122, 92), width=2)      # ruled lines
    for ry in range(400, 1200, 70):
        if 610 <= ry <= 760: continue
        for xs in (150, 600): d.line((xs, ry, xs + random.randint(180, 330), ry), fill=(70, 62, 60), width=4)   # faded handwriting
    d.rectangle((140, 600, 960, 780), outline=(150, 40, 30), width=6)                             # the circled 304 row
    d.rectangle((640, 615, 770, 765), fill=(205, 200, 185)); d.rectangle((650, 625, 760, 755), fill=(150, 150, 150))   # photo
    d.ellipse((680, 640, 730, 700), fill=(30, 30, 32)); d.polygon([(660, 755), (750, 755), (735, 705), (675, 705)], fill=(30, 30, 32))
    try:
        from PIL import ImageFont
        fnt = ImageFont.truetype(subprocess.run(["fc-match", "-f", "%{file}", "Noto Sans:bold"], capture_output=True, text=True).stdout, 64)
        d.text((180, 690), "304", fill=(40, 30, 26), font=fnt, anchor="lm")
        d.text((180, 345), "2016", fill=(60, 45, 35), font=fnt, anchor="lm")
    except Exception: pass
    for _ in range(300): d.point((random.randint(90, 990), random.randint(300, 1255)), fill=(120, 105, 80))
    return img
def scene_morning():   # next morning in room 304: pale sunlight, Rohit's empty chair pushed in, the desk wiped clean
    y = np.linspace(0, 1, H)[:, None]
    g = (np.array([70, 74, 80]) * (1 - y)[..., None] + np.array([22, 22, 24]) * y[..., None]).repeat(W, 1)
    img = Image.fromarray(g.astype(np.uint8))
    img = add_glow(img, 660, 560, 380, (90, 80, 55)); d = ImageDraw.Draw(img)
    d.rectangle((480, 330, 840, 780), fill=(190, 185, 160)); d.line((660, 330, 660, 780), fill=(40, 40, 42), width=12); d.line((480, 555, 840, 555), fill=(40, 40, 42), width=12)
    d.polygon([(480, 780), (840, 780), (1000, 1300), (320, 1300)], fill=(48, 46, 42))           # light beam on the floor
    d.rectangle((0, 1300, W, H), fill=(18, 18, 20))
    S2 = (12, 12, 14)
    d.rectangle((260, 1020, 860, 1050), fill=S2); d.rectangle((280, 1050, 305, 1300), fill=S2); d.rectangle((815, 1050, 840, 1300), fill=S2)  # desk
    d.rectangle((400, 990, 560, 1018), fill=(28, 28, 30))                                         # closed laptop
    d.polygon([(620, 1016), (760, 1016), (750, 996), (630, 996)], fill=(95, 82, 60))               # the notebook, put back
    d.rectangle((470, 1110, 650, 1130), fill=S2); d.rectangle((480, 1130, 498, 1300), fill=S2); d.rectangle((622, 1130, 640, 1300), fill=S2)  # chair, empty
    d.rectangle((470, 940, 490, 1110), fill=S2); d.rectangle((470, 940, 650, 960), fill=S2)
    return img
def shikhara(d, cx, base, w, h, col):   # Dravida-style stepped temple tower with a dome on top
    tiers = 5
    for k in range(tiers):
        tw = w * (1 - k * 0.16); th = h * 0.75 / tiers
        y1 = base - k * th
        d.rectangle((cx - tw / 2, y1 - th, cx + tw / 2, y1), fill=col)
        for j in range(-2, 3):
            d.rectangle((cx + j * tw / 5 - tw * 0.05, y1 - th - th * 0.25, cx + j * tw / 5 + tw * 0.05, y1 - th), fill=col)
    top = base - h * 0.75; dw = w * 0.32
    d.ellipse((cx - dw / 2, top - dw * 0.8, cx + dw / 2, top + dw * 0.2), fill=col)
    d.polygon([(cx - 8, top - dw * 0.78), (cx + 8, top - dw * 0.78), (cx, top - dw * 1.25)], fill=col)   # kalasha
def scene_O():   # Kailasa temple standing inside the rock-cut pit, golden afternoon light
    img = sky((200, 120, 60), (90, 45, 22), stars=0)
    img = add_glow(img, 540, 700, 300, (90, 60, 20)); d = ImageDraw.Draw(img)
    R1, R2, S = (96, 52, 30), (70, 36, 22), (22, 10, 6)
    d.polygon([(0, 560), (230, 600), (230, H), (0, H)], fill=R1)          # left cliff wall
    d.polygon([(W, 540), (850, 590), (850, H), (W, H)], fill=R1)          # right cliff wall
    for yy in range(640, H, 90):
        d.line((0, yy, 230, yy + 12), fill=R2, width=4); d.line((850, yy + 10, W, yy - 4), fill=R2, width=4)
    for x in (30, 110, 190): d.rectangle((x, 1000, x + 40, 1200), fill=R2)   # carved cave openings in the wall
    for x in (880, 960): d.rectangle((x, 1000, x + 40, 1200), fill=R2)
    d.rectangle((230, 1240, 850, H), fill=(40, 20, 12))                   # courtyard floor
    d.rectangle((330, 1000, 750, 1250), fill=S)                           # plinth
    for x in range(350, 740, 60): d.rectangle((x, 1150, x + 30, 1250), fill=(34, 16, 10))   # elephant frieze hint
    shikhara(d, 540, 1000, 330, 560, S)
    d.rectangle((640, 860, 660, 1240), fill=S); d.rectangle((420, 860, 440, 1240), fill=S)  # pillars (dhvaja stambha)
    return img
def scene_N():   # carving from the top: a hill with the shikhara emerging from it, tiny carvers with chisels on top
    img = sky((150, 80, 44), (60, 28, 14), stars=0); d = ImageDraw.Draw(img)
    hill, S = (84, 46, 28), (14, 7, 4)
    d.polygon([(0, 900), (300, 820), (780, 820), (W, 880), (W, H), (0, H)], fill=hill)
    d.polygon([(320, 820), (760, 820), (740, 1300), (340, 1300)], fill=(40, 20, 12))      # the cut
    shikhara(d, 540, 1100, 260, 420, (58, 30, 18))                                       # tower emerging from the rock
    d.rectangle((340, 1100, 740, 1300), fill=hill)                                       # still-uncut rock below it
    for k in range(8): d.line((340, 1110 + k * 24, 740, 1110 + k * 24), fill=(70, 38, 24), width=3)
    for i, x in enumerate((150, 240, 840, 930)):                                         # carvers on the hilltop
        y = 860 if x < 540 else 875
        person(d, x, y, 0.42, 1 if x < 540 else -1, 0, S, arm_up=True)
    return img
def scene_U():   # the queen keeping her vow: a woman with a diya, temple top far away at dawn
    img = sky((60, 34, 60), (200, 110, 60), stars=30)
    img = add_glow(img, 660, 1240, 120, (110, 70, 20)); d = ImageDraw.Draw(img)
    G = 1300; S = (12, 6, 6)
    d.polygon([(0, 1000), (400, 950), (W, 990), (W, G), (0, G)], fill=(40, 22, 22))       # distant hills
    shikhara(d, 820, 990, 120, 200, (24, 12, 12))
    d.rectangle((0, G, W, H), fill=S)
    tree(d, 100, G, 700, S)
    woman(d, 520, G + 30, 1.25, S)
    d.ellipse((620, G - 30, 700, G + 5), fill=(120, 70, 30)); d.polygon([(660, G - 28), (650, G - 60), (660, G - 95), (670, G - 60)], fill=(255, 190, 80))
    return img
def snake(d, x, y, ln, col=(0, 0, 0), t=0.0, head=0.0, w=14):   # a long snake lying on the ground, head lifted by `head`
    pts = [(x + i * ln / 30, y + 9 * math.sin(i / 2.3 + t * 3)) for i in range(31)]
    d.line(pts, fill=col, width=w, joint="curve")
    hx, hy = pts[-1]
    d.line((hx, hy, hx + 14, hy - 80 * head), fill=col, width=w)
    d.ellipse((hx - 4, hy - 80 * head - 16, hx + 34, hy - 80 * head + 10), fill=col)
def scene_X():   # Ruru in the forest at dusk, staff raised over a snake on the ground
    img = sky((92, 40, 30), (20, 8, 8), stars=20)
    img = add_glow(img, 600, 1150, 300, (70, 34, 14)); d = ImageDraw.Draw(img)
    G = 1290; S = (8, 4, 3)
    d.rectangle((0, G, W, H), fill=S)
    for x in (60, 190, 900, 1030): tree(d, x + random.randint(-20, 20), G + 10, random.randint(420, 560), (34, 14, 10))
    person(d, 330, G, 1.35, 1, 0.25, S, arm_up=True)                      # Ruru
    hx, hy = 330 + 40 * 1.35, G - 330 * 1.35 * 0.75
    d.line((hx - 20, hy + 60, hx + 70, hy - 230), fill=S, width=18)          # raised staff
    d.ellipse((310, G - 330 * 1.35 - 34, 344, G - 330 * 1.35 + 2), fill=S) # jata
    return img
def scene_S():   # long ago: a rishi at his fire-sacrifice, a friend creeping up with a snake made of grass
    img = sky((40, 22, 30), (10, 5, 6), stars=60); d = ImageDraw.Draw(img)
    G = 1290; S = (6, 3, 2)
    d.rectangle((0, G, W, H), fill=S)
    hut(d, 900, G, 240, S); tree(d, 90, G, 850, S)
    kneeling(d, 600, G, 1.25, S, bow=0.1)                                    # Khagama at the fire
    d.polygon([(380, G), (420, G - 50), (500, G - 50), (540, G)], fill=(30, 14, 6))   # havan kund
    d.polygon([(410, G - 50), (440, G - 130), (460, G - 95), (480, G - 160), (510, G - 50)], fill=(255, 150, 50))
    d.polygon([(435, G - 50), (458, G - 105), (482, G - 50)], fill=(255, 220, 120))
    person(d, 190, G, 1.15, 1, 0.3, S)                                       # Sahasrapat creeping in
    for k in range(14):                                                      # the grass snake, hanging from his hand
        d.line((237 + k * 6, G - 200 + 30 * math.sin(k / 2), 243 + k * 6, G - 215 + 30 * math.sin(k / 2)), fill=(70, 80, 30), width=3)
    d.line([(235 + k * 6, G - 200 + 30 * math.sin(k / 2)) for k in range(16)], fill=(90, 105, 40), width=11)
    return img
def scene_I():   # dawn light in the forest: the snake form falls away, a radiant rishi stands before Ruru
    img = add_glow(sky((50, 30, 40), (120, 70, 40), stars=0), 700, 1050, 320, (90, 66, 36)); d = ImageDraw.Draw(img)
    G = 1290; S = (10, 5, 4)
    d.rectangle((0, G, W, H), fill=S)
    for x in (50, 170, 960, 1050): tree(d, x + random.randint(-20, 20), G + 10, random.randint(420, 560), (40, 22, 16))
    person(d, 300, G, 1.3, -1, 0, S)                                         # Ruru, staff lowered
    d.line((230, G - 340, 210, G), fill=S, width=16)
    d.ellipse((283, G - 429 - 34, 317, G - 429 + 2), fill=S)
    return img
# ---------- Roopkund (skeleton lake) scenes ----------
def peaks(d, base, pts, col, snow=None):   # a mountain ridge from (x, height) points, optional snow caps
    d.polygon([(0, base)] + [(x, base - h) for x, h in pts] + [(W, base)], fill=col)
    if snow:
        for i in range(1, len(pts) - 1):
            x, h = pts[i]
            if h > pts[i - 1][1] and h > pts[i + 1][1]:
                d.polygon([(x, base - h), (x - 70, base - h + 110), (x - 20, base - h + 80), (x + 25, base - h + 120), (x + 70, base - h + 100)], fill=snow)
def bones(d, x, y, s, col):   # a small heap of remains: skull + a few long bones (kept small and dignified)
    d.ellipse((x - 26 * s, y - 40 * s, x + 26 * s, y), fill=col)
    d.rectangle((x - 16 * s, y - 6 * s, x + 16 * s, y + 6 * s), fill=col)
    d.ellipse((x - 15 * s, y - 28 * s, x - 4 * s, y - 16 * s), fill=(20, 22, 30)); d.ellipse((x + 4 * s, y - 28 * s, x + 15 * s, y - 16 * s), fill=(20, 22, 30))
    for dx, dy, ang in ((50, 6, 0.2), (-70, 10, -0.3), (90, 14, 0.9)):
        cx, cy = x + dx * s, y + dy * s; L2 = 46 * s
        d.line((cx - L2 * math.cos(ang), cy - L2 * math.sin(ang), cx + L2 * math.cos(ang), cy + L2 * math.sin(ang)), fill=col, width=int(9 * s) + 1)
def scene_k():   # Roopkund: a small glacial lake in a bowl of snowy peaks, blue-grey dusk
    img = sky((40, 52, 80), (120, 120, 140), stars=40); d = ImageDraw.Draw(img)
    peaks(d, 1000, [(0, 380), (180, 560), (330, 420), (520, 690), (700, 470), (880, 600), (1080, 400)], (70, 78, 100), (200, 208, 222))
    peaks(d, 1120, [(0, 300), (160, 220), (300, 330), (540, 180), (760, 320), (920, 240), (1080, 340)], (46, 50, 64), (170, 176, 190))
    d.rectangle((0, 1120, W, H), fill=(38, 40, 50))
    d.ellipse((240, 1060, 840, 1250), fill=(60, 78, 96)); d.ellipse((290, 1085, 790, 1225), fill=(78, 100, 120))   # the lake
    for k2 in range(4): d.line((360 + k2 * 25, 1120 + k2 * 25, 720 - k2 * 25, 1120 + k2 * 25), fill=(110, 130, 150), width=2)
    for _ in range(40):
        rx, ry = random.randint(0, W), random.randint(1200, 1330); r = random.randint(10, 34)
        d.ellipse((rx - r, ry - r * 0.6, rx + r, ry + r * 0.6), fill=(26, 28, 34))
    for _ in range(260): d.point((random.randint(0, W), random.randint(1120, 1330)), fill=(190, 194, 205))   # snow patches
    return img
def scene_s():   # the lake shore close up: rocks and scattered remains in old snow
    img = sky((50, 60, 86), (130, 128, 140), stars=0); d = ImageDraw.Draw(img)
    peaks(d, 820, [(0, 300), (260, 470), (520, 340), (780, 520), (1080, 330)], (64, 70, 90), (196, 202, 216))
    d.rectangle((0, 820, W, 960), fill=(72, 92, 112))                                    # lake water behind
    d.rectangle((0, 960, W, H), fill=(52, 54, 62))
    for _ in range(70):
        rx, ry = random.randint(-20, W + 20), random.randint(960, 1330); r = random.randint(16, 60)
        d.ellipse((rx - r, ry - r * 0.55, rx + r, ry + r * 0.55), fill=random.choice([(30, 32, 38), (40, 42, 50), (24, 25, 30)]))
    for _ in range(500): d.point((random.randint(0, W), random.randint(960, 1330)), fill=(200, 204, 214))
    BC = (176, 168, 150)
    for x, y, s in ((300, 1150, 1.3), (690, 1220, 1.1), (860, 1080, 0.8), (150, 1290, 0.9), (520, 1030, 0.7)): bones(d, x, y, s, BC)
    return img
def scene_hail():   # the legend: a line of pilgrims on a high ridge under a hail storm
    img = sky((26, 28, 40), (70, 66, 74), stars=0); d = ImageDraw.Draw(img)
    for _ in range(12):                                                                  # storm clouds
        cx, cy, r = random.randint(-100, W + 100), random.randint(120, 620), random.randint(140, 280)
        d.ellipse((cx - r * 1.6, cy - r * 0.6, cx + r * 1.6, cy + r * 0.6), fill=(36 + random.randint(0, 14), 38 + random.randint(0, 14), 50 + random.randint(0, 14)))
    peaks(d, 1000, [(0, 260), (300, 420), (620, 300), (900, 460), (1080, 320)], (50, 54, 66), (150, 154, 166))
    S = (10, 10, 14); G = 1290
    d.polygon([(0, G - 120), (W, G - 10), (W, H), (0, H)], fill=S)                       # the ridge path
    for i, x in enumerate(range(140, 1000, 130)):
        y = G - 120 + 110 * x / W
        if i == 3: d.rectangle((x - 70, y - 380, x + 70, y - 330), fill=S)               # a palanquin canopy (the royal party)
        person(d, x, y, 0.85, 1, 0.3 * math.sin(i), S)
    return img
def scene_dna():   # the 2019 lab study: a glowing double helix in the dark
    img = Image.fromarray(np.full((H, W, 3), (6, 12, 24), np.uint8))
    img = add_glow(img, 540, 760, 360, (10, 40, 70)); d = ImageDraw.Draw(img)
    for yy in range(260, 1270, 6):
        ph = (yy - 260) / 70.0; x1 = 540 + 210 * math.sin(ph); x2 = 540 - 210 * math.sin(ph)
        if yy % 48 == 0: d.line((x1, yy, x2, yy), fill=(60, 150, 200), width=6)
        d.ellipse((x1 - 9, yy - 9, x1 + 9, yy + 9), fill=(120, 210, 255) if math.cos(ph) > 0 else (50, 100, 140))
        d.ellipse((x2 - 9, yy - 9, x2 + 9, yy + 9), fill=(255, 190, 90) if math.cos(ph) < 0 else (130, 90, 40))
    return img
# ---------- Series 3: highway lift (NH-19, truck driver Balwant) ----------
def _font(size, name="Noto Sans:bold"):
    from PIL import ImageFont
    return ImageFont.truetype(subprocess.run(["fc-match", "-f", "%{file}", name], capture_output=True, text=True).stdout, size)
def road(d, hz=1040, col=(16, 16, 18)):   # straight highway going to the horizon, dashed centre line
    d.polygon([(-200, 1500), (W + 200, 1500), (575, hz), (505, hz)], fill=col)
    for k2 in range(9):
        f0, f1 = (k2 / 9) ** 1.8, ((k2 + 0.45) / 9) ** 1.8
        y0, y1 = hz + (1500 - hz) * f0, hz + (1500 - hz) * f1
        d.polygon([(540 - 2 - 10 * f0, y0), (540 + 2 + 10 * f0, y0), (540 + 2 + 10 * f1, y1), (540 - 2 - 10 * f1, y1)], fill=(120, 110, 80))
def scene_t():   # empty highway at night, a truck from behind with red tail lights, its headlights lighting the road ahead
    img = moon(sky((6, 10, 24), (2, 3, 6)), 820, 380, 70); d = ImageDraw.Draw(img)
    d.rectangle((0, 1040, W, H), fill=(3, 3, 4)); road(d)
    for x0 in (60, 230, 880, 1010): tree(d, x0, 1050, random.randint(420, 620), (2, 2, 3))
    img = add_glow(img, 540, 1020, 230, (90, 75, 40)); d = ImageDraw.Draw(img)                    # headlight wash ahead
    d.rectangle((370, 760, 710, 1190), fill=(6, 6, 8)); d.rectangle((360, 1190, 720, 1215), fill=(4, 4, 5))   # cargo box + bumper
    for x0 in (400, 650): d.ellipse((x0 - 20, 1215, x0 + 20, 1290), fill=(2, 2, 2))             # wheels
    img = add_glow(img, 395, 1170, 45, (160, 20, 20)); img = add_glow(img, 685, 1170, 45, (160, 20, 20)); d = ImageDraw.Draw(img)
    d.rectangle((385, 1160, 405, 1180), fill=(255, 60, 50)); d.rectangle((675, 1160, 695, 1180), fill=(255, 60, 50))
    try: d.text((540, 1010), "NH 19", fill=(30, 30, 34), font=_font(70), anchor="mm")
    except Exception: pass
    return img
def scene_l():   # through the windshield: headlight beams on the road, a woman in a red saree with a steel tiffin
    img = sky((4, 6, 14), (2, 2, 4), 60); d = ImageDraw.Draw(img)
    d.rectangle((0, 1000, W, H), fill=(3, 3, 4)); road(d, 1000)
    beam = Image.new("L", (W, H)); bd = ImageDraw.Draw(beam)
    bd.polygon([(-100, 1500), (W + 100, 1500), (700, 1020), (380, 1020)], fill=120)
    beam = np.asarray(beam.filter(ImageFilter.GaussianBlur(60)), np.float32)[..., None] / 255
    img = Image.fromarray(np.clip(np.asarray(img, np.float32) + beam * np.array([150, 130, 80]), 0, 255).astype(np.uint8)); d = ImageDraw.Draw(img)
    woman(d, 540, 1330, 1.05, (80, 8, 12))                                                    # red saree
    d.ellipse((540 - 21, 1330 - 336, 540 + 21, 1330 - 290), fill=(18, 6, 6))                 # face in shadow
    d.rectangle((600, 1180, 640, 1250), fill=(175, 180, 185)); d.line((600, 1200, 640, 1200), fill=(110, 112, 118), width=3)
    d.line((600, 1225, 640, 1225), fill=(110, 112, 118), width=3); d.arc((604, 1160, 636, 1195), 180, 360, fill=(175, 180, 185), width=5)  # tiffin
    d.rectangle((0, 0, W, 170), fill=(0, 0, 0)); d.polygon([(0, 170), (90, 170), (0, 700)], fill=(0, 0, 0))   # windshield frame
    d.polygon([(W, 170), (W - 90, 170), (W, 700)], fill=(0, 0, 0))
    return img
def cabin(with_woman=True):   # truck cabin at night: wheel, dashboard clock 2:17, rear-view mirror, passenger seat
    img = Image.fromarray(np.full((H, W, 3), (4, 4, 6), np.uint8)); d = ImageDraw.Draw(img)
    d.rectangle((40, 230, 1040, 880), fill=(8, 10, 20))                                       # windshield: dark road outside
    d.polygon([(250, 880), (830, 880), (560, 640), (520, 640)], fill=(26, 24, 20))
    img = add_glow(img, 540, 760, 170, (60, 52, 30)); d = ImageDraw.Draw(img)
    d.rectangle((0, 860, W, 1500), fill=(5, 5, 6))                                            # dashboard
    d.rounded_rectangle((420, 285, 660, 350), radius=14, fill=(34, 36, 40)); d.line((540, 230, 540, 285), fill=(0, 0, 0), width=10)  # mirror (empty)
    d.ellipse((110, 860, 500, 1250), outline=(16, 16, 18), width=30); d.line((305, 1055, 305, 1240), fill=(16, 16, 18), width=26)   # wheel
    d.rounded_rectangle((540, 950, 760, 1040), radius=8, fill=(2, 6, 3))
    try: d.text((650, 995), "2:17", fill=(70, 230, 110), font=_font(64), anchor="mm")
    except Exception: pass
    d.rounded_rectangle((760, 640, 1050, 1150), radius=40, fill=(14, 13, 12))                 # passenger seat back
    d.rectangle((740, 1110, 1060, 1180), fill=(12, 11, 10))
    if with_woman:
        R = (70, 8, 12)
        d.ellipse((880, 690, 940, 760), fill=(16, 4, 6)); d.ellipse((925, 690, 960, 725), fill=R)       # head + bun
        d.polygon([(850, 770), (970, 770), (1000, 1120), (820, 1120)], fill=R)
        d.polygon([(860, 690), (880, 680), (870, 900), (835, 880)], fill=(96, 12, 18))               # pallu over head
    else:
        d.rectangle((860, 990, 940, 1105), fill=(150, 155, 160)); d.arc((866, 965, 934, 1010), 180, 360, fill=(150, 155, 160), width=6)
        for yy in (1025, 1065): d.line((860, yy, 940, yy), fill=(90, 92, 98), width=4)
        for xx, yy in ((880, 1120), (915, 1135), (900, 1160)): d.ellipse((xx - 6, yy - 6, xx + 6, yy + 6), fill=(80, 100, 130))   # water drips
    return img
def scene_cabin(): return cabin(True)
def scene_cabin_empty(): return cabin(False)
def scene_bridge():   # the river bridge at night in fog: a broken gap in the railing with red bangles tied to it
    img = moon(sky((6, 9, 20), (3, 4, 8), 90), 230, 400, 60); d = ImageDraw.Draw(img)
    d.rectangle((0, 1080, W, H), fill=(5, 7, 10))                                                  # dark river
    for k2 in range(14):                                                                            # moonlight ripples
        yy = 1110 + k2 * 22; xx = 180 + (k2 * 53) % 160
        d.line((xx, yy, xx + 90 - k2 * 3, yy), fill=(40, 46, 58), width=3)
    d.rectangle((0, 900, W, 960), fill=(1, 1, 2))                                                  # bridge deck
    for x0 in (120, 470, 820): d.polygon([(x0, 960), (x0 + 110, 960), (x0 + 90, 1300), (x0 + 20, 1300)], fill=(1, 1, 2))   # pillars
    d.line((0, 820, 560, 820), fill=(1, 1, 2), width=12); d.line((760, 820, W, 820), fill=(1, 1, 2), width=12)   # top rail, gap
    for x0 in range(0, W, 60):
        if not 560 < x0 < 760: d.line((x0, 820, x0, 900), fill=(1, 1, 2), width=10)
    d.line((560, 820, 600, 870), fill=(1, 1, 2), width=12); d.line((760, 820, 730, 880), fill=(1, 1, 2), width=12)   # bent ends
    img = add_glow(img, 560, 835, 40, (90, 10, 14)); d = ImageDraw.Draw(img)
    for k2 in range(5): d.ellipse((538 + k2 * 4, 818 + k2 * 9, 566 + k2 * 4, 846 + k2 * 9), outline=(200, 30, 40), width=4)   # red bangles
    fog = Image.new("L", (W, H)); fd = ImageDraw.Draw(fog)
    for _ in range(9):
        fx, fy = random.randint(-200, W), random.randint(760, 1150); fd.ellipse((fx, fy, fx + 520, fy + 120), fill=70)
    fog = np.asarray(fog.filter(ImageFilter.GaussianBlur(50)), np.float32)[..., None] / 255
    return Image.fromarray(np.clip(np.asarray(img, np.float32) * (1 - fog * 0.5) + fog * 60, 0, 255).astype(np.uint8))
def scene_dhaba():   # roadside dhaba at night: one bulb, old Harnam Singh (turban, beard) behind the counter, the wet tiffin on it
    img = Image.fromarray(np.full((H, W, 3), (5, 4, 4), np.uint8)); d = ImageDraw.Draw(img)
    img = add_glow(img, 540, 560, 420, (95, 70, 30)); d = ImageDraw.Draw(img)
    d.line((540, 0, 540, 520), fill=(10, 10, 10), width=4); d.ellipse((515, 515, 565, 575), fill=(255, 220, 140))   # bulb
    d.polygon([(0, 380), (W, 380), (W, 430), (0, 430)], fill=(10, 8, 6))                            # tin roof edge
    img = add_glow(img, 900, 1080, 150, (120, 45, 10)); d = ImageDraw.Draw(img)                    # tandoor glow on the right
    d.ellipse((800, 1010, 1000, 1290), fill=(14, 8, 5)); d.ellipse((850, 1000, 950, 1040), fill=(220, 90, 30))
    S = (3, 3, 3)
    person(d, 430, 1300, 1.0, 1, 0, S)                                                                # Harnam Singh
    d.ellipse((392, 935, 468, 990), fill=S); d.ellipse((440, 930, 470, 960), fill=S)                 # turban
    d.polygon([(410, 1010), (450, 1010), (430, 1075)], fill=S)                                        # beard
    d.rectangle((150, 1180, 760, 1300), fill=(18, 12, 8)); d.rectangle((150, 1170, 760, 1185), fill=(30, 20, 12))   # counter
    for x0 in (210, 260): d.rectangle((x0, 1125, x0 + 34, 1172), fill=(150, 152, 158))               # steel glasses
    d.rectangle((560, 1080, 620, 1170), fill=(175, 180, 185)); d.arc((566, 1055, 614, 1100), 180, 360, fill=(175, 180, 185), width=5)   # tiffin
    for yy in (1110, 1140): d.line((560, yy, 620, yy), fill=(110, 112, 118), width=3)
    for xx, yy in ((575, 1178), (600, 1190)): d.ellipse((xx - 5, yy - 5, xx + 5, yy + 5), fill=(80, 100, 130))   # drips
    return img
# ---------- highway lift Part 3 (reel 09) ----------
def scene_x():   # through the windshield, racing at the broken bridge: lit deck, railings, the snapped end and the dark gap
    img = moon(sky((10, 15, 36), (3, 4, 9), 90), 250, 420, 55); d = ImageDraw.Draw(img)
    d.rectangle((0, 1000, W, H), fill=(6, 9, 15))                                                   # river far below
    deck = Image.new("L", (W, H)); ImageDraw.Draw(deck).polygon([(-60, 1420), (W + 60, 1420), (690, 900), (640, 915), (600, 885), (545, 912), (500, 890), (450, 918), (390, 900)], fill=255)
    m = np.asarray(deck, np.float32)[..., None] / 255
    lit = np.clip((np.linspace(0, H, H)[:, None, None] - 850) / 500, 0, 1)
    img = Image.fromarray(np.clip(np.asarray(img, np.float32) * (1 - m) + m * (np.array([105, 92, 62]) - 45 * lit), 0, 255).astype(np.uint8)); d = ImageDraw.Draw(img)
    for sgn in (-1, 1):                                                                              # railings to the snapped end
        for q in range(8):
            f0 = (q / 8) ** 1.7; xx = 540 + sgn * (160 + 520 * f0); yy = 905 + 500 * f0
            d.line((xx, yy, xx, yy - 60 - 130 * f0), fill=(60, 54, 42), width=int(6 + 10 * f0))
        d.line((540 + sgn * 160, 845, 540 + sgn * 680, 1215), fill=(60, 54, 42), width=10)
        d.line((540 + sgn * 160, 845, 540 + sgn * 120, 930), fill=(60, 54, 42), width=9)
    img = add_glow(img, 540, 1010, 230, (75, 65, 36)); d = ImageDraw.Draw(img)
    d.rectangle((0, 0, W, 200), fill=(2, 2, 3)); d.polygon([(0, 200), (100, 200), (0, 900)], fill=(2, 2, 3)); d.polygon([(W, 200), (W - 100, 200), (W, 900)], fill=(2, 2, 3))
    d.rounded_rectangle((-60, 1160, W + 60, H + 60), radius=60, fill=(7, 7, 9))                     # dashboard
    d.arc((190, 1070, 650, 1530), 180, 360, fill=(24, 24, 28), width=34)
    d.rounded_rectangle((690, 1185, 920, 1285), radius=10, fill=(2, 8, 4)); d.text((805, 1235), "2:17", fill=(70, 230, 110), font=_font(72), anchor="mm")
    return img
def scene_tiffin():   # close-up: red saree, two pale hands around the open steel tiffin, black river water running out of it
    img = Image.fromarray(np.full((H, W, 3), (6, 5, 8), np.uint8)); img = add_glow(img, 540, 800, 430, (40, 44, 60)); d = ImageDraw.Draw(img)
    d.polygon([(170, 1340), (230, 560), (400, 430), (680, 430), (850, 560), (910, 1340)], fill=(92, 10, 16))   # saree
    for q in range(6): d.line((400 + q * 56, 430, 260 + q * 112, 1340), fill=(70, 7, 12), width=8)
    d.line((400, 430, 260, 1340), fill=(170, 130, 50), width=9)                                       # gold border
    img = add_glow(img, 540, 900, 190, (40, 42, 48)); d = ImageDraw.Draw(img)
    d.rectangle((390, 850, 690, 1180), fill=(150, 155, 162))
    for xx, c in ((390, 95), (430, 190), (640, 105)): d.rectangle((xx, 850, xx + 30, 1180), fill=(c, c, c + 6))
    d.line((390, 1010, 690, 1010), fill=(85, 88, 94), width=8)
    d.ellipse((390, 800, 690, 900), fill=(185, 190, 196)); d.ellipse((408, 812, 672, 888), fill=(3, 6, 8))   # black water
    d.arc((450, 828, 630, 874), 190, 330, fill=(50, 66, 82), width=4); d.arc((500, 840, 585, 866), 190, 330, fill=(60, 78, 95), width=3)
    for xx, yy in ((440, 1090), (520, 1240), (600, 1130), (655, 1220)):
        d.rounded_rectangle((xx - 9, 868, xx + 9, yy), radius=9, fill=(8, 14, 18)); d.ellipse((xx - 13, yy - 16, xx + 13, yy + 12), fill=(8, 14, 18))
    for sgn in (-1, 1):                                                                              # pale hands + red bangles
        cx = 540 + sgn * 165
        d.line((540 + sgn * 330, 1300, cx, 1060), fill=(120, 122, 128), width=64)
        d.ellipse((cx - 50, 985, cx + 50, 1110), fill=(120, 122, 128))
        for q in range(4): d.line((cx, 1010 + q * 28, cx - sgn * 80, 1004 + q * 28), fill=(132, 134, 140), width=22)
        for q in range(3): d.line((540 + sgn * (235 + q * 20) - 30, 1130 + q * 30 + sgn * 20, 540 + sgn * (235 + q * 20) + 30, 1130 + q * 30 - sgn * 20), fill=(205, 28, 38), width=9)
    return img
def scene_window():   # the truck's side window from inside: wet glass, fog outside (the drenched man is drawn per frame)
    img = Image.fromarray(np.full((H, W, 3), (3, 3, 4), np.uint8)); g = sky((28, 38, 58), (14, 18, 28), 0)
    m = Image.new("L", (W, H)); ImageDraw.Draw(m).rounded_rectangle((120, 270, 960, 1330), radius=90, fill=255)
    img.paste(g, (0, 0), m); d = ImageDraw.Draw(img)
    d.rounded_rectangle((120, 270, 960, 1330), radius=90, outline=(22, 22, 26), width=26)
    d.rectangle((0, 1345, W, 1385), fill=(16, 16, 19))
    return img
def wet_man(a):   # overlay for scene_window: a drenched man at the glass, opacity a, pale eyes, one palm on the pane
    m = Image.new("RGBA", (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(m); c = (5, 8, 13, int(255 * a))
    d.ellipse((425, 520, 655, 830), fill=c); d.rectangle((490, 780, 590, 900), fill=c)
    d.polygon([(200, 1320), (265, 960), (480, 860), (600, 860), (815, 960), (880, 1320)], fill=c)
    for q in range(9): d.line((440 + q * 25, 560, 432 + q * 27, 640 + (q * 37) % 60), fill=c, width=14)
    e = (170, 190, 205, int(230 * a))
    d.ellipse((480, 665, 508, 681), fill=e); d.ellipse((572, 665, 600, 681), fill=e)
    h = (112, 124, 138, int(225 * a))
    d.ellipse((690, 900, 830, 1070), fill=h)                                                          # palm
    for x1, y1, x2, y2 in ((715, 940, 685, 800), (745, 920, 737, 770), (780, 920, 792, 778), (808, 940, 845, 815), (705, 1010, 640, 960)): d.line((x1, y1, x2, y2), fill=h, width=32); d.ellipse((x2 - 16, y2 - 16, x2 + 16, y2 + 16), fill=h)
    return m
def scene_edge():   # side view: the truck stopped with its nose at the snapped end of the bridge, headlights over empty air
    img = moon(sky((14, 20, 44), (5, 7, 14), 120), 800, 400, 75); d = ImageDraw.Draw(img)
    d.rectangle((0, 1180, W, H), fill=(6, 9, 15))
    for q in range(14): d.line((700 + (q * 53) % 170, 1200 + q * 20, 800 + (q * 53) % 170, 1200 + q * 20), fill=(52, 60, 76), width=3)
    d.polygon([(0, 1000), (640, 1000), (665, 1015), (625, 1030), (650, 1050), (600, 1062), (0, 1062)], fill=(2, 2, 3))   # deck, snapped
    for xx in (90, 400): d.polygon([(xx, 1060), (xx + 100, 1060), (xx + 85, 1400), (xx + 15, 1400)], fill=(2, 2, 3))
    beam = Image.new("L", (W, H)); ImageDraw.Draw(beam).polygon([(640, 925), (W + 50, 840), (W + 50, 1130), (640, 950)], fill=130)
    b = np.asarray(beam.filter(ImageFilter.GaussianBlur(22)), np.float32)[..., None] / 255
    img = Image.fromarray(np.clip(np.asarray(img, np.float32) + b * np.array([170, 150, 95]), 0, 255).astype(np.uint8)); d = ImageDraw.Draw(img)
    d.rectangle((60, 690, 455, 960), fill=(3, 3, 4)); d.polygon([(465, 735), (590, 735), (640, 850), (640, 960), (465, 960)], fill=(3, 3, 4))
    d.polygon([(500, 760), (580, 760), (612, 842), (500, 842)], fill=(74, 66, 40))                     # lit cab window
    for xx in (140, 260, 580): d.ellipse((xx - 48, 910, xx + 48, 1006), fill=(2, 2, 2)); d.ellipse((xx - 16, 942, xx + 16, 974), fill=(26, 26, 30))
    d.ellipse((626, 925, 650, 950), fill=(255, 235, 170)); img = add_glow(img, 60, 930, 40, (170, 20, 20))
    return img
def scene_mirror():   # close-up of the rear-view mirror: two pale figures side by side, red pallu; below it the clock reads 2:18
    img = Image.fromarray(np.full((H, W, 3), (5, 6, 10), np.uint8)); img = add_glow(img, 540, 700, 480, (22, 28, 48)); d = ImageDraw.Draw(img)
    d.rectangle((525, 0, 555, 520), fill=(14, 14, 17)); d.rounded_rectangle((70, 500, 1010, 960), radius=80, fill=(20, 20, 24))
    m = Image.new("L", (W, H)); ImageDraw.Draw(m).rounded_rectangle((98, 526, 982, 934), radius=64, fill=255)
    inn = Image.fromarray(np.full((H, W, 3), (30, 38, 56), np.uint8)); inn = add_glow(inn, 540, 720, 300, (26, 32, 44)); e = ImageDraw.Draw(inn)
    e.ellipse((310, 600, 440, 770), fill=(120, 122, 128)); e.polygon([(285, 940), (290, 640), (340, 565), (420, 565), (455, 640), (425, 640), (385, 600), (335, 640), (330, 780), (470, 830), (520, 940)], fill=(125, 14, 22))   # Sunita
    e.polygon([(230, 940), (300, 800), (450, 800), (525, 940)], fill=(110, 12, 18)); e.ellipse((368, 628, 382, 642), fill=(190, 20, 30))
    e.ellipse((640, 590, 770, 770), fill=(98, 104, 114)); e.pieslice((632, 575, 778, 740), 180, 360, fill=(8, 10, 14)); e.polygon([(545, 940), (610, 810), (800, 810), (870, 940)], fill=(18, 24, 36))   # her husband
    for xx in (345, 405, 675, 735): e.ellipse((xx - 10, 672, xx + 10, 682), fill=(8, 10, 14))
    inn = inn.filter(ImageFilter.GaussianBlur(3)); img.paste(inn, (0, 0), m); d = ImageDraw.Draw(img)
    d.rounded_rectangle((400, 1130, 680, 1260), radius=14, fill=(2, 8, 4)); d.text((540, 1195), "2:18", fill=(70, 230, 110), font=_font(92), anchor="mm")
    return img
# ---------- Astika and the sarpa satra (Bharat reel 05) ----------
def serpent(d, x, y, ln, ang, col, w=14, wav=0.5):   # a falling naga: a wavy body with a hooded head at (x, y)
    pts = [(x - math.cos(ang) * i * ln / 20 + math.sin(i * wav) * 18 * math.sin(ang), y - math.sin(ang) * i * ln / 20 + math.sin(i * wav) * 18 * math.cos(ang)) for i in range(21)]
    d.line(pts, fill=col, width=w, joint="curve")
    d.ellipse((x - w * 1.3, y - w * 1.1, x + w * 1.3, y + w * 1.1), fill=col)
def yagna_fire(img, d, cx, G, s=1.0):
    img = add_glow(img, cx, G - 160 * s, 380 * s, (110, 50, 12)); d = ImageDraw.Draw(img)
    d.polygon([(cx - 190 * s, G), (cx - 150 * s, G - 70 * s), (cx + 150 * s, G - 70 * s), (cx + 190 * s, G)], fill=(40, 18, 8))   # havan kund
    for k, (fx, fh) in enumerate(((-110, 200), (-50, 330), (10, 400), (70, 300), (120, 210))):
        d.polygon([(cx + (fx - 50) * s, G - 70 * s), (cx + fx * s, G - (70 + fh) * s), (cx + (fx + 50) * s, G - 70 * s)], fill=(255, 140, 40))
        d.polygon([(cx + (fx - 25) * s, G - 70 * s), (cx + fx * s, G - (70 + fh * 0.6) * s), (cx + (fx + 25) * s, G - 70 * s)], fill=(255, 214, 120))
    return img, d
def scene_yagna():   # Janamejaya's snake sacrifice: a great fire, priests around it, nagas falling from the sky
    img = sky((60, 22, 14), (14, 5, 4), stars=30); d = ImageDraw.Draw(img)
    G = 1290; S = (8, 3, 2)
    img, d = yagna_fire(img, d, 540, G, 1.15)
    d.rectangle((0, G, W, H), fill=S)
    for x, b in ((170, 0.15), (300, 0.1), (790, 0.1), (920, 0.15)): kneeling(d, x, G, 1.05, S, bow=b)   # ritviks chanting
    for x, y, a in ((400, 640, 1.2), (680, 560, 1.9), (250, 820, 1.0), (820, 800, 2.1), (540, 720, 1.57)):
        serpent(d, x, y, 300, a, (24, 10, 6), 14)
    return img
def scene_halt():   # Takshaka stopped in mid-air above the fire; the boy Astika below with a raised hand
    img = sky((70, 40, 30), (16, 7, 5), stars=40); d = ImageDraw.Draw(img)
    img = add_glow(img, 560, 640, 320, (80, 66, 44)); d = ImageDraw.Draw(img)                        # soft light around the halted naga
    G = 1290; S = (8, 3, 2)
    img, d = yagna_fire(img, d, 700, G, 0.9)
    d.rectangle((0, G, W, H), fill=S)
    serpent(d, 760, 640, 500, 0.12, (28, 12, 8), 22, 0.6)                                              # Takshaka, held in the sky
    person(d, 300, G, 0.95, 1, 0, S, arm_up=True)                                                     # the boy Astika
    d.ellipse((288, G - 313 - 28, 312, G - 313 - 4), fill=S)                                          # shikha
    kneeling(d, 960, G, 1.0, S, bow=0.05)
    return img
# ---------- Bharat reel 06: Rani ki Vav, Patan ----------
def vav_tiers(d, top, col, pil, n=7):   # the stepwell seen from its top end: tiers of pillared pavilions going down
    for k in range(n):
        x0 = 40 + k * 62; y0 = top + k * 118; x1 = W - x0
        d.rectangle((x0, y0, x1, y0 + 118), fill=tuple(max(0, c - k * 9) for c in col))
        d.rectangle((x0, y0, x1, y0 + 16), fill=pil)                                       # floor slab / lintel
        for x in range(int(x0) + 16, int(x1) - 10, 46): d.rectangle((x, y0 + 16, x + 13, y0 + 100), fill=pil)   # pillars
        d.rectangle((x0, y0 + 100, x1, y0 + 118), fill=pil)
    bx = 40 + n * 62; by = top + n * 118
    d.rectangle((bx, by, W - bx, by + 90), fill=(10, 6, 4))                                 # dark water at the bottom
def scene_vav():   # Rani ki Vav from the top: seven tiers of carved pavilions descending, golden light
    img = sky((210, 140, 70), (120, 66, 30), stars=0)
    img = add_glow(img, 540, 300, 260, (90, 60, 20)); d = ImageDraw.Draw(img)
    d.rectangle((0, 430, W, H), fill=(70, 40, 22))
    vav_tiers(d, 440, (150, 92, 50), (60, 32, 18))
    for x in range(120, 980, 6): d.point((x, 430), fill=(220, 170, 100))
    return img
def scene_silt():   # the flood: brown river water and silt over everything, only the well rim and a few pillar tops show
    img = sky((60, 48, 44), (110, 90, 70), stars=0); d = ImageDraw.Draw(img)
    for _ in range(10):
        cx, cy, r = random.randint(-100, W + 100), random.randint(150, 560), random.randint(140, 260)
        d.ellipse((cx - r * 1.6, cy - r * 0.5, cx + r * 1.6, cy + r * 0.5), fill=(70 + random.randint(0, 12), 58 + random.randint(0, 10), 52))
    d.rectangle((0, 820, W, H), fill=(92, 70, 46))
    for yy in range(840, 1330, 28):                                                          # silt layers / muddy water lines
        d.line([(x, yy + 8 * math.sin(x / 70 + yy)) for x in range(0, W + 20, 20)], fill=(110, 86, 58), width=3)
    d.ellipse((700, 1010, 920, 1080), fill=(40, 28, 18)); d.ellipse((730, 1022, 890, 1068), fill=(14, 10, 6))   # well shaft rim
    for x, h2 in ((200, 90), (300, 60), (420, 110)): d.rectangle((x, 1080 - h2, x + 26, 1080), fill=(40, 28, 18))  # pillar tops
    return img
def scene_niche():   # a carved wall: niches with silhouette figures, a reclining figure on a coiled serpent in the centre
    img = Image.fromarray(np.full((H, W, 3), (120, 74, 40), np.uint8))
    img = add_glow(img, 540, 760, 420, (70, 44, 18)); d = ImageDraw.Draw(img)
    S = (40, 22, 12)
    for row, yy in enumerate((300, 1000)):
        d.rectangle((0, yy - 30, W, yy - 10), fill=(80, 46, 24))
        for i, x in enumerate((90, 300, 780, 990)):
            d.rectangle((x - 80, yy, x + 80, yy + 360), fill=(70, 40, 22))
            d.polygon([(x - 80, yy), (x, yy - 60), (x + 80, yy)], fill=(70, 40, 22))
            woman(d, x, yy + 345, 0.95, S, step=0.3 * (i % 2))
    d.rectangle((400, 640, 680, 980), fill=(64, 36, 20))                                     # centre niche
    for k in range(4): d.ellipse((420 + k * 8, 900 - k * 22, 660 - k * 8, 960 - k * 22), fill=S)   # serpent coils
    d.ellipse((430, 790, 490, 850), fill=S); d.polygon([(470, 840), (650, 860), (650, 880), (470, 880)], fill=S)   # reclining figure
    for k in range(5): d.ellipse((400 + k * 22, 690 + abs(k - 2) * 10, 440 + k * 22, 760), fill=S)   # serpent hoods above
    return img
def scene_note():   # a hundred-rupee-style lavender note with a line drawing of the stepwell (stylised, not a copy)
    img = Image.fromarray(np.full((H, W, 3), (30, 22, 40), np.uint8))
    img = add_glow(img, 540, 800, 420, (60, 40, 80)); d = ImageDraw.Draw(img)
    d.rounded_rectangle((90, 560, 990, 1060), radius=24, fill=(178, 160, 200))
    d.rounded_rectangle((110, 580, 970, 1040), radius=18, outline=(120, 100, 150), width=4)
    L = (100, 80, 130)
    for k in range(5):
        x0 = 360 + k * 45; x1 = 900 - k * 45; y0 = 700 + k * 56
        d.rectangle((x0, y0, x1, y0 + 56), outline=L, width=4)
        for x in range(x0 + 20, x1 - 10, 34): d.line((x, y0 + 6, x, y0 + 50), fill=L, width=3)
    d.text((150, 610), "100", fill=L, font=_font(110))
    return img
# ---------- Bharat reel 07: Ulupi and Arjuna ----------
def archer(d, x, y, s, side, col):   # a standing warrior drawing a bow towards `side`
    person(d, x, y, s, side, 0, col)
    hh = 330 * s; ay = y - hh * 0.72; bx = x + side * 85 * s
    d.polygon([(x - 18 * s, y - hh + 4 * s), (x, y - hh - 34 * s), (x + 18 * s, y - hh + 4 * s)], fill=col)      # mukut
    d.line((x - side * 30 * s, ay, bx, ay), fill=col, width=int(16 * s) + 1)
    box = (bx - 60 * s, ay - 150 * s, bx + 60 * s, ay + 150 * s)
    d.arc(box, -75 if side > 0 else 105, 75 if side > 0 else 255, fill=col, width=int(10 * s) + 1)
    sx = bx + side * 15 * s
    d.line([(sx, ay - 145 * s), (x - side * 20 * s, ay), (sx, ay + 145 * s)], fill=col, width=3)
    d.line((x - side * 20 * s, ay, bx + side * 95 * s, ay), fill=col, width=5)
def horse(d, x, y, s, side, col):
    P = lambda a, b: (x + side * a * s, y - b * s)
    d.ellipse((x - 110 * s, y - 190 * s, x + 110 * s, y - 95 * s), fill=col)
    d.polygon([P(60, 150), P(105, 130), P(165, 250), P(125, 265)], fill=col)                                    # neck
    d.polygon([P(120, 268), P(138, 295), P(160, 268), P(222, 205), P(205, 186), P(140, 222)], fill=col)          # head
    for a in (-85, -60, 62, 88): d.line([P(a, 120), P(a + 8, 60), P(a, 0)], fill=col, width=int(18 * s) + 1)
    d.line([P(-100, 160), P(-140, 130), P(-150, 60)], fill=col, width=int(18 * s) + 1, joint="curve")             # tail
def scene_duel():   # Arjuna on foot against his son on a chariot with a tall banner, dusk
    img = sky((150, 62, 28), (54, 20, 12), stars=0); img = add_glow(img, 540, 900, 320, (120, 70, 25)); d = ImageDraw.Draw(img)
    d.ellipse((430, 760, 650, 980), fill=(250, 180, 90)); G = 1250; S = (10, 4, 3)
    d.polygon([(x, 1130 + 40 * math.sin(x / 130)) for x in range(0, W + 20, 20)] + [(W, G), (0, G)], fill=(70, 28, 16))
    d.rectangle((0, G, W, H), fill=S)
    archer(d, 230, G + 8, 1.05, 1, S)
    d.rectangle((760, G - 130, 1000, G - 80), fill=S)                                                           # chariot
    d.line((770, G - 130, 770, G - 190), fill=S, width=14)
    for wx in (820, 950):
        d.ellipse((wx - 68, G - 128, wx + 68, G + 8), outline=S, width=14)
        for k in range(6): d.line((wx, G - 60, wx + 62 * math.cos(k * 1.047), G - 60 + 62 * math.sin(k * 1.047)), fill=S, width=6)
    d.line((1000, G - 100, 1000, G - 640), fill=S, width=10); d.polygon([(1000, G - 640), (860, G - 600), (1000, G - 540)], fill=(120, 40, 20))
    archer(d, 880, G - 125, 0.85, -1, S)
    return img
def scene_ashva():   # the ashvamedha horse arriving at Manipura: horse and Arjuna, city in the distance
    img = sky((170, 96, 48), (90, 40, 20), stars=0); img = add_glow(img, 300, 820, 280, (110, 70, 30)); d = ImageDraw.Draw(img)
    G = 1250; S = (10, 5, 3); M = (84, 38, 22)
    for cx, b, h in ((760, 220, 380), (940, 180, 300), (620, 150, 240)): shikhara(d, cx, 1180, b, h, M)
    d.polygon([(x, 1170 + 18 * math.sin(x / 90)) for x in range(0, W + 20, 20)] + [(W, G), (0, G)], fill=M)
    d.rectangle((0, G, W, H), fill=S)
    horse(d, 560, G + 6, 1.25, 1, S); person(d, 220, G + 8, 1.1, 1, 0, S)
    d.polygon([(200, G - 350), (220, G - 396), (240, G - 350)], fill=S); d.arc((150, G - 330, 210, G - 60), 90, 270, fill=S, width=9)   # mukut, bow on the back
    return img
def scene_ulupi():   # the Naga princess Ulupi rises out of the earth in green light before the young king
    img = add_glow(sky((14, 40, 38), (4, 10, 10), stars=100), 700, 980, 420, (30, 110, 84)); d = ImageDraw.Draw(img)
    G = 1250; S = (3, 8, 7)
    d.rectangle((0, G, W, H), fill=S)
    for k in range(5): d.ellipse((700 - 110 - k * 45, G - 14 - k * 6, 700 + 110 + k * 45, G + 14 + k * 6), outline=(40, 120 - k * 18, 92 - k * 14), width=4)
    for k in range(5):   # a fan of naga hoods as a halo behind her
        a = math.pi * (0.26 + 0.12 * k); ux, uy = math.cos(a), -math.sin(a)
        pt = lambda r, w: (700 + ux * r - uy * w, 1000 + uy * r + ux * w)
        d.polygon([pt(0, -16), pt(90, -20), pt(150, -44), pt(195, -40), pt(235, -14), pt(246, 0), pt(235, 14), pt(195, 40), pt(150, 44), pt(90, 20), pt(0, 16)], fill=(8, 36, 30))
        for e in (-9, 9): ex, ey = pt(212, e); d.ellipse((ex - 4, ey - 4, ex + 4, ey + 4), fill=(120, 220, 170))
    woman(d, 700, G + 4, 1.15, S)
    person(d, 260, G + 6, 1.05, 1, 0, S); d.polygon([(242, 910), (260, 868), (278, 910)], fill=S)
    return img
def scene_mani():   # Arjuna lies fallen, his son kneels, Ulupi and Chitrangada beside (the gem glows per frame)
    img = add_glow(sky((44, 24, 40), (14, 7, 12), stars=80), 500, 1080, 420, (60, 40, 46)); d = ImageDraw.Draw(img)
    G = 1250; S = (5, 3, 5)
    d.rectangle((0, G, W, H), fill=S)
    d.rounded_rectangle((330, G - 52, 700, G + 4), radius=26, fill=S); d.ellipse((694, G - 64, 750, G - 8), fill=S)   # Arjuna lying
    kneeling(d, 230, G + 4, 1.2, S, bow=0.6); woman(d, 900, G + 4, 1.05, S); woman(d, 90, G + 4, 0.95, S)
    d.line((470, G + 2, 620, G + 10), fill=(60, 40, 50), width=5)
    return img
def scene_vasu():   # the eight Vasus as lights on the Ganga bank; Ganga as a radiant figure
    img = sky((14, 24, 54), (6, 10, 24), stars=220); img = moon(img, 830, 400, 60); d = ImageDraw.Draw(img)
    G = 1090
    d.polygon([(0, 960), (220, 860), (430, 970), (680, 840), (900, 960), (W, 880), (W, G), (0, G)], fill=(10, 16, 34))
    d.rectangle((0, G, W, 1290), fill=(26, 48, 84))
    for k in range(26):
        x, y = random.randint(0, W), random.randint(G + 8, 1280); d.line((x, y, x + random.randint(50, 160), y), fill=(64, 100, 150), width=3)
    d.rectangle((0, 1290, W, H), fill=(4, 6, 12))
    m = Image.new("L", (W, H)); md = ImageDraw.Draw(m); woman(md, 540, 1150, 1.1, 255)
    for x in (80, 190, 300, 405, 675, 780, 890, 1000): person(md, x, 1292, 0.62, 1, 0, 255)
    core = m.filter(ImageFilter.GaussianBlur(5)); halo = m.filter(ImageFilter.GaussianBlur(40))
    a = np.asarray(img, np.float32); mm = np.asarray(core, np.float32)[..., None] / 255; hm = np.asarray(halo, np.float32)[..., None] / 255
    a = a * (1 - mm * 0.8) + np.array([225, 236, 255]) * mm * 0.8 + np.array([110, 150, 230]) * hm * 0.6
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
def bricks(d, x0, y0, x1, y1, col, mortar, bw=56, bh=22):   # a brick-wall pattern inside a rectangle
    d.rectangle((x0, y0, x1, y1), fill=mortar)
    for r, yy in enumerate(range(int(y0), int(y1), bh)):
        off = (bw // 2) * (r % 2)
        for xx in range(int(x0) - off, int(x1), bw):
            d.rectangle((max(x0, xx + 2), yy + 2, min(x1, xx + bw - 2), min(y1, yy + bh - 2)), fill=col)
def boat(d, x, y, s, col):   # small Harappan-style boat with a mast and a square sail
    d.polygon([(x - 120 * s, y - 30 * s), (x + 120 * s, y - 30 * s), (x + 80 * s, y + 10 * s), (x - 80 * s, y + 10 * s)], fill=col)
    d.line((x, y - 30 * s, x, y - 230 * s), fill=col, width=max(3, int(7 * s)))
    d.polygon([(x + 6 * s, y - 220 * s), (x + 95 * s, y - 200 * s), (x + 95 * s, y - 70 * s), (x + 6 * s, y - 60 * s)], fill=col)
def scene_lothal_mound():   # Lothal today: a low mound of brick ruins on flat dry land at dusk, no sea in sight
    img = sky((196, 120, 64), (110, 54, 26), stars=0); img = add_glow(img, 820, 760, 240, (120, 70, 26)); d = ImageDraw.Draw(img)
    G = 1120
    d.rectangle((0, G, W, H), fill=(70, 40, 22))
    d.polygon([(80, G), (260, G - 120), (820, G - 140), (1000, G)], fill=(96, 56, 30))
    for x in range(220, 860, 90):
        h2 = random.randint(30, 80); bricks(d, x, G - 130 - h2, x + 60, G - 120, (120, 66, 34), (80, 44, 24), 20, 10)
    for x in (120, 960): tree(d, x, G + 4, 260, (30, 16, 8))
    for x in range(0, W, 7): d.point((x, G), fill=(210, 150, 90))
    return img
def scene_dockbasin():   # the brick-lined dock basin seen from above at an angle, water at the bottom, warm light
    img = sky((214, 150, 84), (150, 90, 44), stars=0); d = ImageDraw.Draw(img)
    d.rectangle((0, 520, W, H), fill=(120, 76, 40))
    top, bot = 560, 1260
    d.polygon([(330, top), (750, top), (1040, bot), (40, bot)], fill=(80, 46, 24))
    for k in range(18):   # brick courses on the sloping walls
        yy = top + (bot - top) * k / 18; t = k / 18
        xl, xr = 330 - 290 * t, 750 + 290 * t
        d.line((xl, yy, xr, yy), fill=(140, 82, 42), width=3)
        for xx in range(int(xl), int(xr), 46): d.line((xx + (k % 2) * 23, yy, xx + (k % 2) * 23, yy + 30), fill=(140, 82, 42), width=2)
    d.polygon([(390, 760), (690, 760), (860, 1200), (220, 1200)], fill=(46, 70, 78))   # water
    for yy in range(790, 1200, 40): d.line((300, yy, 780, yy), fill=(70, 100, 108), width=2)
    d.rectangle((520, top - 6, 560, top + 30), fill=(60, 34, 18))   # inlet gap
    return img
def scene_riverboats():   # long ago: boats on a wide river coming up to the brick dock of a town, dusk
    img = sky((200, 110, 60), (90, 44, 24), stars=0); img = add_glow(img, 300, 700, 260, (120, 70, 30)); d = ImageDraw.Draw(img)
    S = (24, 12, 6); G = 980
    d.rectangle((0, G, W, H), fill=(70, 70, 76))
    for yy in range(G + 20, 1300, 30): d.line([(x, yy + 6 * math.sin(x / 60 + yy)) for x in range(0, W + 20, 20)], fill=(96, 92, 96), width=2)
    bricks(d, 620, G - 120, W, G + 30, (96, 52, 26), (60, 32, 16), 40, 16)   # dock wall and town
    for x, h2 in ((660, 90), (760, 140), (880, 110), (990, 160)): d.rectangle((x, G - 120 - h2, x + 80, G - 120), fill=S)
    boat(d, 260, 1140, 1.1, S); boat(d, 520, 1060, 0.7, S); person(d, 250, 1110, 0.45, 1, 0, S)
    return img
def scene_beads():   # close-up: carnelian beads on a cloth and a round button seal with a carved motif
    img = Image.fromarray(np.full((H, W, 3), (60, 34, 20), np.uint8)); img = add_glow(img, 540, 820, 460, (110, 66, 30)); d = ImageDraw.Draw(img)
    for i in range(26):   # a strand of beads in an arc
        a = math.pi * (0.1 + 0.8 * i / 25); x, y = 540 + 380 * math.cos(a), 520 + 260 * math.sin(a)
        d.ellipse((x - 26, y - 18, x + 26, y + 18), fill=(178 + (i % 3) * 14, 70, 30), outline=(90, 30, 12), width=3)
    d.ellipse((330, 860, 750, 1280), fill=(150, 120, 90), outline=(90, 70, 50), width=10)   # round seal
    d.ellipse((370, 900, 710, 1240), outline=(110, 86, 62), width=4)
    for k in range(4): d.arc((430 + k * 20, 960 + k * 20, 650 - k * 20, 1180 - k * 20), 200, 340, fill=(90, 68, 46), width=6)
    d.line((540, 960, 540, 1180), fill=(90, 68, 46), width=6); d.line((440, 1070, 640, 1070), fill=(90, 68, 46), width=6)
    return img
def scene_microfossil():   # the lab: a microscope view of sediment with tiny sea shells and white salt crystals
    y, x = np.mgrid[0:H, 0:W]; cx, cy = W / 2, 820
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2); base = np.zeros((H, W, 3), np.float32)
    inside = r < 470
    base[inside] = (150, 120, 84); base[~inside] = (8, 8, 10)
    img = Image.fromarray(base.astype(np.uint8)); d = ImageDraw.Draw(img)
    for _ in range(140):
        px, py = cx + random.uniform(-440, 440), cy + random.uniform(-440, 440)
        if (px - cx) ** 2 + (py - cy) ** 2 < 430 ** 2: d.ellipse((px - 6, py - 6, px + 6, py + 6), fill=(120, 94, 64))
    for k in range(9):   # spiral foraminifera-like shells
        px, py = cx + random.uniform(-330, 330), cy + random.uniform(-330, 330)
        for j in range(5): rr = 50 - j * 9; d.ellipse((px - rr, py - rr * 0.8, px + rr, py + rr * 0.8), outline=(235, 220, 190), width=4)
    for k in range(12):   # salt crystals
        px, py, s2 = cx + random.uniform(-360, 360), cy + random.uniform(-360, 360), random.randint(14, 30)
        d.polygon([(px, py - s2), (px + s2, py), (px, py + s2), (px - s2, py)], fill=(245, 245, 240))
    d.ellipse((cx - 470, cy - 470, cx + 470, cy + 470), outline=(30, 30, 34), width=24)
    return img
# ---- Series 4: पुराना आईना (the old mirror) ----
def mirror_frame(d, cx, cy, rx, ry, glass, col=(96, 70, 34), bindi=True, crack=True):   # carved oval mirror
    d.ellipse((cx - rx - 46, cy - ry - 46, cx + rx + 46, cy + ry + 46), fill=col)
    for k in range(28):                                                                       # carved knobs on the frame
        a = k / 28 * 2 * math.pi; bx, by = cx + (rx + 23) * math.cos(a), cy + (ry + 23) * math.sin(a)
        d.ellipse((bx - 13, by - 13, bx + 13, by + 13), fill=tuple(int(c * 0.62) for c in col))
    d.polygon([(cx - 70, cy - ry - 40), (cx, cy - ry - 120), (cx + 70, cy - ry - 40)], fill=col)   # crest on top
    d.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=glass)
    if crack:   # crack in the lower-left of the glass
        p = [(cx - rx * 0.62, cy + ry * 0.62)]
        for dx, dy in ((40, -30), (30, -55), (50, -20), (25, -60)): p.append((p[-1][0] + dx, p[-1][1] + dy))
        d.line(p, fill=(150, 150, 150), width=3); d.line((p[1], (p[1][0] - 35, p[1][1] - 50)), fill=(130, 130, 130), width=2)
    if bindi:   # an old red bindi stuck near the top-right of the glass
        d.ellipse((cx + rx * 0.45 - 11, cy - ry * 0.62 - 11, cx + rx * 0.45 + 11, cy - ry * 0.62 + 11), fill=(170, 18, 22))
def scene_kabadi(with_mirror=True):   # old-city kabadi shop at dusk: junk piles, hanging bulb, the carved mirror leaning, Neha and the kabadiwala
    img = sky((60, 36, 52), (150, 80, 40), stars=0); d = ImageDraw.Draw(img)
    S2 = (8, 6, 6)
    for x0, h0 in ((0, 520), (160, 640), (330, 480), (760, 600), (930, 700)):                 # old city skyline
        d.rectangle((x0, 1000 - h0, x0 + 170, 1000), fill=(22, 14, 16)); d.rectangle((x0 + 40, 1000 - h0 - 40, x0 + 70, 1000 - h0), fill=(22, 14, 16))
    d.rectangle((0, 760, W, H), fill=(14, 10, 10))                                             # shop front
    d.rectangle((40, 800, W - 40, 1300), fill=(74, 50, 34))                                    # warm lit shop interior behind the people
    d.polygon([(0, 700), (W, 700), (W - 30, 790), (30, 790)], fill=(40, 22, 16))               # awning
    d.line((540, 790, 540, 880), fill=S2, width=4)                                             # bulb wire
    for cx0, cy0, r0 in ((150, 1080, 70), (230, 1150, 55), (900, 1060, 80), (980, 1160, 50)):  # old cycle wheels
        d.ellipse((cx0 - r0, cy0 - r0, cx0 + r0, cy0 + r0), outline=(30, 24, 22), width=7)
    for bx0, by0, bw0, bh0 in ((60, 1180, 200, 120), (820, 1170, 220, 130), (300, 1200, 120, 100), (700, 1220, 110, 80)):
        d.rectangle((bx0, by0, bx0 + bw0, by0 + bh0), fill=(24, 18, 16))                       # boxes, radios, junk
    d.rectangle((0, 1300, W, H), fill=(6, 5, 5))
    if with_mirror:   # Part 2 ("ι"): the mirror is at Neha's home now, the shop corner is empty
        mirror_frame(d, 560, 1010, 120, 200, (120, 96, 92))                                    # the mirror, catching dusk light
        d.polygon([(470, 880), (520, 880), (640, 1170), (590, 1170)], fill=(150, 125, 115))    # a streak of reflected light
    woman(d, 270, 1330, 0.95, S2)                                                              # Neha
    person(d, 850, 1330, 0.95, -1, 0, S2)                                                      # the kabadiwala
    return img
def bedroom_bg(lit=True):
    y = np.linspace(0, 1, H)[:, None]
    top, bot = ((52, 38, 28), (16, 12, 10)) if lit else ((9, 9, 13), (3, 3, 5))
    g = (np.array(top) * (1 - y)[..., None] + np.array(bot) * y[..., None]).repeat(W, 1)
    img = Image.fromarray(g.astype(np.uint8)); d = ImageDraw.Draw(img)
    d.rectangle((0, 1290, W, H), fill=(10, 8, 7) if lit else (2, 2, 3))
    return img, d
def lit_room_in_glass(d, cx, cy, rx, ry):   # inside the glass: the same room with its bulb on, a bed, a door; nobody there
    d.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=(132, 104, 66))
    d.rectangle((cx + rx * 0.2, cy - ry * 0.35, cx + rx * 0.7, cy + ry * 0.6), fill=(82, 60, 38))     # door
    d.rectangle((cx - rx * 0.85, cy + ry * 0.35, cx - rx * 0.05, cy + ry * 0.55), fill=(58, 42, 28))  # bed
    d.rectangle((cx - rx * 0.85, cy + ry * 0.25, cx - rx * 0.6, cy + ry * 0.38), fill=(150, 130, 100))  # pillow
    d.line((cx - rx * 0.2, cy - ry, cx - rx * 0.2, cy - ry * 0.62), fill=(40, 30, 20), width=4)
    d.ellipse((cx - rx * 0.2 - 18, cy - ry * 0.62, cx - rx * 0.2 + 18, cy - ry * 0.62 + 36), fill=(255, 225, 160))   # bulb
def scene_mirror_room():   # lit bedroom: Neha (from behind) combing her hair before the carved mirror; her reflection drawn per frame
    img, d = bedroom_bg(True)
    mirror_frame(d, 600, 760, 250, 400, (62, 50, 42))
    d.rectangle((560, 1210, 640, 1300), fill=(6, 5, 4))                                        # mirror stand
    return img
def scene_dark_mirror():   # 2 AM, dark room: the mirror shows the room lit, but no reflection of Neha standing in front of it
    img, d = bedroom_bg(False)
    mirror_frame(d, 600, 760, 250, 400, (0, 0, 0), col=(40, 30, 18))
    lit_room_in_glass(d, 600, 760, 250, 400)
    d.rectangle((560, 1210, 640, 1300), fill=(2, 2, 2))
    woman(d, 400, 1330, 1.15, (2, 2, 3))                                                       # Neha, dark against the glowing glass
    return img
def scene_glass_woman():   # close-up: a pale woman inside the glass with a red bindi, one palm on the pane; the glass bindi is gone
    img, d = bedroom_bg(False)
    cx, cy, rx, ry = 540, 760, 380, 520
    mirror_frame(d, cx, cy, rx, ry, (58, 64, 78), col=(48, 36, 20), bindi=False)
    d.ellipse((cx - 150, cy - 330, cx + 150, cy + 60), fill=(14, 12, 14))                      # long open hair
    d.polygon([(cx - 150, cy - 60), (cx + 150, cy - 60), (cx + 300, cy + ry - 20), (cx - 300, cy + ry - 20)], fill=(14, 12, 14))  # shoulders
    d.polygon([(cx - 60, cy + 40), (cx + 60, cy + 40), (cx + 290, cy + ry - 20), (cx + 120, cy + ry - 20)], fill=(110, 14, 20))  # red pallu
    d.ellipse((cx - 95, cy - 280, cx + 95, cy - 20), fill=(150, 148, 150))                     # pale face
    for ex in (-42, 42): d.ellipse((cx + ex - 18, cy - 175, cx + ex + 18, cy - 155), fill=(10, 10, 12))   # dark eyes
    d.ellipse((cx - 11, cy - 228, cx + 11, cy - 206), fill=(180, 16, 22))                      # the red bindi, now on her forehead
    d.line((cx - 30, cy - 85, cx + 30, cy - 88), fill=(60, 40, 44), width=5)                   # thin mouth
    hx, hy = cx + 220, cy + 120                                                                # palm pressed on the glass
    d.rounded_rectangle((hx - 55, hy - 40, hx + 55, hy + 80), radius=20, fill=(185, 182, 184))
    for k, ln in enumerate((95, 120, 125, 110)): d.rounded_rectangle((hx - 52 + k * 28, hy - 40 - ln, hx - 30 + k * 28, hy - 20), radius=10, fill=(185, 182, 184))
    return img
# ---- Series 4 Part 2 ----
def scene_bindi_morning():   # pale morning: close-up of the mirror, Neha's own face in it with the red bindi on her forehead, fingers rubbing it; longer crack
    y = np.linspace(0, 1, H)[:, None]
    g = (np.array((96, 100, 112)) * (1 - y)[..., None] + np.array((22, 22, 26)) * y[..., None]).repeat(W, 1)
    img = Image.fromarray(g.astype(np.uint8)); d = ImageDraw.Draw(img)
    cx, cy, rx, ry = 540, 720, 360, 500
    mirror_frame(d, cx, cy, rx, ry, (150, 156, 166), col=(70, 54, 36), bindi=False)
    d.ellipse((cx - 150, cy - 330, cx + 150, cy + 60), fill=(20, 16, 16))                      # hair
    d.polygon([(cx - 150, cy - 60), (cx + 150, cy - 60), (cx + 300, cy + ry - 20), (cx - 300, cy + ry - 20)], fill=(20, 16, 16))
    d.polygon([(cx - 80, cy + 40), (cx + 80, cy + 40), (cx + 120, cy + ry - 20), (cx - 120, cy + ry - 20)], fill=(150, 104, 60))  # neck / blouse
    d.ellipse((cx - 95, cy - 280, cx + 95, cy - 20), fill=(176, 134, 108))                     # Neha's face, warm skin
    for ex in (-42, 42):
        d.ellipse((cx + ex - 22, cy - 180, cx + ex + 22, cy - 150), fill=(235, 232, 225)); d.ellipse((cx + ex - 9, cy - 174, cx + ex + 9, cy - 156), fill=(20, 14, 12))   # wide eyes
    d.ellipse((cx - 11, cy - 228, cx + 11, cy - 206), fill=(180, 16, 22))                      # the bindi, now on HER forehead
    d.ellipse((cx - 22, cy - 98, cx + 22, cy - 70), fill=(80, 40, 40))                         # open mouth
    hx, hy = cx + 70, cy - 245                                                                 # her fingers rubbing beside the bindi
    for k2 in range(3): d.rounded_rectangle((hx + k2 * 24, hy - 10, hx + 18 + k2 * 24, hy + 70), radius=9, fill=(166, 124, 98))
    p = [(cx - rx * 0.62, cy + ry * 0.62)]                                                     # the crack has grown overnight
    for dx, dy in ((40, -30), (30, -55), (50, -20), (25, -60), (45, -70), (30, -80), (55, -40)): p.append((p[-1][0] + dx, p[-1][1] + dy))
    d.line(p, fill=(70, 70, 74), width=5); d.line((p[4], (p[4][0] - 50, p[4][1] - 40)), fill=(80, 80, 84), width=3)
    d.ellipse((cx + rx * 0.45 - 13, cy - ry * 0.62 - 13, cx + rx * 0.45 + 13, cy - ry * 0.62 + 13), outline=(120, 110, 110), width=2)   # empty mark where the bindi was
    return img
def scene_haveli():   # forty years ago: an old haveli in Chowk at night, one upper window lit, a bride before an oval mirror inside
    img = sky((10, 12, 26), (4, 4, 8), stars=120); d = ImageDraw.Draw(img); S2 = (6, 5, 6)
    d.rectangle((120, 520, 960, 1300), fill=S2)
    for cx0 in (220, 540, 860):                                                                # chhatris on the roof
        d.rectangle((cx0 - 60, 470, cx0 + 60, 520), fill=S2); d.pieslice((cx0 - 70, 380, cx0 + 70, 540), 180, 360, fill=S2)
    for row, wy in enumerate((640, 1000)):
        for wx in (240, 420, 660, 840):
            lit = row == 0 and wx == 660
            d.rectangle((wx - 55, wy, wx + 55, wy + 170), fill=(200, 140, 70) if lit else (14, 12, 14)); d.pieslice((wx - 55, wy - 55, wx + 55, wy + 55), 180, 360, fill=(200, 140, 70) if lit else (14, 12, 14))
    d.ellipse((680, 650, 712, 730), fill=(235, 220, 190))                                      # the small mirror inside the lit window
    woman(d, 640, 810, 0.42, S2)                                                               # the bride, Sarla
    d.rectangle((470, 1120, 610, 1300), fill=(30, 18, 12))                                     # big wooden door
    d.rectangle((0, 1300, W, H), fill=(3, 3, 4))
    return img
def scene_covered():   # night: the mirror covered with a thick sheet, a wall clock at one minute to two, Neha sitting on the bed watching
    img, d = bedroom_bg(False)
    mirror_frame(d, 600, 760, 250, 400, (10, 10, 12), col=(40, 30, 18), crack=False, bindi=False)
    d.polygon([(320, 380), (880, 380), (930, 1215), (860, 1190), (780, 1225), (690, 1195), (600, 1230), (510, 1195), (420, 1225), (330, 1190), (270, 1215)], fill=(72, 72, 80))
    for fx in (420, 520, 690, 790): d.line((fx, 420, fx + (fx - 600) * 0.08, 1200), fill=(52, 52, 60), width=6)   # folds of the sheet
    d.rectangle((560, 1210, 640, 1300), fill=(2, 2, 2))
    cx0, cy0, r0 = 170, 330, 85                                                                # wall clock: 1:59
    d.ellipse((cx0 - r0, cy0 - r0, cx0 + r0, cy0 + r0), fill=(150, 146, 136), outline=(30, 26, 22), width=8)
    for q in range(12): a = q / 12 * 2 * math.pi; d.line((cx0 + 66 * math.sin(a), cy0 - 66 * math.cos(a), cx0 + 76 * math.sin(a), cy0 - 76 * math.cos(a)), fill=(30, 26, 22), width=4)
    a = 59 / 60 * 2 * math.pi; d.line((cx0, cy0, cx0 + 68 * math.sin(a), cy0 - 68 * math.cos(a)), fill=(20, 16, 14), width=5)
    a = (1 + 59 / 60) / 12 * 2 * math.pi; d.line((cx0, cy0, cx0 + 44 * math.sin(a), cy0 - 44 * math.cos(a)), fill=(20, 16, 14), width=8)
    d.rectangle((60, 1150, 300, 1250), fill=(14, 12, 14))                                      # bed edge
    woman(d, 170, 1250, 0.7, (1, 1, 2))                                                        # Neha, sitting up, watching
    return img
def scene_empty_glass():   # the sheet lies on the floor; the glass is empty, cold and grey; Neha from behind (the hand is drawn per frame)
    img, d = bedroom_bg(False)
    mirror_frame(d, 600, 740, 260, 410, (46, 52, 66), col=(40, 30, 18), bindi=False)
    d.polygon([(380, 1250), (470, 1205), (600, 1225), (760, 1200), (850, 1260), (820, 1300), (400, 1300)], fill=(62, 62, 70))   # fallen sheet
    d.rectangle((560, 1150, 640, 1215), fill=(2, 2, 2))
    woman(d, 420, 1360, 1.3, (1, 1, 2))                                                        # Neha, dark against the empty glass
    return img
# ---- Series 4 Part 3 ----
def scene_shatter():   # 2 AM: the mirror bursts outward from the old crack, shards flying, a cold flash; the double stands dark in front
    img, d = bedroom_bg(False)
    cx, cy, rx, ry = 600, 760, 250, 400
    mirror_frame(d, cx, cy, rx, ry, (30, 34, 46), col=(40, 30, 18), bindi=False, crack=False)
    ox, oy = cx - rx * 0.62 + 40, cy + ry * 0.62 - 30                                         # break point = the old crack, lower left
    rng = random.Random(7)
    for k2 in range(22):                                                                       # crack lines spreading over the glass
        a = rng.uniform(0, 2 * math.pi); L = rng.uniform(150, 520)
        d.line((ox, oy, ox + L * math.cos(a) * 0.8, oy + L * math.sin(a)), fill=(170, 180, 200), width=rng.choice((2, 3, 4)))
    for k2 in range(30):                                                                       # shards flying out of the frame
        sx, sy = rng.uniform(150, 1000), rng.uniform(300, 1250); s = rng.uniform(14, 46); a = rng.uniform(0, 6.3)
        d.polygon([(sx, sy), (sx + s * math.cos(a), sy + s * math.sin(a)), (sx + s * 0.6 * math.cos(a + 2), sy + s * 0.9 * math.sin(a + 2))], fill=(150, 165, 190))
    d.rectangle((560, 1210, 640, 1300), fill=(2, 2, 2))
    woman(d, 300, 1380, 1.2, (1, 1, 2))                                                        # the double, standing outside
    return img
def scene_amit_morning():   # pale morning: the empty broken frame on the wall, husband Amit hugging Neha, shards on the floor
    y = np.linspace(0, 1, H)[:, None]
    g = (np.array((108, 112, 122)) * (1 - y)[..., None] + np.array((30, 30, 34)) * y[..., None]).repeat(W, 1)
    img = Image.fromarray(g.astype(np.uint8)); d = ImageDraw.Draw(img)
    d.rectangle((760, 220, 1000, 620), fill=(170, 176, 160))                                   # window with morning light
    d.line((880, 220, 880, 620), fill=(60, 56, 50), width=8); d.line((760, 420, 1000, 420), fill=(60, 56, 50), width=8)
    mirror_frame(d, 330, 700, 170, 270, (22, 20, 22), col=(70, 54, 36), bindi=False, crack=False)   # the frame, glass gone
    d.rectangle((0, 1290, W, H), fill=(26, 24, 26))
    rng = random.Random(3)
    for k2 in range(24):
        sx, sy = rng.uniform(120, 560), rng.uniform(1520, 1640); s = rng.uniform(10, 30)
        d.polygon([(sx, sy), (sx + s, sy + 4), (sx + s * 0.4, sy - s * 0.5)], fill=(175, 182, 196))
    person(d, 640, 1330, 1.0, -1, 0, (12, 10, 10))                                             # Amit
    woman(d, 760, 1330, 0.95, (18, 12, 12))                                                    # Neha, standing close to him
    return img
def scene_shard():   # close-up: one big shard on the floor; tiny Neha inside it with her palm on the glass
    img = Image.fromarray(np.full((H, W, 3), (8, 8, 10), np.uint8)); d = ImageDraw.Draw(img)
    pts = [(240, 560), (860, 470), (930, 1240), (180, 1340)]
    d.polygon(pts, fill=(52, 58, 72)); d.line(pts + [pts[0]], fill=(150, 160, 180), width=5)
    cx, cy = 560, 880
    d.ellipse((cx - 110, cy - 230, cx + 110, cy + 10), fill=(20, 16, 18))                      # hair
    d.polygon([(cx - 110, cy - 30), (cx + 110, cy - 30), (cx + 220, cy + 330), (cx - 220, cy + 330)], fill=(20, 16, 18))
    d.ellipse((cx - 70, cy - 190, cx + 70, cy - 10), fill=(176, 134, 108))                     # the real Neha's face
    for ex in (-30, 30): d.ellipse((cx + ex - 16, cy - 125, cx + ex + 16, cy - 103), fill=(235, 232, 225)); d.ellipse((cx + ex - 7, cy - 121, cx + ex + 7, cy - 107), fill=(20, 14, 12))
    d.ellipse((cx - 16, cy - 62, cx + 16, cy - 40), fill=(80, 40, 40))                         # mouth open, calling out
    hx, hy = cx + 170, cy + 40                                                                 # her palm against the shard
    d.rounded_rectangle((hx - 45, hy - 30, hx + 45, hy + 60), radius=16, fill=(176, 134, 108))
    for k2, ln in enumerate((75, 95, 100, 85)): d.rounded_rectangle((hx - 42 + k2 * 23, hy - 30 - ln, hx - 24 + k2 * 23, hy - 14), radius=8, fill=(176, 134, 108))
    return img

# ---------- Nachiketa (Bharat reel 09) ----------
def animal(d, x, base, s, col, kind="cow", face=1):   # simple side-view silhouette: cow (thin, old), horse or elephant
    if kind == "elephant":
        d.ellipse((x - 120 * s, base - 230 * s, x + 120 * s, base - 70 * s), fill=col)
        for lx in (-90, -40, 40, 90): d.rectangle((x + lx * s - 18 * s, base - 110 * s, x + lx * s + 18 * s, base), fill=col)
        hx = x + face * 125 * s
        d.ellipse((hx - 55 * s, base - 250 * s, hx + 55 * s, base - 140 * s), fill=col)
        d.line((hx + face * 40 * s, base - 170 * s, hx + face * 60 * s, base - 30 * s), fill=col, width=int(26 * s) + 1)
        return
    body_h = 70 if kind == "cow" else 80
    d.ellipse((x - 90 * s, base - 170 * s, x + 90 * s, base - (170 - body_h) * s), fill=col)
    for lx in (-65, -45, 50, 70): d.line((x + lx * s, base - 120 * s, x + lx * s, base), fill=col, width=int(12 * s) + 1)
    nx, ny = x + face * 85 * s, base - 150 * s
    if kind == "horse":
        d.polygon([(nx - face * 20 * s, ny + 20 * s), (nx + face * 30 * s, ny - 90 * s), (nx + face * 75 * s, ny - 70 * s), (nx + face * 25 * s, ny + 25 * s)], fill=col)
        d.line((x - face * 90 * s, base - 150 * s, x - face * 120 * s, base - 60 * s), fill=col, width=int(14 * s) + 1)   # tail
    else:
        d.polygon([(nx - face * 10 * s, ny), (nx + face * 55 * s, ny + 40 * s), (nx + face * 40 * s, ny + 60 * s), (nx - face * 10 * s, ny + 30 * s)], fill=col)   # lowered head
        d.line((nx + face * 30 * s, ny + 10 * s, nx + face * 45 * s, ny - 15 * s), fill=col, width=int(6 * s) + 1)   # horn
        d.line((x - face * 90 * s, base - 150 * s, x - face * 100 * s, base - 70 * s), fill=col, width=int(5 * s) + 1)
def scene_vaja():   # the sacrifice: rishi at the fire, thin old cows led away, the small boy watching
    img = sky((120, 52, 24), (24, 10, 8), stars=0)
    img = add_glow(img, 470, 1150, 240, (130, 60, 15)); d = ImageDraw.Draw(img)
    G = 1290; S = (8, 4, 3)
    d.rectangle((0, G, W, H), fill=S)
    tree(d, 80, G, 820, S); hut(d, 960, G + 10, 220, S)
    d.polygon([(400, G), (430, G - 45), (510, G - 45), (540, G)], fill=(30, 14, 6))   # havan kund + fire
    d.polygon([(425, G - 45), (450, G - 125), (470, G - 90), (490, G - 150), (515, G - 45)], fill=(255, 150, 50))
    d.polygon([(445, G - 45), (468, G - 100), (492, G - 45)], fill=(255, 220, 120))
    kneeling(d, 640, G, 1.2, S, bow=0.1)                                       # Vajashravas
    for i, cx in enumerate((790, 930)): animal(d, cx, G, 0.8 - i * 0.08, S, "cow", 1)
    person(d, 250, G, 0.7, 1, 0, S)                                             # Nachiketa, small
    return img
def scene_yamadvar():   # Yama's door: a huge dark gate with red light inside, the boy sitting alone outside under the stars
    img = sky((14, 8, 18), (3, 2, 4), stars=140)
    img = add_glow(img, 540, 900, 260, (90, 20, 14)); d = ImageDraw.Draw(img)
    G = 1320; S = (3, 2, 3)
    d.rectangle((0, G, W, H), fill=S)
    d.rectangle((250, 520, 830, G), fill=(16, 8, 10))                           # gate wall
    d.polygon([(220, 520), (540, 330), (860, 520)], fill=(16, 8, 10))
    d.rounded_rectangle((400, 760, 680, G), radius=140, fill=(70, 14, 10))       # closed red doorway
    d.line((540, 790, 540, G), fill=(30, 6, 6), width=8)
    for k in range(3): d.ellipse((150 + k * 70, 300, 186 + k * 70, 336), fill=(200, 190, 170) if k == 2 else (60, 56, 60))   # three nights
    kneeling(d, 540, G + 30, 0.75, S, bow=0.0)
    return img
def scene_yamaoffer():   # Yama as a tall dark radiance; offered riches around - horses, an elephant, gold - and the boy standing firm
    img = sky((22, 10, 20), (5, 3, 5), stars=60)
    img = add_glow(img, 720, 900, 300, (110, 40, 22)); d = ImageDraw.Draw(img)
    G = 1300; S = (5, 3, 4)
    d.rectangle((0, G, W, H), fill=S)
    d.ellipse((560, 520, 880, 1300), fill=(40, 12, 12))                          # Yama: a dark figure of light, no face
    d.ellipse((660, 430, 780, 550), fill=(40, 12, 12))
    for gx in (520, 600, 880): d.polygon([(gx - 40, G), (gx, G - 50), (gx + 40, G)], fill=(200, 150, 40))   # heaps of gold
    animal(d, 220, G - 330, 0.55, (30, 14, 14), "elephant", 1)
    animal(d, 960, G - 300, 0.55, (30, 14, 14), "horse", -1)
    person(d, 300, G, 0.75, 1, 0, S)                                              # Nachiketa
    return img
def golconda_hill(d, S, G, peak=520):   # granite hill with stepped walls climbing to a pavilion on top
    d.polygon([(-40, G), (120, G - 260), (300, G - 420), (460, peak + 120), (560, peak), (660, peak + 110), (820, G - 380), (1000, G - 220), (W + 40, G)], fill=S)
    for k, (x0, x1, y) in enumerate(((60, 1020, G - 150), (200, 900, G - 330), (360, 760, peak + 230))):   # three rings of walls
        d.rectangle((x0, y - 30, x1, y), fill=S)
        for xx in range(x0, x1, 34): d.rectangle((xx, y - 48, xx + 18, y - 30), fill=S)   # battlements
    d.rectangle((500, peak - 110, 620, peak), fill=S)   # Bala Hissar pavilion on the summit
    d.polygon([(486, peak - 110), (560, peak - 170), (634, peak - 110)], fill=S)
    for xx in (518, 560, 602): d.rounded_rectangle((xx - 12, peak - 90, xx + 12, peak - 20), radius=12, fill=(150, 80, 30))   # lit arches
def scene_golconda():   # Golconda fort on its granite hill at dusk
    img = sky((190, 104, 52), (60, 26, 14), stars=0); img = add_glow(img, 820, 640, 260, (140, 80, 30)); d = ImageDraw.Draw(img)
    S = (20, 10, 6); G = 1330
    golconda_hill(d, S, G); d.rectangle((0, G, W, H), fill=S)
    for x in (70, 1010): tree(d, x, G + 4, 300, S)
    return img
def gate_arch(d, S, light):   # Fateh Darwaza: a tall gateway with a domed portico, iron spikes on the doors
    d.rectangle((180, 430, 900, 1330), fill=S)
    for xx in range(180, 900, 48): d.rectangle((xx, 400, xx + 26, 430), fill=S)
    d.pieslice((330, 520, 750, 900), 180, 360, fill=(40, 22, 12))   # dome seen from below the portico
    for k in range(1, 5): d.arc((330 + k * 40, 520 + k * 40, 750 - k * 40, 900 - k * 40), 180, 360, fill=(70, 40, 20), width=4)
    d.rounded_rectangle((350, 760, 730, 1330), radius=190, fill=light)   # open archway with light beyond
    for xx in range(395, 700, 60):
        for yy in (900, 1020, 1140): d.polygon([(xx, yy), (xx + 14, yy - 30), (xx + 28, yy)], fill=S)   # door spikes
def scene_fatehgate():   # under the Fateh Darwaza: the domed portico, a visitor clapping (rings drawn per frame)
    img = sky((150, 80, 40), (40, 18, 10), stars=0); d = ImageDraw.Draw(img)
    S = (18, 9, 5); G = 1330
    gate_arch(d, S, (180, 110, 54)); d.rectangle((0, G, W, H), fill=S)
    person(d, 540, G, 0.95, 1, 0, S, arm_up=True)
    return img
def scene_balahissar():   # the summit pavilion at Bala Hissar, a guard listening, the fort far below
    img = sky((70, 40, 60), (20, 10, 14), stars=60); img = add_glow(img, 820, 380, 160, (90, 60, 40)); d = ImageDraw.Draw(img)
    S = (10, 6, 6); G = 1200
    d.polygon([(0, G), (0, 1050), (300, 1000), (W, 1080), (W, G)], fill=S)   # summit rock
    d.rectangle((0, G, W, H), fill=S)
    d.rectangle((180, 620, 900, 1010), fill=S); d.polygon([(150, 620), (540, 470), (930, 620)], fill=S)
    for xx in (300, 540, 780): d.rounded_rectangle((xx - 70, 700, xx + 70, 1010), radius=70, fill=(120, 64, 30))
    person(d, 540, 1010, 0.75, -1, 0, S, arm_up=True)   # guard with a hand at his ear
    return img
def scene_diamonds():   # close-up: rough and cut diamonds on dark cloth, a lamp glow
    img = Image.fromarray(np.full((H, W, 3), (20, 14, 24), np.uint8)); img = add_glow(img, 540, 820, 480, (70, 50, 80)); d = ImageDraw.Draw(img)
    for i in range(7):
        x, y, s = 200 + (i % 4) * 230 + (i // 4) * 110, 640 + (i // 4) * 300, random.randint(60, 100)
        pts = [(x, y - s), (x + s * 0.8, y - s * 0.35), (x + s * 0.55, y + s * 0.7), (x - s * 0.55, y + s * 0.7), (x - s * 0.8, y - s * 0.35)]
        d.polygon(pts, fill=(205, 215, 235), outline=(255, 255, 255))
        for p in pts: d.line((x, y, p[0], p[1]), fill=(150, 165, 200), width=3)
        d.polygon([(x - s * 0.25, y - s * 0.55), (x + s * 0.2, y - s * 0.6), (x, y - s * 0.2)], fill=(255, 255, 255))
    return img
def scene_siege():   # night: Mughal tents and torches around the dark fort, a gate faintly open
    img = sky((16, 14, 30), (4, 3, 8), stars=150); img = moon(img, 860, 300, 60); d = ImageDraw.Draw(img)
    S = (4, 3, 5); G = 1330
    golconda_hill(d, S, G - 100, peak=640); d.rectangle((0, G - 100, W, H), fill=S)
    d.rounded_rectangle((500, G - 250, 580, G - 130), radius=40, fill=(150, 90, 40))   # one gate glowing, open
    for x in range(40, W, 150):   # tents with torches along the bottom
        d.polygon([(x, G + 60), (x + 60, G - 30), (x + 120, G + 60)], fill=(12, 8, 8))
        d.ellipse((x + 52, G - 70, x + 68, G - 50), fill=(255, 150, 50))
    return img
# ---------- Series 5: the last coach of the night train ----------
def coach_side(d, x0, x1, top, bot, body, win, plate=None):   # one coach seen from the side, windows lit with colour win
    d.rectangle((x0, top, x1, bot), fill=body); d.rectangle((x0, top - 14, x1, top), fill=tuple(max(0, c - 6) for c in body))
    for xx in range(x0 + 40, x1 - 60, 78): d.rectangle((xx, top + 40, xx + 46, top + 92), fill=win)
    for wx in (x0 + 50, x0 + 130, x1 - 130, x1 - 50): d.ellipse((wx - 26, bot - 6, wx + 26, bot + 46), fill=(2, 2, 2))
    if plate:
        d.rectangle(((x0 + x1) // 2 - 70, bot - 52, (x0 + x1) // 2 + 70, bot - 12), fill=(150, 140, 110))
        try: d.text(((x0 + x1) // 2, bot - 32), plate, fill=(30, 20, 14), font=_font(34), anchor="mm")
        except Exception: pass
def scene_train():   # night: a train crossing open fields; twelve lit coaches and, at the end, one old dark-brown coach S-13
    img = moon(sky((6, 10, 24), (2, 3, 6)), 300, 360, 70); d = ImageDraw.Draw(img)
    G = 1200; S = (3, 3, 4)
    d.rectangle((0, G, W, H), fill=S); d.rectangle((0, G - 6, W, G + 4), fill=(30, 30, 34))        # rails
    for x in (120, 960): tree(d, x, G - 260, 260, S)
    coach_side(d, -200, 290, 960, 1140, (14, 22, 36), (190, 150, 70))
    coach_side(d, 310, 620, 960, 1140, (14, 22, 36), (190, 150, 70))
    d.rectangle((620, 1050, 650, 1070), fill=(2, 2, 2))                                            # coupling
    coach_side(d, 650, 1180, 975, 1140, (40, 22, 14), (70, 90, 60), "S-13")                       # the extra old coach
    d.polygon([(0, G + 4), (W, G + 4), (W, G + 40), (0, G + 40)], fill=(10, 10, 12))
    return img
def aisle(warm, door=True, label=True):   # inside a sleeper coach looking down the aisle to the end door
    base = np.array(warm, np.float32)
    img = Image.fromarray(np.full((H, W, 3), (base * 0.35).astype(np.uint8), np.uint8)); d = ImageDraw.Draw(img)
    vx, vy = 540, 820; c = lambda k: tuple(int(v * k) for v in base)
    d.polygon([(0, 1560), (W, 1560), (vx + 110, vy + 140), (vx - 110, vy + 140)], fill=c(0.22))   # floor
    d.polygon([(0, 120), (W, 120), (vx + 110, vy - 170), (vx - 110, vy - 170)], fill=c(0.18))     # roof
    for k2 in range(5):                                                                               # berths on both sides
        f = k2 / 5; yb = 1500 - (1500 - vy - 140) * f; yt = 260 + (vy - 170 - 260) * f
        xl = (vx - 110) * f; xr = W - (W - vx - 110) * f; dx = 150 * (1 - f) + 22
        for yy in (yb - (yb - yt) * 0.25, yb - (yb - yt) * 0.6):
            d.rectangle((xl, yy - 16 * (1 - f) - 6, xl + dx, yy), fill=c(0.5)); d.rectangle((xr - dx, yy - 16 * (1 - f) - 6, xr, yy), fill=c(0.5))
    for k2 in range(4):
        f = k2 / 4; y = 120 + (vy - 170 - 120) * f; hw = 260 * (1 - f) + 40
        d.rectangle((vx - hw, y + 8, vx + hw, y + 18 - 6 * f), fill=c(1.0))                         # roof lights
    d.rectangle((vx - 110, vy - 170, vx + 110, vy + 140), fill=c(0.28))                              # end wall
    if door:
        d.rectangle((vx - 60, vy - 140, vx + 60, vy + 140), fill=c(0.45)); d.rectangle((vx - 34, vy - 110, vx + 34, vy - 40), fill=(8, 10, 12))
        d.ellipse((vx + 36, vy, vx + 48, vy + 12), fill=c(0.9))
    else:
        for _ in range(60): d.point((random.randint(vx - 100, vx + 100), random.randint(vy - 160, vy + 130)), fill=c(0.38))
    if label:
        d.rectangle((vx - 70, vy - 220, vx + 70, vy - 180), fill=(150, 140, 110))
        try: d.text((vx, vy - 200), "S-13", fill=(30, 20, 14), font=_font(32), anchor="mm")
        except Exception: pass
    return img
def scene_coach_end():   # Vinod in his black coat walks to the end of the last coach; a door that should not be there: S-13
    img = aisle((90, 100, 110)); d = ImageDraw.Draw(img)
    person(d, 540, 1330, 0.95, 1, 0, (2, 2, 3)); return img
def scene_empty_coach():   # inside S-13: warm yellow lights on, every berth empty
    return aisle((210, 170, 90), door=False, label=False)
def scene_amma():   # window seat: an old woman in a white shawl, face in shadow; Vinod standing in his black coat
    img = aisle((200, 160, 85), door=False, label=False).filter(ImageFilter.GaussianBlur(6)); d = ImageDraw.Draw(img)
    d.rectangle((640, 520, 1000, 900), fill=(4, 6, 12)); d.rectangle((630, 510, 1010, 530), fill=(40, 34, 24))   # dark window
    for yy in (650, 780): d.line((640, yy, 1000, yy), fill=(26, 24, 20), width=6)
    d.rectangle((560, 1120, 1080, 1180), fill=(40, 30, 20)); d.rectangle((560, 900, 1080, 1120), fill=(56, 40, 24))  # berth
    sh, sd = (178, 176, 168), (132, 130, 124)                                                    # seated in profile, facing Vinod
    d.polygon([(690, 1010), (860, 1010), (860, 1070), (690, 1070)], fill=sd)                        # lap
    d.polygon([(690, 1030), (740, 1030), (735, 1290), (680, 1290)], fill=sd)                        # shins
    d.polygon([(660, 1280), (740, 1280), (740, 1300), (650, 1300)], fill=(30, 26, 22))              # feet
    d.polygon([(790, 760), (840, 745), (890, 780), (915, 900), (930, 1075), (800, 1075), (790, 930), (765, 860)], fill=sh)  # shawl over head + back
    d.polygon([(772, 800), (800, 792), (808, 870), (770, 880), (758, 845)], fill=(22, 18, 16))      # face in shadow
    d.polygon([(800, 900), (790, 1000), (760, 1020), (720, 1010)], fill=sh)                         # shawl edge over the arm
    d.ellipse((712, 990, 752, 1022), fill=(90, 74, 60)); d.ellipse((730, 996, 768, 1026), fill=(90, 74, 60))   # folded old hands
    person(d, 230, 1430, 1.15, 1, 0, (2, 2, 3)); return img
def ticket_img(lines):   # close-up: an old yellowed cardboard ticket in a lamp glow, slightly tilted
    img = Image.fromarray(np.full((H, W, 3), (14, 10, 6), np.uint8)); img = add_glow(img, 540, 840, 420, (70, 50, 24))
    t = Image.new("RGBA", (700, 380), (0, 0, 0, 0)); td = ImageDraw.Draw(t)
    td.rounded_rectangle((0, 0, 699, 379), radius=18, fill=(196, 166, 98, 255)); td.rounded_rectangle((14, 14, 685, 365), radius=12, outline=(120, 90, 50, 255), width=4)
    for _ in range(500): td.point((random.randrange(700), random.randrange(380)), fill=(160, 128, 70, 255))
    for i, (txt, sz) in enumerate(lines):
        try: td.text((350, 70 + i * 92), txt, fill=(46, 30, 16, 255), font=_font(sz), anchor="mm")
        except Exception: pass
    td.ellipse((590, 290, 640, 340), fill=(14, 10, 6, 255))                                          # punch hole
    t = t.rotate(-6, expand=True, resample=Image.BICUBIC)
    img.paste(t, ((W - t.width) // 2, 840 - t.height // 2), t); return img
def scene_old_ticket(): return ticket_img([("COACH  S-13", 52), ("15 DEC 1978", 74), ("ONE PASSENGER", 44), ("- - - - - -", 40)])
def scene_vinod_ticket():   # the same kind of ticket from Vinod's pocket, with his name and seat 13; his dark hand holds it
    img = ticket_img([("COACH  S-13", 52), ("15 DEC 1978", 74), ("VINOD", 60), ("SEAT 13", 50)]); d = ImageDraw.Draw(img)
    d.polygon([(60, 1450), (250, 1450), (330, 1080), (200, 1040)], fill=(4, 3, 3))                   # black coat sleeve
    d.rounded_rectangle((190, 930, 330, 1090), radius=40, fill=(46, 34, 26))                        # hand
    d.rounded_rectangle((280, 900, 370, 950), radius=22, fill=(52, 38, 30))                         # thumb pinning the ticket
    return img
def scene_no_door():   # Vinod turns back: where the door to coach 12 was, there is only a blank wall
    img = aisle((200, 160, 85), door=False, label=False); d = ImageDraw.Draw(img)
    person(d, 540, 1360, 1.0, -1, 0, (2, 2, 3), arm_up=True); return img
def berth13(warm=(200, 160, 85)):   # S-13 interior: one lower berth with seat number 13 above it (coat drawn on top)
    img = aisle(warm, door=False, label=False).filter(ImageFilter.GaussianBlur(7)); d = ImageDraw.Draw(img)
    d.rectangle((140, 980, 940, 1060), fill=(40, 30, 20)); d.rectangle((140, 860, 940, 990), fill=(62, 44, 26))   # berth seat + back
    d.rectangle((140, 600, 940, 860), fill=(52, 38, 24))                                                     # coach wall
    d.rounded_rectangle((470, 640, 610, 740), radius=10, fill=(150, 140, 110))                               # seat number plate
    try: d.text((540, 690), "13", fill=(30, 20, 14), font=_font(70), anchor="mm")
    except Exception: pass
    return img
def scene_seat13():   # seat 13: an old black coat folded neatly on the empty berth
    img = berth13(); d = ImageDraw.Draw(img)
    d.rounded_rectangle((380, 930, 700, 1000), radius=14, fill=(8, 8, 10)); d.rounded_rectangle((400, 905, 680, 945), radius=12, fill=(14, 14, 16))
    for bx in (460, 540, 620): d.ellipse((bx - 8, 915, bx + 8, 931), fill=(150, 120, 60))                    # brass buttons
    return img
def scene_badge():   # close-up: black coat cloth with a small brass name plate: MOHAN, T.T.E.
    img = Image.fromarray(np.full((H, W, 3), (10, 10, 12), np.uint8)); img = add_glow(img, 540, 820, 460, (60, 46, 26)); d = ImageDraw.Draw(img)
    for x in range(0, W, 9): d.line((x, 300, x + 40, 1400), fill=(16, 16, 19), width=2)                       # cloth weave
    d.line((300, 300, 520, 1400), fill=(4, 4, 5), width=10)                                                   # lapel edge
    d.rounded_rectangle((380, 700, 820, 880), radius=16, fill=(170, 136, 64)); d.rounded_rectangle((394, 714, 806, 866), radius=12, outline=(110, 84, 36), width=4)
    try:
        d.text((600, 760), "MOHAN", fill=(40, 26, 10), font=_font(78), anchor="mm"); d.text((600, 830), "T.T.E.", fill=(40, 26, 10), font=_font(44), anchor="mm")
    except Exception: pass
    for bx, by in ((470, 1060), (500, 1250)): d.ellipse((bx - 26, by - 26, bx + 26, by + 26), fill=(120, 96, 46))
    return img
def scene_watch():   # close-up: Vinod's wrist watch under the yellow light (the hands are drawn per frame, running backwards)
    img = Image.fromarray(np.full((H, W, 3), (16, 12, 8), np.uint8)); img = add_glow(img, 540, 800, 480, (80, 60, 28)); d = ImageDraw.Draw(img)
    d.polygon([(0, 640), (1080, 700), (1080, 960), (0, 1020)], fill=(5, 4, 4))                               # black coat sleeve / wrist
    d.rectangle((470, 420, 610, 1180), fill=(40, 30, 22))                                                     # strap
    d.ellipse((330, 590, 750, 1010), fill=(120, 100, 60)); d.ellipse((350, 610, 730, 990), fill=(226, 214, 186))
    for k in range(12):
        a = k * math.pi / 6; r1, r2 = 165, (140 if k % 3 else 125)
        d.line((540 + r1 * math.sin(a), 800 - r1 * math.cos(a), 540 + r2 * math.sin(a), 800 - r2 * math.cos(a)), fill=(40, 30, 20), width=8 if k % 3 == 0 else 4)
    return img
def scene_coat_up():   # lights dim: the berth of seat 13 (the empty coat rising is drawn per frame)
    return berth13((150, 118, 64))
def scene_fog_window():   # S-13 window fogged over; an empty black coat sleeve has written भागो in the mist
    img = Image.fromarray(np.full((H, W, 3), (26, 20, 12), np.uint8)); img = add_glow(img, 540, 300, 520, (70, 54, 26)); d = ImageDraw.Draw(img)
    d.rectangle((90, 380, 990, 1180), fill=(40, 34, 22)); d.rectangle((120, 410, 960, 1150), fill=(92, 96, 98))        # frame + fogged glass
    fog = Image.new("RGB", (840, 740), (100, 104, 106)); fd = ImageDraw.Draw(fog)
    for _ in range(900): x, y = random.randrange(840), random.randrange(740); fd.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(124, 128, 130))
    img.paste(fog.filter(ImageFilter.GaussianBlur(4)), (120, 410)); d = ImageDraw.Draw(img)
    try: d.text((540, 720), "भागो", fill=(6, 8, 12), font=_font(230, "Noto Sans Devanagari:bold"), anchor="mm")   # finger-wiped: the dark night shows through
    except Exception: pass
    for k2 in range(6): x = 330 + k2 * 80; d.line((x, 820, x + random.randint(-6, 6), 820 + random.randint(60, 160)), fill=(20, 22, 26), width=6)   # drips
    d.polygon([(1080, 1500), (1080, 1180), (860, 1000), (760, 1080), (930, 1300), (900, 1500)], fill=(5, 5, 6))   # empty sleeve, no hand
    d.ellipse((780, 1010, 860, 1080), fill=(2, 2, 3))
    return img
def scene_amma_void():   # lights dim red-brown: Amma's shawl has slipped; where her face should be there is only darkness
    img = aisle((120, 80, 50), door=False, label=False).filter(ImageFilter.GaussianBlur(6)); d = ImageDraw.Draw(img)
    sh = (150, 146, 138)
    d.polygon([(560, 800), (700, 780), (760, 900), (780, 1300), (520, 1300), (540, 900)], fill=sh)                 # shawl now around the shoulders
    d.ellipse((580, 590, 720, 790), fill=(0, 0, 0))                                                          # head: pure black void
    img = add_glow(img, 650, 690, 150, (30, 4, 4)); d = ImageDraw.Draw(img)
    d.ellipse((590, 600, 710, 780), fill=(0, 0, 0))
    d.ellipse((520, 1120, 570, 1160), fill=(90, 74, 60)); d.ellipse((730, 1120, 780, 1160), fill=(90, 74, 60))   # old hands at her sides
    person(d, 200, 1480, 1.2, 1, 0, (2, 2, 3)); return img
def scene_torn_ticket():   # the old S-13 ticket torn in two, halves falling apart; the empty black sleeve above
    img = Image.fromarray(np.full((H, W, 3), (14, 10, 6), np.uint8)); img = add_glow(img, 540, 900, 420, (70, 50, 24))
    full = ticket_img([("COACH  S-13", 52), ("15 DEC 1978", 74), ("VINOD", 60), ("SEAT 13", 50)])
    crop = full.crop((150, 600, 930, 1080)); mask = Image.new("L", crop.size, 0); md = ImageDraw.Draw(mask)
    jag = [(390 + (18 if k % 2 else -18), k * 24) for k in range(21)]
    md.polygon([(0, 0)] + jag + [(0, 480)], fill=255); left = crop.copy(); left.putalpha(mask)
    mask2 = Image.eval(mask, lambda v: 255 - v); right = crop.copy(); right.putalpha(mask2)
    lm = Image.new("L", crop.size, 0); ImageDraw.Draw(lm).rectangle((0, 0, *crop.size), fill=255)
    left = left.rotate(14, expand=True, resample=Image.BICUBIC); right = right.rotate(-18, expand=True, resample=Image.BICUBIC)
    img.paste(left, (40, 560), left); img.paste(right, (300, 680), right); d = ImageDraw.Draw(img)
    d.polygon([(380, 0), (700, 0), (640, 420), (480, 440)], fill=(5, 5, 6)); d.ellipse((470, 400, 650, 470), fill=(2, 2, 3))   # empty sleeve
    return img
def scene_door_back():   # a door is back in the blank wall: it stands open, cold light of coach 12 pouring in; Vinod runs to it
    img = aisle((150, 110, 60), door=False, label=False); img = add_glow(img, 540, 830, 260, (90, 110, 130)); d = ImageDraw.Draw(img)
    d.rectangle((480, 680, 600, 960), fill=(190, 205, 215)); d.rectangle((470, 670, 480, 960), fill=(40, 34, 24)); d.rectangle((600, 670, 610, 960), fill=(40, 34, 24))
    person(d, 540, 1400, 1.05, 1, 0.8, (2, 2, 3), arm_up=True); return img
def scene_train12():   # grey before dawn: the train has only its twelve coaches; behind the last one, empty rails and fog
    img = sky((30, 34, 44), (10, 12, 16), stars=10); d = ImageDraw.Draw(img)
    G = 1200; S = (5, 5, 7)
    d.rectangle((0, G, W, H), fill=S); d.rectangle((0, G - 6, W, G + 4), fill=(40, 40, 44))
    for x in (120, 980): tree(d, x, G - 260, 260, S)
    coach_side(d, -200, 290, 960, 1140, (20, 28, 40), (150, 130, 80))
    coach_side(d, 310, 620, 960, 1140, (20, 28, 40), (150, 130, 80), "12")
    d.rectangle((620, 1050, 640, 1070), fill=(2, 2, 2))
    person(d, 560, 1200, 0.55, 1, 0, (2, 2, 3), arm_up=True); person(d, 500, 1200, 0.55, -1, 0, (2, 2, 3))   # guard Sharma ji holding Vinod
    img = add_glow(img, 880, 1060, 260, (40, 42, 48))                                                        # fog where S-13 was
    d = ImageDraw.Draw(img); d.polygon([(0, G + 4), (W, G + 4), (W, G + 40), (0, G + 40)], fill=(12, 12, 14))
    return img
def scene_new_ticket():   # next morning: a fresh ticket in Vinod's coat pocket for next year's 15 December
    img = ticket_img([("COACH  S-13", 52), ("15 DEC 2027", 74), ("VINOD", 60), ("SEAT 13", 50)]); d = ImageDraw.Draw(img)
    d.polygon([(60, 1450), (250, 1450), (330, 1080), (200, 1040)], fill=(4, 3, 3))
    d.rounded_rectangle((190, 930, 330, 1090), radius=40, fill=(46, 34, 26)); d.rounded_rectangle((280, 900, 370, 950), radius=22, fill=(52, 38, 30))
    return img
def scene_twopaths():   # shreya vs preya: a wide golden road to glittering riches, a narrow lit path climbing a hill; the boy at the fork
    img = sky((40, 22, 40), (110, 60, 40), stars=30)
    img = add_glow(img, 300, 700, 200, (120, 90, 30)); img = add_glow(img, 820, 520, 180, (90, 90, 110)); d = ImageDraw.Draw(img)
    G = 1320; S = (8, 5, 6)
    d.rectangle((0, G, W, H), fill=S)
    d.polygon([(560, G), (360, G - 200), (40, G - 330), (40, G - 240), (300, G - 150), (500, G)], fill=(150, 105, 35))   # wide easy road to the left
    for gx in (110, 200, 290): d.polygon([(gx - 40, G - 280), (gx, G - 340), (gx + 40, G - 270)], fill=(220, 170, 50))   # glitter at its end
    d.polygon([(-40, G - 200), (300, G - 520), (600, G - 260)], fill=(20, 12, 14))
    d.polygon([(520, G), (1180, G), (1180, 480), (900, 470)], fill=S)                    # the hill
    d.line([(560, G), (700, G - 260), (790, G - 520), (880, G - 760), (900, 480)], fill=(200, 200, 215), width=10)   # narrow path up
    person(d, 540, G, 0.75, 1, 0, S)                                                      # Nachiketa at the fork
    return img
def scene_chariot():   # Katha Upanishad 1.3.3-4: five horses, the charioteer with the reins, the master seated behind
    img = sky((60, 30, 30), (16, 8, 8), stars=40)
    img = add_glow(img, 540, 760, 320, (120, 60, 20)); d = ImageDraw.Draw(img)
    G = 1310; S = (6, 3, 3)
    d.rectangle((0, G, W, H), fill=S)
    for i, (hx, sc) in enumerate(((640, 1.0), (700, 0.96), (760, 0.92), (820, 0.88), (880, 0.84))):   # five horses
        animal(d, hx, G - i * 14, sc, S if i % 2 == 0 else (24, 10, 8), "horse", 1)
    d.rounded_rectangle((150, 980, 520, 1180), radius=20, fill=S)                         # chariot body
    d.ellipse((190, 1080, 430, 1320), outline=S, width=26)                                 # wheel
    for a in range(0, 360, 45): d.line((310, 1200, 310 + 110 * math.cos(math.radians(a)), 1200 + 110 * math.sin(math.radians(a))), fill=S, width=10)
    d.line((500, 1150, 760, 1180), fill=S, width=18)                                       # pole
    person(d, 440, 990, 0.62, 1, 0, S)                                                     # charioteer
    for hy in (1060, 1075, 1090, 1105, 1120): d.line((470, 860, 880, hy), fill=(200, 140, 60), width=3)   # reins
    kneeling(d, 260, 1000, 0.75, S, bow=0.0)                                               # the master, seated
    d.polygon([(200, 720), (210, 560), (300, 600)], fill=(150, 60, 20))                    # banner
    d.line((205, 980, 205, 560), fill=S, width=8)
    return img
def scene_razor():   # dawn: a thin knife-edge ridge climbing to the rising sun, the boy walking up it
    img = sky((60, 50, 90), (230, 140, 70), stars=0)
    img = add_glow(img, 820, 640, 260, (150, 100, 40)); d = ImageDraw.Draw(img)
    d.ellipse((740, 560, 900, 720), fill=(255, 225, 160))
    G = 1340; S = (10, 6, 8)
    d.polygon([(-40, H), (-40, G), (250, G - 120), (620, G - 420), (840, 760), (900, 760), (W + 40, G - 300), (W + 40, H)], fill=S)
    d.line([(250, G - 120), (620, G - 420), (840, 760)], fill=(250, 200, 140), width=4)   # the sharp edge catching light
    person(d, 470, G - 278, 0.55, 1, 0.5, S)
    return img
def scene_gopuram():   # Sree Padmanabhaswamy temple: the tall seven-tier gopuram at dusk, reflected in the temple tank
    img = sky((180, 96, 50), (50, 22, 14), stars=0); img = add_glow(img, 540, 760, 300, (130, 70, 26)); d = ImageDraw.Draw(img)
    S = (22, 11, 6); G = 1180
    for k in range(7):   # tiers narrowing upwards
        y0, y1 = 1180 - k * 100, 1180 - (k + 1) * 100
        w0, w1 = 300 - k * 30, 300 - (k + 1) * 30
        d.polygon([(540 - w0, y0), (540 + w0, y0), (540 + w1, y1), (540 - w1, y1)], fill=S)
        for xx in range(int(540 - w1 + 30), int(540 + w1 - 20), 56): d.rectangle((xx, y1 + 30, xx + 16, y1 + 66), fill=(150, 84, 34))   # lit niches
    d.rounded_rectangle((540 - 100, 480 - 60, 540 + 100, 480 + 10), radius=40, fill=S)   # barrel-vault crown
    for xx in range(460, 640, 36): d.polygon([(xx, 420), (xx + 10, 380), (xx + 20, 420)], fill=S)   # kalashas
    d.rectangle((0, G - 60, W, G), fill=S); d.rounded_rectangle((470, G - 260, 610, G), radius=70, fill=(170, 100, 40))   # gate opening
    d.rectangle((0, G, W, H), fill=(30, 16, 10))   # the tank: a dimmed mirror image
    ref = img.crop((0, G - 900, W, G)).transpose(Image.FLIP_TOP_BOTTOM).point(lambda v: int(v * 0.45))
    img.paste(ref.crop((0, 0, W, H - G)), (0, G)); d = ImageDraw.Draw(img)
    for yy in range(G + 30, H, 60): d.line((random.randint(0, 300), yy, random.randint(700, W), yy), fill=(60, 34, 20), width=2)
    for x in (60, 1020): tree(d, x, G, 380, S)
    return img
def scene_goldvault():   # the opened vault: a low stone chamber, the grille open, heaps of gold and coins glowing in torchlight
    img = Image.fromarray(np.full((H, W, 3), (16, 11, 8), np.uint8)); img = add_glow(img, 540, 1050, 520, (150, 100, 30)); d = ImageDraw.Draw(img)
    for row in range(300, 1400, 90):   # stone blocks
        off = 0 if (row // 90) % 2 else 80
        for xb in range(-80 + off, W, 160): d.rectangle((xb, row, xb + 150, row + 82), outline=(34, 24, 16), width=4)
    for xx in range(60, W, 90): d.line((xx, 200, xx, 520), fill=(10, 8, 6), width=14)   # the lifted grille
    d.line((0, 520, W, 520), fill=(10, 8, 6), width=18)
    for cx, cy, r in ((300, 1200, 230), (720, 1230, 260), (520, 1110, 200)):   # gold heaps
        d.pieslice((cx - r, cy - r * 0.8, cx + r, cy + r * 0.8), 180, 360, fill=(190, 140, 40))
        for _ in range(60):
            a = random.uniform(math.pi, 2 * math.pi); rr = random.random() * r * 0.9
            x, y = cx + math.cos(a) * rr, cy + math.sin(a) * rr * 0.8; c = random.randint(9, 18)
            d.ellipse((x - c, y - c * 0.6, x + c, y + c * 0.6), fill=(240, 200, 90), outline=(150, 100, 20))
    d.rectangle((0, 1230, W, H), fill=(26, 18, 10))
    for _ in range(90):   # spilled coins on the floor
        x, y, c = random.randrange(W), random.randint(1240, 1420), random.randint(10, 18)
        d.ellipse((x - c, y - c * 0.5, x + c, y + c * 0.5), fill=(210, 165, 60))
    return img
def scene_serpentdoor():   # Vault B: a heavy iron door in a stone passage, two cobra hoods engraved on it, a single lamp
    img = Image.fromarray(np.full((H, W, 3), (10, 8, 8), np.uint8)); img = add_glow(img, 540, 820, 460, (70, 46, 26)); d = ImageDraw.Draw(img)
    d.rectangle((190, 330, 890, 1330), fill=(26, 22, 20))   # stone frame
    d.rectangle((250, 390, 830, 1330), fill=(38, 34, 32))   # iron door
    for yy in (470, 1250):
        for xx in range(290, 820, 90): d.ellipse((xx - 12, yy - 12, xx + 12, yy + 12), fill=(70, 62, 56))   # rivets
    E = (150, 112, 50)
    for cx, sd in ((390, 1), (690, -1)):   # two raised cobras facing each other, cast in relief on the door
        pts = [(cx + sd * 70 * math.sin(t / 30 * 3 * math.pi) * (1 - t / 45), 820 + t * 13) for t in range(31)]
        d.line(pts, fill=(96, 72, 36), width=34, joint="curve"); d.line(pts, fill=E, width=6, joint="curve")   # body
        d.ellipse((cx - 110, 1170, cx + 110, 1270), outline=E, width=8)   # coil at the base
        hood = [(cx, 520), (cx + 60, 560), (cx + 105, 650), (cx + 95, 760), (cx + 40, 840), (cx - 40, 840), (cx - 95, 760), (cx - 105, 650), (cx - 60, 560)]
        d.polygon(hood, fill=(96, 72, 36), outline=E, width=8)
        d.ellipse((cx - 34, 470, cx + 34, 560), fill=(96, 72, 36), outline=E, width=6)   # head on top of the hood
        d.ellipse((cx + sd * 8 - 8, 490, cx + sd * 8 + 8, 506), fill=(230, 180, 80))   # eye
        for ox in (-30, 30): d.ellipse((cx + ox - 18, 640, cx + ox + 18, 676), outline=E, width=5)   # spectacle mark
        d.line((cx - 12, 658, cx + 12, 658), fill=E, width=5)
    d.rectangle((510, 640, 570, 1240), outline=E, width=6)   # the seam between the leaves
    d.rectangle((0, 1330, W, H), fill=(14, 10, 8))
    d.polygon([(880, 1330), (930, 1240), (980, 1330)], fill=(30, 20, 12)); img = add_glow(img, 930, 1210, 50, (200, 130, 40))
    d = ImageDraw.Draw(img); d.ellipse((920, 1190, 940, 1230), fill=(255, 210, 120))   # diya flame
    return img
def lamp(img, x, G, s=1.0):   # a small oil lamp on the ground with its glow
    img = add_glow(img, x, G - 60 * s, 110 * s, (170, 100, 30)); d = ImageDraw.Draw(img)
    d.ellipse((x - 34 * s, G - 22 * s, x + 34 * s, G), fill=(90, 50, 20))
    d.polygon([(x, G - 22 * s), (x - 10 * s, G - 50 * s), (x, G - 82 * s), (x + 10 * s, G - 50 * s)], fill=(255, 200, 90))
    return img
def scene_kahoda():   # night in the ashram hut: Kahoda reciting from a pothi by a lamp, two disciples, Sujata seated apart with a soft glow
    img = Image.fromarray(np.full((H, W, 3), (18, 9, 6), np.uint8)); img = add_glow(img, 470, 1150, 420, (90, 46, 18))
    G = 1300; S = (6, 3, 2)
    img = lamp(img, 470, G, 1.2); img = add_glow(img, 860, 1120, 120, (110, 80, 60)); d = ImageDraw.Draw(img)   # a gentle light at Sujata
    d.rectangle((0, G, W, H), fill=S)
    d.polygon([(0, 430), (540, 170), (W, 430), (W, 470), (540, 220), (0, 470)], fill=S)   # thatched roof edge
    for xx in (60, 1020): d.rectangle((xx - 18, 450, xx + 18, G), fill=S)   # posts
    kneeling(d, 330, G, 1.25, S, bow=0.15)   # Kahoda
    d.rounded_rectangle((350, G - 200, 470, G - 170), radius=10, fill=(120, 80, 40))   # open pothi in his hands
    for i, kx in enumerate((150, 600)): kneeling(d, kx, G, 0.8, S, bow=0.25)   # disciples
    woman(d, 860, G, 0.85, S)   # Sujata
    return img
def scene_court():   # King Janaka's court: pillared hall, the king on a raised seat, a scholar standing, another led away to the water
    img = Image.fromarray(np.full((H, W, 3), (40, 20, 10), np.uint8)); img = add_glow(img, 540, 760, 460, (120, 70, 24)); d = ImageDraw.Draw(img)
    G = 1280; S = (10, 5, 3)
    d.rectangle((0, 300, W, 360), fill=S)
    for xx in (90, 300, 780, 990):   # carved pillars
        d.rectangle((xx - 26, 360, xx + 26, G), fill=S)
        for yy in (420, G - 80): d.rectangle((xx - 40, yy, xx + 40, yy + 30), fill=S)
    d.rectangle((400, G - 170, 680, G), fill=S)   # raised seat
    d.rounded_rectangle((470, G - 470, 610, G - 170), radius=60, fill=S)   # throne back
    person(d, 540, G - 170, 0.85, 1, 0, S); d.polygon([(510, G - 455), (540, G - 500), (570, G - 455)], fill=S)   # the king with a crown
    person(d, 250, G, 0.95, 1, 0, S, arm_up=True)   # Bandi, arguing
    d.rectangle((0, G, W, H), fill=S)
    d.rectangle((760, G - 20, W, G + 10), fill=(40, 70, 90))   # the water at the side of the hall
    for k in range(4): d.line((780 + k * 60, G - 8, 820 + k * 60, G - 8), fill=(120, 160, 180), width=3)
    person(d, 880, G - 10, 0.7, -1, 0.3, S)   # the defeated rishi led to the water
    return img
def scene_lap():   # the ashram yard by day: old Uddalaka seated, two boys, one pulling the other away
    img = sky((200, 140, 80), (90, 50, 26), stars=0); d = ImageDraw.Draw(img)
    G = 1290; S = (14, 8, 5)
    d.rectangle((0, G, W, H), fill=S)
    tree(d, 120, G, 900, S); hut(d, 900, G + 10, 280, S)
    kneeling(d, 470, G, 1.35, S, bow=0.0)   # Uddalaka seated
    d.polygon([(450, G - 280), (480, G - 280), (465, G - 210)], fill=S)   # beard
    person(d, 640, G, 0.55, -1, 0.2, S, arm_up=True)   # Shvetaketu pulling
    sx, sy = 590, G - 40   # Ashtavakra: small, bent figure stepping off the lap
    d.ellipse((sx - 16, sy - 150, sx + 16, sy - 118), fill=S)
    d.line([(sx, sy - 118), (sx - 14, sy - 90), (sx + 6, sy - 60), (sx - 8, sy - 30)], fill=S, width=26, joint="curve")
    d.line((sx - 8, sy - 30, sx - 30, sy + 40), fill=S, width=14); d.line((sx - 8, sy - 30, sx + 18, sy + 40), fill=S, width=14)
    return img
def boy_bent(d, x, G, s, S):   # a small boy with a bent body and a staff, standing straight-backed in spirit
    d.ellipse((x - 18 * s, G - 230 * s, x + 18 * s, G - 194 * s), fill=S)
    d.line([(x, G - 194 * s), (x - 16 * s, G - 160 * s), (x + 8 * s, G - 120 * s), (x - 10 * s, G - 80 * s)], fill=S, width=int(30 * s), joint="curve")
    d.line((x - 10 * s, G - 80 * s, x - 34 * s, G), fill=S, width=int(15 * s)); d.line((x - 10 * s, G - 80 * s, x + 20 * s, G), fill=S, width=int(15 * s))
    d.line((x + 10 * s, G - 170 * s, x + 46 * s, G - 120 * s), fill=S, width=int(12 * s))   # arm to the staff
    d.line((x + 46 * s, G - 250 * s, x + 46 * s, G), fill=S, width=int(9 * s))   # staff
def scene_gate():   # the palace gate at the sacrifice: a tall guard with a spear stops the small bent boy; Shvetaketu behind
    img = sky((170, 84, 40), (40, 18, 10), stars=0); img = add_glow(img, 600, 900, 260, (150, 80, 30)); d = ImageDraw.Draw(img)
    G = 1300; S = (12, 6, 4)
    d.rectangle((0, 560, W, G), fill=(34, 16, 8)); d.rectangle((0, 520, W, 560), fill=S)
    d.rounded_rectangle((420, 700, 780, G), radius=180, fill=(200, 120, 50))   # lit gateway
    for xx in (380, 820): d.rectangle((xx - 34, 520, xx + 34, G), fill=S)
    d.polygon([(330, 520), (600, 360), (870, 520)], fill=S)
    d.rectangle((0, G, W, H), fill=S)
    person(d, 640, G, 1.25, -1, 0, S)   # guard
    d.line((560, G - 470, 560, G), fill=S, width=10); d.polygon([(545, G - 470), (560, G - 530), (575, G - 470)], fill=S)   # spear
    boy_bent(d, 330, G, 1.3, S)   # Ashtavakra
    person(d, 160, G, 0.6, 1, 0, S)   # Shvetaketu
    return img
def scene_face():   # inside the court: the small boy alone on the floor facing the tall scholar Bandi; the king far behind
    img = Image.fromarray(np.full((H, W, 3), (30, 14, 8), np.uint8)); img = add_glow(img, 540, 900, 500, (110, 60, 22)); d = ImageDraw.Draw(img)
    G = 1290; S = (8, 4, 3)
    for xx in (80, 1000): d.rectangle((xx - 30, 300, xx + 30, G), fill=S)
    d.rectangle((0, 260, W, 310), fill=S)
    d.rounded_rectangle((480, 620, 600, 860), radius=50, fill=(20, 10, 6))   # the king far behind
    d.rectangle((0, G, W, H), fill=S)
    for k in range(5): d.line((0, G + 20 + k * 30, W, G + 20 + k * 30), fill=(24, 12, 6), width=2)
    person(d, 780, G, 1.5, -1, 0, S)   # Bandi, tall
    boy_bent(d, 300, G, 1.25, S)   # Ashtavakra, facing him
    return img
def scene_count():   # the debate: a rising arc of thirteen lamps above the small boy and tall Bandi; the thirteenth burns brightest
    img = Image.fromarray(np.full((H, W, 3), (26, 12, 7), np.uint8)); img = add_glow(img, 540, 1000, 480, (100, 54, 20))
    G = 1290; S = (8, 4, 3)
    for k in range(13):
        a = math.pi * (1 - k / 12.0); x = 540 + 420 * math.cos(a); y = 760 - 360 * math.sin(a)
        img = add_glow(img, int(x), int(y), 70 if k < 12 else 150, (200, 130, 40) if k < 12 else (255, 200, 90))
        dd = ImageDraw.Draw(img); r = 12 if k < 12 else 20
        dd.ellipse((x - r, y - r * 2, x + r, y + r), fill=(255, 210, 120))
    d = ImageDraw.Draw(img)
    d.rectangle((0, G, W, H), fill=S)
    person(d, 760, G, 1.35, -1, 0, S, arm_up=True)   # Bandi
    boy_bent(d, 320, G, 1.2, S)   # Ashtavakra
    return img
def person_in_water(img, x, G, s, cut, col, **kw):   # a standing silhouette cut off at the waterline y=cut (no cover box)
    m = Image.new("L", (W, H), 0); person(ImageDraw.Draw(m), x, G, s, col=255, **kw)
    ImageDraw.Draw(m).rectangle((0, cut, W, H), fill=0); img.paste(col, (0, 0), m); return ImageDraw.Draw(img)
def scene_varuna_sea():   # dawn by the sea: a radiant figure (Kahoda) rising from the waves; Bandi walking into the water; the boy on the shore
    img = sky((210, 120, 60), (60, 28, 14), stars=0); img = add_glow(img, 560, 760, 260, (255, 190, 110)); d = ImageDraw.Draw(img)
    hz = 820; S = (10, 6, 4)
    d.rectangle((0, hz, W, H), fill=(30, 40, 56))
    for k in range(14): yy = hz + 20 + k * 34; d.line((40 + (k * 53) % 200, yy, 1040 - (k * 37) % 200, yy), fill=(90, 110, 130), width=3)
    img = add_glow(img, 560, 980, 200, (220, 180, 120)); d = ImageDraw.Draw(img)
    d = person_in_water(img, 560, 1060, 0.9, 1040, (40, 30, 24))   # Kahoda rising from the water
    for k in range(3): d.arc((460 - k * 40, 1020 - k * 10, 660 + k * 40, 1060 + k * 10), 0, 180, fill=(200, 200, 210), width=3)
    d = person_in_water(img, 860, 1150, 0.8, 1130, S, lantern_side=-1, leg=0.2)   # Bandi walking into the sea
    d.arc((800, 1115, 920, 1145), 0, 180, fill=(140, 160, 180), width=3)
    d.polygon([(0, 1330), (0, 1250), (420, 1300), (W, 1360), (W, H), (0, H)], fill=S)   # shore
    boy_bent(d, 220, 1310, 1.2, S)
    return img
def scene_samanga():   # sunrise over the river Samanga: the boy stands straight in the water, light around him; his father on the bank
    img = sky((230, 160, 80), (110, 60, 30), stars=0); img = add_glow(img, 540, 700, 220, (255, 220, 150)); d = ImageDraw.Draw(img)
    S = (14, 8, 5); wl = 1050
    d.polygon([(0, 900), (300, 820), (700, 880), (W, 800), (W, wl), (0, wl)], fill=(80, 46, 24))   # far bank
    d.rectangle((0, wl, W, H), fill=(60, 70, 80))
    for k in range(12): yy = wl + 30 + k * 40; d.line((100 + (k * 61) % 160, yy, 980 - (k * 43) % 160, yy), fill=(200, 170, 120), width=3)
    img = add_glow(img, 540, 1050, 230, (255, 210, 130)); d = ImageDraw.Draw(img)
    d = person_in_water(img, 540, 1200, 0.75, 1160, S, arm_up=True)   # Ashtavakra, now straight
    for k in range(3): d.ellipse((480 - k * 45, 1148 - k * 8, 600 + k * 45, 1172 + k * 8), outline=(240, 210, 150), width=3)
    d.polygon([(0, 1500), (0, 1350), (300, 1420), (380, 1550), (380, H), (0, H)], fill=S)   # near bank
    kneeling(d, 170, 1430, 1.0, S, bow=0.0)   # Kahoda watching
    tree(d, 60, 1400, 700, S)
    return img
# ---------- नानी का संदूक (Dastak Series 6): Pooja, her grandmother (नानी), the old iron trunk of family photos ----------
def nani_room(glow=(70, 46, 22)):   # Nani's village room at night: plastered wall, wooden beam, a small window, a diya glow
    y = np.linspace(0, 1, H)[:, None]
    g = (np.array([34, 24, 16]) * (1 - y)[..., None] + np.array([8, 6, 4]) * y[..., None]).repeat(W, 1)
    img = Image.fromarray(g.astype(np.uint8)); d = ImageDraw.Draw(img)
    d.rectangle((0, 1300, W, H), fill=(12, 9, 6)); d.rectangle((0, 300, W, 330), fill=(20, 13, 8))
    d.rectangle((790, 470, 960, 680), fill=(10, 12, 20)); d.line((875, 470, 875, 680), fill=(30, 22, 14), width=8)
    d.line((790, 575, 960, 575), fill=(30, 22, 14), width=8)
    return add_glow(img, 220, 1220, 360, glow)
def trunk(d, cx, base, w, h, open_lid=False, snapped=False):   # an old rusty iron trunk with metal bands, a padlock tied with red thread
    x0, x1, top = cx - w // 2, cx + w // 2, base - h
    d.rectangle((x0, top, x1, base), fill=(38, 30, 24))
    for bx in (x0 + 60, cx, x1 - 60): d.rectangle((bx - 14, top, bx + 14, base), fill=(58, 44, 30))
    d.rectangle((x0, base - 30, x1, base), fill=(28, 22, 18))
    if open_lid:
        d.polygon([(x0, top), (x1, top), (x1 + 30, top - h * 0.75), (x0 - 30, top - h * 0.75)], fill=(30, 24, 20))
        d.rectangle((x0 + 20, top - 10, x1 - 20, top + 30), fill=(14, 10, 8))
    else:
        d.rectangle((x0 - 10, top - 40, x1 + 10, top + 20), fill=(46, 36, 28))
        d.rectangle((cx - 34, top + 10, cx + 34, top + 90), fill=(120, 96, 50)); d.arc((cx - 26, top - 30, cx + 26, top + 30), 180, 360, fill=(120, 96, 50), width=10)
        if snapped:   # two loose ends hanging from the lock, cut pieces on the floor
            d.line((cx - 30, top + 50, cx - 70, top + 160), fill=(190, 24, 24), width=6); d.line((cx + 30, top + 50, cx + 60, top + 150), fill=(190, 24, 24), width=6)
            d.line((cx - 160, base + 2, cx - 60, base - 8), fill=(190, 24, 24), width=5); d.line((cx + 90, base - 4, cx + 180, base + 4), fill=(190, 24, 24), width=5)
        else:
            d.line((cx - 60, top + 40, cx + 60, top + 70), fill=(170, 20, 20), width=7); d.line((cx - 50, top + 75, cx + 55, top + 35), fill=(170, 20, 20), width=7)
            d.line((cx + 50, top + 60, cx + 70, top + 120), fill=(170, 20, 20), width=5)
def scene_trunk():   # the closed trunk by the wall, padlock tied with red thread, diya glowing beside it
    img = nani_room(); d = ImageDraw.Draw(img)
    trunk(d, 560, 1300, 560, 300); d.ellipse((190, 1260, 270, 1300), fill=(80, 50, 20)); d.ellipse((222, 1225, 238, 1258), fill=(255, 200, 110))
    return img
def scene_trunk_open():   # midnight: the lid is up, photos spill out, Pooja kneels before it; Nani's charpai in the dark behind
    img = nani_room((60, 40, 20)); d = ImageDraw.Draw(img)
    d.rectangle((640, 1080, 1060, 1130), fill=(18, 13, 9)); d.line((660, 1130, 660, 1290), fill=(18, 13, 9), width=14); d.line((1040, 1130, 1040, 1290), fill=(18, 13, 9), width=14)
    d.ellipse((960, 1030, 1040, 1090), fill=(14, 10, 7)); d.polygon([(660, 1090), (980, 1050), (1040, 1090)], fill=(26, 20, 16))   # Nani asleep under a quilt
    trunk(d, 420, 1250, 480, 260, open_lid=True)
    for k in range(6): d.rectangle((260 + k * 50, 970 - (k % 3) * 18, 360 + k * 50, 1040 - (k % 3) * 18), fill=(150 + k * 6, 130 + k * 4, 96), outline=(220, 210, 190), width=4)
    S = (3, 2, 2); d.ellipse((120, 980, 200, 1065), fill=S); d.polygon([(90, 1070), (220, 1070), (260, 1260), (60, 1260)], fill=S)
    d.line((200, 1100, 280, 1030), fill=S, width=22)
    return add_glow(img, 420, 1010, 200, (60, 46, 24))
def photo(w, h, n, man, sepia=True, birthday=False, point=False):   # one family photo; `man` = 0 (far, small) .. 1 (right behind), None = no man
    bg = (150, 128, 92) if sepia else (120, 104, 96)
    p = Image.new("RGB", (w, h), (236, 228, 210)); pd = ImageDraw.Draw(p); pd.rectangle((14, 14, w - 15, h - 15), fill=bg)
    fam = (54, 40, 28) if sepia else (40, 34, 40)
    if man is not None and man < 0.9:   # the pale man in a white kurta behind the family, getting bigger and closer photo by photo
        s = 0.25 + 0.5 * man; mx = w * (0.82 - 0.25 * man); my = h * (0.62 + 0.25 * man)
        pd.polygon([(mx - 40 * s, my - 210 * s), (mx + 40 * s, my - 210 * s), (mx + 52 * s, my), (mx - 52 * s, my)], fill=(232, 230, 222))
        pd.ellipse((mx - 26 * s, my - 280 * s, mx + 26 * s, my - 212 * s), fill=(196, 192, 186))
    for i in range(n):
        x = w * (i + 0.5) / n; hs = h * 0.17
        pd.ellipse((x - hs * 0.32, h - 15 - hs * 2.6, x + hs * 0.32, h - 15 - hs * 1.9), fill=fam)
        pd.polygon([(x - hs * 0.55, h - 15 - hs * 1.85), (x + hs * 0.55, h - 15 - hs * 1.85), (x + hs * 0.7, h - 15), (x - hs * 0.7, h - 15)], fill=fam)
    if birthday:   # Pooja in front with a cake; the man right behind her, his pale hand on her shoulder
        x = w * 0.5; hs = h * 0.2
        pd.polygon([(x - 70, h * 0.18), (x + 70, h * 0.18), (x + 100, h - 15), (x - 100, h - 15)], fill=(232, 230, 222))
        pd.ellipse((x - 48, h * 0.04, x + 48, h * 0.19), fill=(196, 192, 186))
        pd.ellipse((x - hs * 0.32, h - 15 - hs * 2.6, x + hs * 0.32, h - 15 - hs * 1.9), fill=(60, 30, 40))
        pd.polygon([(x - hs * 0.55, h - 15 - hs * 1.85), (x + hs * 0.55, h - 15 - hs * 1.85), (x + hs * 0.7, h - 15), (x - hs * 0.7, h - 15)], fill=(140, 40, 60))
        if point:   # the hand has left her shoulder: a pale arm points out of the photo, toward the door
            pd.line((x + 60, h * 0.26, w - 15, h * 0.34), fill=(214, 210, 200), width=26)
        else:
            pd.rounded_rectangle((x + hs * 0.2, h - 15 - hs * 1.95, x + hs * 0.6, h - 15 - hs * 1.7), radius=10, fill=(214, 210, 200))   # the hand
        pd.rectangle((x - 70, h - 90, x + 70, h - 15), fill=(230, 200, 160)); pd.line((x, h - 130, x, h - 90), fill=(250, 240, 200), width=5)
        pd.ellipse((x - 8, h - 150, x + 8, h - 126), fill=(255, 190, 80))
    if man is not None or birthday:   # the man's face is a smudge, never sharp
        p = p.filter(ImageFilter.GaussianBlur(1.2))
    return p
def scene_photos():   # four old photos on dark cloth, oldest at top-left: the man in white comes closer in each
    img = Image.fromarray(np.full((H, W, 3), (14, 10, 8), np.uint8)); img = add_glow(img, 540, 760, 480, (60, 42, 22))
    for k, (x, y, rot) in enumerate([(70, 260, 5), (560, 300, -4), (80, 760, -3), (570, 790, 6)]):
        p = photo(440, 340, 4, k / 3 * 0.85, sepia=k < 3).rotate(rot, expand=True, resample=Image.BICUBIC, fillcolor=(14, 10, 8))
        img.paste(p, (x, y))
    return img
def scene_bday_photo():   # close-up: last month's birthday photo, Pooja with a cake, the pale man right behind her, hand on her shoulder
    img = Image.fromarray(np.full((H, W, 3), (12, 9, 7), np.uint8)); img = add_glow(img, 540, 800, 460, (60, 42, 22))
    p = photo(820, 640, 2, None, sepia=False, birthday=True).rotate(-3, expand=True, resample=Image.BICUBIC, fillcolor=(12, 9, 7))
    img.paste(p, ((W - p.width) // 2, 440)); return img
def scene_nani_asleep():   # Pooja turns: Nani lies asleep on the charpai under her quilt; under the door behind, a line of light
    img = nani_room((40, 28, 16)); d = ImageDraw.Draw(img)
    img = add_glow(img, 810, 1290, 260, (90, 66, 34)); d = ImageDraw.Draw(img)
    d.rectangle((630, 510, 990, 1300), fill=(14, 9, 6)); d.rectangle((650, 530, 970, 1284), fill=(62, 40, 22))   # door frame + door
    for i in range(4): d.line((690 + i * 80, 540, 690 + i * 80, 1280), fill=(44, 28, 15), width=5)
    d.rectangle((920, 880, 945, 910), fill=(120, 96, 56)); d.rectangle((650, 1284, 970, 1300), fill=(255, 210, 130))   # latch, light under the door
    d.rectangle((120, 1080, 900, 1130), fill=(18, 13, 9)); d.line((140, 1130, 140, 1300), fill=(18, 13, 9), width=16); d.line((880, 1130, 880, 1300), fill=(18, 13, 9), width=16)
    d.polygon([(200, 1090), (700, 1030), (860, 1090)], fill=(92, 68, 50)); d.ellipse((140, 1020, 240, 1090), fill=(185, 180, 172))   # quilt, white-haired head
    S = (3, 2, 2); d.ellipse((400, 760, 480, 850), fill=S); d.polygon([(370, 850), (510, 850), (540, 1080), (340, 1080)], fill=S)   # Pooja sitting up, frozen
    return img
def scene_no_shadow():   # diya on the floor: Pooja's big shadow stretches up the wall; Nani asleep on the charpai casts none
    img = nani_room((50, 34, 18)); d = ImageDraw.Draw(img)
    S = (3, 2, 2); sh = (16, 11, 8)
    d.ellipse((330, 360, 520, 560), fill=sh); d.polygon([(280, 560), (570, 560), (650, 1080), (200, 1080)], fill=sh)   # Pooja's shadow on the wall
    d.rectangle((560, 1080, 1040, 1130), fill=(18, 13, 9)); d.line((580, 1130, 580, 1300), fill=(18, 13, 9), width=14); d.line((1020, 1130, 1020, 1300), fill=(18, 13, 9), width=14)
    d.polygon([(640, 1090), (900, 1030), (1000, 1090)], fill=(92, 68, 50)); d.ellipse((570, 1020, 670, 1090), fill=(185, 180, 172))   # Nani: lit, but no shadow behind her
    d.ellipse((380, 900, 450, 975), fill=S); d.polygon([(355, 975), (480, 975), (505, 1180), (330, 1180)], fill=S)   # Pooja sitting
    d.ellipse((200, 1260, 280, 1300), fill=(80, 50, 20)); d.ellipse((232, 1225, 248, 1258), fill=(255, 200, 110))
    return add_glow(img, 240, 1230, 300, (90, 60, 26))
def scene_photo_point():   # the birthday photo again: the man's hand has left Pooja's shoulder; his arm points out of the photo, to the right
    img = Image.fromarray(np.full((H, W, 3), (12, 9, 7), np.uint8)); img = add_glow(img, 540, 800, 460, (60, 42, 22))
    p = photo(820, 640, 2, None, sepia=False, birthday=True, point=True).rotate(-3, expand=True, resample=Image.BICUBIC, fillcolor=(12, 9, 7))
    img.paste(p, ((W - p.width) // 2, 440)); return img
def scene_latch():   # Pooja at the door, her hand up at the latch; light under the door
    img = nani_room((30, 22, 12)); img = add_glow(img, 640, 1290, 300, (100, 72, 36)); d = ImageDraw.Draw(img)
    d.rectangle((380, 420, 900, 1300), fill=(14, 9, 6)); d.rectangle((400, 440, 880, 1284), fill=(62, 40, 22))
    for i in range(5): d.line((440 + i * 90, 450, 440 + i * 90, 1280), fill=(44, 28, 15), width=5)
    d.rectangle((400, 1284, 880, 1300), fill=(255, 210, 130)); d.rectangle((760, 840, 830, 870), fill=(120, 96, 56))   # light, latch
    S = (3, 2, 2); d.ellipse((560, 740, 660, 850), fill=S); d.polygon([(520, 850), (700, 850), (740, 1300), (480, 1300)], fill=S)
    d.line((680, 880, 770, 855), fill=S, width=26)   # her hand on the latch
    return img
def scene_nani_wakes():   # behind Pooja: Nani sits up on the charpai in the dark, quilt slipping, two pale eyes
    img = nani_room((26, 18, 10)); d = ImageDraw.Draw(img)
    d.rectangle((160, 1080, 920, 1130), fill=(18, 13, 9)); d.line((180, 1130, 180, 1300), fill=(18, 13, 9), width=16); d.line((900, 1130, 900, 1300), fill=(18, 13, 9), width=16)
    S = (6, 4, 3); d.ellipse((462, 690, 608, 810), fill=(120, 116, 110)); d.ellipse((440, 760, 500, 830), fill=(110, 106, 100)); d.ellipse((570, 760, 630, 830), fill=(110, 106, 100))   # loose white hair
    d.ellipse((482, 722, 588, 845), fill=S); d.polygon([(420, 840), (650, 840), (700, 1090), (370, 1090)], fill=S)   # sitting up
    for ex in (510, 560): d.ellipse((ex - 9, 760, ex + 9, 774), fill=(230, 226, 210))
    d.polygon([(250, 1090), (380, 1000), (720, 1040), (860, 1090)], fill=(70, 52, 38))   # quilt
    return add_glow(img, 535, 770, 120, (26, 24, 22))
def scene_thread_snap():   # the trunk: the red thread on the padlock has snapped, its ends falling
    img = nani_room(); d = ImageDraw.Draw(img)
    trunk(d, 560, 1300, 560, 300, snapped=True); d.ellipse((190, 1260, 270, 1300), fill=(80, 50, 20)); d.ellipse((222, 1225, 238, 1258), fill=(255, 200, 110))
    return add_glow(img, 560, 1060, 160, (50, 8, 8))
def scene_nani_float():   # Part 3: the shadowless Nani stands up from the charpai; her feet hang above the floor, no shadow under her
    img = nani_room((22, 16, 10)); d = ImageDraw.Draw(img)
    d.rectangle((560, 1080, 1040, 1130), fill=(18, 13, 9)); d.line((580, 1130, 580, 1300), fill=(18, 13, 9), width=14); d.line((1020, 1130, 1020, 1300), fill=(18, 13, 9), width=14)
    S = (6, 4, 3); cx = 360
    d.ellipse((cx - 70, 560, cx + 70, 680), fill=(120, 116, 110))   # loose white hair
    d.ellipse((cx - 52, 590, cx + 52, 710), fill=S); d.polygon([(cx - 80, 705), (cx + 80, 705), (cx + 120, 1120), (cx - 120, 1120)], fill=S)   # long saree, floating
    for ex in (cx - 22, cx + 22): d.ellipse((ex - 9, 630, ex + 9, 644), fill=(230, 226, 210))
    d.line((cx - 30, 1120, cx - 34, 1170), fill=S, width=14); d.line((cx + 30, 1120, cx + 34, 1170), fill=S, width=14)   # bare feet hanging
    for k in range(3): d.line((cx - 60 + k * 10, 1210 + k * 22, cx + 60 - k * 10, 1210 + k * 22), fill=(60, 44, 26), width=3)   # gap of light under her feet
    return add_glow(add_glow(img, cx, 640, 140, (28, 26, 24)), cx, 1230, 150, (60, 40, 18))
def scene_real_nani():   # the door is open: real Nani outside in the cold night with a diya, her long shadow on the ground
    img = nani_room((20, 14, 8)); d = ImageDraw.Draw(img)
    d.rectangle((300, 380, 880, 1300), fill=(14, 9, 6)); d.rectangle((320, 400, 860, 1300), fill=(18, 24, 40))   # open doorway: night outside
    for k in range(25): x = 330 + (k * 97) % 520; y = 410 + (k * 53) % 320; d.ellipse((x, y, x + 4, y + 4), fill=(200, 200, 220))
    d.polygon([(320, 1060), (860, 1020), (860, 1300), (320, 1300)], fill=(26, 22, 20))   # courtyard
    img = add_glow(img, 640, 900, 220, (120, 80, 34)); d = ImageDraw.Draw(img)
    S = (4, 3, 2); cx = 590
    d.ellipse((cx - 46, 730, cx + 46, 830), fill=S); d.polygon([(cx - 70, 828), (cx + 70, 828), (cx + 95, 1150), (cx - 95, 1150)], fill=S)
    d.ellipse((cx - 50, 720, cx + 30, 770), fill=(110, 106, 100))   # white hair under the pallu
    d.line((cx + 60, 900, cx + 110, 880), fill=S, width=20); d.ellipse((cx + 95, 885, cx + 135, 905), fill=(80, 50, 20)); d.ellipse((cx + 108, 855, cx + 122, 882), fill=(255, 200, 110))   # diya in her hand
    d.polygon([(cx - 95, 1150), (cx + 40, 1150), (cx - 200, 1290), (cx - 420, 1290)], fill=(8, 6, 5))   # her shadow, long on the ground
    return img
def scene_empty_charpai():   # looking back into the room: the charpai is empty, the quilt lies flat, the diya flickers
    img = nani_room((50, 34, 18)); d = ImageDraw.Draw(img)
    d.rectangle((160, 1080, 920, 1130), fill=(18, 13, 9)); d.line((180, 1130, 180, 1300), fill=(18, 13, 9), width=16); d.line((900, 1130, 900, 1300), fill=(18, 13, 9), width=16)
    d.polygon([(200, 1082), (880, 1070), (900, 1092), (180, 1096)], fill=(92, 68, 50))   # quilt, flat
    d.ellipse((200, 1260, 280, 1300), fill=(80, 50, 20)); d.ellipse((232, 1225, 248, 1258), fill=(255, 200, 110))
    return add_glow(img, 240, 1230, 300, (90, 60, 26))
def scene_nana_portrait():   # on the wall: an old framed portrait of Nana in a white kurta, a marigold garland over the frame, a diya below
    img = nani_room((40, 28, 14)); d = ImageDraw.Draw(img)
    x0, y0, x1, y1 = 300, 470, 780, 1080
    d.rectangle((x0 - 30, y0 - 30, x1 + 30, y1 + 30), fill=(70, 46, 20)); d.rectangle((x0, y0, x1, y1), fill=(150, 128, 92))
    cx = (x0 + x1) // 2
    d.ellipse((cx - 80, 590, cx + 80, 780), fill=(96, 74, 52)); d.chord((cx - 84, 580, cx + 84, 700), 180, 360, fill=(36, 26, 16))   # face, hair
    d.polygon([(cx - 150, 790), (cx + 150, 790), (cx + 220, y1), (cx - 220, y1)], fill=(236, 232, 222))   # white kurta
    for k in range(26):   # marigold garland hanging across the frame
        t = k / 25; gx = x0 - 20 + t * (x1 - x0 + 40); gy = y0 - 10 + 70 * math.sin(math.pi * t)
        d.ellipse((gx - 20, gy - 20, gx + 20, gy + 20), fill=(240, 140 + (k % 2) * 40, 20))
    d.ellipse((cx - 40, 1170, cx + 40, 1210), fill=(80, 50, 20)); d.ellipse((cx - 8, 1135, cx + 8, 1168), fill=(255, 200, 110))
    return add_glow(img, cx, 1150, 260, (120, 80, 30))
# ---------- Bharat reel 14: Bhangarh fort ----------
def aravalli(d, G, col, top=860):   # low rolling Aravalli hills behind the town
    pts = [(-40, G)] + [(x, top + 120 * math.sin(x / 170.0) + 60 * math.sin(x / 61.0)) for x in range(-40, W + 80, 40)] + [(W + 40, G)]
    d.polygon(pts, fill=col)
def ruin_palace(d, cx, base, s, S, lit=None):   # the roofless multi-storey palace on the slope: stacked broken walls, empty arches
    for k, (w, h) in enumerate(((520, 170), (420, 150), (300, 140), (170, 110))):
        y1 = base - k * 150 * s; y0 = y1 - h * s; x0, x1 = cx - w * s / 2, cx + w * s / 2
        d.rectangle((x0, y0, x1, y1), fill=S)
        for j in range(int(w / 70)):   # broken top edge
            if (j + k) % 3: d.rectangle((x0 + j * 70 * s, y0 - 22 * s, x0 + j * 70 * s + 40 * s, y0), fill=S)
        if lit:
            for xx in range(int(x0 + 30 * s), int(x1 - 30 * s), int(70 * s)):
                d.rounded_rectangle((xx, y0 + 34 * s, xx + 32 * s, y1 - 18 * s), radius=int(16 * s), fill=lit)
def ruin_row(d, x0, x1, base, S, h=120):   # a ruined bazaar row: roofless shop walls of uneven height
    for i, xx in enumerate(range(x0, x1, 90)):
        hh = h * (0.55 + 0.45 * ((i * 37) % 5) / 4)
        d.rectangle((xx, base - hh, xx + 70, base), fill=S)
        d.rectangle((xx + 70, base - hh * 0.4, xx + 90, base), fill=S)
def scene_bhangarh_board():   # dusk: a stone notice board in front of the ruined palace on the hill
    img = sky((170, 82, 40), (40, 16, 10), stars=0); img = add_glow(img, 760, 900, 220, (150, 70, 20)); d = ImageDraw.Draw(img)
    S = (18, 9, 5); G = 1330
    aravalli(d, G, (60, 28, 16), 900); ruin_palace(d, 760, 1060, 0.8, (34, 16, 9))
    d.rectangle((0, G, W, H), fill=S)
    d.rectangle((150, 1000, 175, G), fill=S); d.rectangle((585, 1000, 610, G), fill=S)   # posts
    d.rectangle((110, 560, 650, 1010), fill=(26, 14, 8)); d.rectangle((126, 576, 634, 994), fill=(214, 196, 160))
    d.text((380, 650), "चेतावनी", fill=(150, 20, 10), font=_font(70, "Noto Sans Devanagari:bold"), anchor="mm")
    for k, t in enumerate(("सूर्योदय से पहले और", "सूर्यास्त के बाद", "प्रवेश वर्जित है")):
        d.text((380, 770 + k * 76), t, fill=(30, 20, 12), font=_font(52, "Noto Sans Devanagari:bold"), anchor="mm")
    for x in (900, 1030): tree(d, x, G + 4, 280, S)
    return img
def scene_bhangarh_town():   # golden afternoon: the palace ruin on the slope of the hills, broken town walls below
    img = sky((214, 140, 70), (90, 44, 20), stars=0); img = add_glow(img, 240, 520, 200, (160, 100, 40)); d = ImageDraw.Draw(img)
    S = (26, 12, 6); G = 1330
    aravalli(d, G, (82, 40, 20), 760); aravalli(d, G, (52, 24, 12), 980)
    ruin_palace(d, 620, 1100, 1.0, S, lit=(140, 80, 34))
    ruin_row(d, 0, W, G, S, 150); d.rectangle((0, G, W, H), fill=S)
    for x in (80, 1000): tree(d, x, G + 4, 260, S)
    return img
def scene_bhangarh_bazaar():   # the old bazaar street: two rows of roofless shops leading to the palace, a temple shikhara at the side
    img = sky((180, 110, 60), (70, 34, 18), stars=0); d = ImageDraw.Draw(img)
    S = (24, 12, 6); G = 1330; vx, vy = 540, 980
    aravalli(d, vy, (70, 34, 18), 760); ruin_palace(d, vx, vy, 0.55, (44, 22, 12))
    d.polygon([(0, G), (W, G), (vx + 40, vy), (vx - 40, vy)], fill=(96, 60, 32))   # street
    for side in (-1, 1):
        for k in range(6):
            f0, f1 = k / 6, (k + 0.75) / 6
            xa = vx + side * (60 + (500 - 60) * (1 - f0) ** 1.6); xb = vx + side * (60 + (500 - 60) * (1 - f1) ** 1.6)
            ya, yb = G - (G - vy) * f0, G - (G - vy) * f1
            ha, hb = 360 * (1 - f0) + 40, 360 * (1 - f1) + 40
            d.polygon([(xa, ya), (xb, yb), (xb, yb - hb * (0.7 + 0.3 * (k % 2))), (xa, ya - ha)], fill=S)
    shikhara(d, 900, 1000, 120, 300, (34, 18, 10))
    d.rectangle((0, G, W, H), fill=S)
    return img
def scene_bhangarh_sadhu():   # the legend: the palace on the hill throws a long shadow down onto a small hut; a sadhu sits outside it
    img = sky((200, 96, 44), (60, 22, 12), stars=0); img = add_glow(img, 160, 820, 200, (170, 80, 24)); d = ImageDraw.Draw(img)
    S = (16, 8, 4); G = 1330
    aravalli(d, G, (66, 30, 16), 900)
    d.polygon([(0, G), (0, 1120), (260, 1060), (420, G)], fill=(40, 18, 10))   # hill where the palace stands
    ruin_palace(d, 230, 1080, 0.7, S, lit=(160, 84, 30))
    d.polygon([(380, 1080), (W, 1160), (W, G), (330, G)], fill=(30, 12, 6))   # the long shadow across the ground
    d.rectangle((0, G, W, H), fill=S)
    hut(d, 830, G, 180, S); sage(d, 980, G, 0.6, S)
    return img
def scene_bhangarh_princess():   # the legend: the princess on a palace terrace, a bottle falling, a boulder on the slope below; a dark figure at the foot
    img = sky((60, 36, 70), (18, 10, 18), stars=90); img = moon(img, 820, 360, 70); d = ImageDraw.Draw(img)
    S = (8, 5, 8); G = 1330
    d.rectangle((60, 760, 520, G), fill=S)   # palace wall
    for xx in range(60, 520, 60): d.rectangle((xx, 730, xx + 34, 760), fill=S)
    for xx in (140, 300, 440): d.rounded_rectangle((xx - 30, 900, xx + 30, 1040), radius=30, fill=(110, 70, 40))
    woman(d, 300, 730, 0.75, S)
    d.ellipse((560, 840, 600, 890), fill=(160, 120, 200)); d.rectangle((572, 820, 588, 842), fill=(160, 120, 200))   # the glass bottle in the air
    d.polygon([(520, G), (W, 1060), (W, G)], fill=(14, 9, 12))   # slope
    d.ellipse((760, 960, 960, 1150), fill=S)   # boulder
    person(d, 640, G, 0.7, -1, 0.4, S)   # the tantrik, small, below
    d.rectangle((0, G, W, H), fill=S)
    return img
# ---------- Bharat reel 16: the journey of the Kohinoor ----------
def gem(d, x, y, s, col=(210, 222, 240)):   # an oval faceted diamond seen from above
    pts = [(x + s * math.cos(a) * 1.15, y + s * math.sin(a) * 0.85) for a in [k * math.pi / 4 + math.pi / 8 for k in range(8)]]
    d.polygon(pts, fill=col, outline=(255, 255, 255))
    inner = [(x + s * 0.5 * math.cos(a) * 1.15, y + s * 0.5 * math.sin(a) * 0.85) for a in [k * math.pi / 4 for k in range(8)]]
    d.polygon(inner, fill=tuple(min(255, c + 25) for c in col), outline=(170, 185, 215))
    for p, q in zip(pts, inner): d.line((p, q), fill=(150, 165, 200), width=max(1, int(s / 30)))
    d.polygon([(x - s * 0.35, y - s * 0.45), (x + s * 0.05, y - s * 0.5), (x - s * 0.15, y - s * 0.15)], fill=(255, 255, 255))
def domes(d, G, S, cx=540):   # a long palace wall with domed pavilions (Delhi / Lahore skyline)
    d.rectangle((0, G - 260, W, G), fill=S)
    for xx in range(0, W, 46): d.rectangle((xx, G - 285, xx + 26, G - 260), fill=S)
    for px in (cx - 380, cx, cx + 380):
        d.rectangle((px - 70, G - 400, px + 70, G - 260), fill=S); d.ellipse((px - 80, G - 500, px + 80, G - 340), fill=S)
        d.line((px, G - 500, px, G - 545), fill=S, width=8)
def camel(d, x, y, s, side, col):
    P = lambda a, b: (x + side * a * s, y - b * s)
    d.ellipse((x - 120 * s, y - 230 * s, x + 120 * s, y - 120 * s), fill=col); d.ellipse((x - 60 * s, y - 290 * s, x + 50 * s, y - 180 * s), fill=col)   # body + hump
    d.line([P(100, 190), P(160, 260), P(170, 320)], fill=col, width=int(30 * s) + 1); d.ellipse((P(150, 345)[0] - 40 * s, y - 345 * s, P(150, 345)[0] + 40 * s, y - 305 * s), fill=col)
    for a in (-90, -60, 60, 90): d.line([P(a, 140), P(a, 0)], fill=col, width=int(16 * s) + 1)
def scene_kohinoor():   # close-up: one large oval diamond on a dark red velvet cushion, glowing
    img = Image.fromarray(np.full((H, W, 3), (18, 8, 10), np.uint8)); img = add_glow(img, 540, 820, 520, (90, 30, 30)); d = ImageDraw.Draw(img)
    d.ellipse((200, 900, 880, 1150), fill=(80, 14, 18)); d.ellipse((240, 910, 840, 1110), fill=(110, 22, 26))
    img = add_glow(img, 540, 880, 260, (80, 80, 110)); d = ImageDraw.Draw(img)
    gem(d, 540, 900, 170)
    return img
def scene_peacock_throne():   # Shah Jahan's court: the canopied throne, a peacock fan behind, the diamond glowing at its centre
    img = sky((70, 40, 20), (20, 10, 6), stars=0); img = add_glow(img, 540, 760, 380, (130, 80, 30)); d = ImageDraw.Draw(img)
    S = (14, 7, 4); G = 1330
    for xx in (40, 900):   # pillars and arches of the hall
        d.rectangle((xx, 380, xx + 140, G), fill=S)
    d.rectangle((0, 300, W, 380), fill=S)
    for k in range(13):   # the peacock tail fan
        a = math.pi * (0.1 + 0.8 * k / 12); ex, ey = 540 + 330 * math.cos(a), 900 - 330 * math.sin(a)
        d.line((540, 900, ex, ey), fill=(30, 60, 50), width=10); d.ellipse((ex - 34, ey - 34, ex + 34, ey + 34), fill=(40, 90, 80)); d.ellipse((ex - 14, ey - 14, ex + 14, ey + 14), fill=(200, 150, 40))
    d.rectangle((300, 520, 780, 545), fill=S); d.polygon([(290, 520), (540, 400), (790, 520)], fill=S)   # canopy
    for xx in (310, 755): d.rectangle((xx, 545, xx + 18, 1100), fill=S)
    d.rectangle((330, 1000, 750, 1100), fill=S); d.rectangle((280, 1100, 800, 1160), fill=S); d.rectangle((240, 1160, 840, G), fill=S)   # seat + steps
    img = add_glow(img, 540, 900, 90, (110, 110, 140)); d = ImageDraw.Draw(img); gem(d, 540, 900, 42)
    d.rectangle((0, G, W, H), fill=S)
    return img
def scene_nadir():   # 1739, dusk: a long caravan of horses and camels leaving the walls of Delhi, loads glinting
    img = sky((180, 80, 36), (50, 20, 12), stars=0); img = add_glow(img, 820, 760, 240, (160, 80, 24)); d = ImageDraw.Draw(img)
    S = (16, 8, 5); G = 1330
    domes(d, 1000, (52, 24, 14), 600)
    d.rectangle((0, 1000, W, H), fill=(40, 18, 10)); d.rectangle((0, G, W, H), fill=S)
    for k, x in enumerate(range(60, W, 210)):
        (camel if k % 2 else horse)(d, x, G - 20 + (k % 2) * 10, 0.55, -1, S)
        d.ellipse((x - 10, G - 170, x + 10, G - 150), fill=(250, 200, 110))   # gold glinting on the loads
    person(d, 960, G - 150, 0.5, -1, 0, S)   # a rider on the last horse
    return img
def scene_lahore():   # Maharaja Ranjit Singh's court at Lahore: a seated figure with a turban, the diamond on his arm glowing
    img = sky((90, 50, 24), (24, 12, 6), stars=0); img = add_glow(img, 540, 820, 360, (120, 70, 26)); d = ImageDraw.Draw(img)
    S = (12, 6, 4); G = 1330
    for xx in range(60, W, 240): d.rounded_rectangle((xx, 360, xx + 180, 1000), radius=90, outline=S, width=26)   # cusped arches
    d.rectangle((0, 1000, W, H), fill=S); d.rectangle((0, 300, W, 360), fill=S)
    d.rectangle((330, 900, 750, 1000), fill=S); d.polygon([(330, 900), (300, 760), (380, 900)], fill=S); d.polygon([(750, 900), (780, 760), (700, 900)], fill=S)   # low throne
    d.ellipse((490, 600, 590, 700), fill=S); d.ellipse((470, 560, 610, 650), fill=S)   # head + turban
    d.polygon([(450, 700), (630, 700), (680, 920), (400, 920)], fill=S)   # seated body
    d.line((620, 720, 700, 830), fill=S, width=34)   # arm
    img = add_glow(img, 660, 770, 70, (110, 110, 140)); d = ImageDraw.Draw(img); gem(d, 660, 770, 26)
    person(d, 180, G - 330, 0.9, 1, 0, S); person(d, 900, G - 330, 0.9, -1, 0, S)   # attendants
    return img
def scene_duleep():   # 1849: a small boy alone in a big hall, a tall officer in a top hat walks away holding a small glowing box
    img = sky((50, 40, 46), (14, 10, 12), stars=0); img = add_glow(img, 760, 840, 260, (80, 70, 80)); d = ImageDraw.Draw(img)
    S = (8, 6, 6); G = 1330
    for xx in (60, 860): d.rectangle((xx, 300, xx + 160, G), fill=S)
    d.rectangle((0, 260, W, 330), fill=S); d.rectangle((0, G, W, H), fill=S)
    d.ellipse((260, 820, 300, 860), fill=S); d.ellipse((248, 796, 312, 840), fill=S); d.polygon([(250, 860), (310, 860), (325, 1060), (235, 1060)], fill=S)   # the boy
    d.line((260, 1060, 260, G), fill=S, width=16); d.line((300, 1060, 300, G), fill=S, width=16)
    person(d, 760, G, 1.35, 1, 0.5, S)   # officer
    d.rectangle((728, G - 445 - 70, 792, G - 445), fill=S); d.rectangle((706, G - 450, 814, G - 438), fill=S)   # top hat
    img = add_glow(img, 830, G - 300, 60, (120, 120, 150)); d = ImageDraw.Draw(img)
    d.rectangle((810, G - 320, 860, G - 285), fill=(60, 30, 20)); gem(d, 835, G - 318, 14)
    return img
def scene_exhibition():   # 1851, the Great Exhibition: an iron-and-glass arched hall, a crowd around a small cage with the diamond
    img = Image.fromarray(np.full((H, W, 3), (40, 46, 56), np.uint8)); img = add_glow(img, 540, 500, 520, (60, 66, 76)); d = ImageDraw.Draw(img)
    S = (10, 10, 14); G = 1330
    for k in range(6): d.arc((-200 + k * 20, 200 + k * 20, W + 200 - k * 20, 1500 - k * 20), 180, 360, fill=(26, 30, 38), width=10)   # vaulted roof
    for xx in range(0, W, 90): d.line((xx, 260, xx, G), fill=(30, 34, 42), width=6)
    d.rectangle((0, G, W, H), fill=S)
    d.rectangle((470, 960, 610, 1180), outline=(140, 120, 70), width=8); d.rectangle((450, 1180, 630, G), fill=(30, 26, 22))   # cage on a stand
    for xx in range(490, 600, 24): d.line((xx, 960, xx, 1180), fill=(140, 120, 70), width=3)
    gem(d, 540, 1070, 20, (150, 150, 160))   # small and dull
    for x, s, side in ((150, 1.0, 1), (300, 0.9, 1), (780, 0.95, -1), (930, 1.05, -1)): person(d, x, G, s, side, 0, S)
    return img
def scene_recut():   # 1852: the outline of the big old stone, and inside it the smaller re-cut diamond on a grinding wheel
    img = Image.fromarray(np.full((H, W, 3), (14, 12, 18), np.uint8)); img = add_glow(img, 540, 800, 440, (50, 46, 70)); d = ImageDraw.Draw(img)
    for k in range(0, 360, 12):   # dashed outline of the original 186-carat stone
        a0, a1 = math.radians(k), math.radians(k + 7)
        d.line((540 + 300 * math.cos(a0) * 1.1, 800 + 300 * math.sin(a0) * 0.85, 540 + 300 * math.cos(a1) * 1.1, 800 + 300 * math.sin(a1) * 0.85), fill=(150, 150, 170), width=6)
    img = add_glow(img, 540, 800, 220, (70, 70, 100)); d = ImageDraw.Draw(img); gem(d, 540, 800, 170)
    d.ellipse((300, 1150, 780, 1290), fill=(30, 28, 34), outline=(90, 90, 100), width=6); d.ellipse((520, 1200, 560, 1240), fill=(90, 90, 100))   # grinding wheel
    d.text((540, 380), "186 से 105.6 कैरेट", fill=(230, 220, 190), font=_font(84, "Noto Sans Devanagari:bold"), anchor="mm")
    return img
def scene_crown():   # today: a crown under glass in a dark room, the big diamond at its front glowing
    img = Image.fromarray(np.full((H, W, 3), (8, 8, 14), np.uint8)); img = add_glow(img, 540, 800, 400, (50, 44, 70)); d = ImageDraw.Draw(img)
    d.rectangle((240, 420, 840, 1150), outline=(80, 90, 110), width=6); d.rectangle((200, 1150, 880, 1330), fill=(20, 18, 26))   # glass case + plinth
    d.ellipse((330, 960, 750, 1080), fill=(110, 20, 40))   # velvet band
    d.polygon([(340, 1010), (330, 760), (420, 880), (470, 700), (540, 860), (610, 700), (660, 880), (750, 760), (740, 1010)], fill=(190, 150, 70), outline=(240, 200, 110))   # crown arches
    d.ellipse((520, 600, 560, 640), fill=(200, 160, 80)); d.line((540, 640, 540, 700), fill=(200, 160, 80), width=8)   # cross-like finial kept plain
    for xx in range(360, 740, 40): d.ellipse((xx - 8, 990, xx + 8, 1006), fill=(230, 230, 240))   # pearls
    img = add_glow(img, 540, 900, 110, (100, 100, 140)); d = ImageDraw.Draw(img); gem(d, 540, 900, 46)
    d.rectangle((0, 1330, W, H), fill=(4, 4, 8))
    return img
# ---- Camera number 6 (Dastak Series 7): night guard Suraj in an office control room ----
def cctv(cup_broken=False, guard=True, door_open=False, figure=False, clock="02:10", seated=False, at_door=False, wave=False, w=960, h=860):
    """The picture of CCTV camera 6: the control room seen from a high corner, green-grey."""
    im = Image.new("RGB", (w, h), (58, 72, 66)); d = ImageDraw.Draw(im)
    d.polygon([(0, 560), (w, 470), (w, h), (0, h)], fill=(84, 98, 90))                               # floor
    for k in range(6): d.line((k * 200 - 100, h, 300 + k * 110, 510), fill=(74, 88, 80), width=3)
    d.rectangle((610, 130, 830, 510), fill=(38, 48, 44))                                               # door frame
    if door_open:
        d.rectangle((625, 145, 815, 505), fill=(3, 5, 4)); d.polygon([(815, 145), (900, 185), (900, 560), (815, 505)], fill=(98, 112, 104))
    else:
        d.rectangle((625, 145, 815, 505), fill=(104, 118, 110)); d.ellipse((640, 320, 662, 342), fill=(30, 36, 34))
    d.polygon([(30, 470), (330, 440), (330, 500), (30, 535)], fill=(34, 42, 38)); d.rectangle((45, 530, 65, 720), fill=(34, 42, 38)); d.rectangle((305, 495, 325, 650), fill=(34, 42, 38))   # desk
    for k in range(3): d.polygon([(45 + k * 95, 350 - k * 9), (125 + k * 95, 342 - k * 9), (125 + k * 95, 440 - k * 9), (45 + k * 95, 450 - k * 9)], fill=(168, 190, 178), outline=(26, 32, 30), width=6)
    C = (22, 28, 25); d.rounded_rectangle((365, 430, 505, 610), radius=26, fill=C); d.rounded_rectangle((345, 595, 515, 640), radius=16, fill=C)   # chair
    d.rectangle((424, 640, 440, 720), fill=C); d.line((360, 740, 432, 712, 505, 740), fill=C, width=14)
    if at_door:   # Part 3: Suraj at the door gripping the handle; the dark figure stands right behind him, both palms flat on the door
        G = (12, 15, 14); d.ellipse((575, 250, 640, 330), fill=G); d.chord((568, 238, 646, 300), 180, 360, fill=(46, 58, 70))
        d.polygon([(560, 335), (650, 335), (665, 560), (548, 560)], fill=G); d.line((560, 380, 640, 335), fill=G, width=20)
        d.line((570, 560, 560, 700), fill=G, width=26); d.line((640, 560, 650, 700), fill=G, width=26)
        F = (0, 0, 0); m = Image.new("L", (w, h)); e = ImageDraw.Draw(m)
        e.ellipse((470, 170, 545, 275), fill=255); e.polygon([(455, 280), (560, 280), (585, 700), (430, 700)], fill=255)
        e.line((540, 310, 690, 260), fill=255, width=20); e.line((540, 360, 700, 380), fill=255, width=20)
        im.paste(F, (0, 0), m.filter(ImageFilter.GaussianBlur(5))); d = ImageDraw.Draw(im); guard = False
    if wave:   # Part 3 ending: the dark figure stands alone by the desk, one hand raised, as if saying goodbye
        F = (0, 0, 0); m = Image.new("L", (w, h)); e = ImageDraw.Draw(m)
        e.ellipse((450, 200, 522, 300), fill=255); e.polygon([(435, 305), (538, 305), (562, 700), (412, 700)], fill=255)
        e.line((442, 325, 400, 590), fill=255, width=20); e.line((532, 325, 610, 200), fill=255, width=20); e.ellipse((594, 160, 634, 205), fill=255)
        im.paste(F, (0, 0), m.filter(ImageFilter.GaussianBlur(5))); d = ImageDraw.Draw(im)
    if guard:
        G = (12, 15, 14); d.ellipse((385, 320, 465, 415), fill=G); d.chord((378, 306, 472, 390), 180, 360, fill=(46, 58, 70)); d.rectangle((352, 345, 425, 356), fill=(46, 58, 70))   # cap
        d.polygon([(362, 425), (488, 425), (500, 610), (352, 610)], fill=G); d.line((372, 460, 300, 500), fill=G, width=30); d.line((370, 612, 320, 620, 312, 730), fill=G, width=34)
    if cup_broken:
        d.ellipse((545, 690, 745, 770), fill=(44, 40, 32))
        for q in ([(580, 690), (625, 660), (640, 712)], [(655, 700), (700, 672), (712, 722)], [(610, 740), (650, 730), (640, 765)], [(715, 745), (748, 730), (742, 762)]): d.polygon(q, fill=(226, 236, 228))
    if figure:
        F = (0, 0, 0); m = Image.new("L", (w, h)); e = ImageDraw.Draw(m)
        e.ellipse((560, 175, 632, 275), fill=255); e.polygon([(545, 280), (648, 280), (672, 690), (524, 690)], fill=255)
        e.line((552, 300, 510, 560), fill=255, width=20); e.line((642, 300, 684, 560), fill=255, width=20)
        im.paste(F, (0, 0), m.filter(ImageFilter.GaussianBlur(5))); d = ImageDraw.Draw(im)
    if seated:   # the tall dark figure sits in Suraj's chair, bent over the register on the desk, writing
        F = (0, 0, 0); m = Image.new("L", (w, h)); e = ImageDraw.Draw(m)
        e.ellipse((330, 250, 402, 350), fill=255); e.polygon([(360, 340), (470, 330), (505, 610), (352, 610)], fill=255)
        e.line((380, 380, 250, 450), fill=255, width=24); e.line((470, 400, 300, 470), fill=255, width=22)
        e.line((372, 612, 320, 620, 312, 730), fill=255, width=34); e.line((470, 612, 430, 620, 425, 730), fill=255, width=30)
        d.polygon([(180, 455), (300, 444), (300, 470), (180, 482)], fill=(214, 220, 206))   # open register on the desk
        im.paste(F, (0, 0), m.filter(ImageFilter.GaussianBlur(5))); d = ImageDraw.Draw(im)
    a = np.asarray(im, np.float32); a[::4] *= 0.72; a += np.random.randn(h, w, 1) * 9                  # scan lines + noise
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)); d = ImageDraw.Draw(im)
    f = _font(54, "Noto Sans:bold")
    d.text((30, 24), "CAM 06", fill=(235, 245, 238), font=f); d.text((w - 30, h - 88), clock, fill=(235, 245, 238), font=_font(66, "Noto Sans:bold"), anchor="ra")
    return im
def feed_scene(**kw):   # camera 6 filling a monitor in the dark
    img = Image.fromarray(np.full((H, W, 3), (5, 7, 8), np.uint8)); img = add_glow(img, 540, 870, 560, (24, 36, 32)); d = ImageDraw.Draw(img)
    d.rounded_rectangle((24, 404, 1056, 1316), radius=26, fill=(16, 17, 19)); img.paste(cctv(**kw), (60, 432))
    return img
def scene_feed_cup(): return feed_scene(cup_broken=True)
def scene_feed_empty(): return feed_scene(cup_broken=True, guard=False, door_open=True, clock="02:20")
def scene_feed_figure(): return feed_scene(cup_broken=True, guard=False, door_open=True, figure=True, clock="02:20")
def scene_feed_seated(): return feed_scene(cup_broken=True, guard=False, door_open=True, seated=True, clock="02:30")
def scene_tower():   # glass office tower in Noida at night, everything dark but one ground-floor window
    img = sky((14, 16, 32), (6, 6, 12), 60); d = ImageDraw.Draw(img); rng = random.Random(5)
    for k in range(9):
        x = k * 130 - 20; t = 760 + rng.randint(0, 260); d.rectangle((x, t, x + 110, 1400), fill=(9, 10, 18))
        for _ in range(9): wx, wy = x + rng.randint(8, 90), rng.randint(t + 10, 1250); d.rectangle((wx, wy, wx + 8, wy + 10), fill=(90, 76, 44))
    d.rectangle((300, 430, 780, 1400), fill=(12, 16, 26))
    for r in range(15):
        for c in range(7): d.rectangle((318 + c * 65, 450 + r * 56, 372 + c * 65, 494 + r * 56), fill=(20, 27, 42) if (r + c) % 3 else (24, 33, 50))
    d.rectangle((0, 1300, W, H), fill=(5, 5, 8)); d.rectangle((280, 1290, 800, 1310), fill=(20, 22, 30))
    img = add_glow(img, 430, 1240, 110, (110, 120, 84)); d = ImageDraw.Draw(img); d.rectangle((375, 1200, 485, 1285), fill=(196, 214, 168)); d.line((430, 1200, 430, 1285), fill=(20, 24, 30), width=6)
    d.ellipse((398, 1222, 420, 1246), fill=(8, 10, 10)); d.rectangle((390, 1246, 426, 1285), fill=(8, 10, 10))
    return img
def monitor_wall(dead6=False, cam=None):   # nine CCTV monitors, number 6 brighter (or dead)
    img = Image.fromarray(np.full((H, W, 3), (9, 11, 15), np.uint8)); img = add_glow(img, 540, 720, 520, (22, 32, 34)); d = ImageDraw.Draw(img); rng = random.Random(3)
    big = cctv(**(cam or {"cup_broken": True})).resize((296, 220))
    for k in range(9):
        x = 60 + (k % 3) * 326; y = 420 + (k // 3) * 250; d.rounded_rectangle((x, y, x + 308, y + 232), radius=10, fill=(18, 20, 24))
        if k == 5:
            if dead6: d.rectangle((x + 6, y + 6, x + 302, y + 226), fill=(2, 2, 3)); d.text((x + 154, y + 116), "NO SIGNAL", fill=(150, 40, 36), font=_font(42, "Noto Sans:bold"), anchor="mm")
            else: img.paste(big, (x + 6, y + 6)); d = ImageDraw.Draw(img); d.rounded_rectangle((x, y, x + 308, y + 232), radius=10, outline=(170, 210, 190), width=5)
            continue
        d.rectangle((x + 6, y + 6, x + 302, y + 226), fill=(30, 38, 40)); vx, vy = x + 154 + rng.randint(-50, 50), y + 100   # empty corridors
        d.polygon([(x + 6, y + 226), (x + 302, y + 226), (vx + 24, vy + 18), (vx - 24, vy + 18)], fill=(46, 56, 57)); d.rectangle((vx - 24, vy - 24, vx + 24, vy + 18), fill=(10, 13, 14))
        d.line((x + 6, y + 6, vx - 24, vy - 24), fill=(54, 66, 66), width=3); d.line((x + 302, y + 6, vx + 24, vy - 24), fill=(54, 66, 66), width=3)
        d.text((x + 18, y + 10), f"{k + 1:02d}", fill=(150, 165, 158), font=_font(30, "Noto Sans:bold"))
    d.rectangle((0, 1240, W, H), fill=(4, 5, 7))
    return img
def guard_back(d, cx, y, s=1.0, S=(1, 1, 2)):   # Suraj from behind: cap, shoulders
    d.ellipse((cx - 62 * s, y - 300 * s, cx + 62 * s, y - 160 * s), fill=S); d.chord((cx - 76 * s, y - 325 * s, cx + 76 * s, y - 200 * s), 180, 360, fill=(22, 30, 44)); d.rectangle((cx - 76 * s, y - 266 * s, cx + 76 * s, y - 250 * s), fill=(14, 20, 30))
    d.polygon([(cx - 120 * s, y - 140 * s), (cx - 40 * s, y - 175 * s), (cx + 40 * s, y - 175 * s), (cx + 120 * s, y - 140 * s), (cx + 150 * s, y + 260 * s), (cx - 150 * s, y + 260 * s)], fill=S)
def scene_control():   # Suraj from behind before the monitors, steel-white tea cup raised in his hand
    img = monitor_wall(); d = ImageDraw.Draw(img); guard_back(d, 400, 1270, 1.15)
    d.line((520, 1150, 640, 1230, 690, 1130), fill=(1, 1, 2), width=44, joint="curve")
    d.rectangle((662, 1040, 736, 1130), fill=(226, 230, 224)); d.arc((722, 1056, 772, 1112), 270, 90, fill=(226, 230, 224), width=10); d.ellipse((662, 1030, 736, 1052), fill=(120, 74, 40))
    for k in range(2): d.line([(684 + k * 28 + 7 * math.sin(q / 2), 1022 - q * 9) for q in range(9)], fill=(110, 120, 118), width=4)   # steam
    return img
def scene_control_nocup():   # Suraj from behind, empty-handed, staring at monitor 6: someone sits in his chair
    img = monitor_wall(cam={"cup_broken": True, "guard": False, "door_open": True, "seated": True, "clock": "02:30"}); d = ImageDraw.Draw(img); guard_back(d, 400, 1270, 1.15)
    return img
def scene_register(l1="दरवाज़ा मत खोलना", l2="— रमेश", morning=False):   # close-up of the duty register: old rows, and a fresh wet line in ink
    img = Image.fromarray(np.full((H, W, 3), (10, 11, 14), np.uint8)); img = add_glow(img, 540, 860, 520, (60, 64, 58)); d = ImageDraw.Draw(img)
    d.polygon([(90, 470), (1000, 440), (1040, 1290), (50, 1310)], fill=(206, 204, 186)); d.line((545, 455, 545, 1300), fill=(150, 146, 130), width=6)
    for k in range(13): y = 540 + k * 56; d.line((110, y + 4, 1010, y - 10), fill=(160, 170, 190), width=2)
    rng = random.Random(7); f = _font(34, "Noto Sans:bold")
    for k in range(9):
        y = 520 + k * 56; d.text((130, y), f"2{k % 2}/12  02:{10 + k:02d}", fill=(60, 70, 110), font=f)
        x = 600
        while x < 960: wl = rng.randint(30, 90); d.line((x, y + 26, x + wl, y + 22), fill=(60, 70, 110), width=4); x += wl + 20
    if morning: img = add_glow(img, 900, 420, 360, (70, 60, 36)); d = ImageDraw.Draw(img)
    d.text((540, 1080), l1, fill=(20, 22, 40), font=_font(82 if len(l1) < 18 else 64, "Noto Sans Devanagari:bold"), anchor="mm")
    d.text((780, 1180), l2, fill=(20, 22, 40), font=_font(64, "Noto Sans Devanagari:bold"), anchor="mm")
    d.line((300, 1135, 300, 1240), fill=(20, 22, 40), width=8); d.ellipse((288, 1236, 312, 1262), fill=(20, 22, 40))   # a wet ink drip
    return img
def scene_handle():   # close-up of the steel door handle; it turns down by itself (animated in the frame loop)
    img = Image.fromarray(np.full((H, W, 3), (40, 46, 52), np.uint8)); img = add_glow(img, 540, 760, 420, (66, 74, 78)); d = ImageDraw.Draw(img)
    d.rectangle((0, 0, 150, H), fill=(12, 14, 17)); d.rectangle((150, 0, 175, H), fill=(26, 30, 34))
    d.rounded_rectangle((470, 560, 610, 1060), radius=30, fill=(120, 126, 130)); d.ellipse((510, 920, 570, 1000), fill=(20, 22, 26)); d.rectangle((530, 960, 550, 1020), fill=(20, 22, 26))
    return img
def draw_handle(img, ang):   # lever from the rose at (540, 720), ang degrees below horizontal
    d = ImageDraw.Draw(img); a = math.radians(ang); x2, y2 = 540 + 330 * math.cos(a), 720 + 330 * math.sin(a)
    d.line((540, 720, x2, y2), fill=(196, 202, 206), width=58); d.ellipse((x2 - 30, y2 - 30, x2 + 30, y2 + 30), fill=(196, 202, 206))
    d.ellipse((480, 660, 600, 780), fill=(170, 176, 180)); d.ellipse((520, 700, 560, 740), fill=(90, 96, 100))
    return img
def scene_two_clocks():   # the wall clock says 2:00, camera 6 says 02:10
    img = Image.fromarray(np.full((H, W, 3), (16, 19, 25), np.uint8)); img = add_glow(img, 540, 640, 380, (34, 36, 36)); d = ImageDraw.Draw(img)
    cx, cy, r = 540, 620, 190; d.ellipse((cx - r - 16, cy - r - 16, cx + r + 16, cy + r + 16), fill=(30, 26, 24)); d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(222, 218, 202))
    for h2 in range(12): a = h2 * math.pi / 6; d.line((cx + (r - 34) * math.sin(a), cy - (r - 34) * math.cos(a), cx + (r - 12) * math.sin(a), cy - (r - 12) * math.cos(a)), fill=(30, 26, 24), width=10)
    a = 2 * math.pi / 6; d.line((cx, cy, cx + 95 * math.sin(a), cy - 95 * math.cos(a)), fill=(20, 16, 14), width=16); d.line((cx, cy, cx, cy - 145), fill=(20, 16, 14), width=10); d.ellipse((cx - 13, cy - 13, cx + 13, cy + 13), fill=(150, 30, 26))
    img = add_glow(img, 540, 1080, 260, (20, 60, 44)); d = ImageDraw.Draw(img)
    d.rounded_rectangle((180, 930, 900, 1250), radius=24, fill=(14, 16, 18)); d.rectangle((204, 954, 876, 1226), fill=(26, 40, 34))
    d.text((230, 966), "CAM 06", fill=(200, 224, 210), font=_font(44, "Noto Sans:bold")); d.text((540, 1120), "02:10", fill=(150, 255, 200), font=_font(170, "Noto Sans:bold"), anchor="mm")
    return img
def scene_cup_floor():   # the real floor: shards, spilled tea, Suraj's boots
    img = Image.fromarray(np.full((H, W, 3), (22, 26, 30), np.uint8)); d = ImageDraw.Draw(img)
    d.rectangle((0, 0, W, 640), fill=(10, 12, 16))
    for k in range(-3, 10): d.line((540 + (k * 150 - 450) * 0.5, 640, 540 + (k * 150 - 450) * 2, 1500), fill=(15, 18, 21), width=4)
    for y in (760, 920, 1130): d.line((0, y, W, y), fill=(15, 18, 21), width=4)
    img = add_glow(img, 560, 1050, 380, (34, 44, 42)); d = ImageDraw.Draw(img)
    for x in (150, 350): d.rectangle((x + 10, 420, x + 130, 830), fill=(3, 4, 6)); d.rounded_rectangle((x, 800, x + 190, 900), radius=36, fill=(1, 1, 2))   # boots
    d.ellipse((420, 1000, 960, 1200), fill=(66, 40, 20)); d.ellipse((340, 1120, 560, 1200), fill=(66, 40, 20)); d.ellipse((560, 1030, 760, 1080), fill=(98, 62, 34))
    W1, W2 = (232, 234, 226), (176, 180, 174)
    for q, c in (([(540, 1090), (560, 950), (650, 940), (670, 1060), (610, 1110)], W1), ([(560, 950), (650, 940), (640, 985), (572, 992)], W2), ([(720, 1080), (800, 1000), (850, 1090)], W1),
                 ([(450, 1130), (510, 1090), (520, 1150)], W1), ([(690, 1160), (760, 1130), (770, 1180)], W2), ([(880, 1140), (930, 1110), (925, 1160)], W1), ([(400, 1040), (440, 1010), (446, 1050)], W2)): d.polygon(q, fill=c)
    d.arc((820, 940, 900, 1020), 200, 60, fill=W1, width=16)
    return img
def scene_phone_call():   # Suraj on the phone, monitor 6 is suddenly dead: NO SIGNAL
    img = monitor_wall(dead6=True); d = ImageDraw.Draw(img); guard_back(d, 420, 1270, 1.15)
    d.line((540, 1240, 610, 1130, 520, 1000), fill=(1, 1, 2), width=44, joint="curve"); d.rounded_rectangle((486, 930, 522, 1040), radius=8, fill=(40, 50, 62))
    return add_glow(img, 506, 980, 60, (50, 80, 110))
def scene_door_shadow(): return scene_steel_door(True, "02:20")
def scene_steel_door(shadow=False, clock="02:19"):   # inside the control room: the closed steel door with a frosted pane, digital clock 02:19 above
    img = Image.fromarray(np.full((H, W, 3), (17, 20, 25), np.uint8)); d = ImageDraw.Draw(img)
    d.rectangle((270, 560, 810, 1500), fill=(9, 11, 14)); d.rectangle((296, 584, 784, 1500), fill=(48, 55, 62)); d.rectangle((320, 1120, 760, 1420), outline=(38, 44, 50), width=8)
    img = add_glow(img, 540, 830, 190, (46, 54, 50)); d = ImageDraw.Draw(img); d.rectangle((400, 640, 680, 1040), fill=(120, 134, 128))
    if shadow:
        m = Image.new("L", (W, H)); e = ImageDraw.Draw(m); e.ellipse((484, 690, 596, 838), fill=255); e.polygon([(440, 850), (640, 850), (665, 1040), (415, 1040)], fill=255)
        mk = Image.new("L", (W, H)); ImageDraw.Draw(mk).rectangle((400, 640, 680, 1040), fill=255); m = Image.composite(m.filter(ImageFilter.GaussianBlur(9)), Image.new("L", (W, H)), mk); img.paste((6, 8, 9), (0, 0), m); d = ImageDraw.Draw(img)
    d.rectangle((392, 632, 688, 1048), outline=(20, 24, 28), width=14); d.rounded_rectangle((710, 1060, 750, 1210), radius=14, fill=(150, 156, 160))
    d.rounded_rectangle((390, 420, 690, 530), radius=12, fill=(6, 4, 4)); d.text((540, 474), clock, fill=(255, 60, 44), font=_font(92, "Noto Sans:bold"), anchor="mm")
    return add_glow(img, 540, 474, 110, (70, 10, 6))
def scene_grip():   # Part 3: Suraj's two hands grip the turning handle from inside (handle shakes in the frame loop)
    return scene_handle()
def draw_grip(img, ang):
    img = draw_handle(img, ang); d = ImageDraw.Draw(img); a = math.radians(ang)
    for t, side in ((0.55, -1), (0.85, 1)):
        x, y = 540 + 330 * t * math.cos(a), 720 + 330 * t * math.sin(a)
        d.rounded_rectangle((x - 62, y - 46, x + 62, y + 50), radius=30, fill=(150, 110, 84)); d.line((x - 40, y - 46, x + 40, y - 46), fill=(120, 86, 64), width=8)
        d.polygon([(x - 50, y + 40), (x + 50, y + 40), (x + 70 + 40 * side, y + 500), (x - 70 + 40 * side, y + 500)], fill=(22, 30, 44))   # khaki-blue sleeve
    return img
def scene_feed_atdoor(): return feed_scene(guard=False, at_door=True, clock="02:30")
def scene_feed_wave(): return feed_scene(guard=False, wave=True, clock="02:31")
def scene_register_morning(): return scene_register("वो अगले साल फिर आएगा", "— रमेश", morning=True)
# ---------- सावित्री और यमराज (Bharat reel 17) ----------
def lying(d, x, G, s, col):   # a figure lying on the ground, head to the right
    d.rounded_rectangle((x - 190 * s, G - 44 * s, x + 130 * s, G + 6 * s), radius=int(20 * s), fill=col)
    d.ellipse((x + 128 * s, G - 58 * s, x + 184 * s, G - 2 * s), fill=col)
def yama(img, x, G, s, noose=True):   # Yamaraj: a tall dark dignified figure, crown, red garment edge, red-gold halo; no face
    img = add_glow(img, x, int(G - 300 * s), int(230 * s), (150, 46, 22)); d = ImageDraw.Draw(img); C = (26, 8, 10)
    hh = 430 * s
    d.polygon([(x - 48 * s, G - hh + 70 * s), (x + 48 * s, G - hh + 70 * s), (x + 86 * s, G), (x - 86 * s, G)], fill=(96, 18, 16))   # red robe
    d.polygon([(x - 34 * s, G - hh + 70 * s), (x + 34 * s, G - hh + 70 * s), (x + 50 * s, G), (x - 50 * s, G)], fill=C)
    d.ellipse((x - 30 * s, G - hh, x + 30 * s, G - hh + 66 * s), fill=C)
    d.polygon([(x - 34 * s, G - hh + 14 * s), (x - 40 * s, G - hh - 34 * s), (x - 16 * s, G - hh - 12 * s), (x, G - hh - 62 * s),
               (x + 16 * s, G - hh - 12 * s), (x + 40 * s, G - hh - 34 * s), (x + 34 * s, G - hh + 14 * s)], fill=(206, 150, 54))   # diadem
    if noose:
        hx, hy = x - 104 * s, G - hh + 190 * s
        d.line((x - 40 * s, G - hh + 90 * s, hx, hy), fill=C, width=int(24 * s))
        d.ellipse((hx - 46 * s, hy, hx + 46 * s, hy + 120 * s), outline=(222, 176, 90), width=int(8 * s) + 1)   # the noose
    return img
def scene_sv_narada():   # King Ashvapati's hall: Narada with his veena speaks, Savitri stands firm
    img = sky((104, 58, 24), (26, 12, 8), stars=0); img = add_glow(img, 540, 760, 260, (120, 74, 24)); d = ImageDraw.Draw(img); G = 1290; S = (10, 5, 4)
    d.rectangle((0, G, W, H), fill=S)
    for x in (70, 330, 750, 1010): d.rectangle((x - 30, 520, x + 30, G), fill=(44, 22, 12)); d.rectangle((x - 52, 500, x + 52, 540), fill=(44, 22, 12))
    d.rectangle((0, 380, W, 505), fill=(36, 18, 10))
    person(d, 350, G, 1.35, 1, 0, S); d.ellipse((332, G - 480, 368, G - 440), fill=S)   # Narada, top knot
    d.line((250, G - 180, 470, G - 420), fill=S, width=14); d.ellipse((220, G - 215, 290, G - 145), fill=S); d.ellipse((448, G - 450, 500, G - 398), fill=S)   # veena
    woman(d, 740, G, 1.3, S)
    return img
def scene_sv_vow():   # night in the ashram: Savitri stands in vow by a lamp; three moons for three nights; Satyavan's hut
    img = sky((18, 18, 40), (6, 5, 10), stars=170); img = add_glow(img, 400, 1080, 230, (120, 66, 22)); d = ImageDraw.Draw(img); G = 1300; S = (5, 4, 6)
    for k in range(3): x = 340 + k * 200; d.ellipse((x - 44, 560, x + 44, 648), fill=(208, 206, 186)); d.ellipse((x - 44 + 22 + k * 8, 552, x + 44 + 22 + k * 8, 640), fill=(17, 17, 37))
    d.rectangle((0, G, W, H), fill=S); hut(d, 840, G + 10, 330, S); d.rectangle((800, G - 110, 880, G), fill=(120, 70, 26))
    tree(d, 60, G, 800, S); woman(d, 420, G, 1.35, S)
    img = lamp(img, 250, G, 1.3)
    return img
def forest_day(top, bot, G, S):
    img = sky(top, bot, stars=0); img = add_glow(img, 540, 900, 300, (90, 66, 26)); d = ImageDraw.Draw(img)
    for i in range(7): tree(d, 40 + i * 170, G, 640 + (i * 137) % 330, (34, 26, 14))
    d.rectangle((0, G, W, H), fill=S); return img
def scene_sv_lap():   # the forest: Satyavan's head in Savitri's lap, an axe and cut wood beside them
    G = 1290; S = (9, 7, 4); img = forest_day((150, 104, 48), (54, 36, 18), G, S); d = ImageDraw.Draw(img)
    tree(d, 960, G, 1050, S)
    kneeling(d, 640, G + 14, 1.35, S, bow=-0.15); d.polygon([(600, G - 240), (560, G - 60), (640, G - 30), (690, G - 220)], fill=S)   # Savitri, veil
    d.polygon([(190, G + 6), (200, G - 26), (330, G - 40), (430, G - 62), (545, G - 104), (570, G - 60), (560, G + 6)], fill=S)   # Satyavan lying back
    d.line((300, G - 14, 370, G - 96, 440, G - 30), fill=S, width=30, joint="curve"); d.ellipse((540, G - 142, 602, G - 80), fill=S)   # raised knee, head on her lap
    d.line((830, G + 4, 900, G - 150), fill=S, width=14); d.polygon([(880, G - 160), (960, G - 175), (950, G - 105), (890, G - 125)], fill=(70, 66, 60))   # axe
    for k in range(3): d.rounded_rectangle((60 + k * 14, G - 34 - k * 30, 200 - k * 10, G - 6 - k * 30), radius=12, fill=(40, 26, 14))
    return img
def scene_sv_yama():   # Yama stands over them with the noose, a thumb-sized light in it
    G = 1300; S = (5, 4, 5); img = sky((40, 18, 24), (10, 5, 8), stars=40); d = ImageDraw.Draw(img)
    for i in range(7): tree(d, 40 + i * 170, G, 640 + (i * 137) % 330, (16, 9, 12))
    img = yama(img, 720, G, 1.5); d = ImageDraw.Draw(img); d.rectangle((0, G, W, H), fill=S)
    img = add_glow(img, 564, 1030, 60, (220, 170, 90)); d = ImageDraw.Draw(img)
    person(d, 564, 1068, 0.2, 1, 0, (255, 236, 180))   # the life-essence, the size of a thumb
    lying(d, 330, G + 4, 1.0, S); kneeling(d, 190, G + 14, 1.1, S, bow=0.2)
    return img
def scene_sv_follow():   # Yama walks south into the dusk, Savitri follows a few steps behind
    G = 1290; S = (6, 4, 6); img = sky((66, 30, 44), (150, 62, 30), stars=30); d = ImageDraw.Draw(img)
    d.polygon([(0, 1010), (260, 900), (520, 990), (800, 880), (W, 980), (W, G), (0, G)], fill=(48, 22, 26))
    d.rectangle((0, G, W, H), fill=S); img = yama(img, 780, G, 1.15); img = add_glow(img, 660, 1092, 46, (220, 170, 90)); d = ImageDraw.Draw(img); d.rectangle((0, G, W, H), fill=S)
    person(d, 660, 1122, 0.16, 1, 0, (255, 236, 180))
    tree(d, 60, G, 760, S); woman(d, 330, G, 1.15, S, 0.8)
    return img
def scene_sv_boons():   # face to face: the granted boons as lights (eyes, crown, brothers) rising between Yama and Savitri
    G = 1300; S = (6, 4, 6); img = sky((34, 20, 44), (12, 6, 12), stars=120)
    for k, (x, y) in enumerate(((300, 700), (480, 600), (660, 700))): img = add_glow(img, x, y, 90, (120, 84, 34))
    img = yama(img, 830, G, 1.2, noose=False); d = ImageDraw.Draw(img); d.rectangle((0, G, W, H), fill=S); Y = (255, 214, 120)
    d.polygon([(250, 700), (300, 668), (350, 700), (300, 732)], outline=Y, width=7); d.ellipse((284, 684, 316, 716), fill=Y)   # eyesight
    d.polygon([(436, 632), (428, 568), (458, 596), (480, 552), (502, 596), (532, 568), (524, 632)], fill=Y)   # the kingdom
    for k in range(5): person(d, 616 + k * 22, 736, 0.2, 1, 0, Y)   # a hundred sons
    woman(d, 290, G, 1.25, S)
    return img
def scene_sv_caught():   # the fourth boon: a hundred small lights around Savitri, Yama still
    G = 1300; S = (6, 4, 6); img = sky((60, 34, 30), (16, 8, 8), stars=0); img = add_glow(img, 330, 900, 300, (130, 84, 30))
    img = yama(img, 800, G, 1.3, noose=False); d = ImageDraw.Draw(img); d.rectangle((0, G, W, H), fill=S)
    for k in range(100):
        a = math.pi * (1.02 + 0.96 * (k % 20) / 19); r = 250 + (k // 20) * 42; x, y = 330 + math.cos(a) * r, 1000 + math.sin(a) * r
        if 20 < x < 640: d.ellipse((x - 7, y - 7, x + 7, y + 7), fill=(255, 220, 130))
    woman(d, 330, G, 1.35, S)
    return img
def scene_sv_free():   # the noose is untied: Yama's open noose, the small light flies free
    G = 1300; S = (6, 4, 6); img = sky((90, 50, 40), (200, 120, 60), stars=0)
    img = yama(img, 790, G, 1.3, noose=False); d = ImageDraw.Draw(img); d.rectangle((0, G, W, H), fill=S)
    d.line((742, G - 440, 640, G - 330), fill=(26, 8, 10), width=30)
    d.line([(640 - 14 * math.sin(i / 3), G - 330 + i * 9) for i in range(32)], fill=(222, 176, 90), width=9)   # open rope hanging straight
    for k in range(12): t = k / 11; r = 5 + 5 * t; x, y = 620 - 230 * t, 950 - 220 * math.sin(t * 2.2); d.ellipse((x - r, y - r, x + r, y + r), fill=(255, 224, 150))
    img = add_glow(img, 390, 770, 90, (240, 190, 110)); d = ImageDraw.Draw(img); person(d, 390, 806, 0.24, 1, 0, (255, 246, 214), arm_up=True)
    woman(d, 250, G, 1.25, S)
    return img
def scene_sv_wake():   # night path home: Satyavan alive, walking beside Savitri towards the ashram lamp
    G = 1300; S = (4, 4, 6); img = moon(sky((24, 26, 52), (8, 8, 16), stars=160), 780, 640, 62); img = add_glow(img, 480, 1100, 280, (74, 66, 80)); d = ImageDraw.Draw(img)
    d.rectangle((0, G, W, H), fill=S); d.polygon([(380, G), (640, G), (1000, H), (100, H)], fill=(18, 17, 24))
    for x, h in ((60, 980), (190, 700), (960, 900)): tree(d, x, G, h, S)
    person(d, 430, G + 30, 1.25, 1, 0.5, S); woman(d, 580, G + 30, 1.2, S, 0.6)
    hut(d, 850, G + 6, 170, S); d.rectangle((830, G - 60, 870, G), fill=(230, 150, 60))
    return img
# ---------- ललितादित्य मुक्तापीड (Bharat reel 18) ----------
def peaks(d, base, col, cap=(220, 226, 236), seed=0):   # a Himalayan range with snow caps
    rnd = random.Random(seed); xs = list(range(-100, W + 200, 180))
    for x in xs:
        h = rnd.randint(300, 520); w = rnd.randint(200, 300)
        d.polygon([(x - w, base), (x, base - h), (x + w, base)], fill=col)
        d.polygon([(x - w * 0.28, base - h * 0.72), (x, base - h), (x + w * 0.28, base - h * 0.72), (x + w * 0.1, base - h * 0.78), (x - w * 0.08, base - h * 0.7)], fill=cap)
def rider(d, x, G, s, side, col, banner=None, crown=True):   # a king on horseback, crown, optional banner
    horse(d, x, G, s, side, col)
    hx = x - side * 10 * s; sy = G - 170 * s; hy = sy - 230 * s   # seated: saddle line, head top
    d.polygon([(hx - 30 * s, sy), (hx + 30 * s, sy), (hx + 28 * s, hy + 60 * s), (hx - 28 * s, hy + 60 * s)], fill=col)   # torso
    d.ellipse((hx - 20 * s, hy + 6 * s, hx + 20 * s, hy + 52 * s), fill=col)   # head
    d.line([(hx, sy - 10 * s), (hx + side * 30 * s, sy + 50 * s), (hx + side * 16 * s, sy + 105 * s)], fill=col, width=int(20 * s) + 1, joint="curve")   # leg down the flank
    d.line([(hx + side * 20 * s, hy + 80 * s), (hx + side * 70 * s, sy - 40 * s)], fill=col, width=int(14 * s) + 1)   # arm to the reins
    if crown: d.polygon([(hx - 20 * s, hy + 6 * s), (hx - 24 * s, hy - 26 * s), (hx - 8 * s, hy - 10 * s), (hx, hy - 34 * s), (hx + 8 * s, hy - 10 * s), (hx + 24 * s, hy - 26 * s), (hx + 20 * s, hy + 6 * s)], fill=col)
    if banner:
        px = x + side * 60 * s; d.line((px, G - 160 * s, px, G - 620 * s), fill=col, width=int(10 * s) + 1)
        d.polygon([(px, G - 620 * s), (px + side * 150 * s, G - 585 * s), (px, G - 540 * s)], fill=banner)
def scene_lal_valley():   # dawn over the Kashmir valley: snow peaks, a crowned king on horseback on a ridge
    img = sky((70, 80, 120), (220, 140, 90), stars=0); img = add_glow(img, 700, 900, 260, (140, 90, 40)); d = ImageDraw.Draw(img)
    peaks(d, 1060, (60, 62, 90), seed=3); d.polygon([(0, 1120), (300, 1060), (700, 1110), (W, 1050), (W, H), (0, H)], fill=(40, 40, 52))
    d.rectangle((0, 1140, W, 1175), fill=(110, 120, 150))   # lake in the valley
    S = (10, 8, 12); G = 1360
    d.polygon([(0, G - 40), (400, G - 120), (800, G - 80), (W, G - 30), (W, H), (0, H)], fill=S)
    for x in (80, 990): tree(d, x, G - 60, 380, S)
    rider(d, 520, G - 105, 1.15, 1, S, banner=(150, 40, 30))
    return img
def scene_lal_victory():   # dusk battlefield: the Kashmir king on horseback, a defeated king kneeling, banners
    img = sky((150, 70, 32), (40, 16, 10), stars=0); img = add_glow(img, 540, 860, 300, (130, 70, 25)); d = ImageDraw.Draw(img)
    d.ellipse((440, 760, 640, 960), fill=(240, 160, 80)); S = (12, 6, 4); G = 1320
    d.rectangle((0, G, W, H), fill=S)
    for x in range(40, W, 120): d.line((x, G, x + 10, G - 260 - (x % 3) * 40), fill=(30, 14, 8), width=6)   # spears of the far army
    rider(d, 330, G, 1.3, 1, S, banner=(150, 40, 30))
    kneeling(d, 760, G + 10, 1.25, S, bow=0.45)
    d.line((640, G - 10, 860, G - 40), fill=S, width=10)   # a sword laid down
    return img
def scene_lal_envoy():   # 733: an envoy's caravan crossing a mountain pass towards a gate with curved roofs
    img = sky((120, 90, 80), (230, 170, 110), stars=0); d = ImageDraw.Draw(img)
    peaks(d, 1000, (90, 80, 96), seed=7); S = (16, 10, 10); G = 1330
    d.polygon([(0, 1150), (W, 1000), (W, H), (0, H)], fill=(50, 34, 30))
    d.rectangle((700, 700, 1000, 1010), fill=S)   # the gate tower
    for k, (y, w) in enumerate(((700, 220), (600, 180))):   # two curved roofs
        d.polygon([(850 - w, y + 20), (850 - w + 40, y - 10), (850 + w - 40, y - 10), (850 + w, y + 20), (850 + w - 20, y + 30), (850 - w + 20, y + 30)], fill=S)
        if k == 1: d.rectangle((760, 630, 940, 700), fill=S)
    d.rounded_rectangle((800, 880, 900, 1010), radius=50, fill=(240, 200, 130))
    for k, x in enumerate((140, 330, 520)):
        yy = 1150 - x * 150 / W + 30
        (horse if k != 1 else camel)(d, x, yy, 0.5, 1, S)
    person(d, 60, 1200, 0.6, 1, 0.5, S)
    d.rectangle((0, G, W, H), fill=S)
    return img
def scene_martand():   # Martand today: the ruined sun temple on its plateau, colonnade walls, snow peaks behind, the sun
    img = sky((90, 110, 160), (230, 180, 120), stars=0); img = add_glow(img, 540, 520, 220, (160, 120, 60)); d = ImageDraw.Draw(img)
    d.ellipse((480, 460, 600, 580), fill=(255, 226, 150))
    peaks(d, 980, (110, 116, 150), seed=11); S = (60, 46, 36); G = 1280
    d.rectangle((0, 980, W, H), fill=(80, 90, 60)); d.rectangle((0, G, W, H), fill=(50, 56, 38))
    for x in range(60, W - 40, 64):   # the courtyard colonnade, broken to different heights
        h = 120 + (x * 37) % 90; d.rectangle((x, G - h, x + 40, G), fill=S); d.rectangle((x - 6, G - h - 14, x + 46, G - h), fill=S)
    d.polygon([(380, G), (380, G - 340), (440, G - 400), (640, G - 400), (700, G - 340), (700, G)], fill=(70, 54, 42))   # central shrine, roof gone
    d.polygon([(470, G), (470, G - 230), (540, G - 300), (610, G - 230), (610, G)], fill=(26, 20, 16))   # trefoil doorway
    for x in (360, 720): d.rectangle((x - 10, G - 260, x + 30, G), fill=(64, 50, 40))
    return img
def scene_parihasapura():   # the new capital Parihasapura at golden hour: temples, palace, a tall pillar with Garuda on top
    img = sky((200, 130, 60), (80, 40, 20), stars=0); img = add_glow(img, 540, 800, 360, (150, 100, 30)); d = ImageDraw.Draw(img)
    S = (24, 12, 6); G = 1320
    peaks(d, 1000, (110, 70, 50), cap=(240, 210, 170), seed=5)
    d.rectangle((0, 1000, W, H), fill=(60, 32, 16))
    for x, h in ((140, 360), (330, 460), (760, 420), (940, 320)):   # pyramid-roofed Kashmiri temples
        d.rectangle((x - 70, G - h * 0.5, x + 70, G), fill=S); d.polygon([(x - 100, G - h * 0.5), (x, G - h), (x + 100, G - h * 0.5)], fill=S)
        d.polygon([(x - 70, G - h * 0.72), (x, G - h * 1.12), (x + 70, G - h * 0.72)], fill=S)
    d.rectangle((520, 560, 560, G), fill=(200, 150, 60))   # the pillar
    d.ellipse((500, 470, 580, 560), fill=(230, 180, 70)); d.polygon([(540, 500), (430, 450), (500, 520)], fill=(230, 180, 70)); d.polygon([(540, 500), (650, 450), (580, 520)], fill=(230, 180, 70))   # Garuda, wings spread
    img = add_glow(img, 540, 520, 110, (120, 90, 30)); d = ImageDraw.Draw(img)
    d.rectangle((0, G, W, H), fill=S)
    return img
def scene_lal_messenger():   # a lone messenger rides back out of the snowy mountains; the army is gone
    img = sky((60, 66, 86), (140, 140, 156), stars=0); d = ImageDraw.Draw(img)
    peaks(d, 1050, (90, 96, 120), seed=13); S = (14, 14, 20); G = 1330
    d.polygon([(0, 1100), (W, 1040), (W, H), (0, H)], fill=(190, 196, 210))   # snowfield
    d.polygon([(560, 1060), (620, 1060), (900, G), (300, G)], fill=(160, 166, 184))   # the road down
    rider(d, 600, G - 30, 0.9, -1, S, crown=False)
    for k in range(60): x = (k * 173) % W; y = (k * 311) % 1300; d.ellipse((x - 4, y - 4, x + 4, y + 4), fill=(230, 234, 240))
    d.rectangle((0, G, W, H), fill=(170, 176, 192))
    return img
def scene_lal_three():   # the three accounts: a blizzard; a banner going on, a riderless horse in the snow, a far glow of fire
    img = sky((40, 44, 60), (110, 112, 130), stars=0); d = ImageDraw.Draw(img)
    peaks(d, 1050, (70, 74, 96), seed=17); G = 1330; S = (12, 12, 18)
    d.rectangle((0, 1050, W, H), fill=(180, 184, 200))
    img = add_glow(img, 880, 1060, 130, (170, 70, 20)); d = ImageDraw.Draw(img)
    d.polygon([(840, 1100), (880, 990), (920, 1100)], fill=(240, 150, 60))   # a distant fire
    d.line((200, G - 40, 200, G - 520), fill=S, width=10); d.polygon([(200, G - 520), (350, G - 480), (200, G - 440)], fill=(140, 40, 30))   # banner going on
    person(d, 160, G - 40, 1.0, 1, 0.6, S)
    horse(d, 560, G - 10, 0.85, -1, S)   # riderless horse
    for k in range(140): x = (k * 197) % W; y = (k * 263) % H; r = 3 + k % 4; d.ellipse((x - r, y - r, x + r, y + r), fill=(236, 238, 244))
    d.text((200, 900), "?", fill=(240, 240, 250), font=_font(110, "Noto Sans:bold"), anchor="mm")
    d.text((560, 940), "?", fill=(240, 240, 250), font=_font(110, "Noto Sans:bold"), anchor="mm")
    d.text((880, 880), "?", fill=(240, 240, 250), font=_font(110, "Noto Sans:bold"), anchor="mm")
    return img
# ---------- ऋषि दधीचि और वज्र (Bharat reel 19) ----------
def vajra(d, cx, cy, s, col=(255, 214, 120), core=(255, 245, 210)):   # the vajra: a central grip with two pronged heads, upright
    d.rounded_rectangle((cx - 22 * s, cy - 70 * s, cx + 22 * s, cy + 70 * s), radius=int(14 * s), fill=col)
    for sg in (-1, 1):
        by = cy + sg * 70 * s; ty = cy + sg * 250 * s
        d.ellipse((cx - 40 * s, by - 26 * s, cx + 40 * s, by + 26 * s), fill=col)
        d.polygon([(cx - 26 * s, by), (cx, ty), (cx + 26 * s, by)], fill=core)   # central prong
        for k in (-1, 1):
            d.line([(cx + k * 30 * s, by), (cx + k * 92 * s, by + sg * 100 * s), (cx + k * 30 * s, ty - sg * 34 * s)], fill=col, width=int(16 * s) + 1, joint="curve")
def scene_vritra():   # Vritra as a vast dark shape over the mountains, two red eyes; the small gods running away below
    img = sky((70, 20, 18), (20, 6, 6), stars=0); img = add_glow(img, 540, 620, 380, (90, 20, 14)); d = ImageDraw.Draw(img)
    S = (10, 3, 3); G = 1330
    d.ellipse((140, 300, 940, 1300), fill=(18, 5, 5)); d.polygon([(60, 1330), (240, 700), (840, 700), (1020, 1330)], fill=(18, 5, 5))   # the huge form
    for x in (420, 660): img = add_glow(img, x, 640, 60, (200, 40, 20))
    d = ImageDraw.Draw(img)
    for x in (420, 660): d.ellipse((x - 26, 626, x + 26, 654), fill=(255, 90, 50))   # eyes
    peaks(d, 1200, (26, 8, 8), cap=(60, 20, 18), seed=5)
    d.rectangle((0, G, W, H), fill=S)
    img = add_glow(img, 540, G - 60, 420, (90, 40, 20)); d = ImageDraw.Draw(img)
    for x, lg in ((200, 0.6), (330, -0.5), (720, 0.5), (860, -0.6)):
        d.ellipse((x - 34, G - 268, x + 34, G - 200), outline=(220, 170, 80), width=4)   # a thin halo behind each god's head
        person(d, x, G, 0.75, -1 if x < 540 else 1, lg, S)   # the gods running away
    return img
def scene_brahma():   # the gods kneel before a great lotus of light (Brahma shown only as radiance)
    img = sky((40, 26, 50), (10, 6, 14), stars=80); img = add_glow(img, 540, 700, 330, (190, 140, 70)); d = ImageDraw.Draw(img)
    for k in range(9):   # pointed lotus petals fanning upward from the heart
        a = math.radians(-180 + k * 22.5); tx, ty = 540 + math.cos(a) * 300, 900 + math.sin(a) * 300
        px, py = -math.sin(a) * 62, math.cos(a) * 62
        d.polygon([(540 + px, 900 + py), (tx, ty), (540 - px, 900 - py)], fill=(240, 190, 120) if k % 2 else (250, 210, 140))
    d.ellipse((440, 820, 640, 960), fill=(255, 226, 160))   # lotus heart
    img = add_glow(img, 540, 700, 140, (120, 100, 60)); d = ImageDraw.Draw(img)
    S = (8, 5, 10); G = 1330; d.rectangle((0, G, W, H), fill=S)
    for x, b in ((160, 0.5), (330, 0.6), (760, 0.6), (930, 0.5)): kneeling(d, x, G, 1.05, S, bow=b)
    return img
def scene_dadhichi():   # night: the rishi seated in meditation by the river; a column of light rising from him
    img = moon(sky((18, 14, 34), (6, 4, 10), stars=140), 820, 360, 54); d = ImageDraw.Draw(img)
    G = 1300; S = (6, 4, 8)
    d.rectangle((0, G - 70, W, G), fill=(30, 30, 52))   # the Saraswati
    for k in range(5): d.line((200 + k * 40, G - 60 + k * 12, 880 - k * 40, G - 60 + k * 12), fill=(120, 120, 160), width=3)
    img = add_glow(img, 540, 760, 260, (150, 120, 70)); d = ImageDraw.Draw(img)
    for k in range(6): d.line((540 + (k - 2.5) * 22, 1080, 540 + (k - 2.5) * 50, 300), fill=(200, 170, 110), width=3)   # rays rising
    d.rectangle((0, G, W, H), fill=S)
    kneeling(d, 530, G + 10, 1.4, S, bow=0.0)
    for x in (110, 970): tree(d, x, G, 700, S)
    hut(d, 830, G, 200, S)
    return img
def scene_forge():   # Tvashtri's forge: a fire, an anvil, sparks, and the new glowing vajra held up
    img = sky((50, 22, 12), (12, 6, 4), stars=0); d = ImageDraw.Draw(img); G = 1320; S = (8, 4, 3)
    img, d = yagna_fire(img, d, 270, G, 0.8)
    img = add_glow(img, 640, 720, 300, (180, 120, 40)); d = ImageDraw.Draw(img)
    vajra(d, 640, 720, 1.0)
    d.rectangle((0, G, W, H), fill=S)
    d.polygon([(500, G), (540, G - 120), (760, G - 120), (800, G)], fill=S); d.rectangle((470, G - 170, 830, G - 120), fill=S)   # anvil
    person(d, 900, G, 1.05, -1, 0, S, arm_up=True)   # the artificer raising it
    for k in range(40): x = 640 + ((k * 97) % 400) - 200; y = 900 + ((k * 61) % 300) - 150; d.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(255, 200, 100))
    return img
def scene_strike():   # storm: Indra on a ridge hurls the vajra, a bolt of light strikes the dark form
    img = sky((30, 26, 48), (10, 8, 16), stars=0); d = ImageDraw.Draw(img); S = (6, 5, 10); G = 1340
    img = add_glow(img, 600, 650, 300, (150, 140, 200)); d = ImageDraw.Draw(img)
    d.ellipse((560, 300, 1080, 1060), fill=(16, 6, 8)); d.polygon([(480, 1250), (600, 800), (1040, 800), (1120, 1250)], fill=(16, 6, 8))   # Vritra
    for x in (740, 900): d.ellipse((x - 22, 560, x + 22, 584), fill=(255, 90, 50))   # his red eyes
    pts = [(300, 900), (420, 760), (390, 700), (560, 640), (530, 600), (700, 660)]
    d.line(pts, fill=(230, 230, 255), width=16, joint="curve"); d.line(pts, fill=(255, 255, 255), width=6)
    vajra(d, 700, 660, 0.4, (255, 230, 160), (255, 255, 240))
    d.polygon([(0, G - 140), (420, G - 220), (620, G - 60), (W, G), (W, H), (0, H)], fill=S)
    person(d, 280, G - 190, 1.1, 1, 0.3, S, arm_up=True)
    ht = G - 190 - 363; d.polygon([(258, ht + 10), (262, ht - 14), (270, ht - 2), (280, ht - 30), (290, ht - 2), (298, ht - 14), (302, ht + 10)], fill=(200, 150, 60))   # Indra's golden crown
    return img
def scene_hide_sea():   # night: the Kalakeyas sink into a dark sea; on the shore, an ashram with small lamps
    img = moon(sky((10, 14, 30), (4, 6, 12), stars=150), 260, 420, 46); d = ImageDraw.Draw(img)
    hz = 900; S = (4, 5, 8)
    d.rectangle((0, hz, W, H), fill=(12, 20, 36))
    for k in range(16): yy = hz + 20 + k * 30; d.line((20 + (k * 71) % 200, yy, 1060 - (k * 43) % 200, yy), fill=(40, 60, 90), width=2)
    for x, y in ((560, 1250), (720, 1190), (850, 1290)):
        c = y - 194; d = person_in_water(img, x, y, 0.8, c, (8, 8, 14)); d.ellipse((x - 8, y - 252, x + 4, y - 242), fill=(200, 50, 30))   # dark heads going under, a red eye-glint
        d.arc((x - 70, c - 8, x + 70, c + 18), 0, 180, fill=(90, 110, 140), width=3)
    d.polygon([(0, 1360), (0, 1220), (380, 1260), (560, 1340), (W, 1420), (W, H), (0, H)], fill=S)
    hut(d, 170, 1250, 180, S); kneeling(d, 330, 1290, 0.8, S, bow=0.2)
    for x in (120, 230): img = add_glow(img, x, 1180, 40, (140, 90, 30))
    return img
# ---- Dastak Series 8: श्मशान वाली चाय (Bhola's tea stall outside the cremation ground); hiragana keys ----
def pyre(img, cx, base, s=1.0, glow=True):   # a burning pyre: stacked logs, flames, rising smoke
    d = ImageDraw.Draw(img)
    for k in range(4): d.rectangle((cx - 90 * s + k * 6 * s, base - 22 * s * (k + 1), cx + 90 * s - k * 6 * s, base - 22 * s * k), fill=(20, 10, 6))
    if glow: img = add_glow(img, cx, base - 120 * s, 230 * s, (150, 70, 20)); d = ImageDraw.Draw(img)
    for k in range(7):
        fx = cx - 70 * s + k * 23 * s; fh = (90 + 60 * math.sin(k * 1.7)) * s
        d.polygon([(fx - 16 * s, base - 88 * s), (fx + 16 * s, base - 88 * s), (fx + 3 * s, base - 88 * s - fh)], fill=(255, 150 + k * 10, 50))
    for k in range(5): d.ellipse((cx - 50 * s + k * 18 * s, base - 300 * s - k * 70 * s, cx + 30 * s + k * 26 * s, base - 240 * s - k * 70 * s), fill=(34, 30, 32))
    return img
def stall_bg(sepia=False):   # night by the river: the tea stall in front, the cremation ghat with a pyre behind
    img = sky((10, 12, 26), (4, 4, 8), stars=120)
    img = moon(img, 820, 330, 60); d = ImageDraw.Draw(img)
    d.rectangle((0, 820, W, 900), fill=(14, 18, 26))   # the river
    for k in range(8): d.line((60 + k * 130, 850 + (k % 3) * 14, 120 + k * 130, 850 + (k % 3) * 14), fill=(40, 46, 60), width=3)
    d.rectangle((0, 900, W, H), fill=(10, 8, 7))   # ghat steps / ground
    for k in range(4): d.line((0, 910 + k * 26, W, 910 + k * 26), fill=(20, 16, 13), width=4)
    img = pyre(img, 820, 960, 0.8); d = ImageDraw.Draw(img)
    tree(d, 120, 960, 520, (4, 3, 3))
    # the stall: tin roof on two bamboo poles, counter, a bulb, a stove with a kettle
    S = (5, 4, 3)
    d.polygon([(180, 760), (900, 760), (960, 840), (120, 840)], fill=(30, 28, 30))
    d.line((200, 840, 200, 1300), fill=S, width=18); d.line((880, 840, 880, 1300), fill=S, width=18)
    d.rectangle((230, 1060, 850, 1300), fill=(40, 26, 16)); d.rectangle((230, 1050, 850, 1075), fill=(60, 40, 22))
    for k in range(5): d.ellipse((300 + k * 46, 1018, 334 + k * 46, 1052), fill=(150, 80, 40))   # kulhads on the counter
    d.rectangle((640, 990, 760, 1050), fill=(20, 16, 14)); d.ellipse((660, 930, 740, 1000), fill=(70, 60, 50)); d.line((740, 955, 790, 935), fill=(70, 60, 50), width=10)   # stove + kettle
    d.ellipse((560, 836, 580, 870), fill=(255, 220, 140)); d.line((570, 840, 570, 800), fill=S, width=3)   # bulb
    d.ellipse((480, 880, 560, 960), fill=S); d.polygon([(450, 960), (590, 960), (610, 1060), (430, 1060)], fill=S)   # Bhola behind the counter
    d.rectangle((40, 1240, 160, 1260), fill=S); d.line((55, 1260, 55, 1300), fill=S, width=10); d.line((145, 1260, 145, 1300), fill=S, width=10)   # bench
    img = add_glow(img, 570, 860, 260, (110, 80, 36))
    if sepia:
        a = np.asarray(img, np.float32).mean(2, keepdims=True); img = Image.fromarray(np.clip(a * np.array([1.15, 0.95, 0.7]) + 10, 0, 255).astype(np.uint8))
    return img
def scene_stall(): return stall_bg()
def scene_stall_1971():   # the same stall long ago, sepia: no bulb, an overturned kulhad on the counter, nobody there
    img = Image.fromarray(np.full((H, W, 3), (8, 6, 4), np.uint8)); p = stall_bg(sepia=True).crop((60, 700, 1020, 1340))
    d = ImageDraw.Draw(p); d.rectangle((370, 140, 520, 360), fill=(50, 40, 28))   # Bhola gone: wipe him out with the wall colour
    d.ellipse((300, 330, 340, 360), fill=(90, 70, 44))
    p = p.rotate(-2, expand=True, resample=Image.BICUBIC, fillcolor=(8, 6, 4))
    img.paste(p, ((W - p.width) // 2, 560)); d = ImageDraw.Draw(img)
    d.rectangle(((W - p.width) // 2, 560, (W + p.width) // 2, 560 + p.height), outline=(200, 186, 150), width=10)
    d.text((540, 470), "1971", fill=(210, 190, 140), font=_font(96), anchor="mm")
    return add_glow(img, 540, 880, 420, (40, 30, 16))
def scene_old_man():   # the last bench: an old man in a white dhoti sits stiff, an untouched kulhad of tea beside him (steam per frame)
    img = sky((14, 12, 20), (4, 3, 4), stars=40); d = ImageDraw.Draw(img)
    d.rectangle((0, 1180, W, H), fill=(10, 8, 7)); img = pyre(img, 930, 1000, 0.6); d = ImageDraw.Draw(img)
    d.polygon([(0, 520), (W, 520), (W, 560), (0, 590)], fill=(30, 28, 30))   # edge of the tin roof
    img = add_glow(img, 160, 560, 300, (100, 72, 34)); d = ImageDraw.Draw(img)
    d.rectangle((180, 1120, 900, 1150), fill=(30, 20, 12)); d.line((210, 1150, 210, 1260), fill=(20, 14, 8), width=16); d.line((870, 1150, 870, 1260), fill=(20, 14, 8), width=16)
    W2 = (176, 172, 160); cx = 450
    d.ellipse((cx - 50, 640, cx + 50, 750), fill=(28, 24, 22)); d.ellipse((cx - 54, 630, cx + 54, 690), fill=(150, 146, 136))   # white hair
    d.polygon([(cx - 85, 750), (cx + 85, 750), (cx + 95, 1000), (cx - 95, 1000)], fill=W2)   # white kurta/shawl
    d.polygon([(cx - 95, 1000), (cx + 130, 1000), (cx + 140, 1125), (cx - 105, 1125)], fill=(160, 156, 146))   # lap / dhoti
    d.line((cx + 120, 1125, cx + 125, 1250), fill=(160, 156, 146), width=34); d.line((cx + 40, 1125, cx + 40, 1250), fill=(160, 156, 146), width=34)
    for ex in (cx - 18, cx + 18): d.ellipse((ex - 7, 690, ex + 7, 700), fill=(220, 220, 210))
    d.polygon([(700, 1060), (760, 1060), (750, 1120), (710, 1120)], fill=(150, 80, 40))   # the kulhad
    return add_glow(img, cx, 860, 230, (30, 30, 34))
def scene_coin():   # close-up on the counter: a worn aluminium one-paisa coin dated 1971 under the bulb
    img = Image.fromarray(np.full((H, W, 3), (34, 22, 12), np.uint8)); d = ImageDraw.Draw(img)
    for k in range(0, H, 34): d.line((0, k, W, k + 18), fill=(44, 30, 17), width=6)   # wood grain
    img = add_glow(img, 540, 820, 480, (70, 52, 26)); d = ImageDraw.Draw(img)
    d.rounded_rectangle((300, 560, 780, 1040), radius=110, fill=(150, 150, 146), outline=(110, 110, 106), width=12)
    d.rounded_rectangle((340, 600, 740, 1000), radius=80, outline=(175, 175, 170), width=5)
    d.text((540, 740), "1", fill=(90, 90, 88), font=_font(230), anchor="mm")
    d.text((540, 900), "1971", fill=(90, 90, 88), font=_font(92), anchor="mm")
    d.ellipse((610, 620, 680, 650), fill=(200, 200, 196))   # shine
    for k in range(9): x = 240 + (k * 83) % 600; y = 1080 + (k * 37) % 90; d.ellipse((x, y, x + 14, y + 8), fill=(90, 86, 84))   # ash flecks
    return img
def scene_ash_steps():   # night: grey ash footprints lead from the stall across the ground straight to a burning pyre
    img = sky((12, 12, 24), (4, 4, 6), stars=80); d = ImageDraw.Draw(img)
    d.rectangle((0, 820, W, H), fill=(12, 10, 9)); img = pyre(img, 560, 900, 0.9); d = ImageDraw.Draw(img)
    for k in range(12):   # footprints get smaller towards the pyre
        t = k / 11; y = 1330 - 400 * t; s = 1.0 - 0.6 * t; x = 540 + (34 if k % 2 else -34) * s
        d.ellipse((x - 18 * s, y - 40 * s, x + 18 * s, y), fill=(120, 116, 110)); d.ellipse((x - 14 * s, y - 62 * s, x + 14 * s, y - 44 * s), fill=(120, 116, 110))
    S = (3, 2, 2); d.ellipse((140, 960, 210, 1035), fill=S); d.polygon([(115, 1035), (235, 1035), (250, 1300), (100, 1300)], fill=S)   # Bhola watching
    return img
def scene_galla():   # the open tin cash box: a heap of identical old coins glinting
    img = Image.fromarray(np.full((H, W, 3), (14, 10, 7), np.uint8)); img = add_glow(img, 540, 820, 500, (70, 50, 24)); d = ImageDraw.Draw(img)
    d.polygon([(180, 620), (900, 620), (960, 1180), (120, 1180)], fill=(60, 56, 52)); d.polygon([(220, 660), (860, 660), (900, 1130), (180, 1130)], fill=(26, 24, 22))
    d.polygon([(180, 620), (900, 620), (860, 420), (220, 420)], fill=(76, 72, 66))   # open lid
    rnd = random.Random(29)
    for k in range(29):
        x = rnd.randint(240, 800); y = rnd.randint(760, 1080)
        d.rounded_rectangle((x, y, x + 74, y + 74), radius=18, fill=(140 + rnd.randint(-10, 10),) * 3, outline=(100, 100, 96), width=4)
    return img
def scene_chacha():   # old uncle Girdhari by a lantern, coins in his trembling open palm; Bhola beside him
    img = Image.fromarray(np.full((H, W, 3), (16, 11, 7), np.uint8)); img = add_glow(img, 300, 1000, 420, (90, 60, 26)); d = ImageDraw.Draw(img)
    d.rectangle((0, 1250, W, H), fill=(8, 6, 4))
    d.rectangle((270, 1150, 330, 1250), fill=(40, 30, 20)); d.ellipse((282, 1170, 318, 1210), fill=(255, 200, 110))   # lantern
    S = (4, 3, 2); cx = 560
    d.ellipse((cx - 55, 640, cx + 55, 760), fill=S); d.ellipse((cx - 60, 628, cx + 60, 690), fill=(120, 116, 108))   # chacha: white hair
    d.polygon([(cx - 90, 760), (cx + 90, 760), (cx + 120, 1250), (cx - 120, 1250)], fill=S)
    d.line((cx - 70, 820, cx - 160, 980), fill=S, width=30); d.ellipse((cx - 220, 960, cx - 120, 1010), fill=(150, 110, 76))   # open palm
    for k in range(3): d.rounded_rectangle((cx - 210 + k * 26, 948 - k * 6, cx - 182 + k * 26, 976 - k * 6), radius=6, fill=(170, 170, 164))
    d.ellipse((830, 760, 920, 860), fill=S); d.polygon([(800, 860), (950, 860), (980, 1250), (770, 1250)], fill=S)   # Bhola
    return img
def scene_grip_hand():   # Girdhari grips Bhola's wrist, faces close in the lantern light
    img = Image.fromarray(np.full((H, W, 3), (14, 10, 6), np.uint8)); img = add_glow(img, 540, 950, 360, (100, 64, 28)); d = ImageDraw.Draw(img)
    S = (4, 3, 2)
    d.ellipse((190, 600, 320, 740), fill=S); d.ellipse((184, 586, 326, 660), fill=(120, 116, 108)); d.polygon([(150, 740), (360, 740), (400, 1300), (110, 1300)], fill=S)   # chacha (left)
    d.ellipse((760, 620, 880, 750), fill=S); d.polygon([(720, 750), (920, 750), (960, 1300), (690, 1300)], fill=S)   # Bhola (right)
    d.line((330, 860, 560, 950), fill=S, width=34); d.line((740, 880, 560, 960), fill=S, width=30)
    d.ellipse((520, 915, 610, 995), fill=(10, 7, 5))   # the grip
    return img
def scene_shutter():   # inside the closed stall: the metal shutter down, a bulb, cold light from outside under it
    img = Image.fromarray(np.full((H, W, 3), (14, 12, 10), np.uint8)); d = ImageDraw.Draw(img)
    d.rectangle((120, 300, 960, 1080), fill=(56, 54, 52))
    for k in range(300, 1080, 34): d.line((120, k, 960, k), fill=(36, 34, 32), width=8)
    d.rectangle((120, 1072, 960, 1086), fill=(150, 150, 170))
    d.polygon([(120, 1086), (960, 1086), (W, 1400), (0, 1400)], fill=(18, 15, 13)); d.rectangle((0, 1400, W, H), fill=(18, 15, 13))   # floor
    d.ellipse((520, 190, 560, 240), fill=(255, 220, 140))
    return add_glow(add_glow(img, 540, 215, 300, (80, 60, 30)), 540, 1090, 200, (30, 30, 44))
def scene_hand_coin(): return scene_shutter()
def scene_ash_words():   # dawn: shutter half up, on the ground outside grey ash letters "चाय ठंडी हो रही है"
    img = sky((70, 70, 84), (24, 22, 24), stars=0); d = ImageDraw.Draw(img)
    d.rectangle((0, 700, W, H), fill=(40, 36, 32))
    d.rectangle((120, 300, 960, 560), fill=(70, 68, 66))
    for k in range(300, 560, 34): d.line((120, k, 960, k), fill=(48, 46, 44), width=8)   # rolled-up shutter
    d.rectangle((120, 560, 960, 700), fill=(14, 10, 8))   # dark stall inside
    for k in range(40):
        x = 160 + (k * 97) % 780; y = 880 + (k * 53) % 420; d.ellipse((x, y, x + 10, y + 6), fill=(110, 106, 100))   # ash flecks
    d.text((540, 1010), "चाय ठंडी", fill=(150, 146, 140), font=_font(130, "Noto Sans Devanagari:bold"), anchor="mm")
    d.text((540, 1170), "हो रही है", fill=(150, 146, 140), font=_font(130, "Noto Sans Devanagari:bold"), anchor="mm")
    return add_glow(img, 540, 1080, 420, (24, 24, 26))
def scene_flood_1971():   # sepia, 1971: the flooded river at the ghat; a body under a white cloth on the steps, nobody near
    img = Image.fromarray(np.full((H, W, 3), (8, 6, 4), np.uint8)); p = sky((60, 56, 50), (30, 28, 24), stars=0).crop((60, 520, 1020, 1240)); d = ImageDraw.Draw(p)
    d.rectangle((0, 160, 960, 380), fill=(54, 50, 42))   # swollen river
    for k in range(14): d.arc((k * 80 - 40, 200 + (k % 3) * 40, k * 80 + 60, 240 + (k % 3) * 40), 200, 340, fill=(90, 84, 70), width=5)
    for k in range(6): d.rectangle((0, 380 + k * 56, 960, 436 + k * 56), fill=(46 - k * 3, 40 - k * 3, 32 - k * 3)); d.line((0, 380 + k * 56, 960, 380 + k * 56), fill=(70, 64, 52), width=4)   # ghat steps
    d.polygon([(330, 470), (640, 452), (660, 500), (320, 520)], fill=(200, 192, 170)); d.ellipse((300, 455, 370, 515), fill=(200, 192, 170))   # covered body
    tree(d, 840, 420, 360, (20, 18, 14))
    p = p.rotate(2, expand=True, resample=Image.BICUBIC, fillcolor=(8, 6, 4))
    img.paste(p, ((W - p.width) // 2, 560)); d = ImageDraw.Draw(img)
    d.rectangle(((W - p.width) // 2, 560, (W + p.width) // 2, 560 + p.height), outline=(200, 186, 150), width=10)
    d.text((540, 470), "1971", fill=(210, 190, 140), font=_font(96), anchor="mm")
    return add_glow(img, 540, 900, 420, (40, 30, 16))
def scene_galla30():   # the cash box again: now 30 coins, the new one on top glinting cold
    img = scene_galla(); d = ImageDraw.Draw(img)
    d.rounded_rectangle((500, 860, 590, 950), radius=22, fill=(205, 208, 214), outline=(150, 154, 160), width=5)
    img = add_glow(img, 545, 905, 120, (40, 44, 60)); d = ImageDraw.Draw(img)
    d.text((540, 300), "30", fill=(200, 200, 196), font=_font(150), anchor="mm")
    return img
def old_man_bench(drink=False, point=False):   # the old man on the stall bench; drinking the tea, or standing and pointing to the ghat
    img = sky((14, 12, 20), (4, 3, 4), stars=40); d = ImageDraw.Draw(img)
    d.rectangle((0, 1180, W, H), fill=(10, 8, 7))
    if point:   # far ghat: an unlit stack of pyre wood and a dark figure waiting beside it
        for k in range(4): d.rectangle((790 + k * 6, 1060 - 18 * (k + 1), 950 - k * 6, 1060 - 18 * k), fill=(26, 16, 10))
        img = add_glow(img, 900, 940, 230, (60, 62, 80)); d = ImageDraw.Draw(img)
        d.ellipse((945, 840, 1005, 905), fill=(2, 2, 2)); d.polygon([(930, 905), (1020, 905), (1030, 1062), (920, 1062)], fill=(2, 2, 2))   # Dadaji?
    else:
        img = pyre(img, 930, 1000, 0.6); d = ImageDraw.Draw(img)
    d.polygon([(0, 520), (W, 520), (W, 560), (0, 590)], fill=(30, 28, 30))
    img = add_glow(img, 160, 560, 300, (100, 72, 34)); d = ImageDraw.Draw(img)
    d.rectangle((180, 1120, 900, 1150), fill=(30, 20, 12)); d.line((210, 1150, 210, 1260), fill=(20, 14, 8), width=16); d.line((870, 1150, 870, 1260), fill=(20, 14, 8), width=16)
    W2 = (176, 172, 160); cx = 450
    if point:   # standing in front of the bench, arm stretched towards the ghat
        top = 520
        d.ellipse((cx - 50, top, cx + 50, top + 110), fill=(28, 24, 22)); d.ellipse((cx - 54, top - 10, cx + 54, top + 50), fill=(150, 146, 136))
        d.polygon([(cx - 85, top + 110), (cx + 85, top + 110), (cx + 100, top + 480), (cx - 100, top + 480)], fill=W2)
        d.polygon([(cx - 100, top + 480), (cx + 100, top + 480), (cx + 80, 1300), (cx - 80, 1300)], fill=(160, 156, 146))
        d.line((cx + 70, top + 160, 730, top + 250), fill=W2, width=36)   # pointing arm
        for ex in (cx - 18, cx + 18): d.ellipse((ex - 7, top + 50, ex + 7, top + 60), fill=(220, 220, 210))
        d.polygon([(250, 1080), (310, 1080), (300, 1120), (260, 1120)], fill=(150, 80, 40))   # the empty kulhad left on the bench
        return add_glow(img, cx, 800, 260, (30, 30, 34))
    d.ellipse((cx - 50, 640, cx + 50, 750), fill=(28, 24, 22)); d.ellipse((cx - 54, 630, cx + 54, 690), fill=(150, 146, 136))
    d.polygon([(cx - 85, 750), (cx + 85, 750), (cx + 95, 1000), (cx - 95, 1000)], fill=W2)
    d.polygon([(cx - 95, 1000), (cx + 130, 1000), (cx + 140, 1125), (cx - 105, 1125)], fill=(160, 156, 146))
    d.line((cx + 120, 1125, cx + 125, 1250), fill=(160, 156, 146), width=34); d.line((cx + 40, 1125, cx + 40, 1250), fill=(160, 156, 146), width=34)
    for ex in (cx - 18, cx + 18): d.ellipse((ex - 7, 690, ex + 7, 700), fill=(220, 220, 210))
    d.line((cx + 70, 800, cx + 60, 740), fill=W2, width=34)   # arm raised, kulhad at his lips
    d.polygon([(cx + 30, 690), (cx + 100, 690), (cx + 90, 750), (cx + 40, 750)], fill=(150, 80, 40))
    return add_glow(img, cx, 860, 230, (30, 30, 34))
def scene_old_man_drink(): return old_man_bench(drink=True)
def scene_old_man_point(): return old_man_bench(point=True)
# ---- Series 8 Part 3 (Dastak reel 24): the ghat, Dadaji by the unlit wood, the pyre, the new customer; hiragana keys ----
def wood_stack(d, cx, base, s=1.0, col=(30, 18, 10)):   # an unlit stack of pyre logs
    for k in range(5): d.rectangle((cx - 110 * s + k * 7 * s, base - 24 * s * (k + 1), cx + 110 * s - k * 7 * s, base - 24 * s * k), fill=col)
    for k in range(5): d.line((cx - 104 * s + k * 7 * s, base - 24 * s * k - 12 * s, cx + 104 * s - k * 7 * s, base - 24 * s * k - 12 * s), fill=(44, 28, 16), width=max(2, int(3 * s)))
def white_man(d, cx, top, s=1.0, W2=(176, 172, 160)):   # the old man in white, standing
    d.ellipse((cx - 40 * s, top, cx + 40 * s, top + 88 * s), fill=(28, 24, 22)); d.ellipse((cx - 44 * s, top - 8 * s, cx + 44 * s, top + 40 * s), fill=(150, 146, 136))
    d.polygon([(cx - 68 * s, top + 88 * s), (cx + 68 * s, top + 88 * s), (cx + 80 * s, top + 380 * s), (cx - 80 * s, top + 380 * s)], fill=W2)
    d.polygon([(cx - 80 * s, top + 380 * s), (cx + 80 * s, top + 380 * s), (cx + 64 * s, top + 640 * s), (cx - 64 * s, top + 640 * s)], fill=(160, 156, 146))
def scene_ghat_walk():   # night: ghat steps down to the river; the old man in white walks ahead, ash falling, Bhola follows with a lantern
    img = sky((10, 12, 26), (4, 4, 8), stars=110); img = moon(img, 220, 300, 50); d = ImageDraw.Draw(img)
    d.rectangle((0, 760, W, 880), fill=(14, 18, 26))
    for k in range(7): d.line((80 + k * 140, 800 + (k % 3) * 18, 140 + k * 140, 800 + (k % 3) * 18), fill=(40, 46, 60), width=3)
    for k in range(9): y = 880 + k * 60; d.rectangle((0, y, W, y + 60), fill=(18 - k, 15 - k, 13 - k)); d.line((0, y, W, y), fill=(34, 30, 26), width=4)   # steps
    wood_stack(d, 820, 900, 0.6)
    white_man(d, 560, 640, 0.55)
    for k in range(16): x = 520 + (k * 37) % 90; y = 1000 + k * 22; d.ellipse((x, y, x + 9, y + 6), fill=(120, 116, 110))   # ash trail
    S = (3, 2, 2); d.ellipse((150, 930, 230, 1015), fill=S); d.polygon([(120, 1015), (260, 1015), (280, 1300), (100, 1300)], fill=S)   # Bhola
    d.line((260, 1060, 300, 1120), fill=S, width=14); d.rectangle((285, 1120, 325, 1180), fill=(40, 30, 20)); d.ellipse((293, 1132, 317, 1164), fill=(255, 200, 110))
    return add_glow(add_glow(img, 305, 1150, 240, (100, 66, 28)), 560, 820, 160, (30, 30, 34))
def scene_dadaji():   # the unlit wood stack; Dadaji's dark figure stands beside it, head bowed; the old man in white on the left
    img = sky((12, 12, 24), (4, 4, 6), stars=70); d = ImageDraw.Draw(img)
    d.rectangle((0, 1100, W, H), fill=(12, 10, 9))
    img = add_glow(img, 640, 1000, 300, (50, 52, 70)); d = ImageDraw.Draw(img)
    wood_stack(d, 600, 1130, 1.2)
    cx = 860; S = (6, 6, 8)   # Dadaji: round glasses glint, head bowed
    d.ellipse((cx - 50, 640, cx + 50, 750), fill=S); d.polygon([(cx - 85, 745), (cx + 85, 745), (cx + 105, 1240), (cx - 105, 1240)], fill=S)
    for ex in (cx - 22, cx + 14): d.ellipse((ex, 712, ex + 18, 726), outline=(120, 124, 140), width=3)
    white_man(d, 230, 600, 0.95)
    for ex in (212, 248): d.ellipse((ex - 6, 650, ex + 6, 659), fill=(220, 220, 210))
    return add_glow(img, 230, 850, 220, (30, 30, 34))
def scene_wood_coins():   # close-up: thirty old coins laid on the unlit pyre logs, glinting cold
    img = Image.fromarray(np.full((H, W, 3), (10, 8, 8), np.uint8)); img = add_glow(img, 540, 900, 520, (54, 54, 70)); d = ImageDraw.Draw(img)
    for k in range(6):
        y = 1180 - k * 70; d.rounded_rectangle((90 + k * 20, y, 990 - k * 20, y + 62), radius=30, fill=(46 - k * 2, 30 - k, 18))
        d.ellipse((90 + k * 20, y, 150 + k * 20, y + 62), fill=(70, 50, 30)); d.ellipse((70 + k * 20 + 30, y + 14, 110 + k * 20 + 10, y + 48), outline=(46, 30, 18), width=3)
    rnd = random.Random(30)
    for k in range(30):
        x = rnd.randint(230, 790); y = rnd.randint(720, 830)
        d.ellipse((x, y, x + 60, y + 30), fill=(150 + rnd.randint(-12, 12),) * 3, outline=(100, 100, 96), width=3)
    d.text((540, 420), "30", fill=(200, 200, 196), font=_font(150), anchor="mm")
    return img
def scene_light_pyre():   # Bhola holds the lantern to the logs; the pyre catches fire, coins drop into it
    img = sky((16, 10, 14), (6, 3, 3), stars=40); d = ImageDraw.Draw(img)
    d.rectangle((0, 1100, W, H), fill=(14, 9, 7)); img = pyre(img, 600, 1120, 1.3); d = ImageDraw.Draw(img)
    S = (4, 2, 2); d.ellipse((170, 760, 260, 860), fill=S); d.polygon([(140, 860), (290, 860), (320, 1300), (110, 1300)], fill=S)   # Bhola
    d.line((280, 920, 390, 980), fill=S, width=26); d.rectangle((380, 960, 420, 1020), fill=(40, 30, 20)); d.ellipse((388, 972, 412, 1004), fill=(255, 200, 110))
    for k in range(6): x = 470 + k * 34; y = 720 + (k * 41) % 120; d.ellipse((x, y, x + 30, y + 16), fill=(200, 196, 180))   # falling coins
    return img
SMOKE_BASE = None
def scene_smoke():   # the burning pyre, a tall column of smoke (the two figures are drawn per frame)
    img = sky((16, 10, 14), (6, 3, 3), stars=30); d = ImageDraw.Draw(img)
    d.rectangle((0, 1160, W, H), fill=(14, 9, 7)); img = pyre(img, 540, 1200, 1.2); d = ImageDraw.Draw(img)
    sm = Image.new("L", (W, H), 0); ds = ImageDraw.Draw(sm)   # soft, blurred smoke column
    for k in range(10): ds.ellipse((400 - k * 14 + (k % 2) * 30, 900 - k * 75, 680 + k * 14 + (k % 2) * 30, 1020 - k * 75), fill=110 - k * 6)
    sm = sm.filter(ImageFilter.GaussianBlur(45))
    return Image.composite(Image.new("RGB", (W, H), (70, 64, 66)), img, sm)
def smoke_figures(img, prog):   # the old man and Dadaji, hand in hand, rise into the smoke and fade
    lay = img.copy(); d = ImageDraw.Draw(lay); up = int(260 * prog)
    white_man(d, 470, 420 - up, 0.55, (190, 186, 176)); white_man(d, 610, 410 - up, 0.55, (130, 132, 140))
    d.line((505, 560 - up, 575, 560 - up), fill=(170, 168, 162), width=12)   # holding hands
    return Image.blend(img, lay, max(0.0, 0.75 - 0.65 * prog))
def scene_new_customer():   # the next night under the stall roof: a stranger, a woman in a white saree, holds out an old coin on her palm
    img = sky((14, 12, 20), (4, 3, 4), stars=40); d = ImageDraw.Draw(img)
    d.rectangle((0, 1180, W, H), fill=(10, 8, 7)); wood_stack(d, 900, 1060, 0.5, (24, 16, 10))
    d.polygon([(0, 520), (W, 520), (W, 560), (0, 590)], fill=(30, 28, 30))
    img = add_glow(img, 160, 560, 300, (100, 72, 34)); d = ImageDraw.Draw(img)
    d.rectangle((180, 1120, 900, 1150), fill=(30, 20, 12)); d.line((210, 1150, 210, 1260), fill=(20, 14, 8), width=16); d.line((870, 1150, 870, 1260), fill=(20, 14, 8), width=16)
    cx, top, Wc = 500, 600, (196, 194, 188)
    d.ellipse((cx - 44, top, cx + 44, top + 100), fill=(28, 24, 22))
    d.polygon([(cx - 60, top - 10), (cx + 60, top - 10), (cx + 110, top + 160), (cx - 110, top + 160)], fill=Wc)   # pallu over her head
    d.ellipse((cx - 30, top + 20, cx + 30, top + 96), fill=(26, 22, 22))
    d.polygon([(cx - 110, top + 150), (cx + 110, top + 150), (cx + 150, 1300), (cx - 150, 1300)], fill=Wc)
    d.line((cx + 90, top + 220, cx + 250, top + 300), fill=Wc, width=30); d.ellipse((cx + 230, top + 280, cx + 300, top + 320), fill=(170, 160, 150))   # palm out
    d.ellipse((cx + 248, top + 280, cx + 284, top + 298), fill=(150, 150, 146), outline=(105, 105, 100), width=3)
    for ex in (cx - 14, cx + 14): d.ellipse((ex - 6, top + 52, ex + 6, top + 60), fill=(220, 220, 210))
    return add_glow(add_glow(img, cx + 266, top + 290, 90, (40, 44, 60)), cx, 900, 240, (30, 30, 34))
def iron_pillar(d, cx, G, h, col=(34, 26, 22), hi=(70, 56, 44)):   # the Iron Pillar: tapering shaft, bell capital, square top block
    top = G - h; d.polygon([(cx - 26, G), (cx - 20, top + 120), (cx + 20, top + 120), (cx + 26, G)], fill=col)
    d.line((cx - 8, G - 10, cx - 6, top + 130), fill=hi, width=5)   # a soft highlight down the shaft
    d.rounded_rectangle((cx - 30, top + 90, cx + 30, top + 124), radius=10, fill=col)   # bell capital
    for k in range(4): d.rectangle((cx - 24 + k * 2, top + 50 - k * 12, cx + 24 - k * 2, top + 62 - k * 12), fill=col)   # stacked rings
    d.rectangle((cx - 22, top, cx + 22, top + 16), fill=col)   # square top block
def scene_pillar():   # dawn in the Qutb complex: the iron pillar in the courtyard, ruined arches and the Qutb Minar behind
    img = sky((120, 120, 170), (240, 170, 110), stars=0); img = add_glow(img, 760, 900, 300, (170, 110, 50)); d = ImageDraw.Draw(img)
    S = (40, 28, 26); G = 1400
    d.polygon([(820, 1180), (846, 260), (894, 260), (920, 1180)], fill=(96, 70, 62))   # Qutb Minar, far
    for y in range(420, 1100, 170): d.rectangle((832, y, 908, y + 14), fill=(110, 82, 70))
    for x in range(-40, W, 230):   # ruined arches
        d.rectangle((x, 980, x + 200, G), fill=(70, 48, 40)); d.rounded_rectangle((x + 40, 1060, x + 160, G + 80), radius=60, fill=(150, 104, 70))
    d.rectangle((0, G, W, H), fill=(58, 40, 32))
    iron_pillar(d, 420, G + 30, 1000, S)
    d.rectangle((300, G - 10, 540, G + 40), fill=(80, 58, 46))   # its stone platform
    return img
def scene_inscription():   # close-up of the dark pillar: lines of old script cut into it, lit by a warm glow
    img = sky((30, 20, 16), (10, 6, 5), stars=0); img = add_glow(img, 540, 900, 380, (120, 80, 40)); d = ImageDraw.Draw(img)
    d.rectangle((260, 0, 820, H), fill=(44, 34, 28)); d.rectangle((300, 0, 340, H), fill=(64, 50, 40))
    random.seed(7)
    for r in range(7):   # six-seven rows of carved letter shapes (abstract, not real text)
        y = 640 + r * 96; x = 330
        d.line((330, y - 30, 760, y - 30), fill=(30, 22, 18), width=4)   # the headline stroke of each row
        while x < 750:
            wd = random.randint(26, 46); k = random.randint(0, 2)
            if k == 0: d.arc((x, y - 30, x + wd, y + 30), 0, 300, fill=(200, 150, 80), width=5)
            elif k == 1: d.line((x + wd // 2, y - 30, x + wd // 2, y + 34), fill=(200, 150, 80), width=5); d.arc((x, y - 10, x + wd, y + 30), 90, 270, fill=(200, 150, 80), width=5)
            else: d.line((x, y + 26, x + wd // 2, y - 26, x + wd, y + 26), fill=(200, 150, 80), width=5)
            x += wd + 14
    return img
def scene_vishnupada():   # the past: a king's silhouette on a hilltop beside the new pillar crowned by Garuda, sunrise
    img = sky((230, 150, 70), (90, 40, 30), stars=0); img = add_glow(img, 540, 720, 260, (200, 130, 50)); d = ImageDraw.Draw(img)
    d.ellipse((470, 640, 610, 780), fill=(255, 220, 150)); S = (20, 10, 8)
    d.polygon([(0, 1500), (260, 1240), (440, 1180), (700, 1200), (900, 1300), (W, 1420), (W, H), (0, H)], fill=S)   # the hill
    iron_pillar(d, 540, 1186, 620, S)
    d.polygon([(520, 566), (540, 520), (560, 566)], fill=S); d.polygon([(470, 570), (540, 540), (610, 570), (540, 586)], fill=S)   # Garuda with spread wings on top
    person(d, 700, 1200, 1.0, -1, 0, S, arm_up=True)
    ht = 1200 - 330; d.polygon([(680, ht + 10), (684, ht - 14), (692, ht - 2), (700, ht - 30), (710, ht - 2), (718, ht - 14), (722, ht + 10)], fill=(220, 160, 60))   # the king's crown
    kneeling(d, 330, 1250, 0.9, S, bow=0.3)
    return img
def scene_cannon():   # 1739: smoke drifts past the pillar, a glowing dent high up on the shaft
    img = sky((70, 50, 50), (20, 14, 14), stars=0); d = ImageDraw.Draw(img); S = (30, 22, 20); G = 1440
    for k in range(9): img = add_glow(img, 120 + k * 110, 1100 - (k % 3) * 120, 160, (60, 50, 48))   # gun smoke
    d = ImageDraw.Draw(img)
    d.rectangle((0, G, W, H), fill=(36, 26, 22))
    iron_pillar(d, 600, G + 20, 1150, S)
    img = add_glow(img, 600, 760, 70, (230, 120, 40)); d = ImageDraw.Draw(img)
    d.ellipse((582, 744, 618, 778), fill=(255, 170, 80)); d.ellipse((590, 752, 610, 770), fill=(60, 30, 20))   # the dent
    for k in range(3): d.line((620, 740 + k * 18, 660, 736 + k * 18), fill=(90, 60, 40), width=3)   # hairline cracks opposite
    d.rectangle((60, G - 110, 300, G - 40), fill=S); d.line((280, G - 80, 420, G - 140), fill=S, width=34)   # a cannon, left
    d.ellipse((90, G - 70, 170, G + 10), fill=S); d.ellipse((200, G - 70, 280, G + 10), fill=S)
    return img
def scene_layer():   # science: a magnified cross-section, grey iron below, a thin glowing protective film on top, a drop of rain bouncing off
    img = sky((10, 16, 30), (4, 6, 12), stars=0); d = ImageDraw.Draw(img)
    d.ellipse((90, 460, 990, 1360), fill=(16, 22, 36)); d.ellipse((90, 460, 990, 1360), outline=(150, 170, 200), width=10)   # the microscope view
    d.pieslice((100, 470, 980, 1350), 0, 180, fill=(80, 84, 92))   # iron
    for k in range(30): x = 200 + (k * 131) % 680; y = 960 + (k * 53) % 300; d.ellipse((x - 9, y - 6, x + 9, y + 6), fill=(60, 50, 44))   # slag particles
    img = add_glow(img, 540, 910, 200, (60, 140, 120)); d = ImageDraw.Draw(img)
    d.rectangle((100, 896, 980, 916), fill=(110, 220, 190))   # the thin phosphate film
    d.ellipse((520, 690, 560, 750), fill=(140, 190, 255)); d.polygon([(520, 712), (540, 650), (560, 712)], fill=(140, 190, 255))   # raindrop
    d.arc((470, 820, 610, 880), 200, 340, fill=(140, 190, 255), width=4)
    return img
# ---------- अगस्त्य ने समुद्र पिया (Bharat reel 21, Dadhichi part 2); Thai keys ----------
def scene_ruined_ashram():   # dawn after the night raid: an empty ashram, overturned vessels, a cold fire pit with a thin smoke thread
    img = sky((110, 80, 90), (40, 26, 30), stars=0); img = add_glow(img, 820, 1000, 280, (170, 110, 60)); d = ImageDraw.Draw(img)
    S = (14, 9, 9); G = 1320
    d.rectangle((0, G, W, H), fill=S)
    hut(d, 260, G, 260, S); d.polygon([(130, G - 140), (210, G - 280), (240, G - 140)], fill=(110, 80, 90))   # a hole torn in the roof
    for x in (90, 980): tree(d, x, G, 650, S)
    d.ellipse((560, G - 30, 760, G + 20), fill=(30, 20, 18))   # the cold fire pit
    for k in range(4): d.line((610 + k * 30, G - 20, 600 + k * 34, G - 50), fill=(50, 34, 28), width=10)   # charred sticks
    for k in range(12): d.ellipse((652 + 12 * math.sin(k * 0.8) - 4, G - 60 - k * 40, 652 + 12 * math.sin(k * 0.8) + 4, G - 52 - k * 40), fill=(120, 100, 104))   # smoke thread
    for x, y, a in ((420, G + 40, 0), (860, G + 70, 1), (500, G + 120, 1)):   # overturned kalash pots
        d.ellipse((x - 46, y - 40, x + 46, y + 40), fill=(60, 36, 22)); d.ellipse((x + (40 if a else -70), y - 16, x + (70 if a else -40), y + 16), fill=(40, 24, 14))
    d.line((760, G + 150, 920, G + 110), fill=(70, 44, 26), width=12); d.ellipse((900, G + 92, 950, G + 130), fill=(70, 44, 26))   # a dropped ladle
    return img
def scene_vindhya():   # the Vindhya range lies low; Agastya and his wife walk south over it; the sun's path arcs above
    img = sky((230, 160, 90), (110, 60, 50), stars=0); img = add_glow(img, 820, 520, 220, (220, 150, 60)); d = ImageDraw.Draw(img)
    d.ellipse((760, 460, 880, 580), fill=(255, 225, 150))
    d.arc((-200, 300, 1280, 1500), 200, 340, fill=(255, 210, 140), width=4)   # the sun's path
    S = (30, 14, 12); G = 1340
    d.polygon([(0, 1200), (180, 1060), (380, 1110), (560, 1000), (760, 1090), (940, 1030), (W, 1120), (W, H), (0, H)], fill=(60, 28, 24))   # the low Vindhya
    d.polygon([(0, 1300), (300, 1240), (620, 1290), (W, 1250), (W, H), (0, H)], fill=S)
    person(d, 520, 1290, 0.95, 1, 0.4, S); person(d, 640, 1300, 0.85, 1, -0.4, S)   # the rishi and Lopamudra walking
    d.line((470, 1290, 500, 960), fill=S, width=8)   # his staff
    return img
def scene_agastya_shore():   # the rishi stands at the ocean's edge with the gods behind him; a vast dark sea
    img = moon(sky((24, 20, 44), (8, 6, 14), stars=130), 830, 340, 50); d = ImageDraw.Draw(img)
    hz = 860; S = (6, 5, 9)
    d.rectangle((0, hz, W, 1360), fill=(14, 24, 44))
    for k in range(15): yy = hz + 20 + k * 32; d.line((30 + (k * 67) % 220, yy, 1050 - (k * 41) % 220, yy), fill=(46, 66, 100), width=2)
    img = add_glow(img, 540, 900, 240, (150, 120, 70)); d = ImageDraw.Draw(img)
    d.polygon([(0, 1360), (W, 1330), (W, H), (0, H)], fill=S)
    person(d, 540, 1350, 1.25, 1, 0, S, arm_up=True); d.line((600, 1350, 630, 920), fill=S, width=10)   # Agastya with staff
    for x, b in ((150, 0.4), (290, 0.5), (800, 0.5), (940, 0.4)):
        d.ellipse((x - 30, 1350 - 236, x + 30, 1350 - 176), outline=(220, 170, 80), width=4); kneeling(d, x, 1360, 0.95, S, bow=b)
    return img
def scene_drink():   # the ocean rises in a spiral of water into the rishi's cupped hands; the sea level drops
    img = sky((30, 34, 70), (10, 10, 22), stars=90); d = ImageDraw.Draw(img); S = (6, 6, 12)
    d.rectangle((0, 1180, W, H), fill=(16, 30, 54))
    for k in range(8): d.line((0, 1180 + k * 6, W, 1180 + k * 6), fill=(60, 90, 130), width=2)   # old high-water marks on the shore
    img = add_glow(img, 540, 780, 320, (90, 130, 200)); d = ImageDraw.Draw(img)
    for k in range(90):   # the spiralling stream of water
        t = k / 90; a = t * 6 * math.pi; r = 260 * (1 - t) + 30
        x = 540 + math.cos(a) * r; y = 1260 - t * 520
        d.ellipse((x - 18 * (1 - t) - 6, y - 10, x + 18 * (1 - t) + 6, y + 10), fill=(120 + int(100 * t), 180 + int(60 * t), 255))
    d.polygon([(0, 1420), (W, 1400), (W, H), (0, H)], fill=S)
    person(d, 540, 1420, 1.2, 1, 0, S, arm_up=True)
    d.ellipse((500, 700, 580, 760), fill=(200, 230, 255))   # the cupped hands, glowing
    return img
def scene_seabed():   # the dry seabed: cracked mud, stranded fish, dark Kalakeyas exposed; the gods charge with weapons; a crack glows red
    img = sky((70, 40, 40), (20, 10, 12), stars=0); d = ImageDraw.Draw(img); S = (10, 6, 6); G = 1340
    d.rectangle((0, 1000, W, H), fill=(70, 50, 36))
    random.seed(21)
    for k in range(40): x = random.randint(0, W); y = random.randint(1020, H); d.line((x, y, x + random.randint(-80, 80), y + random.randint(20, 60)), fill=(44, 30, 22), width=3)
    for x, y in ((140, 1500), (900, 1560), (330, 1650)): d.ellipse((x - 30, y - 10, x + 30, y + 10), fill=(150, 150, 160)); d.polygon([(x + 28, y), (x + 50, y - 14), (x + 50, y + 14)], fill=(150, 150, 160))
    d.polygon([(560, 1060), (610, 1200), (590, 1340), (640, 1500)], fill=(255, 90, 40)); img = add_glow(img, 600, 1300, 120, (200, 60, 20)); d = ImageDraw.Draw(img)   # the crack to the nether world
    for x in (640, 780, 900):
        person(d, x, G, 1.0, 1, 0.3, S); d.ellipse((x - 8, G - 300, x + 6, G - 288), fill=(220, 60, 40))   # Kalakeyas
    for x in (180, 330):
        d.ellipse((x - 32, G - 300, x + 32, G - 236), outline=(220, 170, 80), width=4)
        person(d, x, G, 1.05, 1, 0.6, S, arm_up=True); d.line((x + 20, G - 330, x + 120, G - 470), fill=(230, 200, 140), width=8)   # gods with spears
    return img
def scene_digested():   # moonlit night: a deep empty basin where the sea was; the rishi seated calmly on its rim, gods bowing to him
    img = moon(sky((16, 16, 36), (6, 6, 12), stars=170), 260, 380, 56); d = ImageDraw.Draw(img); S = (6, 5, 8)
    d.polygon([(0, 1000), (W, 1000), (W, 1500), (780, 1300), (300, 1300), (0, 1500)], fill=(40, 34, 32))   # the empty sea basin
    d.polygon([(300, 1300), (780, 1300), (W, 1500), (0, 1500)], fill=(26, 22, 22))
    d.rectangle((0, 1500, W, H), fill=S)
    img = add_glow(img, 760, 1380, 160, (140, 110, 60)); d = ImageDraw.Draw(img)
    kneeling(d, 760, 1520, 1.2, S, bow=0.0)   # Agastya at ease
    for x in (220, 380): kneeling(d, x, 1530, 1.0, S, bow=0.6)
    return img
# ---------- कोणार्क: रेत में बंद मंदिर (Bharat reel 22); Thai keys ----------
def stone_wheel(d, cx, cy, r, col, hi, spokes=8, rim=None):   # a Konark chariot wheel: thick rim, hub, 8 spokes
    d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=hi, width=max(4, r // 7))
    d.ellipse((cx - r // 5, cy - r // 5, cx + r // 5, cy + r // 5), fill=hi)
    for k in range(spokes):
        a = k * 2 * math.pi / spokes; d.line((cx + math.cos(a) * r // 5, cy + math.sin(a) * r // 5, cx + math.cos(a) * r * 0.86, cy + math.sin(a) * r * 0.86), fill=hi, width=max(3, r // 12))
def konark(d, cx, G, s, col, hi, deul=False, stump=True):   # the temple as a chariot: plinth with wheels, stepped jagamohana, horses; optional tall deul behind
    pw = int(420 * s); ph = int(110 * s)
    if deul:   # the lost tower, ~70 m: a tall curved shikhara behind
        bx = cx + int(250 * s); top = G - int(1050 * s)
        d.polygon([(bx - int(190 * s), G - ph), (bx - int(160 * s), top + int(200 * s)), (bx - int(70 * s), top + int(30 * s)), (bx, top), (bx + int(70 * s), top + int(30 * s)), (bx + int(160 * s), top + int(200 * s)), (bx + int(190 * s), G - ph)], fill=col)
        d.ellipse((bx - int(60 * s), top - int(40 * s), bx + int(60 * s), top + int(10 * s)), fill=col)
    elif stump:   # the broken base of the fallen tower
        bx = cx + int(250 * s); d.polygon([(bx - int(190 * s), G - ph), (bx - int(170 * s), G - ph - int(120 * s)), (bx - int(40 * s), G - ph - int(160 * s)), (bx + int(60 * s), G - ph - int(90 * s)), (bx + int(190 * s), G - ph - int(130 * s)), (bx + int(190 * s), G - ph)], fill=col)
    d.rectangle((cx - pw, G - ph, cx + pw, G), fill=col)   # the plinth
    for k in range(5): stone_wheel(d, cx - pw + int(90 * s) + k * int(185 * s), G - ph // 2, int(46 * s), col, hi)
    bw = int(280 * s); by = G - ph
    d.rectangle((cx - bw, by - int(220 * s), cx + bw, by), fill=col)   # walls of the jagamohana
    d.rectangle((cx - int(60 * s), by - int(170 * s), cx + int(60 * s), by), fill=hi)   # its doorway
    y = by - int(220 * s)
    for k in range(6):   # the stepped pidha roof in tiers
        w = bw + int(20 * s) - k * int(42 * s); d.rectangle((cx - w, y - int(52 * s), cx + w, y), fill=col); d.line((cx - w, y - 2, cx + w, y - 2), fill=hi, width=max(2, int(5 * s))); y -= int(66 * s)
    d.ellipse((cx - int(70 * s), y - int(40 * s), cx + int(70 * s), y + int(20 * s)), fill=col); d.rectangle((cx - 6, y - int(90 * s), cx + 6, y - int(30 * s)), fill=col)   # amalaka + finial
    for k in range(3):   # horses rearing at the front (left)
        hx = cx - pw - int(40 * s) - k * int(70 * s); hy = G
        d.polygon([(hx, hy), (hx - int(20 * s), hy - int(120 * s)), (hx - int(80 * s), hy - int(170 * s)), (hx - int(110 * s), hy - int(150 * s)), (hx - int(60 * s), hy - int(110 * s)), (hx - int(60 * s), hy)], fill=col)
def scene_konark():   # dawn on the Odisha coast: the surviving jagamohana on its wheeled plinth, the fallen tower's stump, the sea
    img = sky((240, 170, 100), (120, 70, 60), stars=0); img = add_glow(img, 820, 760, 260, (230, 150, 70)); d = ImageDraw.Draw(img)
    d.ellipse((760, 700, 880, 820), fill=(255, 225, 160)); G = 1300; S = (34, 20, 16)
    d.rectangle((0, 1000, W, G), fill=(150, 100, 80))
    for k in range(6): d.line((0, 1010 + k * 14, W, 1010 + k * 14), fill=(190, 130, 100), width=2)
    d.rectangle((0, G, W, H), fill=S)
    for x in (60, 1030): tree(d, x, G + 10, 520, S)
    konark(d, 540, G + 10, 0.95, S, (90, 54, 40))
    return img
def scene_wheel():   # close-up of a carved stone wheel on the plinth wall; the sun throws a spoke's shadow across it
    img = sky((90, 60, 44), (40, 26, 20), stars=0); img = add_glow(img, 900, 400, 300, (230, 170, 90)); d = ImageDraw.Draw(img)
    d.rectangle((0, 380, W, 1340), fill=(110, 74, 54))
    for y in range(420, 1340, 90): d.line((0, y, W, y), fill=(92, 60, 44), width=3)   # stone courses
    stone_wheel(d, 540, 860, 400, (70, 44, 32), (60, 38, 28))
    stone_wheel(d, 540, 860, 386, (70, 44, 32), (176, 126, 92))
    for k in range(8):   # small carved figures in the spoke medallions
        a = (k + 0.5) * math.pi / 4; x = 540 + math.cos(a) * 240; y = 860 + math.sin(a) * 240; d.ellipse((x - 26, y - 26, x + 26, y + 26), outline=(150, 104, 76), width=5)
    d.polygon([(540, 860), (300, 1160), (340, 1180)], fill=(40, 26, 20))   # the shadow of the axle pin, telling the hour
    d.ellipse((520, 840, 560, 880), fill=(200, 150, 100))
    return img
def scene_black_pagoda():   # 1600s-1700s: the full temple with its tall tower seen from a sailing ship at sea, dusk
    img = sky((200, 120, 80), (60, 36, 40), stars=0); img = add_glow(img, 300, 800, 220, (220, 140, 60)); d = ImageDraw.Draw(img)
    S = (14, 9, 8); G = 1040
    d.rectangle((0, G, W, H), fill=(40, 34, 46))
    for k in range(14): yy = G + 24 + k * 30; d.line((20 + (k * 71) % 200, yy, 1060 - (k * 37) % 200, yy), fill=(80, 64, 74), width=2)
    konark(d, 330, G, 0.55, S, (40, 28, 24), deul=True)
    sx, sy = 780, 1240   # a sailing ship in the foreground
    d.polygon([(sx - 200, sy), (sx + 200, sy), (sx + 150, sy + 70), (sx - 150, sy + 70)], fill=S)
    d.line((sx - 40, sy, sx - 40, sy - 380), fill=S, width=10); d.line((sx + 80, sy, sx + 80, sy - 300), fill=S, width=8)
    d.polygon([(sx - 34, sy - 360), (sx + 60, sy - 250), (sx - 34, sy - 140)], fill=(200, 170, 140)); d.polygon([(sx + 86, sy - 280), (sx + 170, sy - 190), (sx + 86, sy - 100)], fill=(190, 160, 130))
    person(d, sx - 130, sy, 0.55, 1, 0, S, arm_up=True)   # a sailor pointing at the shore
    return img
def scene_magnet():   # the legend: the tower's top glows like a lodestone; on a ship, a compass needle spins
    img = sky((20, 18, 40), (6, 6, 14), stars=120); d = ImageDraw.Draw(img); S = (6, 5, 10); G = 1000
    d.rectangle((0, G, W, H), fill=(14, 20, 38))
    konark(d, 300, G, 0.5, S, (30, 26, 40), deul=True)
    img = add_glow(img, 425, G - 540, 120, (150, 120, 255)); d = ImageDraw.Draw(img)
    for k in range(4): d.arc((425 - 60 - k * 50, G - 600 - k * 50, 425 + 60 + k * 50, G - 480 + k * 50), 200, 340, fill=(150, 130, 255), width=3)   # pull lines
    cx, cy = 720, 1050   # the ship's compass in the foreground
    d.ellipse((cx - 230, cy - 230, cx + 230, cy + 230), fill=(60, 44, 30)); d.ellipse((cx - 200, cy - 200, cx + 200, cy + 200), fill=(220, 206, 170))
    for k in range(16): a = k * math.pi / 8; d.line((cx + math.cos(a) * 170, cy + math.sin(a) * 170, cx + math.cos(a) * 196, cy + math.sin(a) * 196), fill=(60, 44, 30), width=4)
    a = -2.4; d.polygon([(cx + math.cos(a) * 160, cy + math.sin(a) * 160), (cx + math.cos(a + 1.6) * 16, cy + math.sin(a + 1.6) * 16), (cx - math.cos(a) * 160, cy - math.sin(a) * 160), (cx + math.cos(a - 1.6) * 16, cy + math.sin(a - 1.6) * 16)], fill=(180, 40, 30))
    for k in range(3): d.arc((cx - 120 - k * 20, cy - 120 - k * 20, cx + 120 + k * 20, cy + 120 + k * 20), 220 + k * 30, 280 + k * 30, fill=(120, 90, 60), width=3)   # motion of the spinning needle
    d.ellipse((cx - 16, cy - 16, cx + 16, cy + 16), fill=(60, 44, 30))
    return img
def scene_sand_1903():   # 1903: workers carry baskets of sand up a ramp into the jagamohana; masons wall up a doorway
    img = sky((210, 180, 140), (150, 110, 80), stars=0); img = add_glow(img, 200, 600, 200, (240, 200, 140)); d = ImageDraw.Draw(img)
    G = 1320; S = (50, 34, 26); hi = (110, 78, 58)
    d.rectangle((0, G, W, H), fill=(190, 150, 100))
    konark(d, 620, G, 0.9, S, hi)
    d.rectangle((566, G - 99 - 153, 674, G - 99), fill=(130, 96, 70))   # the doorway being bricked up
    for r in range(5):
        for c in range(4): d.rectangle((570 + c * 26 + (r % 2) * 10, G - 99 - 30 - r * 30, 592 + c * 26 + (r % 2) * 10, G - 99 - 6 - r * 30), fill=(160, 120, 90))
    d.polygon([(0, G), (360, G - 200), (380, G - 180), (40, G + 20)], fill=(120, 90, 66))   # the ramp
    for k, x in enumerate((90, 190, 290)):   # porters with baskets of sand on their heads
        y = G - int((x) * 200 / 360) + 10; person(d, x, y, 0.62, 1, 0.4 if k % 2 else -0.4, S)
        d.ellipse((x - 34, y - 228, x + 34, y - 196), fill=(210, 176, 120))
    for x in (120, 260): d.polygon([(x - 70, G + 160), (x, G + 60), (x + 70, G + 160)], fill=(214, 178, 124))   # heaps of sand
    return img
def scene_sand_inside():   # a cut-away of the jagamohana: the hall inside packed with sand to the roof, the door sealed
    img = sky((20, 16, 14), (8, 6, 6), stars=0); d = ImageDraw.Draw(img); G = 1300; S = (60, 42, 32)
    d.rectangle((0, G, W, H), fill=(26, 18, 14))
    bw = 380; d.rectangle((540 - bw, G - 620, 540 + bw, G), fill=S)   # outer walls
    y = G - 620
    for k in range(5): w = bw + 20 - k * 60; d.rectangle((540 - w, y - 70, 540 + w, y), fill=S); y -= 86
    random.seed(3)
    d.polygon([(540 - bw + 50, G - 30), (540 - bw + 50, G - 580), (540 - 200, G - 900), (540 + 200, G - 900), (540 + bw - 50, G - 580), (540 + bw - 50, G - 30)], fill=(196, 160, 104))   # the sand fill
    for k in range(260): x = random.randint(540 - bw + 60, 540 + bw - 60); yy = random.randint(G - 560, G - 40); d.point((x, yy), fill=(150, 118, 76)); d.point((x + 1, yy), fill=(150, 118, 76))
    for k in range(5): d.line((540 - bw + 60, G - 120 - k * 100, 540 + bw - 60, G - 140 - k * 100), fill=(176, 140, 90), width=3)   # settled layers
    d.rectangle((540 - 60, G - 200, 540 + 60, G), fill=(90, 66, 50))   # the sealed door
    for r in range(7): d.line((480, G - 30 - r * 28, 600, G - 30 - r * 28), fill=(60, 42, 32), width=3)
    for (x, y) in ((360, G - 640), (700, G - 700), (520, G - 760)): d.ellipse((x - 30, y - 18, x + 30, y + 18), fill=(40, 28, 22))   # voids where the sand has sunk
    return img
def scene_sand_now():   # 2026: a small passage opened high in the western wall, a work lamp, workers pulling sand out by hand on a trolley
    img = sky((40, 40, 60), (14, 14, 22), stars=40); d = ImageDraw.Draw(img); G = 1320; S = (22, 16, 14)
    d.rectangle((0, G, W, H), fill=S)
    d.rectangle((60, 300, 1020, G), fill=(70, 50, 40))
    for y in range(340, G, 80): d.line((60, y, 1020, y), fill=(56, 40, 32), width=4)
    for x in (300, 720): d.line((x, 300, x, G), fill=(56, 40, 32), width=4)
    for k in range(6): d.line((60 + k * 30, 300, 60 + k * 30, G), fill=(150, 150, 160), width=6)   # steel scaffold
    for y in range(360, G, 160): d.line((60, y, 220, y), fill=(150, 150, 160), width=6)
    img = add_glow(img, 600, 720, 260, (240, 190, 110)); d = ImageDraw.Draw(img)
    d.rectangle((520, 650, 680, 790), fill=(240, 210, 140))   # the opened passage, lamp-lit from within
    d.polygon([(520, 790), (680, 790), (640, 740), (560, 720)], fill=(200, 160, 100))   # sand spilling in the opening
    d.rectangle((400, 790, 800, 810), fill=(150, 150, 160))   # work platform
    person(d, 470, 790, 0.6, 1, 0.3, S); d.ellipse((450, 580, 490, 600), fill=(240, 200, 60))   # worker with helmet
    person(d, 740, 790, 0.6, -1, -0.3, S, arm_up=True); d.ellipse((720, 580, 760, 600), fill=(240, 200, 60))
    d.rectangle((760, G - 90, 960, G - 30), fill=(120, 120, 130)); d.ellipse((780, G - 40, 820, G), fill=S); d.ellipse((900, G - 40, 940, G), fill=S)   # trolley of sand
    d.polygon([(770, G - 90), (860, G - 150), (950, G - 90)], fill=(200, 164, 108))
    return img
# ---------- सगर के साठ हज़ार पुत्र और भगीरथ (Bharat reel 23, Dadhichi part 3); Thai keys ----------
def scene_gourd():   # palace at dusk: the king kneels before a gourd; rows of ghee jars glow along the floor
    img = sky((90, 50, 70), (30, 16, 22), stars=0); img = add_glow(img, 540, 1100, 300, (150, 100, 40)); d = ImageDraw.Draw(img)
    S = (12, 7, 8); G = 1300
    for x in (120, 960):   # palace pillars and an arch
        d.rectangle((x - 40, 380, x + 40, G), fill=S)
    d.arc((80, 160, 1000, 760), 180, 360, fill=S, width=60); d.rectangle((0, 0, W, 200), fill=S)
    d.rectangle((0, G, W, H), fill=S)
    d.ellipse((470, G - 150, 610, G - 10), fill=(80, 110, 40)); d.line((540, G - 150, 560, G - 190), fill=(60, 80, 30), width=8)   # the gourd
    kneeling(d, 330, G + 10, 1.15, S, bow=0.3)
    d.polygon([(318, G - 250), (322, G - 276), (332, G - 260), (342, G - 284), (352, G - 260), (362, G - 276), (366, G - 250)], fill=(200, 150, 60))   # Sagara's crown
    for row in range(3):   # jars of ghee
        for k in range(9):
            x = 90 + k * 115 + (row % 2) * 50; y = G + 230 + row * 140
            img = add_glow(img, x, y - 20, 38, (90, 60, 20)) if k % 3 == 0 else img; d = ImageDraw.Draw(img)
            d.ellipse((x - 32, y - 50, x + 32, y + 10), fill=(110, 70, 30)); d.rectangle((x - 16, y - 66, x + 16, y - 44), fill=(110, 70, 30))
            d.ellipse((x - 14, y - 72, x + 14, y - 60), fill=(240, 200, 110))
    return img
def scene_horse_gone():   # the dry sea basin: the sacrificial horse stands at its edge, fading into light
    img = sky((120, 70, 50), (40, 20, 16), stars=0); d = ImageDraw.Draw(img); S = (14, 8, 6); G = 1240
    d.polygon([(0, G), (W, G), (W, 1500), (700, 1400), (300, 1400), (0, 1500)], fill=(70, 50, 38))   # the waterless sea
    random.seed(23)
    for k in range(30): x = random.randint(0, W); y = random.randint(G + 20, 1480); d.line((x, y, x + random.randint(-60, 60), y + random.randint(10, 40)), fill=(44, 30, 22), width=3)
    d.rectangle((0, 1500, W, H), fill=S)
    img = add_glow(img, 560, 1060, 220, (200, 170, 110)); d = ImageDraw.Draw(img)
    horse(d, 560, G, 1.3, 1, (170, 140, 100))   # pale, vanishing
    for k in range(26): a = k * 0.6; r = 140 + (k * 37) % 160; d.ellipse((560 + math.cos(a) * r - 5, 1050 + math.sin(a) * r - 5, 560 + math.cos(a) * r + 5, 1050 + math.sin(a) * r + 5), fill=(255, 235, 180))
    for x in (130, 950): person(d, x, 1520, 1.0, 1 if x < 500 else -1, 0, S, arm_up=True)   # the princes, startled
    return img
def scene_digging():   # cut-away: princes dig with spades down through layers of earth toward a glow far below
    img = sky((60, 40, 50), (20, 12, 14), stars=0); d = ImageDraw.Draw(img); S = (10, 6, 6)
    for k, c in enumerate(((80, 56, 40), (66, 44, 32), (52, 34, 26), (40, 26, 20), (30, 18, 16))):
        d.rectangle((0, 560 + k * 270, W, 830 + k * 270), fill=c)
    d.polygon([(200, 560), (880, 560), (640, 1900), (440, 1900)], fill=(16, 10, 10))   # the pit
    img = add_glow(img, 540, 1880, 200, (200, 140, 60)); d = ImageDraw.Draw(img)
    for i, (x, y) in enumerate(((260, 560), (820, 560), (330, 880), (750, 880), (400, 1200), (680, 1200), (450, 1520), (630, 1520))):
        s = 0.9 - 0.08 * (i // 2); sd = 1 if x < 540 else -1
        person(d, x, y, s, sd, 0.3, S, arm_up=True)
        d.line((x + sd * 40 * s, y - 250 * s, x + sd * 110 * s, y - 20 * s), fill=S, width=8); d.polygon([(x + sd * 100 * s, y - 40 * s), (x + sd * 140 * s, y), (x + sd * 90 * s, y + 10 * s)], fill=S)   # spade
    for x in range(0, W, 60): d.ellipse((x - 26, 520 - (x * 7) % 30, x + 26, 560), fill=(90, 64, 46))   # heaps of dug earth
    return img
def scene_kapila():   # Patala: a calm cave of light; Kapila seated, radiant; the horse grazing beside him
    img = sky((20, 14, 24), (8, 5, 8), stars=0); d = ImageDraw.Draw(img); S = (8, 5, 6); G = 1360
    d.polygon([(0, 0), (W, 0), (W, 500), (820, 380), (540, 330), (260, 380), (0, 500)], fill=(14, 9, 10))   # cave roof
    img = add_glow(img, 420, 1080, 330, (190, 150, 80)); d = ImageDraw.Draw(img)
    for k in range(10): a = math.pi * (0.1 + 0.08 * k); d.line((420, 1100, 420 + math.cos(a) * 460, 1100 - math.sin(a) * 460), fill=(220, 190, 120), width=3)
    d.rectangle((0, G, W, H), fill=S)
    kneeling(d, 410, G + 10, 1.4, S, bow=0.0)   # the rishi in meditation
    horse(d, 820, G, 0.95, -1, S); d.polygon([(700, G - 120), (690, G - 40), (720, G - 40)], fill=S)   # horse with head lowered to graze
    for x in range(560, W, 40): d.line((x, G, x + 6, G - 26), fill=(30, 50, 20), width=4)   # grass
    return img
def scene_ash():   # a wave of fire from the rishi's look; heaps of grey ash where the princes stood
    img = sky((60, 20, 12), (16, 6, 4), stars=0); d = ImageDraw.Draw(img); S = (8, 4, 3); G = 1240
    img = add_glow(img, 160, 900, 300, (220, 150, 60)); d = ImageDraw.Draw(img)
    for k in range(7):   # flames sweeping right
        y = 760 + k * 60; d.polygon([(200, y), (1080, y - 80 + (k % 3) * 40), (1080, y + 40), (200, y + 30)], fill=(220 - k * 10, 90 + k * 12, 30))
    img = add_glow(img, 700, 1000, 300, (140, 60, 20)); d = ImageDraw.Draw(img)
    d.rectangle((0, G, W, H), fill=S)
    for x in (420, 560, 700, 840, 980, 490, 770):
        y = G + (0 if x % 140 == 0 else 60); d.chord((x - 70, y - 60, x + 70, y + 40), 180, 360, fill=(110, 104, 100))   # ash heaps
    for k in range(40): x = 380 + (k * 53) % 660; y = 640 + (k * 89) % 520; d.ellipse((x - 4, y - 4, x + 4, y + 4), fill=(150, 140, 130))   # drifting ash
    kneeling(d, 140, G + 10, 1.0, S, bow=0.0)
    return img
def scene_amshuman():   # the young prince bows with joined hands before the rishi's light; the horse behind him
    img = sky((22, 16, 26), (8, 5, 8), stars=0); img = add_glow(img, 300, 980, 300, (180, 140, 80)); d = ImageDraw.Draw(img)
    S = (8, 5, 6); G = 1250
    d.rectangle((0, G, W, H), fill=S)
    kneeling(d, 290, G + 10, 1.3, S, bow=0.0)
    kneeling(d, 650, G + 10, 1.05, S, bow=0.7)   # Amshuman bowing
    horse(d, 920, G, 0.8, -1, S)
    for x in (480, 560, 860): d.chord((x - 50, G - 40, x + 50, G + 30), 180, 360, fill=(90, 86, 82))   # the ash heaps
    return img
def scene_tapas():   # snowy Himalaya under stars; the king stands in tapas, arms raised, seasons passing (a faint sun-moon arc)
    img = sky((14, 18, 40), (40, 50, 80), stars=180); d = ImageDraw.Draw(img); S = (6, 6, 12); G = 1400
    d.arc((-300, 200, 1380, 1500), 190, 350, fill=(120, 130, 170), width=3)
    d.ellipse((140, 500, 200, 560), fill=(220, 220, 200)); d.ellipse((880, 460, 960, 540), fill=(255, 210, 140))   # moon and sun on the arc
    peaks(d, 1180, (50, 56, 86), seed=7)
    d.polygon([(0, 1240), (400, 1180), (700, 1230), (W, 1170), (W, H), (0, H)], fill=(30, 34, 52))
    img = add_glow(img, 540, 1100, 200, (120, 110, 70)); d = ImageDraw.Draw(img)
    d.polygon([(260, G), (540, G - 80), (820, G), (W, H), (0, H)], fill=S)
    person(d, 540, G - 70, 1.25, 1, 0, S, arm_up=True); person(d, 540, G - 70, 1.25, -1, 0, S, arm_up=True)   # both arms raised
    hh = 330 * 1.25; ht = G - 70 - hh
    d.polygon([(518, ht + 10), (522, ht - 14), (530, ht - 2), (540, ht - 30), (550, ht - 2), (558, ht - 14), (562, ht + 10)], fill=(200, 150, 60))   # Bhagiratha's crown
    for k in range(60): d.point((random.randrange(W), random.randrange(H)), fill=(220, 225, 240))   # falling snow
    return img
def scene_ganga_fall():   # Ganga descends from the sky in a vast white stream onto Shiva, a silhouette of light on a peak; three streams flow on
    img = sky((20, 24, 50), (10, 10, 22), stars=140); d = ImageDraw.Draw(img); S = (6, 6, 12)
    img = add_glow(img, 540, 300, 300, (120, 140, 200)); d = ImageDraw.Draw(img)
    for k in range(9):   # the stream from the sky
        w = 120 - k * 6; d.polygon([(540 - 260 + k * 30, 0), (540 + 260 - k * 30, 0), (540 + w, 860), (540 - w, 860)], fill=(150 + k * 10, 180 + k * 8, 230 + k * 2))
    for k in range(40): x = 300 + (k * 61) % 480; y = 40 + (k * 97) % 800; d.ellipse((x - 10, y - 4, x + 10, y + 4), fill=(255, 255, 255))   # white froth, like ganders
    peaks(d, 1260, (36, 40, 66), seed=11)
    img = add_glow(img, 540, 960, 200, (200, 190, 140)); d = ImageDraw.Draw(img)
    d.polygon([(320, 1260), (540, 1020), (760, 1260)], fill=S)
    person(d, 540, 1040, 0.9, 1, 0, (30, 30, 50), arm_up=True); person(d, 540, 1040, 0.9, -1, 0, (30, 30, 50), arm_up=True)   # Shiva, a dark figure in the light, receiving her
    d.rectangle((0, 1260, W, H), fill=S)
    for x0, x1 in ((500, 120), (540, 540), (580, 960)):   # three streams flowing down and away
        d.polygon([(x0 - 14, 1040), (x0 + 14, 1040), (x1 + 60, H), (x1 - 60, H)], fill=(130, 160, 220))
    return img
def scene_sea_fills():   # Bhagiratha walks ahead; the river follows him over the ash heaps into the empty sea basin, which fills with light
    img = sky((200, 140, 110), (90, 70, 90), stars=0); img = add_glow(img, 800, 700, 260, (220, 170, 90)); d = ImageDraw.Draw(img)
    d.ellipse((740, 640, 860, 760), fill=(255, 230, 170)); S = (14, 10, 14); G = 1340
    d.rectangle((0, 960, W, 1100), fill=(120, 170, 210))   # the sea filling again
    for k in range(6): d.line((60 + k * 40, 980 + k * 20, 1020 - k * 40, 980 + k * 20), fill=(220, 235, 250), width=3)
    d.rectangle((0, 1100, W, H), fill=(60, 50, 52))
    d.polygon([(540, 1100), (620, 1100), (1000, H), (300, H)], fill=(140, 180, 220))   # the river running toward the sea
    for k in range(10): y = 1150 + k * 75; d.line((560 - k * 14, y, 640 + k * 30, y), fill=(230, 240, 255), width=3)
    for x, y in ((470, 1420), (760, 1520), (620, 1700)): d.chord((x - 60, y - 40, x + 60, y + 30), 180, 360, fill=(190, 200, 210))   # ash heaps washed in light
    img = add_glow(img, 600, 1550, 220, (130, 140, 160)); d = ImageDraw.Draw(img)
    person(d, 260, 1300, 1.15, -1, 0.4, S, arm_up=True)   # the king leading the way
    hh = 330 * 1.15; ht = 1300 - hh
    d.polygon([(238, ht + 10), (242, ht - 14), (250, ht - 2), (260, ht - 30), (270, ht - 2), (278, ht - 14), (282, ht + 10)], fill=(200, 150, 60))
    return img
def haveli(d, dawn=False, bricks=None):   # a three-storey Rajasthani haveli front; third-floor windows are bricked up
    B = (78, 62, 50) if dawn else (12, 10, 14)
    d.rectangle((140, 380, 940, 1320), fill=B)
    for cx in (230, 540, 850): d.rectangle((cx - 60, 330, cx + 60, 380), fill=B); d.pieslice((cx - 70, 250, cx + 70, 400), 180, 360, fill=B)   # chhatris
    for y in (560, 780, 1000): d.rectangle((120, y - 14, 960, y + 6), fill=(60, 46, 36) if dawn else (6, 5, 7))   # floor ledges
    rows = [(400, False), (600, True), (820, True)]
    for top, lit in rows:
        for k in range(4):
            x = 210 + k * 200; bricked = top == 400
            if bricked:
                d.rectangle((x, top + 40, x + 120, top + 150), fill=(110, 84, 64) if dawn else (16, 13, 16))
                d.pieslice((x, top - 10, x + 120, top + 90), 180, 360, fill=(110, 84, 64) if dawn else (16, 13, 16))
                if dawn:
                    for r in range(top + 44, top + 150, 22):
                        off = 0 if (r // 22) % 2 else 20
                        for xb in range(x + off, x + 120, 40): d.rectangle((xb, r, min(xb + 36, x + 120), r + 18), fill=(140, 104, 78))
            else:
                c = (230, 160, 70) if (lit and not dawn and (k + top // 100) % 2) else ((40, 30, 24) if dawn else (24, 18, 20))
                d.rectangle((x, top + 40, x + 120, top + 150), fill=c); d.pieslice((x, top - 10, x + 120, top + 90), 180, 360, fill=c)
    d.rectangle((470, 1100, 610, 1320), fill=(30, 20, 14) if dawn else (2, 2, 3)); d.pieslice((470, 1040, 610, 1160), 180, 360, fill=(30, 20, 14) if dawn else (2, 2, 3))   # main door
def scene_haveli_night():   # night in Jaipur: the haveli, lower windows lit, the third floor dark with no way up
    img = sky((12, 12, 30), (5, 4, 8), stars=140); img = moon(img, 860, 170, 55); d = ImageDraw.Draw(img)
    haveli(d); d.rectangle((0, 1320, W, H), fill=(6, 5, 6))
    img = add_glow(img, 540, 760, 360, (50, 32, 12)); return img
def scene_haveli_dawn():   # grey dawn: the third-floor windows are filled with bricks; Sahil looks up from the lane
    img = sky((120, 104, 110), (60, 50, 50), stars=0); d = ImageDraw.Draw(img)
    haveli(d, dawn=True); d.rectangle((0, 1320, W, H), fill=(50, 40, 34))
    person(d, 300, 1300, 0.55, 1, 0, col=(14, 10, 8)); return img
def bedroom(sit=False, glow_crack=False):   # dark bedroom: wooden ceiling beams, Sahil in bed, a wall clock at 2:40
    img = Image.fromarray(np.full((H, W, 3), (14, 12, 16), np.uint8)); d = ImageDraw.Draw(img)
    d.polygon([(0, 0), (W, 0), (W, 300), (0, 300)], fill=(22, 18, 16))
    for x in range(40, W, 150): d.rectangle((x, 0, x + 40, 300), fill=(32, 24, 18))   # beams
    d.line((300, 300, 420, 200, 520, 250, 640, 120), fill=(80, 130, 160) if glow_crack else (8, 6, 6), width=6)   # crack in the ceiling
    d.rectangle((760, 420, 960, 700), fill=(26, 30, 46)); d.line((860, 420, 860, 700), fill=(10, 8, 10), width=8)   # moonlit window
    cx, cy = 300, 540; d.ellipse((cx - 80, cy - 80, cx + 80, cy + 80), fill=(150, 140, 120), outline=(40, 30, 20), width=10)
    for k in range(12): a = k * math.pi / 6; d.line((cx + 62 * math.sin(a), cy - 62 * math.cos(a), cx + 70 * math.sin(a), cy - 70 * math.cos(a)), fill=(30, 24, 20), width=4)
    d.line((cx, cy, cx + 50 * math.sin(2.67 * math.pi / 6), cy - 50 * math.cos(2.67 * math.pi / 6)), fill=(20, 16, 14), width=9)   # hour hand ~2:40
    d.line((cx, cy, cx + 66 * math.sin(math.radians(240)), cy - 66 * math.cos(math.radians(240))), fill=(20, 16, 14), width=5)   # minute hand at 40
    d.rectangle((120, 1050, 960, 1180), fill=(40, 30, 24)); d.rectangle((120, 1180, 150, 1300), fill=(30, 22, 18)); d.rectangle((930, 1180, 960, 1300), fill=(30, 22, 18))   # bed
    d.rectangle((140, 1000, 340, 1060), fill=(120, 116, 110))   # pillow
    S = (4, 3, 4)
    if sit:
        d.ellipse((290, 760, 380, 860), fill=S); d.polygon([(260, 860), (420, 860), (440, 1060), (240, 1060)], fill=S)   # Sahil sitting up, looking at the ceiling
        d.polygon([(420, 1000), (900, 1010), (900, 1060), (420, 1060)], fill=(60, 50, 60))   # blanket over his legs
    else:
        d.ellipse((190, 950, 290, 1030), fill=S); d.polygon([(290, 980), (900, 990), (900, 1060), (290, 1060)], fill=(60, 50, 60))   # lying under a blanket
    img = add_glow(img, 860, 560, 260, (24, 28, 44))
    if glow_crack: img = add_glow(img, 470, 220, 260, (20, 40, 60))
    return img
def scene_bed_night(): return bedroom()
def scene_bed_sit(): return bedroom(sit=True, glow_crack=True)
def scene_raghu():   # the courtyard by day: old watchman Raghu kaka with turban and stick; Sahil beside him
    img = Image.fromarray(np.full((H, W, 3), (70, 56, 46), np.uint8)); d = ImageDraw.Draw(img)
    for k in range(3): x = 80 + k * 340; d.rectangle((x, 300, x + 240, 900), fill=(40, 30, 26)); d.pieslice((x, 180, x + 240, 420), 180, 360, fill=(40, 30, 26))   # arches
    d.rectangle((0, 1000, W, H), fill=(54, 42, 34)); S = (16, 11, 8)
    cx = 380; d.ellipse((cx - 55, 640, cx + 55, 750), fill=S); d.ellipse((cx - 72, 600, cx + 72, 680), fill=(160, 40, 30))   # red turban
    d.ellipse((cx - 30, 722, cx + 30, 734), fill=(170, 166, 156))   # grey moustache
    d.polygon([(cx - 95, 750), (cx + 95, 750), (cx + 120, 1300), (cx - 120, 1300)], fill=(150, 140, 120))
    d.line((cx + 140, 820, cx + 170, 1300), fill=(30, 20, 12), width=16); d.line((cx + 80, 840, cx + 140, 900), fill=S, width=26)   # stick
    person(d, 760, 1300, 1.7, 1, 0, col=S)
    return img
def scene_ceiling():   # looking up: the ceiling right above the bed, dust drifting from a crack
    img = Image.fromarray(np.full((H, W, 3), (20, 17, 16), np.uint8)); d = ImageDraw.Draw(img)
    for x in range(0, W, 220): d.rectangle((x, 0, x + 80, H), fill=(34, 26, 20))
    d.line((200, 300, 380, 520, 330, 700, 560, 880, 520, 1060, 760, 1240), fill=(4, 3, 3), width=12)
    rnd = random.Random(7)
    for k in range(80): x = 300 + rnd.randint(-120, 420); y = rnd.randint(500, 1300); d.ellipse((x, y, x + 6, y + 6), fill=(150, 146, 136))
    return add_glow(img, 540, 900, 420, (30, 26, 22))
def scene_pillow():   # close-up: white plaster dust on the pillow, a name drawn in it by a finger
    img = Image.fromarray(np.full((H, W, 3), (10, 8, 8), np.uint8)); d = ImageDraw.Draw(img)
    d.rounded_rectangle((120, 520, 960, 1160), radius=90, fill=(120, 116, 112))
    rnd = random.Random(3)
    for k in range(900): x = rnd.randint(180, 900); y = rnd.randint(580, 1100); d.ellipse((x, y, x + 5, y + 5), fill=(190, 186, 178))
    d.text((540, 830), "साहिल", fill=(60, 56, 54), font=_font(230, "Noto Sans Devanagari:bold"), anchor="mm")
    return add_glow(img, 540, 840, 500, (30, 30, 34))
def scene_wall_crack():   # Sahil stands at the bedroom wall, palm on it; icy blue air seeps from a crack
    img = Image.fromarray(np.full((H, W, 3), (16, 14, 18), np.uint8)); d = ImageDraw.Draw(img)
    d.rectangle((0, 0, W, 260), fill=(22, 18, 16))
    for x in range(40, W, 150): d.rectangle((x, 0, x + 40, 260), fill=(32, 24, 18))
    d.rectangle((0, 1180, W, H), fill=(10, 8, 9))
    d.line((640, 300, 690, 480, 650, 640, 710, 820, 670, 1000, 720, 1180), fill=(90, 150, 190), width=7)   # the crack
    for k in range(7):   # cold air wisps
        y = 380 + k * 110; d.arc((560 - k * 8, y, 760 + k * 6, y + 70), 200, 340, fill=(60, 100, 130), width=3)
    S = (4, 3, 4); person(d, 380, 1260, 2.3, 1, 0, col=S, arm_up=True)
    d.line((470, 700, 620, 640), fill=S, width=36)   # hand reaching to the wall
    return add_glow(img, 690, 740, 300, (20, 44, 66))
def scene_hidden_stairs():   # bricks pulled out of the wall: a narrow stone staircase climbs up into darkness
    img = Image.fromarray(np.full((H, W, 3), (18, 15, 16), np.uint8)); d = ImageDraw.Draw(img)
    d.rectangle((260, 180, 820, 1240), fill=(4, 3, 4))   # the opening
    for i in range(9):   # steps rising away
        t = i / 9; y = 1220 - i * 105; w = 260 - 120 * t
        d.rectangle((540 - w, y - 26, 540 + w, y), fill=(int(70 - 50 * t), int(60 - 44 * t), int(54 - 40 * t)))
    rnd = random.Random(11)
    for k in range(40):   # loose bricks on the floor and the broken edge
        x = rnd.randint(120, 960); y = rnd.randint(1240, 1300); d.rectangle((x, y, x + 60, y + 26), fill=(110, 80, 60))
    for y in range(180, 1240, 44):
        d.rectangle((200 + (y % 3) * 12, y, 262, y + 38), fill=(96, 72, 56)); d.rectangle((818, y, 880 - (y % 2) * 14, y + 38), fill=(96, 72, 56))
    person(d, 900, 1300, 1.4, -1, 0, col=(4, 3, 4))
    return add_glow(img, 540, 1080, 260, (40, 30, 20))
def scene_dust_prints():   # close-up: thick grey dust on a stone step; fresh prints, one clean, one dragged into a long smear
    img = Image.fromarray(np.full((H, W, 3), (92, 86, 80), np.uint8)); d = ImageDraw.Draw(img)
    rnd = random.Random(5)
    for k in range(2500): x = rnd.randint(0, W); y = rnd.randint(0, 1300); c = rnd.randint(78, 112); d.ellipse((x, y, x + 4, y + 4), fill=(c, c - 4, c - 8))
    d.rectangle((0, 1300, W, H), fill=(20, 18, 17))
    for fy in (1080, 600):   # clean left foot prints
        d.ellipse((300, fy, 420, fy + 200), fill=(40, 36, 34))
        for t in range(5): d.ellipse((300 + t * 24, fy - 40 + abs(t - 1) * 6, 324 + t * 24, fy - 12 + abs(t - 1) * 6), fill=(40, 36, 34))
    for fy in (860, 360):   # the dragged right foot: a long smear behind each print
        d.polygon([(620, fy + 40), (740, fy + 40), (760, fy + 420), (640, fy + 420)], fill=(58, 54, 50))
        d.ellipse((620, fy, 740, fy + 160), fill=(40, 36, 34))
    return add_glow(img, 540, 760, 520, (40, 34, 26))
def scene_stair_climb():   # Sahil climbs the narrow stairs with a lantern, his right leg dragging; a broken step below
    img = Image.fromarray(np.full((H, W, 3), (8, 7, 8), np.uint8)); d = ImageDraw.Draw(img)
    for i in range(12):
        y = 1300 - i * 95; x0 = 120 + i * 50
        d.rectangle((x0, y - 30, x0 + 520, y), fill=(52, 44, 40)); d.rectangle((x0, y, x0 + 520, y + 65), fill=(30, 26, 24))
    d.polygon([(220, 1180), (400, 1200), (380, 1240), (240, 1230)], fill=(8, 7, 8))   # broken step
    S = (3, 2, 3); x, y, s = 560, 960, 1.6; hh = 330 * s
    d.ellipse((x - 22 * s, y - hh, x + 22 * s, y - hh + 46 * s), fill=S)
    d.polygon([(x - 34 * s, y - hh + 50 * s), (x + 34 * s, y - hh + 50 * s), (x + 40 * s, y - hh * 0.42), (x - 40 * s, y - hh * 0.42)], fill=S)
    d.line((x - 14 * s, y - hh * 0.44, x - 30 * s, y - 40 * s), fill=S, width=40)   # left leg up on the next step
    d.line((x + 14 * s, y - hh * 0.44, x + 70 * s, y + 70 * s), fill=S, width=40)   # right leg dragging behind
    d.line((x + 30 * s, y - hh + 60 * s, x + 70 * s, y - hh * 0.5), fill=S, width=26)
    return img
def scene_upper_room():   # the sealed third-floor room: cobwebs, an old bed, a crack in the floor glowing from below
    img = Image.fromarray(np.full((H, W, 3), (12, 11, 12), np.uint8)); d = ImageDraw.Draw(img)
    for k in range(4):   # bricked windows
        x = 120 + k * 230; d.rectangle((x, 300, x + 140, 560), fill=(46, 34, 28)); d.pieslice((x, 240, x + 140, 360), 180, 360, fill=(46, 34, 28))
        for r in range(304, 560, 26): d.line((x, r, x + 140, r), fill=(28, 20, 16), width=3)
    d.line((0, 120, 260, 360), fill=(80, 80, 84), width=2); d.line((60, 0, 200, 300), fill=(80, 80, 84), width=2); d.line((0, 260, 180, 120), fill=(70, 70, 74), width=2)   # cobwebs
    d.rectangle((0, 900, W, H), fill=(34, 30, 28))
    d.line((180, 1260, 360, 1110, 520, 1150, 700, 1000, 900, 1040), fill=(250, 200, 120), width=10)   # glowing floor crack
    d.rectangle((640, 760, 960, 860), fill=(40, 32, 28)); d.rectangle((650, 860, 680, 940), fill=(28, 22, 18)); d.rectangle((920, 860, 950, 940), fill=(28, 22, 18))   # old bed
    person(d, 300, 1080, 1.1, 1, 0, col=(4, 3, 4))
    return add_glow(img, 540, 1110, 300, (70, 50, 24))
def scene_look_down():   # looking down through the floor crack: Sahil's own bed below, someone asleep in it, the clock at 2:40
    img = Image.fromarray(np.full((H, W, 3), (6, 5, 6), np.uint8))
    inner = bedroom().resize((W // 2 + 160, int((W // 2 + 160) * H / W)))
    m = Image.new("L", (W, H)); md = ImageDraw.Draw(m)
    md.polygon([(160, 300), (520, 260), (900, 340), (960, 700), (880, 1180), (500, 1260), (140, 1150), (100, 700)], fill=255)
    m = m.filter(ImageFilter.GaussianBlur(14))
    bg = Image.new("RGB", (W, H), (6, 5, 6)); bg.paste(inner, ((W - inner.width) // 2, 60))
    img = Image.composite(bg, img, m); d = ImageDraw.Draw(img)
    rnd = random.Random(9)
    for k in range(30): x = rnd.randint(0, W); d.line((x, 0, x + rnd.randint(-80, 80), rnd.randint(150, 400)), fill=(30, 26, 24), width=4)   # splintered boards
    return add_glow(img, 540, 760, 360, (40, 34, 26))
def scene_stairs_gone():   # the way back down is gone: a solid brick wall, Sahil with both hands on it, his lantern on the floor
    img = Image.fromarray(np.full((H, W, 3), (14, 12, 13), np.uint8)); d = ImageDraw.Draw(img)
    for r, y in enumerate(range(0, 1240, 62)):
        for x in range(-60 if r % 2 else 0, W, 124):
            c = 44 + (r * 7 + x // 124 * 13) % 14; d.rectangle((x + 3, y + 3, x + 121, y + 59), fill=(c + 18, c - 2, c - 12))
    d.rectangle((0, 1240, W, H), fill=(18, 15, 14)); S = (4, 3, 4)
    person(d, 540, 1290, 2.3, 1, 0, col=S)
    for sx in (-1, 1): d.line((540 + sx * 60, 700, 540 + sx * 190, 640, 540 + sx * 200, 500), fill=S, width=38, joint="curve"); d.ellipse((540 + sx * 200 - 30, 450, 540 + sx * 200 + 30, 520), fill=S)
    return img
def scene_tally():   # close-up of the brick wall: hundreds of nail-scratched tally marks, and the name below them
    img = Image.fromarray(np.full((H, W, 3), (30, 20, 17), np.uint8)); d = ImageDraw.Draw(img); rnd = random.Random(21)
    for r, y in enumerate(range(0, H, 110)):
        for x in range(-110 if r % 2 else 0, W, 220):
            c = rnd.randint(50, 64); d.rectangle((x + 5, y + 5, x + 215, y + 105), fill=(c + 20, c - 8, c - 20))
    for row in range(5):
        for g in range(6):
            x = 90 + g * 155; y = 400 + row * 105
            for k in range(4): d.line((x + k * 24 + rnd.randint(-4, 4), y, x + k * 24 + rnd.randint(-4, 4), y + 72), fill=(205, 196, 180), width=5)
            d.line((x - 12, y + 60, x + 88, y + 12), fill=(205, 196, 180), width=5)
    d.text((540, 1080), "साहिल", fill=(222, 212, 196), font=_font(190, "Noto Sans Devanagari:bold"), anchor="mm")
    return add_glow(img, 540, 800, 520, (34, 24, 10))
def scene_many_sahils():   # the loop: the sealed room with a line of fading Sahils, one for every night, all dragging one foot
    img = Image.fromarray(np.full((H, W, 3), (14, 14, 20), np.uint8)); d = ImageDraw.Draw(img)
    for k in range(4):
        x = 100 + k * 240; d.rectangle((x, 330, x + 150, 590), fill=(46, 34, 28)); d.pieslice((x, 270, x + 150, 390), 180, 360, fill=(46, 34, 28))
        for r in range(334, 590, 26): d.line((x, r, x + 150, r), fill=(28, 20, 16), width=3)
    d.rectangle((0, 900, W, H), fill=(36, 32, 32))
    for k in range(6):   # far and pale first, near and black last
        t = k / 5; c = int(88 * (1 - t)); col = (c + 3, c + 5, int(c * 1.25) + 6); x = 940 - 690 * t; s = 0.8 + 1.15 * t; y = 960 + 320 * t
        hh = 330 * s; d.ellipse((x - 24 * s, y - hh, x + 24 * s, y - hh + 50 * s), fill=col)
        d.polygon([(x - 36 * s, y - hh + 54 * s), (x + 36 * s, y - hh + 54 * s), (x + 34 * s, y - hh * 0.42), (x - 34 * s, y - hh * 0.42)], fill=col)
        d.line((x - 12 * s, y - hh * 0.44, x - 24 * s, y), fill=col, width=int(26 * s))
        d.line((x + 12 * s, y - hh * 0.44, x + 72 * s, y - 4 * s), fill=col, width=int(26 * s))   # the dragged leg trails behind
        for sx in (-1, 1): d.line((x + sx * 34 * s, y - hh + 62 * s, x + sx * 46 * s, y - hh * 0.42), fill=col, width=int(15 * s))
    return add_glow(img, 780, 860, 330, (22, 30, 46))
def scene_mouth_shut():   # close-up: Sahil in the light from the floor crack, wide eyes, both hands clamped over his mouth
    img = Image.fromarray(np.full((H, W, 3), (9, 8, 10), np.uint8)); d = ImageDraw.Draw(img)
    skin, dark = (112, 80, 58), (74, 50, 36)
    d.polygon([(180, 1420), (320, 1150), (760, 1150), (900, 1420), (900, H), (180, H)], fill=(24, 26, 34))
    d.rectangle((460, 1010, 620, 1190), fill=dark)
    d.ellipse((330, 440, 750, 1100), fill=skin); d.pieslice((305, 390, 775, 920), 180, 360, fill=(6, 5, 6)); d.ellipse((345, 580, 735, 760), fill=skin)   # face and hair
    for sx in (-1, 1):
        ex = 540 + sx * 95
        d.line((ex - 55, 672 - sx * 12, ex + 55, 672 + sx * 12), fill=(10, 8, 8), width=13)
        d.ellipse((ex - 50, 700, ex + 50, 768), fill=(226, 220, 208)); d.ellipse((ex - 17, 716, ex + 17, 750), fill=(8, 6, 6))
    d.polygon([(540, 760), (512, 850), (568, 850)], fill=dark)
    for sx, base in ((-1, (134, 98, 72)), (1, (124, 90, 66))):   # palms from both sides, fingers across the mouth
        d.line((540 + sx * 330, 1330, 540 + sx * 185, 985), fill=(24, 26, 34), width=120)
        d.ellipse((540 + sx * 175 - 85, 870, 540 + sx * 175 + 85, 1060), fill=base)
        for k in range(4):
            y = 876 + k * 44; x0, x1 = sorted((540 + sx * 170, 540 - sx * (40 - k * 8)))
            d.rounded_rectangle((x0, y, x1, y + 40), radius=20, fill=base, outline=dark, width=3)
    return add_glow(img, 540, 1000, 420, (50, 32, 10))
def scene_bed_after(): return bedroom(sit=True)   # back in his own bed, the crack gone dark
def scene_mother_door():   # the bedroom door open on a dim lit corridor: Sahil's mother in a saree in the doorway, Sahil in front
    img = Image.fromarray(np.full((H, W, 3), (13, 11, 15), np.uint8)); d = ImageDraw.Draw(img)
    d.rectangle((0, 0, W, 260), fill=(22, 18, 16)); d.rectangle((0, 1240, W, H), fill=(10, 8, 9))
    for x in range(40, W, 150): d.rectangle((x, 0, x + 40, 260), fill=(32, 24, 18))
    d.rectangle((460, 420, 900, 1240), fill=(44, 30, 20)); d.rectangle((490, 450, 870, 1240), fill=(150, 104, 54))   # frame, lit corridor
    d.polygon([(870, 450), (1010, 400), (1010, 1300), (870, 1240)], fill=(34, 24, 17)); d.ellipse((980, 850, 1000, 872), fill=(120, 96, 50))   # open door leaf
    d.polygon([(490, 1240), (870, 1240), (980, 1420), (300, 1420)], fill=(40, 28, 18))
    woman(d, 680, 1240, 1.75, (40, 14, 20)); person(d, 240, 1320, 1.9, 1, 0, col=(3, 3, 4))
    return add_glow(img, 680, 800, 300, (50, 32, 12))
# ---------- पाँचवीं थाली (Dastak Series 10, reel 28); katakana keys ト onwards ----------
RED_J = (134, 22, 22)
def courier(d, x, y, s, bag=True, col=(5, 4, 5), jacket=RED_J):   # delivery boy from behind: red jacket, cap, square food bag on his back
    hh = 330 * s
    for q in (-1, 1): d.line((x + q * 15 * s, y - hh * 0.44, x + q * 17 * s, y), fill=col, width=int(26 * s) + 1)
    d.rounded_rectangle((x - 44 * s, y - hh + 50 * s, x + 44 * s, y - hh * 0.38), radius=int(16 * s), fill=jacket)
    for q in (-1, 1): d.line((x + q * 42 * s, y - hh + 66 * s, x + q * 50 * s, y - hh * 0.42), fill=jacket, width=int(19 * s) + 1)
    d.ellipse((x - 24 * s, y - hh - 2 * s, x + 24 * s, y - hh + 50 * s), fill=col)
    d.pieslice((x - 27 * s, y - hh - 8 * s, x + 27 * s, y - hh + 46 * s), 180, 360, fill=jacket)
    if bag:
        d.rounded_rectangle((x - 38 * s, y - hh + 62 * s, x + 38 * s, y - hh + 146 * s), radius=int(6 * s), fill=(20, 14, 14), outline=(70, 26, 24), width=max(2, int(4 * s)))
def thali(d, cx, cy, r, food=True):   # steel plate seen at an angle, with katoris
    d.ellipse((cx - r, cy - r * 0.36, cx + r, cy + r * 0.36), fill=(120, 124, 130), outline=(190, 194, 200), width=max(2, int(r * 0.05)))
    d.ellipse((cx - r * 0.82, cy - r * 0.27, cx + r * 0.82, cy + r * 0.27), fill=(88, 92, 98))
    if food:
        for q, c in ((-0.45, (150, 84, 20)), (0.02, (170, 140, 60)), (0.47, (90, 100, 40))):
            d.ellipse((cx + q * r - r * 0.2, cy - r * 0.17, cx + q * r + r * 0.2, cy + r * 0.06), fill=c, outline=(170, 174, 180), width=2)
        d.ellipse((cx - r * 0.4, cy + r * 0.02, cx + r * 0.3, cy + r * 0.22), fill=(190, 150, 96))
def padlock(d, cx, cy, s, col=(96, 58, 32)):   # rusty lock on a chain
    d.arc((cx - 26 * s, cy - 62 * s, cx + 26 * s, cy + 6 * s), 180, 360, fill=(120, 84, 56), width=int(11 * s))
    d.rounded_rectangle((cx - 40 * s, cy - 26 * s, cx + 40 * s, cy + 40 * s), radius=int(8 * s), fill=col, outline=(140, 88, 50), width=max(2, int(3 * s)))
    d.ellipse((cx - 8 * s, cy - 6 * s, cx + 8 * s, cy + 10 * s), fill=(10, 6, 4)); d.rectangle((cx - 3 * s, cy + 2 * s, cx + 3 * s, cy + 24 * s), fill=(10, 6, 4))
def old_door(d, x0, y0, x1, y1, lock=True):   # double-leaf wooden door with studs, chained and locked
    d.rectangle((x0 - 26, y0 - 26, x1 + 26, y1), fill=(30, 24, 22)); d.rectangle((x0, y0, x1, y1), fill=(52, 38, 28))
    m = (x0 + x1) // 2
    for a, b in ((x0, m), (m, x1)):
        for k in range(3):
            h = (y1 - y0) / 3; d.rectangle((a + 22, y0 + k * h + 20, b - 22, y0 + (k + 1) * h - 16), fill=(42, 30, 22), outline=(26, 18, 14), width=4)
    d.line((m, y0, m, y1), fill=(14, 10, 8), width=7)
    if lock:
        cy = int(y0 + (y1 - y0) * 0.5); d.line((m - 70, cy - 40, m + 70, cy - 40), fill=(104, 82, 62), width=12); padlock(d, m, cy + 10, 1.0)
def scene_locked_house():   # foggy winter lane: the dark old house, chained door, dry vines; Deepak's scooter in front
    img = sky((22, 27, 40), (10, 11, 17), stars=30); img = moon(img, 850, 470, 55); d = ImageDraw.Draw(img); G = 1240
    d.rectangle((150, 560, 930, G), fill=(15, 14, 18)); d.rectangle((120, 530, 960, 570), fill=(22, 20, 25))
    for wx in (220, 730): d.rectangle((wx, 660, wx + 130, 830), fill=(5, 5, 7), outline=(34, 30, 34), width=7); d.line((wx, 700, wx + 130, 800), fill=(42, 34, 30), width=16); d.line((wx, 800, wx + 130, 690), fill=(42, 34, 30), width=16)
    old_door(d, 430, 800, 650, G)
    d.rectangle((0, G, W, H), fill=(11, 11, 14)); tree(d, 60, G + 10, 900, (4, 4, 6))
    img = add_glow(img, 800, 1190, 150, (96, 78, 40)); d = ImageDraw.Draw(img); S = (4, 4, 5)   # scooter with its headlight on
    for wx in (770, 960): d.ellipse((wx - 42, 1200, wx + 42, 1284), fill=S, outline=(44, 44, 48), width=6)
    d.polygon([(770, 1230), (800, 1110), (830, 1110), (850, 1200), (920, 1200), (930, 1140), (1010, 1140), (1000, 1240)], fill=(60, 14, 14))
    d.line((800, 1115, 778, 1070, 820, 1062), fill=S, width=12); d.rectangle((920, 1040, 1020, 1140), fill=(92, 18, 18)); d.ellipse((776, 1100, 808, 1136), fill=(255, 230, 150))
    return img
def scene_at_door():   # Deepak from behind, right at the locked door, four thalis at his feet
    img = Image.fromarray(np.full((H, W, 3), (17, 16, 20), np.uint8)); d = ImageDraw.Draw(img)
    brick_wall(d, 0, 0, W, 1230, (24, 20, 22), (17, 14, 16)); d.rectangle((0, 1230, W, H), fill=(12, 11, 13))
    old_door(d, 330, 480, 750, 1230); courier(d, 300, 1310, 2.0)
    for k in range(4): thali(d, 500 + k * 140, 1255 + (k % 2) * 24, 74)
    return add_glow(img, 620, 1100, 330, (56, 38, 14))
def scene_slip():   # close-up: the order slip in a hand
    img = Image.fromarray(np.full((H, W, 3), (14, 11, 11), np.uint8)); img = add_glow(img, 540, 850, 500, (54, 36, 16)); d = ImageDraw.Draw(img)
    d.polygon([(210, 520), (880, 490), (900, 1180), (190, 1200)], fill=(214, 202, 172))
    f1, f2 = _font(62, "Noto Sans Devanagari:bold"), _font(78, "Noto Sans Devanagari:bold")
    d.text((545, 585), "ऑर्डर: 4 थाली", font=f1, fill=(60, 48, 40), anchor="mm"); d.line((250, 655, 850, 640), fill=(120, 104, 84), width=4)
    d.text((545, 750), "3 बार दस्तक देना", font=f2, fill=(30, 24, 24), anchor="mm")
    d.text((545, 890), "पीछे मुड़कर", font=f2, fill=(140, 14, 16), anchor="mm"); d.text((545, 1000), "मत देखना", font=f2, fill=(140, 14, 16), anchor="mm")
    d.text((545, 1120), "समय: रात 12:00", font=f1, fill=(60, 48, 40), anchor="mm")
    d.ellipse((800, 900, 980, 1010), fill=(120, 84, 60)); d.rounded_rectangle((880, 890, W + 40, 1240), radius=50, fill=(120, 84, 60)); d.rectangle((960, 1000, W, 1400), fill=RED_J)
    return img
def scene_door_opens():   # Deepak walks towards us; behind him the locked door has come ajar, dim red light and long fingers on its edge
    img = Image.fromarray(np.full((H, W, 3), (15, 14, 18), np.uint8)); d = ImageDraw.Draw(img)
    brick_wall(d, 0, 0, W, 1130, (23, 20, 23), (16, 14, 17)); d.rectangle((0, 1130, W, H), fill=(11, 10, 13))
    old_door(d, 480, 540, 800, 1130, lock=False); d.polygon([(640, 540), (735, 540), (735, 1130), (640, 1130)], fill=(92, 26, 14)); d.polygon([(735, 540), (800, 520), (800, 1160), (735, 1130)], fill=(36, 26, 20))
    d.polygon([(640, 1130), (735, 1130), (840, 1290), (560, 1290)], fill=(44, 16, 11))
    for k in range(4): d.rounded_rectangle((722, 760 + k * 27, 796 - abs(k - 1) * 9, 780 + k * 27), radius=9, fill=(172, 166, 158))
    img = add_glow(img, 690, 830, 230, (80, 20, 8)); d = ImageDraw.Draw(img)
    x, y, s = 290, 1420, 2.5; hh = 330 * s   # Deepak, facing us
    courier(d, x, y, s, bag=False); d.ellipse((x - 54, y - hh + 14, x + 54, y - hh + 126), fill=(122, 86, 62)); d.pieslice((x - 68, y - hh - 24, x + 68, y - hh + 100), 180, 360, fill=RED_J); d.rectangle((x - 72, y - hh + 36, x + 72, y - hh + 48), fill=(94, 14, 14))
    for ex in (-24, 24): d.ellipse((x + ex - 14, y - hh + 60, x + ex + 14, y - hh + 80), fill=(232, 226, 214)); d.ellipse((x + ex - 5 + 5, y - hh + 64, x + ex + 9, y - hh + 77), fill=(8, 6, 6))
    d.ellipse((x - 11, y - hh + 98, x + 11, y - hh + 110), fill=(50, 22, 20))
    return img
def scene_clean_plates():   # grey foggy morning: four washed empty thalis in a row on the step; the door chained with the same rusty lock
    img = Image.fromarray(np.full((H, W, 3), (78, 82, 90), np.uint8)); d = ImageDraw.Draw(img)
    brick_wall(d, 0, 0, W, 1060, (72, 64, 64), (60, 54, 55)); old_door(d, 330, 350, 750, 1060, lock=False)
    d.line((400, 700, 680, 700), fill=(124, 100, 78), width=20); padlock(d, 540, 790, 2.1, (122, 70, 36))
    d.rectangle((0, 1060, W, H), fill=(52, 54, 60)); d.rectangle((60, 1060, 1020, 1100), fill=(92, 94, 100))
    for k in range(4): thali(d, 195 + k * 230, 1190, 108, food=False); d.arc((130 + k * 230, 1160, 260 + k * 230, 1212), 190, 260, fill=(236, 240, 244), width=5)
    return img
def dhaba_counter():   # Kishor ji's small city dhaba: bulb, tandoor, the owner behind the counter
    img = Image.fromarray(np.full((H, W, 3), (13, 9, 8), np.uint8)); img = add_glow(img, 560, 560, 520, (112, 76, 30)); img = add_glow(img, 960, 1010, 210, (150, 56, 12)); d = ImageDraw.Draw(img)
    d.line((560, 0, 560, 470), fill=(10, 8, 8), width=5); d.ellipse((530, 465, 590, 535), fill=(255, 226, 150))
    d.rectangle((60, 640, 330, 652), fill=(50, 34, 22))
    for k in range(4): d.rounded_rectangle((75 + k * 62, 570, 121 + k * 62, 640), radius=8, fill=(94, 84, 74))
    x, y, s = 660, 1330, 2.0; hh = 330 * s; skin = (116, 82, 58)   # Kishor ji: heavy, moustache, white kurta
    d.rounded_rectangle((x - 125, y - hh + 120, x + 125, y), radius=50, fill=(150, 142, 126)); d.ellipse((x - 60, y - hh - 10, x + 60, y - hh + 130), fill=skin); d.pieslice((x - 64, y - hh - 18, x + 64, y - hh + 90), 180, 360, fill=(70, 68, 68))
    for ex in (-25, 25): d.ellipse((x + ex - 9, y - hh + 44, x + ex + 9, y - hh + 56), fill=(12, 8, 8))
    d.polygon([(x - 42, y - hh + 92), (x, y - hh + 76), (x + 42, y - hh + 92), (x, y - hh + 94)], fill=(52, 48, 48))
    return img
def scene_owner():   # Kishor ji pushes a fat fold of notes over the counter to Deepak
    img = dhaba_counter(); d = ImageDraw.Draw(img); courier(d, 250, 1420, 2.4)
    d.rectangle((390, 1120, W, 1480), fill=(48, 31, 20)); d.rectangle((390, 1105, W, 1125), fill=(84, 56, 34))
    d.line((560, 910, 520, 1085), fill=(150, 142, 126), width=44); d.ellipse((475, 1060, 545, 1110), fill=(116, 82, 58))
    for k in range(4): d.rectangle((418 + k * 5, 1088 - k * 9, 518 + k * 5, 1098 - k * 9), fill=(150, 160, 110), outline=(80, 90, 56))
    return img
def scene_five_order():   # the counter: five packed thalis in a row, the fifth set apart with a slip on it
    img = dhaba_counter(); d = ImageDraw.Draw(img)
    d.rectangle((0, 1010, W, 1400), fill=(48, 31, 20)); d.rectangle((0, 995, W, 1018), fill=(84, 56, 34))
    for k in range(4): thali(d, 130 + k * 185, 1090, 86)
    img = add_glow(img, 890, 1190, 190, (120, 34, 20)); d = ImageDraw.Draw(img); thali(d, 890, 1190, 128); d.polygon([(840, 1090), (960, 1080), (965, 1150), (845, 1160)], fill=(214, 202, 172))
    return img
def scene_keyhole_peek():   # Deepak bent down, his eye at the keyhole; a thread of red light falls on his face
    img = Image.fromarray(np.full((H, W, 3), (15, 13, 16), np.uint8)); d = ImageDraw.Draw(img)
    d.rectangle((560, 0, W, H), fill=(44, 32, 24))
    for y0 in (60, 480, 940): d.rectangle((640, y0, 1040, y0 + 370), fill=(36, 26, 20), outline=(22, 16, 12), width=6)
    d.rectangle((560, 0, 578, H), fill=(20, 14, 11)); d.rounded_rectangle((590, 700, 670, 900), radius=14, fill=(96, 74, 46))
    d.ellipse((614, 756, 646, 790), fill=(255, 110, 60)); d.polygon([(624, 780), (636, 780), (644, 836), (616, 836)], fill=(255, 110, 60))
    d.polygon([(-60, H), (40, 1010), (250, 940), (400, 1060), (440, H)], fill=RED_J); d.rectangle((250, 910, 340, 1020), fill=(84, 58, 42))
    d.ellipse((210, 600, 480, 960), fill=(118, 84, 60)); d.polygon([(470, 760), (515, 820), (466, 836)], fill=(118, 84, 60))
    d.pieslice((190, 560, 490, 860), 180, 360, fill=RED_J); d.rounded_rectangle((420, 690, 560, 714), radius=10, fill=(94, 14, 14)); d.rectangle((200, 716, 270, 830), fill=(10, 8, 8))
    d.ellipse((402, 742, 466, 786), fill=(236, 228, 214)); d.ellipse((436, 750, 464, 780), fill=(8, 6, 6)); d.ellipse((410, 868, 452, 900), fill=(48, 22, 20))
    img = add_glow(img, 590, 780, 190, (110, 34, 12)); return img
def keyhole_room():   # what is inside: four men in the same red delivery jackets sit round a cloth, heads bowed, eyes only pale dots
    img = Image.fromarray(np.full((H, W, 3), (26, 12, 11), np.uint8)); img = add_glow(img, 540, 760, 420, (120, 48, 18)); d = ImageDraw.Draw(img)
    d.rectangle((0, 1010, W, H), fill=(32, 18, 15)); d.ellipse((190, 1010, 890, 1240), fill=(86, 72, 62))
    for x, y, s in ((400, 1040, 1.35), (680, 1040, 1.35), (240, 1160, 1.65), (840, 1160, 1.65)):
        d.ellipse((x - 96 * s, y - 60 * s, x + 96 * s, y + 14 * s), fill=(12, 8, 9)); d.rounded_rectangle((x - 58 * s, y - 200 * s, x + 58 * s, y - 24 * s), radius=int(24 * s), fill=(150, 26, 24))
        d.ellipse((x - 32 * s, y - 266 * s, x + 32 * s, y - 186 * s), fill=(9, 6, 7)); d.pieslice((x - 36 * s, y - 276 * s, x + 36 * s, y - 204 * s), 180, 360, fill=(116, 18, 18))
        for q in (-1, 1): d.ellipse((x + q * 13 * s - 5, y - 226 * s, x + q * 13 * s + 5, y - 226 * s + 9), fill=(226, 214, 190))
    for x, y in ((420, 1075), (660, 1075), (360, 1150), (720, 1150)): thali(d, x, y, 62)
    return img
def through_keyhole(img):   # black mask with a big keyhole opening
    m = Image.new("L", (W, H), 0); q = ImageDraw.Draw(m); q.ellipse((90, 420, 990, 1290), fill=255); q.polygon([(400, 1150), (680, 1150), (800, 1700), (280, 1700)], fill=255)
    return Image.composite(img, Image.new("RGB", (W, H), (3, 2, 3)), m.filter(ImageFilter.GaussianBlur(10)))
def scene_four_inside(): return through_keyhole(keyhole_room())
def scene_fifth_plate():   # closer: the empty fifth plate at the empty place, lit; red sleeves on both sides
    img = Image.fromarray(np.full((H, W, 3), (24, 12, 11), np.uint8)); d = ImageDraw.Draw(img)
    d.ellipse((-60, 640, 1140, 1500), fill=(84, 70, 60)); img = add_glow(img, 540, 1000, 330, (110, 70, 34)); d = ImageDraw.Draw(img)
    for sx in (-1, 1):
        cx = 540 + sx * 420; d.rounded_rectangle((cx - 170, 480, cx + 170, 1000), radius=90, fill=(140, 24, 22)); d.line((cx - sx * 40, 860, 540 + sx * 270, 1010), fill=(140, 24, 22), width=86)
        d.ellipse((540 + sx * 250 - 48, 975, 540 + sx * 250 + 48, 1050), fill=(158, 150, 142))
        for k in range(4): d.line((540 + sx * 235, 995 + k * 16, 540 + sx * 178, 1005 + k * 17), fill=(158, 150, 142), width=13)   # both hands point at it
    thali(d, 540, 1100, 200, food=False); d.arc((380, 1040, 700, 1150), 190, 250, fill=(240, 240, 240), width=6)
    return img
def scene_name_slip():   # close-up of the fifth plate's slip: his own name
    img = Image.fromarray(np.full((H, W, 3), (12, 8, 8), np.uint8)); img = add_glow(img, 540, 860, 480, (86, 26, 16)); d = ImageDraw.Draw(img)
    thali(d, 540, 1130, 430); d.polygon([(230, 600), (840, 570), (862, 1010), (222, 1035)], fill=(216, 204, 174))
    d.text((542, 685), "थाली नंबर 5", font=_font(66, "Noto Sans Devanagari:bold"), fill=(60, 48, 40), anchor="mm")
    d.text((542, 865), "दीपक", font=_font(200, "Noto Sans Devanagari:bold"), fill=(150, 12, 14), anchor="mm")
    return img
# ---------- पाँचवीं थाली Part 2 (Dastak reel 29); katakana keys マ onwards ----------
def firework(d, cx, cy, r, col, n=18):
    for k in range(n):
        a = k * 2 * math.pi / n
        for q in range(3, 11): rr = r * q / 10; z = 1.5 + q * 0.45; x, y = cx + rr * math.cos(a), cy + rr * math.sin(a) + (q / 10) ** 2 * r * 0.16; d.ellipse((x - z, y - z, x + z, y + z), fill=tuple(int(c * (0.35 + q * 0.065)) for c in col))
def scene_ny_ride():   # 31 Dec, 11:45 pm: fireworks over the lit city; Deepak rides his scooter down an empty lane
    img = sky((30, 24, 54), (16, 12, 26), stars=30)
    for cx, cy, r, c in ((230, 560, 170, (255, 190, 80)), (800, 520, 200, (240, 90, 90)), (540, 720, 120, (120, 210, 255))):
        img = add_glow(img, cx, cy, r, tuple(v // 5 for v in c)); d = ImageDraw.Draw(img); firework(d, cx, cy, r, c)
    d = ImageDraw.Draw(img); random.seed(29)
    for x in range(0, W, 120):
        t = random.randint(850, 1010); d.rectangle((x, t, x + 112, 1200), fill=(12, 10, 18))
        for wy in range(t + 24, 1170, 44):
            for wx in (x + 18, x + 64):
                if random.random() < 0.6: d.rectangle((wx, wy, wx + 24, wy + 22), fill=(190, 140, 60))
    d.rectangle((0, 1200, W, H), fill=(18, 16, 22)); d.polygon([(420, 1200), (660, 1200), (980, H), (100, H)], fill=(28, 25, 32))
    img = add_glow(img, 540, 1160, 230, (90, 66, 30)); d = ImageDraw.Draw(img)
    d.rounded_rectangle((522, 1240, 558, 1330), radius=16, fill=(4, 4, 5)); d.rounded_rectangle((478, 1130, 602, 1262), radius=26, fill=(96, 20, 20)); d.rectangle((516, 1216, 564, 1236), fill=(255, 60, 40))
    courier(d, 540, 1290, 1.45)
    for q in (-1, 1): d.line((540 + q * 62, 1050, 540 + q * 104, 1100), fill=RED_J, width=24); d.ellipse((540 + q * 122 - 20, 1010, 540 + q * 122 + 20, 1044), fill=(60, 64, 72)); d.line((540 + q * 122, 1040, 540 + q * 100, 1110), fill=(4, 4, 5), width=8)
    return img
def scene_at_door5():   # same door, five thalis this time, the fifth nearest to him
    img = Image.fromarray(np.full((H, W, 3), (17, 16, 20), np.uint8)); d = ImageDraw.Draw(img)
    brick_wall(d, 0, 0, W, 1230, (24, 20, 22), (17, 14, 16)); d.rectangle((0, 1230, W, H), fill=(12, 11, 13))
    old_door(d, 330, 480, 750, 1230); courier(d, 215, 1310, 2.0)
    for k in range(5): thali(d, 400 + k * 145, 1255 + (k % 2) * 24, 70)
    return add_glow(img, 620, 1100, 330, (56, 38, 14))
def scene_knock_back():   # close on the chained door: dust jumps off it, something hits it from inside; red light in the gap
    img = Image.fromarray(np.full((H, W, 3), (14, 12, 15), np.uint8)); d = ImageDraw.Draw(img); old_door(d, 110, 300, 970, 1560, lock=False)
    d.line((540, 300, 540, 1560), fill=(190, 52, 24), width=9); img = add_glow(img, 540, 900, 320, (80, 20, 8)); d = ImageDraw.Draw(img)
    d.line((330, 830, 540, 900, 750, 830), fill=(116, 92, 70), width=26, joint="curve"); padlock(d, 540, 990, 2.4)
    random.seed(4)
    for k in range(110): x, y, r = random.gauss(540, 190), random.uniform(480, 1300), random.uniform(1.5, 5); d.ellipse((x - r, y - r, x + r, y + r), fill=(150, 124, 96))
    for q in (-1, 1):
        for k in range(3): x = 540 + q * (250 + k * 42); d.arc((x - 90, 560, x + 90, 780), 300 if q > 0 else 120, 420 if q > 0 else 240, fill=(130, 92, 60), width=8)
    return img
def jacket(d, cx, top, s, col=RED_J):   # an empty red delivery jacket hanging from a nail
    d.ellipse((cx - 9 * s, top - 30 * s, cx + 9 * s, top - 12 * s), fill=(150, 140, 124)); d.line((cx, top - 20 * s, cx, top + 10 * s), fill=(150, 140, 124), width=max(2, int(4 * s)))
    dk = tuple(int(c * 0.6) for c in col)
    for q in (-1, 1): d.polygon([(cx + q * 50 * s, top + 12 * s), (cx + q * 92 * s, top + 50 * s), (cx + q * 100 * s, top + 250 * s), (cx + q * 66 * s, top + 252 * s)], fill=dk)
    d.polygon([(cx - 26 * s, top), (cx + 26 * s, top), (cx + 74 * s, top + 26 * s), (cx + 70 * s, top + 280 * s), (cx - 70 * s, top + 280 * s), (cx - 74 * s, top + 26 * s)], fill=col)
    d.line((cx, top + 6 * s, cx, top + 280 * s), fill=dk, width=max(2, int(5 * s)))
def room_wall():
    img = Image.fromarray(np.full((H, W, 3), (34, 25, 24), np.uint8)); d = ImageDraw.Draw(img); random.seed(8)
    for k in range(26): x, y = random.randint(0, W), random.randint(200, 1250); d.ellipse((x - 90, y - 46, x + 90, y + 46), fill=(30 + k % 3 * 3, 23, 22))
    d.rectangle((0, 1290, W, H), fill=(17, 12, 12)); return add_glow(img, 540, 800, 480, (74, 46, 24))
def scene_jackets():   # inside: four empty red jackets hang in a row; Deepak small below with his phone torch
    img = room_wall(); d = ImageDraw.Draw(img)
    for k in range(4): jacket(d, 165 + k * 250, 590, 1.12)
    courier(d, 540, 1500, 1.7, bag=False); return img
def scene_jacket_dates():   # nails with name plates: the years 2018-2024, then the empty fifth nail with 2026
    img = room_wall(); d = ImageDraw.Draw(img); f, g = _font(44, "Noto Sans Devanagari:bold"), _font(62, "Noto Sans Devanagari:bold")
    for k, y in enumerate((2018, 2020, 2022, 2024)):
        cx, top = (280 if k % 2 == 0 else 800), 480 + (k // 2) * 285
        jacket(d, cx, top, 0.62); d.rectangle((cx - 125, top + 184, cx + 125, top + 250), fill=(206, 192, 160)); d.text((cx, top + 217), f"31 दिसं. {y}", font=f, fill=(50, 30, 26), anchor="mm")
    img = add_glow(img, 540, 1130, 200, (110, 26, 14)); d = ImageDraw.Draw(img)
    d.ellipse((528, 1066, 552, 1090), fill=(200, 190, 170)); d.rectangle((345, 1130, 735, 1230), fill=(216, 202, 170)); d.text((540, 1180), "31 दिसं. 2026", font=g, fill=(150, 12, 14), anchor="mm")
    return img
def scene_boys_photo():   # framed old photo: Kishor ji smiling in the middle, two red-jacket boys on each side
    img = room_wall(); d = ImageDraw.Draw(img); d.rectangle((90, 500, 990, 1270), fill=(70, 46, 26)); d.rectangle((125, 535, 955, 1235), fill=(150, 128, 92)); d.rectangle((125, 1120, 955, 1235), fill=(116, 94, 64))
    skin = (112, 80, 56)
    for x in (225, 385, 695, 855):
        d.rounded_rectangle((x - 62, 830, x + 62, 1130), radius=24, fill=(142, 34, 28)); d.ellipse((x - 42, 728, x + 42, 840), fill=skin); d.pieslice((x - 46, 716, x + 46, 816), 180, 360, fill=(120, 24, 22))
        for q in (-15, 15): d.ellipse((x + q - 5, 778, x + q + 5, 788), fill=(20, 12, 10))
    x = 540; d.line((300, 868, 470, 850), fill=(222, 212, 190), width=36); d.line((610, 850, 780, 868), fill=(222, 212, 190), width=36)
    for hx in (290, 790): d.ellipse((hx - 24, 846, hx + 24, 890), fill=skin)
    d.rounded_rectangle((x - 95, 800, x + 95, 1160), radius=40, fill=(222, 212, 190)); d.ellipse((x - 56, 655, x + 56, 800), fill=skin); d.pieslice((x - 60, 645, x + 60, 755), 180, 360, fill=(50, 46, 46))
    for q in (-22, 22): d.ellipse((x + q - 7, 712, x + q + 7, 724), fill=(14, 8, 8))
    d.polygon([(x - 38, 756), (x, 742), (x + 38, 756), (x, 758)], fill=(44, 40, 40)); d.arc((x - 26, 744, x + 26, 782), 20, 160, fill=(240, 230, 215), width=6)
    return add_glow(img, 540, 720, 190, (46, 30, 12))
def scene_midnight_shut():   # wall clock at 12:00, fireworks through the barred window, the door just shut
    img = room_wall(); d = ImageDraw.Draw(img); d.rectangle((90, 500, 480, 900), fill=(18, 16, 40)); firework(d, 285, 690, 165, (255, 180, 80)); firework(d, 390, 800, 80, (120, 220, 255), 12)
    for x in range(90, 481, 78): d.line((x, 500, x, 900), fill=(12, 8, 8), width=13)
    d.rectangle((80, 490, 490, 910), outline=(60, 42, 28), width=18); old_door(d, 600, 640, 960, 1290, lock=False)
    d.ellipse((190, 990, 380, 1180), fill=(196, 184, 156), outline=(70, 46, 26), width=12); d.line((285, 1085, 285, 1010), fill=(20, 12, 10), width=8); d.line((288, 1085, 288, 1036), fill=(20, 12, 10), width=12)
    courier(d, 540, 1500, 1.75, bag=False); return img
def scene_phone_kishor():   # Deepak's phone in his hand: calling Kishor ji; behind it the shut door with a phone glow in the gap under it
    img = Image.fromarray(np.full((H, W, 3), (14, 11, 12), np.uint8)); d = ImageDraw.Draw(img); old_door(d, 520, 420, 1010, 1240, lock=False)
    d.rectangle((520, 1226, 1010, 1244), fill=(130, 210, 255)); img = add_glow(img, 765, 1240, 170, (40, 90, 120)); img = add_glow(img, 320, 860, 330, (30, 60, 76)); d = ImageDraw.Draw(img)
    d.rounded_rectangle((130, 540, 510, 1230), radius=44, fill=(8, 8, 10), outline=(70, 74, 82), width=6); d.rounded_rectangle((150, 575, 490, 1195), radius=24, fill=(20, 44, 58))
    d.ellipse((255, 640, 385, 770), fill=(150, 142, 126)); d.ellipse((295, 660, 345, 716), fill=(60, 56, 54)); d.pieslice((275, 716, 365, 800), 180, 360, fill=(60, 56, 54))
    d.text((320, 845), "किशोर जी", font=_font(64, "Noto Sans Devanagari:bold"), fill=(240, 244, 248), anchor="mm"); d.text((320, 930), "कॉल जा रही है...", font=_font(36, "Noto Sans Devanagari:bold"), fill=(150, 190, 210), anchor="mm")
    d.ellipse((275, 1040, 365, 1130), fill=(210, 40, 36)); d.rounded_rectangle((60, 1090, 190, 1700), radius=60, fill=(118, 84, 60)); d.rounded_rectangle((90, 1200, 470, 1700), radius=80, fill=(118, 84, 60))
    for k in range(3): d.rounded_rectangle((440, 960 + k * 78, 540, 1026 + k * 78), radius=30, fill=(118, 84, 60))
    return img
def scene_kishor_locks():   # outside: Kishor ji before the door, key in hand, the lock closed again; fireworks behind the roof
    img = sky((30, 24, 54), (16, 12, 26), stars=20); d = ImageDraw.Draw(img); firework(d, 880, 500, 130, (240, 90, 90)); brick_wall(d, 0, 600, W, 1330, (28, 23, 25), (19, 16, 18)); d.rectangle((0, 1330, W, H), fill=(13, 12, 15))
    old_door(d, 90, 690, 520, 1330); img = add_glow(img, 640, 940, 330, (70, 46, 20)); d = ImageDraw.Draw(img); x, y, s = 730, 1500, 2.3; hh = 330 * s; skin = (116, 82, 58)
    d.rounded_rectangle((x - 135, y - hh + 135, x + 135, y), radius=54, fill=(150, 142, 126)); d.ellipse((x - 66, y - hh - 12, x + 66, y - hh + 146), fill=skin); d.pieslice((x - 71, y - hh - 22, x + 71, y - hh + 98), 180, 360, fill=(70, 68, 68))
    for q in (-28, 28): d.ellipse((x + q - 10, y - hh + 50, x + q + 10, y - hh + 63), fill=(12, 8, 8))
    d.polygon([(x - 46, y - hh + 102), (x, y - hh + 85), (x + 46, y - hh + 102), (x, y - hh + 105)], fill=(52, 48, 48))
    d.line((x - 110, 940, 470, 1040), fill=(150, 142, 126), width=50); d.ellipse((420, 1010, 484, 1068), fill=skin); d.line((425, 1040, 335, 1034), fill=(210, 180, 96), width=11); d.ellipse((410, 1020, 446, 1056), outline=(210, 180, 96), width=8)
    return img
def scene_behind_him():   # inside, dark: Deepak at the shut door, the four red jackets now stand right behind him
    img = Image.fromarray(np.full((H, W, 3), (20, 11, 11), np.uint8)); img = add_glow(img, 540, 760, 420, (96, 34, 16)); d = ImageDraw.Draw(img); d.rectangle((0, 1300, W, H), fill=(14, 8, 8))
    for x, s in ((150, 2.15), (930, 2.15), (345, 2.0), (735, 2.0)):
        y = 1330; hh = 330 * s; courier(d, x, y, s, bag=False, jacket=(112, 18, 18))
        for q in (-1, 1): d.ellipse((x + q * 11 * s - 6, y - hh + 24 * s, x + q * 11 * s + 6, y - hh + 24 * s + 11), fill=(232, 220, 196))
    x, y, s = 540, 1540, 2.5; hh = 330 * s; courier(d, x, y, s, bag=False, jacket=(170, 32, 28)); d.ellipse((x - 54, y - hh + 14, x + 54, y - hh + 126), fill=(122, 86, 62)); d.pieslice((x - 68, y - hh - 24, x + 68, y - hh + 100), 180, 360, fill=(170, 32, 28)); d.rectangle((x - 72, y - hh + 36, x + 72, y - hh + 48), fill=(94, 14, 14))
    for ex in (-24, 24): d.ellipse((x + ex - 14, y - hh + 60, x + ex + 14, y - hh + 80), fill=(232, 226, 214)); d.ellipse((x + ex - 6, y - hh + 64, x + ex + 6, y - hh + 77), fill=(8, 6, 6))
    d.ellipse((x - 11, y - hh + 98, x + 11, y - hh + 110), fill=(50, 22, 20)); return img
# ---------- पाँचवीं थाली Part 3 (Dastak reel 30); katakana keys ル onwards ----------
def _eyes(d, x, y, q, r, look=0):   # pair of wide eyes, q apart, looking left (-) or right (+)
    for s in (-1, 1): d.ellipse((x + s * q - r, y - r * 0.75, x + s * q + r, y + r * 0.75), fill=(232, 226, 214)); d.ellipse((x + s * q + look - r * 0.42, y - r * 0.5, x + s * q + look + r * 0.42, y + r * 0.5), fill=(8, 6, 6))
def kishor(d, x, y, s, look=0, scared=False):   # Kishor ji, facing us: grey hair, moustache, off-white kurta
    hh = 330 * s; skin = (116, 82, 58)
    d.rounded_rectangle((x - 59 * s, y - hh + 59 * s, x + 59 * s, y), radius=int(24 * s), fill=(150, 142, 126)); d.ellipse((x - 29 * s, y - hh - 5 * s, x + 29 * s, y - hh + 64 * s), fill=skin); d.pieslice((x - 31 * s, y - hh - 10 * s, x + 31 * s, y - hh + 43 * s), 180, 360, fill=(70, 68, 68))
    if scared: _eyes(d, x + look, y - hh + 26 * s, 12 * s, 7 * s, look * 0.3); d.ellipse((x + look - 7 * s, y - hh + 47 * s, x + look + 7 * s, y - hh + 60 * s), fill=(40, 16, 14))
    else:
        for q in (-1, 1): d.ellipse((x + q * 12 * s - 4 * s, y - hh + 22 * s, x + q * 12 * s + 4 * s, y - hh + 27 * s), fill=(12, 8, 8))
    d.polygon([(x + look - 20 * s, y - hh + 44 * s), (x + look, y - hh + 37 * s), (x + look + 20 * s, y - hh + 44 * s), (x + look, y - hh + 46 * s)], fill=(52, 48, 48))
def boy_face(d, x, y, s, skin=(122, 86, 62), jk=(170, 32, 28), eyes="open", owner=False):   # a red-jacket delivery boy facing us
    hh = 330 * s; courier(d, x, y, s, bag=False, jacket=jk); d.ellipse((x - 22 * s, y - hh + 5 * s, x + 22 * s, y - hh + 52 * s), fill=skin)
    d.pieslice((x - 27 * s, y - hh - 10 * s, x + 27 * s, y - hh + 40 * s), 180, 360, fill=(14, 10, 10) if owner else jk)
    if not owner: d.rectangle((x - 29 * s, y - hh + 14 * s, x + 29 * s, y - hh + 19 * s), fill=tuple(int(c * 0.6) for c in jk))
    ey = y - hh + 28 * s
    if eyes == "open": _eyes(d, x, ey, 10 * s, 5.5 * s)
    elif eyes == "shut":
        for q in (-1, 1): d.arc((x + q * 10 * s - 6 * s, ey - 5 * s, x + q * 10 * s + 6 * s, ey + 4 * s), 10, 170, fill=(20, 10, 8), width=max(3, int(1.8 * s)))
    else:
        for q in (-1, 1): d.ellipse((x + q * 10 * s - 4 * s, ey - 3 * s, x + q * 10 * s + 4 * s, ey + 3 * s), fill=(236, 226, 204))
def scene_four_dead():   # close: the four grey-faced boys in old red jackets, blank pale eyes, name of the dhaba on the chest
    img = Image.fromarray(np.full((H, W, 3), (18, 11, 12), np.uint8)); img = add_glow(img, 540, 760, 460, (84, 30, 18)); d = ImageDraw.Draw(img); f = _font(30, "Noto Sans Devanagari:bold")
    for x, y, s in ((330, 1420, 2.5), (750, 1420, 2.5), (150, 1640, 3.1), (930, 1640, 3.1)):
        boy_face(d, x, y, s, skin=(104, 104, 102), jk=(122, 22, 22), eyes="blank"); cy = y - 330 * s * 0.70
        if s > 3: d.rectangle((x - 30 * s, cy - 24, x + 30 * s, cy + 24), fill=(206, 192, 160)); d.text((x, cy), "किशोर ढाबा", font=f, fill=(60, 20, 18), anchor="mm")
    return img
def scene_shoulder_hand():   # Deepak's face close, eyes wide; a grey hand lies on his shoulder from behind
    img = Image.fromarray(np.full((H, W, 3), (15, 10, 12), np.uint8)); img = add_glow(img, 540, 700, 420, (80, 30, 18)); d = ImageDraw.Draw(img)
    d.rounded_rectangle((790, 330, 1180, 1500), radius=120, fill=(60, 14, 15)); d.ellipse((800, 120, 1080, 440), fill=(40, 40, 42)); d.pieslice((780, 90, 1100, 400), 180, 360, fill=(70, 14, 14))
    boy_face(d, 500, 2250, 5.2)
    d.ellipse((478, 735, 522, 778), fill=(50, 22, 20)); [d.ellipse((q - 20, 285, q + 20, 312), fill=(236, 226, 204)) for q in (880, 970)]; d.line((1000, 920, 800, 830), fill=(70, 16, 16), width=120)
    d.rounded_rectangle((640, 770, 840, 890), radius=50, fill=(150, 156, 158))
    for k in range(4): d.rounded_rectangle((590 + k * 46, 850, 630 + k * 46, 1000 - abs(k - 1) * 14), radius=19, fill=(150, 156, 158), outline=(96, 100, 104), width=3)
    return img
def scene_inside_knock():   # from inside: his fist on the shut door, a thread of cold street light in the gap, two grey hands reaching in
    img = Image.fromarray(np.full((H, W, 3), (16, 12, 13), np.uint8)); d = ImageDraw.Draw(img); old_door(d, 110, 260, 970, 1600, lock=False)
    d.line((540, 260, 540, 1600), fill=(120, 170, 210), width=8); img = add_glow(img, 540, 820, 330, (40, 50, 62)); d = ImageDraw.Draw(img)
    d.line((120, 1500, 420, 900), fill=RED_J, width=150); d.ellipse((330, 680, 530, 900), fill=(122, 86, 62))
    for k in range(4): d.rounded_rectangle((352 + k * 44, 668, 394 + k * 44, 760), radius=18, fill=(134, 96, 70), outline=(84, 58, 42), width=3)
    for k in range(3): d.arc((430 - 130 - k * 45, 720 - 130 - k * 45, 430 + 130 + k * 45, 720 + 130 + k * 45), 290, 350, fill=(150, 110, 72), width=8)
    d.line((1080, 1080, 850, 1010), fill=(70, 16, 16), width=90); d.ellipse((770, 960, 870, 1050), fill=(150, 156, 158))
    for k in range(4): d.line((800, 980 + k * 18, 700 + abs(k - 1) * 10, 968 + k * 26), fill=(150, 156, 158), width=15)
    return img
def scene_runs_out():   # outside: the door stands open and red, Deepak bursts out towards us with eyes shut, Kishor ji steps aside in shock
    img = sky((30, 24, 54), (16, 12, 26), stars=20); d = ImageDraw.Draw(img); brick_wall(d, 0, 420, W, 1250, (28, 23, 25), (19, 16, 18)); d.rectangle((0, 1250, W, H), fill=(13, 12, 15))
    d.rectangle((300, 560, 700, 1250), fill=(104, 28, 15)); d.polygon([(300, 560), (200, 520), (200, 1310), (300, 1250)], fill=(44, 32, 24)); d.polygon([(700, 560), (800, 520), (800, 1310), (700, 1250)], fill=(44, 32, 24)); d.polygon([(300, 1250), (700, 1250), (860, 1500), (140, 1500)], fill=(46, 17, 13))
    for x in (360, 450, 550, 640): courier(d, x, 1240, 1.3, bag=False, jacket=(62, 14, 14))
    img = add_glow(img, 500, 900, 300, (80, 22, 8)); d = ImageDraw.Draw(img); kishor(d, 890, 1480, 2.2, look=-14, scared=True)
    padlock(d, 700, 1400, 1.0); x, y, s = 400, 1560, 2.5; hh = 330 * s
    for q, hy in ((-1, 940), (1, 1130)): d.line((x + q * 100, y - hh + 190, x + q * 190, y - hh + 300, x + q * 130, hy), fill=(170, 32, 28), width=46, joint="curve"); d.ellipse((x + q * 130 - 28, hy - 28, x + q * 130 + 28, hy + 28), fill=(122, 86, 62))
    boy_face(d, x, y, s, eyes="shut"); return img
def scene_he_turned():   # Kishor ji in front, head turned back over his shoulder; the four wait in the red doorway with an empty thali held out
    img = Image.fromarray(np.full((H, W, 3), (15, 12, 15), np.uint8)); d = ImageDraw.Draw(img); brick_wall(d, 0, 0, W, 1250, (24, 20, 23), (17, 14, 17)); d.rectangle((0, 1250, W, H), fill=(12, 10, 12))
    d.rectangle((90, 430, 720, 1250), fill=(112, 30, 15)); d.polygon([(90, 1250), (720, 1250), (900, 1480), (0, 1480)], fill=(46, 17, 13)); img = add_glow(img, 400, 820, 380, (90, 26, 10)); d = ImageDraw.Draw(img)
    for x in (165, 320, 480, 635): boy_face(d, x, 1260, 1.9, skin=(98, 98, 98), jk=(104, 20, 20), eyes="blank")
    d.line((300, 860, 360, 960), fill=(104, 20, 20), width=36); d.line((500, 860, 440, 960), fill=(104, 20, 20), width=36); thali(d, 400, 970, 110, food=False)
    kishor(d, 850, 1560, 2.9, look=-26, scared=True); return img
def scene_fifth_kurta():   # morning light: the four red jackets and, on the fifth nail, Kishor ji's off-white kurta
    img = room_wall(); d = ImageDraw.Draw(img)
    for k in range(4): jacket(d, 150 + k * 260, 420, 0.85, (92, 20, 20))
    img = add_glow(img, 540, 960, 300, (96, 84, 62)); d = ImageDraw.Draw(img); cx, t, c = 540, 790, (200, 192, 172); dk = (150, 142, 124)
    d.ellipse((528, t - 40, 552, t - 16), fill=(200, 190, 170)); d.line((540, t - 24, 540, t + 8), fill=(200, 190, 170), width=5)
    for q in (-1, 1): d.polygon([(cx + q * 70, t + 16), (cx + q * 135, t + 70), (cx + q * 150, t + 350), (cx + q * 98, t + 352)], fill=dk)
    d.polygon([(cx - 36, t), (cx + 36, t), (cx + 104, t + 34), (cx + 118, t + 480), (cx - 118, t + 480), (cx - 104, t + 34)], fill=c); d.line((cx, t + 6, cx, t + 170), fill=dk, width=7)
    for k in range(4): d.ellipse((cx - 5, t + 30 + k * 38, cx + 5, t + 40 + k * 38), fill=(90, 82, 70))
    return img
def dhaba_deepak():   # the same dhaba two years later: Deepak is the owner now (bare head, white kurta)
    img = dhaba_counter(); px = img.crop((0, 0, W, H)); d = ImageDraw.Draw(img); x, y, s = 660, 1330, 2.0; hh = 660; skin = (122, 86, 62)
    d.ellipse((x - 66, y - hh - 22, x + 66, y - hh + 134), fill=(70, 48, 22))
    d.rounded_rectangle((x - 105, y - hh + 120, x + 105, y), radius=46, fill=(190, 182, 164)); d.ellipse((x - 52, y - hh - 6, x + 52, y - hh + 126), fill=skin); d.pieslice((x - 58, y - hh - 22, x + 58, y - hh + 84), 180, 360, fill=(16, 11, 10))
    _eyes(d, x, y - hh + 54, 24, 12); d.arc((x - 26, y - hh + 66, x + 26, y - hh + 106), 25, 155, fill=(60, 22, 20), width=6)
    return img
def scene_six_order():   # Deepak behind the counter; six thalis, and a board with the new owner's name
    img = dhaba_deepak(); d = ImageDraw.Draw(img); d.rectangle((120, 400, 480, 530), fill=(120, 24, 20), outline=(200, 160, 80), width=6); d.text((300, 465), "दीपक ढाबा", font=_font(62, "Noto Sans Devanagari:bold"), fill=(250, 224, 150), anchor="mm")
    d.rectangle((0, 1010, W, 1400), fill=(48, 31, 20)); d.rectangle((0, 995, W, 1018), fill=(84, 56, 34))
    for k in range(6): thali(d, 180 + (k % 3) * 360, 1075 + (k // 3) * 135, 118)
    return img
def scene_new_boy():   # Deepak pushes double money over to a new boy in a red jacket, just as Kishor ji did
    img = dhaba_deepak(); d = ImageDraw.Draw(img); courier(d, 250, 1420, 2.4)
    d.rectangle((390, 1120, W, 1480), fill=(48, 31, 20)); d.rectangle((390, 1105, W, 1125), fill=(84, 56, 34))
    d.line((575, 910, 520, 1085), fill=(190, 182, 164), width=44); d.ellipse((475, 1060, 545, 1110), fill=(122, 86, 62))
    for k in range(4): d.rectangle((418 + k * 5, 1088 - k * 9, 518 + k * 5, 1098 - k * 9), fill=(150, 160, 110), outline=(80, 90, 56))
    return img
def scene_D(): return Image.fromarray(np.full((H, W, 3), (6, 4, 4), np.uint8))

# ---------- नालंदा: जो एक रात में नहीं मिटा (Bharat reel 24); Thai keys ----------
def brick_wall(d, x0, y0, x1, y1, col, line):   # red-brick wall with courses
    d.rectangle((x0, y0, x1, y1), fill=col)
    for k, y in enumerate(range(int(y0) + 22, int(y1), 22)):
        d.line((x0, y, x1, y), fill=line, width=2)
def nalanda_stupa(d, cx, G, s, col, line, broken=False):   # the great terraced brick stupa (Sariputra site): stepped tiers, stair on the front
    w = int(300 * s); y = G
    for k in range(5):
        h = int(80 * s); brick_wall(d, cx - w, y - h, cx + w, y, col, line); y -= h; w -= int(48 * s)
    if broken: d.polygon([(cx - w, y), (cx - w // 2, y - int(40 * s)), (cx + w // 3, y - int(15 * s)), (cx + w, y)], fill=col)
    else: d.ellipse((cx - w, y - int(90 * s), cx + w, y + int(40 * s)), fill=col)
    d.polygon([(cx - int(40 * s), G), (cx + int(40 * s), G), (cx + int(30 * s), G - int(330 * s)), (cx - int(30 * s), G - int(330 * s))], fill=line)   # the front stair
def vihara_row(d, x0, x1, G, h, col, line, lit=None, ruined=False):   # a monastery block with a row of cell doorways
    if ruined:
        random.seed(int(x0))
        pts = [(x0, G)] + [(x, G - h + random.randint(0, int(h * 0.6))) for x in range(int(x0), int(x1) + 1, 40)] + [(x1, G)]
        d.polygon(pts, fill=col)
    else: brick_wall(d, x0, G - h, x1, G, col, line)
    for x in range(int(x0) + 30, int(x1) - 30, 70):
        dc = lit if lit and not ruined else (line if not ruined else None)
        if dc: d.rectangle((x, G - int(h * 0.5), x + 30, G - 4), fill=dc)
def scene_nalanda():   # 5th-7th c. golden dusk: the living mahavihara, brick viharas with lit cells, the terraced stupa, monks walking
    img = sky((240, 170, 100), (130, 70, 50), stars=0); img = add_glow(img, 820, 640, 240, (230, 150, 70)); d = ImageDraw.Draw(img)
    d.ellipse((770, 590, 870, 690), fill=(255, 228, 170)); G = 1340; S = (60, 26, 18); ln = (40, 16, 12)
    d.rectangle((0, G, W, H), fill=(36, 16, 12))
    vihara_row(d, 0, 330, G, 260, S, ln, lit=(250, 190, 100)); vihara_row(d, 760, W, G, 300, S, ln, lit=(250, 190, 100))
    nalanda_stupa(d, 545, G, 0.95, S, ln)
    for k, x in enumerate((180, 260, 860)): person(d, x, G + 120, 0.5, 1, 0.3 if k % 2 else -0.3, (20, 8, 6))
    return img
def scene_xuanzang():   # 7th c.: the Chinese pilgrim with his frame-backpack walks up to the gate; a monk welcomes him
    img = sky((230, 180, 120), (150, 90, 60), stars=0); img = add_glow(img, 300, 560, 220, (240, 180, 100)); d = ImageDraw.Draw(img)
    G = 1360; S = (34, 16, 12); ln = (70, 34, 24)
    d.rectangle((0, G, W, H), fill=(60, 34, 24))
    brick_wall(d, 560, G - 620, W, G, (110, 52, 36), (80, 36, 26))   # the gateway wall
    d.rectangle((700, G - 440, 900, G), fill=(30, 14, 10)); d.polygon([(680, G - 440), (800, G - 540), (920, G - 440)], fill=(90, 42, 30))
    x = 360; person(d, x, G, 0.9, -1, 0.5, S)   # the traveller
    d.rectangle((x + 20, G - 300, x + 110, G - 150), fill=S); d.line((x + 20, G - 330, x + 120, G - 330), fill=S, width=8)   # frame-backpack + canopy rod
    d.arc((x + 10, G - 370, x + 130, G - 300), 180, 360, fill=S, width=8)
    d.line((x - 40, G - 160, x - 70, G), fill=S, width=7)   # walking staff
    person(d, 640, G, 0.85, -1, 0, S, arm_up=True)   # a monk at the gate
    for k in range(3): d.ellipse((120 + k * 60, G + 60, 150 + k * 60, G + 80), fill=(80, 46, 32))   # footprints on the road
    return img
def scene_library():   # the Dharmaganja as told in Tibetan sources: three towers, the middle one nine storeys, lamps in every window, scrolls inside
    img = sky((16, 18, 44), (6, 6, 16), stars=140); img = moon(img, 900, 260, 60); d = ImageDraw.Draw(img)
    G = 1500; S = (50, 22, 16); ln = (34, 14, 10); lamp = (250, 190, 100)
    d.rectangle((0, G, W, H), fill=(20, 10, 8))
    for cx, floors in ((230, 6), (540, 9), (850, 5)):
        fw = 150 if floors == 9 else 120; fh = 105
        for f in range(floors):
            y1 = G - f * fh; y0 = y1 - fh + 10; w = fw - f * 5
            brick_wall(d, cx - w, y0, cx + w, y1, S, ln); d.line((cx - w - 14, y0, cx + w + 14, y0), fill=ln, width=10)
            for wx in (cx - w // 2, cx + w // 2 - 30): d.rectangle((wx - 14, y0 + 26, wx + 14, y0 + 70), fill=lamp)
        top = G - floors * fh; d.polygon([(cx - fw + 20, top), (cx, top - 90), (cx + fw - 20, top)], fill=S)
    img = add_glow(img, 540, G - 500, 260, (60, 40, 10))
    return img
def scene_fire():   # c. 1200: the towers and viharas burning at night, smoke rising
    img = sky((60, 20, 14), (10, 4, 4), stars=0); d = ImageDraw.Draw(img)
    G = 1480; S = (14, 6, 4)
    for cx, floors in ((230, 6), (540, 9), (850, 5)):
        img = add_glow(img, cx, G - floors * 60, 230, (200, 80, 20)); d = ImageDraw.Draw(img)
        fw = 150 if floors == 9 else 120
        for f in range(floors): y1 = G - f * 105; d.rectangle((cx - fw + f * 5, y1 - 95, cx + fw - f * 5, y1), fill=S)
    random.seed(11)
    for k in range(70):   # flames
        x = random.randint(60, W - 60); y = G - random.randint(80, 900); r = random.randint(14, 46)
        d.polygon([(x - r, y), (x, y - r * 3), (x + r, y)], fill=random.choice([(250, 150, 40), (240, 90, 20), (255, 200, 80)]))
    for k in range(10):   # smoke
        x = 150 + k * 90; d.ellipse((x - 90, 120 + (k % 3) * 80, x + 90, 300 + (k % 3) * 80), fill=(40, 24, 20))
    d.rectangle((0, G, W, H), fill=(10, 4, 3))
    return img
def scene_ash_layer():   # an excavation trench: soil layers in section, one thick black ash band; an archaeologist brushing it
    img = sky((200, 180, 150), (170, 140, 110), stars=0); d = ImageDraw.Draw(img); top = 520
    bands = [(150, 110, 80, 160), (120, 84, 60, 140), (40, 34, 32, 120), (140, 70, 50, 170), (110, 76, 56, 300), (90, 60, 44, 400)]
    y = top
    for r, g, b, h in bands: d.rectangle((0, y, W, y + h), fill=(r, g, b)); y += h
    random.seed(5)
    for k in range(300): x = random.randint(0, W); yy = random.randint(top + 300, top + 420); d.point((x, yy), fill=(90, 80, 74))   # charcoal flecks in the ash band
    for x in range(0, W, 120): d.rectangle((x + 10, top + 420, x + 100, top + 452), fill=(170, 80, 56))   # the brick course below the ash
    d.text((70, top + 330), "राख", fill=(230, 220, 200), font=_font(64, "Noto Sans Devanagari:bold"))
    kneeling(d, 760, 1720, 1.4, (30, 20, 16), bow=0.5)
    d.line((860, 1520, 960, 1440), fill=(30, 20, 16), width=12); d.rectangle((950, 1420, 990, 1450), fill=(30, 20, 16))   # arm + brush
    return img
def scene_dharmasvamin():   # c. 1235: a Tibetan monk walks among broken, empty viharas; only two still have a lamp
    img = sky((120, 110, 140), (60, 50, 70), stars=0); d = ImageDraw.Draw(img)
    G = 1380; S = (40, 26, 30); ln = (28, 18, 20)
    d.rectangle((0, G, W, H), fill=(30, 22, 24))
    vihara_row(d, 0, 300, G - 40, 260, S, ln, ruined=True); vihara_row(d, 700, W, G - 60, 300, S, ln, ruined=True)
    nalanda_stupa(d, 520, G - 80, 0.6, S, ln, broken=True)
    for x in (320, 620): brick_wall(d, x, G - 220, x + 120, G, (70, 40, 36), ln); img = add_glow(img, x + 60, G - 110, 70, (160, 110, 40)); d = ImageDraw.Draw(img); d.rectangle((x + 45, G - 120, x + 75, G - 4), fill=(250, 190, 100))
    x = 500; person(d, x, G + 160, 0.95, 1, 0.4, (16, 10, 12))
    d.polygon([(x - 46, G + 160 - 260), (x + 50, G + 160 - 250), (x + 60, G + 160 - 140), (x - 50, G + 160 - 150)], fill=(16, 10, 12))   # the robe over his shoulder
    return img
def scene_rahula():   # the 90-year-old teacher Rahula Shribhadra teaches a small group by lamplight, the forest edge behind
    img = sky((30, 24, 40), (10, 8, 12), stars=60); d = ImageDraw.Draw(img); G = 1500; S = (10, 6, 6)
    for x in (80, 260, 860, 1020): tree(d, x, G - 100, 640, (20, 14, 18))
    d.rectangle((0, G - 100, W, H), fill=(16, 10, 10))
    img = add_glow(img, 540, G - 260, 240, (180, 120, 50)); d = ImageDraw.Draw(img)
    kneeling(d, 540, G - 120, 1.3, S, bow=0.25)   # the old teacher, slightly bent
    d.line((620, G - 260, 700, G - 120), fill=S, width=10)   # his staff
    d.polygon([(470, G + 20), (540, G - 10), (540, G + 40)], fill=(250, 190, 100)); d.ellipse((520, G - 40, 548, G - 2), fill=(255, 220, 140))   # diya, below the subtitle band
    for k, (x, s) in enumerate(((190, 0.8), (330, 0.75), (760, 0.75), (900, 0.8))): kneeling(d, x, G + 120 + (k % 2) * 30, s, S, bow=0.4)
    return img
def scene_ruins_today():   # today: the excavated red-brick ruins in sunlight, visitors on the path (UNESCO 2016)
    img = sky((150, 190, 230), (230, 220, 200), stars=0); img = add_glow(img, 900, 300, 200, (60, 50, 20)); d = ImageDraw.Draw(img)
    G = 1360; S = (150, 70, 48); ln = (110, 48, 34)
    d.rectangle((0, G, W, H), fill=(120, 140, 80)); d.rectangle((0, G + 140, W, G + 230), fill=(190, 170, 130))   # lawn + path
    vihara_row(d, 0, 330, G, 240, S, ln, ruined=True); vihara_row(d, 760, W, G, 270, S, ln, ruined=True)
    nalanda_stupa(d, 545, G, 0.9, S, ln, broken=True)
    for k, x in enumerate((180, 300, 720, 900)): person(d, x, G + 210, 0.45, 1, 0.3 if k % 2 else -0.3, (40, 30, 30))
    return img
# ---------- जरासंध का जन्म (Bharat reel 25, Jarasandha part 1); Tamil keys ----------
def bundle(img, x, y, s=1.0, glow=(110, 80, 34), flip=1):   # a cloth tied into a round bundle, knot on top, with a soft glow
    img = add_glow(img, int(x), int(y - 50 * s), int(125 * s), glow); d = ImageDraw.Draw(img); c, dk = (188, 148, 96), (132, 94, 56)
    d.ellipse((x - 72 * s, y - 100 * s, x + 72 * s, y), fill=c); d.polygon([(x - 46 * s, y - 82 * s), (x + 46 * s, y - 82 * s), (x + 9 * s, y - 126 * s), (x - 9 * s, y - 126 * s)], fill=c)
    for k in (-1, 1):
        d.polygon([(x, y - 122 * s), (x + k * 50 * s, y - 166 * s), (x + k * 60 * s, y - 128 * s)], fill=c)   # knot ends
        d.arc((x + k * 30 * s - 34 * s, y - 118 * s, x + k * 30 * s + 34 * s, y - 14 * s), 100 if k < 0 else 300, 240 if k < 0 else 440, fill=dk, width=int(5 * s) + 1)
    d.line((x, y - 112 * s, x, y - 40 * s), fill=dk, width=int(5 * s) + 1); d.ellipse((x - 14 * s, y - 136 * s, x + 14 * s, y - 108 * s), fill=dk)
    return img
def swaddled(img, x, y, s=1.0, glow=(200, 140, 50)):   # a baby wrapped in cloth, lying, head to the left
    img = add_glow(img, int(x), int(y - 40 * s), int(125 * s), glow); d = ImageDraw.Draw(img)
    d.rounded_rectangle((x - 70 * s, y - 74 * s, x + 100 * s, y), radius=int(37 * s), fill=(206, 168, 112))
    d.ellipse((x - 112 * s, y - 86 * s, x - 22 * s, y + 4 * s), fill=(206, 168, 112)); d.ellipse((x - 100 * s, y - 72 * s, x - 38 * s, y - 10 * s), fill=(112, 62, 34))
    for k in (0, 45): d.line((x + (k - 6) * s, y - 72 * s, x + (k + 26) * s, y - 2 * s), fill=(150, 108, 62), width=int(6 * s) + 1)
    return img
def crown(d, x, top, s=1.0, col=(220, 170, 70)):
    d.polygon([(x - 26 * s, top + 12 * s), (x - 30 * s, top - 26 * s), (x - 13 * s, top - 8 * s), (x, top - 38 * s), (x + 13 * s, top - 8 * s), (x + 30 * s, top - 26 * s), (x + 26 * s, top + 12 * s)], fill=col)
def crossroads(img, G):   # two pale paths crossing on dark ground
    d = ImageDraw.Draw(img); d.rectangle((0, G, W, H), fill=(14, 13, 22)); c = (50, 45, 58)
    d.polygon([(500, G), (580, G), (900, H), (180, H)], fill=c); d.polygon([(0, G + 90), (W, G + 90), (W, G + 230), (0, G + 230)], fill=c)
    return d
def scene_js_bundles():   # moonlit crossroads outside the palace: two small bundles lying apart
    img = moon(sky((38, 40, 84), (16, 14, 30)), 800, 560, 74); d = ImageDraw.Draw(img); G = 1080
    for x, h in ((90, 200), (210, 300), (330, 230)):   # the sleeping palace far off
        d.rectangle((x - 50, G - h, x + 50, G), fill=(12, 11, 24)); d.pieslice((x - 50, G - h - 50, x + 50, G - h + 50), 180, 360, fill=(12, 11, 24))
        d.rectangle((x - 9, G - h + 50, x + 9, G - h + 86), fill=(210, 150, 60))
    tree(d, 960, G + 20, 620, (9, 8, 18)); crossroads(img, G)
    img = bundle(img, 330, G + 180, 1.25, flip=-1); return bundle(img, 750, G + 180, 1.25)
def js_hall(glow=(130, 76, 26)):
    img = Image.fromarray(np.full((H, W, 3), (58, 27, 18), np.uint8)); img = add_glow(img, 540, 900, 470, glow); d = ImageDraw.Draw(img); S = (14, 7, 6)
    d.rectangle((0, 300, W, 372), fill=S)
    for x in (70, 1010):
        d.rectangle((x - 36, 372, x + 36, 1300), fill=S)
        for y in (400, 1240): d.rectangle((x - 54, y, x + 54, y + 34), fill=S)
    for x in (300, 780): d.line((x, 372, x, 520), fill=S, width=5); d.ellipse((x - 22, 510, x + 22, 546), fill=S)
    for x in (300, 780): img = add_glow(img, x, 505, 46, (230, 150, 50))
    d = ImageDraw.Draw(img); d.rectangle((0, 1300, W, H), fill=S); return img
def scene_js_court():   # the king of Magadha between his two queens
    img = js_hall(); d = ImageDraw.Draw(img); S = (14, 7, 6)
    person(d, 540, 1300, 1.45, 1, 0, S); crown(d, 540, 1300 - 330 * 1.45, 1.4)
    for x in (270, 810): woman(d, x, 1300, 1.25, S); d.arc((x - 30, 1300 - 408, x + 30, 1300 - 360), 180, 360, fill=(220, 170, 70), width=7)
    return img
def scene_js_mango():   # golden dusk: the rishi under a mango tree, a glowing mango above his palm, the king kneeling
    img = sky((214, 128, 58), (90, 40, 22), stars=0); img = add_glow(img, 640, 900, 330, (110, 70, 20)); d = ImageDraw.Draw(img); G = 1300; S = (24, 12, 7)
    d.rectangle((0, G, W, H), fill=S); d.polygon([(820, G), (850, 700), (930, 700), (980, G)], fill=S)
    for x, y, r in ((880, 560, 210), (700, 620, 150), (1020, 640, 170), (780, 470, 160), (980, 470, 170)): d.ellipse((x - r, y - r * 0.75, x + r, y + r * 0.75), fill=(34, 32, 12))
    for x, y in ((620, 730), (740, 740), (800, 690), (960, 740), (700, 640)): d.ellipse((x - 17, y - 22, x + 17, y + 24), fill=(214, 140, 34))
    kneeling(d, 700, G, 1.5, S); d.polygon([(690, G - 235), (740, G - 235), (712, G - 150)], fill=S)   # rishi, beard
    d.line((680, G - 210, 560, G - 250), fill=S, width=22)   # the giving arm
    kneeling(d, 300, G, 1.3, S, bow=0.4); crown(d, 344, G - 250, 1.1)
    img = add_glow(img, 545, G - 295, 80, (240, 170, 40)); d = ImageDraw.Draw(img)
    d.ellipse((515, G - 335, 575, G - 260), fill=(255, 196, 60)); d.line((545, G - 335, 556, G - 356), fill=(70, 90, 30), width=7)
    return img
def scene_js_share():   # the two queens face each other, each holding one glowing half of the mango
    img = js_hall((150, 84, 26)); d = ImageDraw.Draw(img); S = (14, 7, 6); G = 1300
    for x, k in ((260, 1), (820, -1)):
        woman(d, x, G, 1.7, S); d.line((x + k * 40, G - 420, x + k * 190, G - 400), fill=S, width=30)
    img = add_glow(img, 540, G - 440, 170, (80, 44, 10)); d = ImageDraw.Draw(img)
    for x, a in ((480, 90), (600, 270)):
        d.pieslice((x - 54, G - 505, x + 54, G - 375), a, a + 180, fill=(255, 190, 56)); c = x - 12 if a == 90 else x + 12
        d.ellipse((c - 11, G - 470, c + 11, G - 410), fill=(186, 116, 34))
    return img
def scene_js_gate():   # night: two midwives leave by the palace's back gate, each with a bundle
    img = sky((36, 36, 74), (15, 13, 28)); d = ImageDraw.Draw(img); G = 1300; S = (9, 7, 15)
    d.rectangle((560, 520, W, G), fill=(20, 17, 34))
    for x in range(560, W, 90): d.rectangle((x, 470, x + 54, 522), fill=(20, 17, 34))
    d.rectangle((730, 840, 950, G), fill=(190, 116, 44)); d.pieslice((730, 730, 950, 950), 180, 360, fill=(190, 116, 44))
    img = add_glow(img, 840, 1060, 230, (110, 64, 20)); d = ImageDraw.Draw(img); d.rectangle((0, G, W, H), fill=S)
    for x in (250, 560): woman(d, x, G, 1.35, S, step=1)
    for x in (190, 500): img = bundle(img, x, G - 200, 0.85)
    return img
def jara(d, x, G, s, col):   # Jara: a tall silhouette with long loose hair
    woman(d, x, G, s, col); t = G - 320 * s
    for k in range(-5, 6): d.line((x + k * 4 * s, t + 8 * s, x + k * 11 * s, t + 60 * s, x + k * 15 * s, t + (150 - abs(k) * 6) * s), fill=col, width=int(9 * s))
def scene_js_jara():   # Jara stands at the moonlit crossroads over the two bundles
    img = moon(sky((44, 42, 88), (18, 15, 32)), 540, 640, 170); d = crossroads(img, 1080); tree(d, 70, 1100, 640, (9, 8, 18)); tree(d, 1020, 1100, 600, (9, 8, 18))
    jara(d, 540, 1270, 2.0, (8, 6, 14))
    img = bundle(img, 270, 1290, 1.1, flip=-1); return bundle(img, 810, 1290, 1.1)
def scene_js_join():   # the halves meet: a burst of light, a whole child inside it
    img = moon(sky((44, 42, 88), (18, 15, 32)), 860, 480, 60); crossroads(img, 1080)
    img = add_glow(img, 540, 960, 420, (150, 96, 30)); img = add_glow(img, 540, 960, 200, (120, 100, 60)); d = ImageDraw.Draw(img)
    for k in range(24):
        a = k * math.pi / 12; r = 330 if k % 2 else 420
        d.line((540 + 215 * math.cos(a), 960 + 215 * math.sin(a), 540 + r * math.cos(a), 960 + r * math.sin(a)), fill=(255, 214, 120), width=6)
    return swaddled(img, 548, 1010, 1.5, (120, 80, 30))
def scene_js_return():   # Jara, now in human form, holds out the child to the king at the palace door
    img = js_hall((150, 92, 34)); d = ImageDraw.Draw(img); S = (14, 7, 6); G = 1300
    woman(d, 290, G, 1.6, S); d.line((330, G - 400, 490, G - 380), fill=S, width=28)
    person(d, 780, G, 1.6, -1, 0, S, arm_up=True); crown(d, 780, G - 528, 1.5); d.line((730, G - 420, 610, G - 370), fill=S, width=28)
    return swaddled(img, 550, G - 366, 1.05)
def scene_js_prison():   # the hill fort of Girivraja: rows of captive kings behind bars
    img = Image.fromarray(np.full((H, W, 3), (34, 26, 30), np.uint8)); img = add_glow(img, 540, 900, 460, (90, 46, 20)); d = ImageDraw.Draw(img); S = (10, 7, 9)
    for y, s, n in ((900, 0.75, 7), (1090, 0.95, 6), (1300, 1.2, 5)):
        for k in range(n):
            x = W * (k + 0.5) / n; person(d, x, y, s, 1, 0, tuple(int(c * (1.9 - s)) for c in (34, 22, 22))); crown(d, x, y - 330 * s, s, (190, 140, 56))
    d.rectangle((0, 1300, W, H), fill=S); d.rectangle((0, 300, W, 470), fill=S)
    for x in range(40, W, 125): d.rectangle((x - 11, 470, x + 11, 1330), fill=S)
    for y in (560, 1230): d.rectangle((0, y, W, y + 22), fill=S)
    return img
def scene_js_guests():   # dusk: three disguised guests before the great gate of Magadha
    img = sky((190, 92, 50), (60, 24, 20), stars=0); img = add_glow(img, 540, 900, 330, (130, 70, 24)); d = ImageDraw.Draw(img); G = 1300; S = (18, 9, 8); B = (44, 20, 16)
    for x in (130, 950):
        d.rectangle((x - 130, 560, x + 130, G), fill=B)
        for k in range(3): d.rectangle((x - 130 + k * 100, 500, x - 70 + k * 100, 562), fill=B)
    d.rectangle((0, 660, W, 760), fill=B); d.rectangle((0, G, W, H), fill=S)
    for x, s in ((330, 1.25), (540, 1.3), (780, 1.6)):   # Krishna, Arjuna, mighty Bhima
        person(d, x, G, s, 1, 0, S); d.ellipse((x - 13 * s, G - 352 * s, x + 13 * s, G - 322 * s), fill=S)
    d.polygon([(780 - 92, G - 440), (780 + 92, G - 440), (780 + 62, G - 210), (780 - 62, G - 210)], fill=S)   # broad shoulders
    return img
# ---------- ज़ावर की जस्ता भट्टियाँ (Bharat reel 26); Telugu keys ----------
def retort(d, x, y, s=1.0, col=(176, 96, 58), dk=(110, 54, 32), up=False, hole=True):   # clay retort: fat body, thin neck; (x, y) = body centre, neck points down (or up)
    k = -1 if up else 1
    ys = sorted((y + k * 80 * s, y + k * 250 * s)); d.rectangle((x - 13 * s, ys[0], x + 13 * s, ys[1]), fill=dk)   # neck
    ys = sorted((y + k * 60 * s, y + k * 130 * s)); d.polygon([(x - 50 * s, y + k * 60 * s), (x + 50 * s, y + k * 60 * s), (x + 13 * s, y + k * 135 * s), (x - 13 * s, y + k * 135 * s)], fill=col)
    d.rounded_rectangle((x - 58 * s, y - 130 * s, x + 58 * s, y + 95 * s), radius=int(52 * s), fill=col)
    d.line((x - 32 * s, y - 80 * s, x - 32 * s, y + 50 * s), fill=tuple(min(255, c + 34) for c in col), width=int(9 * s) + 1)
def retort_wall(d, x0, y0, x1, y1, r=44, mud=(92, 58, 40)):   # a wall of used retorts laid on their sides, round ends facing out
    d.rectangle((x0, y0, x1, y1), fill=mud); rng = random.Random(7); row = 0; y = y0 + r + 6
    while y < y1 - r * 0.5:
        x = x0 + r + 6 + (r if row % 2 else 0)
        while x < x1 - r * 0.6:
            q = rng.randint(-14, 14); c = (168 + q, 94 + q, 60 + q // 2)
            d.ellipse((x - r, y - r, x + r, y + r), fill=c, outline=(66, 36, 24), width=5)
            d.ellipse((x - r * 0.45, y - r * 0.45, x + r * 0.45, y + r * 0.45), fill=(36, 20, 14)); x += 2 * r + 8
        y += 2 * r - 2; row += 1
def aravalli(d, G, col, h=300, seed=3):   # old rounded hills
    rng = random.Random(seed); ph = [rng.random() * 6 for _ in range(3)]
    d.polygon([(0, H)] + [(x, G - h * (0.55 + 0.28 * math.sin(x / 170 + ph[0]) + 0.17 * math.sin(x / 71 + ph[1]))) for x in range(0, W + 20, 20)] + [(W, H)], fill=col)
def scene_zw_wall():   # golden light on an old village wall made of clay retorts, a woman walking past
    img = sky((236, 160, 88), (120, 60, 40), stars=0); d = ImageDraw.Draw(img); aravalli(d, 800, (130, 70, 50), 260)
    G = 1290; d.rectangle((0, G, W, H), fill=(58, 34, 26)); retort_wall(d, 0, 560, 780, G); d.rectangle((0, 536, 800, 572), fill=(66, 38, 26))
    woman(d, 910, G + 50, 1.25, (24, 12, 10)); return add_glow(img, 900, 560, 200, (90, 56, 20))
def scene_zw_valley():   # Zawar: a small settlement and river in the Aravalli hills
    img = sky((240, 176, 110), (190, 110, 70), stars=0); img = add_glow(img, 780, 620, 170, (100, 70, 30)); d = ImageDraw.Draw(img)
    d.ellipse((725, 565, 835, 675), fill=(255, 232, 180)); aravalli(d, 1000, (160, 92, 66), 330, 3); aravalli(d, 1130, (112, 62, 46), 300, 8); aravalli(d, 1230, (70, 40, 30), 200, 5)
    d.rectangle((0, 1230, W, H), fill=(44, 26, 20)); d.polygon([(600, 1200), (660, 1200), (860, 1500), (700, H), (200, H), (560, 1500)], fill=(190, 140, 100))   # the river Tiri
    for x, w in ((120, 150), (300, 120), (880, 150), (1010, 120)): hut(d, x, 1270, w, (22, 12, 10))
    tree(d, 440, 1280, 380, (22, 12, 10)); return img
def scene_zw_retort():   # close-up: one retort standing in lamplight, others behind it
    img = sky((56, 34, 26), (18, 10, 8), stars=0); img = add_glow(img, 540, 860, 330, (110, 66, 26)); d = ImageDraw.Draw(img)
    for x in (170, 910): retort(d, x, 850, 1.25, (112, 60, 38), (70, 36, 24))
    retort(d, 540, 780, 1.95); d.rectangle((0, 1270, W, H), fill=(26, 14, 10)); return img
def scene_zw_vapour():   # an open pot on a roaring fire: the metal escapes as bluish-white smoke (drawn per frame)
    img = sky((40, 22, 20), (14, 6, 6), stars=0); img = add_glow(img, 540, 1150, 330, (170, 74, 20)); d = ImageDraw.Draw(img)
    d.rectangle((0, 1290, W, H), fill=(18, 8, 6)); rng = random.Random(4)
    for k in range(34):
        x = 300 + k * 15; h = rng.randint(90, 230); d.polygon([(x - 26, 1290), (x + rng.randint(-14, 14), 1290 - h), (x + 26, 1290)], fill=rng.choice([(250, 150, 40), (236, 92, 24), (255, 206, 90)]))
    d.polygon([(390, 930), (690, 930), (640, 1160), (440, 1160)], fill=(120, 62, 40)); d.ellipse((390, 895, 690, 965), fill=(255, 170, 80)); d.ellipse((390, 895, 690, 965), outline=(80, 40, 26), width=10)
    return img
ZW_X = (250, 540, 830)
def scene_zw_furnace():   # cut-away furnace: fire chamber above, perforated plate, cool chamber with collecting pots below
    img = sky((50, 30, 26), (22, 14, 12), stars=0); d = ImageDraw.Draw(img); B = (124, 66, 44)
    d.polygon([(90, 1310), (90, 560), (200, 450), (880, 450), (990, 560), (990, 1310)], fill=B); d.rectangle((140, 540, 940, 900), fill=(150, 48, 14)); d.rectangle((140, 950, 940, 1290), fill=(26, 40, 58))
    rng = random.Random(9)
    for k in range(46):
        x = rng.randint(165, 915); h = rng.randint(90, 280); d.polygon([(x - 24, 900), (x, 900 - h), (x + 24, 900)], fill=rng.choice([(250, 140, 36), (228, 84, 20), (255, 196, 80)]))
    d.rectangle((140, 900, 940, 950), fill=(84, 44, 30))   # perforated plate
    for x in ZW_X:
        retort(d, x, 760, 1.25, (190, 106, 66), (140, 76, 50))
        d.polygon([(x - 62, 1200), (x + 62, 1200), (x + 44, 1286), (x - 44, 1286)], fill=(150, 84, 54))
    return img
def scene_zw_block():   # a bank of seven furnaces glowing at night, smelters at work, smoke over the hills
    img = sky((22, 20, 44), (30, 16, 18), stars=150); d = ImageDraw.Draw(img); aravalli(d, 940, (18, 14, 26), 300, 8); G = 1240
    d.rectangle((0, G, W, H), fill=(18, 10, 10))
    for k in range(7):
        x = 85 + k * 152; img = add_glow(img, x, G - 190, 90, (190, 84, 24)); d = ImageDraw.Draw(img)
        d.polygon([(x - 70, G), (x - 62, G - 230), (x + 62, G - 230), (x + 70, G)], fill=(92, 48, 34))
        for r in range(3):
            for c in range(3): cx, cy = x - 36 + c * 36, G - 196 + r * 38; d.ellipse((cx - 13, cy - 13, cx + 13, cy + 13), fill=(255, 176, 70))
        d.rectangle((x - 40, G - 70, x + 40, G - 6), fill=(24, 14, 14))
    for x, a in ((210, 1), (560, 0), (880, 1)): person(d, x, G + 60, 0.72, 1 if x < 600 else -1, 0.2, (6, 4, 4), arm_up=bool(a))
    return img
def scene_zw_patent():   # 18th-c. Britain: a sealed document dated 1738 on a desk, a window on brick cones and grey sky
    img = sky((70, 78, 92), (40, 36, 36), stars=0); d = ImageDraw.Draw(img); d.rectangle((0, 0, W, 1060), fill=(44, 34, 32)); d.rectangle((590, 470, 970, 900), fill=(140, 152, 166))
    for x, h in ((690, 250), (850, 320)): d.polygon([(x - 80, 900), (x - 22, 900 - h), (x + 22, 900 - h), (x + 80, 900)], fill=(84, 66, 64))
    d.line((780, 470, 780, 900), fill=(30, 22, 20), width=14); d.line((590, 680, 970, 680), fill=(30, 22, 20), width=14); d.rectangle((590, 470, 970, 900), outline=(30, 22, 20), width=20)
    d.rectangle((0, 1060, W, H), fill=(74, 44, 30)); d.polygon([(130, 640), (540, 610), (570, 1230), (150, 1260)], fill=(232, 212, 170))
    d.text((345, 770), "1738", fill=(70, 40, 24), font=_font(120), anchor="mm")
    for k in range(6): d.line((200, 880 + k * 40, 500 - (k % 3) * 40, 872 + k * 40), fill=(150, 120, 86), width=6)
    d.ellipse((430, 1110, 520, 1200), fill=(160, 34, 28)); d.ellipse((450, 1130, 500, 1180), outline=(110, 18, 16), width=6); return img
def scene_zw_cold():   # c. 1812: cold broken furnaces under a pale sky, a few people walking away
    img = sky((150, 130, 122), (92, 72, 66), stars=0); d = ImageDraw.Draw(img); aravalli(d, 940, (112, 92, 86), 300, 8); G = 1250; d.rectangle((0, G, W, H), fill=(62, 46, 40))
    for k, x in enumerate((90, 260, 430)):
        h = (230, 150, 190)[k]; d.polygon([(x - 74, G), (x - 62, G - h), (x - 10, G - h + 50), (x + 30, G - h - 10), (x + 62, G - h + 40), (x + 74, G)], fill=(82, 54, 44)); d.rectangle((x - 40, G - 70, x + 40, G - 6), fill=(30, 22, 20))
    branch(d, 950, G, math.pi / 2, 170, 26, 6, (40, 28, 26))
    for x, s in ((600, 0.85), (710, 0.75), (800, 0.62)): person(d, x, G + 50, s, 1, 0.4, (28, 20, 18)); d.ellipse((x - 34 * s, G + 50 - 385 * s, x + 34 * s, G + 50 - 325 * s), fill=(28, 20, 18))
    return img
def scene_zw_today():   # today: morning light, a visitor lays a hand on the retort wall
    img = sky((150, 196, 226), (236, 214, 176), stars=0); d = ImageDraw.Draw(img); aravalli(d, 860, (136, 122, 92), 280, 5); G = 1290; d.rectangle((0, G, W, H), fill=(84, 58, 40))
    retort_wall(d, 360, 480, W, G, 54, (128, 84, 58)); person(d, 230, G + 50, 1.75, 1, 0, (34, 24, 24)); d.line((285, G - 400, 400, G - 440), fill=(34, 24, 24), width=28)
    return img
# ---------- जरासंध, भाग 2 (Bharat reel 27); Tamil keys ----------
def fighter(d, P, s, col, w=46):   # jointed figure: P = dict of points head, neck, hip, and limb chains (lists of points)
    d.ellipse((P["head"][0] - 34 * s, P["head"][1] - 40 * s, P["head"][0] + 34 * s, P["head"][1] + 40 * s), fill=col)
    (nx, ny), (hx, hy) = P["neck"], P["hip"]; L = max(1, math.hypot(hx - nx, hy - ny)); ux, uy = -(hy - ny) / L, (hx - nx) / L
    d.polygon([(nx + ux * 72 * s, ny + uy * 72 * s), (nx - ux * 72 * s, ny - uy * 72 * s), (hx - ux * 44 * s, hy - uy * 44 * s), (hx + ux * 44 * s, hy + uy * 44 * s)], fill=col)
    d.line((*P["head"], nx, ny), fill=col, width=int(38 * s))
    for ch in P["limbs"]:
        d.line(ch, fill=col, width=int(w * s), joint="curve")
        for (x, y) in ch: r = w * s / 2; d.ellipse((x - r, y - r, x + r, y + r), fill=col)
def scene_jd_seam():   # Jarasandha, a giant silhouette with a glowing seam where Jara joined the two halves
    img = sky((70, 34, 40), (20, 10, 16), stars=60); img = add_glow(img, 540, 850, 430, (130, 62, 26)); d = ImageDraw.Draw(img); G = 1330; S = (12, 6, 9)
    d.rectangle((0, G, W, H), fill=S)
    fighter(d, {"head": (540, 560), "neck": (540, 650), "hip": (540, 960), "limbs": [[(425, 670), (350, 830), (400, 970)], [(655, 670), (730, 830), (680, 970)],
        [(490, 960), (460, 1140), (440, G)], [(590, 960), (620, 1140), (640, G)]]}, 1.7, S)
    crown(d, 540, 500, 2.0)
    pts = [(540 + (7 if k % 2 else -7), 520 + k * 30) for k in range(17)]
    g = Image.new("RGB", (W, H)); ImageDraw.Draw(g).line(pts, fill=(255, 150, 50), width=26); g = g.filter(ImageFilter.GaussianBlur(16))
    img = Image.fromarray(np.clip(np.asarray(img, np.int16) + np.asarray(g, np.int16), 0, 255).astype(np.uint8))
    ImageDraw.Draw(img).line(pts, fill=(255, 226, 150), width=7); return img
def guest(d, x, G, s, S, k=1, up=False, broad=False):
    person(d, x, G, s, k, 0, S, arm_up=up); d.ellipse((x - 13 * s, G - 352 * s, x + 13 * s, G - 322 * s), fill=S)
    if broad: d.polygon([(x - 58 * s, G - 275 * s), (x + 58 * s, G - 275 * s), (x + 40 * s, G - 130 * s), (x - 40 * s, G - 130 * s)], fill=S)
def jd_king(d, x, G, s, S, k=-1, up=False):
    guest(d, x, G, s, S, k, up, True); d.ellipse((x - 20 * s, G - 354 * s, x + 20 * s, G - 320 * s), fill=S); crown(d, x, G - 330 * s, s)
def scene_jd_demand():   # the three guests on the left, Krishna speaking; Jarasandha before his throne
    img = js_hall(); d = ImageDraw.Draw(img); S = (14, 7, 6); G = 1300
    d.rounded_rectangle((760, 760, 960, G), radius=70, fill=(34, 15, 11)); jd_king(d, 850, G, 1.6, S)
    guest(d, 170, G, 1.45, S, broad=True); guest(d, 330, G, 1.25, S); guest(d, 500, G, 1.3, S, up=True)
    d.line((540, G - 340, 640, G - 390), fill=S, width=22); return img
def scene_jd_choice():   # Jarasandha points at Bhima, who stands in the light
    img = js_hall((90, 50, 20)); img = add_glow(img, 350, 950, 260, (150, 96, 34)); d = ImageDraw.Draw(img); S = (14, 7, 6); G = 1300
    guest(d, 130, G, 1.05, (30, 15, 11)); guest(d, 560, G, 1.05, (30, 15, 11)); guest(d, 350, G, 1.75, S, broad=True)
    jd_king(d, 860, G, 1.7, S); d.line((800, G - 445, 620, G - 480), fill=S, width=34); d.line((620, G - 480, 570, G - 484), fill=S, width=14); return img
def scene_jd_son():   # Jarasandha gives his son Sahadeva the crown
    img = js_hall((150, 92, 34)); img = add_glow(img, 400, 800, 110, (170, 110, 30)); d = ImageDraw.Draw(img); S = (14, 7, 6); G = 1300
    d.rounded_rectangle((290, 830, 510, G), radius=80, fill=(40, 18, 12)); person(d, 400, G, 1.15, 1, 0, S)
    guest(d, 730, G, 1.6, S, -1, broad=True)
    for y in (0, 34): d.line((680, G - 420 + y, 450, G - 455), fill=S, width=26)
    crown(d, 400, G - 420, 1.9); return img
def jd_arena(img, G):
    d = ImageDraw.Draw(img); d.rectangle((0, G, W, H), fill=(26, 13, 10))
    for x in range(-20, W + 40, 62): h = 150 + 26 * math.sin(x * 1.7); d.ellipse((x - 20, G - h - 40, x + 20, G - h), fill=(44, 21, 16)); d.rectangle((x - 30, G - h, x + 30, G), fill=(44, 21, 16))   # the watching crowd
    d.rectangle((0, G - 60, W, G), fill=(30, 15, 11)); return d
def scene_jd_wrestle():   # the grapple, half day and half night, thirteen marks above
    a = np.asarray(sky((226, 140, 60), (130, 60, 30), stars=0), np.float32); b = np.asarray(sky((30, 34, 78), (24, 16, 36)), np.float32)
    m = (1 / (1 + np.exp(-(np.arange(W) - 540) / 60.0)))[None, :, None]; img = Image.fromarray((a * (1 - m) + b * m).astype(np.uint8))
    img = add_glow(img, 200, 640, 130, (120, 90, 30)); d = ImageDraw.Draw(img); d.ellipse((135, 575, 265, 705), fill=(255, 220, 130)); img = moon(img, 880, 640, 58)
    G = 1290; d = jd_arena(img, G); S = (10, 5, 6)
    for k in range(13): x = 120 + k * 70; d.ellipse((x - 17, 443, x + 17, 477), fill=(255, 206, 96))
    fighter(d, {"head": (455, 745), "neck": (420, 820), "hip": (330, 1020), "limbs": [[(450, 830), (560, 800), (660, 850)], [(400, 850), (520, 930), (640, 920)],
        [(350, 1020), (440, 1130), (400, G)], [(310, 1020), (230, 1150), (150, G)]]}, 1.35, S)
    fighter(d, {"head": (625, 745), "neck": (660, 820), "hip": (750, 1020), "limbs": [[(630, 830), (520, 800), (420, 850)], [(680, 850), (560, 940), (440, 920)],
        [(730, 1020), (640, 1130), (680, G)], [(770, 1020), (850, 1150), (930, G)]]}, 1.35, (24, 10, 12)); crown(d, 625, 700, 1.3); return img
def scene_jd_tired():   # the fourteenth night: Jarasandha stands bent with tiredness, Krishna gives Bhima the hint
    img = moon(sky((40, 42, 88), (20, 16, 36)), 540, 600, 100); G = 1290; d = jd_arena(img, G); S = (9, 6, 14)
    fighter(d, {"head": (640, 960), "neck": (700, 960), "hip": (850, 1030), "limbs": [[(700, 980), (720, 1080), (760, 1140)], [(710, 960), (690, 1070), (740, 1150)],
        [(840, 1030), (760, 1140), (790, G)], [(860, 1030), (910, 1150), (900, G)]]}, 1.25, S); crown(d, 622, 925, 1.2)
    guest(d, 420, G, 1.6, S, broad=True); guest(d, 180, G, 1.3, S, up=True); d.line((225, G - 340, 320, G - 385), fill=S, width=22)
    img = add_glow(img, 180, 850, 90, (110, 84, 30)); d = ImageDraw.Draw(img); guest(d, 180, G, 1.3, S, up=True)
    d.polygon([(186, 846), (214, 800), (222, 846)], fill=(60, 150, 140)); d.ellipse((205, 815, 219, 837), fill=(240, 200, 80)); return img   # peacock feather
def scene_jd_lift():   # Bhima with raised arms; the whirling figure is drawn per frame
    img = sky((56, 36, 70), (24, 14, 26)); img = add_glow(img, 540, 720, 400, (130, 62, 26)); G = 1300; d = jd_arena(img, G); S = (10, 5, 7)
    fighter(d, {"head": (540, 830), "neck": (540, 905), "hip": (540, 1090), "limbs": [[(455, 920), (420, 800), (480, 680)], [(625, 920), (660, 800), (600, 680)],
        [(510, 1090), (450, 1180), (420, G)], [(570, 1090), (630, 1180), (660, G)]]}, 1.4, S); return img
def scene_jd_twig():   # folk telling: a hand on each half of a split reed, one half turned the other way
    img = sky((50, 48, 96), (20, 18, 40)); img = add_glow(img, 540, 850, 340, (120, 84, 30)); d = ImageDraw.Draw(img); S = (9, 7, 14); c, c2 = (232, 204, 110), (150, 118, 52)
    for k in (-1, 1):
        X = lambda a: 540 + k * a
        d.line([(X(560), 1330), (X(330), 1080), (X(215), 930)], fill=S, width=110, joint="curve"); d.ellipse((X(205) - 78, 830, X(205) + 78, 990), fill=S)
        y0, y1 = (560, 1140) if k < 0 else (600, 1180)
        d.polygon([(X(150), y0), (X(118), y0 + 30), (X(98), y1), (X(140), y1)], fill=c); d.line((X(120), y0 + 40, X(104), y1 - 6), fill=c2, width=6)
        for f in range(4): d.rounded_rectangle((min(X(222), X(86)), 842 + f * 36, max(X(222), X(86)), 872 + f * 36), radius=15, fill=S)
        for t in range(3): yy = (520 - t * 44) if k < 0 else (1220 + t * 44); s = -1 if k < 0 else 1; d.line([(X(120) - 26, yy - s * 20), (X(120), yy + s * 6), (X(120) + 26, yy - s * 20)], fill=(255, 190, 80), width=9)
    return img
def scene_jd_free():   # the prison doors stand open; the kings walk out into the morning
    img = Image.fromarray(np.full((H, W, 3), (30, 22, 26), np.uint8)); d = ImageDraw.Draw(img); G = 1300; S = (12, 8, 9)
    d.rectangle((250, 620, 830, G), fill=(250, 190, 100)); d.pieslice((250, 430, 830, 810), 180, 360, fill=(250, 190, 100))
    img = add_glow(img, 540, 900, 400, (110, 66, 24)); d = ImageDraw.Draw(img); d.rectangle((0, G, W, H), fill=S); d.polygon([(250, G), (830, G), (1000, H), (80, H)], fill=(96, 58, 34))
    for k in (-1, 1):   # open barred leaves
        for q in range(4): x = 540 + k * (315 + q * 52); d.line((x, 600 - q * 18, x, G + q * 14), fill=S, width=16)
        for y in (720, 1160): d.line((540 + k * 300, y, 540 + k * 480, y - 20), fill=S, width=18)
    for x, s in ((400, 0.85), (680, 0.85), (540, 0.95), (330, 1.15), (750, 1.15), (540, 1.35)):
        person(d, x, G, s, 1 if x > 540 else -1, 0.4, S, arm_up=(s > 1.3)); crown(d, x, G - 330 * s, s)
    return img
def scene_jd_car():   # dawn: the three ride away in Jarasandha's own chariot
    img = sky((236, 156, 84), (150, 70, 46), stars=0); img = add_glow(img, 800, 900, 260, (120, 90, 40)); d = ImageDraw.Draw(img); G = 1290; S = (26, 11, 10)
    d.polygon([(0, 1130), (180, 1010), (380, 1110), (560, 1030), (800, 1120), (W, 1060), (W, G), (0, G)], fill=(150, 76, 48)); d.rectangle((0, G, W, H), fill=S)
    for hx, c in ((825, (52, 24, 20)), (785, S)): horse(d, hx, G, 1.0, 1, c)
    d.line((520, 1140, 760, 1130), fill=S, width=18)
    for x, s in ((190, 1.05), (320, 0.9), (450, 0.9)): guest(d, x, 1090, s, S, broad=(s > 1))
    d.line((110, 1080, 110, 560), fill=S, width=10); d.polygon([(110, 560), (300, 600), (110, 660)], fill=(170, 50, 24))
    d.polygon([(80, 960), (120, 1010), (500, 1010), (560, 940), (540, 1150), (110, 1150)], fill=S); d.line((90, 985, 540, 985), fill=(214, 160, 70), width=8)
    stone_wheel(d, 310, 1170, 120, S, (190, 130, 60)); return img
def jd_whirl(img, a):   # Jarasandha held high and spun: his length shortens and turns as he goes round
    d = ImageDraw.Draw(img); c = math.cos(a); S = (10, 5, 7); cx, cy = 540, 640; P = lambda u, v: (cx + u * (0.25 + 0.75 * abs(c)) * (1 if c >= 0 else -1), cy + v + 0.16 * u * math.sin(a))
    for r in (330, 380): d.arc((cx - r, cy - r * 0.3, cx + r, cy + r * 0.3), int(math.degrees(a)) % 360, int(math.degrees(a)) % 360 + 110, fill=(230, 160, 80), width=6)
    fighter(d, {"head": P(-215, -10), "neck": P(-150, 0), "hip": P(80, 0), "limbs": [[P(-140, 10), P(-220, 70), P(-270, 40)], [P(-130, -10), P(-190, -80), P(-260, -90)],
        [P(80, 10), P(190, 40), P(290, 20)], [P(80, -10), P(190, -40), P(300, -50)]]}, 1.2, S)
    return img
# Chola fleet against Srivijaya (Bharat reel 28); Kannada keys
def dev(size): return _font(size, "Noto Sans Devanagari:bold")
def sea(d, y0, col, line, y1=H):
    d.rectangle((0, y0, W, y1), fill=col)
    for k, yy in enumerate(range(y0 + 16, y1, 34)): d.line([(x, yy + 6 * math.sin(x / 55 + k * 1.7)) for x in range(0, W + 20, 20)], fill=line, width=3)
def chola_ship(d, x, y, s, hull, sail, edge):   # a stylised sailing ship: curved hull, two masts with square sails, pennant
    for mx, mh, sw in ((-50, 330, 120), (75, 270, 100)):
        d.line((x + mx * s, y - 40 * s, x + mx * s, y - mh * s), fill=hull, width=max(3, int(9 * s)))
        d.polygon([(x + (mx - sw * 0.5) * s, y - (mh - 30) * s), (x + (mx + sw * 0.5) * s, y - (mh - 30) * s), (x + (mx + sw * 0.72) * s, y - 95 * s), (x + (mx - sw * 0.38) * s, y - 95 * s)], fill=sail)
        for q in (0.33, 0.66): yy = y - (mh - 30) * s + (mh - 125) * s * q; d.line((x + (mx - sw * 0.45) * s, yy, x + (mx + sw * 0.6) * s, yy), fill=edge, width=max(2, int(3 * s)))
        d.polygon([(x + mx * s, y - mh * s), (x + (mx + 52) * s, y - (mh - 14) * s), (x + mx * s, y - (mh - 28) * s)], fill=(214, 84, 40))
    d.polygon([(x - 190 * s, y - 95 * s), (x - 130 * s, y - 50 * s), (x + 130 * s, y - 50 * s), (x + 205 * s, y - 110 * s), (x + 130 * s, y + 24 * s), (x - 120 * s, y + 24 * s)], fill=hull)
    for q in range(-5, 6): d.ellipse((x + q * 22 * s - 7 * s, y - 40 * s, x + q * 22 * s + 7 * s, y - 26 * s), fill=sail)
CH_FLEET = ((860, 850, .42), (560, 870, .5), (230, 860, .45), (760, 1010, .8), (270, 1060, .95), (660, 1250, 1.25))
def scene_ch_fleet():   # a fleet under sail at sunset (the ships are drawn per frame)
    img = sky((206, 104, 52), (120, 50, 34), stars=0); img = add_glow(img, 560, 760, 300, (150, 90, 36)); d = ImageDraw.Draw(img)
    d.ellipse((460, 660, 660, 860), fill=(255, 214, 130)); sea(d, 820, (72, 36, 40), (138, 70, 48)); return img
def scene_ch_king():   # Rajendra Chola on the shore at dawn, a Dravida temple tower behind, ships waiting
    img = sky((216, 138, 74), (126, 64, 40), stars=0); img = add_glow(img, 760, 700, 300, (120, 76, 34)); d = ImageDraw.Draw(img); G = 1260
    sea(d, 1010, (96, 60, 54), (168, 102, 66)); chola_ship(d, 900, 1060, .5, (40, 20, 16), (196, 126, 76), (110, 60, 38)); chola_ship(d, 650, 1040, .32, (52, 28, 22), (190, 120, 74), (110, 60, 38))
    shikhara(d, 250, 1260, 430, 760, (74, 36, 26)); d.polygon([(0, G - 20), (700, G), (W, G + 60), (W, H), (0, H)], fill=(28, 14, 12))
    jd_king(d, 600, G + 20, 1.75, (14, 7, 7), k=1); return img
def scene_ch_map():   # a parchment sea chart, not to scale: the Tamil coast on the left, Srivijaya's lands on the right (route drawn per frame)
    img = Image.fromarray(np.full((H, W, 3), (196, 156, 98), np.uint8)); d = ImageDraw.Draw(img); land, ed = (126, 82, 42), (74, 42, 20)
    for yy in range(470, 1330, 44): d.line([(x, yy + 7 * math.sin(x / 48 + yy)) for x in range(0, W + 20, 20)], fill=(176, 136, 82), width=3)
    for p in ([(0, 430), (330, 430), (300, 560), (240, 690), (262, 800), (205, 930), (120, 1010), (40, 930), (0, 800)],
              [(780, 430), (860, 430), (900, 600), (960, 760), (990, 900), (940, 930), (880, 820), (820, 640)],
              [(640, 740), (720, 790), (830, 930), (950, 1080), (1010, 1230), (940, 1250), (820, 1120), (700, 930)]):
        d.polygon(p, fill=land); d.line(p + [p[0]], fill=ed, width=6)
    d.ellipse((246, 970, 306, 1070), fill=land, outline=ed, width=5)
    f = dev(46); k = dict(fill=(48, 22, 10), font=f, anchor="mm")
    d.text((150, 640), "चोल राज्य", **k); d.text((640, 1100), "श्रीविजय", **k); d.text((890, 385), "कडारम", **k); return img
def ch_route(img, u):
    d = ImageDraw.Draw(img); P = lambda t: (265 + 430 * t, 800 - 90 * math.sin(math.pi * t) + 20 * t)
    for q in range(int(26 * u)):
        if q % 2 == 0: d.line((P(q / 26), P((q + 1) / 26)), fill=(170, 30, 20), width=11)
    x, y = P(u); chola_ship(d, x, y, .42, (48, 22, 10), (236, 214, 170), (130, 84, 44)); return img
def scene_ch_vihara():   # Nagapattinam: the Buddhist vihara by the sea, lamps lit, monks walking, a ship from Srivijaya
    img = sky((92, 74, 112), (190, 112, 74), stars=40); img = add_glow(img, 400, 960, 360, (120, 78, 32)); d = ImageDraw.Draw(img); G = 1210; S = (40, 22, 26)
    sea(d, 1080, (78, 60, 78), (130, 96, 96)); chola_ship(d, 890, 1120, .6, (34, 18, 24), (176, 124, 90), (90, 56, 48)); d.rectangle((0, G, W, H), fill=(22, 12, 16))
    for k in range(4):   # three-storeyed brick tower after the 19th-century drawings
        w = 210 - k * 38; y = G - k * 150; d.rectangle((380 - w, y - 150, 380 + w, y), fill=S); d.rectangle((380 - w - 18, y - 156, 380 + w + 18, y - 136), fill=(70, 38, 34))
        for q in (-1, 0, 1):
            cx = 380 + q * w * .58; d.rectangle((cx - 17, y - 92, cx + 17, y - 22), fill=(248, 182, 84)); d.pieslice((cx - 17, y - 110, cx + 17, y - 76), 180, 360, fill=(248, 182, 84))
    for x in (640, 730, 820): person(d, x, G + 30, .72, 1, .5, (14, 8, 12))
    return img
def scene_ch_gift():   # the friendship: a Chola king and an envoy of Srivijaya, a charter between them
    img = js_hall((140, 90, 34)); img = add_glow(img, 540, 900, 150, (150, 100, 40)); d = ImageDraw.Draw(img); S = (14, 7, 6); G = 1300
    jd_king(d, 290, G, 1.7, S, k=1); jd_king(d, 790, G, 1.6, S, k=-1)
    d.line((340, G - 440, 490, G - 400), fill=S, width=28); d.line((740, G - 420, 590, G - 400), fill=S, width=28)
    d.rounded_rectangle((465, 850, 615, 930), radius=8, fill=(206, 124, 62))
    for y in (868, 886, 904): d.line((480, y, 600, y), fill=(120, 60, 28), width=4)
    return img
def scene_ch_trade():   # the harbour on the China route: jars, silk bales and lanterns, trading ships at anchor
    img = sky((34, 52, 82), (96, 74, 84), stars=90); img = moon(img, 820, 560, 64); d = ImageDraw.Draw(img)
    sea(d, 850, (30, 46, 70), (66, 88, 112)); chola_ship(d, 300, 950, .8, (14, 14, 24), (130, 92, 74), (70, 48, 46)); chola_ship(d, 800, 920, .6, (18, 20, 32), (112, 84, 78), (66, 48, 50))
    d.rectangle((0, 1130, W, H), fill=(28, 18, 16))
    for x in range(0, W, 120): d.line((x, 1130, x, 1400), fill=(48, 32, 26), width=5)
    for x, s in ((150, 1), (270, .8), (380, 1.05)):   # blue-white jars
        d.ellipse((x - 52 * s, 1130 - 130 * s, x + 52 * s, 1136), fill=(204, 214, 220)); d.rectangle((x - 22 * s, 1130 - 150 * s, x + 22 * s, 1130 - 116 * s), fill=(204, 214, 220))
        d.line([(x - 46 * s + q * 92 * s / 12, 1130 - 66 * s + 9 * s * (-1) ** q) for q in range(13)], fill=(50, 84, 150), width=5)
    for x, y, c in ((620, 1130, (150, 44, 40)), (740, 1130, (190, 140, 60)), (680, 1064, (60, 110, 100))): d.rounded_rectangle((x - 58, y - 64, x + 58, y), radius=20, fill=c); d.line((x, y - 64, x, y), fill=(30, 18, 16), width=5)
    person(d, 930, 1140, 1.0, -1, 0, (10, 7, 9)); return add_glow(img, 870, 1000, 70, (190, 110, 40))
def scene_ch_wall():   # the granite base of the Thanjavur temple with lines of engraved writing (abstract strokes), a lamp held to it
    img = Image.fromarray(np.full((H, W, 3), (74, 56, 46), np.uint8)); img = add_glow(img, 460, 850, 430, (116, 74, 34)); d = ImageDraw.Draw(img); r = random.Random(5)
    for y in range(420, 1240, 164): d.line((0, y, W, y), fill=(44, 30, 24), width=9)
    for row in range(15):
        y = 446 + row * 54; x = 50
        if (y + 40 - 420) % 164 < 44: continue
        while x < 1030:
            w = r.randint(18, 32); d.arc((x, y, x + w, y + 32), r.randint(0, 180), r.randint(250, 420), fill=(232, 178, 104), width=5)
            if r.random() < .55: d.line((x + w, y, x + w, y + 32), fill=(232, 178, 104), width=5)
            x += w + r.choice((10, 12, 26))
    S = (14, 8, 7); d.rectangle((0, 1240, W, H), fill=S); person(d, 800, 1300, 1.5, -1, 0, S, arm_up=True); return add_glow(img, 715, 915, 70, (240, 160, 60))
def scene_ch_port():   # night: the fleet before the walled port of Kadaram, torches on the wall
    img = sky((44, 30, 54), (120, 52, 34), stars=90); img = add_glow(img, 800, 820, 320, (140, 64, 24)); d = ImageDraw.Draw(img); S = (16, 10, 16)
    d.rectangle((560, 700, W, 930), fill=S)
    for x in range(560, W, 62): d.rectangle((x, 668, x + 36, 704), fill=S)
    for x, h in ((680, 230), (880, 330), (1030, 210)):   # tiered roofs inside the wall
        for k in range(3): w = 92 - k * 24; yy = 700 - k * h / 4; d.polygon([(x - w, yy), (x + w, yy), (x + w * .45, yy - h / 4), (x - w * .45, yy - h / 4)], fill=(28, 16, 22))
    sea(d, 920, (44, 24, 34), (110, 56, 42))
    for x, y, s in ((170, 980, .6), (420, 1060, .75), (230, 1230, 1.15), (760, 1240, 1.05)): chola_ship(d, x, y, s, (8, 5, 9), (150, 78, 48), (80, 40, 32))
    for x in (610, 780, 950): img = add_glow(img, x, 690, 42, (240, 140, 40))
    return img
def scene_ch_gate():   # the Vidyadhara torana and the jewelled gate, as the inscription names them (imagined form)
    img = sky((70, 34, 44), (40, 18, 22), stars=0); img = add_glow(img, 540, 860, 420, (170, 104, 36)); d = ImageDraw.Draw(img); g, dk = (214, 152, 62), (120, 70, 26); G = 1290
    d.rectangle((0, G, W, H), fill=(16, 8, 9))
    for x in (270, 810): d.rectangle((x - 46, 660, x + 46, G), fill=g); d.rectangle((x - 66, 640, x + 66, 680), fill=dk); d.rectangle((x - 66, G - 40, x + 66, G), fill=dk)
    for y, ex in ((590, 90), (500, 50)): d.polygon([(200 - ex, y - 26), (540, y - 62), (880 + ex, y - 26), (880 + ex - 16, y + 26), (540, y - 8), (200 - ex + 16, y + 26)], fill=g, outline=dk)
    d.rectangle((330, 760, 750, G), fill=(70, 32, 22)); d.pieslice((330, 620, 750, 900), 180, 360, fill=(70, 32, 22)); d.line((540, 620, 540, G), fill=g, width=8)
    gems = [(206, 40, 52), (46, 150, 110), (66, 110, 206), (240, 226, 190)]; pts = [(x, y) for x in (270, 810) for y in range(720, 1240, 86)] + [(x, y) for x in (395, 480, 600, 685) for y in range(820, 1260, 92)]
    for q, (x, y) in enumerate(pts): d.ellipse((x - 17, y - 17, x + 17, y + 17), fill=gems[q % 4], outline=(250, 206, 120), width=4)
    for x in (110, 970): person(d, x, G, 1.0, 1, 0, (12, 6, 7))
    return img
def ch_plates(img, cx, cy, s=1.0):   # copper plates strung on a ring with a round seal
    d = ImageDraw.Draw(img)
    for k in range(7, -1, -1):
        x, y = cx + k * 9 * s, cy - k * 17 * s; c = (206 - k * 11, 122 - k * 7, 64 - k * 3)
        d.rounded_rectangle((x - 330 * s, y - 130 * s, x + 330 * s, y + 130 * s), radius=int(16 * s), fill=c, outline=(104, 54, 26), width=4)
    r = random.Random(3)
    for row in range(6):
        x, y = cx - 180 * s, cy - 104 * s + row * 36 * s
        while x < cx + 300 * s: w = r.randint(13, 22) * s; d.arc((x, y, x + w, y + 20 * s), r.randint(0, 180), r.randint(260, 420), fill=(92, 44, 20), width=3); x += w + r.choice((7, 9, 18)) * s
    d.ellipse((cx - 400 * s, cy - 90 * s, cx - 220 * s, cy + 90 * s), outline=(150, 86, 42), width=int(18 * s)); d.ellipse((cx - 470 * s, cy - 56 * s, cx - 358 * s, cy + 56 * s), fill=(176, 104, 50), outline=(90, 46, 20), width=6)
    return img
def scene_ch_plates():   # a library far away: the plates in lamplight, shelves behind
    img = Image.fromarray(np.full((H, W, 3), (40, 32, 36), np.uint8)); d = ImageDraw.Draw(img); r = random.Random(8)
    for y in (600, 800):
        x = 20
        while x < 1060: w = r.randint(24, 46); h = r.randint(110, 160); d.rectangle((x, y - h, x + w, y), fill=r.choice(((74, 44, 36), (50, 58, 66), (82, 66, 42), (58, 40, 52)))); x += w + 5
        d.rectangle((0, y, W, y + 18), fill=(70, 48, 34))
    d.rectangle((0, 1230, W, H), fill=(58, 36, 26)); img = add_glow(img, 540, 1040, 400, (110, 74, 34)); return ch_plates(img, 590, 1080, 1.05)
def scene_ch_home():   # the plates come home: sunrise over the Tamil coast, temple tower, the plates glowing in front
    img = sky((240, 168, 92), (200, 104, 56), stars=0); img = add_glow(img, 540, 760, 360, (90, 70, 40)); d = ImageDraw.Draw(img)
    shikhara(d, 540, 1000, 420, 560, (110, 56, 34)); d.rectangle((0, 1000, W, H), fill=(62, 30, 22))
    for x in (110, 960): palm(d, x, 1010, 420, (80, 40, 26))
    return ch_plates(img, 590, 1180, .78)
CH_SCENES = {"ಅ": scene_ch_fleet, "ಆ": scene_ch_king, "ಇ": scene_ch_map, "ಈ": scene_ch_gift, "ಉ": scene_ch_vihara, "ಊ": scene_ch_trade, "ಋ": scene_ch_wall, "ಎ": scene_ch_port,
             "ಏ": scene_ch_gate, "ಐ": scene_ch_plates, "ಒ": scene_ch_home}
# ---------- कल की चिट्ठी (Dastak Series 11, reel 31); katakana keys グ onwards ----------
SHAWL, KHAKI, BOX_R = (122, 34, 40), (98, 84, 56), (150, 26, 24)
def snow_ground(d, y0, col=(112, 122, 142), seed=5):   # a soft uneven snow surface from y0 down
    d.polygon([(0, H), (0, y0)] + [(x, y0 + 22 * math.sin(x / 150 + seed) + 9 * math.sin(x / 47)) for x in range(0, W + 40, 40)] + [(W, H)], fill=col)
def pine(d, x, base, h, col, snow=None):
    d.rectangle((x - h * .03, base - h * .2, x + h * .03, base), fill=col)
    for k in range(5):
        y = base - h * (.12 + k * .17); w = h * (.27 - k * .045); d.polygon([(x - w, y), (x + w, y), (x, y - h * .3)], fill=col)
        if snow: d.line([(x - w * .9, y - 4), (x - w * .35, y - h * .1)], fill=snow, width=max(2, int(h * .014)))
def hill_house(d, x, base, w, lit=True, wall=(30, 27, 32), roof=(132, 142, 162)):   # stone house with a snow-covered slate roof
    d.rectangle((x - w * .5, base - w * .55, x + w * .5, base), fill=wall)
    d.polygon([(x - w * .64, base - w * .5), (x, base - w * .98), (x + w * .64, base - w * .5)], fill=roof); d.polygon([(x - w * .64, base - w * .5), (x + w * .64, base - w * .5), (x + w * .5, base - w * .43), (x - w * .5, base - w * .43)], fill=(16, 14, 18))
    d.rectangle((x - w * .1, base - w * .34, x + w * .1, base), fill=(14, 11, 12))
    for q in (-.33, .33): d.rectangle((x + (q - .08) * w, base - w * .32, x + (q + .08) * w, base - w * .15), fill=(226, 164, 72) if lit else (8, 8, 11))
def letterbox(d, x, base, s, lock=True):   # old red pillar box with a snow cap; the slot is 0.78 * 420 * s above the base
    w, h = 95 * s, 420 * s
    d.rectangle((x - w * 1.1, base - 34 * s, x + w * 1.1, base), fill=(18, 14, 16)); d.rectangle((x - w, base - h, x + w, base - 34 * s), fill=BOX_R)
    d.rectangle((x - w, base - h, x - w * .72, base - 34 * s), fill=(104, 16, 18)); d.rectangle((x + w * .72, base - h, x + w, base - 34 * s), fill=(104, 16, 18))
    d.pieslice((x - w * 1.2, base - h - 62 * s, x + w * 1.2, base - h + 62 * s), 180, 360, fill=(118, 20, 20)); d.pieslice((x - w * 1.14, base - h - 84 * s, x + w * 1.1, base - h + 34 * s), 180, 360, fill=(176, 186, 204))
    d.rounded_rectangle((x - w * .62, base - h * .82, x + w * .62, base - h * .74), radius=int(6 * s), fill=(6, 4, 5), outline=(70, 12, 14), width=max(2, int(5 * s)))
    d.rectangle((x - w * .62, base - h * .6, x + w * .62, base - h * .16), outline=(88, 14, 16), width=max(2, int(6 * s)))
    f = _font(max(10, int(40 * s)), "Noto Sans Devanagari:bold"); d.text((x, base - h * .67), "डाक", font=f, fill=(222, 196, 150), anchor="mm")
    for q in range(7): d.ellipse((x - w * .8 + (q * 53 % 160) * s * .95, base - h * (.2 + (q * 37 % 60) / 100), x - w * .8 + (q * 53 % 160) * s * .95 + 13 * s, base - h * (.2 + (q * 37 % 60) / 100) + 20 * s), fill=(92, 44, 24))   # rust
    if lock: padlock(d, x, base - h * .36, s * .8, (112, 64, 34))
def box_letter(d, x, base, s, out=1.0, name=None):   # envelope coming out of the slot by `out` (0..1)
    y = base - 420 * s * .78; w = 46 * s; L = 92 * s * out
    if L < 3: return
    d.polygon([(x - w, y), (x + w, y), (x + w * 1.08, y + L), (x - w * 1.08, y + L)], fill=(222, 212, 186), outline=(150, 136, 110)); d.rectangle((x - w * 1.02, y - 4 * s, x + w * 1.02, y + 3 * s), fill=(6, 4, 5))
    if name and out > .8: d.text((x, y + L * .55), name, font=_font(int(38 * s), "Noto Sans Devanagari:bold"), fill=(24, 20, 60), anchor="mm")
def meera(d, x, y, s, front=True, bag=True):   # the postwoman: khaki coat, maroon shawl over her head, brown mail bag
    hh = 330 * s; sk = (150, 108, 80)
    for q in (-1, 1): d.line((x + q * 15 * s, y - hh * .4, x + q * 16 * s, y), fill=(10, 9, 12), width=int(26 * s) + 1)
    d.polygon([(x - 42 * s, y - hh + 56 * s), (x + 42 * s, y - hh + 56 * s), (x + 54 * s, y - hh * .26), (x - 54 * s, y - hh * .26)], fill=KHAKI)
    for q in (-1, 1): d.line((x + q * 42 * s, y - hh + 72 * s, x + q * 54 * s, y - hh * .42), fill=(82, 70, 46), width=int(20 * s) + 1)
    d.ellipse((x - 33 * s, y - hh - 12 * s, x + 33 * s, y - hh + 62 * s), fill=SHAWL); d.polygon([(x - 33 * s, y - hh + 24 * s), (x + 33 * s, y - hh + 24 * s), (x + 52 * s, y - hh + 92 * s), (x, y - hh + 116 * s), (x - 52 * s, y - hh + 92 * s)], fill=SHAWL)
    if front:
        d.ellipse((x - 20 * s, y - hh + 2 * s, x + 20 * s, y - hh + 54 * s), fill=sk); d.pieslice((x - 21 * s, y - hh, x + 21 * s, y - hh + 34 * s), 180, 360, fill=(14, 10, 12))
        for q in (-8, 8): d.ellipse((x + (q - 4) * s, y - hh + 23 * s, x + (q + 4) * s, y - hh + 29 * s), fill=(236, 228, 216)); d.ellipse((x + (q - 2) * s, y - hh + 23 * s, x + (q + 2) * s, y - hh + 29 * s), fill=(8, 6, 8))
        d.line((x - 6 * s, y - hh + 43 * s, x + 6 * s, y - hh + 43 * s), fill=(96, 44, 42), width=max(2, int(3 * s)))
    if bag: d.line((x - 36 * s, y - hh + 74 * s, x + 50 * s, y - hh * .48), fill=(58, 38, 24), width=int(8 * s) + 1); d.rounded_rectangle((x + 24 * s, y - hh * .5, x + 94 * s, y - hh * .28), radius=int(8 * s), fill=(74, 48, 28), outline=(44, 28, 18), width=max(2, int(4 * s)))
def snow_hills(top, bot, far, near):
    img = sky(top, bot, stars=0); d = ImageDraw.Draw(img)
    d.polygon([(0, 900), (0, 560), (190, 400), (370, 560), (560, 330), (760, 540), (930, 420), (W, 560), (W, 900)], fill=far)
    d.polygon([(0, 1100), (0, 800), (260, 690), (520, 800), (800, 660), (W, 790), (W, 1100)], fill=near); return img
def scene_kc_village():   # dusk: the snowbound hill village, the red box alone in front with a letter in its mouth
    img = snow_hills((30, 38, 62), (44, 50, 72), (58, 68, 94), (42, 49, 70)); d = ImageDraw.Draw(img)
    for x, b, w in ((150, 850, 170), (400, 810, 150), (850, 830, 180), (620, 900, 190)): hill_house(d, x, b, w)
    for x, h in ((40, 300), (290, 230), (1000, 380), (740, 230)): pine(d, x, 960, h, (14, 18, 26), (104, 114, 134))
    snow_ground(d, 940, (88, 98, 122)); img = add_glow(img, 540, 1060, 300, (60, 16, 14)); d = ImageDraw.Draw(img)
    letterbox(d, 540, 1310, 1.05); box_letter(d, 540, 1310, 1.05); return img
def scene_kc_meera():   # Meera on her round in the village lane, a letter in her hand
    img = snow_hills((120, 132, 156), (150, 158, 176), (134, 146, 170), (104, 114, 138)); d = ImageDraw.Draw(img)
    hill_house(d, 170, 1030, 400, True, (66, 58, 60), (196, 204, 218)); hill_house(d, 930, 1000, 360, True, (62, 56, 58), (196, 204, 218)); pine(d, 720, 960, 330, (40, 52, 54), (190, 200, 214))
    snow_ground(d, 1010, (176, 184, 202)); meera(d, 520, 1400, 2.1)
    d.polygon([(330, 1085), (440, 1060), (452, 1125), (342, 1150)], fill=(236, 226, 200), outline=(150, 136, 110)); d.ellipse((392, 1094, 440, 1136), fill=(150, 108, 80)); return img
def kc_box(night=False, lock=True):   # the red box filling the frame, pines behind
    img = snow_hills(*(((14, 18, 34), (22, 27, 44), (28, 34, 52), (20, 25, 40)) if night else ((104, 114, 138), (134, 142, 160), (116, 126, 148), (88, 98, 120)))); d = ImageDraw.Draw(img)
    for x, h in ((110, 620), (960, 700), (290, 420)): pine(d, x, 1080, h, (8, 11, 18) if night else (40, 50, 58), (52, 60, 80) if night else (170, 180, 196))
    snow_ground(d, 1060, (58, 66, 88) if night else (166, 174, 192)); letterbox(d, 540, 1370, 2.1, lock); return img
def scene_kc_box(): return kc_box()
def scene_kc_boxletter():
    img = kc_box(); box_letter(ImageDraw.Draw(img), 540, 1370, 2.1); return img
def scene_kc_blank():   # the tailor (measuring tape round his neck) holds up the empty sheet; the envelope reads "दर्ज़ी"
    img = Image.fromarray(np.full((H, W, 3), (26, 19, 17), np.uint8)); img = add_glow(img, 800, 420, 420, (110, 72, 28)); d = ImageDraw.Draw(img)
    for k, c in enumerate(((84, 40, 44), (44, 62, 84), (92, 78, 40), (50, 74, 54))): d.rectangle((40, 420 + k * 74, 290, 484 + k * 74), fill=c)
    x, y, s = 540, 1500, 2.9; hh = 330 * s; sk = (128, 90, 64)
    d.rounded_rectangle((x - 165, y - hh + 165, x + 165, y), radius=60, fill=(74, 72, 78)); d.ellipse((x - 72, y - hh - 10, x + 72, y - hh + 168), fill=sk); d.pieslice((x - 80, y - hh - 34, x + 80, y - hh + 110), 180, 360, fill=(160, 156, 150))
    for q in (-28, 28): d.ellipse((x + q - 24, y - hh + 62, x + q + 24, y - hh + 102), outline=(30, 24, 22), width=5); d.ellipse((x + q - 6, y - hh + 78, x + q + 6, y - hh + 91), fill=(8, 6, 6))
    d.arc((x - 24, y - hh + 118, x + 24, y - hh + 146), 200, 340, fill=(64, 30, 28), width=6)
    d.line([(x - 84, y - hh + 440), (x - 62, y - hh + 180), (x + 62, y - hh + 180), (x + 84, y - hh + 440)], fill=(206, 176, 60), width=20)
    d.polygon([(330, 900), (770, 880), (790, 1270), (320, 1290)], fill=(236, 230, 214), outline=(160, 150, 128))
    for hx in (318, 786): d.ellipse((hx - 42, 1050, hx + 42, 1140), fill=sk)
    d.polygon([(800, 1130), (1040, 1100), (1060, 1240), (816, 1268)], fill=(214, 198, 160), outline=(140, 122, 92)); d.text((930, 1184), "दर्ज़ी", font=_font(68, "Noto Sans Devanagari:bold"), fill=(24, 20, 60), anchor="mm"); return img
def scene_kc_machine():   # the tailor's room in cold morning light: empty stool, the sewing machine (wheel and needle move per frame)
    img = Image.fromarray(np.full((H, W, 3), (36, 38, 48), np.uint8)); d = ImageDraw.Draw(img)
    d.rectangle((90, 380, 400, 740), fill=(134, 146, 170), outline=(22, 20, 24), width=20); d.line((245, 380, 245, 740), fill=(22, 20, 24), width=12); d.line((90, 560, 400, 560), fill=(22, 20, 24), width=12)
    d.rectangle((0, 1180, W, H), fill=(26, 25, 32)); d.line((640, 420, 900, 420), fill=(18, 16, 18), width=10)
    d.polygon([(700, 430), (840, 430), (880, 700), (660, 700)], fill=(74, 72, 78))   # his coat still hangs there
    d.rectangle((170, 1000, 930, 1036), fill=(92, 60, 36))
    for x in (210, 860): d.rectangle((x, 1036, x + 26, 1330), fill=(60, 38, 24))
    B = (12, 11, 14); d.rectangle((300, 960, 800, 1000), fill=B); d.rectangle((690, 800, 770, 960), fill=B); d.rounded_rectangle((330, 770, 770, 840), radius=26, fill=B); d.rectangle((330, 800, 396, 900), fill=B); d.line((440, 806, 660, 806), fill=(176, 138, 60), width=7)
    d.polygon([(180, 990), (400, 984), (400, 1000), (270, 1006), (250, 1160), (190, 1150)], fill=(122, 34, 40)); d.ellipse((440, 1236, 620, 1270), fill=(70, 46, 30))
    for x in (470, 580): d.line((x, 1256, x + (-14 if x < 500 else 14), 1400), fill=(56, 36, 24), width=14)
    return add_glow(img, 240, 560, 340, (36, 44, 62))
def scene_kc_prints():   # dawn: one line of footprints in the snow going up to the box, none coming back
    img = snow_hills((134, 142, 166), (176, 178, 192), (150, 160, 182), (122, 132, 154)); d = ImageDraw.Draw(img)
    for x, h in ((90, 420), (980, 470), (830, 300)): pine(d, x, 830, h, (46, 56, 64), (196, 204, 218))
    snow_ground(d, 800, (188, 195, 212)); letterbox(d, 560, 900, .62)
    for k in range(13):
        u = k / 12; y = 1500 - 570 * u ** .75; s = 1.25 - .95 * u; x = 300 + 250 * u + (30 if k % 2 else -30) * s
        d.ellipse((x - 24 * s, y - 34 * s, x + 24 * s, y + 20 * s), fill=(98, 106, 130)); d.ellipse((x - 18 * s, y + 18 * s, x + 18 * s, y + 42 * s), fill=(98, 106, 130))
    return img
def scene_kc_stamp():   # close-up: a round postmark with tomorrow's date, the year rubbed out
    img = Image.fromarray(np.full((H, W, 3), (200, 184, 146), np.uint8)); img = add_glow(img, 500, 760, 520, (34, 28, 16)); d = ImageDraw.Draw(img); I = (52, 34, 62)
    for k in range(60): x, y = (k * 197) % W, (k * 331) % H; d.ellipse((x, y, x + 5, y + 4), fill=(168, 148, 108))
    for k in range(9): d.arc((-400 + k * 2, 330 + k * 130, 190, 470 + k * 130), 300, 60, fill=(120, 98, 104), width=7)
    for r, w in ((400, 14), (300, 7)): d.ellipse((540 - r, 800 - r, 540 + r, 800 + r), outline=I, width=w)
    F = lambda n: _font(n, "Noto Sans Devanagari:bold")
    d.text((540, 690), "3", font=F(170), fill=I, anchor="mm"); d.text((540, 840), "जनवरी", font=F(112), fill=I, anchor="mm")
    sm = Image.new("L", (W, H)); sd = ImageDraw.Draw(sm); sd.ellipse((390, 925, 700, 1035), fill=190); sd.line((420, 1000, 760, 950), fill=170, width=44); sm = sm.filter(ImageFilter.GaussianBlur(16)); img.paste(Image.new("RGB", (W, H), (104, 82, 94)), (0, 0), sm)
    d = ImageDraw.Draw(img); d.text((540, 460), "डाक", font=F(62), fill=I, anchor="mm"); return img
def scene_kc_hide():   # night: Meera behind a pine trunk, watching the box from a distance
    img = snow_hills((12, 16, 32), (20, 25, 42), (28, 34, 54), (20, 25, 40)); img = moon(img, 800, 420, 48); d = ImageDraw.Draw(img)
    for x, h in ((620, 360), (1010, 460)): pine(d, x, 900, h, (8, 11, 18), (48, 56, 76))
    snow_ground(d, 880, (62, 71, 96)); img = add_glow(img, 800, 930, 190, (50, 12, 12)); d = ImageDraw.Draw(img); letterbox(d, 800, 1080, .75)
    meera(d, 300, 1480, 2.4, True, False); d.rectangle((0, 0, 232, H), fill=(13, 10, 12))
    for k in range(16): d.line((24 + (k * 61) % 190, k * 120, 30 + (k * 61) % 190, k * 120 + 90), fill=(28, 22, 24), width=8)
    d.rectangle((214, 0, 236, H), fill=(84, 94, 116))
    for k in range(4): d.rounded_rectangle((192, 1060 + k * 28, 262, 1082 + k * 28), radius=10, fill=(150, 108, 80))
    return img
def scene_kc_night(): return kc_box(True)   # the box at night; after the knock the envelope slides out (per frame)
def scene_kc_note():   # Meera's hands hold the sheet, and this one is not blank
    img = Image.fromarray(np.full((H, W, 3), (14, 16, 26), np.uint8)); img = add_glow(img, 540, 820, 520, (70, 48, 20)); d = ImageDraw.Draw(img)
    d.polygon([(190, 480), (880, 450), (900, 1190), (180, 1210)], fill=(222, 212, 186)); d.line((186, 840, 890, 822), fill=(190, 176, 146), width=5)
    F = lambda n: _font(n, "Noto Sans Devanagari:bold"); I = (24, 20, 60)
    d.text((540, 620), "मीरा,", font=F(120), fill=I, anchor="mm"); d.text((540, 890), "अब सच", font=F(132), fill=(132, 14, 18), anchor="mm"); d.text((540, 1060), "मान लो", font=F(132), fill=(132, 14, 18), anchor="mm")
    for q, x in ((1, 150), (-1, 930)):
        d.polygon([(x - q * 200, H), (x - q * 200, 1180), (x - q * 30, 1060), (x + q * 50, 1150), (x - q * 60, H)], fill=KHAKI); d.ellipse((x - 66, 1010, x + 66, 1170), fill=(150, 108, 80)); d.rounded_rectangle((x + q * 28 - 34, 1000, x + q * 28 + 34, 1100), radius=30, fill=(164, 120, 90))
    return img
KC_SCENES = {"グ": scene_kc_village, "ゲ": scene_kc_meera, "ゴ": scene_kc_box, "ザ": scene_kc_boxletter, "ジ": scene_kc_blank, "ズ": scene_kc_machine, "ゼ": scene_kc_prints,
             "ゾ": scene_kc_stamp, "ダ": scene_kc_hide, "ヂ": scene_kc_night, "デ": scene_kc_note}
FLAKES = [(random.random() * W, random.random() * H, random.uniform(2, 6), random.uniform(90, 230)) for _ in range(150)]
SLIDE_T = next((timings[i][0] + 0.2 for i, l in enumerate(LINES) if l.get("slide")), 1e9)   # line where the envelope comes out of the box (scene ヂ)
# ---------- भीम और हनुमान (Bharat reel 29); Malayalam keys ----------
def plantain(d, x, base, h, col, lean=1):   # banana tree: thick stem, broad drooping leaves
    d.polygon([(x - h * .045, base), (x + h * .045, base), (x + h * .025, base - h * .62), (x - h * .025, base - h * .62)], fill=col)
    tx, ty = x, base - h * .6
    for a, L in ((-78, .42), (-48, .5), (-18, .46), (12, .46), (42, .5), (74, .42)):
        pts = []; n = 12
        for q in range(n + 1):
            u = q / n; r = math.radians(a + lean * 4); px = tx + math.sin(r) * L * h * u * 1.05; py = ty - math.cos(r) * L * h * u + .30 * h * u * u
            pts.append((px, py, h * .062 * math.sin(math.pi * min(1, u * .92 + .06))))
        d.polygon([(p[0], p[1] - p[2]) for p in pts] + [(p[0], p[1] + p[2]) for p in reversed(pts)], fill=col)
def curve(d, P, w0, w1, col, n=70):   # tapering cubic bezier, used for the tail
    for q in range(n + 1):
        t = q / n; c = ((1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t * t * (1 - t), t ** 3)
        x = sum(k * p[0] for k, p in zip(c, P)); y = sum(k * p[1] for k, p in zip(c, P)); r = (w0 + (w1 - w0) * t) / 2
        d.ellipse((x - r, y - r, x + r, y + r), fill=col)
def vanar_head(d, x, y, r, col, side=1):   # side profile with a gentle muzzle and round ear
    d.ellipse((x - r, y - r, x + r, y + r), fill=col); d.ellipse((x + side * r * .75 - r * .5, y - r * .1, x + side * r * .75 + r * .5, y + r * .75), fill=col)
    d.ellipse((x - side * r * .75 - r * .34, y - r * .5, x - side * r * .75 + r * .34, y + r * .2), fill=col)
def vanar_lying(d, x, G, s, col, up=0):   # reclining on one elbow, head to the left, tail running to the right
    hx, hy = x - 200 * s, G - (190 + 40 * up) * s
    d.polygon([(x - 215 * s, G - 130 * s), (x - 120 * s, G - 175 * s), (x + 60 * s, G - 120 * s), (x + 150 * s, G - 125 * s), (x + 190 * s, G - 40 * s), (x + 150 * s, G), (x - 190 * s, G)], fill=col)
    d.ellipse((x + 40 * s, G - 150 * s, x + 200 * s, G), fill=col); d.ellipse((x - 240 * s, G - 180 * s, x - 90 * s, G - 30 * s), fill=col)
    d.line([(hx + 10 * s, hy), (x - 165 * s, G - 120 * s)], fill=col, width=int(70 * s)); vanar_head(d, hx, hy, 52 * s, col, -1)
    d.line([(x - 200 * s, G - 110 * s), (x - 265 * s, G - 15 * s), (x - 330 * s, G - 12 * s)], fill=col, width=int(36 * s), joint="curve")
    d.line([(x + 130 * s, G - 70 * s), (x + 30 * s, G - 22 * s), (x - 70 * s, G - 14 * s)], fill=col, width=int(44 * s), joint="curve")
def gada(d, x0, y0, x1, y1, s, col):   # mace
    d.line((x0, y0, x1, y1), fill=col, width=int(16 * s)); d.ellipse((x1 - 44 * s, y1 - 44 * s, x1 + 44 * s, y1 + 44 * s), fill=col)
def bhima(d, x, G, s, S, k=1, up=False, mace=True):
    guest(d, x, G, s, S, k, up, True)
    if mace: gada(d, x - k * 52 * s, G - 140 * s, x - k * 78 * s, G - 330 * s, s, S)
def hb_wood(top=(226, 158, 82), bot=(112, 62, 34), G=1270, glow=(540, 820, 340)):   # plantain wood in golden light with a narrow path
    img = sky(top, bot, stars=0); img = add_glow(img, *glow, (110, 78, 30)); d = ImageDraw.Draw(img)
    for x, h in ((60, 620), (250, 540), (830, 540), (1010, 640)): plantain(d, x, G, h, (132, 78, 40))
    for x, h in ((-10, 900), (1090, 920)): plantain(d, x, G + 20, h, (62, 34, 22))
    d.rectangle((0, G, W, H), fill=(36, 20, 14)); d.polygon([(400, G), (680, G), (900, H), (180, H)], fill=(84, 50, 30)); return img
VS = (16, 9, 8)
def hb_tail_pull(img, j=0.0):   # Bhima bends and hauls at the tail with both hands (trembling per frame)
    d = ImageDraw.Draw(img); G = 1290
    fighter(d, {"head": (700 + j, 830), "neck": (715 + j, 900), "hip": (810, 1080), "limbs": [[(690 + j, 925), (640 + j, 1010), (600, 1090)], [(740 + j, 925), (690 + j, 1030), (640, 1100)],
        [(790, 1080), (700, 1170), (720, G)], [(830, 1080), (900, 1180), (900, G)]]}, 1.35, VS); d.ellipse((688 + j, 760, 730 + j, 800), fill=VS)
    return img
def hb_tail(d, G, s=1.0): curve(d, [(300, G - 60), (460, G - 20), (520, G - 260), (760, G - 150)], 46 * s, 34 * s, VS); curve(d, [(760, G - 150), (900, G - 90), (960, G - 30), (1060, G - 24)], 34 * s, 16 * s, VS)
def scene_hb_hook():
    img = hb_wood((206, 120, 62), (88, 44, 30)); d = ImageDraw.Draw(img); G = 1290
    vanar_lying(d, 330, G, 1.15, VS); curve(d, [(520, G - 40), (640, G + 10), (720, G - 130), (1000, G - 20)], 44, 18, VS); bhima(d, 800, G - 6, 1.9, VS, -1); return img
def lotus(d, x, y, s, c=(255, 206, 110), c2=(240, 150, 70)):
    for a in (-66, 66, -40, 40, -16, 16, 0):
        r = math.radians(a); t = (x + math.sin(r) * 110 * s, y - math.cos(r) * 110 * s); n = (math.cos(r) * 28 * s, math.sin(r) * 28 * s); m = ((x + t[0]) / 2, (y + t[1]) / 2)
        d.polygon([(x, y), (m[0] - n[0], m[1] - n[1]), t, (m[0] + n[0], m[1] + n[1])], fill=c if abs(a) in (66, 16) else c2, outline=(190, 90, 40))
def scene_hb_lotus():   # Bhima strides through the mountain forest; the celestial lotus shines above
    img = sky((96, 84, 128), (214, 136, 84), stars=40); d = ImageDraw.Draw(img); G = 1280; peaks(d, 1120, (112, 86, 112), seed=4)
    img = add_glow(img, 300, 640, 170, (150, 106, 50)); d = ImageDraw.Draw(img); lotus(d, 300, 690, 1.15)
    d.rectangle((0, G, W, H), fill=(26, 15, 16)); tree(d, 40, G + 10, 480, (30, 18, 20)); tree(d, 1020, G + 10, 980, (30, 18, 20))
    x = 660; s = 1.75; person(d, x, G, s, -1, 1.3, VS, arm_up=True); d.polygon([(x - 100, G - 480), (x + 100, G - 480), (x + 70, G - 228), (x - 70, G - 228)], fill=VS); d.ellipse((x - 23, G - 616, x + 23, G - 562), fill=VS)
    gada(d, x + 80, G - 300, x + 150, G - 590, 1.6, VS); return img
def scene_hb_block():   # the old monkey lies across the narrow path
    img = hb_wood(glow=(540, 1000, 300)); d = ImageDraw.Draw(img); G = 1290
    vanar_lying(d, 530, G, 1.7, VS, up=1); curve(d, [(810, G - 60), (960, G + 10), (900, G - 330), (1030, G - 380)], 58, 20, VS); return img
def scene_hb_leap():   # Hanuman's leap across the ocean, towards distant Lanka
    img = sky((240, 150, 76), (190, 84, 50), stars=0); img = add_glow(img, 640, 720, 330, (120, 84, 36)); d = ImageDraw.Draw(img); d.ellipse((510, 590, 770, 850), fill=(255, 218, 140))
    sea(d, 1080, (72, 44, 58), (150, 84, 66)); d.polygon([(800, 1084), (870, 1020), (940, 1040), (1010, 985), (W, 1010), (W, 1084)], fill=(70, 36, 42))
    for x in (900, 960, 1020): d.rectangle((x - 9, 970, x + 9, 1040), fill=(70, 36, 42)); d.polygon([(x - 14, 972), (x, 935), (x + 14, 972)], fill=(230, 160, 70))
    d.polygon([(0, 1000), (120, 1020), (210, 1110), (260, 1200), (0, 1200)], fill=(40, 20, 24))
    S = (20, 9, 10); d.line([(640, 700), (420, 790)], fill=S, width=100); d.ellipse((575, 640, 700, 765), fill=S); d.ellipse((370, 735, 480, 845), fill=S)
    for L in ([(640, 670), (760, 640), (880, 585)], [(650, 730), (730, 790), (700, 850)], [(425, 770), (300, 800), (180, 870)], [(430, 810), (340, 880), (230, 930)]): d.line(L, fill=S, width=46, joint="curve"); [d.ellipse((p[0] - 23, p[1] - 23, p[0] + 23, p[1] + 23), fill=S) for p in L]
    vanar_head(d, 715, 640, 50, S, 1); crown(d, 705, 600, 1.2); gada(d, 690, 850, 790, 900, 1.3, S)
    curve(d, [(400, 770), (260, 720), (300, 520), (140, 500)], 34, 14, S); return img
def scene_hb_talk():   # the monkey raises his head and asks; Bhima answers with pride
    img = hb_wood((214, 142, 84), (96, 54, 36), glow=(300, 950, 300)); d = ImageDraw.Draw(img); G = 1290
    d.polygon([(0, 1290), (0, 1180), (600, 1180), (640, 1290)], fill=(50, 28, 18))
    x, y = 300, 1190; d.ellipse((x - 130, y - 150, x + 130, y + 20), fill=VS); d.polygon([(x - 80, y - 60), (x + 100, y - 60), (x + 75, y - 290), (x - 55, y - 290)], fill=VS); d.ellipse((x - 62, y - 320, x + 82, y - 200), fill=VS)
    vanar_head(d, x + 25, y - 365, 66, VS, 1); d.line([(x + 50, y - 250), (x + 130, y - 150), (x + 220, y - 230)], fill=VS, width=38, joint="curve")
    curve(d, [(x - 100, y - 20), (x - 290, y + 30), (x - 240, y - 330), (x - 130, y - 420)], 36, 16, VS); bhima(d, 800, G, 1.95, VS, -1, up=True); return img
def scene_hb_tail():   # close: only the tail lies across the lit path
    img = hb_wood((232, 172, 98), (120, 70, 40), glow=(540, 1100, 330)); d = ImageDraw.Draw(img); G = 1290
    curve(d, [(-40, G - 130), (260, G + 70), (420, G - 330), (700, G - 110)], 110, 74, VS, 160); curve(d, [(700, G - 110), (860, G + 10), (1000, G - 60), (1020, G - 330)], 74, 20, VS, 120); return img
def scene_hb_pull():
    img = hb_wood((196, 104, 58), (84, 40, 28)); d = ImageDraw.Draw(img); G = 1290
    vanar_lying(d, 230, G, 1.0, VS); curve(d, [(390, G - 40), (480, G + 10), (530, G - 190), (620, G - 195)], 50, 42, VS); curve(d, [(620, G - 195), (720, G - 190), (800, G - 10), (1040, G - 20)], 42, 16, VS); return img
def scene_hb_reveal():   # Bhima kneels with folded hands; light rises around the old monkey
    img = hb_wood((120, 76, 70), (52, 28, 30)); img = add_glow(img, 330, 860, 330, (190, 130, 50)); d = ImageDraw.Draw(img); G = 1290; x = 330
    d.ellipse((x - 175, G - 110, x + 175, G + 10), fill=VS); d.polygon([(x - 75, G - 60), (x + 75, G - 60), (x + 105, G - 350), (x - 105, G - 350)], fill=VS); d.ellipse((x - 105, G - 390, x + 105, G - 270), fill=VS)
    vanar_head(d, x, G - 445, 72, VS, 1); d.line([(x + 85, G - 320), (x + 150, G - 220), (x + 200, G - 330)], fill=VS, width=42, joint="curve"); d.ellipse((x + 172, G - 385, x + 226, G - 315), fill=VS)
    d.line([(x - 85, G - 320), (x - 140, G - 190), (x - 90, G - 90)], fill=VS, width=42, joint="curve"); curve(d, [(x - 130, G - 40), (x - 330, G), (x - 300, G - 380), (x - 190, G - 520)], 38, 16, VS)
    kneeling(d, 800, G, 1.75, VS, bow=-0.35); d.line([(770, G - 250), (700, G - 220), (668, G - 300)], fill=VS, width=34, joint="curve"); return img
def scene_hb_giant():   # the vast form beside the mountains, Bhima tiny below
    img = sky((70, 60, 108), (232, 140, 76), stars=90); img = add_glow(img, 540, 760, 430, (150, 96, 36)); d = ImageDraw.Draw(img); G = 1290; S = (24, 12, 18)
    d.polygon([(0, 1130), (150, 1000), (290, 1080), (420, 1020), (640, 1090), (820, 990), (960, 1060), (W, 1010), (W, G), (0, G)], fill=(122, 66, 62))
    fighter(d, {"head": (540, 560), "neck": (540, 635), "hip": (540, 900), "limbs": [[(430, 660), (330, 780), (400, 900)], [(650, 660), (765, 730), (790, 580)], [(500, 890), (450, 1080), (430, G)], [(580, 890), (630, 1080), (650, G)]]}, 1.75, S)
    vanar_head(d, 540, 555, 72, S, 1); crown(d, 532, 500, 1.9); gada(d, 790, 720, 790, 510, 2.0, S); curve(d, [(500, 900), (200, 1060), (110, 760), (230, 560)], 48, 20, S)
    d.rectangle((0, G, W, H), fill=(18, 10, 12)); person(d, 880, G + 8, .42, -1, 0, (18, 10, 12), arm_up=True); return img
def scene_hb_flag():   # Arjuna's chariot, Hanuman on the banner
    img = sky((206, 98, 56), (92, 38, 34), stars=0); img = add_glow(img, 420, 680, 330, (140, 86, 34)); d = ImageDraw.Draw(img); G = 1290; S = (22, 10, 10)
    for x in range(-10, W, 46): d.line((x, G, x + 8, G - 120 - 30 * math.sin(x * 2.1)), fill=(112, 48, 38), width=6)
    d.rectangle((0, G, W, H), fill=S)
    for hx, c in ((845, (190, 150, 120)), (800, (236, 210, 176))): horse(d, hx, G, 1.05, 1, c)
    d.line((520, 1140, 760, 1130), fill=S, width=18); guest(d, 470, 1090, .95, S); archer(d, 330, 1060, .95, 1, S)
    d.line((150, 1080, 150, 410), fill=S, width=14); d.polygon([(150, 420), (520, 450), (470, 565), (520, 680), (150, 710)], fill=(238, 150, 50))
    x, y = 300, 675; d.ellipse((x - 62, y - 62, x + 62, y), fill=S); d.polygon([(x - 34, y - 30), (x + 34, y - 30), (x + 42, y - 135), (x - 42, y - 135)], fill=S); vanar_head(d, x, y - 165, 30, S, 1)
    d.line([(x + 36, y - 120), (x + 76, y - 90), (x + 82, y - 165)], fill=S, width=18, joint="curve"); curve(d, [(x - 40, y - 16), (x - 120, y - 10), (x - 110, y - 140), (x - 70, y - 190)], 15, 8, S)
    d.polygon([(80, 960), (120, 1010), (500, 1010), (560, 940), (540, 1150), (110, 1150)], fill=S); d.line((90, 985, 540, 985), fill=(214, 160, 70), width=8); stone_wheel(d, 310, 1170, 120, S, (190, 130, 60)); return img
HB_SCENES = {"അ": scene_hb_hook, "ആ": scene_hb_lotus, "ഇ": scene_hb_block, "ഈ": scene_hb_leap, "ഉ": scene_hb_talk, "ഊ": scene_hb_tail, "എ": scene_hb_pull,
             "ഏ": scene_hb_reveal, "ഐ": scene_hb_giant, "ഒ": scene_hb_flag}
SCENES = {"A": scene_A, "P": scene_P, "R": scene_P, "B": scene_B, "C": scene_C, "M": scene_M, "E": scene_E, "K": scene_K, "D": scene_D, "W": scene_W,
          "T": scene_T, "J": scene_J, "G": scene_G, "F": scene_F, "V": scene_V, "L": scene_L,
          "H": scene_H, "Y": scene_Y, "Q": scene_Q, "Z": scene_Z,
          "O": scene_O, "N": scene_N, "U": scene_U, "X": scene_X, "S": scene_S, "I": scene_I,
          "a": scene_almirah, "r": scene_rohit_room,
          "w": scene_warden, "g": scene_register, "m": scene_morning,   # lowercase keys: all capitals are taken
          "k": scene_k, "s": scene_s, "h": scene_hail, "n": scene_dna,   # Roopkund (Bharat reel 04)
          "t": scene_t, "l": scene_l, "c": scene_cabin, "e": scene_cabin_empty,   # highway lift (Series 3)
          "b": scene_bridge, "d": scene_dhaba, "x": scene_x, "i": scene_tiffin, "p": scene_window, "j": scene_edge, "u": scene_mirror,   # highway lift Part 2
          "y": scene_yagna, "f": scene_halt,   # Astika (Bharat reel 05)
          "v": scene_vav, "o": scene_silt, "z": scene_niche, "q": scene_note,   # Rani ki Vav (Bharat reel 06)
          "1": scene_ashva, "2": scene_ulupi, "3": scene_duel, "4": scene_mani, "5": scene_vasu,   # Ulupi (Bharat reel 07); letters are all taken, use digits
          "6": scene_lothal_mound, "7": scene_dockbasin, "8": scene_riverboats, "9": scene_beads, "0": scene_microfossil,   # Lothal (Bharat reel 08)
          "α": scene_kabadi, "β": scene_mirror_room, "γ": scene_dark_mirror, "δ": scene_glass_woman,   # old mirror (Dastak Series 4); digits taken, use Greek letters
          "ε": scene_bindi_morning, "ι": lambda: scene_kabadi(False), "ζ": scene_haveli, "η": scene_covered, "θ": scene_empty_glass,   # old mirror Part 2
          "ν": scene_shatter, "ξ": scene_amit_morning, "π": scene_shard,   # old mirror Part 3
          "κ": scene_vaja, "λ": scene_yamadvar, "μ": scene_yamaoffer,   # Nachiketa (Bharat reel 09)
          "Γ": scene_train, "Δ": scene_coach_end, "Θ": scene_empty_coach, "Λ": scene_amma, "Ξ": scene_old_ticket,
          "Σ": scene_vinod_ticket, "Π": scene_no_door,   # last coach of the night train (Dastak Series 5)
          "Φ": scene_seat13, "Ψ": scene_badge, "Ω": scene_watch, "Υ": scene_coat_up,   # last coach Part 2
          "Ա": scene_fog_window, "Բ": scene_amma_void, "Գ": scene_torn_ticket, "Դ": scene_door_back,
          "Ե": scene_train12, "Զ": scene_new_ticket,   # last coach Part 3 (Greek/Cyrillic taken, use Armenian)
          "τ": scene_golconda, "υ": scene_fatehgate, "φ": scene_balahissar, "ρ": scene_diamonds, "σ": scene_siege,   # Golconda (Bharat reel 10)
          "ψ": scene_twopaths, "χ": scene_chariot, "ω": scene_razor,   # Nachiketa part 2 (Bharat reel 11)
          "Ж": scene_gopuram, "Д": scene_goldvault, "Щ": scene_serpentdoor,   # Padmanabhaswamy Vault B (Bharat reel 12); Greek capitals clash with Dastak, use Cyrillic
          "Б": scene_kahoda, "Ю": scene_court, "Я": scene_lap, "Ч": scene_gate, "Ш": scene_face,   # Ashtavakra part 1 (Bharat reel 13)
          "Ы": scene_count, "Ё": scene_varuna_sea, "Ь": scene_samanga,   # Ashtavakra part 2 (Bharat reel 15)
          "Է": scene_trunk, "Ը": scene_trunk_open, "Թ": scene_photos, "Ժ": scene_bday_photo, "Ի": scene_nani_asleep,
          "Լ": scene_no_shadow, "Խ": scene_photo_point, "Ծ": scene_latch, "Կ": scene_nani_wakes, "Հ": scene_thread_snap,   # Nani's trunk Part 2
          "ა": scene_nani_float, "ბ": scene_real_nani, "გ": scene_empty_charpai, "დ": scene_nana_portrait,   # Nani's trunk Part 3 (Armenian keys taken by Kohinoor, use Georgian)
          "Ц": scene_bhangarh_board, "Й": scene_bhangarh_town, "Ъ": scene_bhangarh_bazaar, "Л": scene_bhangarh_sadhu, "Э": scene_bhangarh_princess,   # Bhangarh (Bharat reel 14)
          "Ձ": scene_kohinoor, "Ղ": scene_peacock_throne, "Ճ": scene_nadir, "Մ": scene_lahore, "Յ": scene_duleep,
          "Ն": scene_exhibition, "Շ": scene_recut, "Ո": scene_crown,   # Kohinoor (Bharat reel 16)
          "ე": scene_tower, "ვ": scene_control, "ზ": scene_feed_cup, "თ": scene_two_clocks, "ი": scene_cup_floor,
          "კ": scene_feed_empty, "ნ": scene_feed_figure, "ლ": scene_phone_call, "მ": scene_steel_door,   # camera number 6 (Dastak Series 7), Georgian keys
          "შ": scene_door_shadow, "ღ": scene_control_nocup, "ჩ": scene_feed_seated, "ც": scene_register, "ჯ": scene_handle,   # camera number 6 Part 2
          "ო": scene_sv_narada, "პ": scene_sv_vow, "ჟ": scene_sv_lap, "რ": scene_sv_yama, "ს": scene_sv_follow,
          "ტ": scene_sv_boons, "უ": scene_sv_caught, "ფ": scene_sv_free, "ქ": scene_sv_wake,   # Savitri (Bharat reel 17); Georgian keys
          "ღ": scene_lal_valley, "ყ": scene_lal_victory, "შ": scene_lal_envoy, "ჩ": scene_martand, "ც": scene_parihasapura,
          "ძ": scene_lal_messenger, "წ": scene_lal_three,   # Lalitaditya (Bharat reel 18); NOTE ღ შ ჩ ც clash with camera-6 Part 2, those now draw Lalitaditya
          "א": scene_grip, "ב": lambda: scene_steel_door(True, "02:24"), "ג": lambda: scene_steel_door(True, "02:29"), "ד": lambda: scene_steel_door(False, "02:31"),
          "ה": scene_feed_atdoor, "ו": scene_feed_wave, "ז": scene_register_morning,
          "ח": lambda: monitor_wall(dead6=True),   # camera number 6 Part 3 (Dastak reel 21); Hebrew keys, Georgian ones clash
          "ก": scene_vritra, "ข": scene_brahma, "ค": scene_dadhichi, "ง": scene_forge, "จ": scene_strike, "ฉ": scene_hide_sea,
          "あ": scene_stall, "い": scene_old_man, "う": scene_coin, "え": scene_ash_steps, "お": scene_galla,
          "か": scene_chacha, "き": scene_stall_1971, "く": scene_grip_hand, "け": scene_shutter, "こ": scene_hand_coin,
          "さ": scene_ash_words, "し": scene_flood_1971, "す": scene_galla30, "せ": scene_old_man_drink, "そ": scene_old_man_point,
          "た": scene_ghat_walk, "ち": scene_dadaji, "つ": scene_wood_coins, "て": scene_light_pyre, "と": scene_smoke, "に": scene_new_customer,   # Series 8 Part 3   # Series 8 Part 2   # cremation-ground tea stall (Dastak Series 8); hiragana keys   # Dadhichi (Bharat reel 19); Thai keys, Hebrew taken by Dastak reel 21
          "ช": scene_pillar, "ซ": scene_inscription, "ฌ": scene_vishnupada, "ญ": scene_cannon, "ฎ": scene_layer,   # Iron Pillar of Delhi (Bharat reel 20)
          "ฏ": scene_ruined_ashram, "ฐ": scene_agastya_shore, "ฑ": scene_vindhya, "ฒ": scene_drink, "ณ": scene_seabed, "ด": scene_digested,
          "ต": scene_konark, "ถ": scene_wheel, "ท": scene_black_pagoda, "ธ": scene_magnet, "น": scene_sand_1903, "บ": scene_sand_inside, "ป": scene_sand_now,
          "ผ": scene_gourd, "ฝ": scene_horse_gone, "พ": scene_digging, "ฟ": scene_kapila, "ภ": scene_ash,
          "ม": scene_amshuman, "ย": scene_tapas, "ร": scene_ganga_fall, "ล": scene_sea_fills,   # Sagara and Bhagiratha (Bharat reel 23)
          "ว": scene_nalanda, "ส": scene_xuanzang, "ห": scene_library, "ศ": scene_fire, "ษ": scene_ash_layer,
          "อ": scene_dharmasvamin, "ฮ": scene_rahula, "ฬ": scene_ruins_today,   # Nalanda (Bharat reel 24); Thai keys
          "அ": scene_js_bundles, "ஆ": scene_js_court, "இ": scene_js_mango, "ஈ": scene_js_share, "உ": scene_js_gate,
          "ஊ": scene_js_jara, "எ": scene_js_join, "ஏ": scene_js_return, "ஐ": scene_js_prison, "ஒ": scene_js_guests,   # Jarasandha (Bharat reel 25); Tamil keys
          "ஓ": scene_jd_seam, "ஔ": scene_jd_demand, "க": scene_jd_choice, "ங": scene_jd_son, "ச": scene_jd_wrestle, "ஞ": scene_jd_tired, "ட": scene_jd_lift, "ண": scene_jd_twig, "த": scene_jd_free, "ந": scene_jd_car,   # Jarasandha part 2 (Bharat reel 27)
          "అ": scene_zw_wall, "ఆ": scene_zw_valley, "ఇ": scene_zw_retort, "ఈ": scene_zw_vapour, "ఉ": scene_zw_furnace,
          "ఊ": scene_zw_block, "ఎ": scene_zw_patent, "ఏ": scene_zw_cold, "ఐ": scene_zw_today,   # Zawar zinc (Bharat reel 26); Telugu keys
          "ア": scene_haveli_night, "イ": scene_bed_night, "ウ": scene_haveli_dawn, "エ": scene_raghu, "オ": scene_ceiling,
          "カ": scene_pillow, "キ": scene_bed_sit,
          "ク": scene_wall_crack, "ケ": scene_hidden_stairs, "コ": scene_dust_prints, "サ": scene_stair_climb, "シ": scene_upper_room,
          "ス": scene_look_down,
          "セ": scene_stairs_gone, "ソ": scene_tally, "タ": scene_many_sahils, "チ": scene_mouth_shut, "ツ": scene_bed_after, "テ": scene_mother_door,
          "ト": scene_locked_house, "ナ": scene_at_door, "ニ": scene_slip, "ヌ": scene_door_opens, "ネ": scene_clean_plates, "ノ": scene_owner,
          "ハ": scene_keyhole_peek, "ヒ": scene_four_inside, "フ": scene_fifth_plate, "ヘ": scene_five_order, "ホ": scene_name_slip,
          "マ": scene_ny_ride, "ミ": scene_at_door5, "ム": scene_knock_back, "メ": scene_jackets, "モ": scene_jacket_dates, "ヤ": scene_boys_photo,
          "ユ": scene_midnight_shut, "ヨ": scene_phone_kishor, "ラ": scene_kishor_locks, "リ": scene_behind_him,
          "ル": scene_four_dead, "レ": scene_shoulder_hand, "ロ": scene_inside_knock, "ワ": scene_runs_out, "ヲ": scene_he_turned,
          "ン": scene_fifth_kurta, "ガ": scene_six_order, "ギ": scene_new_boy}   # fifth thali (Dastak Series 10)
# haveli third floor (Dastak Series 9); katakana keys   # Konark (Bharat reel 22)   # Agastya drinks the ocean (Bharat reel 21)   # Iron Pillar of Delhi (Bharat reel 20)
SCENES.update(CH_SCENES); SCENES.update(KC_SCENES)
SCENES.update(CH_SCENES)
SCENES.update(HB_SCENES)
S = {key: SCENES[key]() for key in dict.fromkeys(l["scene"] for l in LINES)}
STEEL_SHADOW = scene_steel_door(True) if "მ" in S else None
LOGO = Image.open(LOGO_PATH).convert("RGB")
INTRO_BG = Image.new("RGB", (W, H)); INTRO_BG.paste(LOGO.resize((W, W)), (0, (H - W) // 2 - 100))
END_BG = scene_D(); END_BG.paste(LOGO.resize((520, 520)), ((W - 520) // 2, 380))

# scene time ranges (consecutive lines with the same scene share one shot)
ranges, prev = [], None
for i, ln in enumerate(LINES):
    if ln["scene"] != prev:
        ranges.append((ln["scene"], INTRO if i == 0 else timings[i][0] - 0.25)); prev = ln["scene"]
def scene_at(tm):
    idx = max(j for j, r in enumerate(ranges) if tm >= r[1] or j == 0)
    end = ranges[idx + 1][1] if idx + 1 < len(ranges) else dur
    return ranges[idx][0], (tm - ranges[idx][1]) / max(0.1, end - ranges[idx][1]), tm - ranges[idx][1]

fog = np.random.rand(H // 16, W // 8)
fog = np.asarray(Image.fromarray((fog * 255).astype(np.uint8)).resize((W * 2, H), Image.BICUBIC).filter(ImageFilter.GaussianBlur(40)), np.float32) / 255
fog = np.clip((fog - 0.35) * 1.8, 0, 1)
yv, xv = np.mgrid[0:H, 0:W]
vig = (1 - 0.75 * np.clip(np.sqrt(((xv - W / 2) / (W * 0.75)) ** 2 + ((yv - H / 2) / (H * 0.7)) ** 2), 0, 1) ** 2)[..., None].astype(np.float32)
fogmask = np.linspace(0.15, 0.55, H)[:, None, None].astype(np.float32)
grains = [np.random.randn(H, W, 1).astype(np.float32) * 2.5 for _ in range(6)]
def glow_mask(cx, cy, r): return np.exp(-(((xv - cx) ** 2 + (yv - cy) ** 2) / (2 * r * r)))[..., None].astype(np.float32)
WARM = np.array([255, 170, 70], np.float32)

FREEZE_T = next((timings[i][0] + 0.8 for i, l in enumerate(LINES) if l.get("freeze")), 1e9)   # Neha stops combing (scene β)
HAND_T = next((timings[i][0] + 0.9 for i, l in enumerate(LINES) if l.get("hand")), 1e9)   # cold hand on Neha's shoulder (scene θ)
MANI_T = next((timings[i][0] for i, l in enumerate(LINES) if l.get("mani")), 1e9)   # line where the gem appears (scene u)
def draw_frame(tm, f):
    if tm < INTRO:
        fr = np.asarray(INTRO_BG, np.float32) * min(1, tm / 0.2, (INTRO - tm) / 0.25)
        return np.clip(fr + grains[f % 6], 0, 255).astype(np.uint8)
    key, prog, local = scene_at(tm)
    img = (END_BG if key == "D" else S[key]).copy()
    lamp, shake = None, 0
    if key == "P":
        y = H - 140 - 700 * prog; s = 1.15 - 0.85 * prog
        lx, ly = person(ImageDraw.Draw(img), 540 + 40 * math.sin(prog * 3), y, s, 1, math.sin(tm * 2 * math.pi / 1.24))
        lamp = (lx, ly, 260 * s)
    if key == "R":   # running towards the camera, no lantern
        y = H - 900 + 700 * prog; s = 0.35 + 0.95 * prog
        person(ImageDraw.Draw(img), 540 + 25 * math.sin(tm * 9), y, s, 1, 1.4 * math.sin(tm * 2 * math.pi / 0.62), arm_up=True)
    if key == "B":
        lx, ly = person(ImageDraw.Draw(img), 230, 1520, 1.25, 1, 0)
        if LANTERN_OFF is None or tm < LANTERN_OFF: lamp = (lx, ly, 300)
    if key == "W":   # Ramu with his lantern on the left; the bride glows faintly red on the right
        lx, ly = person(ImageDraw.Draw(img := img.copy()), 230, 1520, 1.25, 1, 0); lamp = (lx, ly, 300)
    if key == "E": lamp = (655, 1340, 330)
    if key == "ಅ":   # the fleet sails on, each ship rocking a little
        d = ImageDraw.Draw(img := img.copy())
        for q, (x, y, sc) in enumerate(CH_FLEET): chola_ship(d, x - 50 + 20 * local * sc, y + 9 * sc * math.sin(tm * 1.6 + q * 1.3), sc, (36 - q * 4, 18 - q * 2, 20 - q * 2), (206, 130, 74), (116, 60, 40))
    if key == "ಇ": img = ch_route(img, min(1, 0.05 + local / 4))
    if key == "ఈ":   # zinc vapour streams up out of the open pot and is lost
        m = Image.new("L", (W, H)); dm = ImageDraw.Draw(m)
        for q in range(14):
            u = (q / 14 + local * 0.28) % 1; x = 540 + math.sin(q * 2.1 + u * 5) * (40 + 170 * u); r = 34 + 80 * u
            dm.ellipse((x - r, 910 - 480 * u - r, x + r, 910 - 480 * u + r), fill=int(190 * (1 - u)))
        mm = np.asarray(m.filter(ImageFilter.GaussianBlur(20)), np.float32)[..., None] / 255
        img = Image.fromarray((np.asarray(img, np.float32) * (1 - mm) + np.array([190, 214, 240]) * mm).astype(np.uint8)); lamp = (540, 1180, 330, False)
    if key == "ఉ":   # vapour travels down the neck; in the cool chamber it drips as bright metal and fills the pots
        d = ImageDraw.Draw(img := img.copy()); later = any(l["scene"] == "ఉ" and l.get("drip") and tm >= timings[i][0] for i, l in enumerate(LINES))
        if later:
            t0 = next(timings[i][0] for i, l in enumerate(LINES) if l.get("drip")); lv = min(1, (tm - t0) / 5)
            for x in ZW_X:
                for q in range(4):
                    u = (q / 4 + tm * 0.55) % 1; d.ellipse((x - 9, 850 + 220 * u - 9, x + 9, 850 + 220 * u + 9), fill=(200, 222, 246))
                    y = 1075 + 125 * u ** 1.6; d.ellipse((x - 9, y - 15, x + 9, y + 11), fill=(236, 242, 250))
                yy = 1280 - 74 * lv; hw = 46 + 14 * lv; d.polygon([(x - hw, yy), (x + hw, yy), (x + 42, 1280), (x - 42, 1280)], fill=(208, 218, 230))
        lamp = (540, 740, 300, False)
    if key == "ఊ": lamp = (540, 1060, 300, False)
    if key == "ட": img = jd_whirl(img.copy(), local * 5.5)   # Bhima whirls Jarasandha overhead
    if key == "w": lamp = (600, 990, 300)
    if key == "T": lamp = (860, 1160, 300)
    if key == "J": lamp = (510, 1290, 160)
    if key == "G":   # Pramadvara walks along the path; the snake lifts its head near the end of the shot
        d = ImageDraw.Draw(img := img.copy()); px = 330 + 330 * min(1, prog * 1.25)
        woman(d, px, 1560, 0.95, (10, 6, 4), math.sin(tm * 5))
        sx = 720; rise = max(0, (prog - 0.7) / 0.3)
        d.line([(sx - 160 + i * 8, 1610 + 10 * math.sin(i / 2.2 + tm * 3)) for i in range(26)], fill=(8, 6, 3), width=16)
        d.line((sx + 40, 1610, sx + 52, 1610 - 70 * rise), fill=(8, 6, 3), width=16); d.ellipse((sx + 36, 1590 - 70 * rise, sx + 72, 1616 - 70 * rise), fill=(8, 6, 3))
    if key == "V":   # radiant figure of the devaduta
        a2 = min(1, prog * 3); m = Image.new("L", (W, H))
        person(ImageDraw.Draw(m), 700, 1250, 1.25, -1, 0, 255, arm_up=True)
        m = m.filter(ImageFilter.GaussianBlur(9)); halo = m.filter(ImageFilter.GaussianBlur(45))
        a = np.asarray(img, np.float32); mm = np.asarray(m, np.float32)[..., None] / 255 * a2; hm = np.asarray(halo, np.float32)[..., None] / 255 * a2
        a = a * (1 - mm * 0.8) + np.array([255, 232, 185]) * mm * 0.9 + np.array([255, 190, 90]) * hm * 0.6
        img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
        lamp = (700, 900, 420 * a2 + 1, False)
    if key == "L": lamp = (540, 1300, 200 + 500 * prog, False)
    if key == "X":   # the dundubha lies stretched on the path, lifting its head as Ruru stands over it
        snake(ImageDraw.Draw(img := img.copy()), 470, 1268, 380, (8, 4, 3), tm, min(1, prog * 2), w=20)
    if key in ("υ", "φ"):   # sound rings: spreading out from the clap at the gate, arriving at the summit
        d = ImageDraw.Draw(img := img.copy()); cx, cy = (540, 700) if key == "υ" else (540, 560)
        for k in range(3):
            r = ((local * 260 + k * 160) % 480) + 40; c = int(200 * (1 - r / 520))
            d.ellipse((cx - r, cy - r * 0.6, cx + r, cy + r * 0.6), outline=(c, int(c * 0.75), int(c * 0.4)), width=6)
    if key == "എ": img = hb_tail_pull(img, 7 * math.sin(tm * 19) * min(1, local / 1.5))   # Bhima strains at the tail
    if key == "4" and tm >= MANI_T: lamp = (510, 1185, 60 + 240 * min(1, (tm - MANI_T) / 4))   # the naga gem
    if key == "S": lamp = (460, 1190, 260)
    if key == "I":   # snake form fades on the ground, a rishi of light rises
        a2 = min(1, prog * 2.2)
        if a2 < 1: snake(ImageDraw.Draw(img := img.copy()), 560, 1275, 300, tuple(int(c * (1 - a2) + 10 * a2) for c in (40, 24, 14)), 0, 0)
        m = Image.new("L", (W, H)); sage(ImageDraw.Draw(m), 720, 1290, 1.3, 255)
        m = m.filter(ImageFilter.GaussianBlur(8)); halo = m.filter(ImageFilter.GaussianBlur(45))
        a = np.asarray(img, np.float32); mm = np.asarray(m, np.float32)[..., None] / 255 * a2; hm = np.asarray(halo, np.float32)[..., None] / 255 * a2
        a = a * (1 - mm * 0.8) + np.array([255, 232, 185]) * mm * 0.9 + np.array([255, 190, 90]) * hm * 0.6
        img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
        lamp = (720, 900, 400 * a2 + 1, False)
    if key == "h":   # falling hail (Roopkund legend)
        d = ImageDraw.Draw(img := img.copy()); rng = random.Random(int(tm * 30))
        for _ in range(140):
            hx, hy = rng.randint(0, W), rng.randint(0, 1300)
            d.line((hx, hy, hx - 8, hy + 34), fill=(205, 210, 225), width=3)
    if key == "x":   # racing: engine jitter, dashed centre line rushing towards the windscreen
        d = ImageDraw.Draw(img); shake = random.randint(-4, 4)
        for q in range(6):
            f0 = ((q + tm * 3.2) % 6 / 6) ** 1.8; y0 = 915 + 320 * f0
            if y0 < 1115: d.polygon([(540 - 3 - 12 * f0, y0), (540 + 3 + 12 * f0, y0), (540 + 6 + 14 * f0, y0 + 10 + 36 * f0), (540 - 6 - 14 * f0, y0 + 10 + 36 * f0)], fill=(205, 190, 130))
    if key == "p":   # the drenched man shows up after the knock, rain runs down the pane
        first = next(i for i, l in enumerate(LINES) if l["scene"] == "p")
        a2 = min(1, max(0, (tm - timings[first][1]) / 1.2))
        if a2 > 0: w2 = wet_man(a2); img.paste(w2, (0, 0), w2)
        d = ImageDraw.Draw(img)
        for q in range(26):
            rx = 160 + (q * 137) % 770; ry = 300 + (q * 211 + tm * (60 + q * 7 % 50)) % 980
            d.line((rx, ry, rx + 2, ry + 34), fill=(96, 112, 132), width=4)
    if key in ("α", "ι"): lamp = (540, 900, 220)
    if key == "β":   # Neha combs her hair; the reflection does the same one second late, and keeps going after she stops
        d = ImageDraw.Draw(img := img.copy())
        def comb(x, y, s, ph, col):
            hh = 320 * s; hx, hy = x + 46 * s, y - hh + (40 + 26 * math.sin(ph)) * s
            d.line((x + 26 * s, y - hh + 60 * s, x + 60 * s, y - hh + 120 * s, hx, hy), fill=col, width=int(15 * s) + 1)
            d.rectangle((hx - 6 * s, hy - 26 * s, hx + 6 * s, hy + 4 * s), fill=col)
        own = min(tm, FREEZE_T)
        woman(d, 600, 1100, 0.95, (30, 23, 19)); comb(600, 1100, 0.95, (tm - 1.0) * 4.2, (30, 23, 19))   # reflection, 1 s late
        woman(d, 330, 1360, 1.35, (2, 2, 2)); comb(330, 1360, 1.35, own * 4.2, (2, 2, 2))               # Neha, from behind
        lamp = (120, 330, 260)
    if key == "γ": lamp = (600, 760, 430, False)
    if key == "θ" and tm >= HAND_T:   # a pale hand comes to rest on Neha's shoulder from behind
        d = ImageDraw.Draw(img := img.copy()); a2 = min(1, (tm - HAND_T) / 0.6); c = tuple(int(2 + 183 * a2) for _ in range(3))
        hx, hy = 470, 1000
        d.rounded_rectangle((hx - 40, hy - 10, hx + 40, hy + 40), radius=16, fill=c)
        for k2 in range(4): d.rounded_rectangle((hx - 40 + k2 * 21, hy + 20, hx - 24 + k2 * 21, hy + 70 + (k2 % 3) * 8), radius=8, fill=c)
    if key == "Ω":   # the watch hands start at 1:13 and run backwards, faster and faster
        d = ImageDraw.Draw(img := img.copy()); back = local * 0.5 + local ** 2 * 0.35
        mn = (13 - back * 9) / 60 * 2 * math.pi; hr = (1 + (13 - back * 9) / 60) / 12 * 2 * math.pi
        d.line((540, 800, 540 + 150 * math.sin(mn), 800 - 150 * math.cos(mn)), fill=(20, 14, 10), width=8)
        d.line((540, 800, 540 + 95 * math.sin(hr), 800 - 95 * math.cos(hr)), fill=(20, 14, 10), width=12)
        d.ellipse((528, 788, 552, 812), fill=(20, 14, 10))
    if key == "Υ":   # the empty black coat lifts from the berth and sits up, nobody inside it
        d = ImageDraw.Draw(img := img.copy()); u = min(1, max(0, (prog - 0.15) / 0.5)); u = u * u * (3 - 2 * u)
        bx, by = 540, 990; hgt = 40 + 330 * u; wid = 300 - 90 * u
        d.polygon([(bx - wid, by), (bx + wid, by), (bx + wid * 0.75, by - hgt), (bx + 50, by - hgt - 20 * u), (bx - 50, by - hgt - 20 * u), (bx - wid * 0.75, by - hgt)], fill=(6, 6, 8))
        if u > 0.6:   # empty collar: no head, only the dark opening
            a3 = (u - 0.6) / 0.4; d.ellipse((bx - 55, by - hgt - 40 * a3, bx + 55, by - hgt + 18), fill=(int(40 * a3), int(30 * a3), int(20 * a3)))
            for k2 in range(3): d.ellipse((bx - 8, by - hgt + 60 + k2 * 80, bx + 8, by - hgt + 76 + k2 * 80), fill=(150, 120, 60))
    if key == "ヂ": box_letter(ImageDraw.Draw(img), 540, 1370, 2.1, min(1.0, max(0.0, (tm - SLIDE_T) / 1.2)), "मीरा")   # the letter pushes itself out
    if key == "ズ":   # the machine sews alone: wheel spins, needle goes up and down
        d = ImageDraw.Draw(img); a0 = local * 11; d.ellipse((742, 770, 858, 886), fill=(20, 18, 22), outline=(120, 112, 100), width=12)
        for q in range(3): d.line((800, 828, 800 + 50 * math.cos(a0 + q * 2.1), 828 + 50 * math.sin(a0 + q * 2.1)), fill=(120, 112, 100), width=9)
        d.line((362, 896, 362, 944 + 20 * math.sin(a0 * 2)), fill=(196, 200, 210), width=8)
    if key in "グゲゴザゼダヂ":   # falling snow
        d = ImageDraw.Draw(img); c = (150, 158, 176) if key in "グダヂ" else (236, 240, 248)
        for fx, fy, r, v in FLAKES: x = (fx + 26 * math.sin(tm * .9 + fy)) % W; y = (fy + tm * v) % H; d.ellipse((x - r, y - r, x + r, y + r), fill=c)
    if key == "ζ": lamp = (660, 720, 160, False)
    if key == "サ": lamp = (700, 600, 260)   # Sahil's lantern on the stairs (Dastak Series 9 Part 2)
    if key == "セ": lamp = (880, 1190, 330)   # lantern on the floor (Series 9 Part 3)
    if key in "ΞΣԶ": lamp = (540, 840, 300, False)
    if key in "ΨΩ": lamp = (560, 800, 280, False)
    if key == "π": lamp = (560, 860, 260, False)
    if key in ("δ", "η", "ν", "π"):
        for kt in KNOCK_TIMES:
            if 0 <= tm - kt < 0.12: shake = random.choice([-9, 9])
    if key == "い":   # steam rises from the untouched kulhad
        d = ImageDraw.Draw(img := img.copy())
        for q in range(3):
            pts = [(730 + q * 10 + 14 * math.sin(tm * 2 + j * 0.6 + q), 1050 - j * 18 - (tm * 40 + q * 30) % 40) for j in range(10)]
            d.line(pts, fill=(120, 118, 116), width=5)
    if key in "かく": lamp = (300, 1190, 260) if key == "か" else (540, 950, 220, False)
    if key == "こ":   # a pale hand slides in under the shutter along the floor, the 30th coin on its open palm
        first = next(i for i, l in enumerate(LINES) if l["scene"] == "こ"); a2 = min(1, max(0, (tm - timings[first][0]) / 1.8))
        d = ImageDraw.Draw(img := img.copy()); c = (190, 190, 184); hx = 540; tip = 1086 + 30 + 90 * a2
        d.polygon([(hx - 38, 1086), (hx + 38, 1086), (hx + 52, tip - 70), (hx - 52, tip - 70)], fill=c)   # wrist and forearm
        d.ellipse((hx - 95, tip - 120, hx + 95, tip + 20), fill=c)   # open palm
        for k2 in range(4): d.rounded_rectangle((hx - 92 + k2 * 48, tip - 10, hx - 60 + k2 * 48, tip + 50 - abs(k2 - 1.5) * 10), radius=14, fill=c)   # fingers towards us
        if a2 > 0.45: d.rounded_rectangle((hx - 34, tip - 96, hx + 34, tip - 28), radius=14, fill=(150, 150, 146), outline=(105, 105, 100), width=5)
    if key == "と": img = smoke_figures(img, prog)   # the two figures rise into the smoke and fade
    if key in "QZcexpΔΠԴԶけこせテナミムヂ":
        for kt in KNOCK_TIMES:
            if 0 <= tm - kt < 0.12: shake = random.choice([-9, 9])
    if key == "შ":
        for kt in KNOCK_TIMES:
            if 0 <= tm - kt < 0.12: shake = random.choice([-9, 9])
    if key == "א": img = draw_grip(img.copy(), 24 + 16 * math.sin(local * 7) + 6 * math.sin(local * 23))   # the handle fights against Suraj's hands
    if key == "ჯ": img = draw_handle(img.copy(), 2 + 46 * min(1.0, local / 3.0))   # the handle slowly turns down by itself
    if key in "ზკნჩ":   # CCTV picture: blinking REC dot and a bright interference bar rolling down
        d = ImageDraw.Draw(img)
        if int(tm * 1.6) % 2 == 0: d.ellipse((930, 470, 966, 506), fill=(230, 40, 34))
        by = 432 + int(local * 210) % 820; a = np.asarray(img.crop((60, by, 1020, by + 40)), np.float32)
        img.paste(Image.fromarray(np.clip(np.roll(a, random.randint(-14, 14), 1) * 1.25 + 14, 0, 255).astype(np.uint8)), (60, by))
    if key == "მ":   # after the first knock a dark head and shoulders stand behind the frosted pane
        if any(tm >= kt for kt in KNOCK_TIMES[:1]): img = STEEL_SHADOW.copy()
        for kt in KNOCK_TIMES:
            if 0 <= tm - kt < 0.12: shake = random.choice([-9, 9])
    if key == "K":
        for kt in KNOCK_TIMES:
            if 0 <= tm - kt < 0.12: shake = random.choice([-9, 9])
        img = img.copy(); d = ImageDraw.Draw(img)
        d.rectangle((260, 1500, 820, 1512), fill=(200, 150, 80))   # light under the door
        if any(tm >= kt for kt in KNOCK_TIMES[:1]):                # feet shadows appear after the first knock
            d.rectangle((430, 1500, 500, 1512), fill=(0, 0, 0)); d.rectangle((560, 1500, 630, 1512), fill=(0, 0, 0))
    z = 1.0 + 0.10 * prog
    cw, ch = int(W / z), int(H / z)
    ox = int((W - cw) * (0.5 + (0.08 * math.sin(tm * 0.3) if key not in "CPRKQZY" else 0))) + shake; oy = int((H - ch) / 2)
    ox = max(0, min(W - cw, ox))
    fr = np.asarray(img.crop((ox, oy, ox + cw, oy + ch)).resize((W, H), Image.BILINEAR), np.float32)
    if lamp:
        fl = 0.85 + 0.15 * math.sin(tm * 23) * math.sin(tm * 7.3)
        lx = (lamp[0] - ox) * z; ly = (lamp[1] - oy) * z
        fr = fr + glow_mask(lx, ly, lamp[2] * z) * fl * WARM * 0.55
        if len(lamp) < 4 or lamp[3]: fr = fr + glow_mask(lx, ly, 14 * z) * WARM * 1.2   # bright flame core
    if key == "K":
        fr = fr + glow_mask((540 - ox) * z, (1515 - oy) * z, 120 * z) * WARM * 0.35
    if key in "APBRM":
        sh = int(tm * 35) % W
        fl2 = fog[:, sh:sh + W][..., None] * fogmask
        fr = fr * (1 - fl2 * 0.6) + (110 if key == "M" else 70) * fl2
    if key == "B" and LANTERN_OFF and tm >= LANTERN_OFF: fr *= 0.72
    if key == "W":
        fr = fr + glow_mask((930 - ox) * z, (1200 - oy) * z, 230 * z) * np.array([120, 12, 18], np.float32) * (0.22 + 0.06 * math.sin(tm * 1.7))
    if key == "Z":
        fr = fr + glow_mask((666 - ox) * z, (1000 - oy) * z, 260 * z) * np.array([90, 130, 200], np.float32) * (0.5 + 0.08 * math.sin(tm * 9))
    if key == "θ": fr = fr + glow_mask((600 - ox) * z, (740 - oy) * z, 330 * z) * np.array([30, 44, 70], np.float32) * (0.45 + 0.08 * math.sin(tm * 1.3))
    if key == "δ": fr = fr + glow_mask((540 - ox) * z, (700 - oy) * z, 420 * z) * np.array([40, 60, 95], np.float32) * (0.45 + 0.08 * math.sin(tm * 1.3))
    if key == "Y": fr *= 0.92 + 0.08 * math.sin(tm * 31) * math.sin(tm * 5)
    if key in "ΘΛΠΦΥ": fr *= 0.9 + 0.1 * math.sin(tm * 29) * math.sin(tm * 4.3)   # S-13: yellow coach lights flicker
    if key == "H": fr = fr + glow_mask((635 - ox) * z, (688 - oy) * z, 60 * z) * np.array([60, 90, 120], np.float32) * 0.5
    if key == "C": fr *= 0.85 + 0.15 * math.sin(tm * 2.1)
    flick = 1.0 if (key == "M" or PAGE["intro"] == "bell" or random.random() > 0.04) else random.uniform(0.6, 0.85)
    fr = fr * vig * flick + grains[f % 6]
    if local < 0.3 and f > 0 and not (NO_INTRO and tm < 0.3): fr *= local / 0.3   # no fade-in on frame 1 without intro
    return np.clip(fr, 0, 255).astype(np.uint8)

# ================= SUBTITLES =================
def ts(s): return f"{int(s // 3600)}:{int(s % 3600 // 60):02d}:{s % 60:05.2f}"
BRAND_LINE = [] if (PAGE["intro"] == "bell" or NO_INTRO) else [   # the Bharat logo already carries the name
    f"Dialogue: 0,{ts(0.15)},{ts(INTRO - 0.05)},Brand,,0,0,0,,{{\\fad(150,200)}}{PAGE['brand']}"]
ass = [
    "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {W}", f"PlayResY: {H}", "", "[V4+ Styles]",
    "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
    "Style: Sub,Noto Sans Devanagari,64,&H0030D8FF,&H00FFFFFF,&H00000000,&H90000000,1,0,0,0,100,100,0,0,1,5,2,2,80,80,420,1",
    "Style: Chunk,Noto Sans Devanagari,86,&H0030D8FF,&H00FFFFFF,&H00000000,&H90000000,1,0,0,0,100,100,0,0,1,6,3,2,70,70,470,1",
    "Style: Hook,Noto Sans Devanagari,76,&H0030D8FF,&H00FFFFFF,&H00000000,&H90000000,1,0,0,0,100,100,0,0,1,6,2,8,60,60,220,1",
    "Style: End,Noto Sans Devanagari,84,&H0030D8FF,&H00FFFFFF,&H00000000,&H90000000,1,0,0,0,100,100,0,0,1,6,2,5,80,80,0,1",
    "Style: Brand,Noto Sans Devanagari,84,&H00FFFFFF,&H00FFFFFF,&H00000000,&H90000000,1,0,0,0,100,100,0,0,1,4,2,2,60,60,560,1",
    "Style: Mark,Noto Sans,34,&H70FFFFFF,&H70FFFFFF,&H90000000,&H00000000,1,0,0,0,100,100,1,0,1,2,0,9,40,40,60,1",
    "Style: Tag,Noto Sans Devanagari,56,&H0040C8FF,&H00FFFFFF,&H00142040,&H00142040,1,0,0,0,100,100,0,0,3,10,0,7,48,40,58,1",
    "Style: Handle,Noto Sans,64,&H0030D8FF,&H00FFFFFF,&H00000000,&H90000000,1,0,0,0,100,100,1,0,1,5,2,2,60,60,330,1",
    "", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    f"Dialogue: 0,{ts(INTRO)},{ts(dur)},Mark,,0,0,0,,{HANDLE}",
    f"Dialogue: 0,{ts(timings[-1][0])},{ts(dur)},Handle,,0,0,0,,{{\\fad(200,0)}}👉 {HANDLE}",
    f"Dialogue: 0,{ts(INTRO)},{ts(timings[min(1, len(LINES) - 1)][1])},Hook,,0,0,0,,{{\\fad({0 if NO_INTRO else 200},200)}}{STORY['hook']}",
]
if STORY.get("tag"): ass.append(f"Dialogue: 0,{ts(INTRO)},{ts(dur)},Tag,,0,0,0,,{STORY['tag']}")
SUB_MODE = os.environ.get("SUB_MODE", "chunk")   # "chunk" = 2-3 words at a time, "line" = full sentence
def word_times(i, ln):
    a, b = timings[i]
    sw, vw = ln["text"].split(), (ln.get("tts") or ln["text"]).split()
    weights = [max(1, len(phonemes(w))) for w in vw] if len(vw) == len(sw) else [len(w) for w in sw]
    tot = sum(weights); span = (b - a) * 0.97; out, x = [], a
    for w, wt in zip(sw, weights):
        d = span * wt / tot; out.append((w, x, d)); x += d
    return out
for i, ln in enumerate(LINES):
    a, b = timings[i]
    wt = word_times(i, ln)
    if ln["scene"] == "D" or SUB_MODE == "line":
        parts = "".join(f"{{\\k{max(1, round(d * 100))}}}{w} " for w, _, d in wt)
        ass.append(f"Dialogue: 0,{ts(a)},{ts(b + 0.3)},{'End' if ln['scene'] == 'D' else 'Sub'},,0,0,0,,{{\\fad(100,100)}}{parts.strip()}")
        continue
    chunks, cur = [], []
    for item in wt:
        cur.append(item)
        if len(cur) == 3 or re.search(r"[,।?!]|\.\.\.$", item[0]) or (len(cur) == 2 and len(item[0]) > 6):
            chunks.append(cur); cur = []
    if cur: chunks.append(cur)
    if len(chunks) > 1 and len(chunks[-1]) == 1 and len(chunks[-2]) <= 3 and not re.search(r"[,।?!]|\.\.\.$", chunks[-2][-1][0]):
        chunks[-2] += chunks.pop()   # never leave the last word (e.g. "नहीं।") alone on screen (Shubham, 17 Dec)
    for c, ch in enumerate(chunks):
        st0 = ch[0][1]; en0 = chunks[c + 1][0][1] if c + 1 < len(chunks) else min(b + 0.3, timings[i + 1][0] if i + 1 < len(LINES) else dur)   # never overlap the next line
        parts = "".join(f"{{\\k{max(1, round(d * 100))}}}{w} " for w, _, d in ch)
        ass.append(f"Dialogue: 0,{ts(st0)},{ts(en0)},Chunk,,0,0,0,,{{\\fscx112\\fscy112\\t(0,120,\\fscx100\\fscy100)}}{parts.strip()}")
ass += BRAND_LINE
SUBS = os.path.join(OUT_DIR, f".subs_{STORY['id']}.ass"); open(SUBS, "w", encoding="utf-8").write("\n".join(ass))

# ================= RENDER =================
out = os.path.join(OUT_DIR, f"reel_{STORY['id']}.mp4")
ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
    "-i", "-", "-i", AUDIO, "-vf", f"ass={SUBS}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
    "-maxrate", "4M", "-bufsize", "8M", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-shortest",
    "-movflags", "+faststart", out], stdin=subprocess.PIPE)
JOBS = int(os.environ.get("RENDER_JOBS", "1"))   # RENDER_JOBS=3 draws frames in parallel (faster on a multi-core machine)
def frame_bytes(f): return draw_frame(f / FPS, f).tobytes()
if JOBS > 1:
    import multiprocessing as mp
    total = int(dur * FPS)
    with mp.get_context("fork").Pool(JOBS) as pool:
        for f0 in range(0, total, 48):   # small batches keep memory low and frames in order
            for fb in pool.map(frame_bytes, range(f0, min(total, f0 + 48)), chunksize=4): ff.stdin.write(fb)
else:
    for f in range(int(dur * FPS)): ff.stdin.write(frame_bytes(f))
ff.stdin.close(); ff.wait()
os.remove(AUDIO); os.remove(SUBS)
print("done", out, round(dur, 1), "sec")
