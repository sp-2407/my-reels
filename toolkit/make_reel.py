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
OUT_DIR = os.environ.get("OUT_DIR", os.path.join(ROOT, "reels"))
LOGO_PATH = os.path.join(ROOT, "brand", "dastak_e_darr_profile.png")
HANDLE = "@dastak_e_darr"

story_path = sys.argv[1]
VOICE = sys.argv[2] if len(sys.argv) > 2 else "hm_omega"   # final narrator: male 1
SPEED = float(sys.argv[3]) if len(sys.argv) > 3 else 1.08   # ~175 words/min
STORY = json.load(open(story_path, encoding="utf-8"))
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
def phonemes(text):
    ph = _nfd(k.tokenizer.phonemize(text, "hi"))
    for bad, good in PHONEME_FIXES.items(): ph = ph.replace(bad, good)
    return NASAL_N.sub("\\1ː", ph)

# ================= VOICE =================
def trim(a, thr=0.01):
    idx = np.where(np.abs(a) > thr)[0]
    return a[max(0, idx[0] - 240): idx[-1] + 2400] if len(idx) else a

INTRO = 1.6
lead = INTRO + 0.2
chunks, timings, t = [np.zeros(int(lead * SR))], [], lead
for ln in LINES:
    s, sr = k.create(phonemes(ln.get("tts") or ln["text"]), voice=VOICE, speed=SPEED * ln.get("pace", 1.0), lang="hi", is_phonemes=True)
    s = trim(s)
    timings.append((t, t + len(s) / SR))
    g = ln.get("gap", 0.38)
    chunks += [s, np.zeros(int(g * SR))]
    t += len(s) / SR + g
voice = np.concatenate(chunks)
dur = len(voice) / SR + 1.0
n = int(dur * SR)
voice = np.pad(voice, (0, n - len(voice)))
rv = voice.copy()
for d_ms, gain in [(37, 0.22), (61, 0.15), (97, 0.10), (149, 0.06)]:
    d = int(d_ms / 1000 * SR); rv[d:] += voice[:-d] * gain
voice = rv

# ================= SOUND DESIGN =================
tt = np.arange(n) / SR
def at(sec): return int(sec * SR)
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
def step_snd():
    L = at(0.12); e = np.exp(-np.linspace(0, 9, L))
    return (np.convolve(np.random.randn(L), np.ones(30) / 30, "same") * 3.5 + 0.4 * np.sin(2 * np.pi * 70 * np.arange(L) / SR)) * e * 0.35
def beat_snd():
    L = at(0.18); e = np.exp(-np.linspace(0, 7, L))
    return np.sin(2 * np.pi * 48 * np.arange(L) / SR) * e * 0.55
def sting_snd(level=1.0):
    L = at(2.8); e = np.exp(-np.linspace(0, 4.5, L))
    return (0.4 * np.sin(2 * np.pi * 38 * np.arange(L) / SR) + 0.18 * np.random.randn(L)) * e * level
def whoosh_snd():
    L = at(0.9); env = np.sin(np.linspace(0, np.pi, L)) ** 2
    return np.convolve(np.random.randn(L), np.ones(60) / 60, "same") * 4 * env * 0.45
def wail_snd(length):
    L = at(length); ph = np.arange(L) / SR
    f = 520 + 90 * np.sin(2 * np.pi * 0.35 * ph) + 12 * np.sin(2 * np.pi * 5.5 * ph)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.linspace(0, np.pi, L)) * 0.05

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
        elif fx == "sting": add(sting_snd(), a)
        elif fx == "sting_soft": add(sting_snd(0.5), b - 0.3)
        elif isinstance(fx, dict) and "file" in fx:
            # {"file": name, "offset": sec from line start (or "end"), "dur": sec or "line", "src": sec into file, "gain": dB}
            base = b if fx.get("anchor") == "end" else a
            length = (b - a + ln.get("gap", 0.45)) if fx.get("dur", "line") == "line" else fx["dur"]
            add(file_clip(fx["file"], fx.get("src", 0), length, fx.get("gain", -12)), base + fx.get("offset", 0))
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
def scene_D(): return Image.fromarray(np.full((H, W, 3), (6, 4, 4), np.uint8))

SCENES = {"A": scene_A, "P": scene_P, "R": scene_P, "B": scene_B, "C": scene_C, "M": scene_M, "E": scene_E, "K": scene_K, "D": scene_D}
S = {key: SCENES[key]() for key in dict.fromkeys(l["scene"] for l in LINES)}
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
    if key == "E": lamp = (655, 1340, 330)
    if key == "K":
        for kt in KNOCK_TIMES:
            if 0 <= tm - kt < 0.12: shake = random.choice([-9, 9])
        img = img.copy(); d = ImageDraw.Draw(img)
        d.rectangle((260, 1500, 820, 1512), fill=(200, 150, 80))   # light under the door
        if any(tm >= kt for kt in KNOCK_TIMES[:1]):                # feet shadows appear after the first knock
            d.rectangle((430, 1500, 500, 1512), fill=(0, 0, 0)); d.rectangle((560, 1500, 630, 1512), fill=(0, 0, 0))
    z = 1.0 + 0.10 * prog
    cw, ch = int(W / z), int(H / z)
    ox = int((W - cw) * (0.5 + (0.08 * math.sin(tm * 0.3) if key not in "CPRK" else 0))) + shake; oy = int((H - ch) / 2)
    ox = max(0, min(W - cw, ox))
    fr = np.asarray(img.crop((ox, oy, ox + cw, oy + ch)).resize((W, H), Image.BILINEAR), np.float32)
    if lamp:
        fl = 0.85 + 0.15 * math.sin(tm * 23) * math.sin(tm * 7.3)
        lx = (lamp[0] - ox) * z; ly = (lamp[1] - oy) * z
        fr = fr + glow_mask(lx, ly, lamp[2] * z) * fl * WARM * 0.55 + glow_mask(lx, ly, 14 * z) * WARM * 1.2
    if key == "K":
        fr = fr + glow_mask((540 - ox) * z, (1515 - oy) * z, 120 * z) * WARM * 0.35
    if key in "APBRM":
        sh = int(tm * 35) % W
        fl2 = fog[:, sh:sh + W][..., None] * fogmask
        fr = fr * (1 - fl2 * 0.6) + (110 if key == "M" else 70) * fl2
    if key == "B" and LANTERN_OFF and tm >= LANTERN_OFF: fr *= 0.72
    if key == "C": fr *= 0.85 + 0.15 * math.sin(tm * 2.1)
    flick = 1.0 if (key == "M" or random.random() > 0.04) else random.uniform(0.6, 0.85)
    fr = fr * vig * flick + grains[f % 6]
    if local < 0.3 and f > 0: fr *= local / 0.3
    return np.clip(fr, 0, 255).astype(np.uint8)

# ================= SUBTITLES =================
def ts(s): return f"{int(s // 3600)}:{int(s % 3600 // 60):02d}:{s % 60:05.2f}"
ass = [
    "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {W}", f"PlayResY: {H}", "", "[V4+ Styles]",
    "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
    "Style: Sub,Noto Sans Devanagari,64,&H0030D8FF,&H00FFFFFF,&H00000000,&H90000000,1,0,0,0,100,100,0,0,1,5,2,2,80,80,420,1",
    "Style: Chunk,Noto Sans Devanagari,86,&H0030D8FF,&H00FFFFFF,&H00000000,&H90000000,1,0,0,0,100,100,0,0,1,6,3,2,70,70,470,1",
    "Style: Hook,Noto Sans Devanagari,76,&H0030D8FF,&H00FFFFFF,&H00000000,&H90000000,1,0,0,0,100,100,0,0,1,6,2,8,60,60,220,1",
    "Style: End,Noto Sans Devanagari,84,&H0030D8FF,&H00FFFFFF,&H00000000,&H90000000,1,0,0,0,100,100,0,0,1,6,2,5,80,80,0,1",
    "Style: Brand,Noto Sans Devanagari,84,&H00FFFFFF,&H00FFFFFF,&H00000000,&H90000000,1,0,0,0,100,100,0,0,1,4,2,2,60,60,560,1",
    "Style: Mark,Noto Sans,34,&H70FFFFFF,&H70FFFFFF,&H90000000,&H00000000,1,0,0,0,100,100,1,0,1,2,0,9,40,40,60,1",
    "Style: Handle,Noto Sans,64,&H0030D8FF,&H00FFFFFF,&H00000000,&H90000000,1,0,0,0,100,100,1,0,1,5,2,2,60,60,330,1",
    "", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    f"Dialogue: 0,{ts(0.15)},{ts(INTRO - 0.05)},Brand,,0,0,0,,{{\\fad(150,200)}}दस्तक-ए-डर",
    f"Dialogue: 0,{ts(INTRO)},{ts(dur)},Mark,,0,0,0,,{HANDLE}",
    f"Dialogue: 0,{ts(timings[-1][0])},{ts(dur)},Handle,,0,0,0,,{{\\fad(200,0)}}👉 {HANDLE}",
    f"Dialogue: 0,{ts(INTRO)},{ts(timings[min(1, len(LINES) - 1)][1])},Hook,,0,0,0,,{{\\fad(200,200)}}{STORY['hook']}",
]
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
    for c, ch in enumerate(chunks):
        st0 = ch[0][1]; en0 = chunks[c + 1][0][1] if c + 1 < len(chunks) else b + 0.3
        parts = "".join(f"{{\\k{max(1, round(d * 100))}}}{w} " for w, _, d in ch)
        ass.append(f"Dialogue: 0,{ts(st0)},{ts(en0)},Chunk,,0,0,0,,{{\\fscx112\\fscy112\\t(0,120,\\fscx100\\fscy100)}}{parts.strip()}")
SUBS = os.path.join(OUT_DIR, f".subs_{STORY['id']}.ass"); open(SUBS, "w", encoding="utf-8").write("\n".join(ass))

# ================= RENDER =================
out = os.path.join(OUT_DIR, f"reel_{STORY['id']}.mp4")
ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
    "-i", "-", "-i", AUDIO, "-vf", f"ass={SUBS}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
    "-maxrate", "4M", "-bufsize", "8M", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-shortest",
    "-movflags", "+faststart", out], stdin=subprocess.PIPE)
for f in range(int(dur * FPS)): ff.stdin.write(draw_frame(f / FPS, f).tobytes())
ff.stdin.close(); ff.wait()
os.remove(AUDIO); os.remove(SUBS)
print("done", out, round(dur, 1), "sec")
