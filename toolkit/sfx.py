"""Horror sound library for Dastak-e-Darr reels. Every function returns a mono float array at SR."""
import numpy as np
from scipy.signal import butter, sosfilt

SR = 24000
rng = np.random.default_rng(5)

def _t(sec): return np.arange(int(sec * SR)) / SR
def _bp(x, lo, hi): return sosfilt(butter(4, [lo, hi], "bandpass", fs=SR, output="sos"), x)
def _lp(x, hi): return sosfilt(butter(4, hi, "lowpass", fs=SR, output="sos"), x)
def _hp(x, lo): return sosfilt(butter(4, lo, "highpass", fs=SR, output="sos"), x)
def _norm(x, peak=0.6): return x / (np.abs(x).max() + 1e-9) * peak
def reverb(x, wet=0.35):
    out = np.pad(x, (0, int(0.8 * SR)))
    for d_ms, g in [(43, .5), (71, .4), (113, .32), (167, .25), (241, .18), (337, .12), (461, .08)]:
        d = int(d_ms / 1000 * SR); out[d:d + len(x)] += x * g * wet
    return out
def place(buf, sig, start):
    s = int(start * SR); e = min(len(buf), s + len(sig))
    if 0 <= s < len(buf): buf[s:e] += sig[: e - s]
    return buf

# ---------- sounds already used in the reels ----------
def ambience(sec=5):
    t = _t(sec)
    drone = 0.045 * np.sin(2 * np.pi * 55 * t) + 0.025 * np.sin(2 * np.pi * 82.4 * t + 0.5 * np.sin(0.3 * t))
    wind = np.convolve(rng.standard_normal(len(t)), np.ones(400) / 400, "same")
    return drone + wind / np.abs(wind).max() * 0.10 * (0.6 + 0.4 * np.sin(2 * np.pi * 0.11 * t))
def knock():
    L = int(0.16 * SR); e = np.exp(-np.linspace(0, 10, L)); ph = np.arange(L) / SR
    return (0.9 * np.sin(2 * np.pi * 105 * ph) + 0.5 * np.sin(2 * np.pi * 230 * ph)
            + np.convolve(rng.standard_normal(L), np.ones(8) / 8, "same") * 1.2) * e * 0.55
def knocks(n=3, gap=0.35):
    buf = np.zeros(int((n * gap + 0.4) * SR))
    for i in range(n): place(buf, knock() * 1.3, i * gap)
    return buf
def step():
    L = int(0.12 * SR); e = np.exp(-np.linspace(0, 9, L))
    return (np.convolve(rng.standard_normal(L), np.ones(30) / 30, "same") * 3.5 + 0.4 * np.sin(2 * np.pi * 70 * np.arange(L) / SR)) * e * 0.35
def footsteps(sec=4, gap=0.62):
    buf = np.zeros(int(sec * SR)); x = 0.1
    while x < sec - 0.2: place(buf, step(), x); x += gap
    return buf
def heartbeat(sec=4):
    def beat():
        L = int(0.18 * SR); return np.sin(2 * np.pi * 48 * np.arange(L) / SR) * np.exp(-np.linspace(0, 7, L)) * 0.55
    buf = np.zeros(int(sec * SR)); x = 0.1
    while x < sec - 0.5: place(buf, beat(), x); place(buf, beat() * 0.7, x + 0.22); x += 0.85
    return buf
def wail(sec=3.5):
    t = _t(sec); f = 520 + 90 * np.sin(2 * np.pi * 0.35 * t) + 12 * np.sin(2 * np.pi * 5.5 * t)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.linspace(0, np.pi, len(t))) * 0.05
def whoosh():
    L = int(0.9 * SR); env = np.sin(np.linspace(0, np.pi, L)) ** 2
    return np.convolve(rng.standard_normal(L), np.ones(60) / 60, "same") * 4 * env * 0.45
def sting(level=1.0):
    L = int(2.8 * SR); e = np.exp(-np.linspace(0, 4.5, L))
    return (0.4 * np.sin(2 * np.pi * 38 * np.arange(L) / SR) + 0.18 * rng.standard_normal(L)) * e * level

# ---------- new sounds ----------
def crickets(sec=5):
    buf = np.zeros(int(sec * SR))
    for f0, period, vol in [(4300, 0.55, 0.05), (4700, 0.8, 0.035), (3900, 1.1, 0.03)]:
        x = rng.uniform(0, period)
        while x < sec - 0.2:
            for p in range(3):
                L = int(0.018 * SR); tt = np.arange(L) / SR
                place(buf, np.sin(2 * np.pi * f0 * tt) * np.hanning(L) * vol, x + p * 0.028)
            x += period * rng.uniform(0.85, 1.15)
    return buf
def owl():
    buf = np.zeros(int(3.2 * SR))
    for start, ln in [(0.1, 0.55), (1.0, 0.25), (1.35, 0.7)]:
        t = _t(ln); f = 400 - 40 * t / ln
        tone = np.sin(2 * np.pi * np.cumsum(f) / SR) + 0.25 * np.sin(4 * np.pi * np.cumsum(f) / SR)
        breath = _bp(rng.standard_normal(len(t)), 300, 900) * 0.3
        env = np.minimum(1, t / 0.08) * np.minimum(1, (ln - t) / 0.15)
        place(buf, (tone + breath) * env * 0.18, start)
    return reverb(buf, 0.5)
def payal(sec=4, gap=0.55):
    """Anklet bells (ghungroo) of someone walking: a classic Indian horror cue."""
    buf = np.zeros(int(sec * SR)); x = 0.1
    while x < sec - 0.4:
        for _ in range(rng.integers(4, 8)):
            L = int(0.35 * SR); tt = np.arange(L) / SR; d = x + rng.uniform(0, 0.06)
            f = rng.uniform(3000, 5200)
            bell = sum(np.sin(2 * np.pi * f * m * tt + rng.uniform(0, 6)) / (i + 1) for i, m in enumerate((1, 1.51, 2.27)))
            place(buf, bell * np.exp(-tt * rng.uniform(12, 20)) * 0.03, d)
        x += gap * rng.uniform(0.9, 1.1)
    return reverb(buf, 0.45)
def creak(sec=2.2):
    t = _t(sec); rate = 25 + 55 * (np.sin(np.pi * t / sec) ** 2) + 8 * rng.standard_normal(len(t)).cumsum() / SR
    phase = np.cumsum(rate) / SR; imp = np.zeros(len(t)); imp[np.where(np.diff(np.floor(phase)) > 0)[0]] = 1
    res = sum(_bp(imp, f * 0.9, f * 1.1) * g for f, g in [(420, 1), (930, 0.7), (1650, 0.4)])
    return _norm(res * np.sin(np.pi * t / sec) ** 0.5, 0.35)
def drip(sec=4):
    buf = np.zeros(int(sec * SR)); x = 0.2
    while x < sec - 0.5:
        L = int(0.06 * SR); tt = np.arange(L) / SR; f = 700 + 900 * tt / tt[-1]
        place(buf, np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-tt * 70) * 0.25, x); x += rng.uniform(0.7, 1.4)
    return reverb(buf, 0.6)
def thunder(sec=5):
    t = _t(sec); n = rng.standard_normal(len(t))
    crack = _hp(n, 1500) * np.exp(-t * 18) * 0.5
    rumble = _lp(n, 180) * (np.minimum(1, t / 0.3) * np.exp(-t * 0.7)) * 6
    return _norm(crack + rumble, 0.55)
def temple_bell(sec=5):
    t = _t(sec); f = 420
    tone = sum(g * np.sin(2 * np.pi * f * m * t) * np.exp(-t * dcy) for m, g, dcy in [(1, 1, .7), (2.0, .5, 1.1), (2.76, .4, 1.6), (5.4, .2, 2.5)])
    return reverb(tone * 0.12, 0.5)
def whisper(sec=3.5):
    t = _t(sec); n = _bp(rng.standard_normal(len(t)), 2000, 6000)
    env = np.zeros(len(t)); x = 0.15
    while x < sec - 0.3:
        L = int(rng.uniform(0.12, 0.3) * SR); s = int(x * SR); env[s:s + L] += np.hanning(L)[: len(env[s:s + L])]
        x += rng.uniform(0.15, 0.35)
    return reverb(_norm(n * env, 0.12), 0.6)
def bass_drone(sec=5):
    t = _t(sec)
    return (0.10 * np.sin(2 * np.pi * 36 * t) + 0.06 * np.sin(2 * np.pi * 36.7 * t) + 0.03 * np.sin(2 * np.pi * 72.3 * t)) * np.minimum(1, t / 1.0) * np.minimum(1, (sec - t) / 1.0)
