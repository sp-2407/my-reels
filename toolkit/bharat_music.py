"""Synthesized background music for Rahasya Bharat Ke (no samples, no copyright).
Each function returns a mono float array of `total` samples, peak-normalized to 1.0.
Scale: raga Bhairav-like (Sa re Ga ma Pa dha Ni) on Sa = C#, calm and slightly mysterious."""
import numpy as np
from scipy.signal import fftconvolve

SA = 277.2                                    # C#4 for melody instruments
RATIO = {"S": 1, "r": 16 / 15, "G": 5 / 4, "m": 4 / 3, "P": 3 / 2, "d": 8 / 5, "N": 15 / 8,
         "S'": 2, "r'": 32 / 15, ".N": 15 / 16, ".d": 4 / 5, ".P": 3 / 4}


def reverb(x, sr, sec=2.2, wet=0.35, seed=7):
    rng = np.random.default_rng(seed)
    n = int(sec * sr)
    ir = rng.standard_normal(n) * np.exp(-np.linspace(0, 7, n))
    ir[0] = 0
    w = fftconvolve(x, ir)[: len(x)]
    w /= np.abs(w).max() + 1e-9
    return (1 - wet) * x / (np.abs(x).max() + 1e-9) + wet * w


def _norm(x):
    return x / (np.abs(x).max() + 1e-9)


# phrases: (note, beats); "-" = rest. One beat = 0.6 s. Slow, alaap-like.
PHRASES = [
    [("S", 3), ("r", 1), ("G", 2), ("m", 1), ("G", 3), ("-", 2)],
    [("G", 1), ("m", 1), ("P", 4), ("d", 1), ("P", 3), ("-", 2)],
    [("P", 1), ("d", 1), ("N", 1), ("S'", 4), ("N", 1), ("d", 2), ("P", 3), ("-", 2)],
    [("m", 1), ("G", 1), ("r", 2), ("S", 4), ("-", 3)],
    [(".N", 1), ("S", 1), ("r", 1), ("G", 3), ("m", 1), ("P", 2), ("m", 1), ("G", 3), ("-", 2)],
    [("d", 2), ("P", 1), ("m", 1), ("G", 2), ("r", 1), ("S", 4), ("-", 3)],
]


def _melody(total, sr, beat, seed):
    """Note list (freq or None, start, dur) covering `total` samples."""
    rng = np.random.default_rng(seed)
    t, out, order = 1.0, [], [0, 1, 2, 3, 4, 5]
    i = 0
    while t * sr < total:
        ph = PHRASES[order[i % 6]] if i < 6 else PHRASES[rng.integers(0, 6)]
        for note, b in ph:
            d = b * beat
            out.append((None if note == "-" else SA * RATIO[note], t, d))
            t += d
        i += 1
    return out


def flute(total, sr, seed=3):
    """Bansuri: breathy sine with slow vibrato and meend (glides) between notes."""
    notes = _melody(total, sr, 0.6, seed)
    f = np.zeros(total); amp = np.zeros(total)
    prev = SA
    for fr, st, du in notes:
        a, b = int(st * sr), min(total, int((st + du) * sr))
        if b <= a: continue
        if fr is None:
            f[a:b] = prev; continue
        n = b - a; g = min(int(0.12 * sr), n)
        seg = np.full(n, fr); seg[:g] = np.linspace(prev, fr, g)        # meend into the note
        f[a:b] = seg
        env = np.ones(n); att = min(int(0.15 * sr), n); rel = min(int(0.25 * sr), n)
        env[:att] = np.linspace(0, 1, att) ** 1.5; env[-rel:] *= np.linspace(1, 0.15, rel)
        amp[a:b] = env; prev = fr
    tt = np.arange(total) / sr
    f = f * (1 + 0.006 * np.sin(2 * np.pi * 5.2 * tt) * np.clip(amp, 0, 1))
    ph = 2 * np.pi * np.cumsum(f) / sr
    tone = np.sin(ph) + 0.28 * np.sin(2 * ph) + 0.1 * np.sin(3 * ph) + 0.04 * np.sin(4 * ph)
    noise = np.random.default_rng(seed).standard_normal(total)
    breath = fftconvolve(noise, np.hanning(60) / 30, mode="same") * 0.12
    amp = np.convolve(amp, np.ones(400) / 400, mode="same")
    return _norm(reverb((tone + breath) * amp, sr, 2.6, 0.4))


def santoor(total, sr, seed=5):
    """Santoor: hammered strings, each note struck 2-3 times in a quick tremolo, bright and decaying."""
    notes = _melody(total, sr, 0.6, seed)
    out = np.zeros(total)
    for fr, st, du in notes:
        if fr is None: continue
        strikes = [0.0, 0.12] if du < 1.0 else [0.0, 0.12, 0.24, du * 0.55]
        for k, off in enumerate(strikes):
            a = int((st + off) * sr)
            if a >= total: break
            n = min(int(2.2 * sr), total - a); x = np.arange(n) / sr
            s = np.zeros(n)
            for h, amp_h, dec in [(1, 1, 2.2), (2, .45, 3.5), (3, .25, 5), (4.02, .12, 7)]:
                s += amp_h * (np.sin(2 * np.pi * fr * h * x) + np.sin(2 * np.pi * fr * h * 1.0015 * x)) * np.exp(-dec * x)
            s[: int(0.003 * sr)] *= np.linspace(0, 1, int(0.003 * sr))
            out[a:a + n] += s * (0.9 if k == 0 else 0.55)
    return _norm(reverb(out, sr, 2.0, 0.35))


def pad(total, sr):
    """Soft harmonium / shruti-box drone: Sa, Pa, upper Sa as reeds, slowly breathing. No plucking."""
    tt = np.arange(total) / sr
    out = np.zeros(total)
    for fr, amp in [(SA / 2, 1.0), (SA * 3 / 4, 0.7), (SA, 0.55)]:
        for det in (0.998, 1.0, 1.002):                                   # chorus beating like reeds
            ph = 2 * np.pi * fr * det * tt
            reed = sum(np.sin(k * ph) / k ** 1.3 for k in range(1, 8))
            out += amp * reed
    swell = 0.75 + 0.25 * np.sin(2 * np.pi * tt / 7.0 - np.pi / 2)        # bellows breathing every 7 s
    fade = np.clip(tt / 2.0, 0, 1)
    return _norm(reverb(out * swell * fade, sr, 2.0, 0.25))


if __name__ == "__main__":                                                # write audition samples
    import sys, soundfile as sf
    sr, sec = 24000, 22
    outdir = sys.argv[1] if len(sys.argv) > 1 else "."
    for name, fn in [("1_bansuri_flute", flute), ("2_santoor", santoor), ("3_harmonium_drone", pad)]:
        x = fn(sec * sr, sr) * 0.8
        x[-sr:] *= np.linspace(1, 0, sr)
        sf.write(f"{outdir}/{name}.wav", x, sr)
        print("wrote", name)
