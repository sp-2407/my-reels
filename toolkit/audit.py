"""Pronunciation audit: prints every word's phonemes (after the toolkit's fixes) and flags likely problems.
Usage: python3 toolkit/audit.py stories/partNN.json"""
import json, os, re, sys, unicodedata
from kokoro_onnx import Kokoro
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TTS_DIR = os.environ.get("TTS_DIR", os.path.join(ROOT, ".models"))
src = open(os.path.join(ROOT, "toolkit", "make_reel.py"), encoding="utf-8").read()
ns = {}; exec(src[src.index("def _nfd"):src.index("k = Kokoro")], {"re": re, "unicodedata": unicodedata}, ns)
k = Kokoro(os.path.join(TTS_DIR, "kokoro.onnx"), os.path.join(TTS_DIR, "voices.bin"))
def ph(t):
    p = ns["_nfd"](k.tokenizer.phonemize(t, "hi"))
    for b, g in ns["PHONEME_FIXES"].items(): p = p.replace(b, g)
    return ns["NASAL_N"].sub("\\1ː", p)
story = json.load(open(sys.argv[1], encoding="utf-8"))
flags = 0
for i, ln in enumerate(story["lines"]):
    for w in re.findall(r"[ऀ-ॿ]+", ln.get("tts") or ln["text"]):
        p = ph(w)
        bad = []
        if re.search(r"ə[tdkɡpbcɟ]ˌ?(eː|aː|iː)$", p) and "्" not in w and len(w) > 3: bad.append("extra 'a' inside? try a halant")
        if re.search("̃n", p): bad.append("hard n after nasal")
        if bad:
            flags += 1; print(f"line {i}: {w:12s} {p:22s} <-- {'; '.join(bad)}")
print(f"{flags} word(s) flagged. Unflagged words are usually fine; still listen-check names and rare words.")
