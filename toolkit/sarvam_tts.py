"""Sarvam AI (Bulbul) Hindi narration for the reels, with the settings kept in toolkit/voice_config.json.

The API key is never stored here: in the Claude Code cloud environment a network secret adds the
`api-subscription-key` header to every request to api.sarvam.ai on its own. Outside that environment
(or with no credit left) the request fails and make_reel.py falls back to the free Kokoro voice.

Use from the shell to make test samples:
    python3 toolkit/sarvam_tts.py "<hindi text>" out.wav --model bulbul:v3 --speaker <name> [--pace 0.95]
"""
import base64, io, json, os, sys
import numpy as np
import requests
import soundfile as sf

API = "https://api.sarvam.ai/text-to-speech"
CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "voice_config.json")


class SarvamError(RuntimeError):
    pass


def load_config(page):
    """Voice settings for a page ("dastak" or "bharat"), or None when the page uses Kokoro."""
    try:
        cfg = json.load(open(CONFIG, encoding="utf-8"))
    except FileNotFoundError:
        return None
    if os.environ.get("TTS_ENGINE", cfg.get("engine", "kokoro")) != "sarvam":
        return None
    page_cfg = cfg.get("pages", {}).get(page)
    if not page_cfg or not page_cfg.get("speaker"):
        return None
    return {"model": page_cfg.get("model", cfg.get("model", "bulbul:v3")),
            "speaker": page_cfg["speaker"],
            "pace": float(page_cfg.get("pace", 1.0))}


def _resample(x, sr_in, sr_out):
    if sr_in == sr_out:
        return x
    n_out = int(round(len(x) * sr_out / sr_in))
    return np.interp(np.linspace(0, len(x) - 1, n_out), np.arange(len(x)), x).astype(np.float32)


def speak(text, model, speaker, pace=1.0, sr=24000, timeout=60):
    """Return mono float32 audio at `sr` for one line of Hindi text. Raises SarvamError on any failure."""
    body = {"text": text, "target_language_code": "hi-IN", "model": model, "speaker": speaker,
            "pace": round(float(pace), 2), "speech_sample_rate": sr}
    try:
        r = requests.post(API, json=body, timeout=timeout)
    except requests.RequestException as e:
        raise SarvamError(f"network: {e}") from e
    if r.status_code != 200:
        raise SarvamError(f"HTTP {r.status_code}: {r.text[:300]}")
    audios = r.json().get("audios") or []
    if not audios:
        raise SarvamError("no audio in response")
    data, sr_in = sf.read(io.BytesIO(base64.b64decode("".join(audios))), dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    return _resample(data, sr_in, sr)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("text"); ap.add_argument("out")
    ap.add_argument("--model", default="bulbul:v3"); ap.add_argument("--speaker", required=True)
    ap.add_argument("--pace", type=float, default=1.0)
    a = ap.parse_args()
    audio = speak(a.text, a.model, a.speaker, a.pace)
    sf.write(a.out, audio, 24000)
    print(f"wrote {a.out} ({len(audio) / 24000:.1f} s, {len(a.text)} characters)")
