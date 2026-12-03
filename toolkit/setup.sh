#!/usr/bin/env bash
# One-time setup for a fresh workspace: Python packages, Hindi font, voice model.
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
pip install --break-system-packages -q kokoro-onnx soundfile scipy numpy pillow 2>&1 | grep -v -i warn || true
if ! fc-list | grep -qi devanagari; then
  (apt-get update -q >/dev/null 2>&1 && apt-get install -y -q fonts-noto-core ffmpeg >/dev/null 2>&1) || \
  (sudo apt-get update -q >/dev/null 2>&1 && sudo apt-get install -y -q fonts-noto-core ffmpeg >/dev/null 2>&1)
fi
which ffmpeg >/dev/null || (apt-get install -y -q ffmpeg >/dev/null 2>&1 || sudo apt-get install -y -q ffmpeg >/dev/null 2>&1)
mkdir -p "$ROOT/.models"
cd "$ROOT/.models"
[ -s kokoro.onnx ] || curl -sL -m 600 -o kokoro.onnx https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx
[ -s voices.bin ]  || curl -sL -m 300 -o voices.bin  https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin
python3 -c "import kokoro_onnx, scipy, soundfile; print('python ok')"
fc-list | grep -qi devanagari && echo "font ok" || echo "FONT MISSING"
ls -la "$ROOT/.models"
