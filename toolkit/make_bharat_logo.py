"""Draws the Rahasya Bharat Ke profile picture / reel logo -> brand/rahasya_bharat_ke_profile.png
Gold temple shikhara with a glowing keyhole (the "rahasya"), on a deep maroon-to-saffron glow."""
import math, os
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = 1080
y, x = np.mgrid[0:S, 0:S]
r = np.sqrt((x - S / 2) ** 2 + (y - S * 0.46) ** 2) / (S * 0.7)
inner, outer = np.array([150, 52, 14]), np.array([28, 6, 8])
t = np.clip(r, 0, 1)[..., None]
img = Image.fromarray((inner * (1 - t) + outer * t).astype(np.uint8))

GOLD, DEEP = (236, 178, 74), (40, 10, 8)
d = ImageDraw.Draw(img)
# outer ring (inside the circular crop Instagram applies)
d.ellipse((60, 60, S - 60, S - 60), outline=GOLD, width=10)
d.ellipse((88, 88, S - 88, S - 88), outline=(170, 112, 40), width=3)

# temple shikhara silhouette
cx, base, top = S // 2, 690, 205
pts = []
for i in range(41):
    u = i / 40                                   # 0 = top, 1 = base
    half = 40 + 175 * (u ** 0.8)
    yy = top + 48 + (base - top - 48) * u
    pts.append((cx + half, yy))
body = pts + [(2 * cx - px, py) for (px, py) in reversed(pts)]
d.polygon(body, fill=GOLD)
for k in range(1, 6):                            # horizontal bands of the shikhara
    yy = top + 48 + (base - top - 48) * k / 6
    half = 40 + 175 * ((k / 6) ** 0.8)
    d.line((cx - half + 6, yy, cx + half - 6, yy), fill=(190, 128, 46), width=5)
d.ellipse((cx - 52, top + 14, cx + 52, top + 62), fill=GOLD)    # amalaka
d.line((cx, top - 60, cx, top + 20), fill=GOLD, width=8)          # kalash pole
d.polygon([(cx, top - 62), (cx + 46, top - 40), (cx, top - 22)], fill=(255, 140, 40))  # flag
d.rectangle((cx - 270, base, cx + 270, base + 34), fill=GOLD)     # plinth
d.rectangle((cx - 300, base + 34, cx + 300, base + 58), fill=(190, 128, 46))

# glowing keyhole in the temple body
kh = Image.new("L", (S, S)); kd = ImageDraw.Draw(kh)
ky = 470
kd.ellipse((cx - 46, ky - 46, cx + 46, ky + 46), fill=255)
kd.polygon([(cx - 26, ky + 20), (cx + 26, ky + 20), (cx + 48, ky + 170), (cx - 48, ky + 170)], fill=255)
glow = kh.filter(ImageFilter.GaussianBlur(26))
arr = np.asarray(img, np.float32)
g = np.asarray(glow, np.float32)[..., None] / 255
arr = arr * (1 - g * 0.15) + np.array([255, 220, 140]) * g * 0.55
k = np.asarray(kh, np.float32)[..., None] / 255
arr = arr * (1 - k) + np.array([255, 236, 190]) * k
img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
d = ImageDraw.Draw(img)

# title
f = ImageFont.truetype("/usr/share/fonts/truetype/noto/NotoSerifDevanagari-Bold.ttf", 118, layout_engine=ImageFont.Layout.RAQM)
txt = "रहस्य भारत के"
bb = d.textbbox((0, 0), txt, font=f, language="hi")
tx = (S - (bb[2] - bb[0])) // 2 - bb[0]
d.text((tx + 4, 770 + 5), txt, font=f, fill=DEEP, language="hi")
d.text((tx, 770), txt, font=f, fill=GOLD, language="hi")
# small diya dots
for dx in (-330, 330):
    d.ellipse((cx + dx - 10, 845, cx + dx + 10, 865), fill=(255, 170, 60))

out = os.path.join(ROOT, "brand", "rahasya_bharat_ke_profile.png")
img.save(out)
print("saved", out)
