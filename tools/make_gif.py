"""
Frames saved by the build (-recordFrames, -recordEvery 4: one saved frame = 4 x 0.02 = 0.08 game seconds)
-> README animation and film strips for the report.
  python tools/make_gif.py <normal frames dir> <hard start frames, recovery net> <hard start frames, clean net>
"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SECONDS_PER_FRAME = 4 * 0.02
out = Path("docs/week11/images")
out.mkdir(parents=True, exist_ok=True)


def load(d):
    return [Image.open(p).convert("RGB") for p in sorted(Path(d).glob("frame_*.png"))]


try:
    font = ImageFont.truetype("arial.ttf", 15)
except OSError:
    font = ImageFont.load_default()

normal, hard_rec, hard_clean = load(sys.argv[1]), load(sys.argv[2]), load(sys.argv[3])

small = [f.resize((320, 180)).quantize(64, dither=Image.Dither.NONE) for f in normal[:300:4]]
small[0].save(out / "gokart_ann.gif", save_all=True, append_images=small[1:], duration=320, loop=0, optimize=True)

# Normal lap: six moments
picks = [0, 40, 80, 140, 200, len(normal) - 1]
w, h = 400, 225
strip = Image.new("RGB", (3 * w + 40, 2 * (h + 26) + 10), (255, 255, 255))
draw = ImageDraw.Draw(strip)
for k, i in enumerate(picks):
    x, y = 10 + (k % 3) * (w + 10), 5 + (k // 3) * (h + 26)
    strip.paste(normal[i].resize((w, h)), (x, y))
    draw.text((x + 4, y + h + 4), f"t = {i * SECONDS_PER_FRAME:.1f} s", fill=(30, 30, 30), font=font)
strip.save(out / "gokart_filmstrip.png")

# Hard start: same start, two networks
w, h = 300, 169
cols = 4
strip = Image.new("RGB", (cols * (w + 10) + 10, 2 * (h + 46) + 10), (255, 255, 255))
draw = ImageDraw.Draw(strip)
rows = [("toparlanma verisiyle eğitilen ağ", hard_rec, [0, 4, 7, 60]),
        ("temiz veriyle eğitilen ağ", hard_clean, [0, 4, 7, len(hard_clean) - 1])]
for r, (title, frames, idx) in enumerate(rows):
    y = 5 + r * (h + 46)
    draw.text((10, y), title, fill=(30, 30, 30), font=font)
    for k, i in enumerate(idx):
        i = min(i, len(frames) - 1)
        x = 10 + k * (w + 10)
        strip.paste(frames[i].resize((w, h)), (x, y + 20))
        draw.text((x + 4, y + 22 + h), f"t = {i * SECONDS_PER_FRAME:.2f} s", fill=(30, 30, 30), font=font)
strip.save(out / "hard_start_compare.png")
print((out / "gokart_ann.gif").stat().st_size // 1024, "KB")
