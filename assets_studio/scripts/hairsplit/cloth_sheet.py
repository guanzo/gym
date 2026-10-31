"""Four per-view label images (testset/<outfit>/label_<view>.png) -> one 2x2 labels.png for project.py, white gutters."""
import sys
from PIL import Image
import hs
G = 64
for n in sys.argv[1:]:
    d = hs.TESTSET / n
    ims = [Image.open(d / f"label_{v}.png").convert("RGB") for v in ("front", "left", "back", "right")]
    w, h = ims[0].size
    sheet = Image.new("RGB", (2 * w + 3 * G, 2 * h + 3 * G), "white")
    for k, im in enumerate(ims):
        sheet.paste(im, (G + (k % 2) * (w + G), G + (k // 2) * (h + G)))
    sheet.save(d / "labels.png")
