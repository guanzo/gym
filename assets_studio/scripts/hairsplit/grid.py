import sys
from PIL import Image, ImageDraw
d, out = sys.argv[1], sys.argv[2]; names = sys.argv[3:]
V = ["front", "front34", "side", "back34", "back", "lside", "top"]
g = Image.new("RGB", (len(V) * 300, len(names) * 300), "white"); dr = ImageDraw.Draw(g)
for r, n in enumerate(names):
    for c, v in enumerate(V):
        try: g.paste(Image.open(f"{d}/{n}_{v}.png").crop((150, 60, 750, 660)).resize((300, 300)), (c * 300, r * 300))
        except FileNotFoundError: pass
    dr.text((6, r * 300 + 6), n, fill="white")
g.save(out)
