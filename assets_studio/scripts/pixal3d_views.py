"""Turn four cut-outs (cut_{front,left,back,right}.png) into a Pixal3D multiview folder.

Pixal3D never crops or rescales views, so every view gets one shared scale (same object height) and is centred on
its bbox. Cameras are the shipped 0/90/180/270 orbit: sheet "left" (face pointing image-left) is azim 90.
"""
import json, sys
from pathlib import Path
from PIL import Image
import numpy as np

SRC = Path.home() / ".cache/assets-studio/pixal3d-source/assets/mv_images/example/transforms.json"
ORDER = (("front", "view00_azim000.png"), ("left", "view01_azim090.png"),
         ("back", "view02_azim180.png"), ("right", "view03_azim270.png"))
SIZE, FILL = 1024, 0.88

cuts, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
crops = {}
for v, _ in ORDER:
    im = Image.open(cuts / f"cut_{v}.png").convert("RGBA")
    ys, xs = np.nonzero(np.array(im)[..., 3] > 10)
    crops[v] = im.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
height = min(SIZE * FILL, min(SIZE * FILL * c.height / c.width for c in crops.values()))
for v, name in ORDER:
    c = crops[v]
    c = c.resize((round(c.width * height / c.height), round(height)), Image.LANCZOS)
    canvas = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    canvas.paste(c, ((SIZE - c.width) // 2, (SIZE - c.height) // 2), c)
    canvas.save(out / name)
t = json.loads(SRC.read_text())
for f, (_, name) in zip(t["frames"], ORDER):
    f["file_path"] = name
(out / "transforms.json").write_text(json.dumps(t, indent=2))
print("views ->", out)
