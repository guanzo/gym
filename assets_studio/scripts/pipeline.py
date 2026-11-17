"""Concept views in, game mesh out: shape [-> Hi3D refine] -> reduce [-> TRELLIS paint -> normal bake].

Input is a 2x2 turnaround sheet or a dir of ref_{front,left,back,right}.png (four-view Hunyuan3D-2mv), or one image
with --single. Shape only by default: hard-surface assets get their look from zones and tiled detail in Mule, since
generated textures smear crisp lines. --paint adds the texture for organic or background assets. --refine adds the
Hi3D detail pass, which softened hard-surface detail on ship 3. One model on the GPU at a time; finished steps in
out_dir are reused; --from <step> redoes that step and everything after it.

Run inside WSL after `source gpu-env.sh`:
  python3 pipeline.py <sheet.png | views_dir | image.png --single> <out_dir> [--faces 7100] [--seed N] [--refine]
      [--paint] [--octree 384]
Writes final_<faces>.glb and timings.md in out_dir.
"""

import argparse
import base64
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
import shutil
from pathlib import Path

SERVERS = Path.home() / "workspace/gym/assets_studio/model_servers"
SCRIPTS = Path(__file__).resolve().parent
CACHE = Path.home() / ".cache/assets-studio"
PORTS = {"hunyuan3d21": 9119, "hi3d": 9130, "trellis2_paint": 9131, "animation_tools": 9124}
SETS = {
    "hunyuan3d21": ["--set", "gpu_shell", "env"],
    "hi3d": ["--set", "gpu_shell", "env"],
    "trellis2_paint": ["--set", "gpu", "env", "--set", "cuda", "env"],
    "animation_tools": ["--set", "runner", "env"],
}


class GpuMonitor:
    """Samples nvidia-smi every second; summarises each named phase."""

    def __init__(self, csv_path: Path):
        self.csv = open(csv_path, "a")
        self.proc = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,power.draw",
             "--format=csv,noheader,nounits", "-l", "1"],
            stdout=subprocess.PIPE, text=True,
        )
        self.samples: list[tuple[float, float, float, float]] = []
        self.rows: list[dict] = []
        import threading

        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        for line in self.proc.stdout:
            try:
                util, mem, power = (float(x) for x in line.split(","))
            except ValueError:
                continue
            t = time.time()
            meminfo = dict(l.split(":") for l in open("/proc/meminfo"))
            ram = (int(meminfo["MemTotal"].split()[0]) - int(meminfo["MemAvailable"].split()[0])) / 1024
            self.samples.append((t, util, mem, power, ram))
            self.csv.write(f"{t:.1f},{util},{mem},{power},{ram:.0f}\n")
            self.csv.flush()

    def phase(self, name: str, start: float, end: float) -> None:
        s = [x for x in self.samples if start <= x[0] <= end] or [(0, 0, 0, 0, 0)]
        row = {
            "step": name,
            "seconds": round(end - start, 1),
            "gpu_util_avg": round(sum(x[1] for x in s) / len(s)),
            "vram_peak_gb": round(max(x[2] for x in s) / 1024, 1),
            "ram_peak_gb": round(max(x[4] for x in s) / 1024, 1),
            "power_avg_w": round(sum(x[3] for x in s) / len(s)),
            "energy_wh": round(sum(x[3] for x in s) / len(s) * (end - start) / 3600, 1),
        }
        self.rows.append(row)
        print(f"  {name}: {row}", flush=True)

    def report(self, path: Path) -> None:
        self.proc.terminate()
        total = sum(r["seconds"] for r in self.rows)
        lines = [
            "| step | time | GPU avg | VRAM peak | WSL RAM peak | power avg | energy |",
            "|---|---|---|---|---|---|---|",
        ]
        for r in self.rows:
            lines.append(
                f"| {r['step']} | {r['seconds']:.0f} s | {r['gpu_util_avg']}% | {r['vram_peak_gb']} GB"
                f" | {r['ram_peak_gb']} GB | {r['power_avg_w']} W | {r['energy_wh']} Wh |"
            )
        lines.append(
            f"| **total** | **{total / 60:.1f} min** | | | | | **{sum(r['energy_wh'] for r in self.rows):.1f} Wh** |"
        )
        path.write_text("\n".join(lines) + "\n")
        print("\n".join(lines))


MONITOR: GpuMonitor | None = None


def b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode()


def http(port: int, path: str, body: dict | None = None, timeout: float = 30) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}", data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


class Server:
    def __init__(self, name: str, log_dir: Path):
        self.name, self.port = name, PORTS[name]
        self.log = open(log_dir / f"{name}.log", "a")

    def __enter__(self):
        self.proc = subprocess.Popen(
            ["just", *SETS[self.name], "serve"],
            cwd=SERVERS / self.name,
            stdout=self.log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        t0 = time.time()
        while True:
            if self.proc.poll() is not None:
                sys.exit(f"{self.name} exited while loading; see its log")
            try:
                info = http(self.port, "/v1/info", timeout=5)
                if info["status"] == "ready":
                    print(f"[{self.name}] ready in {time.time() - t0:.0f}s", flush=True)
                    MONITOR.phase(f"{self.name} load", t0, time.time())
                    return self
                if info["status"] == "error":
                    # A server left running answers the next run's polls with its old error.
                    self.__exit__()
                    sys.exit(f"{self.name} load error: {info['status_message']}")
            except (urllib.error.URLError, ConnectionError, TimeoutError):
                pass
            time.sleep(3)

    def generate(self, task: str, inputs: dict[str, Path], params: dict, seed: int) -> tuple[bytes, dict]:
        mimes = {".png": "image/png", ".glb": "model/gltf-binary"}
        body = {
            "task": task,
            "inputs": [
                {"role": role, "mime": mimes[p.suffix], "data_b64": b64(p)} for role, p in inputs.items()
            ],
            "params": params,
            "count": 1,
            "seed": seed,
        }
        t0 = time.time()
        try:
            r = http(self.port, "/v1/generate", body, timeout=3600)
        except urllib.error.HTTPError as e:
            sys.exit(f"{self.name} {task} failed: {e.code} {e.read().decode()[:2000]}")
        label = f"{task} {params.get('faces', '')}".strip()
        MONITOR.phase(label, t0, time.time())
        out = r["outputs"][0]
        print(f"[{self.name}] {task} {r['timing']} params={r['params']}", flush=True)
        return base64.b64decode(out["data_b64"]), r

    def __exit__(self, *exc):
        os.killpg(self.proc.pid, signal.SIGTERM)
        try:
            self.proc.wait(30)
        except subprocess.TimeoutExpired:
            os.killpg(self.proc.pid, signal.SIGKILL)


def save(path: Path, data: bytes, meta: dict) -> None:
    path.write_bytes(data)
    meta = {k: v for k, v in meta.items() if k != "outputs"}
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))


def cutout(image: Path, out: Path) -> None:
    """RGBA cut-out for painting, with the shape server's rembg."""
    code = "import sys,rembg;from PIL import Image;rembg.remove(Image.open(sys.argv[1]).convert('RGB')).save(sys.argv[2])"
    subprocess.run([HY_PY, "-c", code, image, out], check=True, env=HY_ENV)


HY_PY = CACHE / "venvs/hunyuan3d21/bin/python"
HY_ENV = dict(os.environ, U2NET_HOME=str(CACHE / "u2net"))


def shape_four_view(src: Path, out: Path, seed: int, octree: int) -> None:
    t0 = time.time()
    with open(out / "shape_mv.log", "a") as log:
        r = subprocess.run(
            [HY_PY, "-u", SCRIPTS / "shape_mv.py", src, out, "--seed", str(seed), "--octree", str(octree)],
            env=HY_ENV, stdout=log, stderr=subprocess.STDOUT,
        )
    if r.returncode or not (out / "1_shape.glb").exists():
        sys.exit("four-view shape failed; see shape_mv.log")
    MONITOR.phase("four-view shape (load + generate)", t0, time.time())


# Files each step writes, in run order. Finished steps are reused, so --from clears a step and everything downstream.
STEPS = {
    "cut": ["cut_*.png", "cutout.png", "framed_views.png"],
    "shape": ["1_shape.*"],
    "refine": ["2_hi3d.*"],
    "reduce": ["3_low_*"],
    "paint": ["4_paint_*"],
    "bake": ["5_baked_*"],
}


def gate_first(title: str) -> None:
    """Re-run under the machine's heavy-work gate so a run waits for room. Skipped inside a queued job (it already
    holds the machine), on pods (no jobq), or with ASSETS_STUDIO_NO_GATE=1."""
    if os.environ.get("JOBQ_JOB") or os.environ.get("ASSETS_STUDIO_GATED") or os.environ.get("ASSETS_STUDIO_NO_GATE"):
        return
    if not shutil.which("jobq"):
        return
    os.environ["ASSETS_STUDIO_GATED"] = "1"
    os.execvp("jobq", ["jobq", "run", "--title", f"3D pipeline: {title}", "--", sys.executable, *sys.argv])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path, help="2x2 turnaround sheet, dir of ref_*.png, or one image with --single")
    ap.add_argument("out", type=Path)
    ap.add_argument("--single", action="store_true", help="src is one view, not a sheet")
    ap.add_argument("--faces", default="7100")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--octree", type=int, default=None, help="shape resolution; 384 four-view, 512 single")
    ap.add_argument("--hi3d-resolution", type=int, default=1024)
    ap.add_argument("--texture", type=int, default=4096)
    ap.add_argument("--refine", action="store_true", help="Hi3D detail pass before reducing")
    ap.add_argument("--paint", action="store_true", help="texture and normal-bake the reduced meshes")
    ap.add_argument("--paint-views", choices=["front", "stochastic", "average"], default="front",
                    help="paint from the front view only, or from all four (untested)")
    ap.add_argument("--from", dest="start", choices=list(STEPS), help="redo this step and every step after it")
    args = ap.parse_args()
    out: Path = args.out
    gate_first(out.name)
    out.mkdir(parents=True, exist_ok=True)
    if args.start:
        names = list(STEPS)
        for step in names[names.index(args.start):]:
            for pattern in STEPS[step]:
                for p in out.glob(pattern):
                    p.unlink()
    faces = [int(f) for f in args.faces.split(",")]
    global MONITOR
    MONITOR = GpuMonitor(out / "gpu.csv")

    coarse = out / "1_shape.glb"
    if args.single:
        cut = out / "cutout.png"
        if not cut.exists():
            cutout(args.src, cut)
        if not coarse.exists():
            with Server("hunyuan3d21", out) as s:
                params = {"octree_resolution": args.octree or 512}
                save(coarse, *s.generate("image-to-3d", {"image": cut}, params, args.seed))
    else:
        if not coarse.exists():
            shape_four_view(args.src, out, args.seed, args.octree or 384)
        # Refine conditions on one image; the front view carries the most detail.
        cut = out / "cut_front.png"
    extra_views = {}
    if args.paint_views != "front" and not args.single:
        extra_views = {f"image_{v}": out / f"cut_{v}.png" for v in ("left", "back", "right")}

    high = out / "2_hi3d.glb" if args.refine else coarse
    if not high.exists():
        with Server("hi3d", out) as s:
            task = http(s.port, "/v1/info")["tasks"][0]["task"]
            save(
                high,
                *s.generate(task, {"mesh": coarse, "image": cut}, {"resolution": args.hi3d_resolution}, args.seed),
            )

    tag = "_refined" if args.refine else ""
    lows = {f: out / f"3_low{tag}_{f}.glb" for f in faces}
    if not all(p.exists() for p in lows.values()):
        with Server("animation_tools", out) as s:
            for f, p in lows.items():
                if not p.exists():
                    save(p, *s.generate("3d-retopo", {"mesh": high}, {"faces": f, "method": "decimate"}, args.seed))

    last = lows
    if args.paint:
        painted = {f: out / f"4_paint{tag}_{f}.glb" for f in faces}
        if not all(p.exists() for p in painted.values()):
            with Server("trellis2_paint", out) as s:
                for f, p in painted.items():
                    if not p.exists():
                        save(
                            p,
                            *s.generate(
                                "3d-paint",
                                {"mesh": lows[f], "image": cut, **extra_views},
                                {"texture_size": args.texture}
                                | ({"views_mode": args.paint_views} if extra_views else {}),
                                args.seed,
                            ),
                        )
        last = {f: out / f"5_baked{tag}_{f}.glb" for f in faces}
        if not all(p.exists() for p in last.values()):
            with Server("animation_tools", out) as s:
                for f, p in last.items():
                    if not p.exists():
                        save(
                            p,
                            *s.generate(
                                "3d-bake-normals", {"high": high, "low": painted[f]}, {"texture_size": args.texture},
                                args.seed,
                            ),
                        )

    finals = []
    for f, p in last.items():
        final = out / f"final_{f}.glb"
        shutil.copyfile(p, final)
        finals.append(final)
    print("done:", *finals, sep="\n  ")
    MONITOR.report(out / "timings.md")


if __name__ == "__main__":
    main()
