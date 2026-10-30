"""Mule's four views in, game mesh out: one studio job per scripts/pipeline.py run.

The pipeline starts and stops each GPU server itself, one at a time, so this
server holds no model. Each run gets a directory named after its views,
parameters and seed: repeating a job reuses the finished steps there.
"""

import hashlib
import json
import subprocess
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from model_server_sdk import (
    PRIMARY,
    GenerationError,
    InputSpec,
    Job,
    ModelInfo,
    ModelServer,
    Output,
    TaskSpec,
)

ASSETS_STUDIO = Path(__file__).resolve().parents[4]
RUNS_DIR = Path.home() / "asset-runs" / "studio"
VIEWS = ("front", "left", "back", "right")
# gpu-env.sh sets CUDA and the compilers; the pipeline runs on the system python3.
DEFAULT_COMMAND = (
    "bash",
    "-c",
    'source "$0" && exec python3 "$@"',
    str(ASSETS_STUDIO / "gpu-env.sh"),
    str(ASSETS_STUDIO / "scripts" / "pipeline.py"),
)


class PipelineParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    faces: int = Field(
        default=2500, ge=100, le=200_000, description="Faces", json_schema_extra=PRIMARY
    )
    refine: bool = Field(default=False, description="Hi3D detail pass (softens hard edges)")
    paint: bool = Field(default=False, description="Texture and normal bake (organic assets)")
    octree: int = Field(default=384, ge=128, le=512, description="Shape resolution")


class MulePipelineServer(ModelServer):
    def __init__(
        self, *, command: Sequence[str] = DEFAULT_COMMAND, runs_dir: Path = RUNS_DIR
    ) -> None:
        self.model = ModelInfo(
            id="mule_pipeline",
            name="Mule four-view pipeline",
            revision="1",
            license="mixed (see each model)",
            source="assets_studio/scripts/pipeline.py",
            details={"steps": "Hunyuan3D-2mv shape, Hi3D refine, decimate, TRELLIS.2 paint"},
        )
        self.tasks = [
            TaskSpec(
                "views-to-3d",
                PipelineParams,
                ("model/gltf-binary",),
                prompt="none",
                inputs=tuple(
                    InputSpec(role=view, mime=["image/png"], description=f"{view.title()} view")
                    for view in VIEWS
                ),
            )
        ]
        self._command = list(command)
        self._runs = runs_dir

    def load(self) -> None:
        self._runs.mkdir(parents=True, exist_ok=True)

    def generate(self, job: Job) -> list[Output]:
        assert isinstance(job.params, PipelineParams)
        return [self._run(job, job.params, seed) for seed in job.seeds]

    def _run(self, job: Job, params: PipelineParams, seed: int) -> Output:
        key = hashlib.sha256(
            json.dumps(
                {
                    "views": {v: hashlib.sha256(job.inputs[v].data).hexdigest() for v in VIEWS},
                    "params": params.model_dump(mode="json"),
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()[:12]
        run = self._runs / f"{key}_s{seed}"
        views = run / "views"
        views.mkdir(parents=True, exist_ok=True)
        for view in VIEWS:
            (views / f"ref_{view}.png").write_bytes(job.inputs[view].data)

        args = ["--faces", str(params.faces), "--seed", str(seed), "--octree", str(params.octree)]
        args += ["--refine"] * params.refine + ["--paint"] * params.paint
        log = run / "run.log"
        with log.open("a") as out:
            result = subprocess.run(  # noqa: S603
                [*self._command, str(views), str(run), *args],
                stdout=out,
                stderr=subprocess.STDOUT,
                check=False,
            )
        final = run / f"final_{params.faces}.glb"
        if result.returncode or not final.exists():
            tail = "\n".join(log.read_text(errors="replace").splitlines()[-15:])
            raise GenerationError(f"pipeline failed (log: {log}):\n{tail}")
        timings = run / "timings.md"
        meta = {"seed": seed, "run_dir": str(run)}
        if timings.exists():
            meta["timings"] = timings.read_text()
        return Output("model/gltf-binary", final.read_bytes(), meta)
