"""PBR texturing on an existing surface; no shape generation or simplification."""

import contextlib
import io
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Iterator, Literal

import numpy as np
import trimesh
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field

from model_server_sdk import (
    GenerationError,
    InputSpec,
    InvalidInput,
    Job,
    ModelInfo,
    ModelServer,
    Output,
    TaskSpec,
    is_out_of_memory,
    ui,
)

SOURCE_REVISION = "75fbf0183001ed9876c8dbb35de6b68552ee08bd"  # pragma: allowlist secret
WEIGHTS_REVISION = "af44b45f2e35a493886929c6d786e563ec68364d"  # pragma: allowlist secret
DINO_REVISION = "3c276edd87d6f6e569ff0c4400e086807d0f3881"  # pragma: allowlist secret
WEIGHTS_REPO = "microsoft/TRELLIS.2-4B"
# Same DINOv3 checkpoint mirror used by the official Pixal3D inference script.
DINO_REPO = "camenduru/dinov3-vitl16-pretrain-lvd1689m"
MODELS = {
    "shape_slat_encoder": "ckpts/shape_enc_next_dc_f16c32_fp16",
    "tex_slat_decoder": "ckpts/tex_dec_next_dc_f16c32_fp16",
    "tex_slat_flow_model_512": "ckpts/slat_flow_imgshape2tex_dit_1_3B_512_bf16",
}
logger = logging.getLogger("trellis2_paint")


def source_directory() -> Path:
    return Path(
        os.environ.get("TRELLIS2_SOURCE", "~/.cache/assets-studio/trellis2-source")
    ).expanduser()


def weights_directory() -> Path:
    return Path(
        os.environ.get("TRELLIS2_PAINT_WEIGHTS", "~/.cache/assets-studio/trellis2-paint")
    ).expanduser()


def download() -> None:
    from huggingface_hub import snapshot_download

    root = weights_directory()
    files = [stem + suffix for stem in MODELS.values() for suffix in (".json", ".safetensors")]
    if not all((root / "weights" / file).is_file() for file in files):
        snapshot_download(
            WEIGHTS_REPO,
            revision=WEIGHTS_REVISION,
            allow_patterns=files,
            local_dir=root / "weights",
            max_workers=2,
        )
    files = ["config.json", "model.safetensors"]
    if not all((root / "dino" / file).is_file() for file in files):
        snapshot_download(
            DINO_REPO,
            revision=DINO_REVISION,
            allow_patterns=files,
            local_dir=root / "dino",
            max_workers=2,
        )


class Params(BaseModel):
    model_config = ConfigDict(extra="forbid")

    texture_size: Literal[1024, 2048, 4096] = Field(
        default=2048,
        description="Output texture size; the material field uses a 512 grid",
        json_schema_extra=ui(ru="Размер текстуры (внутренняя сетка материала — 512)", primary=True),
    )
    steps: int = Field(
        default=12,
        ge=1,
        le=50,
        description="Texture diffusion steps",
        json_schema_extra=ui(ru="Шаги генерации материала"),
    )
    views_mode: Literal["stochastic", "average"] = Field(
        default="stochastic",
        description="With extra views: one view per step in turn, or the average over all views every step",
        json_schema_extra=ui(ru="Несколько видов: по очереди или среднее"),
    )


EXTRA_VIEWS = ("image_left", "image_back", "image_right")


TASK = TaskSpec(
    "3d-paint",
    Params,
    ("model/gltf-binary",),
    prompt="none",
    max_count=4,
    inputs=(
        InputSpec(
            role="mesh",
            mime=["model/gltf-binary"],
            description="Game mesh; its surface and existing UVs are preserved",
            labels={"ru": "Игровая сетка (поверхность и имеющиеся UV сохраняются)"},
        ),
        InputSpec(
            role="image",
            mime=["image/png"],
            description="Cut-out reference image (RGBA PNG)",
            labels={"ru": "Исходная картинка с удалённым фоном (RGBA PNG)"},
        ),
        *(
            InputSpec(
                role=role,
                mime=["image/png"],
                required=False,
                description=f"Optional {role.removeprefix('image_')} view, cut out like the main image",
                labels={"ru": f"Дополнительный вид ({role.removeprefix('image_')}), без фона"},
            )
            for role in EXTRA_VIEWS
        ),
    ),
)


def read_mesh(data: bytes) -> Any:
    try:
        mesh = trimesh.load(io.BytesIO(data), file_type="glb", force="mesh", process=False)
    except Exception as error:
        raise InvalidInput(f"cannot read mesh: {error}") from error
    if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
        raise InvalidInput("the input has no triangles")
    if not np.isfinite(mesh.vertices).all() or np.ptp(mesh.vertices, axis=0).max() < 1e-12:
        raise InvalidInput("the input mesh has invalid or zero-sized geometry")
    return mesh


def read_image(data: bytes) -> Image.Image:
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError) as error:
        raise InvalidInput(f"cannot read reference: {error}") from error
    if image.mode != "RGBA" or image.getchannel("A").getextrema()[0] >= 128:
        raise InvalidInput("remove the image background with BiRefNet first (RGBA PNG required)")
    if image.getchannel("A").getextrema()[1] < 204:
        raise InvalidInput("the reference has no opaque foreground")
    return image


def prepare_mesh(mesh: Any) -> tuple[Any, Any, float]:
    """Upstream's normalisation, keeping UVs and smooth normals on the copy."""
    result = mesh.copy()
    vertices, normals = result.vertices.copy(), result.vertex_normals.copy()
    lo, hi = vertices.min(axis=0), vertices.max(axis=0)
    center = (lo + hi) / 2
    scale = 0.99999 / np.max(hi - lo)
    vertices = (vertices - center) * scale
    vertices[:, 1], vertices[:, 2] = -vertices[:, 2].copy(), vertices[:, 1].copy()
    normals[:, 1], normals[:, 2] = -normals[:, 2].copy(), normals[:, 1].copy()
    result.vertices, result.vertex_normals = vertices, normals
    return result, center, float(scale)


def verify_surface(reference: Any, output: Any) -> float:
    """UV unwrapping may duplicate/reorder vertices, but may not change triangles."""
    from scipy.spatial import cKDTree

    if len(output.faces) != len(reference.faces):
        raise GenerationError("texturing changed the triangle count")
    size = float(np.ptp(reference.vertices, axis=0).max())
    left = reference.vertices[reference.faces] / size
    right = output.vertices[output.faces] / size
    worst = 0.0
    for a, b in ((left, right), (right, left)):
        indices = cKDTree(b.mean(axis=1)).query(a.mean(axis=1))[1]
        distances = np.linalg.norm(a[:, :, None, :] - b[indices, None, :, :], axis=-1)
        worst = max(worst, float(distances.min(axis=2).max()))
    if not np.isfinite(worst) or worst > 1e-5:
        raise GenerationError(f"texturing changed the surface (relative error {worst})")
    return worst


@contextlib.contextmanager
def multi_view_sampler(sampler: Any, views: int, mode: str) -> Iterator[None]:
    """Feeds the flow model one view's condition at a time, as TRELLIS v1's multi-image mode does.

    The model was trained on one image; stochastic cycles the views across steps, average takes the mean velocity
    over all views each step (one model call per view per step).
    """
    if views == 1:
        yield
        return
    original = sampler._inference_model
    step = 0

    def per_view(model: Any, x_t: Any, t: Any, cond: Any, neg_cond: Any, **kw: Any) -> Any:
        nonlocal step
        if mode == "stochastic":
            i = step % views
            step += 1
            return original(model, x_t, t, cond[i : i + 1], neg_cond=neg_cond[i : i + 1], **kw)
        preds = [original(model, x_t, t, cond[i : i + 1], neg_cond=neg_cond[i : i + 1], **kw) for i in range(views)]
        return preds[0].replace(feats=sum(p.feats for p in preds) / views)

    sampler._inference_model = per_view
    try:
        yield
    finally:
        del sampler._inference_model


class TrellisPaintServer(ModelServer):
    model = ModelInfo(
        id="trellis2-paint",
        name="TRELLIS.2 Paint",
        revision=WEIGHTS_REVISION[:12],
        license="MIT",
        source="https://github.com/microsoft/TRELLIS.2",
        details={
            "mode": "Texture only, 512 grid; keeps the input surface",
            "offloading": "image encoder, mesh encoder, transformer and decoder take turns on GPU",
        },
    )
    tasks = (TASK,)

    def __init__(self) -> None:
        self.pipeline: Any = None
        self.peaks: dict[str, float] = {}
        self.center: Any = None
        self.scale = 1.0

    def load(self) -> None:
        import torch

        sys.path.insert(0, str(source_directory()))
        from trellis2 import models
        from trellis2.modules.image_feature_extractor import DinoV3FeatureExtractor
        from trellis2.pipelines import samplers
        from trellis2.pipelines.trellis2_texturing import Trellis2TexturingPipeline

        torch.set_grad_enabled(False)
        download()
        args = json.loads(Path(__file__).with_name("texturing_pipeline.json").read_text())["args"]
        root = weights_directory()
        parts = {
            key: models.from_pretrained(str(root / "weights" / value))
            for key, value in MODELS.items()
        }
        spec = args["tex_slat_sampler"]
        self.pipeline = Trellis2TexturingPipeline(
            models=parts,
            tex_slat_sampler=getattr(samplers, spec["name"])(**spec["args"]),
            tex_slat_sampler_params=spec["params"],
            shape_slat_normalization=args["shape_slat_normalization"],
            tex_slat_normalization=args["tex_slat_normalization"],
            image_cond_model=DinoV3FeatureExtractor(str(root / "dino")),
            rembg_model=None,
            low_vram=True,
        )
        self.pipeline.cuda()

        def prepare(mesh: Any) -> Any:
            output, self.center, self.scale = prepare_mesh(mesh)
            return output

        self.pipeline.preprocess_mesh = prepare
        for name in (
            "get_cond",
            "encode_shape_slat",
            "sample_tex_slat",
            "decode_tex_slat",
            "postprocess_mesh",
        ):
            original = getattr(self.pipeline, name)

            def measured(*a: Any, _method: Any = original, _name: str = name, **kw: Any) -> Any:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                logger.info("%s begin", _name)
                result = _method(*a, **kw)
                self.peaks[_name] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
                logger.info("%s peak %.3f GiB", _name, self.peaks[_name])
                return result

            setattr(self.pipeline, name, measured)

    def generate(self, job: Job) -> list[Output]:
        assert isinstance(job.params, Params)
        reference = read_mesh(job.inputs["mesh"].data)
        images = [read_image(job.inputs["image"].data)]
        images += [read_image(job.inputs[role].data) for role in EXTRA_VIEWS if role in job.inputs]
        return [self._one(reference, images, seed, job.params) for seed in job.seeds]

    def _run(self, mesh: Any, images: list[Image.Image], seed: int, params: Params) -> Any:
        """Upstream's run(), with every view's features in the condition instead of one."""
        import torch

        pipe = self.pipeline
        images = [pipe.preprocess_image(image) for image in images]
        mesh = pipe.preprocess_mesh(mesh)
        torch.manual_seed(seed)
        cond = pipe.get_cond(images, 512)
        shape_slat = pipe.encode_shape_slat(mesh, 512)
        with multi_view_sampler(pipe.tex_slat_sampler, len(images), params.views_mode):
            tex_slat = pipe.sample_tex_slat(
                cond, pipe.models["tex_slat_flow_model_512"], shape_slat, {"steps": params.steps}
            )
        return pipe.postprocess_mesh(mesh, pipe.decode_tex_slat(tex_slat), 512, params.texture_size)

    def _one(self, reference: Any, images: list[Image.Image], seed: int, params: Params) -> Output:
        import torch

        self.peaks.clear()
        try:
            output = self._run(reference, images, seed, params)
        except (torch.cuda.OutOfMemoryError, RuntimeError) as error:
            if is_out_of_memory(error):
                raise GenerationError("TRELLIS.2 paint ran out of GPU memory") from error
            raise
        normals = output.vertex_normals.copy()
        output.vertices = output.vertices / self.scale + self.center
        output.vertex_normals = normals
        error = verify_surface(reference, output)
        return Output(
            "model/gltf-binary",
            output.export(file_type="glb"),
            {
                "triangles": len(output.faces),
                "vertices": len(output.vertices),
                "resolution": 512,
                "texture_size": params.texture_size,
                "steps": params.steps,
                "views": len(images),
                "views_mode": params.views_mode if len(images) > 1 else None,
                "surface_error_relative": error,
                "placement_restored": True,
                "existing_uv_preserved": getattr(reference.visual, "uv", None) is not None,
                "phase_peak_torch_gib": dict(self.peaks),
                "up_axis": "Y",
                "materials": "PBR",
                "source_revision": SOURCE_REVISION,
                "weights_revision": WEIGHTS_REVISION,
                "dino_revision": DINO_REVISION,
            },
        )
