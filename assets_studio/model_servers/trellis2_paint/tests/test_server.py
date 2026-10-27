import io

import numpy as np
import pytest
import trimesh
from PIL import Image
from trellis2_paint_model_server.server import (
    TASK,
    TrellisPaintServer,
    prepare_mesh,
    read_image,
    read_mesh,
    verify_surface,
)

from model_server_sdk import GenerationError, InvalidInput, create_app


def test_sdk_contract():
    create_app(TrellisPaintServer())
    assert TASK.task == "3d-paint"
    assert [s.role for s in TASK.inputs if s.required] == ["mesh", "image"]
    assert [s.role for s in TASK.inputs if not s.required] == ["image_left", "image_back", "image_right"]


def test_invalid_inputs_are_explained():
    with pytest.raises(InvalidInput, match="mesh"):
        read_mesh(b"not glb")
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4), "white").save(buffer, format="PNG")
    with pytest.raises(InvalidInput, match="BiRefNet"):
        read_image(buffer.getvalue())


def test_placement_uv_and_input_are_preserved():
    mesh = trimesh.creation.box(extents=(2, 4, 1))
    mesh.apply_translation((10, -3, 7))
    mesh.visual = trimesh.visual.TextureVisuals(uv=np.zeros((len(mesh.vertices), 2)))
    original = mesh.vertices.copy()
    prepared, center, scale = prepare_mesh(mesh)
    positions = prepared.vertices.copy()
    positions[:, 1], positions[:, 2] = positions[:, 2].copy(), -positions[:, 1].copy()
    assert np.allclose(positions / scale + center, original)
    assert np.array_equal(mesh.vertices, original)
    assert np.array_equal(prepared.visual.uv, mesh.visual.uv)


def test_uv_seam_duplicates_and_face_reordering_keep_the_surface():
    mesh = trimesh.creation.box()
    vertices = mesh.vertices[mesh.faces[::-1]].reshape(-1, 3)
    output = trimesh.Trimesh(vertices, np.arange(len(vertices)).reshape(-1, 3), process=False)
    assert verify_surface(mesh, output) < 1e-12
    output.vertices += (0.1, 0, 0)
    with pytest.raises(GenerationError, match="surface"):
        verify_surface(mesh, output)


def test_changed_triangle_count_is_rejected():
    mesh = trimesh.creation.box()
    with pytest.raises(GenerationError, match="triangle count"):
        verify_surface(mesh, trimesh.creation.icosphere(subdivisions=1))


class _Pred:
    def __init__(self, feats):
        self.feats = feats

    def replace(self, feats):
        return _Pred(feats)


class _Sampler:
    def __init__(self):
        self.seen = []

    def _inference_model(self, model, x_t, t, cond, neg_cond=None, **kw):
        self.seen.append((cond.tolist(), neg_cond.tolist()))
        return _Pred(np.asarray(cond, dtype=float).sum())


def test_multi_view_sampler_cycles_views_then_restores():
    from trellis2_paint_model_server.server import multi_view_sampler

    sampler, cond = _Sampler(), np.array([[1], [2], [3]])
    with multi_view_sampler(sampler, 3, "stochastic"):
        for _ in range(4):
            sampler._inference_model(None, None, 0.5, cond, neg_cond=-cond)
    assert [c for c, _ in sampler.seen] == [[[1]], [[2]], [[3]], [[1]]]
    assert [n for _, n in sampler.seen] == [[[-1]], [[-2]], [[-3]], [[-1]]]
    assert "_inference_model" not in vars(sampler)


def test_multi_view_sampler_average_takes_mean_prediction():
    from trellis2_paint_model_server.server import multi_view_sampler

    sampler, cond = _Sampler(), np.array([[1], [2], [6]])
    with multi_view_sampler(sampler, 3, "average"):
        pred = sampler._inference_model(None, None, 0.5, cond, neg_cond=-cond)
    assert pred.feats == 3
    assert len(sampler.seen) == 3
