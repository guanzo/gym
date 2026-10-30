"""Mule's four-view pipeline as a studio job: views in, pipeline run, final GLB out."""

import base64
import json
import sys
from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from mule_pipeline_server import MulePipelineServer
from support import wait_until_loaded

from model_server_sdk import create_app, media

PNG = base64.b64encode(media.encode_png(4, 4, lambda x, y: (x, y, 0))).decode()
VIEWS = ("front", "left", "back", "right")

# Stands in for scripts/pipeline.py: records its arguments and writes final_<faces>.glb.
FAKE_PIPELINE = """
import json, sys
from pathlib import Path
src, out = Path(sys.argv[1]), Path(sys.argv[2])
args = sys.argv[3:]
if args[args.index("--faces") + 1] == "113":
    print("shape exploded")
    sys.exit("four-view shape failed")
out.mkdir(parents=True, exist_ok=True)
views = sorted(p.name for p in src.iterdir())
(out / "args.json").write_text(json.dumps({"views": views, "args": args}))
faces = args[args.index("--faces") + 1]
(out / f"final_{faces}.glb").write_bytes(b"glTF" + args[args.index("--seed") + 1].encode())
(out / "timings.md").write_text("| total | 1 min |")
"""


@pytest.fixture
def runs(tmp_path: Path) -> Path:
    return tmp_path / "runs"


@pytest.fixture
def client(tmp_path: Path, runs: Path) -> Generator[TestClient]:
    script = tmp_path / "pipeline.py"
    script.write_text(FAKE_PIPELINE)
    server = MulePipelineServer(command=[sys.executable, str(script)], runs_dir=runs)
    with TestClient(create_app(server)) as client:
        assert wait_until_loaded(client) == "ready"
        yield client


def body(**params: object) -> dict[str, object]:
    return {
        "task": "views-to-3d",
        "inputs": [{"role": view, "mime": "image/png", "data_b64": PNG} for view in VIEWS],
        "params": params,
        "seed": 7,
    }


def test_declares_four_required_views(client: TestClient) -> None:
    (task,) = client.get("/v1/info").json()["tasks"]
    assert task["task"] == "views-to-3d"
    assert [(spec["role"], spec["required"]) for spec in task["inputs"]] == [
        (view, True) for view in VIEWS
    ]
    assert task["output_mime"] == ["model/gltf-binary"]


def test_runs_the_pipeline_on_the_views_and_returns_the_final_mesh(
    client: TestClient, runs: Path
) -> None:
    response = client.post("/v1/generate", json=body(faces=3000, refine=True))
    assert response.status_code == 200, response.text
    (output,) = response.json()["outputs"]
    assert base64.b64decode(output["data_b64"]) == b"glTF7"
    run = Path(output["meta"]["run_dir"])
    assert run.parent == runs
    recorded = json.loads((run / "args.json").read_text())
    assert recorded["views"] == sorted(f"ref_{view}.png" for view in VIEWS)
    assert recorded["args"][:4] == ["--faces", "3000", "--seed", "7"]
    assert "--refine" in recorded["args"]
    assert "--paint" not in recorded["args"]


def test_each_seed_gets_its_own_run(client: TestClient) -> None:
    response = client.post("/v1/generate", json=body() | {"count": 2})
    assert response.status_code == 200, response.text
    outputs = response.json()["outputs"]
    assert [base64.b64decode(o["data_b64"]) for o in outputs] == [b"glTF7", b"glTF8"]
    assert outputs[0]["meta"]["run_dir"] != outputs[1]["meta"]["run_dir"]


def test_a_failed_run_reports_the_log_tail(client: TestClient) -> None:
    response = client.post("/v1/generate", json=body(faces=113))
    assert response.status_code == 500
    message = response.json()["error"]["message"]
    assert "four-view shape failed" in message
