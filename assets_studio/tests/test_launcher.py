"""The launcher end to end: a fake studio over HTTP and a fake `just` on PATH.

LAUNCHER_CMD overrides the command under test (default: the release binary
built in launcher/).
"""

import contextlib
import json
import os
import re
import shlex
import signal
import stat
import subprocess
import threading
import time
from collections.abc import Callable, Generator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
BINARY = ROOT / "launcher" / "target" / "release" / "assets-launcher"
IDLE_S = 3.0
SWITCH_S = 0.4
BACKOFF_S = 2.0
EXIT_GPU_BROKEN = 75

FAKE_JUST = """#!/bin/bash
# just --justfile <file> <recipe>
recipe=$3
echo "start $recipe" >> "$FAKE_DIR/log"
trap 'echo "stop $recipe" >> "$FAKE_DIR/log"; exit 0' INT TERM
while [ ! -f "$FAKE_DIR/exit_$recipe" ]; do sleep 0.05 & wait $!; done
exit "$(cat "$FAKE_DIR/exit_$recipe")"
"""


class Studio:
    def __init__(self) -> None:
        self.jobs: list[dict[str, Any]] = []
        self.states: dict[str, str] = {}
        studio = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                if self.path.startswith("/api/jobs"):
                    body = studio.jobs
                else:
                    body = [{"id": k, "state": v} for k, v in studio.states.items()]
                data = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                pass

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.http.server_port}"

    def set_jobs(self, *jobs: tuple[str, str, str, str | None]) -> None:
        """Each job: (id, server, status, depends on job id)."""
        self.jobs = [
            {
                "id": id,
                "server": server,
                "status": status,
                "created_at": id,
                "dependencies": {"in": {"job_id": dep, "output_index": 0}} if dep else {},
            }
            for id, server, status, dep in jobs
        ]


class Env:
    def __init__(self, tmp: Path, studio: Studio) -> None:
        self.dir = tmp / "fake"
        self.dir.mkdir()
        bin_dir = tmp / "bin"
        bin_dir.mkdir()
        just = bin_dir / "just"
        just.write_text(FAKE_JUST)
        just.chmod(just.stat().st_mode | stat.S_IEXEC)
        self.cache = tmp / "cache"
        self.pids = self.cache / "assets-studio" / "launcher"
        self.studio = studio
        self.env = {
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "FAKE_DIR": str(self.dir),
            "XDG_CACHE_HOME": str(self.cache),
            "LAUNCHER_POLL_S": "0.1",
            "LAUNCHER_IDLE_S": str(IDLE_S),
            "LAUNCHER_SWITCH_S": str(SWITCH_S),
            "LAUNCHER_BACKOFF_S": str(BACKOFF_S),
        }
        self.processes: list[subprocess.Popen[bytes]] = []

    def launch(self) -> subprocess.Popen[bytes]:
        command = shlex.split(os.environ.get("LAUNCHER_CMD", str(BINARY)))
        process = subprocess.Popen(
            [*command, "--studio", self.studio.url],
            cwd=ROOT,
            env=self.env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self.processes.append(process)
        return process

    def log(self) -> list[str]:
        path = self.dir / "log"
        return path.read_text().split("\n")[:-1] if path.exists() else []

    def wait_for(self, check: Callable[[], bool], seconds: float = 8.0) -> bool:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if check():
                return True
            time.sleep(0.05)
        return False

    def wait_log(self, line: str, seconds: float = 8.0) -> bool:
        return self.wait_for(lambda: line in self.log(), seconds)

    def finish(self, process: subprocess.Popen[bytes]) -> None:
        process.send_signal(signal.SIGTERM)
        process.wait(10)


@pytest.fixture
def env(tmp_path: Path) -> Generator[Env]:
    studio = Studio()
    e = Env(tmp_path, studio)
    yield e
    for process in e.processes:
        if process.poll() is None:
            process.kill()
    for pid_file in list(e.pids.glob("*.pid")):
        with contextlib.suppress(ProcessLookupError, ValueError):
            os.killpg(int(pid_file.read_text()), signal.SIGKILL)
    (e.dir / "exit_hunyuan3d21").write_text("0")
    (e.dir / "exit_stable_audio").write_text("0")
    time.sleep(0.2)
    studio.http.shutdown()


def test_starts_the_server_of_the_oldest_ready_job_and_respects_dependencies(env: Env) -> None:
    # "1" is older but waits on "2"; so "2" decides.
    env.studio.set_jobs(("1", "sound", "queued", "2"), ("2", "hunyuan3d21", "queued", None))
    launcher = env.launch()
    assert env.wait_log("start hunyuan3d21")
    time.sleep(0.5)
    assert env.log() == ["start hunyuan3d21"]
    env.finish(launcher)


def test_stops_after_idle_and_not_before(env: Env) -> None:
    env.studio.set_jobs(("1", "hunyuan3d21", "queued", None))
    launcher = env.launch()
    assert env.wait_log("start hunyuan3d21")
    env.studio.set_jobs()
    began = time.monotonic()
    assert env.wait_log("stop hunyuan3d21", IDLE_S + 4)
    assert time.monotonic() - began >= IDLE_S - 0.5
    env.finish(launcher)


def test_switches_soon_when_another_server_has_ready_jobs(env: Env) -> None:
    env.studio.set_jobs(("1", "hunyuan3d21", "queued", None))
    launcher = env.launch()
    assert env.wait_log("start hunyuan3d21")
    env.studio.set_jobs(("2", "sound", "queued", None))
    began = time.monotonic()
    assert env.wait_log("start stable_audio", IDLE_S)
    assert time.monotonic() - began < IDLE_S
    assert env.log() == ["start hunyuan3d21", "stop hunyuan3d21", "start stable_audio"]
    env.finish(launcher)


def test_a_crashed_server_is_not_restarted_during_the_backoff(env: Env) -> None:
    env.studio.set_jobs(("1", "hunyuan3d21", "queued", None))
    launcher = env.launch()
    assert env.wait_log("start hunyuan3d21")
    (env.dir / "exit_hunyuan3d21").write_text("1")
    time.sleep(BACKOFF_S - 0.8)
    assert env.log() == ["start hunyuan3d21"]
    (env.dir / "exit_hunyuan3d21").unlink()
    assert env.wait_for(lambda: env.log().count("start hunyuan3d21") == 2, BACKOFF_S + 3)
    env.finish(launcher)


def test_a_server_with_a_broken_gpu_state_is_restarted_at_once(env: Env) -> None:
    env.studio.set_jobs(("1", "hunyuan3d21", "queued", None))
    launcher = env.launch()
    assert env.wait_log("start hunyuan3d21")
    (env.dir / "exit_hunyuan3d21").write_text(str(EXIT_GPU_BROKEN))
    assert env.wait_for(lambda: env.log().count("start hunyuan3d21") >= 2, BACKOFF_S - 0.5)
    (env.dir / "exit_hunyuan3d21").unlink()
    env.finish(launcher)


def test_a_busy_server_survives_the_launcher_and_the_next_one_takes_it_over(env: Env) -> None:
    env.studio.set_jobs(("1", "hunyuan3d21", "queued", None))
    first = env.launch()
    assert env.wait_log("start hunyuan3d21")
    env.studio.set_jobs(("1", "hunyuan3d21", "running", None))
    env.studio.states["hunyuan3d21"] = "busy"
    assert env.wait_for(lambda: first.poll() is None)
    time.sleep(0.4)
    env.finish(first)
    assert (env.pids / "hunyuan3d21.pid").exists()
    assert env.log() == ["start hunyuan3d21"]

    second = env.launch()
    assert env.wait_for(lambda: not (env.pids / "hunyuan3d21.pid").exists())
    time.sleep(0.5)
    assert env.log() == ["start hunyuan3d21"]
    # Managed again: it stops once its job is done and the idle time has passed.
    env.studio.set_jobs()
    assert env.wait_log("stop hunyuan3d21", IDLE_S + 4)
    env.finish(second)


def test_an_idle_server_is_stopped_when_the_launcher_exits(env: Env) -> None:
    env.studio.set_jobs(("1", "hunyuan3d21", "queued", None))
    launcher = env.launch()
    assert env.wait_log("start hunyuan3d21")
    env.finish(launcher)
    assert env.wait_log("stop hunyuan3d21")
    assert not list(env.pids.glob("*.pid"))


def test_every_recipe_exists_in_the_model_servers_justfile() -> None:
    source = (ROOT / "launcher" / "src" / "main.rs").read_text()
    table = source.split("const RECIPES")[1].split("];")[0]
    recipes = re.findall(r'\("[^"]+",\s*"([^"]+)"\)', table)
    assert recipes
    justfile = (ROOT / "model_servers" / "justfile").read_text()
    for recipe in recipes:
        assert f"\n{recipe} *args:" in justfile, recipe
