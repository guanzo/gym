#!/usr/bin/env python3
"""Rent a RunPod GPU pod that mirrors the local pipeline, run commands on it, stop it.

  pod.py up [--gpu "NVIDIA A40,..."] [--secure]   start a pod, wait for SSH and the R2 env pull
  pod.py ssh [cmd...]                          shell or one command on the running pod
  pod.py push <local> <remote> / pull <remote> <local>
  pod.py code                                  re-push the fork's code to the pod
  pod.py status | down

Envs and weights live in Cloudflare R2 (guanzo/runpod/), not on a RunPod volume: pulling them at start
costs a few minutes but saves the monthly volume fee.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
STATE = Path.home() / ".cache/assets-studio/runpod_pod.json"
IMAGE = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"
SSH_KEY = Path.home() / ".ssh/id_ed25519"
API = "https://rest.runpod.io/v1"


def secret(name: str) -> str:
    if os.environ.get(name):
        return os.environ[name]
    # Mule's .env first: secrets.env holds an older R2 key pair.
    for path in (Path("/mnt/c/Users/Eric/workspace/mule/.env"), Path.home() / ".config/secrets.env"):
        if path.exists():
            for line in path.read_text().splitlines():
                line = line.strip().removeprefix("export ")
                if line.startswith(name + "="):
                    return line.split("=", 1)[1].strip().strip("\"'")
    sys.exit(f"missing secret {name}")


def api(method: str, path: str, body: dict | None = None) -> dict:
    req = urllib.request.Request(
        API + path,
        method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Authorization": f"Bearer {secret('RUNPOD_API_KEY')}", "Content-Type": "application/json",
                 "User-Agent": "assets-studio-pod/1.0"},  # Cloudflare 1010s urllib's default
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            raw = r.read()
    except urllib.error.HTTPError as e:
        sys.exit(f"RunPod {method} {path}: {e.code} {e.read().decode()[:500]}")
    return json.loads(raw) if raw else {}


def load() -> dict:
    if not STATE.exists():
        sys.exit("no pod; run `pod.py up`")
    return json.loads(STATE.read_text())


def ssh_base(st: dict) -> list[str]:
    return ["ssh", "-i", str(SSH_KEY), "-p", str(st["port"]), "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null", "-o", "LogLevel=ERROR", "-o", "ServerAliveInterval=30",
            f"root@{st['ip']}"]


def cmd_up(args: argparse.Namespace) -> None:
    if STATE.exists():
        sys.exit(f"pod already recorded in {STATE}; `pod.py down` first")
    body = {
        "name": "assets-studio",
        "imageName": IMAGE,
        "gpuTypeIds": args.gpu.split(","),
        "gpuTypePriority": "custom",
        "gpuCount": 1,
        "cloudType": "SECURE" if args.secure else "COMMUNITY",
        "containerDiskInGb": args.disk,
        "volumeInGb": 0,
        "ports": ["22/tcp"],
        "supportPublicIp": True,
        # No allowedCudaVersions: any filter left no community stock. The paint lock's torch cu129 runs on 12.4+
        # drivers through CUDA 12 minor-version compatibility (prebuilt SASS, no PTX JIT).
        "env": {
            "PUBLIC_KEY": SSH_KEY.with_suffix(".pub").read_text().strip(),
            "R2_ACCESS_KEY_ID": secret("R2_ACCESS_KEY_ID"),
            "R2_SECRET_ACCESS_KEY": secret("R2_SECRET_ACCESS_KEY"),
        },
    }
    pod = api("POST", "/pods", body)
    pid = pod["id"]
    STATE.parent.mkdir(parents=True, exist_ok=True)
    gpu = (pod.get("machine") or {}).get("gpuTypeId") or args.gpu
    STATE.write_text(json.dumps({"id": pid, "gpu": gpu, "started": time.time()}))
    print(f"pod {pid} ({gpu}, ${pod.get('costPerHr', '?')}/hr); waiting for SSH", flush=True)
    for _ in range(120):
        info = api("GET", f"/pods/{pid}")
        port = (info.get("portMappings") or {}).get("22")
        if info.get("publicIp") and port:
            st = {**json.loads(STATE.read_text()), "ip": info["publicIp"], "port": port,
                  "cost": info.get("costPerHr")}
            STATE.write_text(json.dumps(st))
            if subprocess.run(ssh_base(st) + ["-o", "ConnectTimeout=10", "true"]).returncode == 0:
                break
        time.sleep(5)
    else:
        sys.exit("pod never came up; check the RunPod console, then `pod.py down`")
    st = load()
    subprocess.run(["scp", "-q", "-i", str(SSH_KEY), "-P", str(st["port"]), "-o", "StrictHostKeyChecking=no",
                    "-o", "UserKnownHostsFile=/dev/null", "-o", "LogLevel=ERROR", "-r",
                    str(HERE / "remote"), f"root@{st['ip']}:/opt/"], check=True)
    push_code(st)
    if not args.bare:
        subprocess.run(ssh_base(st) + ["bash /opt/remote/bootstrap.sh"], check=True)
    print(f"ready: {st['ip']}:{st['port']}")


def push_code(st: dict) -> None:
    """The fork's tracked and new files (not ignored) to ~/workspace/gym/assets_studio, as at home."""
    studio = HERE.parent
    files = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "-z", "."], cwd=studio,
                           capture_output=True, check=True).stdout
    tar = subprocess.Popen(["tar", "-c", "--null", "-T", "-", "--ignore-failed-read"], cwd=studio,
                           stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    ssh = subprocess.Popen(ssh_base(st) + ["rm -rf /root/workspace/gym/assets_studio && "
                                           "mkdir -p /root/workspace/gym/assets_studio && "
                                           "tar -x -C /root/workspace/gym/assets_studio"], stdin=tar.stdout)
    tar.stdin.write(files); tar.stdin.close(); tar.stdout.close()
    if ssh.wait() or tar.wait():
        sys.exit("code push failed")


def cmd_code(_: argparse.Namespace) -> None:
    push_code(load())


def cmd_ssh(args: argparse.Namespace) -> None:
    st = load()
    cmd = ssh_base(st) + ([" ".join(args.cmd)] if args.cmd else [])
    sys.exit(subprocess.run(cmd).returncode)


def scp(src: str, dst: str) -> None:
    st = load()
    subprocess.run(["scp", "-q", "-i", str(SSH_KEY), "-P", str(st["port"]), "-o", "StrictHostKeyChecking=no",
                    "-o", "UserKnownHostsFile=/dev/null", "-o", "LogLevel=ERROR", "-r", src, dst], check=True)


def cmd_push(args: argparse.Namespace) -> None:
    st = load()
    scp(args.local, f"root@{st['ip']}:{args.remote}")


def cmd_pull(args: argparse.Namespace) -> None:
    st = load()
    scp(f"root@{st['ip']}:{args.remote}", args.local)


def cmd_status(_: argparse.Namespace) -> None:
    st = load()
    info = api("GET", f"/pods/{st['id']}")
    hours = (time.time() - st["started"]) / 3600
    print(f"{st['id']} {info.get('desiredStatus')} {st['gpu']} ${info.get('costPerHr')}/hr, up {hours:.2f} h "
          f"(~${hours * float(info.get('costPerHr') or 0):.2f})")


def cmd_down(_: argparse.Namespace) -> None:
    st = load()
    api("DELETE", f"/pods/{st['id']}")
    hours = (time.time() - st["started"]) / 3600
    STATE.unlink()
    print(f"terminated {st['id']} after {hours:.2f} h (~${hours * float(st.get('cost') or 0):.2f})")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd_name", required=True)
    up = sub.add_parser("up")
    # Comma list tried in order; community stock comes and goes.
    up.add_argument("--gpu", default="NVIDIA A40,NVIDIA RTX A6000,NVIDIA RTX A5000,NVIDIA GeForce RTX 3090")
    up.add_argument("--secure", action="store_true")
    up.add_argument("--disk", type=int, default=150)
    up.add_argument("--bare", action="store_true", help="skip the R2 env pull (for building envs)")
    up.set_defaults(fn=cmd_up)
    s = sub.add_parser("ssh")
    s.add_argument("cmd", nargs=argparse.REMAINDER)
    s.set_defaults(fn=cmd_ssh)
    for name, fn, a, b in (("push", cmd_push, "local", "remote"), ("pull", cmd_pull, "remote", "local")):
        q = sub.add_parser(name)
        q.add_argument(a)
        q.add_argument(b)
        q.set_defaults(fn=fn)
    sub.add_parser("code", help="re-push the fork's code").set_defaults(fn=cmd_code)
    sub.add_parser("status").set_defaults(fn=cmd_status)
    sub.add_parser("down").set_defaults(fn=cmd_down)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
