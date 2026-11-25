"""Bubblewrap isolation and bounded worker lifecycle, retaining partial scores."""

import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import time
import json

CAD_PYTHON = "/root/miniconda/envs/cadquery2crs/bin/python"
WORKER = (
    Path(__file__).resolve().parents[1]
    / "cadquery_baseline/execution/execute_worker.py"
)
GEOMETRY = Path(__file__).with_name("geometry")
WORKER_MOUNT = "/cadquery_baseline/execution/execute_worker.py"


def command(python, scratch, inputs, arguments):
    env_root = Path(python).resolve().parents[1]
    cmd = [
        "bwrap",
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--cap-drop",
        "ALL",
        "--clearenv",
        "--ro-bind",
        str(env_root),
        str(env_root),
        "--ro-bind",
        "/usr/lib",
        "/usr/lib",
        "--ro-bind",
        "/usr/lib64",
        "/usr/lib64",
        "--symlink",
        "usr/lib",
        "/lib",
        "--symlink",
        "usr/lib64",
        "/lib64",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--dir",
        "/input",
        "--ro-bind",
        str(WORKER),
        WORKER_MOUNT,
        "--ro-bind",
        str(GEOMETRY),
        "/cad_evaluation/geometry",
        "--bind",
        str(scratch),
        "/output",
        "--chdir",
        "/output",
    ]
    for name, path in inputs.items():
        cmd += ["--ro-bind", str(Path(path).resolve()), "/input/" + name]
    for name, value in {
        "HOME": "/tmp",
        "TMPDIR": "/tmp",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }.items():
        cmd += ["--setenv", name, value]
    return cmd + ["--", str(Path(python).resolve()), "-I", WORKER_MOUNT, *arguments]


def run(
    inputs,
    arguments,
    directory,
    python=CAD_PYTHON,
    timeout=60,
    memory_gb=6,
    cpu_seconds=45,
    occ_threads=1,
):
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="cad-eval-") as temp:
        cmd = command(
            python,
            temp,
            inputs,
            [
                "--output",
                "/output/result.json",
                "--cpu-seconds",
                str(cpu_seconds),
                "--memory-gb",
                str(memory_gb),
                "--occ-threads",
                str(occ_threads),
                *arguments,
            ],
        )
        with (directory / "console.log").open("wb") as log:
            proc = subprocess.Popen(
                cmd,
                stdout=log,
                stderr=subprocess.STDOUT,
                env={"PATH": "/usr/bin:/bin"},
                start_new_session=True,
            )
            timed_out = False
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                timed_out = True
        root = Path(temp)
        result = (
            json.loads((root / "result.json").read_text())
            if (root / "result.json").is_file()
            else {
                "executed": False,
                "valid_brep": False,
                "failure_reason": "isolated worker exited without result",
            }
        )
        for name in ("result.json", "result.step"):
            file = root / name
            if file.is_file() and not file.is_symlink():
                shutil.copyfile(file, directory / name)
        result.update(
            seconds=time.monotonic() - start,
            returncode=proc.returncode,
            isolation="bubblewrap",
        )
        if timed_out:
            result["failure_reason"] = "worker timeout"
            result["timed_out"] = True
        elif proc.returncode and not result.get("failure_reason"):
            result["failure_reason"] = "isolated worker exited without complete result"
        return result


def preflight(python=CAD_PYTHON):
    """Probe isolation outside generated-code AST restrictions, including denied host paths."""
    with tempfile.TemporaryDirectory(prefix="cad-sandbox-probe-") as temp:
        code = """import os, socket, pathlib, cadquery
assert not os.environ.get("OPENAI_API_KEY")
assert not pathlib.Path("/mnt/afs").exists()
assert not pathlib.Path("/mnt/aoss").exists()
assert not pathlib.Path("/root/.codex").exists()
assert not pathlib.Path("/run").exists()
try:
 s=socket.create_connection(("1.1.1.1",443), timeout=0.2)
except OSError:
 pass
else:
 raise RuntimeError("network reachable")
print("isolated-runtime-ok", cadquery.__version__)
"""
        cmd = command(python, temp, {}, [])
        cmd = cmd[:-1] + ["-c", code]  # replace the worker script, retaining python -I
        result = subprocess.run(
            cmd,
            env={"PATH": "/usr/bin:/bin"},
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode:
            raise RuntimeError("OS isolation unavailable: " + result.stderr[-2000:])
        return result.stdout.strip()
