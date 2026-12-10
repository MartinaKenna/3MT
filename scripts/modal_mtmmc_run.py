"""Run threemt's full MTMMC pipeline (16 cameras + matcher + tuple-center) on a
dedicated Modal GPU, for when moro232's shared GPU doesn't have enough free
memory for MTMMC's 16-camera footprint (docs/research_log.md D116).

Just runs the project's own scripts/run_native.sh inside a Modal container,
with uv.lock pinning the same dependency versions as the cluster.

Usage (from francesco-integration/ on moro232, Modal already authenticated):
    modal run scripts/modal_mtmmc_run.py
"""

import modal

app = modal.App("mtmmc-run")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0", "libxcb1", "libxext6", "libsm6", "curl", "git")
    .pip_install("uv")
    # src/ needs to exist before `uv sync`, since pyproject.toml installs it as a
    # local package -- otherwise uv only installs the dependencies and `import
    # arch2` fails at runtime.
    .add_local_file("pyproject.toml", remote_path="/project/pyproject.toml", copy=True)
    .add_local_file("uv.lock", remote_path="/project/uv.lock", copy=True)
    .add_local_dir("src", remote_path="/project/src", copy=True)
    .run_commands(
        "cd /project && uv sync --frozen",
        # uv.lock still pins boxmot==25.0.0; the cluster's real .venv is on 26.0.0,
        # which renamed the module arch2.camera.tracker imports. Match the cluster.
        "cd /project && uv pip install boxmot==26.0.0",
    )
    .add_local_dir("scripts", remote_path="/project/scripts")
    # Only test/ is needed at runtime (no --train flag passed below), skip train/
    # to save most of the upload.
    .add_local_dir("data/mtmmc16_common/test", remote_path="/project/data/mtmmc16_common/test")
    .add_local_file(".env.mtmmc", remote_path="/project/.env.mtmmc")
    .add_local_file("models/yolo_ft_mtmmc_fullbudget.pt", remote_path="/project/models/yolo_ft_mtmmc_fullbudget.pt")
    .add_local_file("models/osnet_x0_25_mtmmc16.pt", remote_path="/project/models/osnet_x0_25_mtmmc16.pt")
    .add_local_file("models/solider_swin_tiny_msmt17.pth", remote_path="/project/models/solider_swin_tiny_msmt17.pth")
    .add_local_file("models/calibration_mtmmc_ftosnet_center.json", remote_path="/project/models/calibration_mtmmc_ftosnet_center.json")
    .add_local_file("models/calibration_mtmmc_ftosnet_matcher.json", remote_path="/project/models/calibration_mtmmc_ftosnet_matcher.json")
)


@app.function(image=image, gpu="A10G", timeout=3 * 3600)
def run_mtmmc():
    import os
    import subprocess
    import threading
    import time

    subprocess.run(["cp", ".env.mtmmc", ".env"], cwd="/project", check=True)
    env = dict(os.environ, PATH="/project/.venv/bin:" + os.environ.get("PATH", ""))
    # Stream output instead of buffering it, so a timeout doesn't lose everything
    # printed so far. -x traces run_native.sh itself: its own health-check loop
    # ("until curl ... do sleep 1") has no timeout, so a silently-crashed service
    # just hangs forever with nothing on stdout otherwise.
    proc = subprocess.Popen(
        ["bash", "-x", "scripts/run_native.sh", "--timeout", "5400"],
        cwd="/project", env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    )

    # The services log to output/run.log, not to run_native.sh's own stdout, so
    # only dump+kill if tuple-center's health check hasn't cleared in 180s. Past
    # that point (matcher started) the run is left alone up to the full timeout.
    lines = []
    started_matcher = threading.Event()

    def watchdog():
        if started_matcher.wait(timeout=180):
            return
        if proc.poll() is None:
            print("\nWATCHDOG: tuple-center health check still not up after 180s -- "
                  "dumping output/run.log:", flush=True)
            try:
                with open("/project/output/run.log") as f:
                    print(f.read(), flush=True)
            except FileNotFoundError:
                print("WATCHDOG: output/run.log does not exist yet.", flush=True)
            print("WATCHDOG: killing the run.", flush=True)
            proc.kill()

    threading.Thread(target=watchdog, daemon=True).start()

    for line in proc.stdout:
        print(line, end="", flush=True)
        lines.append(line)
        if "+ service matcher" in line:
            started_matcher.set()
    returncode = proc.wait()
    log = "".join(lines)

    archive_path = "/tmp/mtmmc_output.tar.gz"
    subprocess.run(["tar", "-czf", archive_path, "output"], cwd="/project", check=True)
    with open(archive_path, "rb") as f:
        archive_bytes = f.read()

    return returncode, log, archive_bytes


@app.local_entrypoint()
def main():
    returncode, log, archive_bytes = run_mtmmc.remote()
    print(log)
    print(f"run_native.sh exit code: {returncode}")
    out_path = "modal_mtmmc_output.tar.gz"
    with open(out_path, "wb") as f:
        f.write(archive_bytes)
    print(f"Saved output archive to {out_path}")
