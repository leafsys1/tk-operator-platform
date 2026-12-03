import fcntl
import json
import os
import time
from pathlib import Path

import docker
from docker.errors import APIError, NotFound

from . import store

HOST_STATE = Path(os.environ["TOOLCHAIN_HOST_STATE"])
IMAGE = os.environ["TOOLCHAIN_IMAGE"]
REMOTE_ROOT = os.environ.get("TOOLCHAIN_REMOTE_ROOT", "/data/toolchain/jobs")
MAX_JOBS = int(os.environ.get("TOOLCHAIN_WORKERS", "2"))


def directory(job_id):
    return store.JOBS / job_id


def name(job_id):
    return f"tk-job-{job_id}"


def worker(docker_client, row):
    job_id = row["id"]
    if row["status"] in ("running", "cancelling") and not (directory(job_id) / "input.json").is_file():
        raise RuntimeError(f"任务 {job_id} 缺少执行快照")
    try:
        return docker_client.containers.get(name(job_id))
    except NotFound:
        return None


def claim(c, row):
    job_id = row["id"]
    root = directory(job_id)
    root.mkdir(mode=0o700, exist_ok=True)
    output = root / "output"
    output.mkdir(mode=0o700, exist_ok=True)
    if row["kind"] == "cleanup" and (output / "result.json").exists():
        (output / "result.json").unlink()
    data = store.decrypt(c, row["secret"])
    store.atomic_json(root / "input.json", {
        **data, "id": job_id, "kind": row["kind"], "tool": row["tool"], "task": row["task"],
        "deadline": row["deadline"], "remote_root": REMOTE_ROOT,
    })
    c.execute("UPDATE jobs SET status='running' WHERE id=?", (job_id,))


def create(docker_client, job_id):
    root = HOST_STATE / "jobs" / job_id
    container = docker_client.containers.create(
        IMAGE, command=["python", "-m", "control.worker"], name=name(job_id), init=True,
        labels={"io.tiankuan.toolchain.worker": "1"},
        read_only=True, security_opt=["no-new-privileges:true"], cap_drop=["ALL"],
        cap_add=["CHOWN", "KILL", "SETUID", "SETGID"], pids_limit=256, mem_limit="1536m", nano_cpus=2_000_000_000,
        tmpfs={"/work": "rw,exec,nosuid,nodev,mode=0755,size=256m", "/tmp": "rw,nosuid,nodev,size=64m"},
        volumes={
            str(root / "input.json"): {"bind": "/job/input.json", "mode": "ro"},
            str(root / "output"): {"bind": "/job/output", "mode": "rw"},
        },
        log_config=docker.types.LogConfig(type="local", config={"max-size": "1m", "max-file": "2"}),
    )
    container.start()
    return container


def settle(row, container):
    job_id = row["id"]
    root = directory(job_id)
    result_path = root / "output" / "result.json"
    if result_path.is_file():
        result = json.loads(result_path.read_text())
    elif (root / "output" / "touched.json").exists():
        result = {"status": "cleanup-required", "message": "任务进程中断，远端清理未确认"}
    else:
        result = {"status": "cancelled" if row["status"] == "cancelling" else "failed",
                  "message": "任务进程结束且未记录远端容器"}
    if container:
        container.remove()
    with store.db(True) as c:
        if result["status"] == "cleanup-required":
            c.execute("UPDATE jobs SET status=?, message=? WHERE id=?", (result["status"], result["message"], job_id))
        else:
            store.finish(c, job_id, result["status"], result["message"])
    (root / "input.json").unlink(missing_ok=True)


def tick(docker_client):
    with store.db(True) as c:
        now = int(time.time())
        pending = list(c.execute("SELECT * FROM jobs WHERE status IN ('running','cancelling')"))
        queued = list(c.execute("SELECT * FROM jobs WHERE status='queued' ORDER BY created,id"))
        available = max(0, MAX_JOBS - len(pending))
        license_info = store.license_info(c)
        for row in queued:
            if row["kind"] == "run" and license_info["state"] != "licensed":
                store.finish(c, row["id"], "failed", "License 已失效，未启动任务")
            elif row["deadline"] <= now and row["kind"] != "cleanup":
                store.finish(c, row["id"], "failed", "排队超时")
            elif available:
                claim(c, row)
                pending.append(dict(row) | {"status": "running"})
                available -= 1
    for row in pending:
        try:
            job_id = row["id"]
            container = worker(docker_client, row)
            if container is None:
                output = directory(job_id) / "output"
                if (output / "result.json").exists() or (
                    (output / "touched.json").exists() and row["kind"] != "cleanup"
                ) or row["status"] == "cancelling" or now > row["deadline"]:
                    settle(row, None)
                else:
                    create(docker_client, job_id)
            elif container.status == "created" and row["status"] != "cancelling":
                container.start()
            elif container.status in ("created", "exited", "dead"):
                settle(row, container)
            elif row["status"] == "cancelling" or now > row["deadline"] + 60:
                container.stop(timeout=65)
        except (APIError, OSError, RuntimeError) as exc:
            print(f"{row['id']} runner: {type(exc).__name__}: {exc}", flush=True)


def main():
    os.umask(0o077)
    if not HOST_STATE.is_absolute() or not REMOTE_ROOT.startswith("/") or any(
        x in REMOTE_ROOT for x in (":", ",", "\n")
    ):
        raise ValueError("invalid runtime paths")
    with (store.STATE / "runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        client = docker.from_env(timeout=85)
        while True:
            tick(client)
            time.sleep(1.5)


if __name__ == "__main__":
    main()
