import fcntl
import json
import os
import time
from pathlib import Path

import docker
from docker.errors import APIError, NotFound

from . import job_failure, reproduction, store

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
    if row["kind"] == "cleanup":
        current = output / "result.json"
        original = output / "original-result.json"
        if not original.exists():
            prior = json.loads(current.read_text()) if current.is_file() else {
                "status": "cleanup-required", "message": row["message"] or "旧任务未保存原始失败原因"
            }
            log = output / "log"
            if not prior.get("failure") and log.is_file():
                with log.open("rb") as file:
                    reason = job_failure.legacy_reason(file.read(2*1024*1024).decode(errors="replace"), prior["message"])
                if reason:
                    prior["failure"] = reason
            store.atomic_json(original, prior)
        current.unlink(missing_ok=True)
    data = store.decrypt(c, row["secret"])
    if data.get("subject") and row["kind"] == "run":
        recipe_key = reproduction.key(row["username"], data, row["tool"], row["task"])
        data["recipe_key"] = recipe_key
        saved = store.STATE / "recipes" / (recipe_key + ".json")
        if saved.is_file():
            data["recipe"] = json.loads(saved.read_text())
        elif data.get("allow_archive") and row["tool"] == "model":
            data["recipe"] = reproduction.historical(data["subject"], Path("/legacy-data/model/_delivery"))
    data["models_root"] = os.environ.get("TOOLCHAIN_MODEL_ROOT", REMOTE_ROOT + "/models")
    try:
        data["image_catalog"] = json.loads(os.environ.get("TOOLCHAIN_IMAGE_CATALOG") or "{}")
        if not isinstance(data["image_catalog"], dict):
            raise ValueError
    except ValueError:
        store.finish(c, job_id, "failed", "部署镜像目录 JSON 无效")
        return False
    store.atomic_json(root / "input.json", {
        **data, "id": job_id, "kind": row["kind"], "tool": row["tool"], "task": row["task"],
        "deadline": row["deadline"], "remote_root": REMOTE_ROOT,
    })
    c.execute("UPDATE jobs SET status='running' WHERE id=?", (job_id,))
    return True


def create(docker_client, job_id):
    root = HOST_STATE / "jobs" / job_id
    bindings = {
        str(root / "input.json"): {"bind": "/job/input.json", "mode": "ro"},
        str(root / "output"): {"bind": "/job/output", "mode": "rw"},
    }
    if (store.STATE / "operator-workflow").is_dir():
        bindings[str(HOST_STATE / "operator-workflow")] = {"bind": "/workflow", "mode": "ro"}
    container = docker_client.containers.create(
        IMAGE, command=["python", "-m", "control.worker"], name=name(job_id), init=True,
        labels={"io.tiankuan.toolchain.worker": "1"},
        read_only=True, security_opt=["no-new-privileges:true"], cap_drop=["ALL"],
        cap_add=["CHOWN", "KILL", "SETUID", "SETGID"], pids_limit=256, mem_limit="2304m", nano_cpus=2_000_000_000,
        tmpfs={"/work": "rw,exec,nosuid,nodev,mode=0755,size=768m", "/tmp": "rw,nosuid,nodev,size=128m"},
        volumes=bindings,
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
    if not result_path.is_file():
        if container:
            state = container.attrs.get("State", {})
            if state.get("OOMKilled"):
                result["message"] = "任务容器触发内存上限（OOMKilled）"
            elif state.get("Error"):
                result["message"] = "任务容器异常 · " + job_failure.diagnostic(state["Error"])
            elif state.get("ExitCode"):
                result["message"] = "任务容器异常退出 · 退出码 " + str(state["ExitCode"])
        if row["status"] != "cancelling":
            result["failure"] = result["message"]
        store.atomic_json(result_path, result)
        if result.get("failure"):
            with (result_path.parent / "log").open("a", encoding="utf-8") as log:
                event = store.encode({"type":"toolchain_failure","message":result["failure"]})
                log.write(f"@{time.time_ns() // 1_000_000} {event}\n")
    if row["kind"] == "cleanup":
        original = result_path.with_name("original-result.json")
        result = job_failure.after_cleanup(json.loads(original.read_text()) if original.is_file() else None, result)
        # Keep the original worker outcome for subsequent cleanup attempts.
        store.atomic_json(result_path, result)
    recipe = None
    recipe_file = root / "output" / "recipe.json"
    if result["status"] == "succeeded" and recipe_file.is_file():
        recipe = json.loads(recipe_file.read_text())
        dest = store.STATE / "recipes"
        dest.mkdir(exist_ok=True, mode=0o700)
        store.atomic_json(dest / (recipe["key"] + ".json"), recipe)
    if container:
        container.remove()
    with store.db(True) as c:
        if recipe is not None:
            c.execute("INSERT OR REPLACE INTO packages VALUES (?, ?, ?)",
                      (job_id, recipe["subject"], (root / "output/reproduction.zip").stat().st_size))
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
            elif available and claim(c, row):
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
