import importlib.util
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import store

ROOT = Path(__file__).resolve().parents[1]
LEGACY = ROOT / "legacy"
MODEL_PORT = int(os.environ.get("TOOLCHAIN_MODEL_PORT", "28090"))
OPERATOR_PORT = int(os.environ.get("TOOLCHAIN_OPERATOR_PORT", "28178"))
CONTROL_PORT = int(os.environ.get("TOOLCHAIN_CONTROL_PORT", "28179"))


def init_legacy():
    legacy_data = Path("/legacy-data")
    model_root = store.STATE / "model-corpus"
    (model_root / "_platform").mkdir(parents=True, exist_ok=True)
    model_db = model_root / "_platform" / "platform.db"
    if (legacy_data / "model/platform.db").is_file() and not model_db.exists():
        shutil.copyfile(legacy_data / "model/platform.db", model_db)
    for component in ("_manifest", "_delivery", "_probe", "_ref", "FINAL-REPORT.md", "HOWTO-migrate.md"):
        source = legacy_data / "model" / component
        link = model_root / component
        if source.exists() and not link.is_symlink() and not link.exists():
            link.symlink_to(source)
    op_root = LEGACY / "operator"
    op_db = store.STATE / "operator.db"
    if (legacy_data / "operator/opx.db").is_file() and not op_db.exists():
        shutil.copyfile(legacy_data / "operator/opx.db", op_db)
    op_env = os.environ | {
        "OPX_DB_URL": f"sqlite:///{op_db}",
        "OPX_REPO_ROOT": str(op_root), "OPX_CASE_LIBRARY": str(legacy_data / "operator/case-library"),
        "OPX_SECRET_BACKEND": "file", "OPX_SECRET_DIR": str(store.STATE / "operator-secret"),
        "OPX_WORKSPACE_ROOT": str(legacy_data / "operator/workspaces"), "OPX_DSH_GENERATED_PATCH": str(store.STATE / "legacy-llm.yml"),
        "OPX_SAVEPOINT_ROOT": str(legacy_data / "operator/archives"), "OPX_REPORT_ROOT": str(legacy_data / "operator/reports"),
    }
    subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"], cwd=op_root / "backend", env=op_env,
                   check=True, timeout=120)
    return model_root, op_env


def build_gateway():
    spec = importlib.util.spec_from_file_location("gateway", ROOT / "site/gateway-v2.py")
    gateway = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gateway)
    return gateway.make_server(
        (os.environ.get("TOOLCHAIN_LISTEN", "0.0.0.0"), int(os.environ.get("TOOLCHAIN_LISTEN_PORT", "18080"))),
        {"operator": ("127.0.0.1", OPERATOR_PORT), "model": ("127.0.0.1", MODEL_PORT),
         "control": ("127.0.0.1", CONTROL_PORT)},
        username=None, password=None, auth_required=False, timeout=90,
        allowed_cidrs=os.environ.get("TOOLCHAIN_ALLOWED_CIDRS", "0.0.0.0/0").split(","),
        allowed_hosts=os.environ.get("TOOLCHAIN_ALLOWED_HOSTS", "localhost:18080,127.0.0.1:18080").split(","),
        https_hosts=filter(None, os.environ.get("TOOLCHAIN_HTTPS_HOSTS", "").split(",")),
    )


def main():
    os.umask(0o077)
    store.init()
    model_root, op_env = init_legacy()
    server = build_gateway()
    children = []
    service = threading.Thread(target=server.serve_forever, daemon=True)
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    try:
        for command, cwd, env in [
            ([sys.executable, "app.py", "--host", "127.0.0.1", "--port", str(MODEL_PORT), "--root", str(model_root)],
             LEGACY / "model", os.environ | {"CORPUS_ROOT": str(model_root)}),
            ([sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(OPERATOR_PORT),
              "--no-access-log"], LEGACY / "operator/backend", op_env),
            ([sys.executable, "-m", "uvicorn", "control.api:app", "--host", "127.0.0.1", "--port", str(CONTROL_PORT),
              "--no-access-log"], ROOT, os.environ),
        ]:
            children.append(subprocess.Popen(command, cwd=cwd, env=env))
        service.start()
        while not stop.wait(0.5):
            if any(child.poll() is not None for child in children) or not service.is_alive():
                raise RuntimeError("工作台子进程退出")
    finally:
        if service.is_alive():
            server.shutdown()
        server.server_close()
        for child in children:
            if child.poll() is None:
                child.terminate()
        end = time.monotonic() + 8
        for child in children:
            try:
                child.wait(timeout=max(0, end - time.monotonic()))
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


if __name__ == "__main__":
    main()
