"""Transfer bounded workflow files into an allocated container and independently replay them."""
import base64
import hashlib
import json
import os
import stat
import re
import shlex
import time
import zipfile
from pathlib import Path

from . import store

MAX_BYTES = 512 * 1024
MAX_ENTRIES = 128


def valid_file_name(name):
    parts = name.split("/")
    return len(parts) <= 6 and all(re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,99}", part)
                                   for part in parts)


def key(username, config, tool, task):
    return hashlib.sha256(store.encode([username, tool, config.get("subject")]).encode()).hexdigest()


def matches_environments(previous, current):
    def normalized(environments):
        return [{k: v for k, v in item.items() if k not in ("tag", "cards")}
                | {"card_count": len(item.get("cards", []))} for item in environments]

    return isinstance(previous, list) and all(isinstance(item, dict) for item in previous) and normalized(previous) == normalized(current)


def collect(folder):
    try:
        directory = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except FileNotFoundError:
        return {}
    files = {}
    remaining = MAX_BYTES
    entries = 0

    def read_folder(parent, prefix=""):
        nonlocal remaining, entries
        for name in sorted(os.listdir(parent)):
            relative = prefix + name
            entries += 1
            if entries > MAX_ENTRIES or not valid_file_name(relative):
                raise ValueError("交付包文件数量或名称无效")
            mode = os.stat(name, dir_fd=parent, follow_symlinks=False).st_mode
            if stat.S_ISDIR(mode):
                child = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
                try:
                    read_folder(child, relative + "/")
                finally:
                    os.close(child)
                continue
            if not stat.S_ISREG(mode):
                raise ValueError("交付包只接受普通文件和目录")
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
            with os.fdopen(fd, "rb") as file:
                if not stat.S_ISREG(os.fstat(fd).st_mode):
                    raise ValueError("交付包只接受普通文件和目录")
                data = file.read(remaining + 1)
                remaining -= len(data)
                if remaining < 0:
                    raise ValueError("复现脚本包超出大小限制")
                files[relative] = base64.b64encode(data).decode()
    try:
        read_folder(directory)
    finally:
        os.close(directory)
    return files if "reproduce.sh" in files else {}


def historical(subject, folder):
    if not subject or not folder.is_dir():
        return None
    for manifest in folder.glob("*/weights_manifest.json"):
        if manifest.is_symlink() or manifest.parent.is_symlink() or manifest.stat().st_size > 8 << 20:
            continue
        try:
            metadata = json.loads(manifest.read_text())
        except (ValueError, OSError):
            continue
        if metadata.get("model") != subject:
            continue
        files = {}
        for name in ("entry.py", "npu_shim.py", "run.sh", "DEPLOY.md"):
            path = manifest.parent / name
            if path.is_file() and not path.is_symlink() and path.stat().st_size <= MAX_BYTES // 4:
                files[name] = base64.b64encode(path.read_bytes()).decode()
        if "entry.py" not in files:
            continue
        run_sh = base64.b64decode(files.get("run.sh", "")).decode("utf-8", errors="replace")
        image = re.search(r'^IMAGE="\$\{IMAGE:-(sha256:[0-9a-f]{64})\}"$', run_sh, re.M)
        match = re.search(r'^ENTRY_ARGS="\$\{ENTRY_ARGS:-(.*?)\}"$', run_sh, re.M)
        entry_args = shlex.join(shlex.split(match[1])) if match else ""
        model = shlex.quote(subject.replace("/", "__"))
        script = f"""set -euo pipefail
weights=/input/{model}
test -d "$weights" || weights=/input
test -f "$weights/config.json"
mkdir -p output
out=output/entry_result.json
if grep -Eq 'makedirs\\([[:space:]]*a\\.out|join\\([[:space:]]*a\\.out' entry.py; then out=output; fi
set +u
for init in /usr/local/Ascend/ascend-toolkit/set_env.sh /usr/local/Ascend/nnal/atb/9.1.0/atb/set_env.sh; do
    if [ -f "$init" ]; then source "$init"; fi
done
set -u
PYTHONPATH="$PWD${{PYTHONPATH:+:$PYTHONPATH}}" python3 -u entry.py --model "$weights" --out "$out" {entry_args} | tee verification.log
if [ -f output/entry_result.json ]; then
    python3 -c 'import json; data=json.load(open("output/entry_result.json")); assert data.get("loaded") is True and str(data.get("device", "")).startswith("npu"), data'
else
    grep -Eq 'VERDICT=LOAD-OK.*device=npu' verification.log
fi
"""
        files["reproduce.sh"] = base64.b64encode(script.encode()).decode()
        return {"files": files, "source": "historical", "subject": subject, "category": metadata.get("category"),
                **({"image": image[1]} if image else {})}
    return None


def replay(remote, package, deadline, cancel):
    # Scripts run exclusively inside the device-scoped task container.
    folder = ".replay-" + str(time.time_ns())
    def run(script):
        rc, msg = remote.run(script, max(1, deadline-time.time()), cancel)
        if rc:
            raise ValueError(msg[-2400:] or f"退出码 {rc}")
        return msg
    files = package["files"]
    if not all(valid_file_name(name) for name in files):
        raise ValueError("无效复现文件名")
    run("mkdir -- " + folder)
    directories = sorted({name.rsplit("/", 1)[0] for name in files if "/" in name})
    for directory in directories:
        run("mkdir -p -- " + shlex.quote(f"{folder}/{directory}"))
    for name, data in files.items():
        destination = shlex.quote(f"{folder}/{name}")
        if not data:
            run(f": > {destination}")
        for start in range(0, len(data), 18000):
            chunk = data[start:start+18000]
            run(f"printf %s {shlex.quote(chunk)} | base64 -d >> {destination}")
    return run(f"cd {folder} && bash reproduce.sh")


def save(output, recipe):
    with zipfile.ZipFile(output / "reproduction.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in recipe["files"].items():
            archive.writestr(name, base64.b64decode(data, validate=True))
        archive.writestr("toolchain-manifest.json", store.encode({k:v for k,v in recipe.items() if k != "files"}))
    store.atomic_json(output / "recipe.json", recipe)
