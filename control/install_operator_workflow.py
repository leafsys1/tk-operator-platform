"""Materialize the exact skill files named by the original operator lock."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile


def install(source, lock, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        staged = Path(temp) / "workflow"
        files = json.loads(lock.read_text())["files"]
        locked = {k: v for k, v in files.items() if k.startswith((".dsh/skills/", ".dsh/agents/"))}
        if not locked:
            raise ValueError("缺少算子 Skill 清单")
        for name, digest in locked.items():
            relative = Path(name)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("非法工作流文件名")
            path = source / relative
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"工作流校验失败 {name}")
            target = staged / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            target.chmod(0o755 if os.access(path, os.X_OK) else 0o644)
        deps = source / ".cannbot/dependencies/ops-direct-invoke"
        shutil.copytree(deps, staged / ".cannbot/dependencies/ops-direct-invoke",
                        ignore=shutil.ignore_patterns(".git", "__pycache__", "*.key", "*.pem", ".env"))
        shutil.copyfile(source / "AGENTS.md", staged / "AGENTS.md")
        for path in [staged, *staged.rglob("*")]:
            path.chmod(0o755 if path.is_dir() or os.access(path, os.X_OK) else 0o644)
        (staged / "AGENTS.md").chmod(0o644)
        staged.rename(destination)
        print("verified workflow files", len(locked))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("source", "lock", "destination"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    install(args.source, args.lock, args.destination)
