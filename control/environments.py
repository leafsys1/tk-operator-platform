"""Resolve workload images on the registered SSH host before device allocation."""
import re


def choices(remote, task, tool, catalog, preferred_image=None):
    def output(argv, timeout=20):
        rc, text = remote.command(argv, timeout=timeout)
        if rc:
            raise ValueError("环境探测失败：" + argv[0])
        return text.strip()

    runtime = remote.node["runtime"]
    arch = output(["uname", "-m"])
    platform = {"x86_64": "amd64", "aarch64": "arm64"}.get(arch, arch)
    vendor = remote.node.get("accelerator", "ascend")
    driver = output(["mx-smi", "--show-version"] if vendor == "metax" else ["npu-smi", "info", "-l"])
    # Exclude clocks, temperatures and utilization from the reusable environment signature.
    version = [line.strip() for line in driver.splitlines() if re.search("driver|maca version|npu name", line, re.I)]
    frameworks = [f for f in ("vllm", "sglang", "torch", "cann") if f in task.lower()]
    names = output(["docker", "image", "ls", "--format", "{{.Repository}}:{{.Tag}}"]).splitlines()
    markers = ("metax", "maca", "mxc") if vendor == "metax" else ("ascend", "cann", "torch-npu", "model-corpus-probe")
    configured = runtime.get("image")
    def rank(name):
        return (sum(f in name.lower() for f in frameworks),
                any(x in name.lower() for x in (("devel", "cann") if tool == "operator" else ("pytorch", "torch", "vllm"))),
                name == configured, name)
    candidates = sorted((n for n in names if "<none>" not in n and
                         (n == configured or any(m in n.lower() for m in markers))), key=rank, reverse=True)
    approved = catalog.get(f"{vendor}/{platform}/{tool}", [])
    if not isinstance(approved, list):
        raise ValueError("镜像目录格式错误")
    pinned = [preferred_image] if preferred_image and re.fullmatch(r"sha256:[0-9a-f]{64}", preferred_image) else []
    seen = set()
    preferred = [configured] if configured else []
    for name in dict.fromkeys([*pinned, *preferred, *candidates, *approved]):
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_./:@-]{0,254}", name):
            continue
        inspect = ["docker", "image", "inspect", "--format", "{{.Os}} {{.Architecture}} {{.Id}}", name]
        rc, data = remote.command(inspect, timeout=15)
        if rc and name in approved and re.search(r"@sha256:[0-9a-f]{64}$", name):
            # A digest pins the registry artifact. The daemon chooses its native platform,
            # then we check the platform before attempting to run it.
            if remote.command(["docker", "pull", name], timeout=180)[0]:
                continue
            rc, data = remote.command(inspect, timeout=15)
        parts = data.strip().split()
        if (not rc and len(parts) == 3 and parts[:2] == ["linux", platform]
                and re.fullmatch(r"sha256:[0-9a-f]{64}", parts[2])
                and (name not in pinned or name == parts[2])):
            if parts[2] in seen:
                continue
            seen.add(parts[2])
            check = "command -v bash >/dev/null && command -v flock >/dev/null"
            if tool == "model":
                check += " && python3 -c 'import importlib.util; assert importlib.util.find_spec(\"torch\")'"
            if tool == "operator" and vendor == "ascend":
                check += """ && python3 -c 'import os; pid=os.posix_spawn("/bin/true",["true"],os.environ); assert os.waitpid(pid,0)[1]==0'"""
            if remote.command(["docker", "run", "--rm", "--network", "none", "--read-only", "--cap-drop", "ALL",
                               "--security-opt", "no-new-privileges:true", "--entrypoint", "/bin/sh",
                               parts[2].removeprefix("sha256:"), "-c", check], timeout=30)[0]:
                continue
            yield {"architecture": arch, "accelerator": vendor, "driver": version, "image": parts[2], "tag": name}


def resolve(remote, task, tool, catalog, preferred_image=None):
    info = next(choices(remote, task, tool, catalog, preferred_image), None)
    if info is None:
        raise ValueError("未找到匹配的本地镜像或目录中可拉取的兼容镜像")
    remote.node["runtime"]["image"] = info["image"]
    return info
