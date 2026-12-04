import http.client
import json
import os
import re
import shutil
import shlex
import selectors
import signal
import socketserver
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from . import environments, reproduction, store, usage
from .remote import ContainerStartError, Remote, RemoteError

WORK = Path("/work")
OUTPUT = Path("/job/output")
UID = 11001
MAX_LOG = 2 * 1024 * 1024
CANCEL = threading.Event()


class Log:
    def __init__(self):
        self.lock = threading.Lock()

    def write(self, value):
        with self.lock, (OUTPUT / "log").open("ab") as file:
            if file.tell() < MAX_LOG:
                file.write(value.encode("utf-8", errors="replace")[:MAX_LOG - file.tell()])


class Broker(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True


class Compute(socketserver.StreamRequestHandler):
    def handle(self):
        self.request.settimeout(8)
        try:
            proposal = json.loads(self.rfile.readline(64 * 1024))
            result = self.server.dispatch(proposal["node"], proposal["command"])
        except (KeyError, ValueError, OSError, RemoteError) as exc:
            result = {"ok": False, "error": str(exc)}
        self.wfile.write(store.encode(result).encode() + b"\n")


class ProviderProxy(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        provider = self.server.provider
        anthropic = provider["protocol"] == "anthropic-messages"
        request = urlsplit(self.path)
        allowed = "/v1/messages" if anthropic else "/chat/completions"
        accepted_query = request.query in ("", "beta=true") if anthropic else not request.query
        if request.path != allowed or not accepted_query:
            self.send_error(404)
            return
        if not self.server.requests.acquire(blocking=False):
            self.send_error(429)
            return
        upstream = None
        meter = None
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 4 * 1024 * 1024:
                self.send_error(413)
                return
            body = self.rfile.read(length)
            payload = json.loads(body)
            if payload.get("model") != provider["model"]:
                self.send_error(400)
                return
            url = urlsplit(provider["url"])
            connection = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
            upstream = connection(url.hostname, url.port, timeout=120)
            headers = {"Content-Type": "application/json", "Accept-Encoding": "identity"}
            path = url.path.rstrip("/")
            if anthropic:
                headers["anthropic-version"] = self.headers.get("anthropic-version", "2023-06-01")
                if beta := self.headers.get("anthropic-beta"):
                    headers["anthropic-beta"] = beta
                if provider["key"]:
                    headers["x-api-key"] = provider["key"]
                if path.endswith("/v1"):
                    path = path[:-3]
            elif provider["key"]:
                headers["Authorization"] = "Bearer " + provider["key"]
            query = "?" + request.query if request.query else ""
            if not anthropic and payload.get("stream") and isinstance(payload.get("stream_options", {}), dict):
                payload.setdefault("stream_options", {}).setdefault("include_usage", True)
                body = json.dumps(payload).encode()
            self.server.ledger.update(calls=1)
            upstream.request("POST", path + allowed + query, body, headers)
            response = upstream.getresponse()
            if not 200 <= response.status < 300:
                self.send_error(response.status, "Upstream provider request failed")
                return
            meter = usage.ResponseUsage("text/event-stream" in response.getheader("Content-Type", ""))
            self.send_response(response.status)
            self.send_header("Content-Type", response.getheader("Content-Type", "application/json"))
            self.end_headers()
            while data := response.read1(65536):
                meter.feed(data)
                self.wfile.write(data)
                self.wfile.flush()
        except (ValueError, AttributeError, http.client.HTTPException, OSError):
            self.close_connection = True
        finally:
            if meter is not None:
                meter.line()
                self.server.ledger.update(tokens_in=meter.input or 0, tokens_out=meter.output or 0,
                                          reported=int(meter.input is not None and meter.output is not None))
            if upstream:
                upstream.close()
            self.server.requests.release()


class Job:
    def __init__(self, config, log):
        self.config = config
        self.log = log
        self.performed = set()
        self.marker_lock = threading.Lock()
        self.touched = set()
        self.environments = {}
        self.remotes = [
            Remote(node, config["id"], rank, len(config["nodes"]), config["remote_root"])
            for rank, node in enumerate(config["nodes"])
        ]

    def parallel(self, entries, operation):
        with ThreadPoolExecutor(max_workers=min(8, len(entries) or 1)) as executor:
            return list(executor.map(operation, entries))

    def announce(self, remote, text):
        self.log.write(f"[节点 {remote.rank} {remote.node['name']}] {text}\n")

    def connect(self, remote):
        try:
            remote.connect()
            self.announce(remote, "SSH 已连接，机器标识匹配\n" + remote.check())
            return True
        except (OSError, ValueError, RemoteError) as exc:
            self.announce(remote, str(exc))
            return False

    def model_source(self, remote, subject, category):
        base = Path(self.config["models_root"])
        safe_name = subject.replace("/", "__")
        rc, root = remote.command(["realpath", "-e", str(base)], timeout=8)
        if rc or not root.strip().startswith("/"):
            return None
        root = Path(root.strip())
        candidates = [base / subject, base / safe_name]
        if re.fullmatch(r"[a-zA-Z0-9_-]+", category):
            candidates.append(base / category / safe_name)
        for directory in candidates:
            rc, path = remote.command(["realpath", "-e", str(directory)], timeout=8)
            resolved = Path(path.strip())
            if rc == 0 and resolved.is_relative_to(root) and resolved != root:
                return str(resolved)
        rc, listing = remote.command(["find", str(root), "-mindepth", "2", "-maxdepth", "2",
                                      "-type", "d", "-name", safe_name, "-print"], timeout=12)
        if rc:
            return None
        matches = [Path(line) for line in listing.splitlines() if line.startswith(str(root) + "/")]
        matches = [match for match in matches if len(match.relative_to(root).parts) == 2
                   and not match.relative_to(root).parts[0].startswith(("_", "."))]
        if len(matches) == 1:
            return str(matches[0])
        return None

    def prepare(self, remote):
        if CANCEL.is_set() or time.time() >= self.config["deadline"]:
            return False
        with self.marker_lock:
            self.touched.add(remote.rank)
            store.atomic_json(OUTPUT / "touched.json", sorted(self.touched))
        try:
            recipe = self.config.get("recipe") or {}
            subject = self.config.get("subject", "")
            if self.config["tool"] == "model" and re.fullmatch(r"[\w-][\w.-]*/[\w-][\w.-]*", subject):
                source = self.model_source(remote, subject, recipe.get("category") or "")
                if source is not None:
                    remote.node["runtime"]["source"] = source
            images = environments.choices(remote, self.config["task"], self.config["tool"],
                                          self.config.get("image_catalog", {}), preferred_image=recipe.get("image"))
            for info in images:
                if CANCEL.is_set() or time.time() >= self.config["deadline"]:
                    return False
                remote.node["runtime"]["image"] = info["image"]
                info["source"] = remote.node["runtime"].get("source", "")
                info["cards"] = remote.node["cards"]
                self.announce(remote, f"环境 {info['architecture']} · {info['accelerator']} · {info['tag']} · {info['image']}")
                try:
                    remote.prepare(max(30, self.config["deadline"] - int(time.time()) + 30))
                    if (self.config["tool"] == "model" and info["accelerator"] == "ascend"
                            and info["image"] != recipe.get("image")):
                        self.check_ascend_runtime(remote)
                except ContainerStartError as exc:
                    self.announce(remote, str(exc))
                    if not remote.cleanup():
                        raise RemoteError("镜像切换前无法确认远程容器已释放") from exc
                    continue
                self.environments[remote.rank] = info
                self.announce(remote, f"已分配卡 {remote.node['cards']}，工作目录 {remote.workspace}")
                return True
            raise RemoteError("所有可用的本地及预配置镜像均未能启动任务")
        except (OSError, ValueError, RemoteError) as exc:
            self.announce(remote, str(exc))
            return False

    def check_ascend_runtime(self, remote):
        check = ("import torch, torch_npu; result=torch.ones(1,device='npu:0'); "
                 "torch.npu.synchronize(); assert result.cpu().item()==1")
        command = ("if [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then "
                   "source /usr/local/Ascend/ascend-toolkit/set_env.sh; fi; "
                   "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -c " + shlex.quote(check))
        try:
            rc, output = remote.run(command, max(1, min(90, self.config["deadline"] - time.time())), CANCEL)
        except RemoteError as exc:
            raise ContainerStartError("镜像昇腾运行时自检失败：" + str(exc)) from exc
        if rc:
            raise ContainerStartError("镜像昇腾运行时自检失败：\n" + output[-1200:])
        self.announce(remote, "昇腾运行时自检通过")

    def dispatch(self, node, command):
        if node == "list":
            return {"ok": True, "nodes": [{"rank": r.rank, "name": r.node["name"],
                                           "host": r.node["target"]["host"], "cards": r.node["cards"],
                                           "workdir": "/workspace"} for r in self.remotes]}
        if not isinstance(command, str) or not 0 < len(command) <= 32000:
            raise ValueError("远程命令为空或过长")
        selected = self.remotes if node == "all" else [r for r in self.remotes if str(r.rank) == node]
        if not selected:
            raise ValueError("节点编号无效")
        if CANCEL.is_set() or time.time() >= self.config["deadline"]:
            raise RemoteError("任务正在取消或已到期")

        def execute(r):
            try:
                rc, output = r.run(command, max(1, self.config["deadline"] - time.time()), CANCEL)
                if rc == 0:
                    with self.marker_lock:
                        self.performed.add(r.rank)
                self.announce(r, f"远程命令退出码 {rc}\n{output}")
                return {"rank": r.rank, "exit_code": rc, "output": output}
            except (RemoteError, OSError) as exc:
                self.announce(r, str(exc))
                return {"rank": r.rank, "exit_code": None, "output": str(exc)}

        results = self.parallel(selected, execute)
        return {"ok": all(row["exit_code"] == 0 for row in results), "results": results}

    def cleanup(self, ranks):
        def cleanup_remote(remote):
            try:
                ok = remote.cleanup()
                self.announce(remote, "远程容器已清理" if ok else "远程容器清理待确认")
                return ok
            except Exception as exc:
                self.announce(remote, f"清理失败 ({type(exc).__name__})")
                return False

        return all(self.parallel([r for r in self.remotes if r.rank in ranks], cleanup_remote))

    def run(self):
        if self.config["kind"] == "cleanup":
            ranks = json.loads((OUTPUT / "touched.json").read_text())
            return ("failed", "已补做远端清理") if self.cleanup(ranks) else ("cleanup-required", "部分节点仍待清理")
        if not all(self.parallel(self.remotes, self.connect)):
            return "failed", "至少一台机器 SSH 校验失败，未启动任务"
        if self.config["kind"] == "probe":
            return "succeeded", "全部 SSH 链路和机器标识已验证"
        if not all(self.parallel(self.remotes, self.prepare)):
            return "failed", "至少一台机器无法启动指定卡的容器"
        if CANCEL.is_set():
            return "cancelled", "任务已取消"
        environments_used = [self.environments[i] for i in range(len(self.remotes))]
        recipe = self.config.get("recipe")
        if recipe and (recipe.get("source") == "historical"
                       or reproduction.matches_environments(recipe.get("environments"), environments_used)):
            try:
                if recipe.get("image") and any(info["image"] != recipe["image"] for info in environments_used):
                    raise ValueError("目标机缺少旧交付包已验证的镜像")
                for remote in self.remotes:
                    self.announce(remote, reproduction.replay(remote, recipe, self.config["deadline"], CANCEL))
                if recipe.get("task", self.config["task"]) == self.config["task"]:
                    reproduction.save(OUTPUT, recipe | {"key": self.config["recipe_key"], "source": "verified",
                                                        "task": self.config["task"], "environments": environments_used})
                    return "succeeded", "复现脚本在已分配资源上验证通过"
                self.log.write("历史基线已复现，Agent 继续验证本次任务要求\n")
            except (ValueError, RemoteError, OSError) as exc:
                self.config["replay_error"] = str(exc)[-2400:]
                self.log.write("复现失败，转入 Agent 适配：" + self.config["replay_error"] + "\n")
        elif recipe:
            self.config["replay_error"] = "运行环境与已验证交付包不匹配"
            self.log.write(self.config["replay_error"] + "，转入 Agent 适配\n")
        if self.config.get("subject"):
            self.log.write("启动 Agent 工作流，要求提交可独立复验的脚本包\n")
        with Broker(str(WORK / "compute.sock"), Compute) as broker, ThreadingHTTPServer(
            ("127.0.0.1", 0), ProviderProxy
        ) as proxy:
            broker.dispatch = self.dispatch
            (WORK / "compute.sock").chmod(0o666)
            proxy.ledger = self.log.ledger
            proxy.provider = self.config["provider"]
            proxy.requests = threading.BoundedSemaphore(4)
            for server in (broker, proxy):
                threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                code = run_agent(self.config, proxy.server_port, self.log)
            finally:
                broker.shutdown()
                proxy.shutdown()
        if CANCEL.is_set():
            return "cancelled", "任务已取消"
        if code != 0:
            return "failed", f"dsh 退出码 {code}"
        if len(self.performed) != len(self.remotes):
            return "incomplete", "dsh 已结束，部分选中节点没有成功的远程命令记录"
        if self.config.get("recipe_key"):
            files = reproduction.collect(agent_home(self.config) / "delivery")
            if not files:
                return "incomplete", "Agent 尚未生成可独立运行的 reproduce.sh"
            recipe = {"key": self.config["recipe_key"], "subject": self.config["subject"], "source": "verified",
                      "environments": environments_used, "task": self.config["task"], "files": files, "job_id": self.config["id"]}
            for remote in self.remotes:
                if CANCEL.is_set() or time.time() >= self.config["deadline"]:
                    return "cancelled", "复验前任务已取消或到期"
                if not remote.cleanup():
                    return "cleanup-required", "无法确认原容器已释放"
                remote.workspace += "-verification"
                remote.prepare(max(30, int(self.config["deadline"] - time.time() + 30)))
                self.announce(remote, reproduction.replay(remote, recipe, self.config["deadline"], CANCEL))
            reproduction.save(OUTPUT, recipe)
            return "succeeded", "复验通过，已归档可下载的复现包"
        return "succeeded", "dsh 已结束，全部选中节点有成功的远程命令记录"


def agent_home(config):
    return WORK / "workspaces/operator" if config["tool"] == "operator" else WORK / "agent"


def run_agent(config, port, log):
    provider = config["provider"]
    patch = WORK / "provider.json"
    patch.write_text(store.encode([
        {"id": "llm-pi-ai", "config": {"providers": {"toolchain": {
            "displayName": provider["name"], "baseURL": f"http://127.0.0.1:{port}",
            "apiKeyEnv": "TOOLCHAIN_PROXY_TOKEN", "api": provider["protocol"],
            **({"compat": {"thinkingFormat": "deepseek"}} if
               provider["protocol"] == "openai-completions" and "deepseek" in provider["model"].lower() else {}),
            "models": [{"id": provider["model"], "name": provider["model"], "contextWindow": 131072}],
        }}}},
        {"id": "agent-default-model", "config": {"provider": "toolchain", "model": provider["model"]}},
    ]))
    patch.chmod(0o444)
    role = ("模型迁移和适配，做最小可复现的加载或推理验证" if config["tool"] == "model"
            else "算子开发和调优，建立正确性校验和可复现的对照")
    prompt = f"""你在算力调优工具链中执行{role}。用 compute list 查看选中节点。
用 compute 0 '命令' 在第一个远程容器内运行，用 compute all '命令' 在所有选中节点并行运行。
容器工作目录为 /workspace，管理员配置的源数据可能只读挂载在 /input。
只使用分配的资源。先查看环境，根据用户授权执行，报告具体命令、退出码和证据。
未执行或证据不足的项目标记为未验证。成功记录须来自真实输出。

用户任务：
{config['task']}
"""
    home = agent_home(config)
    home.mkdir(parents=True, exist_ok=True)
    home.parent.chmod(0o755)
    if config.get("recipe_key"):
        if config.get("replay_error"):
            prompt += "\n先诊断历史复现失败的证据：" + config["replay_error"]
        prompt += "\n在本地工作目录 delivery/ 写出自包含的 reproduce.sh、依赖脚本和操作说明，使用 chmod 755 delivery 和 chmod 644 delivery/* 以供独立复核。平台会在每个分配的远程容器新目录内独立执行 bash reproduce.sh，成功才归档。使用真实测试与明确断言。"
    skill_root = Path("/workflow")
    if config["tool"] == "operator" and config.get("subject") and not skill_root.is_dir():
        raise ValueError("本实例尚未安装算子工作流资源，请部署原算子 Skill 包")
    if config["tool"] == "operator" and skill_root.is_dir():
        dot = home / ".dsh"
        dot.mkdir(exist_ok=True)
        (dot / "skills").symlink_to(skill_root / ".dsh/skills", target_is_directory=True)
        shutil.copytree(skill_root / ".dsh/agents", dot / "agents")
        (dot / "agents").chmod(0o755)
        runtime_dir = WORK / "backend/.runtime"
        runtime_dir.mkdir(parents=True)
        runtime_dir.parent.chmod(0o755)
        runtime_dir.chmod(0o755)
        (runtime_dir / "dsh-llm.patch.yml").symlink_to(patch)
        os.chown(dot, UID, UID)
        (home / "AGENTS.md").symlink_to(skill_root / "AGENTS.md")
        (home / ".cannbot").mkdir()
        (home / ".cannbot" / "dependencies").symlink_to(skill_root / ".cannbot/dependencies", target_is_directory=True)
        os.chown(home / ".cannbot", UID, UID)
        prompt += "\n读取项目 AGENTS.md，并按 ops-direct-invoke 和 workflow-orchestrator Skill 的原步骤执行。计算必须通过 compute 在分配的设备执行。"
    if config.get("recipe"):
        previous = home / "previous-delivery"
        previous.mkdir()
        import base64
        for name, encoded in config["recipe"]["files"].items():
            if not reproduction.valid_file_name(name):
                raise ValueError("无效复现文件名")
            path = previous / name
            path.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
            path.write_bytes(base64.b64decode(encoded))
            path.chmod(0o444)
        for directory in previous.rglob("*"):
            if directory.is_dir():
                directory.chmod(0o555)
        previous.chmod(0o555)
        prompt += "\n可以从 previous-delivery/ 检查并修复已记录的复现入口。"
    home.chmod(0o711)
    os.chown(home, UID, UID)
    env = {
        "HOME": str(home), "PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8",
        "DSH_HOME": str(home / ".dsh"), "TMPDIR": str(home), "TOOLCHAIN_PROXY_TOKEN": "local",
        "DSH_PERMISSION_MODE": "danger-full-access", "DSH_TELEMETRY_DISABLED": "1",
    }
    env.update(OPX_REPO_ROOT=str(WORK), OPX_WORKSPACE_ROOT=str(home))
    command = ["dsh", "--profile", "headless", "--patch", str(patch), "--json", "-"]
    log.write("[dsh] 已开始执行\n")
    prompt_path = WORK / "prompt.txt"
    prompt_path.write_text(prompt)
    prompt_path.chmod(0o600)
    with prompt_path.open("rb") as task_input, subprocess.Popen(
        command, cwd=home, env=env, start_new_session=True, user=UID, group=UID, extra_groups=[],
        stdin=task_input, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    ) as proc:
        with selectors.DefaultSelector() as selector:
            selector.register(proc.stdout, selectors.EVENT_READ)
            while not CANCEL.is_set() and time.time() < config["deadline"]:
                if not selector.select(0.25):
                    continue
                raw = os.read(proc.stdout.fileno(), 16384)
                if not raw:
                    return proc.wait(timeout=5)
                log.write(raw.decode("utf-8", errors="replace"))
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        return 124


def main():
    os.umask(0o077)
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: CANCEL.set())
    config = json.loads(Path("/job/input.json").read_text())
    log = Log()
    if config["kind"] == "run":
        log.ledger = usage.Ledger(OUTPUT / "usage.json")
    job = Job(config, log)
    status, message = "failed", "执行失败"
    try:
        status, message = job.run()
    except Exception as exc:
        log.write(f"执行异常 ({type(exc).__name__}): {exc}\n")
    finally:
        if config["kind"] == "run" and not job.cleanup(job.touched):
            status, message = "cleanup-required", "远端清理未确认，卡保持预留"
        for remote in job.remotes:
            remote.close()
    store.atomic_json(OUTPUT / "result.json", {"status": status, "message": message})


if __name__ == "__main__":
    main()
