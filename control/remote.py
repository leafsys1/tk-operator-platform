import base64
import hashlib
import io
import re
import shlex
import threading
import time
from contextlib import ExitStack

import paramiko


class RemoteError(RuntimeError):
    pass


class ContainerStartError(RemoteError):
    pass


class Fingerprint(paramiko.MissingHostKeyPolicy):
    def __init__(self, expected, *, enroll=False):
        self.expected = expected
        self.enroll = enroll

    def missing_host_key(self, client, hostname, key):
        digest = base64.b64encode(hashlib.sha256(key.asbytes()).digest()).decode().rstrip("=")
        received = f"SHA256:{digest}"
        if self.expected is None and self.enroll:
            self.expected = received
        elif self.expected != received:
            raise RemoteError(f"{hostname} SSH 主机指纹不匹配")


class Remote:
    def __init__(self, node, job, rank, world, root):
        self.node = node
        self.rank = rank
        self.world = world
        self.root = root
        self.name = f"tk-{job}-{rank}"
        self.workspace = f"{root}/{self.name}"
        self.stack = ExitStack()
        self.client = None
        self.exec_slot = threading.Semaphore(2)

    def connect(self, *, enroll=False):
        self.stack.close()
        sock = None
        chain = [*self.node["jumps"], self.node["target"]]
        try:
            for index, (hop, auth) in enumerate(zip(chain, self.node["credentials"], strict=True)):
                ssh = self.stack.enter_context(paramiko.SSHClient())
                fingerprint = Fingerprint(hop.get("host_key"), enroll=enroll)
                ssh.set_missing_host_key_policy(fingerprint)
                key = None
                if auth.get("private_key"):
                    for key_type in (paramiko.Ed25519Key, paramiko.ECDSAKey, paramiko.RSAKey):
                        try:
                            key = key_type.from_private_key(io.StringIO(auth["private_key"]))
                            break
                        except (paramiko.SSHException, ValueError):
                            continue
                    if key is None:
                        raise RemoteError("SSH 私钥无法解析")
                ssh.connect(hop["host"], port=hop["port"], username=hop["user"], sock=sock,
                            password=auth.get("password") or None, pkey=key,
                            timeout=8, banner_timeout=8, auth_timeout=8, channel_timeout=8,
                            look_for_keys=False, allow_agent=False)
                if enroll:
                    hop["host_key"] = fingerprint.expected
                transport = ssh.get_transport()
                transport.set_keepalive(15)
                self.client = ssh
                if index + 1 < len(chain):
                    nxt = chain[index + 1]
                    sock = self.stack.enter_context(transport.open_channel(
                        "direct-tcpip", (nxt["host"], nxt["port"]), ("127.0.0.1", 0), timeout=8
                    ))
        except (OSError, paramiko.SSHException, RemoteError) as exc:
            self.stack.close()
            self.client = None
            raise RemoteError(f"第 {index + 1} 段 SSH 连接失败 ({type(exc).__name__})" +
                              (f"：{exc}" if isinstance(exc, RemoteError) else "")) from exc

    def close(self):
        self.stack.close()
        self.client = None

    def command(self, arguments, timeout=60, cancel=None):
        if self.client is None:
            raise RemoteError("未连接算力")
        with self.client.get_transport().open_session(timeout=8) as channel:
            channel.settimeout(8)
            channel.set_combine_stderr(True)
            channel.exec_command(shlex.join(arguments))
            channel.shutdown_write()
            stop = time.monotonic() + timeout
            result = bytearray()
            while True:
                if (cancel and cancel.is_set()) or time.monotonic() >= stop:
                    raise RemoteError("远程命令取消或超时")
                if channel.recv_ready():
                    data = channel.recv(32768)
                    result.extend(data[:max(0, 96 * 1024 - len(result))])
                    continue
                if channel.exit_status_ready():
                    rc = channel.recv_exit_status()
                    if rc < 0:
                        raise RemoteError("未收到远程命令退出码")
                    return rc, result.decode("utf-8", "replace")
                time.sleep(0.05)

    @property
    def uses_metax(self):
        return self.node.get("accelerator", "ascend") == "metax"

    def check(self):
        rc, output = self.command(["cat", "/etc/machine-id"], timeout=12)
        if rc or output.strip() != self.node["machine_id"]:
            raise RemoteError("目标机 /etc/machine-id 与资源登记不一致")
        inventory = "mx-smi -L" if self.uses_metax else "ls /dev/davinci[0-9]* 2>/dev/null || true"
        rc, output = self.command(["sh", "-c", f"hostname; {inventory}"], timeout=12)
        if rc:
            raise RemoteError("目标机加速设备查询失败")
        return output

    def metax_devices(self, cards):
        rc, output = self.command(["mx-smi", "-L"], timeout=12)
        if rc:
            raise RemoteError("沐曦设备列表查询失败")
        rows = re.findall(
            r"^GPU#(\d+)\s+\S+\s+([0-9A-Fa-f]{4}:[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.[0-7])"
            r"\s+Available\s+\(UUID: (GPU-[0-9A-Fa-f-]+)\)\s*$", output, re.M,
        )
        inventory = {int(index): (pci.lower(), uuid) for index, pci, uuid in rows}
        if not set(cards) <= inventory.keys():
            raise RemoteError("所选沐曦 GPU 不可用或设备编号未找到")
        args = ["--device", "/dev/mxcd", "--group-add", "video"]
        for card in cards:
            pci, _uuid = inventory[card]
            rc, output = self.command(["mx-smi", "--show-process", "-i", str(card)], timeout=12)
            if rc or not any(re.fullmatch(r"\|\s*no process found\s*\|", line) for line in output.splitlines()):
                raise RemoteError(f"沐曦 GPU {card} 在用或无法确认进程状态")
            links = [f"/dev/dri/by-path/pci-{pci}-{kind}" for kind in ("card", "render")]
            rc, output = self.command(["readlink", "-e", *links], timeout=8)
            devices = output.strip().splitlines()
            if rc or len(devices) != 2 or not all(
                re.fullmatch(pattern, device) for pattern, device in zip(
                    (r"/dev/dri/card\d+", r"/dev/dri/renderD\d+"), devices, strict=True
                )
            ):
                raise RemoteError(f"沐曦 GPU {card} 的 PCI 设备文件无法确认")
            for device in devices:
                args += ["--device", device]
        # Device cgroups expose only the selected DRM nodes. MACA numbers the
        # devices visible to the process, so the host indices are metadata only.
        return args + ["--env", "TOOLCHAIN_METAX_HOST_DEVICES=" + ",".join(map(str, cards))]

    def ascend_busy_cards(self):
        rc, output = self.command(["npu-smi", "info"], timeout=12)
        if rc or "Process id" not in output or "Process name" not in output:
            return []
        cards = set()
        process_table = output.split("Process name", 1)[1]
        for line in process_table.splitlines():
            match = re.match(r"^\|\s*(\d+)\s+\d+\s+(?:\|\s*)?\d+\s+(?:\|\s*)?[^|\s]+", line)
            if match:
                cards.add(int(match[1]))
        return sorted(cards.intersection(self.node["cards"]))

    def prepare(self, ttl):
        cards = self.node["cards"]
        runtime = self.node["runtime"]
        image = re.fullmatch(r"sha256:([0-9a-f]{64})", runtime["image"])
        if not image:
            raise RemoteError("远程容器需要已校验的本地镜像 ID")
        number_list = ",".join(str(card) for card in cards)
        args = ["docker", "run", "--detach", "--rm",
                "--name", self.name, "--label", "io.tiankuan.toolchain.remote=1",
                "--cap-drop", "ALL", "--security-opt", "no-new-privileges:true",
                "--network", runtime["network"], "--pids-limit", "1024", "--shm-size", "1g",
                "--workdir", "/workspace", "--mount", f"type=bind,src={self.workspace},dst=/workspace",
                "--env", f"COMPUTE_RANK={self.rank}",
                "--env", f"COMPUTE_WORLD_SIZE={self.world}", "--entrypoint", "/bin/bash"]
        if self.uses_metax:
            args += self.metax_devices(cards)
        else:
            # The container sees only the mapped devices, numbered from zero.
            logical_cards = ",".join(map(str, range(len(cards))))
            args += ["--env", f"ASCEND_RT_VISIBLE_DEVICES={logical_cards}",
                     "--env", f"TOOLCHAIN_ASCEND_HOST_DEVICES={number_list}"]
            devices = [*[f"/dev/davinci{card}" for card in cards],
                       "/dev/davinci_manager", "/dev/devmm_svm", "/dev/hisi_hdc"]
            rc, output = self.command(["stat", "-c", "%g", *devices], timeout=8)
            groups = output.splitlines()
            if rc or len(groups) != len(devices) or not all(re.fullmatch(r"[0-9]+", gid) for gid in groups):
                raise RemoteError("无法识别昇腾设备的所属用户组")
            for device in devices:
                args += ["--device", device]
            # Ascend installs these devices as 0660. Keep capabilities dropped
            # and grant access through the device owner's numeric group.
            for gid in dict.fromkeys(groups):
                args += ["--group-add", gid]
        if runtime["source"]:
            args += ["--mount", f"type=bind,src={runtime['source']},dst=/input,readonly"]
        locks = []
        for index, card in enumerate(cards):
            file = f"{self.root}/.locks/dev{card}.lock"
            args += ["--mount", f"type=bind,src={file},dst=/tmp/tk-card-{index},readonly"]
            locks.append(f"exec {20 + index}</tmp/tk-card-{index}; flock -n {20 + index}")
        keep = "set -e; " + "; ".join(locks) + f"; echo TK_NPU_LEASE_READY; exec sleep {ttl}"
        optional_mounts = "mounts=()"
        if not self.uses_metax:
            optional_mounts += """
            for p in /usr/local/Ascend/driver /etc/ascend_install.info /usr/local/dcmi /usr/local/bin/npu-smi; do
                if [ -e "$p" ]; then mounts+=(--mount "type=bind,src=$p,dst=$p,readonly"); fi
            done
            """
        start = (
            "set -e; umask 022; "
            + shlex.join(["mkdir", "-p", self.root + "/.locks"]) + "; "
            + shlex.join(["mkdir", "-p", self.workspace]) + "; "
            + shlex.join(["touch", *[f"{self.root}/.locks/dev{card}.lock" for card in cards]]) + "; "
            + optional_mounts + "\n"
            # Docker can resolve a full bare image ID locally but cannot pull it as a repository name.
            + shlex.join(args) + ' "${mounts[@]}" ' + shlex.join([image[1], "-c", keep])
        )
        rc, output = self.command(["bash", "-c", start], timeout=45)
        if rc:
            raise ContainerStartError(f"远程容器启动失败（退出码 {rc}）\n{output[-2000:]}")
        for _ in range(15):
            rc, output = self.command(["docker", "logs", self.name], timeout=5)
            if rc == 0 and "TK_NPU_LEASE_READY" in output:
                return
            time.sleep(0.2)
        raise RemoteError("远程容器未能取得全部设备锁")

    def run(self, command, timeout, cancel):
        with self.exec_slot:
            return self.command(["docker", "exec", self.name, "/bin/bash", "-lc", command],
                                timeout=timeout, cancel=cancel)

    def cleanup(self):
        if self.client is None or not self.client.get_transport().is_active():
            self.connect()
        self.check()
        target = shlex.quote(self.name)
        script = (
            "set -e; "
            f"id=$(docker ps -aq --filter name=^/{target}$); "
            'if [ -n "$id" ]; then docker rm -f "$id" >/dev/null; fi; '
            f'test -z "$(docker ps -aq --filter name=^/{target}$)"'
        )
        rc, _ = self.command(["sh", "-c", script], timeout=30)
        return rc == 0
