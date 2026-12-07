import json
import re
import secrets
import sqlite3
import threading
import time
from typing import Literal
from urllib.parse import urlsplit

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator

from . import job_events, job_failure, migration_progress, store, usage

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
COOKIE = "tk_session"
Tool = Literal["model", "operator"]
DUMMY = store.hash_password(secrets.token_hex(16))
LOGIN_LOCK = threading.Lock()
ATTEMPTS: dict[str, list[int]] = {}


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Login(Input):
    name: str = Field(min_length=2, max_length=64)
    password: SecretStr = Field(min_length=1, max_length=256)


class Setup(Input):
    token: SecretStr = Field(min_length=1, max_length=256)
    password: SecretStr = Field(min_length=12, max_length=256)


class UserInput(Login):
    role: Literal["admin", "user"] = "user"


class UserUpdate(Input):
    enabled: bool | None = None
    password: SecretStr | None = Field(default=None, max_length=256)


class Provider(Input):
    name: str = Field(min_length=1, max_length=80)
    url: str = Field(max_length=500)
    model: str = Field(min_length=1, max_length=180)
    protocol: Literal["openai-completions", "anthropic-messages"] = "openai-completions"
    key: SecretStr | None = Field(default=None, max_length=2048)

    @field_validator("url")
    @classmethod
    def check_url(cls, value):
        u = urlsplit(value)
        if (u.scheme not in {"http", "https"} or not u.hostname or u.username is not None
                or u.query or u.fragment or any(ch.isspace() for ch in value)):
            raise ValueError("请输入供应商 HTTP(S) API 根地址")
        return value.rstrip("/")


class Hop(Input):
    host: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9.-]{0,252}$")
    port: int = Field(default=22, ge=1, le=65535)
    user: str = Field(pattern=r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}$")
    host_key: str | None = Field(default=None, pattern=r"^SHA256:[A-Za-z0-9+/]{43}$")
    password: SecretStr | None = Field(default=None, max_length=1024)
    private_key: SecretStr | None = Field(default=None, max_length=32768)

    def parts(self, previous=None):
        config = self.model_dump(exclude={"password", "private_key"})
        auth = {
            "password": self.password.get_secret_value() if self.password else "",
            "private_key": self.private_key.get_secret_value() if self.private_key else "",
        }
        if not any(auth.values()) and previous:
            auth = previous
        if sum(bool(x) for x in auth.values()) != 1:
            raise ValueError("每一跳须填写密码或未加密 SSH 私钥")
        return config, auth


class Runtime(Input):
    image: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_./:@-]{0,254}$")
    source: str = Field(default="", max_length=250)
    network: Literal["bridge", "host", "none"] = "bridge"

    @field_validator("source")
    @classmethod
    def check_source(cls, value):
        if value and (not re.fullmatch(r"/[A-Za-z0-9_./-]+", value)
                      or ".." in value.split("/") or value in {"/etc", "/root", "/proc", "/dev", "/var/run"}
                      or value.startswith(("/etc/", "/proc/", "/dev/", "/run/", "/var/run/", "/sys/"))):
            raise ValueError("源目录须为目标机上的专用绝对路径")
        return value


class HostInput(Input):
    id: str | None = Field(default=None, pattern=r"^[0-9a-f]{24}$")
    name: str = Field(min_length=1, max_length=80)
    machine_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")
    cards: str
    accelerator: Literal["ascend", "metax"] = "ascend"
    target: Hop
    jumps: list[Hop] = Field(default_factory=list, max_length=4)
    runtimes: dict[Tool, Runtime] | None = Field(default=None, min_length=1, max_length=2)
    tools: list[Tool] = Field(default_factory=lambda: ["model", "operator"], min_length=1, max_length=2)


class Selection(Input):
    host_id: str = Field(pattern=r"^[0-9a-f]{24}$")
    cards: str


class Submit(Input):
    subject: str = Field(default="", max_length=512)
    tool: Tool
    task: str = Field(min_length=4, max_length=16000)
    nodes: list[Selection] = Field(min_length=1, max_length=32)


class Probe(Input):
    hosts: list[str] = Field(min_length=1, max_length=32)


def client(request: Request):
    who = store.find_user(request.cookies.get(COOKIE))
    if not who:
        raise HTTPException(401, "请登录")
    return who


def admin(who=Depends(client)):
    if who["role"] != "admin":
        raise HTTPException(403, "需要管理员权限")
    return who


@app.exception_handler(ValueError)
async def input_error(request, exc):
    return JSONResponse({"detail": str(exc)}, status_code=409 if isinstance(exc, store.Conflict) else 400)


@app.exception_handler(RequestValidationError)
async def invalid_body(request, exc):
    fields = [".".join(str(part) for part in item["loc"] if part != "body") for item in exc.errors()]
    return JSONResponse({"detail": "输入格式错误 " + ", ".join(fields[:12])}, status_code=422)


@app.exception_handler(sqlite3.IntegrityError)
async def duplicate(request, exc):
    return JSONResponse({"detail": "名称、机器或卡已登记，或者资源正在使用"}, status_code=409)


def limit_login_attempts(name, now):
    key = name.casefold()
    with LOGIN_LOCK:
        if len(ATTEMPTS) >= 2048:
            for k in list(ATTEMPTS):
                if ATTEMPTS[k][-1] <= now - 300:
                    del ATTEMPTS[k]
        if key not in ATTEMPTS and len(ATTEMPTS) >= 2048:
            raise HTTPException(429, "登录请求过多，请稍后重试")
        entries = [entry for entry in ATTEMPTS.get(key, []) if entry > now - 300]
        if len(entries) >= 8:
            raise HTTPException(429, "登录尝试过多，请稍后重试")
        ATTEMPTS[key] = [*entries, now]


def clear_login_attempts(name):
    with LOGIN_LOCK:
        ATTEMPTS.pop(name.casefold(), None)


@app.post("/api/login")
def login(payload: Login, request: Request, response: Response):
    now = int(time.time())
    limit_login_attempts(payload.name, now)
    with store.db() as c:
        row = c.execute("SELECT * FROM users WHERE name=?", (payload.name,)).fetchone()
    valid = store.valid_password(payload.password.get_secret_value(), row["password"] if row else DUMMY)
    if not (valid and row and row["enabled"]):
        raise HTTPException(401, "账号或密码错误")
    token = secrets.token_urlsafe(32)
    with store.db(True) as c:
        c.execute("DELETE FROM sessions WHERE expires<=?", (now,))
        current = c.execute("SELECT enabled,password FROM users WHERE name=?", (row["name"],)).fetchone()
        if current is None or not current["enabled"] or current["password"] != row["password"]:
            raise HTTPException(401, "请重新登录")
        if store.legacy_setup_admin(c) == row["name"]:
            raise HTTPException(403, "请先初始化管理员密码")
        c.execute("INSERT INTO sessions VALUES (?, ?, ?)", (store.token_digest(token), row["name"], now + store.SESSION_TTL))
    clear_login_attempts(row["name"])
    set_session_cookie(request, response, token)
    return {"name": row["name"], "role": row["role"]}


def set_session_cookie(request, response, token):
    response.set_cookie(COOKIE, token, httponly=True, samesite="strict", path="/",
                        secure=request.headers.get("x-toolchain-scheme") == "https", max_age=store.SESSION_TTL)


@app.get("/api/setup")
def setup_status():
    with store.db() as c:
        legacy = store.legacy_setup_admin(c)
        if legacy:
            return {"required": True, "name": legacy, "legacy": True}
        if store.needs_setup(c):
            return {"required": True, "name": store.admin_name()}
        return {"required": False}


@app.post("/api/setup", status_code=201)
def setup_admin(payload: Setup, request: Request, response: Response):
    password = payload.password.get_secret_value()
    presented = payload.token.get_secret_value()
    now = int(time.time())
    with store.db(True) as c:
        legacy = store.legacy_setup_admin(c)
        name = legacy or store.admin_name()
        store.check_user(name, password)
        if legacy:
            limit_login_attempts(legacy, now)
            account = c.execute("SELECT password FROM users WHERE role='admin' AND enabled=1 AND name=?",
                                (legacy,)).fetchone()
            if account is None or not store.valid_password(presented, account["password"]):
                raise HTTPException(403, "原初始密码错误")
            if secrets.compare_digest(password.encode(), presented.encode()):
                raise ValueError("请设置与原初始密码不同的新密码")
            c.execute("UPDATE users SET password=? WHERE name=?", (store.hash_password(password), legacy))
            c.execute("DELETE FROM sessions WHERE username=?", (legacy,))
        else:
            if not store.needs_setup(c):
                raise store.Conflict("管理员已初始化，请登录")
            try:
                expected = store.setup_token_path().read_bytes().strip()
            except FileNotFoundError:
                raise HTTPException(503, "部署实例尚未生成初始化码") from None
            if not expected or not secrets.compare_digest(expected, presented.encode()):
                raise HTTPException(403, "初始化码错误")
            c.execute("INSERT INTO users VALUES (?, 'admin', ?, 1)", (name, store.hash_password(password)))
        store.finish_setup(c)
        token = secrets.token_urlsafe(32)
        c.execute("INSERT INTO sessions VALUES (?, ?, ?)",
                  (store.token_digest(token), name, now + store.SESSION_TTL))
    store.setup_token_path().unlink(missing_ok=True)
    clear_login_attempts(name)
    set_session_cookie(request, response, token)
    return {"name": name, "role": "admin"}


@app.get("/api/session")
def session(who=Depends(client)):
    return who


@app.post("/api/logout")
def logout(request: Request, response: Response, who=Depends(client)):
    with store.db(True) as c:
        c.execute("DELETE FROM sessions WHERE token=?", (store.token_digest(request.cookies[COOKIE]),))
    response.delete_cookie(COOKIE, path="/", httponly=True, samesite="strict",
                           secure=request.headers.get("x-toolchain-scheme") == "https")
    return {"ok": True}


@app.get("/api/users")
def list_users(who=Depends(admin)):
    with store.db() as c:
        return [dict(r) for r in c.execute("SELECT name, role, enabled FROM users ORDER BY name")]


@app.post("/api/users", status_code=201)
def add_user(payload: UserInput, who=Depends(admin)):
    password = payload.password.get_secret_value()
    store.check_user(payload.name, password)
    credential = store.hash_password(password)
    with store.db(True) as c:
        c.execute("INSERT INTO users VALUES (?, ?, ?, 1)", (payload.name, payload.role, credential))
    return {"name": payload.name}


@app.patch("/api/users/{name}")
def edit_user(name: str, payload: UserUpdate, who=Depends(admin)):
    credential = None
    if payload.password is not None:
        password = payload.password.get_secret_value()
        store.check_user(name, password)
        credential = store.hash_password(password)
    if name == who["name"] and payload.enabled is False:
        raise ValueError("不能停用当前登录的管理员")
    with store.db(True) as c:
        row = c.execute("SELECT enabled,password FROM users WHERE name=?", (name,)).fetchone()
        if not row:
            raise HTTPException(404, "账号不存在")
        enabled = row["enabled"] if payload.enabled is None else int(payload.enabled)
        c.execute("UPDATE users SET enabled=?, password=? WHERE name=?", (enabled, credential or row["password"], name))
        if credential or not enabled:
            c.execute("DELETE FROM sessions WHERE username=?", (name,))
            if store.legacy_setup_admin(c) == name:
                store.finish_setup(c)
    return {"ok": True}


@app.get("/api/providers")
def providers(who=Depends(admin)):
    with store.db() as c:
        return {r["tool"]: json.loads(r["config"]) for r in c.execute("SELECT tool,config FROM providers")}


@app.put("/api/providers/{tool}")
def set_provider(tool: Tool, payload: Provider, who=Depends(admin)):
    with store.db(True) as c:
        existing = c.execute("SELECT secret FROM providers WHERE tool=?", (tool,)).fetchone()
        secret = payload.key.get_secret_value() if payload.key is not None else None
        encrypted = existing["secret"] if existing and secret is None else store.encrypt(c, secret or "")
        c.execute("INSERT OR REPLACE INTO providers VALUES (?, ?, ?)",
                  (tool, store.encode(payload.model_dump(exclude={"key"})), encrypted))
    return {"ok": True}


@app.get("/api/license")
def info(who=Depends(admin)):
    with store.db() as c:
        return store.license_info(c)


@app.put("/api/license")
def upload_license(payload: dict, who=Depends(admin)):
    with store.db(True) as c:
        details = store.license_info(c)
        result = store.verify_license(payload, details["installation"])
        if result["npu_limit"] < details["in_use"]:
            raise store.Conflict("新授权卡数少于已预留卡数")
        c.execute("INSERT OR REPLACE INTO meta VALUES ('license', ?)", (store.encode(payload),))
        return store.license_info(c)


@app.get("/api/hosts")
def list_hosts(who=Depends(admin)):
    with store.db() as c:
        output = []
        for row in c.execute("SELECT * FROM hosts ORDER BY name"):
            cfg = json.loads(row["config"])
            item = {"id": row["id"], "name": row["name"], "cards": cfg["cards"], "tools": list(cfg["runtimes"])}
            item.update(cfg, machine_id=row["identity"])
            output.append(item)
        return output


@app.get("/api/resources")
def resources(tool: Tool, who=Depends(client)):
    with store.db() as c:
        details = store.license_info(c)
        hosts, inventory = [], []
        leased = {}
        for row in c.execute("SELECT host_id, card FROM leases"):
            leased.setdefault(row["host_id"], set()).add(row["card"])
        for row in c.execute("SELECT id,name,config FROM hosts ORDER BY name"):
            cfg = json.loads(row["config"])
            if tool not in cfg["runtimes"]:
                continue
            eligible = sorted(set(cfg["cards"]) - leased.get(row["id"], set()))
            item = {"id": row["id"], "name": row["name"]}
            inventory.append(item | {"cards": cfg["cards"], "free": eligible})
            if details["available"] and eligible:
                hosts.append(item | {"cards": eligible})
        return {k: details[k] for k in ("state", "npu_limit", "available", "in_use")} | {
            "hosts": hosts, "inventory": inventory}


@app.get("/api/usage")
def platform_usage(who=Depends(admin)):
    with store.db() as c:
        rows = list(c.execute("SELECT id,tool FROM jobs WHERE kind IN ('run','cleanup')"))
    return usage.summarize(rows, store.JOBS, store.STATE / "model-corpus" / "_delivery")


def discover_host(host, chain, credentials):
    from .remote import Remote, RemoteError
    remote = Remote({"target": chain[-1], "jumps": chain[:-1], "credentials": credentials}, "probe", 0, 1, "/tmp")
    try:
        remote.connect(enroll=True)
        rc, identity = remote.command(["cat", "/etc/machine-id"], timeout=10)
        if rc or not re.fullmatch(r"[0-9a-f]{32}", identity.strip()):
            raise ValueError("无法读取目标机标识")
        rc, _ = remote.command(["test", "-c", "/dev/mxcd"], timeout=10)
        vendor = "metax" if rc == 0 else "ascend"
        rc, devices = remote.command(["mx-smi", "-L"] if vendor == "metax" else
                                     ["sh", "-c", "ls /dev/davinci[0-9]*"], timeout=12)
        pattern = r"GPU#(\d+)" if vendor == "metax" else r"/dev/davinci(\d+)"
        available = {int(n) for n in re.findall(pattern, devices)}
        if rc or not set(store.parse_cards(host.cards)) <= available:
            raise ValueError("设备清单中未找到所选卡范围")
        return host.model_copy(update={"machine_id": identity.strip(), "accelerator": vendor})
    except RemoteError as exc:
        raise ValueError(str(exc)) from exc
    finally:
        remote.close()


@app.put("/api/hosts")
def save_hosts(payload: list[HostInput], who=Depends(admin)):
    if not 1 <= len(payload) <= 32:
        raise ValueError("每批须有 1–32 台主机")
    prepared = []
    with store.db() as c:
        for host in payload:
            current = c.execute("SELECT * FROM hosts WHERE id=?", (host.id,)).fetchone() if host.id else None
            if host.id and not current:
                raise HTTPException(404, "算力不存在")
            old_cfg = json.loads(current["config"]) if current else {}
            old_auth = store.decrypt(c, current["credentials"]) if current else []
            previous = [*old_cfg["jumps"], old_cfg["target"]] if current else []
            chain, credentials = [], []
            same_path = bool(current)
            for i, hop in enumerate([*host.jumps, host.target]):
                old_hop = previous[i] if same_path and i < len(previous) else None
                same_path = old_hop is not None and (hop.host, hop.port) == (old_hop["host"], old_hop["port"])
                if same_path and hop.host_key is None:
                    hop = hop.model_copy(update={"host_key": old_hop["host_key"]})
                saved = old_auth[i] if same_path and hop.user == old_hop["user"] and hop.host_key == old_hop["host_key"] else None
                config, secret = hop.parts(saved)
                chain.append(config)
                credentials.append(secret)
            cards = store.parse_cards(host.cards)
            probe = (host.machine_id is None or any(not hop["host_key"] for hop in chain)
                     or (current is not None and (previous != chain or cards != old_cfg["cards"])))
            runtimes = ({k: v.model_dump() for k, v in host.runtimes.items()} if host.runtimes else
                        {tool: old_cfg.get("runtimes", {}).get(tool, {"image": "", "source": "", "network": "bridge"})
                         for tool in host.tools})
            prepared.append((host, current, chain, credentials, cards, probe, runtimes))

    result = []
    updates = []
    for host, current, chain, credentials, cards, probe, runtimes in prepared:
        if probe:
            host = discover_host(host, chain, credentials)
        config = {"cards": cards, "target": chain[-1], "jumps": chain[:-1],
                  "runtimes": runtimes, "accelerator": host.accelerator}
        updates.append((host, current, config, credentials))
    with store.db(True) as c:
        for host, current, config, credentials in updates:
            host_id = host.id or secrets.token_hex(12)
            if current is not None:
                latest = c.execute("SELECT * FROM hosts WHERE id=?", (host_id,)).fetchone()
                if latest != current:
                    raise store.Conflict("算力已被修改，请刷新后重试")
            if c.execute("SELECT 1 FROM leases WHERE host_id=?", (host_id,)).fetchone():
                raise store.Conflict("算力在用，暂不能修改")
            targets = (json.loads(r[0])["target"] for r in c.execute("SELECT config FROM hosts WHERE id<>?", (host_id,)))
            if any(old["host_key"] == config["target"]["host_key"] for old in targets):
                raise store.Conflict("SSH 主机指纹已登记，请合并同一机器的卡")
            args = (host_id, host.name, host.machine_id, store.encode(config), store.encrypt(c, credentials))
            c.execute("""INSERT INTO hosts VALUES (?, ?, ?, ?, ?) ON CONFLICT(id)
                      DO UPDATE SET name=excluded.name, identity=excluded.identity,
                      config=excluded.config, credentials=excluded.credentials""", args)
            result.append({"id": host_id, "name": host.name})
    return result


@app.delete("/api/hosts/{host_id}", status_code=204)
def delete_host(host_id: str, who=Depends(admin)):
    with store.db(True) as c:
        c.execute("DELETE FROM hosts WHERE id=?", (host_id,))
    return Response(status_code=204)


def enqueue(c, who, tool, task, kind, selections, subject=""):
    job = secrets.token_hex(16)
    now = int(time.time())
    nodes, allocation = [], []
    if len({s.host_id for s in selections}) != len(selections):
        raise ValueError("每台机器只能选择一次")
    for selection in selections:
        host = c.execute("SELECT * FROM hosts WHERE id=?", (selection.host_id,)).fetchone()
        if not host:
            raise ValueError("算力不存在")
        cfg = json.loads(host["config"])
        cards = [] if kind == "probe" else store.parse_cards(selection.cards)
        if kind == "run" and (tool not in cfg["runtimes"] or not set(cards) <= set(cfg["cards"])):
            raise ValueError("所选算力或卡号不在该工具的资源池中")
        allocation.append({"id": host["id"], "name": host["name"], "cards": cards})
        nodes.append({**cfg, **allocation[-1], "machine_id": host["identity"],
                      "credentials": store.decrypt(c, host["credentials"]), "runtime": cfg["runtimes"].get(tool)})
    provider = None
    deadline = now + store.JOB_TTL
    if kind == "run":
        details = store.license_info(c)
        if details["state"] != "licensed":
            raise store.Conflict("未加载有效 License，当前可用 NPU 为 0")
        selected_cards = sum(len(row["cards"]) for row in allocation)
        if selected_cards > details["available"]:
            raise store.Conflict(f"本次选择 {selected_cards} 张卡，当前共享授权额度剩余 {details['available']} 张")
        deadline = min(deadline, details["expires"])
        row = c.execute("SELECT * FROM providers WHERE tool=?", (tool,)).fetchone()
        if not row:
            raise ValueError("请先配置此工具的模型供应商")
        provider = {**json.loads(row["config"]), "key": store.decrypt(c, row["secret"])}
    if c.execute("SELECT count(*) FROM jobs WHERE username=? AND status IN ('queued','running','cancelling')",
                 (who["name"],)).fetchone()[0] >= 8:
        raise store.Conflict("该账号已有 8 个待处理任务")
    secret = store.encrypt(c, {"nodes": nodes, "provider": provider, "subject": subject.strip(), "allow_archive": who["role"] == "admin"})
    c.execute("""INSERT INTO jobs (id,username,tool,kind,task,allocation,secret,status,created,deadline,subject)
                 VALUES (?,?,?,?,?,?,?,'queued',?,?,?)""",
              (job, who["name"], tool, kind, task, store.encode(allocation), secret, now, deadline, subject.strip()))
    for host in allocation:
        c.executemany("INSERT INTO leases VALUES (?, ?, ?)",
                      [(host["id"], card, job) for card in host["cards"]])
    return {"id": job, "status": "queued"}


@app.post("/api/jobs", status_code=202)
def submit(payload: Submit, who=Depends(client)):
    if len(payload.task.strip()) < 4:
        raise ValueError("请填写任务")
    with store.db(True) as c:
        return enqueue(c, who, payload.tool, payload.task.strip(), "run", payload.nodes, payload.subject)


@app.post("/api/probe", status_code=202)
def probe(payload: Probe, who=Depends(admin)):
    selections = [Selection(host_id=host, cards="") for host in payload.hosts]
    with store.db(True) as c:
        return enqueue(c, who, "model", "SSH 连通和机器标识检查", "probe", selections)


def visible_jobs(c, who, job_id=None, tool=None):
    where, params = ["1=1"], []
    if who["role"] != "admin":
        where.append("username=?")
        params.append(who["name"])
    if job_id:
        where.append("id=?")
        params.append(job_id)
    if tool:
        where.append("tool=?")
        params.append(tool)
    columns = "id, username, tool, kind, subject, task, allocation, status, created, deadline, message"
    rows = c.execute(f"SELECT {columns} FROM jobs WHERE {' AND '.join(where)} ORDER BY created DESC LIMIT 100", params)
    return [{k: row[k] for k in row.keys() if k != "allocation"} | {"nodes": json.loads(row["allocation"])} for row in rows]


@app.get("/api/jobs")
def jobs(tool: Tool | None = None, who=Depends(client)):
    with store.db() as c:
        return visible_jobs(c, who, tool=tool)


@app.get("/api/model-progress")
def model_progress(who=Depends(client)):
    with store.db() as c:
        rows = visible_jobs(c, who, tool="model")
    jobs = [(j, migration_progress.snapshot(store.JOBS / j["id"] / "output"))
            for j in rows if j["kind"] == "run"]
    peers = [data for j, data in jobs if j["status"] == "succeeded" and data]
    now = time.time()
    return [migration_progress.project(j, data, peers, now) for j, data in jobs]


def available_packages(c, who, tool):
    rows = c.execute("""SELECT p.job_id,p.subject,p.size,j.created FROM packages p
        JOIN jobs j ON p.job_id=j.id WHERE j.status='succeeded' AND j.tool=?
        AND (?='admin' OR j.username=?) ORDER BY j.created DESC""", (tool, who["role"], who["name"]))
    return [dict(row) for row in rows
            if (store.JOBS / row["job_id"] / "output/reproduction.zip").is_file()]


@app.get("/api/packages")
def packages(tool: Tool, who=Depends(client)):
    with store.db() as c:
        return available_packages(c, who, tool)


@app.get("/api/workbench")
def workbench(tool: Tool, who=Depends(client)):
    with store.db() as c:
        params = (tool, who["role"], who["name"])
        scope = "tool=? AND kind IN ('run','cleanup') AND (?='admin' OR username=?)"
        counts = dict(c.execute(f"SELECT status,count(*) FROM jobs WHERE {scope} GROUP BY status", params))
        recent = [dict(row) for row in c.execute(f"""SELECT id,subject,status,created,message FROM jobs WHERE {scope}
            ORDER BY (status IN ('queued','running','cancelling','cleanup-required')) DESC, created DESC, id DESC LIMIT 10""", params)]
        artifacts = available_packages(c, who, tool)
    for row in recent:
        folder = store.JOBS / row["id"] / "output"
        progress = migration_progress.snapshot(folder)
        row["phase"] = (job_events.PHASES.get(progress["events"][-1][0]) if progress and progress["events"]
                        else job_events.format_log(folder / "log")["stage"] if row["status"] in ("running", "cancelling") else None)
    return {"counts":counts, "recent":recent, "packages":artifacts}


@app.get("/api/jobs/{job_id}/package")
def package(job_id: str, who=Depends(client)):
    if not re.fullmatch(r"[0-9a-f]{32}", job_id):
        raise HTTPException(404, "任务不存在")
    with store.db() as c:
        rows = visible_jobs(c, who, job_id)
    path = store.JOBS / job_id / "output" / "reproduction.zip"
    if not rows or rows[0]["status"] != "succeeded" or not path.is_file():
        raise HTTPException(404, "暂无已验证复现包")
    return FileResponse(path, filename=f"reproduction-{job_id}.zip")


@app.get("/api/jobs/{job_id}")
def job(job_id: str, who=Depends(client)):
    if not re.fullmatch(r"[0-9a-f]{32}", job_id):
        raise HTTPException(404, "任务不存在")
    with store.db() as c:
        rows = visible_jobs(c, who, job_id)
    if not rows:
        raise HTTPException(404, "任务不存在")
    output = store.JOBS / job_id / "output" / "log"
    try:
        with output.open("rb") as file:
            file.seek(max(0, output.stat().st_size - 96 * 1024))
            log = file.read(96 * 1024).decode("utf-8", errors="replace")
    except FileNotFoundError:
        log = ""
    timeline = job_events.format_log(output)
    result = output.with_name("result.json")
    try:
        diagnostic = json.loads(result.read_text())
        finished = diagnostic.get("finished_at") or result.stat().st_mtime_ns // 1_000_000
    except (FileNotFoundError, ValueError):
        diagnostic, finished = {}, None
    failure = diagnostic.get("failure")
    if not failure and rows[0]["status"] in ("failed","cleanup-required","incomplete"):
        failure = job_failure.legacy_reason(log, rows[0]["message"])
        if not failure and rows[0]["message"] in ("已补做远端清理", "远端清理未确认，卡保持预留"):
            try:
                with output.open("rb") as file:
                    failure = job_failure.legacy_reason(file.read(2*1024*1024).decode(errors="replace"), rows[0]["message"])
            except FileNotFoundError:
                pass
        failure = failure or rows[0]["message"]
    return rows[0] | {"log": log, "timeline": timeline, "finished_at": finished,
                      "failure": failure, "failure_phase": job_events.PHASES.get(diagnostic.get("failure_phase")),
                      "cleanup": diagnostic.get("cleanup"), "agent_report": diagnostic.get("agent_report"),
                      "has_package": rows[0]["status"] == "succeeded" and (output.parent / "reproduction.zip").is_file()}


@app.post("/api/jobs/{job_id}/cancel")
def cancel(job_id: str, who=Depends(client)):
    with store.db(True) as c:
        rows = visible_jobs(c, who, job_id)
        if not rows:
            raise HTTPException(404, "任务不存在")
        status = rows[0]["status"]
        if status == "queued" and rows[0]["kind"] == "cleanup":
            c.execute("UPDATE jobs SET status='cleanup-required' WHERE id=?", (job_id,))
        elif status == "queued":
            store.finish(c, job_id, "cancelled", "排队时取消")
        elif status == "running":
            c.execute("UPDATE jobs SET status='cancelling' WHERE id=?", (job_id,))
        elif status != "cancelling":
            raise store.Conflict("此任务已经结束")
    return {"ok": True}


@app.post("/api/jobs/{job_id}/cleanup", status_code=202)
def retry_cleanup(job_id: str, who=Depends(admin)):
    with store.db(True) as c:
        cursor = c.execute("""UPDATE jobs SET status='queued', kind='cleanup', deadline=?
                              WHERE id=? AND status='cleanup-required'""",
                           (int(time.time()) + store.JOB_TTL, job_id))
        if cursor.rowcount != 1:
            raise store.Conflict("任务目前不需要清理")
    return {"ok": True}
