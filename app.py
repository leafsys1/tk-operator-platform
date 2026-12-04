import base64
import hashlib
import hmac
import ipaddress
import json
import os
import re
import secrets
import sqlite3
import threading
import time
from contextlib import contextmanager
from datetime import date, datetime, time as day_time, timedelta, timezone
from pathlib import Path
from typing import Annotated

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).parent
SECRETS = Path("/issuer-keys")
DATA = Path("/issuer-state")
ORIGIN = os.environ["ISSUER_ORIGIN"]
NETWORKS = tuple(ipaddress.ip_network(cidr.strip()) for cidr in os.environ["ISSUER_NETWORK"].split(","))
ZONE = timezone(timedelta(hours=8))
COOKIE = "__Host-issuer"
SESSION_TTL = 8 * 3600
rate_lock = threading.Lock()
attempts = {}
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)


@contextmanager
def db(write=False):
    c = sqlite3.connect(DATA / "issuer.db", timeout=10)
    c.row_factory = sqlite3.Row
    try:
        if write:
            c.execute("BEGIN IMMEDIATE")
        yield c
        c.commit()
    finally:
        c.close()


def load_key():
    key = serialization.load_pem_private_key((SECRETS / "issuer.pem").read_bytes(), password=None)
    if not isinstance(key, Ed25519PrivateKey):
        raise RuntimeError("需要 Ed25519 签发私钥")
    public = key.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
    if public != (SECRETS / "verifier.pem").read_bytes():
        raise RuntimeError("签发密钥与验签公钥不匹配")
    return key


signer = load_key()
with db() as conn:
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS admin (id INTEGER PRIMARY KEY CHECK (id=1), salt BLOB NOT NULL, digest BLOB NOT NULL);
        CREATE TABLE IF NOT EXISTS sessions (token TEXT PRIMARY KEY, expires INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS licenses (
            id INTEGER PRIMARY KEY, request_id TEXT UNIQUE NOT NULL, customer TEXT NOT NULL,
            installation TEXT NOT NULL, cards INTEGER NOT NULL, expiry TEXT NOT NULL,
            issued INTEGER NOT NULL, document TEXT NOT NULL);
    """)


@app.middleware("http")
async def restrict(request: Request, call_next):
    peer = ipaddress.ip_address(request.client.host)
    allowed = peer.is_loopback or any(peer in network for network in NETWORKS)
    if not allowed or "https://" + request.headers.get("host", "") != ORIGIN:
        return Response(status_code=403)
    if request.method == "POST":
        if request.headers.get("origin") != ORIGIN or request.headers.get("content-type", "").split(";")[0] != "application/json":
            return Response(status_code=403)
    response = await call_next(request)
    response.headers.update({"Cache-Control":"no-store", "X-Content-Type-Options":"nosniff",
        "Referrer-Policy":"no-referrer", "Content-Security-Policy":
        "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"})
    return response


def token_hash(request):
    return hashlib.sha256(request.cookies.get(COOKIE, "").encode()).hexdigest()


def authenticated(request: Request):
    with db() as c:
        return bool(c.execute("SELECT 1 FROM sessions WHERE token=? AND expires>?",
                              (token_hash(request), int(time.time()))).fetchone())


def require_admin(request: Request):
    if not authenticated(request):
        raise HTTPException(401, "请先登录签发台")


def derive(password, salt):
    return hashlib.scrypt(password.encode(), salt=salt, n=32768, r=8, p=1, maxmem=64*1024*1024)


def start_session(c, response):
    raw = secrets.token_urlsafe(32)
    now = int(time.time())
    c.execute("DELETE FROM sessions WHERE expires<=?", (now,))
    c.execute("INSERT INTO sessions VALUES (?,?)", (hashlib.sha256(raw.encode()).hexdigest(), now+SESSION_TTL))
    response.set_cookie(COOKIE, raw, max_age=SESSION_TTL, secure=True, httponly=True, samesite="strict", path="/")


def limit(request):
    now = time.monotonic()
    with rate_lock:
        host = request.client.host
        recent = [t for t in attempts.get(host, []) if now-t < 300]
        if len(recent) >= 10:
            raise HTTPException(429, "尝试过于频繁，请在五分钟后重试")
        attempts[host] = recent + [now]


class Credentials(BaseModel):
    password: str = Field(min_length=1, max_length=256)


class Setup(Credentials):
    code: str = Field(min_length=1, max_length=128)


@app.get("/api/session")
def session(request: Request):
    with db() as c:
        setup = not c.execute("SELECT 1 FROM admin").fetchone()
    return {"setup": setup, "authenticated": authenticated(request)}


@app.post("/api/setup")
def setup(body: Setup, request: Request, response: Response):
    limit(request)
    with db(True) as c:
        if c.execute("SELECT 1 FROM admin").fetchone():
            raise HTTPException(409, "管理员已初始化")
        if not hmac.compare_digest(body.code.strip().encode(), (SECRETS / "setup-code").read_bytes().strip()):
            raise HTTPException(403, "初始化码无效")
        if len(body.password) < 12:
            raise HTTPException(400, "密码至少需要 12 个字符")
        salt = secrets.token_bytes(16)
        c.execute("INSERT INTO admin VALUES (1,?,?)", (salt, derive(body.password,salt)))
        start_session(c,response)
    return {"ok":True}


@app.post("/api/login")
def login(body: Credentials, request: Request, response: Response):
    limit(request)
    with db() as c:
        row = c.execute("SELECT salt,digest FROM admin").fetchone()
        if not row or not hmac.compare_digest(row["digest"], derive(body.password,row["salt"])):
            raise HTTPException(401, "密码错误或管理员尚未初始化")
        start_session(c,response)
    with rate_lock:
        attempts.pop(request.client.host,None)
    return {"ok":True}


@app.post("/api/logout")
def logout(request: Request, response: Response):
    with db(True) as c:
        c.execute("DELETE FROM sessions WHERE token=?", (token_hash(request),))
    response.delete_cookie(COOKIE, path="/", secure=True, httponly=True, samesite="strict")
    return {"ok":True}


class Issue(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: str = Field(pattern=r"^[0-9a-f-]{36}$")
    customer: str = Field(min_length=1, max_length=100)
    installation: str = Field(pattern=r"^[0-9a-f]{32}$")
    cards: Annotated[int, Field(strict=True, ge=1, le=65536)]
    expiry: date


@app.post("/api/licenses", dependencies=[Depends(require_admin)])
def issue(body: Issue):
    customer = body.customer.strip()
    if not customer:
        raise HTTPException(400, "请填写客户名称")
    expiry = int(datetime.combine(body.expiry, day_time(23,59,59), ZONE).timestamp())
    values = (customer,body.installation,body.cards,body.expiry.isoformat())
    with db(True) as c:
        prior = c.execute("SELECT id, customer, installation, cards, expiry FROM licenses WHERE request_id=?",
                          (body.request_id,)).fetchone()
        if prior:
            if tuple(prior)[1:] != values:
                raise HTTPException(409, "提交内容已变化，请重新签发")
            return {"id":prior["id"]}
        if expiry <= time.time():
            raise HTTPException(400, "到期日已过")
        payload = {"installation":body.installation, "npu_limit":body.cards, "expires":expiry}
        canonical = json.dumps(payload,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()
        payload["signature"] = base64.b64encode(signer.sign(canonical)).decode()
        record = c.execute("INSERT INTO licenses(request_id, customer, installation, cards, expiry, issued, document) VALUES (?,?,?,?,?,?,?)",
                           (body.request_id,*values,int(time.time()),json.dumps(payload,indent=2)))
        return {"id":record.lastrowid}


@app.get("/api/licenses", dependencies=[Depends(require_admin)])
def history(q: str = "", page: int = 1):
    if len(q)>100 or not 1<=page<=1000000:
        raise HTTPException(400, "查询条件无效")
    where = " WHERE instr(lower(customer),lower(?))>0 OR instr(installation,lower(?))>0"
    with db() as c:
        count = c.execute("SELECT count(*) FROM licenses"+where,(q,q)).fetchone()[0]
        rows = c.execute("SELECT id,customer,installation,cards,expiry,issued FROM licenses"+where+
                         " ORDER BY id DESC LIMIT 20 OFFSET ?", (q,q,(page-1)*20)).fetchall()
    return {"total":count,"items":[dict(r) for r in rows]}


@app.get("/api/licenses/{record}/download", dependencies=[Depends(require_admin)])
def download(record: int):
    with db() as c:
        row = c.execute("SELECT document FROM licenses WHERE id=?", (record,)).fetchone()
    if not row:
        raise HTTPException(404,"未找到签发记录")
    return Response(row["document"]+"\n", media_type="application/json", headers={
        "Content-Disposition":f'attachment; filename="toolchain-license-{record}.json"'})


@app.get("/")
def index():
    return FileResponse(ROOT / "web/index.html")


@app.get("/assets/{name}")
def asset(name: str):
    if name not in ("app.js","style.css","logo.png"):
        raise HTTPException(404)
    return FileResponse(ROOT / "web" / name)
