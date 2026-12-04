import base64
import hashlib
import json
import os
import re
import secrets
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.fernet import Fernet

STATE = Path(os.environ.get("TOOLCHAIN_STATE", "/state"))
JOBS = STATE / "jobs"
KEY_FILE = STATE / "encryption.key"
SESSION_TTL = 43200
JOB_TTL = int(os.environ.get("TOOLCHAIN_JOB_TTL", "3600"))
MAX_LICENSE_CARDS = 65536


class Conflict(ValueError):
    pass


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


@contextmanager
def db(write=False):
    connection = sqlite3.connect(STATE / "toolchain.db", timeout=15)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        if write:
            connection.execute("BEGIN IMMEDIATE")
        yield connection
        connection.commit()
    except BaseException:
        connection.rollback()
        raise
    finally:
        connection.close()


def atomic_json(path, value):
    temporary = path.with_name(f".{path.name}.{secrets.token_hex(8)}")
    with os.fdopen(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
        f.write(encode(value))
    temporary.replace(path)


def init():
    STATE.mkdir(parents=True, exist_ok=True, mode=0o700)
    JOBS.mkdir(exist_ok=True, mode=0o700)
    with db() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS users (
            name TEXT PRIMARY KEY, role TEXT NOT NULL, password TEXT NOT NULL, enabled INTEGER NOT NULL DEFAULT 1
        );
        CREATE TABLE IF NOT EXISTS sessions (
            token TEXT PRIMARY KEY, username TEXT NOT NULL REFERENCES users(name), expires INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS hosts (
            id TEXT PRIMARY KEY, name TEXT NOT NULL UNIQUE, identity TEXT NOT NULL UNIQUE,
            config TEXT NOT NULL, credentials BLOB NOT NULL
        );
        CREATE TABLE IF NOT EXISTS providers (
            tool TEXT PRIMARY KEY, config TEXT NOT NULL, secret BLOB NOT NULL
        );
        CREATE TABLE IF NOT EXISTS jobs (
            id TEXT PRIMARY KEY, username TEXT NOT NULL REFERENCES users(name), tool TEXT NOT NULL,
            kind TEXT NOT NULL, task TEXT NOT NULL, allocation TEXT NOT NULL, secret BLOB,
            status TEXT NOT NULL, created INTEGER NOT NULL, deadline INTEGER NOT NULL,
            message TEXT NOT NULL DEFAULT '', subject TEXT NOT NULL DEFAULT ''
        );
        CREATE TABLE IF NOT EXISTS packages (
            job_id TEXT PRIMARY KEY REFERENCES jobs(id), subject TEXT NOT NULL, size INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS leases (
            host_id TEXT NOT NULL REFERENCES hosts(id), card INTEGER NOT NULL,
            job_id TEXT NOT NULL REFERENCES jobs(id), PRIMARY KEY (host_id, card)
        );
        """)
    with db(True) as c:
        if "subject" not in {row["name"] for row in c.execute("PRAGMA table_info(jobs)")}:
            c.execute("ALTER TABLE jobs ADD COLUMN subject TEXT NOT NULL DEFAULT ''")
            c.execute("""UPDATE jobs SET subject=(SELECT p.subject FROM packages p WHERE p.job_id=jobs.id)
                         WHERE id IN (SELECT job_id FROM packages)""")
            for job in c.execute("SELECT id,secret FROM jobs WHERE secret IS NOT NULL AND subject=''").fetchall():
                subject = decrypt(c, job["secret"]).get("subject", "")
                if subject:
                    c.execute("UPDATE jobs SET subject=? WHERE id=?", (subject, job["id"]))
        c.execute("INSERT OR IGNORE INTO meta VALUES ('installation', ?)", (secrets.token_hex(16),))
        if not KEY_FILE.is_file():
            with os.fdopen(os.open(KEY_FILE, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
                f.write(Fernet.generate_key())
        if needs_setup(c):
            path = setup_token_path()
            if not path.exists():
                with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
                    f.write(secrets.token_urlsafe(24) + "\n")
        else:
            setup_token_path().unlink(missing_ok=True)
            detect_legacy_setup(c)


def needs_setup(connection):
    return connection.execute("SELECT 1 FROM users WHERE role='admin' LIMIT 1").fetchone() is None


def setup_token_path():
    return STATE / "setup-token"


def admin_name():
    return os.environ.get("TOOLCHAIN_ADMIN_USER", "admin")


def legacy_setup_admin(connection):
    row = connection.execute("SELECT value FROM meta WHERE key='legacy_admin_setup'").fetchone()
    return row[0] if row else None


def finish_setup(connection):
    connection.execute("DELETE FROM meta WHERE key='legacy_admin_setup'")
    connection.execute("INSERT OR IGNORE INTO meta VALUES ('legacy_admin_checked', '1')")


def detect_legacy_setup(connection):
    if connection.execute("SELECT 1 FROM meta WHERE key='legacy_admin_checked'").fetchone():
        return
    path = Path(os.environ.get("TOOLCHAIN_LEGACY_ADMIN_PASSWORD_FILE", "/run/credentials/admin-password"))
    name = admin_name()
    account = connection.execute("SELECT password FROM users WHERE role='admin' AND enabled=1 AND name=?",
                                 (name,)).fetchone()
    if account and path.is_file():
        initial = path.read_text(encoding="utf-8").rstrip("\r\n")
        if initial and valid_password(initial, account["password"]):
            connection.execute("INSERT OR REPLACE INTO meta VALUES ('legacy_admin_setup', ?)", (name,))
            connection.execute("DELETE FROM sessions WHERE username=?", (name,))
    connection.execute("INSERT INTO meta VALUES ('legacy_admin_checked', '1')")


def check_user(name, password):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{1,63}", name):
        raise ValueError("账号需为 2–64 个字符，支持字母、数字、点、下划线和连字符")
    if not 12 <= len(password) <= 256:
        raise ValueError("密码长度需为 12–256 个字符")


def hash_password(password, salt=None):
    salt = salt or secrets.token_bytes(16)
    value = hashlib.scrypt(password.encode(), salt=salt, n=32768, r=8, p=1, maxmem=64 << 20)
    return salt.hex() + ":" + value.hex()


def valid_password(password, saved):
    salt = bytes.fromhex(saved.split(":", 1)[0])
    return len(password) <= 256 and secrets.compare_digest(saved, hash_password(password, salt))


def token_digest(token):
    return hashlib.sha256(token.encode()).hexdigest()


def find_user(token):
    if not token or len(token) != 43:
        return None
    with db() as c:
        row = c.execute("""
          SELECT u.name, u.role FROM users u JOIN sessions s ON u.name=s.username
          WHERE s.token=? AND s.expires>? AND u.enabled=1
        """, (token_digest(token), int(time.time()))).fetchone()
        return dict(row) if row else None


def crypt(c):
    return Fernet(KEY_FILE.read_bytes())


def encrypt(c, value):
    return crypt(c).encrypt(encode(value).encode())


def decrypt(c, value):
    return json.loads(crypt(c).decrypt(value))


def parse_cards(value):
    cards = set()
    if not isinstance(value, str) or not 1 <= len(value) <= 1024:
        raise ValueError("卡号使用 0-3,6 这样的格式")
    for part in value.split(","):
        match = re.fullmatch(r"\s*([0-9]{1,3})(?:\s*-\s*([0-9]{1,3}))?\s*", part)
        if not match:
            raise ValueError("卡号使用 0-3,6 这样的格式")
        first, last = int(match[1]), int(match[2] or match[1])
        if first > last or last > 255:
            raise ValueError("卡号范围须在 0–255")
        cards.update(range(first, last + 1))
    return sorted(cards)


def verify_license(document, installation):
    if set(document) != {"installation", "npu_limit", "expires", "signature"}:
        raise ValueError("License 文件字段无效")
    payload = {k: document[k] for k in ("installation", "npu_limit", "expires")}
    if payload["installation"] != installation:
        raise ValueError("License 与当前安装标识不匹配")
    if type(payload["npu_limit"]) is not int or not 1 <= payload["npu_limit"] <= MAX_LICENSE_CARDS:
        raise ValueError("License 卡数无效")
    if type(payload["expires"]) is not int or payload["expires"] <= time.time():
        raise ValueError("License 已过期或有效期无效")
    key_path = Path(os.environ.get("TOOLCHAIN_LICENSE_PUBLIC_KEY", "/etc/toolchain/license-public.pem"))
    if not key_path.is_file():
        raise ValueError("服务端尚未配置 License 验签公钥")
    try:
        key = serialization.load_pem_public_key(key_path.read_bytes())
        if not isinstance(key, Ed25519PublicKey):
            raise ValueError("invalid key")
        key.verify(base64.b64decode(document["signature"], validate=True), encode(payload).encode())
    except Exception as exc:
        raise ValueError("License 签名无效") from exc
    return payload


def license_info(c):
    installation = c.execute("SELECT value FROM meta WHERE key='installation'").fetchone()[0]
    result = {"installation": installation, "npu_limit": 0, "expires": None, "state": "missing"}
    row = c.execute("SELECT value FROM meta WHERE key='license'").fetchone()
    if row:
        try:
            result.update(verify_license(json.loads(row[0]), installation), state="licensed")
        except ValueError:
            result["state"] = "invalid"
    result["registered"] = sum(len(json.loads(row[0])["cards"]) for row in c.execute("SELECT config FROM hosts"))
    result["in_use"] = c.execute("SELECT count(*) FROM leases").fetchone()[0]
    result["available"] = max(0, result["npu_limit"] - result["in_use"])
    return result


def finish(c, job_id, status, message):
    c.execute("UPDATE jobs SET status=?, message=?, secret=NULL WHERE id=?", (status, message, job_id))
    if status != "cleanup-required":
        c.execute("DELETE FROM leases WHERE job_id=?", (job_id,))
