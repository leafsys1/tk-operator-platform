import base64
import json
import time
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from fastapi.testclient import TestClient

from control import store
from control.api import app


@pytest.fixture
def environment(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "STATE", tmp_path)
    monkeypatch.setattr(store, "JOBS", tmp_path / "jobs")
    monkeypatch.setattr(store, "KEY_FILE", tmp_path / "encryption.key")
    monkeypatch.setenv("TOOLCHAIN_ADMIN_USER", "admin")
    store.init()
    admin = TestClient(app)
    res = admin.post("/api/setup", json={
        "token": store.setup_token_path().read_text().strip(), "password": "test-admin-pass",
    })
    assert res.status_code == 201
    for name in ("engineer", "second"):
        row = admin.post("/api/users", json={"name": name, "password": "test-user-pass"})
        assert row.status_code == 201
    engineer = TestClient(app)
    assert engineer.post("/api/login", json={"name": "engineer", "password": "test-user-pass"}).status_code == 200
    second = TestClient(app)
    assert second.post("/api/login", json={"name": "second", "password": "test-user-pass"}).status_code == 200
    return admin, engineer, second


def host(i, cards):
    return {
        "name": "test-" + str(i), "machine_id": format(i, "032x"), "cards": cards,
        "target": {"host": f"node{i}.example.test", "port": 2200 + i, "user": "compute",
                   "host_key": "SHA256:" + str(i) * 43, "password": "target-secret"},
        "jumps": [{"host": "jump.example.test", "user": "jump",
                   "host_key": "SHA256:" + "a" * 43, "password": "jump-secret"}],
        "runtimes": {"model": {"image": "model:test"}, "operator": {"image": "operator:test", "network": "host"}},
    }


def test_no_license_and_inventory(environment):
    admin, engineer, _ = environment
    assert admin.get("/api/license").json()["npu_limit"] == 0
    rsp = admin.put("/api/hosts", json=[host(1, "0-4"), host(2, "0-3")])
    assert rsp.status_code == 200
    assert admin.get("/api/license").json()["registered"] == 9
    assert engineer.get("/api/resources?tool=model").json()["hosts"] == []
    assert engineer.post("/api/jobs", json={"tool": "model", "task": "运行测试任务", "nodes": [
        {"host_id": rsp.json()[0]["id"], "cards": "0"}
    ]}).status_code == 409
    assert engineer.put("/api/hosts", json=[host(3, "0")]).status_code == 403
    for endpoint in ("hosts", "providers", "license", "users"):
        assert "target-secret" not in admin.get("/api/" + endpoint).text
    assert engineer.get("/api/hosts").status_code == 403
    assert b"target-secret" not in (store.STATE / "toolchain.db").read_bytes()


def sign(admin, monkeypatch, tmp_path, npu_limit):
    issuer = Ed25519PrivateKey.generate()
    public = tmp_path / "public.pem"
    public.write_bytes(issuer.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo))
    monkeypatch.setenv("TOOLCHAIN_LICENSE_PUBLIC_KEY", str(public))
    payload = {"installation": admin.get("/api/license").json()["installation"],
               "npu_limit": npu_limit, "expires": int(time.time() + 600)}
    signature = base64.b64encode(issuer.sign(store.encode(payload).encode())).decode()
    return payload | {"signature": signature}


def test_signed_license(environment, monkeypatch, tmp_path):
    admin, _, _ = environment
    signed = sign(admin, monkeypatch, tmp_path, 12)
    assert admin.put("/api/license", json=signed | {"npu_limit": 13}).status_code == 400
    assert admin.put("/api/license", json=signed | {"installation": "other"}).status_code == 400
    assert admin.put("/api/license", json=signed).json()["npu_limit"] == 12
    assert admin.put("/api/hosts", json=[host(1, "0-5"), host(2, "0-5")]).status_code == 200


def test_multi_host_leases_and_access(environment, monkeypatch, tmp_path):
    admin, engineer, second = environment
    assert admin.put("/api/license", json=sign(admin, monkeypatch, tmp_path, 6)).status_code == 200
    rows = admin.put("/api/hosts", json=[host(1, "0-3"), host(2, "0-3")]).json()
    for tool, model in (("model", "model-a"), ("operator", "model-b")):
        assert admin.put(f"/api/providers/{tool}", json={
            "name": "fixture", "url": "https://provider.example.test/v1", "model": model, "key": "provider-key",
        }).status_code == 200
    payload = {"tool": "model", "subject": "Example/Model", "task": "运行轻量任务", "nodes": [
        {"host_id": row["id"], "cards": "0,2-3"} for row in rows
    ]}
    job = engineer.post("/api/jobs", json=payload).json()["id"]
    assert admin.get("/api/license").json()["in_use"] == 6
    assert second.get("/api/jobs/" + job).status_code == 404
    assert second.post("/api/jobs", json=payload | {"tool": "operator", "nodes": [
        {"host_id": rows[0]["id"], "cards": "1"}
    ]}).status_code == 409
    assert second.get("/api/resources?tool=operator").json()["available"] == 0
    assert engineer.post("/api/jobs", json=payload | {"nodes": [
        {"host_id": rows[0]["id"], "cards": "8"}
    ]}).status_code == 400
    with store.db() as c:
        snapshot = store.decrypt(c, c.execute("SELECT secret FROM jobs WHERE id=?", (job,)).fetchone()[0])
        assert snapshot["provider"]["model"] == "model-a"
        assert [node["cards"] for node in snapshot["nodes"]] == [[0, 2, 3], [0, 2, 3]]
    assert engineer.post(f"/api/jobs/{job}/cancel").status_code == 200
    assert admin.get("/api/license").json()["in_use"] == 0
    assert engineer.get("/api/jobs/" + job).json()["subject"] == "Example/Model"
    assert engineer.get("/api/jobs?tool=model").json()[0]["task"] == "运行轻量任务"
    assert second.post("/api/jobs", json=payload | {"tool": "operator"}).status_code == 202


def test_account_disablement_and_bad_origin_headers(environment):
    admin, engineer, _ = environment
    assert admin.patch("/api/users/engineer", json={"enabled": False}).status_code == 200
    assert engineer.get("/api/session").status_code == 401
    assert admin.patch("/api/users/admin", json={"enabled": False}).status_code == 400
    invalid = admin.put("/api/providers/model", json={
        "name": "provider", "url": "http://example.test", "model": "abc", "key": {"secret": "never-echo"},
    })
    assert invalid.status_code == 422 and "never-echo" not in invalid.text


def test_card_ranges():
    assert store.parse_cards("3-5,0,4,7") == [0, 3, 4, 5, 7]
    for bad in ("", "8-6", "0, 999", "0,,1", "0 - x"):
        with pytest.raises(ValueError):
            store.parse_cards(bad)


def test_first_setup_is_one_time_and_keeps_existing_admin(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "STATE", tmp_path)
    monkeypatch.setattr(store, "JOBS", tmp_path / "jobs")
    monkeypatch.setattr(store, "KEY_FILE", tmp_path / "encryption.key")
    monkeypatch.setenv("TOOLCHAIN_ADMIN_USER", "first-admin")
    client = TestClient(app)
    store.init()
    path = store.setup_token_path()
    token = path.read_text().strip()
    assert path.stat().st_mode & 0o777 == 0o600
    store.init()
    assert path.read_text().strip() == token
    assert client.get("/api/setup").json() == {"required": True, "name": "first-admin"}
    payload = {"token": token, "password": "configured-pass"}
    assert client.post("/api/login", json={"name": "first-admin", "password": "configured-pass"}).status_code == 401
    assert client.post("/api/setup", json=payload | {"token": "错误初始化码"}).status_code == 403
    assert client.post("/api/setup", json=payload).status_code == 201
    assert client.get("/api/session").json() == {"name": "first-admin", "role": "admin"}
    assert client.post("/api/setup", json=payload).status_code == 409
    store.init()
    assert not path.exists()
    assert client.get("/api/setup").json() == {"required": False}
    assert TestClient(app).post("/api/login", json={
        "name": "first-admin", "password": "configured-pass",
    }).status_code == 200


@pytest.mark.parametrize("uses_initial", [True, False])
def test_upgrade_initial_admin_password(tmp_path, monkeypatch, uses_initial):
    monkeypatch.setattr(store, "STATE", tmp_path)
    monkeypatch.setattr(store, "JOBS", tmp_path / "jobs")
    monkeypatch.setattr(store, "KEY_FILE", tmp_path / "encryption.key")
    name = "upgrade-initial" if uses_initial else "upgrade-custom"
    monkeypatch.setenv("TOOLCHAIN_ADMIN_USER", name)
    initial_file = tmp_path / "old-bootstrap"
    initial_file.write_text("test-bootstrap-password\n")
    monkeypatch.setenv("TOOLCHAIN_LEGACY_ADMIN_PASSWORD_FILE", str(initial_file))
    current = "test-bootstrap-password" if uses_initial else "test-custom-password"
    store.init()
    with store.db(True) as db:
        db.execute("INSERT INTO users VALUES (?, 'admin', ?, 1)", (name, store.hash_password(current)))
        db.execute("INSERT INTO users VALUES ('upgrade-member', 'user', ?, 1)",
                   (store.hash_password("test-member-password"),))
        db.execute("INSERT INTO jobs(id,username,tool,kind,task,allocation,status,created,deadline) "
                   "VALUES ('1234567890abcdef1234567890abcdef', ?, 'model', 'run', '已有任务', '[]', 'succeeded', 1, 2)", (name,))
    existing = TestClient(app)
    assert existing.post("/api/login", json={"name": name, "password": current}).status_code == 200
    store.init()
    client = TestClient(app)
    if not uses_initial:
        assert client.get("/api/setup").json() == {"required": False}
        assert existing.get("/api/session").status_code == 200
        return
    assert client.get("/api/setup").json() == {"required": True, "name": name, "legacy": True}
    assert existing.get("/api/session").status_code == 401
    assert client.post("/api/login", json={"name": name, "password": current}).status_code == 403
    member = TestClient(app)
    assert member.post("/api/login", json={"name": "upgrade-member", "password": "test-member-password"}).status_code == 200
    assert client.post("/api/setup", json={"token": "wrong", "password": "test-new-password"}).status_code == 403
    assert client.post("/api/setup", json={"token": current, "password": current}).status_code == 400
    assert client.post("/api/setup", json={"token": current, "password": "test-new-password"}).status_code == 201
    assert client.get("/api/session").json() == {"name": name, "role": "admin"}
    assert client.get("/api/jobs/1234567890abcdef1234567890abcdef").json()["task"] == "已有任务"
    store.init()
    assert client.get("/api/setup").json() == {"required": False}
    assert client.post("/api/setup", json={"token": current, "password": "another-password"}).status_code == 409
    assert TestClient(app).post("/api/login", json={"name": name, "password": current}).status_code == 401


def test_enrolls_single_and_multihop_fingerprints_and_pins_on_edit(environment, monkeypatch):
    import socket
    from contextlib import ExitStack
    from threading import Event, Thread

    import paramiko
    import fixture_servers as fixture

    admin, _, _ = environment
    stop = Event()

    def serve(listener):
        while not stop.is_set():
            try:
                conn, _ = listener.accept()
            except socket.timeout:
                continue
            Thread(target=fixture.connection, args=(conn, listener.getsockname()[1]), daemon=True).start()

    with ExitStack() as stack:
        listeners = [stack.enter_context(socket.create_server(("127.0.0.1", 0))) for _ in range(3)]
        jump_port, target_port, single_port = [listener.getsockname()[1] for listener in listeners]
        ports = (jump_port, target_port, single_port)
        keys = dict(zip(ports, fixture.KEYS.values()))
        monkeypatch.setattr(fixture, "PORTS", ports)
        monkeypatch.setattr(fixture, "KEYS", keys)
        threads = [Thread(target=serve, args=(listener,), daemon=True) for listener in listeners]
        for listener in listeners:
            listener.settimeout(.2)
        for thread in threads:
            thread.start()
        try:
            def hop(port):
                return {"host": "127.0.0.1", "port": port, "user": "fixture", "password": fixture.PASSWORD}

            multi = {"name": "multi", "cards": "0", "target": hop(target_port), "jumps": [hop(jump_port)]}
            single = {"name": "single", "cards": "0", "target": hop(single_port)}
            assert admin.put("/api/hosts", json=[multi, single]).status_code == 200
            items = {item["name"]: item for item in admin.get("/api/hosts").json()}
            multi_id = items["multi"]["id"]
            assert items["multi"]["jumps"][0]["host_key"] == fixture.fingerprint(keys[jump_port])
            assert items["multi"]["target"]["host_key"] == fixture.fingerprint(keys[target_port])
            assert items["single"]["target"]["host_key"] == fixture.fingerprint(keys[single_port])

            saved = items["multi"]
            edit = {**multi, "id": multi_id, "machine_id": saved["machine_id"], "name": "renamed"}
            for entry in [edit["target"], *edit["jumps"]]:
                entry.pop("password")
            assert admin.put("/api/hosts", json=[edit]).status_code == 200

            edit["cards"] = "0,1"
            pinned = fixture.fingerprint(keys[target_port])
            keys[target_port] = paramiko.RSAKey.generate(2048)
            rejected = admin.put("/api/hosts", json=[edit])
            assert rejected.status_code == 400
            assert "SSH 主机指纹不匹配" in rejected.json()["detail"]
            after = next(item for item in admin.get("/api/hosts").json() if item["id"] == multi_id)
            assert after["target"]["host_key"] == pinned and after["cards"] == [0]
        finally:
            stop.set()
            for thread in threads:
                thread.join(timeout=1)


def test_workbench_counts_and_downloads_are_account_scoped(environment):
    admin, engineer, second = environment
    with store.db(True) as db:
        for n, user, tool, kind, status in [
            (1, "engineer", "model", "run", "succeeded"),
            (2, "engineer", "model", "probe", "succeeded"),
            (3, "second", "model", "run", "queued"),
            (4, "engineer", "operator", "run", "succeeded"),
        ]:
            job_id = f"{n:032x}"
            db.execute("""INSERT INTO jobs(id,username,tool,kind,task,allocation,status,created,deadline,subject)
                          VALUES(?,?,?,?,?,'[]',?,?,?,?)""",
                       (job_id,user,tool,kind,"private task",status,n,120,"fixture"))
            if n in (1,4):
                db.execute("INSERT INTO packages VALUES (?, 'fixture', 3)",(job_id,))
    output = store.JOBS / f"{1:032x}" / "output"
    output.mkdir(parents=True)
    (output / "reproduction.zip").write_bytes(b"PK")
    view = engineer.get("/api/workbench?tool=model").json()
    assert view["counts"] == {"succeeded":1}
    assert len(view["packages"]) == len(view["recent"]) == 1
    assert "private task" not in str(view)
    assert second.get("/api/workbench?tool=operator").json() == {"counts":{},"recent":[],"packages":[]}
    assert engineer.get("/api/workbench?tool=operator").json()["packages"] == []
    assert admin.get("/api/workbench?tool=model").json()["counts"] == {"queued":1,"succeeded":1}
