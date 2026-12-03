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
    password = tmp_path / "admin"
    password.write_text("test-admin-pass")
    monkeypatch.setenv("TOOLCHAIN_ADMIN_PASSWORD_FILE", str(password))
    store.init()
    admin = TestClient(app)
    res = admin.post("/api/login", json={"name": "admin", "password": "test-admin-pass"})
    assert res.status_code == 200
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
    payload = {"tool": "model", "task": "运行轻量任务", "nodes": [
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
