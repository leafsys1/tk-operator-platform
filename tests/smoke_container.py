"""Exercise the packaged web, runner, dsh, and live SSH forwarding fixture."""
import base64
import http.cookiejar
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE, FIXTURE = sys.argv[1:3]
PASS = Path(os.environ["SMOKE_ADMIN_PASSWORD_FILE"]).read_text().strip()
PID = str(os.getpid())


def browser():
    return urllib.request.build_opener(urllib.request.ProxyHandler({}),
        urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))


def call(client, path, status=200, method="GET", data=None, origin=None):
    headers = {"Origin": origin or BASE} if method != "GET" else {}
    if data is not None:
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(BASE + path, method=method, headers=headers,
        data=json.dumps(data, ensure_ascii=False).encode() if data is not None else None)
    try:
        response = client.open(request, timeout=10)
    except urllib.error.HTTPError as error:
        response = error
    with response:
        content = response.read()
        assert response.status == status, (path, response.status, content[:500])
        return json.loads(content) if response.headers.get_content_type() == "application/json" else content


def api(client, endpoint, *args, **kwargs):
    return call(client, "/control/api/" + endpoint, *args, **kwargs)


admin, engineer, stranger = browser(), browser(), browser()
assert b"workbench.js" in call(admin, "/")
call(admin, "/healthz", status=204)
call(admin, "/model/api/jobs", status=401)
if api(admin, "setup")["required"]:
    setup_token = Path(os.environ["SMOKE_SETUP_TOKEN_FILE"]).read_text().strip()
    api(admin, "setup", status=403, method="POST", data={"token": "incorrect", "password": PASS})
    api(admin, "setup", status=201, method="POST", data={"token": setup_token, "password": PASS})
assert api(admin, "setup")["required"] is False
api(admin, "login", status=403, method="POST", data={"name": "admin", "password": PASS},
    origin="https://other.example.test")
api(admin, "login", method="POST", data={"name": "admin", "password": PASS})
installation = api(admin, "license")["installation"]
assert api(admin, "license")["npu_limit"] == 0
assert api(admin, "resources?tool=model")["hosts"] == []
assert api(admin, "resources?tool=operator")["hosts"] == []
for name, agent in ((f"engineer-{PID}", engineer), (f"stranger-{PID}", stranger)):
    api(admin, "users", status=201, method="POST", data={"name": name, "password": "fixture-user-password"})
    api(agent, "login", method="POST", data={"name": name, "password": "fixture-user-password"})
call(engineer, "/operator/api/tasks", status=403)
assert b"<html" in call(admin, "/model/")
assert b'id="workspace"' in call(admin, "/operator/")
call(admin, "/model/api/jobs", status=503, method="POST", data={"model": "fixture"})
api(engineer, "license", status=403)
with urllib.request.urlopen(FIXTURE + ":8080/inventory", timeout=5) as response:
    fingerprints = json.load(response)
fixture_host = FIXTURE.removeprefix("http://")


def node(port, cards):
    return {"name": "node" + str(port), "cards": cards,
            "target": {"host": "127.0.0.1", "port": port, "user": "fixture",
                       "host_key": fingerprints[str(port)], "password": "fixture-login-only"},
            "jumps": [{"host": fixture_host, "port": 2222, "user": "fixture",
                       "host_key": fingerprints["2222"], "password": "fixture-login-only"}],
            "tools": ["model", "operator"]}


hosts = api(admin, "hosts", 200, "PUT", [node(2223, "0-3"), node(2224, "0-3")])
selections = [{"host_id": host["id"], "cards": "0,1"} for host in hosts]
api(engineer, "jobs", 409, "POST", {"tool": "model", "task": "无授权禁止派发", "nodes": selections})
payload = {"installation": installation, "npu_limit": 4, "expires": int(time.time()) + 900}
with (Path(os.environ["SMOKE_ADMIN_PASSWORD_FILE"]).parent / "../license-payload.json").resolve().open("wb") as f:
    f.write(json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode())
    file = f.name
signature = subprocess.check_output(["openssl", "pkeyutl", "-sign", "-rawin", "-inkey",
                                     os.environ["SMOKE_ISSUER_KEY"], "-in", file])
api(admin, "license", 400, "PUT", payload | {"npu_limit": 5, "signature": base64.b64encode(signature).decode()})
assert api(admin, "license", 200, "PUT",
           payload | {"signature": base64.b64encode(signature).decode()})["npu_limit"] == 4
probe = api(admin, "probe", 202, "POST", {"hosts": [host["id"] for host in hosts]})["id"]
routes = [("model", "mock-adapter", "fixture-model-key"), ("operator", "mock-operator", "fixture-operator-key")]
for tool, model, key in routes:
    api(admin, "providers/" + tool, 200, "PUT",
        {"name": "Fixture", "model": model, "url": FIXTURE + ":8080/v1", "key": key,
         "protocol": "openai-completions" if tool == "model" else "anthropic-messages"})

def wait_job(client, job_id, limit=160):
    deadline = time.monotonic() + limit
    while time.monotonic() <= deadline:
        record = api(client, "jobs/" + job_id)
        if record["status"] not in ("queued", "running", "cancelling"):
            return record
        time.sleep(1.5)
    raise AssertionError(("job timeout", record))


probe_result = wait_job(admin, probe)
assert probe_result["status"] == "succeeded", probe_result
assert "fixture-2223" in probe_result["log"] and "fixture-2224" in probe_result["log"]
print("HTTP_LOGIN_RBAC_CSRF_ZERO_WITHOUT_LICENSE_SIGNED_LIMIT_AND_TWO_HOP_PROBE_OK", flush=True)
for tool, model, _ in routes:
    job = api(engineer, "jobs", 202, "POST", {"tool": tool, "subject": "fixture/example", "task": "并行执行测试命令", "nodes": selections})["id"]
    api(stranger, f"jobs/{job}", status=404)
    other = "operator" if tool == "model" else "model"
    api(stranger, "jobs", 409, "POST", {"tool": other, "task": "两个工具共享可用卡额度", "nodes": [
        {"host_id": hosts[0]["id"], "cards": "2"}
    ]})
    result = wait_job(engineer, job)
    assert result["status"] == "succeeded", result
    for expected in ("FIXTURE_REMOTE_RANK_OK 2223", "FIXTURE_REMOTE_RANK_OK 2224",
                     "FIXTURE_DSH_FINAL " + model, "远程容器已清理"):
        assert expected in result["log"], (expected, result)
    assert api(admin, "license")["in_use"] == 0
    print(f"DSH_{tool.upper()}_PARALLEL_TWO_HOSTS_TWO_CARDS_CLEANUP_OK", flush=True)

for tool, _, _ in routes:
    payload = {"tool": tool, "subject": "fixture/example", "task": "并行执行测试命令", "nodes": selections}
    repeated = api(engineer, "jobs", 202, "POST", payload)["id"]
    result = wait_job(engineer, repeated)
    assert result["status"] == "succeeded" and result["has_package"], result["message"]
    assert "复现脚本" in result["message"] and "[dsh] 已开始执行" not in result["log"]
    assert call(engineer, "/control/api/jobs/" + repeated + "/package").startswith(b"PK")
    print(tool, "REPLAY_WITHOUT_LLM_AND_PACKAGE_OK", flush=True)

if os.environ.get("SMOKE_FIXTURE_NAME"):
    subprocess.run(["docker", "exec", os.environ["SMOKE_FIXTURE_NAME"], "touch", "/tmp/fixture-fail-one-replay"], check=True)
    payload = {"tool": "model", "subject": "fixture/example", "task": "并行执行测试命令", "nodes": selections}
    repaired = api(engineer, "jobs", 202, "POST", payload)["id"]
    result = wait_job(engineer, repaired)
    assert result["status"] == "succeeded" and result["has_package"], result["message"]
    assert "复现失败" in result["log"] and "[dsh] 已开始执行" in result["log"]
    print("FAILED_REPLAY_AGENT_REPAIR_REVERIFY_OK", flush=True)
