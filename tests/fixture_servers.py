"""Isolated acceptance fixtures. SSH authenticates and forwards real SSH channels.
Remote Docker/device commands return fixture responses and never execute a workload.
"""
import base64
import hashlib
import json
import select
import socket
from pathlib import Path
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

import paramiko

PASSWORD = "fixture-login-only"
PORTS = (2222, 2223, 2224)
KEYS = {port: paramiko.RSAKey.generate(2048) for port in PORTS}
LOG_LOCK = threading.Lock()


def fingerprint(key):
    return "SHA256:" + base64.b64encode(hashlib.sha256(key.asbytes()).digest()).decode().rstrip("=")


class SSH(paramiko.ServerInterface):
    def __init__(self, port):
        self.port = port
        self.destinations = {}

    def check_auth_password(self, username, password):
        return paramiko.AUTH_SUCCESSFUL if (username, password) == ("fixture", PASSWORD) else paramiko.AUTH_FAILED

    def get_allowed_auths(self, username):
        return "password"

    def check_channel_request(self, kind, chanid):
        return paramiko.OPEN_SUCCEEDED if kind == "session" else paramiko.OPEN_FAILED_ADMINISTRATIVELY_PROHIBITED

    def check_channel_direct_tcpip_request(self, chanid, origin, destination):
        if self.port == PORTS[0] and destination in (("127.0.0.1", p) for p in PORTS[1:]):
            self.destinations[chanid] = destination
            return paramiko.OPEN_SUCCEEDED
        return paramiko.OPEN_FAILED_ADMINISTRATIVELY_PROHIBITED

    def check_channel_exec_request(self, channel, command):
        threading.Thread(target=self.execute, args=(channel, command.decode()), daemon=True).start()
        return True

    def execute(self, channel, command):
        # Paramiko sends the exec acceptance after its handler returns.
        time.sleep(0.025)
        if command == "cat /etc/machine-id":
            output = format(self.port, "032x")
        elif command == "uname -m":
            output = "x86_64"
        elif command == "npu-smi info -l":
            output = "NPU Name: fixture"
        elif command.startswith("docker image ls"):
            output = "fixture/ascend-pytorch:test"
        elif command.startswith("docker image inspect"):
            output = "linux amd64 sha256:" + "a" * 64
        elif command.startswith("sh -c") and "ls /dev/davinci" in command and "hostname" not in command:
            output = "/dev/davinci0\n/dev/davinci1\n/dev/davinci2\n/dev/davinci3"
        elif command.startswith("sh -c") and "hostname" in command:
            output = f"fixture-{self.port}\n/dev/davinci0\n/dev/davinci1"
        elif command.startswith("stat -c %g "):
            output = "\n".join("1001" for _ in command.split()[3:])
        elif command.startswith("bash -c") and "docker run" in command:
            if "--device /dev/davinci0" not in command or "--device /dev/davinci2" in command:
                channel.send_exit_status(3)
                channel.close()
                return
            output = "fixture-container-id"
        elif command.startswith("docker run --rm --network none --read-only"):
            output = ""
        elif command.startswith("docker logs "):
            output = "TK_NPU_LEASE_READY"
        elif command.startswith("docker exec "):
            flag = Path("/tmp/fixture-fail-one-replay")
            if "bash reproduce.sh" in command and flag.exists():
                try:
                    flag.unlink()
                except FileNotFoundError:
                    pass
                else:
                    channel.sendall(b"FIXTURE_REPLAY_VALIDATION_FAILED\n")
                    channel.send_exit_status(1)
                    channel.shutdown_write()
                    return
            output = f"FIXTURE_REMOTE_RANK_OK {self.port}"
        elif command.startswith("sh -c") and "docker ps" in command:
            output = ""
        else:
            channel.send_exit_status(4)
            channel.close()
            return
        channel.sendall((output + "\n").encode())
        channel.send_exit_status(0)
        channel.shutdown_write()


def relay(channel, address):
    with socket.create_connection(address, timeout=8) as target:
        target.settimeout(None)
        while True:
            readable, _, _ = select.select([channel, target], [], [], 10)
            if channel.closed:
                return
            for source in readable:
                data = source.recv(32768)
                if not data:
                    return
                (target if source == channel else channel).sendall(data)


def connection(sock, port):
    with paramiko.Transport(sock) as transport:
        transport.add_server_key(KEYS[port])
        server = SSH(port)
        transport.start_server(server=server)
        channels = []
        while transport.is_active():
            channel = transport.accept(0.5)
            if channel is None:
                continue
            channels.append(channel)
            address = server.destinations.get(channel.get_id())
            if address:
                threading.Thread(target=relay, args=(channel, address), daemon=True).start()


def listen(port):
    with socket.create_server(("0.0.0.0", port)) as listener:
        while True:
            conn, _ = listener.accept()
            threading.Thread(target=connection, args=(conn, port), daemon=True).start()


class Provider(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path != "/inventory":
            self.send_error(404)
            return
        data = json.dumps({port: fingerprint(key) for port, key in KEYS.items()}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        protocols = {"/v1/chat/completions": "openai", "/v1/messages": "anthropic"}
        protocol = protocols.get(urlsplit(self.path).path)
        if not protocol:
            self.send_error(404)
            return
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        model = body["model"]
        expected = {"mock-adapter": "fixture-model-key", "mock-operator": "fixture-operator-key"}
        key = self.headers.get("x-api-key") if protocol == "anthropic" else self.headers.get("Authorization", "").removeprefix("Bearer ")
        if key != expected.get(model):
            self.send_error(403)
            return
        functions = [tool.get("function", tool) for tool in body.get("tools", [])]
        roles = [message["role"] for message in body["messages"]]
        completed = "tool" in roles or any(
            item.get("type") == "tool_result" for message in body["messages"]
            if isinstance(message.get("content"), list) for item in message["content"] if isinstance(item, dict)
        )
        with LOG_LOCK:
            print("FIXTURE_PROVIDER", protocol, model, [tool["name"] for tool in functions], roles, flush=True)
        shell = next((tool for tool in functions if tool["name"].lower() == "bash"), None)
        args = None
        if shell and not completed:
            args = {"command": "mkdir -p delivery && printf '%s\n' 'echo FIXTURE_WORKFLOW' >delivery/reproduce.sh && chmod 755 delivery && chmod 644 delivery/reproduce.sh && compute all 'echo FIXTURE_WORKFLOW'", "description": "Run isolated fixture tasks"}
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        if protocol == "openai":
            self.openai(model, shell, args)
        else:
            self.anthropic(model, shell, args)

    def send_event(self, payload, kind=None):
        if kind:
            self.wfile.write(f"event: {kind}\n".encode())
        self.wfile.write(b"data: " + json.dumps(payload).encode() + b"\n\n")

    def openai(self, model, shell, args):
        if args:
            delta = {"role": "assistant", "tool_calls": [{
                "index": 0, "id": "fixture_call", "type": "function",
                "function": {"name": shell["name"], "arguments": json.dumps(args)},
            }]}
            finish = "tool_calls"
        else:
            delta = {"role": "assistant", "content": "FIXTURE_DSH_FINAL " + model}
            finish = "stop"
        for piece, reason in [(delta, None), ({}, finish)]:
            self.send_event({"id": "fixture-completion", "object": "chat.completion.chunk",
                             "created": int(time.time()), "model": model,
                             "choices": [{"index": 0, "delta": piece, "finish_reason": reason}]})
        self.wfile.write(b"data: [DONE]\n\n")

    def anthropic(self, model, shell, args):
        events = [("message_start", {"message": {
            "id": "msg_fixture", "type": "message", "role": "assistant", "model": model, "content": [],
            "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 5, "output_tokens": 0},
        }})]
        if args:
            block = {"type": "tool_use", "id": "toolu_fixture", "name": shell["name"], "input": {}}
            delta = {"type": "input_json_delta", "partial_json": json.dumps(args)}
        else:
            block = {"type": "text", "text": ""}
            delta = {"type": "text_delta", "text": "FIXTURE_DSH_FINAL " + model}
        events.extend([
            ("content_block_start", {"index": 0, "content_block": block}),
            ("content_block_delta", {"index": 0, "delta": delta}),
            ("content_block_stop", {"index": 0}),
            ("message_delta", {"delta": {"stop_reason": "tool_use" if args else "end_turn", "stop_sequence": None},
                               "usage": {"output_tokens": 10}}),
            ("message_stop", {}),
        ])
        for kind, data in events:
            self.send_event({"type": kind, **data}, kind)


if __name__ == "__main__":
    for port in PORTS:
        threading.Thread(target=listen, args=(port,), daemon=True).start()
    ThreadingHTTPServer(("0.0.0.0", 8080), Provider).serve_forever()
