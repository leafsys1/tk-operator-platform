import http.client
import os

port = int(os.environ.get("TOOLCHAIN_LISTEN_PORT", "18080"))
host = os.environ.get("TOOLCHAIN_ALLOWED_HOSTS", "localhost:18080").split(",")[0]
connection = http.client.HTTPConnection("127.0.0.1", port, timeout=4)
connection.request("GET", "/healthz", headers={"Host": host})
raise SystemExit(0 if connection.getresponse().status == 204 else 1)
