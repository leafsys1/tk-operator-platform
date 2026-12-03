import json
import socket
import sys


def main():
    if len(sys.argv) != 2 and len(sys.argv) != 3:
        raise SystemExit("用法: compute list 或 compute <节点编号|all> '<远程命令>'")
    request = {"node": sys.argv[1], "command": sys.argv[2] if len(sys.argv) == 3 else ""}
    with socket.socket(socket.AF_UNIX) as client:
        client.connect("/work/compute.sock")
        client.sendall(json.dumps(request).encode() + b"\n")
        with client.makefile("r", encoding="utf-8") as response:
            result = json.load(response)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
