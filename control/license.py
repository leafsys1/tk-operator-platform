import argparse
import base64
import json
from datetime import datetime
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from .store import MAX_LICENSE_CARDS, encode


def main():
    parser = argparse.ArgumentParser(description="签发算力调优工具链 License")
    parser.add_argument("--issuer-key", type=Path, required=True, help="离线 Ed25519 私钥")
    parser.add_argument("--installation", required=True)
    parser.add_argument("--cards", type=int, required=True)
    parser.add_argument("--expires", required=True, help="包含时区的 ISO 8601 时间")
    args = parser.parse_args()
    expiry = datetime.fromisoformat(args.expires)
    if expiry.tzinfo is None or not 1 <= args.cards <= MAX_LICENSE_CARDS:
        parser.error("需提供有效卡数且到期时间需包含时区")
    payload = {"installation": args.installation, "npu_limit": args.cards, "expires": int(expiry.timestamp())}
    key = serialization.load_pem_private_key(args.issuer_key.read_bytes(), password=None)
    if not isinstance(key, Ed25519PrivateKey):
        parser.error("签发私钥类型必须为 Ed25519")
    payload["signature"] = base64.b64encode(key.sign(encode(payload).encode())).decode()
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
