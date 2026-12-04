# 算力调优工具链 · 许可签发台

独立部署在签发方内网。管理员按客户安装标识、总授权卡数和到期日生成 Ed25519 签名的 JSON，可按客户或安装标识查询记录并再次下载。客户管理员在算力调优工具链的「平台管理 → License 授权」导入文件。到期日按北京时间当日 23:59:59 计算。

## Docker 部署

签发机需要 Docker Engine 和 Docker Compose。克隆此分支并创建目录。

```bash
git clone --single-branch --branch license-issuer https://github.com/leafsys1/tk-operator-platform.git license-issuer
cd license-issuer
sudo install -d -m 0750 -o root -g 28431 keys
sudo install -d -m 0700 -o 28431 -g 28431 state
```

以 root 所有、组 28431 可读（0440）安装以下四个文件到 `keys/`。

| 文件 | 用途 |
| --- | --- |
| issuer.pem | 签发方已有的 Ed25519 私钥，PEM 格式 |
| verifier.pem | 与客户工具链部署的验签公钥相同的 Ed25519 公钥 |
| https.key | 签发台 HTTPS 服务器私钥 |
| https.crt | 公司客户端信任的 HTTPS 证书，SAN 包含访问域名或 IP |

生成一次性初始化码。在 `.env` 中配置实际内网地址和允许的来源网段。下列地址是文档示例。

```bash
sudo sh -c 'set -C; umask 077; openssl rand -hex 24 > keys/setup-code'
sudo chown root:28431 keys/setup-code
sudo chmod 0440 keys/setup-code
cat > .env <<'ENV'
ISSUER_BIND_IP=192.0.2.10
ISSUER_PORT=18443
ISSUER_ORIGIN=https://192.0.2.10:18443
ISSUER_NETWORK=192.0.2.0/24,198.51.100.0/24
ENV
docker compose up -d --build
docker compose exec issuer cat /issuer-keys/setup-code
```

在防火墙对相应来源放行 TCP 端口，浏览器使用与 `ISSUER_ORIGIN` 一致的地址。首次打开页面，输入初始化码并设置管理员密码。签发私钥只部署在签发机，向客户交付签名后的 JSON 和对应验签公钥。

SQLite 记录、管理员和会话保存在 `state/issuer.db`。迁移时保存数据的一致性备份及签发端密钥。工具链主系统在同仓库的 [main 分支](https://github.com/leafsys1/tk-operator-platform/tree/main)。
