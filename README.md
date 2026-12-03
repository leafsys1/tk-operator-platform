<p align="center">
  <img src="shell/tanku-logo.png" alt="天宽科技" width="180">
</p>

# 算力调优工具链

在同一个 Web 入口提交模型适配和算子开发调优任务。两套工作台分别配置 dsh 模型供应商与计算资源，可通过多跳 SSH 在昇腾 NPU 或沐曦 GPU 上执行任务。

[Docker Hub 镜像](https://hub.docker.com/r/leafsys1/tk-operator-platform/tags) · [版本记录](CHANGELOG.md) · [历史文档](docs/README.md)

## Docker 部署

镜像为 `leafsys1/tk-operator-platform:1.0.1`，发布架构为 `linux/amd64`。控制台主机需要 Docker Engine 和 Docker Compose，算力主机需要 Docker 及对应的 CANN 或 MACA 镜像。

```bash
git clone https://github.com/leafsys1/tk-operator-platform.git
cd tk-operator-platform

sudo install -d -m 0700 state secrets
sudo sh -c 'umask 077; test -s secrets/admin-password || openssl rand -hex 24 >secrets/admin-password'
export TOOLCHAIN_HOST_STATE="$PWD/state"
docker compose pull
docker compose up -d --no-build --wait
```

打开 `http://127.0.0.1:18080/`，使用 `admin` 登录。初始密码可用 `sudo cat secrets/admin-password` 查看。Compose 启动独立的 Web 服务和调度器。调度器读取部署机的 Docker socket 创建一次性任务容器。

通过反向代理提供 HTTPS 时，请在代理上终止 TLS、保留原始 Host，并在 Compose 环境中设置 `TOOLCHAIN_ALLOWED_HOSTS` 和 `TOOLCHAIN_HTTPS_HOSTS`。需要使用宿主机网络与来源网段限制的部署可叠加 `compose.ingress.yaml`，并显式配置 `TOOLCHAIN_ALLOWED_CIDRS`。

从仓库构建镜像可执行 `docker compose build web`。迁移部署时，可使用 `docker save` 和 `docker load` 传递镜像，再用同一 Compose 文件启动。

## 配置和使用

1. 在 **账号管理** 创建普通用户或其他管理员，管理登录权限。
2. 在 **模型供应商** 分别配置模型适配和算子开发调优的 API 地址、模型 ID、协议和密钥。支持 OpenAI Chat Completions 与 Anthropic Messages 兼容接口。
3. 在 **算力资源池** 批量登记机器。填写机器标识、SSH 目标与按顺序排列的跳板机，每段分别配置密码或私钥及 SHA-256 主机指纹。在计算机上以设备索引配置卡范围，例如 `0-3,6`，并为每个工作台指定目标机已有的运行镜像。
4. 管理员导入有效 License 后，用户可在任务页面选择一台或多台计算机及各自的设备。调度器为两个工作台统一分配额度和预留设备。任务完成后可在页面查看远程退出码、执行输出和清理结果。

昇腾按 `/dev/davinciN` 设备编号登记。沐曦按 `mx-smi -L` 的 GPU 索引登记，运行时通过 PCI 地址定位该设备的 DRM 节点。计算机应预置任务依赖和可写的专用工作目录，可用 `TOOLCHAIN_REMOTE_ROOT` 指定。跨机训练或推理还需要部署方配置节点间网络和对应的运行镜像。

## License 和持久化

未导入有效 License 时可用设备数为 **0**。两个工作台共享同一个已授权设备额度。License 按安装标识、授权设备数和到期时间验证 Ed25519 签名，签发方应离线保管私钥。

部署时将签发公钥放到 `secrets/license-public.pem`。管理员从 License 页面取得安装标识，再导入签发方生成的 JSON 文件。签发方可使用源码中的 `python -m control.license --help` 查看签发参数。

备份或迁移时，请一起保存 `state/toolchain.db` 和 `state/encryption.key`。管理员可以导入旧工作台的历史资料供只读浏览。模型历史快照可放在 `legacy-data/model/platform.db`，算子历史快照可放在 `legacy-data/operator/opx.db`。两个工作台的新计算任务从统一入口提交。

## 验证范围

- 独立 Docker 主机导入同一版本镜像，通过浏览器登录，验证两个模块的任务提交、普通用户权限、License 到期和重启后的作业记录。
- 两套模块均通过真实两跳 SSH 在单张沐曦 C600-U GPU 上完成计算并与 CPU 参考结果一致。
- 双机多卡并行派发与共享额度通过隔离测试。真实多机多卡验收仍待完成。

## 仓库结构

| 路径 | 内容 |
| --- | --- |
| [control/](control/) | 账号、License、资源池、dsh 调度和 SSH 执行 |
| [site/](site/) | 统一 Web 工作台 |
| [container/](container/) | Dockerfile 和运行时依赖锁 |
| [operator/](operator/) | 算子平台、历史任务 API 和工作区模板 |
| [model-platform/](model-platform/) | 模型迁移服务和历史复现资料入口 |
| [deploy/](deploy/) | 旧版独立部署和回退脚本 |
| [tests/](tests/) | 容器、权限、资源调度与设备映射验证 |
