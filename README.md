<p align="center">
  <img src="shell/tanku-logo.png" alt="天宽科技" width="180">
</p>

# 算力调优工具链

在同一个 Web 入口提交模型适配和算子任务。两套工作台分别配置 dsh 模型供应商与计算资源，可通过多跳 SSH 在昇腾 NPU 或沐曦 GPU 上执行任务。

[Docker Hub 镜像](https://hub.docker.com/r/leafsys1/tk-operator-platform/tags) · [版本记录](CHANGELOG.md) · [历史文档](docs/README.md)

## Docker 部署

以下命令部署 Docker Hub 发布的 1.1.10 镜像（`linux/amd64`）。控制台主机需要 Docker Engine 和 Docker Compose，算力主机需要 Docker 及对应的 CANN 或 MACA 镜像。

```bash
git clone --branch v1.1.10 https://github.com/leafsys1/tk-operator-platform.git
cd tk-operator-platform

sudo install -d -m 0700 state secrets
printf 'TOOLCHAIN_HOST_STATE=%s/state\n' "$PWD" > .env
docker compose pull
docker compose up -d --no-build --wait
```

需要自行构建时，在上述源码目录执行 `docker compose build web`。

打开 `http://127.0.0.1:18080/`。全新实例显示「初始化管理员」。在部署机运行 `docker compose exec web cat /state/setup-token`，将一次性初始化码填入页面并设置密码。管理员账号默认为 `admin`，可在首次启动前通过 `TOOLCHAIN_ADMIN_USER` 设置。旧版升级时，仍在使用自动生成初始密码的管理员使用原初始密码完成一次设密，已有自定义密码的账号照常登录。

Compose 启动独立的 Web 服务和调度器。调度器读取部署机的 Docker socket 创建一次性任务容器。

通过反向代理提供 HTTPS 时，请在代理上终止 TLS、保留原始 Host，并在 Compose 环境中设置 `TOOLCHAIN_ALLOWED_HOSTS` 和 `TOOLCHAIN_HTTPS_HOSTS`。需要使用宿主机网络与来源网段限制的部署可叠加 `compose.ingress.yaml`，并显式配置 `TOOLCHAIN_ALLOWED_CIDRS`。

迁移部署时，可使用 `docker save` 和 `docker load` 传递镜像，再用同一 Compose 文件启动。

## 配置和使用

1. 在 **账号管理** 创建普通用户或其他管理员，管理登录权限。
2. 在 **模型供应商** 分别配置模型适配和算子任务的 API 地址、模型 ID、协议和密钥。支持 OpenAI Chat Completions 与 Anthropic Messages 兼容接口。
3. 在 **算力资源池** 批量登记机器。填写 SSH 目标与按顺序排列的跳板机，每段分别配置密码或私钥。登记时自动识别机器并记录每段 SSH 主机指纹。后续连接会核对已记录的指纹。如需预先核验，可在高级选项中指定可信的 SHA-256 指纹。按设备索引配置范围，例如 `0-3,6`，并勾选可使用该算力的模块。任务启动时检查 CPU 架构、加速栈、本地镜像和基础依赖，选择兼容镜像并部署任务容器。部署方可通过 `TOOLCHAIN_IMAGE_CATALOG` 提供按「加速器/架构/模块」索引的受信镜像列表，远程拉取条目使用完整 SHA-256 镜像摘要。
   目标机和每台跳板机均可选择未加密的 OpenSSH 或 PEM 私钥文件（不超过 32 KiB）、粘贴私钥全文或填写 SSH 密码。每一跳选择一种方式。编辑时，连接信息未改且凭据留空会保留已有凭据。
4. 管理员导入有效 License 后，用户可在任务页面选择一台或多台计算机及各自的设备。调度器为两个工作台统一分配额度和预留设备。任务完成后可在页面查看远程退出码、执行输出和清理结果。

昇腾按 `/dev/davinciN` 设备编号登记。沐曦按 `mx-smi -L` 的 GPU 索引登记，运行时通过 PCI 地址定位该设备的 DRM 节点。计算机应预置任务依赖和可写的专用工作目录，可用 `TOOLCHAIN_REMOTE_ROOT` 指定。跨机训练或推理还需要部署方配置节点间网络和对应的运行镜像。

## License 和持久化

未导入有效 License 时可用设备数为 **0**。两个工作台共享同一个已授权设备额度。License 按安装标识、授权设备数和到期时间验证 Ed25519 签名，签发方应离线保管私钥。

内部签发系统源码在独立分支 [license-issuer](https://github.com/leafsys1/tk-operator-platform/tree/license-issuer)。部署时将签发公钥放到 `secrets/license-public.pem`。管理员从 License 页面取得安装标识，再导入签发方生成的 JSON 文件。签发方可使用源码中的 `python -m control.license --help` 查看签发参数。

备份或迁移时，请一起保存 `state/toolchain.db` 和 `state/encryption.key`。管理员可将归档资料导入同一个工作台。模型和算子的历史数据库快照分别放在 `legacy-data/model/platform.db`、`legacy-data/operator/opx.db`。两个模块共用侧栏导航，每个菜单项对应一个独立页面。模型适配的总览、迁移看板、语料库和交付产物支持直接打开、刷新和浏览器前进后退，同一会话内切换页面会保留列表筛选条件。模型总览、迁移流程、语料库与交付产物，以及算子的阶段看板、测试管理和任务详情都在各自的工作台内。两个模块都从「新建任务」填写要求、选择节点和卡号，并从「执行记录」查看日志和交付包。零授权时仍可看到本模块已登记的设备，选卡和提交处于禁用状态。管理员在「平台管理 → 调用消耗」查看两个模块的调用、输入和输出 Token，按来源核对 dsh 计量、历史迁移报告和历史算子记录。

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

## 复现与算子工作流

按模型或算子名称提交任务，系统先查找当前用户已验证的脚本包。管理员还可复用已导入的历史模型交付包。复现失败或验收要求变化时，dsh 读取原文件和现场输出继续适配。新产物在重新创建的任务容器中执行验证，成功后提供 ZIP 下载。模型权重目录由部署参数 `TOOLCHAIN_MODEL_ROOT` 指定，支持按模型仓库名组织。

算子工作流使用原项目的 AGENTS.md、Skill、角色和依赖。使用部署工具将已有的原算子工作区装入调度器状态目录，安装时按项目锁文件核对 Skill 和角色：
```bash
python -m control.install_operator_workflow /path/to/cann-ops operator/ops/dsh/skills.lock "$TOOLCHAIN_HOST_STATE/operator-workflow"
```
