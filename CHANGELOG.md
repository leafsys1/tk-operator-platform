# 变更记录

格式：`版本 — 日期 — 一句话`，下面列**影响运维的改动**（改文件/改配置/改行为），
纯文档修改不列。回退点看 git tag。

---

## v1.1.20 — 2026-12-07 — 记录失败原因并支持修复重试

- 模型适配和算子任务分别记录失败阶段、原因、Agent 回报和清理结果。清理重试保留原始失败信息。
- 昇腾设备占用时提前说明原因。有足够时间时，Agent 可保留工作区继续修复一次，交付仍须通过独立复验。
- 提高工作区容量，算子 Agent 直接读取编排 Skill 文件。

## v1.1.19 — 2026-12-07 — 对齐任务总览与运行记录

- 两个总览读取当前执行任务与可下载交付包，区分空库和数据读取错误。
- 算子阶段看板展示 dsh 阶段，测试管理补充独立复验交付。

## v1.1.18 — 2026-12-07 — 模型适配进度看板与迁移技能

- 进度看板按实际阶段推进。至少有 3 条可比成功记录时，基于历史阶段耗时估算剩余时间。
- 模型任务进入 Agent 路径时加载迁移 Skill 并回报阶段。

## v1.1.17 — 2026-12-07 — 统一逐行执行日志

- 模型适配与算子任务按时间、阶段和内容展示日志，实时刷新保留阅读位置。

## v1.1.16 — 2026-12-04 — 在 Agent 前验证兼容镜像

- 算子任务验证环境可创建子进程。模型任务在原镜像以外的昇腾环境里先验证实际 NPU 张量运算。环境自检失败时继续尝试候选镜像。

## v1.1.15 — 2026-12-04 — 网页真机验收修复

- 将选中的昇腾物理卡映射到容器内的逻辑设备序号。无历史交付包的模型也可查找分类目录中的本地权重。
- 支持包含子目录的交付包，并在保留环境约束的前提下支持同配置换卡复现。

## v1.1.14 — 2026-12-04 — 补齐昇腾单卡任务的设备访问

- 按已选设备的数字组 ID 授权容器访问昇腾设备，并只读挂载宿主机 DCMI 和 NPU 诊断工具。继续限制容器只映射选中的算力卡。

## v1.1.13 — 2026-12-04 — 自动回退适配环境

- 不再依赖算力主机的 docker-init。原镜像不能启动时尝试通过探测的候选镜像。缺少本地镜像时可从预配置目录按摘要拉取，后续仍按 Agent 修复与独立复验处理。

## v1.1.12 — 2026-12-04 — 恢复历史模型交付包的验证镜像

- 优先使用历史交付包记录的本地镜像 ID，按送测入口加载昇腾运行环境，并核验 NPU 加载结果。

## v1.1.11 — 2026-12-04 — 兼容旧版 Docker 的容器启动

- 目标机按完整本地镜像 ID 启动容器，兼容不支持 `--pull=never` 的 Docker 18.09。

## v1.1.10 — 2026-12-04 — 自动记录 SSH 主机指纹

- 算力登记时自动记录目标机与每一跳的 SSH 指纹，后续连接继续核验。编辑已有连接时保留已记录的指纹。

## v1.1.9 — 2026-12-04 — 工作台导航切换

- 通过侧栏下拉框在模型适配与算子任务之间切换，侧栏只显示所选工作台的任务菜单。平台管理仍作为管理员公共入口。

## v1.1.8 — 2026-12-04 — SSH 私钥文件

- 算力资源池支持在目标机和每一跳选取 SSH 私钥文件，也可粘贴私钥或输入 SSH 密码。文件读取与校验在浏览器内完成，保存时沿用已有的凭据加密存储。
- 已有连接的凭据留空时保留原值。

## v1.1.7 — 2026-12-04 — 统一工作台与共享算力

- 模型适配、算子任务和平台管理共用导航。任务页支持按模型名或编号查询，任务名称与完整执行要求分别展示。
- 首次访问用一次性初始化码设置管理员密码。两类任务在同一表单选机器和卡，共享授权额度。调用和 Token 用量在平台管理汇总。
- 任务支持环境探测、历史交付包复现、失败后交由 dsh 继续处理和重新验证。算子工作流可从独立安装包按锁文件部署。
- Compose 默认从 Docker Hub 使用版本化的 1.1.7 镜像。签发服务独立维护。

## v1.0.1 — 2026-12-03 — Docker 版与两套 dsh 工作台

- 增加统一 Docker Compose 部署、管理员与普通用户账号、分别配置的模型供应商，以及共享设备 License。无有效授权时可用设备为 0。
- 增加批量 SSH 资源登记、多跳连接、卡范围选择和多机设备派发。保留两个只读历史工作台。
- 支持昇腾与沐曦设备映射。两套 dsh 工作台在沐曦单设备完成真机功能验收，双机多卡在隔离环境验证。
- 更新公开部署示例，历史文档中的现场地址与目录均已改为示例值。

## v0.1.6 — 2026-11-04 — 详情弹窗的 Agent 记录标明来源

**问题**：回放任务的详情弹窗里，路线写着「复现包回放 · 不调用 Agent」，
下面却又列出「Agent 介入记录 · 共 N 轮动作」—— 两句话看着矛盾，评审会当 bug 报。

**真相**：那些记录是这条**复现包当初被救通时**留下的，本次确实没调 agent。
数据没错，是标题没说清楚。

**修法**：标题按 `result_json.agent_used` 分两种：
- `Agent 介入记录 · 本次任务`（本次真的调了）
- `Agent 介入记录 · 复现包生成过程（本次回放未调用 Agent）`

---

## v0.1.5 — 2026-11-04 — 复现包归档不再丢审计信息 + 交付包等待落地

### 1. 修复：回放会把复现包里的 Agent 记录冲掉

**现象**：`recipe.json` 里的 `agent`（轮数/根因/修法/LLM 用量）在模型第二次成功跑完后
变成 `null`，审计证据丢失。实测 Florence-2 与 yolo_x_layout 各丢一次。

**两层根因**：
1. 归档脚本以 **`probe.json`（最近一次探针输出）** 为基线合成 `recipe.json`，
   而 `probe.json` 里根本没有 `agent` 字段 —— 历史信息被整体覆盖；
2. payload 里无论有没有调 agent 都写 `{"used": false}`，进一步把它写死。

**修法**：基线改成 `recipe.json`（权威记录），只把「会随环境/入口变化的探针事实」
从 `probe.json` 刷新；`agent` 在本次没调 agent 时传 `null`（合并脚本跳过），
并新增 `last_run`（本次任务/时间/实际路径/轮数）。
**回填**：两台已知模型的 agent 记录已按交付包里的 `AGENT_REPORT.md` 原文恢复。

### 2. 修复：交付包「没生成」的误判

`make_delivery.py` 是**全量重建**（遍历 corpus_status 重建 100+ 个包，实测 3–5 分钟），
不是只生成当前这一个。立刻去 `ls _delivery/<pkg>` 会撞上「还没轮到」→ 误判未生成。
现在改为在算力机上**等它落地（最多 150s，5s 轮询）**，超时才 warn 并说明原因。

### 3. 记录：与同事的批处理脚本共用 `_delivery` / `_manifest`

算力机上 `_tools/final_accept.sh`、`deep_all.sh`、`batch_rescue.sh` 也在读写同一批目录，
与平台**没有互斥**。本平台只按自己的包名 rsync 回本地镜像，不删别人的包；
但别人触发的全量重建会覆盖同名包。见 `docs/04-known-issues.md` §2.6.4。

---

## v0.1.4 — 2026-11-04 — 模型迁移平台加 Agent 介入层（两条路线）

### 1. 新增：从没跑通过的模型，由 Agent 介入把流程跑通并出适配包

**行为变化**（运维必须知道）：

| 路线 | 触发条件 | 会不会调大模型 |
|---|---|---|
| `replay` 复现包回放 | 命中配方 + 环境指纹一致 + 入口哈希一致 | **不调**（0 次） |
| `agent` Agent 适配 | 无配方 / 指纹漂移 / 回放失败 | 调，上限 16 轮 |

判定在 `decide_route()`，结果写进 `jobs.route`，页面任务列表有小标签。
**回放失败会自动升级到 agent**，所以 `route=replay` 但 `result_json.agent_used=true`
是正常现象——实际路径看 `result_json.path`。

新增文件：
- `model-platform/agent_bridge.py`（392 行）——LLM 客户端 + JSON 动作解析 + 有界循环
- `compute-side/_probe/agent_exec.sh`——agent 的 `run_py` 在探针容器内执行的入口
- `model-platform/tests/`（32 条离线用例）——解析/路线判定/沙箱越界/循环边界
- `docs/06-agent-design.md`——设计、判定口径、真机实测数据、已知边界

需要配一个 API Key（600 权限）：`<_platform>/agent.key`，或设 `MODEL_AGENT_KEY_FILE`。
缺 key 时**不会静默降级**：页面会打 warn「Agent 未就绪：缺少 API Key」。
`GET /api/agent` 查当前生效配置。

### 2. 新增：环境指纹，让复现包知道自己是不是还能用

`env_fingerprint()` = 探针镜像 ID + 驱动 version.info + npu-smi 固件，取 sha256 前 16 位。
配方归档时一起写进 `recipe.json`。

历史 111 条配方没有指纹 → 先按原样回放一次，成功就补指纹，失败才升级到 agent。
这样既不会一上来全判 agent 白烧 LLM，也不会继续把「历史配方」当成功承诺。

### 3. 修复：三个让「配方命中 ≠ 能跑」的地基缺陷

1. **探针结论从不回同步**——`probe.sh` 在算力机写 `probe.json`，平台在通算机读本地那份，
   两者没有同步。实测 `Qwen__Qwen2.5-0.5B-Instruct` 远端 11-04 12:06、本地 10-19 07:52。
   新迁的模型因此永远进不了复现包清单。→ 新增 `sync_probe_meta()`，产物校验改成回读真实
   `loaded` 字段，不再用「文件存在」当证据。
2. **交付包入口从未落位**——`_delivery/*/entry.py` 有 111 个，`<分类>/<org__name>/entry.py`
   只有 6 个，`probe.sh` 的「专用入口优先」分支基本走了空。→ 新增 `install_replay_entry()`。
3. **专用入口 `--out` 两种约定**——文件型（GroundVTS）和目录型（Florence-2 等）混用，
   传错就是 `FileExistsError`/读不到结论。→ `probe.sh` 按入口源码自适应，产物统一回收。

### 4. 修复：交付包可能带旧入口

页面下载的交付包来自本地镜像（rsync 回同步）。原来 rsync 失败被静默吞掉，实测出现过
本地镜像 `entry.py` 还是 10-19 的 85637 B、而真正跑通的是 agent 改写的 5142 B。
现在：交付前先把语料目录的入口反推到交付包（不一致会打事件），rsync 失败也打 warn。

### 5. 修复：`start.sh stop` 假停

`server.pid` 过期时 `stop` 只打一句「未在运行」就退出，端口仍被占，新实例 `EADDRINUSE`
失败、旧代码继续服务（表现为「改了代码没生效」）。现在 pid 失效时按端口反查监听者。

### 6. 前端

- 任务列表加路线小标签 `复现包回放` / `Agent 适配`（按 `agent_used` 判，不看判定值）
- 详情弹窗加「Agent 介入记录」表格（轮/动作/观察），自渲染样式 + `!important` 折行，
  抵住网关注入的「表格短列 nowrap」
- 路线文案对「判定 replay、实际 agent」的任务补「→ 回放失败，已由 Agent 介入」

### 7. 真机实测（910B，卡 4–7；他人卡 0–3 全程未动）

| 模型 | 首次 | 二次 |
|---|---|---|
| `Qwen/Qwen2.5-0.5B-Instruct` | `replay`，`agent_turns=0` | — |
| `microsoft/Florence-2-base` | 回放失败 → `agent` 4 轮跑通，logits `(1,4,51289)` 全有限 | `replay`，指纹一致，不调 agent |
| `AI-ModelScope/yolo_x_layout` | 回放失败 → `agent` 16 轮，`torch.jit.load` 跑通 | `succeeded / path=replay / agent_turns=0` |

### 8. 仍未做

- 入口型模型的性能测试仍是 `PERF_VERDICT=SKIP`（`perf_test.py` 只认通用路线）
- 两平台卡互斥仍缺（模型侧进程内 `_CARD_BUSY` vs 算子侧远端 `flock`）
- 数据切换、旧 8090 收口、Lucky 反代实测 未动

---

## v0.1.3 — 2026-11-04 — 修两个实测出来的产品缺陷

### 1. 模型迁移：超过 50 个模型的输入被静默截断（已修）

**现象**：粘贴 51 行模型名，输入框计数显示「50 个模型」，页面无任何提示；点「开始迁移」
会真的创建 50 个任务。

**根因**：`parseModels()` 结尾有 `.slice(0, 50)`，先截断；`submitMigration()` 里
`if (models.length > 50)` 因此永远不成立，那条「一次最多提交 50 个模型」的提示形同虚设。

**修法**：
- `parseModels()` 不再截断，返回完整去重结果；
- 抽出常量 `MAX_MODELS = 50`；
- 计数超限时显示「N 个模型（超过单次上限 50）」；
- 提交时提示「一次最多提交 50 个模型，当前 N 个」并拦下；
- 输入变化时清掉旧错误，避免「改成 50 了还报 51」。

**实测**：51 行 → 计数「51 个模型（超过单次上限 50）」、点提交被拦、状态仍「待提交」、
**未创建任何任务**；50 行 → 「50 个模型」；3 行 → 「3 个模型」。

### 2. 算子开发：建完优化轮次后轮次卡片不刷新（已修）

**现象**：点「确认建轮次」后只弹一条绿色提示，页头「轮次」计数与轮次卡片停在旧值，
必须手动点「刷新」或重开任务才出现。

**根因**：`handleCreated()` 里是 `await loadSavepoints(); onChanged();` —— 附属请求一旦抛错，
父级刷新就被跳过。

**修法**：`handleCreated()` 改为**先** `onChanged()`（父级立刻重拉任务），再补附属数据且
失败不阻断；`refreshAll()` 的 `onChanged()` 移进 `finally`。

**实测**：建轮次前后页头「轮次」1→2，**全程未点「刷新」**，约 12 秒内自动出现
（修复前为永久不出现，必须手动刷新）。

### 3. 顺带修正文档口径（说明「配方命中 ≠ 现在能跑」）

批量实测暴露：多模态与科学计算两类里 6 个「历史已迁移」模型，现在重跑全部失败
（`E · 模型结构与自定义代码` / `C · 算子` / `未分类`）。配方是历史成功记录，不含环境指纹，
依赖或镜像变了就会失效。已在 `docs/04-known-issues.md` 记录，测试用例文档同步改为如实描述。

---

## v0.1.1 — 2026-11-04 — 清掉明暗切换残留 + 模型侧工作区块对齐算子侧 + 仓库改名

**改了什么**

1. **去掉两侧的明暗主题切换（残留功能）**
   - 模型平台：`model-platform/static/index.html` 删掉 `#theme-btn` 按钮、`applyTheme/initTheme`、
     `THEME_KEY`（`mb-theme`）持久化与点击监听、`initTheme()` 调用。
     **注意**：原来没有 localStorage 时会跟随 `prefers-color-scheme`，所以只删按钮不够——
     不删这段逻辑，系统深色用户仍然会被顶成深色。
   - 算子平台：`operator/web/src/App.tsx` 删掉 `theme` state、`data-theme` 副作用、右上角「暗/亮」按钮；
     `operator/web/dist` 用 vite 重新构建（tsc --noEmit 通过，新 `index-Cy1qBUO3.js`，
     CSS 哈希未变 `index-DHQX1TAc.css`）。前端 `index.html` 本来就静态声明 `data-theme="light"`。
   - 结果：无论系统是深色还是浏览器里残留旧偏好，两个页面都固定浅色（Playwright 用
     `color_scheme='dark'` 上下文实测：`dark_class=false`、`theme_attr=light`、无任何切换按钮）。

2. **模型平台左侧「默认工作空间」区块改成算子侧「📁 CANN 算子开发」同款**（网关注入 CSS，未改业务源码）
   - 原来：36px 渐变方块头像「M」+ 两行文字（默认工作空间 / 小模型迁移计划），透明底。
   - 现在：单行 `📁 默认工作空间 ▾`，`height:36px`、`border:1px solid #e5e3ef`、`border-radius:13px`、
     `background:rgba(251,250,255,.91)`、`box-shadow:0 10px 30px rgba(20,26,46,.09)`、
     文字 14px/400、副标题隐藏、头像隐藏、箭头 14px 右对齐。
   - 箭头也统一了：算子侧是文本字符 `▾`（实心小三角），模型侧原来是细线 chevron 图标，
     并排看形状不一样；现在隐藏 SVG 图标，用 `::after` 输出同一个 `▾` 字。
   - 实测与算子侧卡片逐项一致（36px 高 / 13px 圆角 / 同边框同底色同阴影 / 同字号字重）。
   - 过程中踩到一个坑：CSS 里写 `content:"\1F4C1"` 被 Python 当成八进制转义，
     发到页面变成 `\u0001F4C1`（控制字符 + 字面量），图标不显示。改成**直接写 📁 字面量**。

3. **仓库改名** `tk-unified-platform` → **`tk-operator-platform`**
   （GitHub 旧地址自动 301 重定向；README/LEDGER 里的 clone 地址已同步）

4. **补上 `operator/web/dist/`（v0.1.0 的实际缺陷）**
   v0.1.0 的 README/`.gitignore` 写着「dist 故意入库」，但首次同步时用了
   `--exclude='dist'`，**实际没进库**。后果很严重：`deploy/setup-operator.sh` 用
   `rsync --delete` 同步 `operator/web/`，仓库里没有 dist 就会把线上正常的 dist **删掉**，
   算子前端直接 404。本次把构建产物入库（`index-Cy1qBUO3.js` / `index-DHQX1TAc.css` / `index.html`），
   README 指纹表同步更新到 v0.1.1。

5. **文档修订**
   - `docs/01-architecture.md` 新增 §4.3：没有 agent 的模型平台**未知模型完整链路**（9 步）+
     `npu_shim.py` 7 条规则补丁清单 + 与算子平台的优劣对比。
   - `docs/04-known-issues.md` 第 2 条按实物证据**改写结论**：OBS 上传其实成功了
     （`obsutil ls -s` 实测 758.46MB 对象存在、`weights_image.json` `ok:true`），
     平台记的"未完成"是超时记账错误；补上两层根因与正确修法。

**影响面**

- 需要重启：`tk-gateway-preview`（CSS 注入变了）。算子平台**前端资源**换了一个 js 文件，
  无需重启后端（静态文件按请求读盘）。模型平台只换了 `static/index.html`，同样无需重启。
- 数据/数据库：无变化，不涉及 migration。
- 回退：
  - 网关 `bash deploy/rollback.sh gateway`
  - 算子前端 `cp -a app/web/dist.bak-before-notheme-<ts> app/web/dist`
  - 模型页面 `cp -a static/index.html.bak-before-notheme-<ts> static/index.html`

**验证**

- 网关 `43 passed, 3 subtests passed`（新增 2 个契约测试：工作区块对齐、两侧不得再有明暗切换）
- 浏览器（1600×1000，`color_scheme='dark'`）：两侧 `toggles.found=[]`、`dark_class=false`、
  `page_errors=[]`、无 `http>=400`
- 工作区块实测：`box 177×36`、`radius 13px`、`border 1px rgb(229,227,239)`、
  `bg rgba(251,250,255,.91)`、`shadow rgba(20,26,46,.09) 0 10px 30px`、`fs 14px/400`、
  `avatar_display=none`、`small_display=none`、`icon_content="📁"`

---

## v0.1.0 — 2026-11-04 — 首个可复现基线

融合系统首次入库：1 个外壳 + 2 个平台 + 算力机侧探针，附部署/运维/验证文档。

**入库时线上状态**（用于核对是否漂移）：

| 文件 | SHA-256 前 16 位 |
|---|---|
| `shell/gateway.py` | `f427b024b4a4a9c9` |
| `shell/portal.html` | `78fb21207384477d` |
| `shell/tanku-logo.png` | `cd75e9b829711b8c` |
| `model-platform/app.py` | `071229de59bf99fc` |
| `model-platform/static/index.html` | `92d190b4ff58feba` |

**组件版本**

- 算子平台后端 `op-agent-console 0.1.0`（FastAPI，143 个 .py）
- 算子平台前端 `op-agent-web 0.1.0`（React + Vite，dist 已入库）
- agent 运行时 `@deepseek-ai/dsh 0.2.0-rc.2`（Node ≥ 24.2）
- 算子平台 LLM `deepseek-v4.1-flash-1017` @ `https://gateway.example.com/v1`
- 模型平台 `_platform/app.py` 1432 行（纯 stdlib，**无 LLM**）
- 外壳 `gateway.py` 24.5KB（纯 stdlib）
- 依赖锁 `deploy/requirements.lock.txt`（34 项精确版本）

**已验证**（详见 `docs/03-verification.md`）

- 算子平台六动作全通（build/smoke/test 22-22/benchmark/profile/delivery），卡 4 真机
- 交付包 `bid_elementwise_sub_20261101_v2.0_20261103_r30.zip` sha256 `5b9d6ce5b7d4…`
- 模型平台真迁移到卡 4（加载/验证/性能/镜像构建全通），仅 OBS 上传受外部隧道故障阻塞
- 外壳 42 项单测 + 浏览器实测无报错
- 他人卡 0–3 全程未受影响

**已知未闭合**（详见 `docs/04-known-issues.md`）

1. 两平台之间无卡互斥（离线原型 10 tests OK，未接入）
2. 模型平台 OBS 上传走死代理隧道（外部故障）
3. 模型平台命令拼接未净化
4. 入口匿名可写（知情决定，上线前必改）
5. 整机冷启动、反代真实链路、数据切换 均未测

---

## 模板（下次改动用这个）

```
## v0.1.x — YYYY-MM-DD — 一句话

**改了什么**
- 文件 + 行为变化

**为什么改**
- 触发问题（附现象与根因）

**影响面**
- 哪些组件要重启 / 哪些数据要迁移 / 回退是否涉及 schema

**验证**
- 跑了什么，结果如何（数字）

**回退**
- bash deploy/rollback.sh <组件>
```

### v0.1.0 修正记录（同一 tag 内）

首次推送后发现两处遗漏，已修并**移动 tag**（仓库刚建、尚无人 clone）：

1. **漏了算子工作区模板** `operator/workspaces/cann-ops/`。少了它
   `tests/test_deployment_run_root.py` 找不到 `workspaces/cann-ops/scripts/nm.sh` 而失败。
   现已入库（含 scripts/cases/criteria/tools/docs 与 5 个算子实现，排除 `build/` 与会话目录）。
2. **shell 测试路径失效**。三个测试用 `Path(__file__).with_name()` 找 `gateway.py`/`portal.html`，
   那是开发期「测试与源码同目录」的写法；入库后变成 `shell/` + `shell/tests/` 分层就找不到了。
   新增 `shell/tests/_paths.py`，两个布局都兼容。

顺带把 `.gitignore` 里的运行数据目录改成前导 `/` 锚定，避免误伤 `operator/workspaces`。

**验证**（在 192.0.2.102 上，从 GitHub 拉一份干净副本跑）：
`shell` 42 passed + 3 subtests；`operator/backend` 571 collected、rc=0；`model-platform/app.py` 1432 行 AST 通过。

### v0.1.0 第二轮修正：部署脚本改端口的逻辑其实是坏的

自测发现 `setup-shell.sh` 里改上游端口那段**从来没生效过**：

- 写的是 `sed s/("127.0.0.1", 8090)/…/`（双引号）
- 源码里是 `('127.0.0.1', 8090)`（**单引号**）
- 一条都没替换成功，而脚本只 `warn` 了一句就继续往下跑

后果：换端口部署后网关仍然打 8090/18078，两个页签全 502，而且日志里没有任何报错。

**修法**：改用 python 正则 `subn` + 断言「必须正好命中 1 处」+ 回读 grep 双重确认，
替换不到直接 `die`。同时新增两条离线自测把这段逻辑钉住：

- `deploy/selftest-render.sh` —— 用假 site.env 渲染三个 unit 并逐项断言 16 项，实测全过
- `deploy/selftest-run.sh` —— 起两个假上游（28090/28078）真跑一遍，验路由与 404，实测 5 项全过

两条都在 `/tmp` + 非默认端口上跑，不安装 unit、不重启服务、不碰生产。
