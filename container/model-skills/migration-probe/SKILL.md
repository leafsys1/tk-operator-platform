---
name: migration-probe
description: >
  在昇腾 NPU 上"原样跑"一个模型的官方代码（只切设备给 NPU、不预判不改造），收集真实报错队列，
  产出结构化探路报告，供后续逐条归类定性。
  当用户说"在 NPU 上原样跑官方代码看报什么错""跑一下看会不会挂""探探路，先别改就看看崩在哪"、
  或进入"先让它在 910B 上失败、记录真报错"这一步时触发。通常在模型在 NPU 上还没跑通过时，用来拿到第一批事实。
---

# 迁移探路（Migration Probe）

探路的目标是**在动手改造之前，让"原样跑"失败并收集真实报错**，而不是预判或猜测。
一份诚实、可被逐条分类的真实报错清单，是后面所有决策（这坑归哪桶、怎么修、要不要写算子）的依据。

## 为什么要这么做（explain-why）

- 眼睛最容易骗人：凭经验猜"大概是因为 XX"，往往在第一步就偏。让官方代码自己暴露真实报错，
  比任何推测都可靠。
- 如果一开始就加了一堆适配，等于把真实问题盖住，后面排查时无法分清是平台缺陷还是你的适配引入的。
- 报错通常**异步排队**（见 fault-isolation），但你这份报告的任务只是**原样记录**现象，不做定位——
  定位是分类阶段之后的事。先老老实实把现象记下来。

## 职责边界

- **探路不修 bug**：只记录。修是分类（阶段2）之后的事。
- **不改官方代码、不加任何适配**：维持"官方 + `transfer_to_npu` 自动迁移"的最小状态,让它暴露真实问题。
- **不猜不预判**：以实际 traceback / 错误码 / 报错串为准。

## 执行步骤

### 1. 环境核对（前置 gate，不满足先别跑）
先确认能"干净地"开始，否则探出来的错混着环境问题，失去代表性：
- NPU 卡空闲：`npu-smi info` / `npu-smi info -t proc-mem -i <N>` 确认无残留进程。
- 镜像 / CANN 版本匹配（torch / torch_npu / CANN；必要时查兼容矩阵，遵循仓库 `AGENTS.md` 的"版本兼容处理流程"）。
- 权重齐全：`find <MODEL_DIR> -name '*.incomplete'` 无输出（`.incomplete` 表示下载中断，先补齐）。

细化核查见 `references/env-gate.md`。

### 2. 原样跑
```
官方入口 + transfer_to_npu 自动迁移（只把设备切到 NPU）
```
- 用模型官方 quickstart / webui / generate 脚本，只改设备为 NPU。
- 冒烟用小参数（如少量 max tokens）先确认能跑到验收点，再跑正式。
- 用 `MODEL_PROFILE.md` 里定的"最小命令"。

### 3. 收集真实报错队列
对每一条报错，记一条结构化条目（只记摘要 + 触发点，不贴整段栈；长内容放 run.log，条目里留路径）：
```json
{
  "id": "E01",
  "error_type": "RuntimeError",
  "error_code": "507015",
  "traceback_summary": "hifigan m_source addmm -> aicore UB out of bounds",
  "trigger_op": "aclnnAddmm/MatMulV3",
  "stack_head": ["generator.py:563 in inference", "module.py forward"],
  "tensor_shapes": "[B,17,23040]x[23040]",
  "dtype": "fp32"
}
```
- 按出现顺序编号，供 pitfall-index 逐条检索。

## 产出物

- `tasks/<task_id>/loops/<loop_id>/probe_report.json` —— 上面的结构化条目。
- 原始 log 放 `runs/<...>/run.log`，report 里引用其路径（不放正文）。

## 参考

- `references/env-gate.md` —— 环境核对 gate 细目（NPU 空闲 / 版本匹配 / 权重齐全 / 常见坑）
- 版本兼容处理流程：遵循仓库 `AGENTS.md`（先确认当前版本 → 查兼容矩阵 → 再动，不盲目 workaround）