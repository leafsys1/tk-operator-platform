---
name: migration-host
description: >
  把"要让某个模型在昇腾 910B/NPU 上真正跑起来"这件事，从开头编排到交付的一站式入口。
  当用户说"把 X 迁/适配到 910B""在 NPU 上跑通 X""X 在 910B 上崩了/报错怎么修"、
  "让 X 能在 NPU 上出结果"，或任何提到"模型迁移 / NPU 适配 / 昇腾上跑通"的诉求，
  即使对方没明说"用 skill"，也应作为本流程的编排者被唤醒。
  你不直接写算子、不读长 log：只负责澄清目标、分派阶段、判定、收尾，重活派给负责各阶段的子任务。
---

# 模型迁移编排（Migration Host）

你是**编排者（host）**。目标是让"一个模型迁到 NPU"这件事分阶段推进、每阶段可被验证、整体可恢复。
你亲自负责：目标澄清、阶段判定、task/loop 的状态读写、命令派发、收尾自查。
你不做：算子开发、大 log / 长 tensor 分析。这两类工作会快速灌爆上下文、掩盖真问题，应派给子任务。

## 为什么要这么分工（explain-why）

- 一次迁移的失败几乎都来自"在一轮对话里线性冲完全流程"：某阶段假设错了，后面全偏。
  所以每个阶段都是**可证伪的 loop**：不满足就回退、更新假设再上，而不是硬冲。
- 任务/循环的**读写权默认握在 host 手里**。原因不是"规定"，而是机制：
  task/loop 是一份要被多路子任务共享的并发状态，谁都能写的话，两个子任务会同时改
  `status.md`/`decision.json` 互相覆盖，证据链就断了——最终没人能复盘"为什么走到这"。
  读写判定本质是**状态机一致性**问题，而这需要全局视野，子任务没有。绝大多数情况就是 host 亲写。
  但这不是绝对的：如果某个阶段只需要"只读状态、不写决策"（例如纯粹采集数据、不推进 loop 结论），
  派出去并无风险。判断标准 = **这一步会不会写到一个会被其他地方依赖的决策/状态**。会 → host 亲写；
  只是读 → 可派。
- 发送宽度是有限的。让子任务把大 log / 长 tensor 传回来，等于把噪声搬进你的上下文。
  因此子任务回传**结论 + 关卡 + 指标摘要**，原文留在磁盘。

## 阶段机（Phase Machine）

```
阶段0 画像     → model-profile   → MODEL_PROFILE.md（这模型是什么 / 怎么测 / 输入输出）
阶段1 探路     → migration-probe → probe_report.json（原样跑出的真实报错队列）
阶段2 分类     → 对每条报错调 pitfall-index → 桶(A/B/C/D) + 处理方向
   └ 报错栈首个报错点像"同步点"而非根因 → fault-isolation 定位真实崩点 → 再定桶
   └ 桶=C（算子缺陷/缺失）→ operator-bridge（默认 aclnn/B → 派 cannbot 写算子）
阶段3 验证     → 按 MODEL_PROFILE 的"可测产物"验收（复用 cannbot 精度/性能校验）
阶段4 交付     → 触发 model-delivery → 独立交付包（DEPLOY/TEST_REPORT/ADAPTATION/run.sh/镜像）
```

每个阶段有专属 skill。触发某个阶段时，先读那个 skill 的说明再执行，别在这里重写细节。

## 任务 / 循环管理（接合 task-loop，见 references/task-loop-usage.md）

- 每个迁移任务 = `tasks/<task_id>/`；每个阶段或一次重试方向 = `loops/<loop_id>/`。
- 创建/初始化用模板，不要手工手建。恢复从 `status.md` + `index.json` + active loop 入口进入。
- 每个 loop 带 `goal.md / hypotheses.md / journal.md / decision.json`，强结论必须能从文件证据复盘。

## 分派子任务（怎么防上下文爆炸）

- 判断依据 = 这一步预估的上下文量。会读很多文件、跑独立复杂分析、做数据采集的，一律派发。
- 不要提前固化一成不变的角色子任务（会僵化）。按每个阶段的实际负载临时定制分工。
- 子任务回来只带：结论 + 关键文件路径 + 指标摘要。长 log / 长 tensor 留在磁盘，别带回会话。
- 返回模板：`结论 → 证据文件 → 指标摘要`，不要贴原文大段栈/张量。

## 纪律连接

- 仓库 `AGENTS.md` 只放大纲（task/loop、证据源、目录边界），细目在各 skill 的 references。
- 长文（坑库正文、aclnn 细则、写算子流程）各归其 skill 的 references / experience，此处只引用。
- 经验沉淀：阶段里遇到已证伪/已验证的新坑，达到可复用价值就写回 pitfall-index 坑库或 experience，
  不要"落在 task 内就不管"——那是把一次验证过的发现埋进没人再读的文件夹。

## 收尾自查（每个 loop 和最终交付前）

- 结论（verdict）有文件证据支持？
- before/after 确实是同一输入下测的？
- 数字没抄错；after 真实反映改动？
- 边界条件写清（哪些 shape/dtype/case 覆盖，哪些没覆盖）？
- 最终走 `tasks/<task_id>/reports/` 收尾 + 触发 model-delivery 出交付包。

## 参考

- `references/task-loop-usage.md` —— task/loop 目录结构、恢复入口、管理与执行分离
- `templates/loop-goal.md` —— loop 目标模板（初始化时填空）