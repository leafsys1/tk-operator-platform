# task-loop 使用约定（migration-host 内嵌）

> 完整设计稿见用户 tasklooprun，这里只写 migrate-npu 需要用到的接合规则。
> 任务 = 长期目标；loop = 一个可证伪的方向/阶段；run = 一次执行的结果包。

## 目录结构
```
tasks/<task_id>/
  README.md        # 任务目标/范围/背景/恢复提示
  index.json       # 机器恢复入口（最小状态）
  status.md        # 状态看板：当前 loop、loop 列表、下一步、阻塞、决策摘要
  MODEL_PROFILE.md # Phase0 画像（migration-probe 也用）
  doc/  loops/  scripts/  reports/
tasks/<task_id>/loops/<loop_id>/
  status.md goal.md state.json hypotheses.md decision.json report.md journal.md
  doc/ runs/ cases.jsonl measurements.jsonl commands.jsonl artifacts.jsonl comparisons.jsonl
```

## 新开 task / loop
- 由 **模板初始化**，不人工手建（涉及初始化时用模板，见 `templates/loop-goal.md`）。

## 恢复一个已停任务的标准入口
```
1. 读 tasks/<task>/README.md → index.json → status.md
2. 进 active_loop，读其 state.json / goal.md / hypotheses.md / journal.md / decision.json / report.md / status.md
3. 再看 evidence JSONL / runs/
```
- index.json 给机器恢复；status.md 给人快速判断；journal/decision 解释"为什么走到这"。

## 管理/执行分离
- host 始终自己读/写 task/loop（不外包这一步的判定）。
- loop 的执行派 loop-runner（subagent，长任务可再派 worker），向 host 汇报，不回填大日志。

## 收尾自查（每个 loop/task）
- verdict 被证据支持？ before/after 真 same-case？ 数字没抄错？ after 真实反映改动？
- 教训/通用经验：达"发表价值"才进 experience/或 skills，否则留在 task 内即可。

## 本次迁移各 Phase ↔ loop 映射
- Phase0→loop0（画像），Phase1→loop1（探路），Phase2→loop2（分类+定位），Phase3→loop3（修复+验证），Phase4→loop4（交付）。同 loop 内多次尝试 = 多个 run。