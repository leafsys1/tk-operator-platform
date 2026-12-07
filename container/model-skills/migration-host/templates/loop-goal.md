# Loop 目标模板（初始化时用）

复制为 `tasks/<task_id>/loops/<loop_id>/goal.md`，填空。目标冻结后不被失败悄悄改写，只能追加观察或 pivot。

```markdown
# Loop <loop_id> goal

## 阶段
Phase<N> <名字>

## 目标（可证伪）
- <一句话，能明确判定成功/失败>

## 范围
- 模型：<model>
- 允许改动路径：<哪些文件/模块可动>
- non-goals：<明确不做什么>

## 此刻假设（hypotheses，进 hypotheses.md 详列）
- H1: <机制描述>（为什么可信 / 证伪条件 / 状态 / 决策）

## 验收标准
- <怎么算达成（基于 MODEL_PROFILE 的可测产物）>

## 证据记录
- probe/report/jsonl 路径；每次 run → runs/<...>/result.json

## 恢复提示
- 从哪个文件续：status.md / journal.md / decision.json