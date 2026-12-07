---
name: operator-bridge
description: >
  把一个"需要在 NPU 上重写或迂回"的算子做成 Python 里 `torch.ops.xxx(...)` 就能在 NPU 上直接调用的形式：
  判定算子形态 → 选注入路线（默认 aclnn/B）→ 派 cannbot 写算子 → 验证能被 torch 调到且数值对齐。
  当用户说"这个算子怎么让 torch 调""写个 AscendC 算子接进来""这个 kernel 怎么在 Python 里用"、
  或确认某个算子要在 910B 上被重写、要打包已有 aclnn / AscendC kernel 供 torch 调用时触发。
  核心是"路由不重写"：你决定找谁写/复用谁/走哪条注入路线，算子逻辑本身由 cannbot 的写算子 skill 实现。
---

# 算子桥接（Operator Bridge）

把"需要重写/迂回的算子"做成 **Python 里 `torch.ops.xxx(...)` 就能在 NPU 调用**的形式。
核心是**路由不重写**：不在此实现算子逻辑，而是决定"找谁写 / 复用谁 / 走哪条注入路线"。

## 为什么要"桥接"而不是直接改模型（explain-why）

NPU 没有的算子，直接改推理代码常常牵一发动全身，还和版本耦合。
把 kernel 封成一个 `torch.ops.<ns>.<name>()`，模型的其余代码一行不改，只是把这个"缺失算子"
从"没有"变成"可调用"。这条路线做对一次，就能复用到多个模型、多个版本。

## 职责边界
- 判定算子形态、选路线、组织验证。
- **算子逻辑本身由 cannbot 写算子 skill 实现**（本 skill 拧螺丝，不造螺丝）。

## 1. 判定算子形态（决定找谁写）

| 算子形态 | 去哪个 skill / 复用 |
|---|---|
| Vector / 逐元素 / 归约 | cannbot `ascendc-direct-invoke-template`（从零） |
| 融合（matmul+eltwise 等） | cannbot `ascendc-direct-invoke-template`（matmul 融合） |
| 已有可调 aclnn / AscendC kernel | **直接复用，不重写** |
| 复杂 / 缺现成模板 | 走 aclnn 路线（见 §2） |

## 2. 注入 torch：默认走路线 B（aclnn）

**路线 B（默认，已实证）**：AscendC kernel → 装进 CANN 暴露 aclnn → aclnn_torch_adapter + cpp_extension，
torch 用 `torch.ops.fl_ascendc.xxx()` 调。

```
你的 AscendC kernel
  → Ascend .run 打包装进 CANN（cann-ops-transformer-custom）→ 暴露 aclnn C 接口（版本无关）
  → 拷 vllm-ascend 的 aclnn_torch_adapter（EXEC_NPU_CMD 宏 = torch tensor→aclTensor，处理 NPU format/dtype 坑）
  → cpp_extension 编极简 .so（is_python_module=False，链接 cust_opapi/ascendcl/torch_npu）
  → Python: torch.ops.fl_ascendc.xxx(...)
```

- 选 B 的原因：aclnn 接口与 torch/vllm 版本无关；tensor↔aclTensor 的坑已由 adapter 封装；
  本项目已在 vllm recurrent 实证（531s→311s）。
- 详细 step 与配套：见 `references/aclnn-route.md`。

**路线 A（TORCH_LIBRARY，备用）**：AscendC → TORCH_LIBRARY 编 .so → `torch.ops.npu.xxx()`。
- 需先有可编译 AscendC `<<<>>>` 直调工程；对接用 cannbot `torch-ascendc-op-extension`。
- 适合"标准逐元素算子、能从模板快改可编译工程"的场合。

## 3. 验证闭环（桥接的关键收尾）

- 必须验证：kernel 能被 `torch.ops.<ns>.xxx(...)` **真正调到** + **数值与参考对齐**（`torch.allclose`）。
  "能编译能 import"不等于"被调到且算对"——漏了这一环，后面模型静默错你都不知道是哪埋的。
- 用 dummy / 最小脚本先验证数值（参考 `ascendc_glue` 的 dummy 做法：bf16 / fp32 state / 真实 GQA + 多步）。
- 返回（给 host 的摘要）：`kernel 文件路径 + dtype/shape + 精度摘要 + 是否有性能收益`。不返回长 C++ 正文。

## 已知坑（aclnn 路线，本地实证）

这些坑不事先记下，每个都要debug 一轮；都进了 references/aclnn-route.md，先读再动手：
- aclnn 的第 6 参（tiling index）是 cu_seqlens 格式 `[0,len0,len1,...]`，不是标准 cumsum。
- aclnn recurrent 只对 bf16 state 正确 in-place：fp32 state 时 out 对但 state 写错 →
  wrapper 需 `state→bf16` 调 aclnn 再 `copy_` 回 fp32。
- 形状契约：query/key `[t,nk,dk]`、value `[t,nv,dv]`、state `[slots,nv,dv,dk]`、g/beta `[t,nv]`。

## 参考

- `references/aclnn-route.md` —— aclnn 路线落地步骤 + 关键坑 + 性能
- `references/cannbot-backends.md` —— cannbot 写算子 skill 索引（按形态路由）