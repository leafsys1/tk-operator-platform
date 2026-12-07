# cannbot 写算子后端索引

operator-bridge 判定算子形态后，路由到这里。这些是 cannbot-skills 里负责"把算子写出来"的 skill；本桥接只负责路由与 torch 接入验证，不自己写算子逻辑。

## 从零写 AscendC kernel
- `ascendc-direct-invoke-template` —— Kernel 直调工程模板；Vector（add_custom）与 mxfp8 matmul+eltwise 融合两个已验证样例，`[MODIFY]` 改造。→ 产出可编译 `<<<>>>` 直调工程。

## AscendC kernel 对接 torch（路线 A，备用）
- `torch-ascendc-op-extension` —— 用 TORCH_LIBRARY 把已有 AscendC `<<<>>>` 工程对接到 `torch.ops.npu.xxx()`。前置：已有一份可编译 AscendC 工程。模板：torch_template.cpp / register.cpp / CMakeLists。

## 相关排障 / env
- `ascendc-env-check`、`cann-env-setup` —— 环境/依赖核对（探路 gate 亦可复用）。
- `ascendc-crash-debug`、`ascendc-precision-debug` —— kernel 自身崩/精度问题排查。

## 参考路径
`<cannbot 技能目录>/ops/`

> 路由规则：优先复用已有 aclnn/可用 kernel（路线 B），次选从模板改（direct-invoke），需要 torch 接口时用 op-extension。本桥接默认 B，见 aclnn-route.md。