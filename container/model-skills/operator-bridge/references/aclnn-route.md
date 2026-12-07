# aclnn 路线细目（Route B，默认）

把 AscendC kernel 封装成 `torch.ops.fl_ascendc.<xxx>` 的落地步骤。

## 原理
用 CANN 算子库做"发布载体"：AscendC kernel 装进 CANN 后暴露 **aclnn C 接口**，该接口与 torch/vLLM 版本无关，因此封装层极简、不绑 torch 版本。

## Step
1. **写/拿 AscendC kernel**（用 cannbot `ascendc-direct-invoke-template` 或复用已有）。
2. **装进 CANN**：用 Ascend 的 `.run` 机制打成 `cann-ops-transformer-custom`，暴露 `aclnnXxx` C 函数。
   - 不整体编译 vllm-ascend csrc（有 lightning_indexer multiple definition 链接错误）。
   - 不直接用 vllm-ascend 的 pybind .so（绑 torch 版本）。
3. **适配层**：拷 vllm-ascend 的 `csrc/aclnn_torch_adapter/`（`EXEC_NPU_CMD` 宏，封装 torch tensor→aclTensor 的 NPU format/dtype 坑）+ `xxx_torch_adpt.h`。
4. **编译极简 .so**：用当前 torch 的 `cpp_extension`，`is_python_module=False`，链接 `libcust_opapi` / `libascendcl` / `libtorch_npu`。torch_npu wheel 自带 C++ 头，ABI 匹配。
5. **Python 调用**：`torch.ops.fl_ascendc.xxx(...)`。

本仓库已实证产物样例：
- 胶水源码+编译产物：`<工作区>/ascendc_glue/`（glue.cpp、build_glue.py、build/fl_ascendc.so）
- 数值验证 dummy：`ascendc_glue/dummy_recurrent.py`（bf16）、`dummy2.py`（fp32 state）、`dummy3.py`（真实 GQA+fp32+多步）

## 关键坑（本地实证）
1. **aclnn 第 6 参（tiling index）是 cu_seqlens 格式** `[0,len0,len1,...]`（leading placeholder + per-seq 长度），tiling `b=shape[0]-1`；不是标准 cumsum 也不是 ones。decode 每 seq 1 token，pad seq 长度=0（用 `idx>0` 构造 lens）。
2. **aclnn recurrent 只对 bf16 state 正确 in-place**：fp32 state 时 out 对但 state 写错 → 首 token 正确、后续雪崩乱码（现象 `' John !!!...'`）。真实 mamba_ssm_dtype=float32 时必须 `state→bf16` 调 aclnn 再 `copy_` 回 fp32。
3. **形状契约**：
   - query/key `[t, nk, dk]`（3 维）
   - value `[t, nv, dv]`（3 维）
   - state `[slots, nv, dv, dk]`（4 维）
   - g/beta `[t, nv]`：g=fp32 log-space（kernel 内部 `Exp`），beta=bf16
   - indices/cu_seqlens = int32；GQA（nv>nk）由 kernel 内部 repeat。

## 性能
vllm recurrent decode：纯 PyTorch 循环 531s → aclnn AscendC 311s（1.7x）。逐步替换即可。

## 尚未覆盖（后续可迁）
- `chunk_gated_delta_rule`：triton FLA 前置依赖未解，仍纯 PyTorch。
- `causal_conv1d_update`：`aclnnCausalConv1d` 可用未迁。
- state 每步 fp32↔bf16 cast 开销（可评估 state 直接 bf16）。