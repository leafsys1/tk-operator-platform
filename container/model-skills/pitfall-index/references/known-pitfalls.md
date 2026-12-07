# known-pitfalls（坑库）

> 每条 = 特征 + 方向 + 代表 case 的骨架。检索按**证据特征**，不是死规则。
> 容量治理：初版只放代表 case；新坑验证通过且达"可发表价值"才追加。加长条目放 experience，这里只留指针。

## C 桶：算子缺陷 / 缺失

- **特征**：`aicore 507015` + `addmm/MatMulV3` 长序列 + `UB out of bounds`（VEC/fftsplus）。逻辑正确但 NPU 崩。
  - 方向：该算子/分支迁 CPU 或迂 AscendC（等价实现求正确，性能后议）。
  - 代表 case：CosyVoice hifigan `m_source` 的 `nn.Linear`（[B,17,23040]）→ 迁 CPU。

- **特征**：tensor 高级索引返回损坏数据（`tensor[tensor_index]` 出 NaN/错，`tensor[int]` 正常）。
  - 方向：改 int 逐块索引，或迂 AscendC。
  - 代表 case：vllm KV cache 索引（torch_npu bug）。

- **特征**：`torch.stft` / `torch.istft` / `rfft` 在 NPU 上 aicore 异常。
  - 方向：CPU 上同语义 torch.stft（保留 center=True 帧计数），或迂 AscendC。
  - 代表 case：CosyVoice hifigan `_stft`（手写帧计数会差一帧致 fusion 尺寸错）。

- **特征**：`No module 'flash_attn'`（910B 无 CUDA 版）/ 无实现。
  - 方向：用 PyTorch 原生 sdpa + 显式 mask（数学等价）。
  - 代表 case：Wan2.1 attention。

## B 桶：设备/API

- **特征**：`complex128 not implemented` / `DT_COMPLEX128`。
  - 方向：float64/128 → float32（aclnn 不支持 complex128，complex64 支持）。
  - 代表 case：Wan2.1 RoPE float64→float32。

## A 桶：环境 / 依赖

- **特征**：`No module 'torchcodec'` / torchaudio save 需 TorchCodec（无 arm wheel）。
  - 方向：改用 soundfile 等等价 writer。
  - 代表 case：CosyVoice wav 写出。

- **特征**：镜像缺 `libcudart`（装了 CUDA 版 torch/torchaudio 在无 CUDA 环境）。
  - 方向：改装 target 平台的 CPU/专用 wheel。
  - 代表 case：torchaudio 2.10 CPU wheel。

- **特征**：库版本浮动导致旧库不兼容（如 ruamel.yaml 0.19 重构 API、setuptools 过新去 pkg_resources）。
  - 方向：pin 到兼容版本（先查 AGENTS.md 兼容矩阵，不盲目 workaround）。
  - 代表 case：CosyVoice Dockerfile 依赖固化。

## D 桶：性能（可选优化）

- **特征**：正确但慢（hifigan source/istft 回退 CPU）。
  - 方向：评估后迂 AscendC / aclnn 提速，产出优化需求单。
  - 代表 case：vllm recurrent GDN AscendC（531s→311s）。