# 环境核对 gate

探路前必须满足，否则先解决再跑——否则探出来的报错会混进环境问题，失去代表性。

## 1. NPU 空闲

```bash
npu-smi info                        # 看整体
npu-smi info -t proc-mem -i <N>     # 看某卡进程占用；无进程才用
```
- 残留进程 `kill -9 <pid>`（host 侧操作）或换一张卡。
- `/dev/davinci<N>` 与 `ASCEND_RT_VISIBLE_DEVICES=<N>` 必须指向同一物理卡号，否则容器里看到的设备不是你选的卡。

## 2. 镜像 / CANN 版本匹配

```bash
pip show torch torch_npu transformers triton-ascend
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```
- 依赖报错时：**先确认当前版本 → 搜对应兼容矩阵 → 再动**，不盲目 workaround（关键）：
  报错往往不是你真需要 workaround，而是版本组合不对。
- 参考仓库 `AGENTS.md` 的"已确认兼容版本组合"表，与 `vllm-ascend` 项目依赖版本。

## 3. 权重齐全

```bash
find <MODEL_DIR> -name '*.incomplete'   # 应无输出
```
- `.incomplete` 说明 modelscope 下载中途断掉。删除后用 `snapshot_download` 补全缺的分片。

## 常见环境坑（代表）

- 镜像装错 torch（CUDA wheel 在无 CUDA 环境 import 失败，如 torchaudio 缺 `libcudart`）。
- `setuptools` 过新导致 py3.12 无 `pkg_resources`（lightning 等旧命名空间包崩）。
- 库版本浮动（如 `ruamel.yaml` 0.19 重构 API）导致旧库不兼容。

> 与坑库（pitfall-index 的 A 桶）一致：这些按"证据特征"记，别写死成固定报错串。