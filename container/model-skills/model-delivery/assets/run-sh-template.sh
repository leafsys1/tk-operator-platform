#!/usr/bin/env bash
# =============================================================================
# {模型名} · Ascend 910B 一键复现脚本
#
# 用法（在交付包目录内）：
#     ./run.sh              完整复现/验收
#     ./run.sh smoke        快速冒烟（小参数，秒级验证环境，等价 SMOKE=1 ./run.sh）
#
# 自动探测第一张空闲 NPU 卡，不写死卡号。
#
# 可覆盖环境变量（均可选）：
#     {MODEL_DIR 变量}（如 QWEN_MODEL）  模型权重本机目录（run.sh 挂载进容器）
#     {其他变量}                         ...
#     SMOKE                             1=冒烟
# 例如：QWEN_MODEL=/home/user/models/Qwen3-0.6B ./run.sh
# =============================================================================
set -euo pipefail

# ---- 可覆盖默认值 ----
MODEL="${QWEN_MODEL:-<容器内默认权重路径，如 /data/models/Model>}"   # 权重目录
PROMPT="${QWEN_PROMPT:-<默认提示词>}"
PKG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"                # 交付包目录（相对自身）
PKG_MOUNT="/workspace/pkg"
IMAGE="{image}:{tag}"

# ---- 快速冒烟模式：`./run.sh smoke` 或 `SMOKE=1 ./run.sh` ----
SMOKE=0
if [[ "${SMOKE:-0}" == "1" || "${1:-}" == "smoke" || "${1:-}" == "--smoke" ]]; then
    SMOKE=1
fi

# ---- 探测第一张空闲 NPU 卡 ----
pick_idle_npu() {
    for n in 0 1 2 3 4 5 6 7; do
        if npu-smi info -t proc-mem -i "$n" 2>/dev/null | grep -q "No process in device"; then
            printf '%s' "$n"
            return 0
        fi
    done
    return 1
}

NPU_ID="$(pick_idle_npu)" || {
    echo "[run] 错误：未找到空闲 NPU 卡。请先释放一张卡 (npu-smi info -t proc-mem) 再重试。" >&2
    exit 1
}
echo "[run] 选用空闲 NPU 卡：$NPU_ID"

# ---- 冒烟参数覆盖（在此按模型设定冒烟小参数）----
if [[ "$SMOKE" == "1" ]]; then
    echo "[run] 快速冒烟模式"
    # 例如文本模型: MAX_TOKENS=8, CHECK_ARG=""
    # 例如重模型无短路径: 仅输出提示，仍走环境自检
fi

# ---- docker run（挂载交付包 + 权重，选卡自动）----
exec docker run --rm --privileged \
  --device "/dev/davinci${NPU_ID}" --device /dev/davinci_manager \
  --device /dev/devmm_svm --device /dev/hisi_hdc \
  -e "ASCEND_RT_VISIBLE_DEVICES=${NPU_ID}" \
  --network host --ipc host --shm-size {shm_size} \
  -v "${MODEL}:<容器内权重路径>:ro" \
  -v "${PKG_DIR}:${PKG_MOUNT}:rw" \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  "${IMAGE}" \
  bash -lc "source /usr/local/Ascend/ascend-toolkit/set_env.sh; \
            cd ${PKG_MOUNT} && python3 {entry}.py \
            --model <容器内权重路径> \
            --prompt \"${PROMPT}\" \
            {其他参数，冒烟用小值}${CHECK_ARG:+ ${CHECK_ARG}}"