---
name: fault-isolation
description: >
  定位一个"说不清哪个算子/哪一段崩"的运行时错误或错误输出：用最小复现脚本把崩点精确到具体算子或 stage。
  当遇到 aicore 错误（如 507015）、静默错误输出、NaN、shape 错配，或你怀疑报错的调用栈指向的那个算子
  其实只是"第一个做同步/搬移的调用点"而真正崩点更早埋下时触发。常用于：模型在 910B 上崩了、
  "这个报错到底是谁导致的""为什么报错在 A 却改 B""跑出 NaN / 乱码但不知道哪来的"。
  是还没能定桶前，先搞清"到底哪个 op 挂"的手段，之后常配合 pitfall-index 定桶、operator-bridge 修。
---

# 故障隔离定位（Fault Isolation）

目标：把"不知道哪个算子崩"变成"就是这一个算子 / 这个 stage 崩"。
核心手法是**隔离 + 打点**：不让整条链路一起跑（那会让报错栈误导你），而是逐步同步、逐步上溯。

## 原理（务必先懂，这是所有步骤的根据）

NPU 上的报错常常是**异步 + 排队**的：真正算崩的那个 kernel 早就把异常埋在流里了，
而你看到的报错点是**第一个触发设备同步的调用**（如 `.cpu()`、`npu.synchronize()`）。
所以报错栈会"指向"它，但那不是根因——它只是被推出来当出头鸟的同步点。

结论：**不能相信报错栈直接指向的那个算子**。要逐段隔离、逐段同步，找到异常最先出现的那一段。

## 步骤

### 1. 写最小隔离脚本
只用模型的一个子模块（不跑完整推理），加载真实权重，喂真实 shape 的输入。
- 例：hifigan 只看 `f0_predictor / f0_upsamp / m_source / decode` 各段，不跑整条 TTS。
- 从 `MODEL_PROFILE` / 报错栈线索知道崩在哪个模块，就只构造那个模块——范围越小越容易看图。

### 2. 逐步打点上溯
把该模块的 forward 拆成若干段，每段之间同步：
```python
def sync(note):
    try:
        torch.npu.synchronize()
        print(f"[OK] {note}")
    except Exception as e:
        print(f"[CRASH] {note}: {str(e)[:200]}")
        sys.exit(1)

a = mod.stage1(x);  sync("stage1")
b = mod.stage2(a);  sync("stage2")
...
```
- 哪个 sync 第一个 CRASH，崩溃就发生在**该段之前**的 kernel 队列里。
- 每段打印输出 shape / dtype——shape 失配、dtype 异常往往同步暴露，不用等崩。

### 3. 收窄到算子
- 锁定崩的 stage 后，细化到该 stage 内每个 op（如把 `m_source` 里的 `SineGen / Linear / Tanh` 拆开）。
- 关注报错里的 `trigger_op` / kernel 名（如 `MatMulV3`、`AddmmKernelNpuOpApi`）——这是 PTA 内部算子的线索。

### 4. 验证是否为"平台缺陷"
- 同一段逻辑在 CPU 上跑是否正确？**CPU 正确 + NPU 崩** → 大概率是平台算子缺陷或数值/内存问题，而非官方代码 bug。
- 对照 pitfall-index 的桶定义，确定回退/迂回/写算子的路线。

## 产出物

- `tasks/<task_id>/loops/<loop_id>/doc/isolation_<op>.py` —— 可复现的最小隔离脚本
- `doc/notes.md` —— 崩点结论（哪个 stage/op、触发 kernel、shape/dtype、CPU 对照结果）
- 脚本保留,供后续"修复后回归"复用。定位结论必须留痕（可删脚本，别删结论）。
  留痕的价值：下次再遇到同类静默错，能直接对上，不再重新隔离一遍。

## 经验

- 崩点有时会**污染设备状态**：一个 507015 之后，同张卡上后续进程可能仍异常。定位用干净卡，失败重试换卡。
- 不要因为"报错栈指向 X"就直接改 X。先确认 X 是根因还是"第一个同步点"——这是本 skill 最常被跳过、也最致命的一步。