# ADR：torch-first 域随机化 Payload

[English](../en/adr-dr-torch-first-payloads.md) | [中文](adr-dr-torch-first-payloads.md)

## 状态

已接受（2026-10-19，UniLab issue #2410）。

## 背景

全栈 DR 审计（UniLab `DR_AUDIT.md`，2026-10-19）发现公开域随机化契约携带两套并行的 payload 载体：NumPy `ResetRandomizationPayload` 服务 host 平面，`TensorResetRandomizationPayload` 服务 device-resident 适配器，`require_op_host_payload` 则给 interval op 提供了公开的 host payload 契约。同一个 `push` interval 项有两种 payload 语义——host 适配器上的 payload 是采样范围、由后端内部全局 RNG（`np.random`）采样，而 MJWarp device 路径上是生产方采样的最终力表——导致 Manager seed 无法约束 host push。`base_mass_delta` 与 `base_com_offset` 是 host-only 字段，被排除在 device payload 之外（`PACKED_RESET_HOST_ONLY_FIELDS`），迫使 owner 预先把 delta 合成为绝对值表。`DomainRandomizationCapabilities` 每个适配器只声明单一 term 集合，掩盖了 host 与 device 平面支持不同子集的事实（MJWarp `geom_size`、Isaac host-mapped 与 CUDA IPC 两条通道）。后端 conformance 从不断言声明的 reset term 真正改写了 model field。UniLab 一侧，CUDA 采样的 reset 值在提交前还要经过 CPU tensor 强制，付出一次 D2H→H2D 往返。

## 决策

公开 DR 契约改为 torch-first / torch-only：

- 从公开契约中移除 `ResetRandomizationPayload`（NumPy）与 `require_op_host_payload`。`TensorResetRandomizationPayload` 是唯一公开的 reset payload；类名保持不变，并新增 `base_mass_delta` / `base_com_offset` 字段，覆盖全部 16 个 reset term。`IntervalTermOp.payload` 与 `TensorIntervalPayload` 是 torch-first 的 interval 载体；`body_ids` 同样 torch-first。
- payload 字段保持 `Any` 类型注解与惰性 torch 校验（`validate_tensor_reset_payload`、`validate_interval_op`），使 `unisim-core` 维持仅依赖 NumPy 的打包契约：base 包绝不在模块顶层 import torch。
- payload tensor 保留在调用方选择的 Torch 设备上。公开契约不暴露 host/device 执行平面协商，也不引入配置开关。
- MuJoCo 与 MJWarp 按 fixed gain、affine bias 以及精确的规范 gain/bias 关系识别执行器。reset `kp` 只写位置伺服的 `gainprm[0]` 与 `biasprm[1]`；reset `kd` 对位置伺服写 `biasprm[2]`，对速度伺服同时写 `gainprm[0]` 与 `biasprm[2]`。独立的 `kp_mask` / `kd_mask` 字段是形状为 `(nu,)` 的一维 `torch.bool` 选择器。省略掩码时选择全部兼容伺服并跳过其他执行器类型；提供掩码时，false 列保持当前位值，显式选中的不兼容列在任何模型写入前报错。`DomainRandomizationCapabilities.supports_actuator_gain_masks` 声明支持情况；包括私有行重排与 IPC 路径在内，所有未 opt-in 后端都会拒绝掩码。冷路径 `get_reset_term_target_mask()` 元数据向 packed transaction 与 conformance 公开实际生效列。
- 自 UniLab issue #2550 起，`DomainRandomizationCapabilities` 只保留一个 `supported_reset_terms` 集合与一个 `supported_interval_terms` 集合，声明后端通过其私有 host 与 device 路径能够实现的全部 term。`DataPlaneName`、device 专用 term 集合、plane 参数与 helper 均被删除。未声明的 term 按名称快速失败；聚合 capability 只使用 `dr.reset.*` 与 `dr.interval.*`。
- delta 项不再仅限 host。packed reset transaction stage `base_mass_delta` / `base_com_offset`，并在 commit 时与权威 baseline（由冷 NumPy metadata leaf `get_reset_term_default()` 提供）在 torch 中合成为最终绝对的 `body_mass` / `body_ipos` 表（`final = baseline + delta`）。`PACKED_RESET_HOST_ONLY_FIELDS` 已删除。
- push 在所有后端统一为生产方采样，沿用 MJWarp device 模式。后端内部的全局 RNG push 采样（MuJoCo、Motrix）已删除；host 适配器缺少生产方采样的 push payload 时快速失败。
- NumPy 仅保留在显式边界之后：host 边界适配器（MuJoCo、Motrix、IsaacGym、IsaacSim、subprocess IPC）使用的 adapter 私有 `unisim.dr._host` 转换 helper、`get_reset_term_default()` 等冷元数据，以及 serialization/playback leaf。
- 后端 conformance 长牙：每个声明 reset randomization 的适配器必须对至少一个声明的 reset term 完成可验证的往返——写入非 baseline 值、commit、在新事务中读回 baseline 并断言 allclose。对于支持掩码的执行器增益，预期表仅在 `get_reset_term_target_mask()` 选中列采用请求值，其余列必须逐列保持；只要存在兼容列，完全无效的写入就会失败。

## 影响

- 构造 NumPy reset 或 interval payload 的消费者必须改为构造 torch tensor。消费方只查询统一的 term 支持，不再选择 capability 平面；适配器仍在私有执行边界校验实际 payload 设备。
- UniLab 一侧 CUDA 驻留的 reset DR 不再付出 D2H→H2D 往返；event term 直接提交 device tensor。
- device 专属实现差异不再分裂公开能力声明。host bridge 在内部转换；device-resident 适配器可对已声明 term 使用私有 host fallback，例如 MJWarp 对 `geom_size` 及其派生 bounds 的处理。
- adapter 私有的 NumPy 转换集中在 `unisim.dr._host` 并保持私有：不进入 `__all__`，也不构成 Manager 代码的公开 fallback。
- Genesis 不是 host 边界适配器，不 import `unisim.dr._host`；其统一的 runtime DR 生命周期在 backend 绑定的 CUDA device 上直接消费 Torch tensor，并继续拒绝 CPU payload。
- 声明但无效的 reset term 会被 conformance 捕获，而不是靠下游观察漂移才发现。纯位置伺服模型的 reset 增益写入保持逐位不变；混合模型不再需要为速度、motor、general 或其他未选中执行器回填名义值。

## 相关决策

- [tensor 生命周期 ADR](adr-tensor-lifecycle.md) 定义该 payload 家族接入的可选、快速失败 tensor 生命周期。
- [packed reset 生命周期 ADR](adr-packed-reset-lifecycle.md) 定义组合并提交 torch payload 的事务。
- [统一 Genesis DR 生命周期 ADR](adr-genesis-dr-lifecycle.md) 把 device-resident 契约统一应用到 Genesis whole-MJCF 与 portable 场景。
- [legacy NumPy removal ADR](adr-legacy-numpy-removal.md) 定义其余公开 NumPy leaf。
- UniLab [ADR-0015：无 Numba runtime 与显式 NumPy leaf 边界](https://github.com/Motphys/UniLab/blob/main/docs/sphinx/source/adr/ADR-0015-no-numba-and-explicit-numpy-leaf-boundaries.md) 在消费侧约束 NumPy 只能位于显式 leaf owner。
