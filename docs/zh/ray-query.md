# Ray-Query 插件契约

[English](../en/ray-query.md) | [中文](ray-query.md)

UniSim 定义了 backend-neutral、tensor-only 的 ray-query 插件契约。独立分发的 `uniray` 等实现可以在不暴露引擎私有类型的前提下提供批量 ray 查询，不再提供 NumPy host 运行时。

## 公开接口

以下名称均可从 `unisim` 包根安全地惰性导出。生命周期位于 `unisim.perception.ray_query`，共享 descriptor 位于 `unisim.perception.descriptors`：

- `RayCaster` —— `materialize(scene)` → 位姿/几何更新 → `trace_tensor()` → `close()`。
- `RaySceneDescription` —— 冷路径消费的 detached SoA 场景描述。
- `RayCollisionDescription` / `MeshDescription` —— detached mesh topology、
geom/mesh identity、semantic tag 与 body ancestry。
- `RayCasterCapabilities` —— 细粒度 capability 声明。
- `RayTraceOutputs` / `RayTraceTensorResult` —— 输出请求与 caster 持有的持久 Torch
结果 view。
- `RayTraceFilter` —— 不可变的静态 geom/body/tag filter。
- `PoseTensorView` / `RayGeometryTensorView` —— 调用方持有的 Torch 位姿与几何输入。
- `RayGeometryState` —— 用于构建 tensor view 的冷路径 detached 几何描述，不是运行时
host 更新接口。
- `GeomType` / `geom_type(...)` —— 几何基元类型及 fail-closed 的原生 MuJoCo geom
code/名称映射。
- `require_ray_trace_outputs(...)` / `require_ray_trace_query(...)` —— fail-closed 的
输出与富查询协商。
- `RAY_CASTER_SPECS` / `ray_caster_spec(...)` —— 插件清单。
- `create_ray_caster(...)` —— 惰性工厂分发。
- `FakeRayCaster` —— CPU 解析参考实现及其 Torch transport profile。
- `assert_ray_caster_conformance(...)` —— 可复用的 tensor 生命周期检查。

这些接口共同描述一个 tensor-only 生命周期。

## 类型边界

冷路径场景与 descriptor 使用 NumPy 数组；运行时位姿、几何、ray 与结果使用 caster 已 声明设备上的 Torch tensor。`mujoco.MjModel`/`mujoco.MjData`、Warp 数组、CUDA 指针、 stream、event 以及其他后端私有类型不得出现在签名或结果中。导入 `unisim` 不会导入任何 引擎 SDK 或 Torch；插件和 tensor 方法按需加载。契约没有 NumPy 位姿更新、host ray 输入、host 结果容器或 host readback 接口。

## 场景与 collision 描述

`RaySceneDescription` 携带 `geom_types`、`geom_sizes` `(n, 3)`、 `geom_local_pos` `(n, 3)`、`geom_local_quat` `(n, 4)`（单位 `wxyz`）和 `geom_body_ids` `(n,)`，外加显式的 `num_bodies`。`body_names` 是公开 body 轴；匿名 MuJoCo body 会获得稳定的 `body_<i>` alias。可选 body-name 选择会重排该轴并 remap geom body ID。Geom 在所属 body 的局部坐标系中表达，尺寸遵循 MuJoCo 基元约定。所有数组在构造 时校验、拷贝并写保护。

MuJoCo family 后端通过 `SimBackend.get_ray_scene_description(body_names=None)` 提供 场景，并用 `geom_type` 映射原生 code。投影仅保留 `contype` 或 `conaffinity` 非零的 geom。model 与 asset 解析仅发生在冷路径；ray 热路径不会解析 model 或刷新 descriptor。 Motrix 通过同一套投影读取其编译后的 `SceneModel`：plane、primitive 与 heightfield 均可投影，mesh、SDF geom 与逐行 variant 几何在 capability 层 fail closed。每个后端都通过 `SimBackend.get_perception_capabilities()` 声明自己提供的能力；见[感知 co-design](perception-codesign.md)。

`SimBackend.get_ray_collision_description(body_names=None)` 返回 companion `RayCollisionDescription`，包含 `geom_names`、source-qualified `geom_tags`、去重后的 `MeshDescription` asset、`geom_mesh_ids` 和可选无环 `body_parent_ids`。Geom 实例与 mesh asset 分别拥有 identity，且只在同一 descriptor/materialization 生命周期内稳定； rebuild 会使旧 identity 失效。Portable caller 通过 `collision=...` 传入 companion 并 materialize `collision.scene`，不需要 backend-specific builder。

## 生命周期

1. `create_ray_caster(name, num_envs=..., num_rays=...)` 在导入插件前固定 batch 形状。 `materialize(collision.scene)` 绑定不可变场景与单位位姿；重复 materialize 会失败。 2. `bind_pose_layout(body_names)` 只解析一次不可变 body 顺序，且必须等于 `scene.body_names`。 3. `update_pose_tensor(PoseTensorView)` alias 调用方持有的 float32 `(E, B, 3)` position 与 `(E, B, 4)` `wxyz` quaternion，并位于已声明设备。packed-strided view 在最后一维 stride 为 1 且 stride 为正、不重叠时可用。`update_geometry_tensor()` 对几何 view 遵循相同所有权规则。传入 `refit=False` 可将加速结构 refit 延迟到随后调用的 `update_pose_tensor()`；默认 `refit=True` 保持几何更新后可立即 trace。 4. `trace_tensor(ray_origins, ray_directions, max_distance, env_ids=None, outputs=None, min_distance=0.0, ray_filter=None)` 在调用方当前 stream 上返回持久 Torch view。 5. `close()` 幂等释放资源；之后的查询必须失败。

caster alias 位姿存储而不是复制它，并在 kernel 内完成四元数分量转换。场景替换是 rebuild，而不是变更。

## Trace 语义

ray 使用世界系坐标且方向为单位向量。共享 `(num_rays, 3)` batch 广播到每个选中行；逐 环境 `(rows, num_rays, 3)` batch 要求 `supports_per_env_rays`。输入必须是已声明设备上的 contiguous float32 tensor，`env_ids` 是 contiguous 一维 int64 tensor。`max_distance` 是正有限标量。未命中精确报告 `max_distance` 和 `hit == False`；结果行遵循选择顺序。

结果 tensor 可能是实现持有的 buffer view，会被下一次相同 profile 的 `trace_tensor` 复用；需要跨调用保留结果的消费者必须自行复制。有限性与输出 ID 诊断使用 device-side validation 或显式 debug read，不强制热路径同步。

`min_distance` 为含下界，`max_distance` 为不含上界：`min_distance <= distance < max_distance`，且下界必须严格小于上界。`min_distance == 0` 时零距离命中有效；被过滤 或过近的候选视为正常 miss。等距命中使用较小的 public geom index。

`RayTraceFilter` 在单次调用内不可变，并对所有环境与 ray 相同。Allowlist 与 ancestor/body exclusion 采用 AND 语义。Ancestor exclusion 要求 `body_parent_ids`；未知 identity fail closed。空 `RayTraceFilter()` 是显式 no-op。

Mesh 命中使用 geometric face normal，不是 smooth normal；primitive 命中使用对应 side/cap normal。caster 将 normal 变换到世界系，并在与 ray direction 点积为正时翻转； 点积精确为零时保留有限 normal。Public mesh descriptor 拒绝退化三角形。精确共享 mesh edge 的相邻 face 可能给出不同 normal；distance 与 geom identity 仍保持确定性。

## Capability

`RayCasterCapabilities` 声明：

- `supports_per_env_rays` —— 3-D 逐环境 ray profile。
- `supports_tensor_pose_sync` / `supports_tensor_geometry_sync` /
`supports_tensor_rays` —— tensor 位姿、几何与 trace 生命周期。
- `supports_device_output` —— caster 持有的持久 Torch 结果 buffer。
- `torch_devices` —— 接受的 Torch 设备族或精确 CUDA index。
- `stream_event_ownership` —— 顺序所有权；当前只支持 `caller`。
- `supports_hit_point`、`supports_tensor_normal`、`supports_geom_id`、
`supports_body_id` —— 可选结果字段。
- `supports_static_filter` / `supports_min_distance` —— 静态过滤与包含下界。

未声明的请求抛出 `UnsupportedCapabilityError`。Device output 要求完整 tensor profile 和 caller stream ownership。只声明 `cpu` 的 caster 必须拒绝 CUDA tensor，反之亦然，且不得 复制到其他设备。

以下声明只覆盖 tensor 路径。

| Capability | Fake | `uniray` |
| --- | --- | --- |
| Tensor pose sync | CPU | 按实例声明的 CPU/CUDA |
| Tensor rays | CPU | 共享与逐环境 |
| Persistent Torch output | CPU | caster 持有的可复用 view |
| Stream ownership | caller | caller |
| Hit point / geom ID / body ID | tensor | tensor |
| Normal | tensor | tensor |
| Static filter / minimum distance | tensor | tensor |
| Mesh / hfield | public descriptor + 参考求交 | 当前 profile 支持；hfield 在冷路径三角化为 mesh |

## 参考实现与插件发现

`FakeRayCaster` 在 CPU 上以 NumPy 对基元与三角形 mesh 做解析求交，并通过 Torch transport profile 暴露结果；其位姿与 CPU tensor 输入校验通过 `unisim.perception.fake_tensor` 与 `FakeBatchRenderer` 共享。 `assert_ray_caster_conformance(caster)` 覆盖生命周期顺序、解析距离、富查询、两种 ray profile、选中行、持久输出与 fail-closed 拒绝。

`RAY_CASTER_SPECS` 将 `uniray` 声明为 available `PluginSpec`。插件需在顶层暴露 `create_ray_caster(num_envs=..., num_rays=..., **kwargs) -> RayCaster`；工厂惰性导入， 缺少包或入口点时给出 `OptionalDependencyError`。未知 caster 名称抛出 `ValueError`。
