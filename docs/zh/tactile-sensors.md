# 触觉传感器插件契约

[English](../en/tactile-sensors.md) | [中文](tactile-sensors.md)

UniSim 提供后端中立的触觉计算生命周期。触觉实现负责自己的材料模型、求解器、设备缓冲区和输出布局；UniSim 只负责脱离引擎的场景、安装位姿、运行位姿输入、生命周期和字段元数据。导入 `unisim` 不会导入 Unitac、Torch、CuPy 或 CUDA runtime。

## 场景与几何

`TactileSceneDescription` 在输出需要碰撞几何时复用公共 `RayCollisionDescription`，并复用 `RaySiteFrameDescription` 表示传感器相对安装体的局部位姿。仅依赖接触的输出可以使用 `collision=None` 物化。`object_body_names` 选择 body；存在碰撞几何时，可选的 `object_geom_names` 将感知范围精确限制到指定碰撞 geom，默认使用这些 body 下的全部 geom。`pose_body_names` 声明调用者传给 `update_pose()` 的 body 轴布局。`geometry_state` 可携带与碰撞 geom 顺序对齐的逐环境快照，来源为 `SimBackend.get_ray_geometry_state()`。可在冷路径调用 `SimBackend.get_ray_collision_description(body_names=...)`、`SimBackend.get_ray_geometry_state()` 和 `SimBackend.get_ray_site_frames(site_names)` 构造场景。插件可以拒绝自身无法表示的几何随机化。几何改变后需要构造新场景并调用 `rebuild()`；插件可以拒绝逐环境拓扑或几何差异。名称和数组均脱离引擎所有权。SDF、FEM 矩阵、marker 网格和图像标定等求解器专属数据不属于该描述。

## 生命周期

```python
from unisim.factory import create_tactile_sensor

sensor = create_tactile_sensor(
    tactile_type="hydroshear",
    num_envs=64,
    config=tactile_config,
)
sensor.materialize(scene)
sensor.update_pose(body_pos, body_quat)
sensor.advance()
observation = sensor.read()
sensor.reset([0, 3])
sensor.close()
```

UniSim 固定加载 `unitac` 包，`tactile_type="hydroshear"` 选择触觉实现。UniSim 原样传递 `config`，不解析实现专属配置项。

| 操作 | 语义 |
| --- | --- |
| `materialize(scene)` | 一次性绑定所选输出所需的输入和传感器安装位姿。缓存的 body 位姿从零平移和单位 `wxyz` 旋转开始；依赖位姿的输出在第一次 `advance()` 前必须通过 `update_pose()` 同步实际位姿。 |
| `update_pose(pos, quat, env_ids=None)` | 替换所选行的世界位姿；输入位置形状为 `(rows, bodies, 3)`，单位 `wxyz` 四元数形状为 `(rows, bodies, 4)`。不会推进历史状态。 |
| `update_contact_data(contacts, env_ids=None)` | 替换选中行的逐 site 接触输入。`TactileContactBatch` 包含 active/count 字段，以及世界坐标系下按接触数加权的位置和力聚合值。不会推进历史状态。 |
| `advance(env_ids=None)` | 根据最近缓存的输入，为全部或选中环境计算输出，并且只推进一次对应行的历史状态。即使输入未变，重复调用仍会重复推进。 |
| `read()` | 读取最近观测，不改变状态。`materialize()` 后且第一次 `advance()` 或 `reset()` 前读取属于实现错误；`reset()` 后可在第一次 `advance()` 前读取清零值。 |
| `reset(env_ids=None)` | 清除全部或选中环境的历史状态和观测值，并保留缓存位姿。 |
| `rebuild(scene)` | 仅在声明 `supports_geometry_rebuild` 时重新绑定静态几何。成功后会清除历史、使旧输出视图失效，并要求在下次 `advance()` 前重新同步位姿。 |
| `close()` | 释放资源；可重复调用。关闭后其他操作失败。 |

`TactileSensorCapabilities` 声明接受的位姿/接触输入 profile、输出 profile、选中环境输入与推进支持、几何重建支持和 CUDA stream 所有权。`TactileFieldSpec.inputs` 列出每个输出依赖的输入，使调用者可以跳过无关的状态读取和计算。未声明的 profile 会 fail closed。

## 观测

`sensor.read()` 返回字段名到数组或张量的映射。`sensor.output_specs` 为每个字段声明完整形状（包含环境维度）、dtype、单位、坐标系、维度名称、缓冲区所有者和复用生命周期。尺寸可变的维度可标记为 `None`。插件自行选择输出结构；契约不要求规则 marker 网格或固定通道集合。

## 有序刚体对接触批次

`SimBackend.bind_body_pair_contact_views(names)` 按请求顺序绑定稳定的 `BodyPairContactBatch` 视图。`refresh_body_pair_contact_views(names)` 发布最近一次已完成接触求解。每个 slot 提供 `active`、`count`、`position_w` 和 `force_w`，形状依次为 `(environment, slot)`、`(environment, slot)`、`(environment, slot, 3)` 和 `(environment, slot, 3)`。位置是第一刚体表面接触见证点的算术平均值；力是第二刚体作用于第一刚体的完整刚体对合力，包括切向分量。无接触行均为零。

MuJoCo 和 Motrix 绑定要求原生传感器提供 `found`、`force`、`dist`、`pos`、`normal`、`tangent`，且不做后端归约。可配置的原生接触记录容量会与报告的匹配数量核对；溢出或计数不一致时会报错，不发布不完整聚合。MJWarp 保留既有实现和容量行为。

## UniTac 边界

`create_tactile_sensor(tactile_type=..., num_envs=..., num_sensors=..., config=..., **kwargs)` 从 Python entry-point 组 `unisim.tactile_sensors` 解析一个 provider，并仅在选中后加载。Provider 接收不透明的 `config` 并返回 `TactileSensor`；工厂不导入 UniLab，也不依赖 UniLab。

基础包保持 NumPy-only。选中的 provider 在创建或物化传感器时加载其可选计算库；未使用触觉传感器的项目不需要安装 provider 包。
