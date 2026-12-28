# FEM 软体仿真

[English](../en/deformable-simulation.md) | [中文](deformable-simulation.md)

加载引擎前，用 `get_adapter_capabilities(name, profile="coupled")` 查询 `deformable.scene`、网格类型和 `variant.fixed`。

同时包含刚体源和 FEM 网格的场景，默认请求和显式指定 `profile="coupled"` 都会选择耦合配置。该配置包含适配器的标准张量能力，实例化后的导入报告也使用同一配置。

在后端支持的 `model_file` 或 `entity_assets` 场景中声明 `SceneCfg.deformable_meshes`。缺少场景来源时抛出 `NotImplementedError`。SuperDex 仅支持刚体场景。

Isaac Sim 复用实体场景的 worker 和 CUDA IPC。协议版本 4 传输刚体状态，版本 5 增加节点数据。

MuJoCo 和 MJWarp 不支持便携 FEM 网格。EnJade 支持薄壳和四面体。适配器不会推算节点质量，原生模型保留已定义的质量。使用掩码批量恢复完整映射场景前，请检查张量生命周期的 `packed_scene_reset` 能力。

使用 `root_mode="prismatic"` 时，在挂载坐标系中声明 `root_axis`，以米设置 `root_range`，并用 `unisim.scene.entities` 的 `PrismaticDrive` 配置 `root_drive`。它指定关节名、位置和速度增益及力上限。需要时同时指定挂载质量和主惯量。

## 构建和推进场景

使用 `SemanticRequirements(features=("tensor.stepping", "deformable.volume"))` 在构造时检查步进和体网格支持。将示例中的 `robot.xml` 替换为支持的关节模型。

```python
import numpy as np
import torch
from unisim import DeformableMesh, create_backend
from unisim.dr.types import ModelSourceDescriptor
from unisim.scene import SceneCfg
from unisim.scene.entities import SceneEntitySpec

solid = DeformableMesh(
    name="solid",
    vertices=np.array([[0, 0, 0.3], [0.1, 0, 0.3], [0, 0.1, 0.3], [0, 0, 0.4]]),
    elements=np.array([[0, 1, 2, 3]]),
    youngs_modulus=1e4,
    poisson_ratio=0.3,
    density=1000.0,
)

scene = SceneCfg(
    entity_assets=(SceneEntitySpec(
        "robot", ModelSourceDescriptor("robot.xml"), root_mode="fixed"
    ),),
    deformable_meshes=(solid,),
)
sim = create_backend("newton", scene, 32, 0.002, newton_device="cuda:0")
nodes = sim.get_deformable_views("solid")
rigid = sim.get_state_views()
forces = torch.zeros_like(nodes["positions"]).contiguous()
forces[0, :, 2] = 0.1
sim.set_deformable_force_tensor("solid", forces)
ctrl = torch.zeros((sim.num_envs, sim.num_actuators), device=forces.device)
sim.step_tensor(ctrl)
sim.set_deformable_force_tensor("solid", torch.zeros_like(forces))
rows = torch.tensor([0], device=forces.device)
sim.set_state_tensor(rows, rigid["qpos"][rows], rigid["qvel"][rows])
sim.close()
```

`get_deformable_names()` 返回声明的网格名称，`get_deformable_views(name)` 返回地址稳定、逻辑只读的 Torch 节点状态视图 `positions` 和 `velocities`，形状均为 `(num_envs, num_vertices, 3)`，使用环境局部世界坐标。步进和重置后地址保持稳定。`set_deformable_state_tensor(name, env_indices, positions, velocities)` 按选择器顺序提交选定行。`reset_deformables_tensor(env_indices)` 恢复静止位置与零速度，同时保留刚体位置和速度。常规刚体选行状态提交（包括 packed mask reset）在同一生命周期中重置对应的软体行。`set_deformable_force_tensor(name, forces)` 提供以牛顿为单位的持久世界坐标节点力，在每个子步生效，且重置后持续生效，直到被覆盖。

| 刚柔耦合运行时 | 刚柔接触 | 设备状态 | 设备节点力 |
|---|---|---|---|
| Newton 1.5.1 | SolverMuJoCo 与 SolverVBD 原生实验性滞后冲量 proxy；已验证体积软体冲量及薄壳持续载荷反馈 | 原生耦合父模型数组的 Torch 别名 | 支持 |
| Isaac Sim 5.1 | PhysX beta mapped entity 场景；已验证体积软体反作用和薄壳接触，平板测试中未观察到薄壳反作用 | 地址稳定的 CUDA IPC 张量，通过 PhysX 设备到设备复制发布 | 已安装的软体 Tensor API 不提供 |
| libuipc 1.0.1 | 原生固定基座 affine-body 转动/滑动关节与 FEM 在隔离子场景中耦合 | 稳定 D2D 刚体和网格快照，投影为 Torch 状态 | 默认 CUDA 张量输入经显式主机入口，扩展 SDK 支持原生 D2D 入口 |
| EnJade | MJCF 单个薄壳或四面体网格，URDF 多个命名网格 | CUDA graph 发布的实时视图 | 不支持；原生张量 I/O 对软体只读 |

Newton 复用现有适配器的刚体导入、驱动控制、packed reset 和刚体状态视图。proxy 求解器使用原生滞后反馈，且子求解器内部具有独立状态；瞬时冲击和薄壳可能需要更小的时间步或适当的接触参数。刚柔耦合 Newton 接受 `deformable_iterations`、`deformable_contact_radius` 和 `deformable_contact_margin`。Isaac 要求 `entity_assets`，并通过工厂设置 `isaacsim_tensor_cuda_ipc=True`，使用 5.1 worker。`get_adapter_capabilities(engine, profile="coupled")` 声明可移植配置，`sim.get_capabilities()` 报告实例能力。任务需要时协商 `deformable.state.alias`、`deformable.force.tensor`，以及分别声明的 `deformable.articulation.volume_feedback` 和 `deformable.articulation.surface_feedback`。

Newton 耦合场景和 Isaac Sim CUDA IPC 场景不支持完整物理状态快照回放。Isaac Sim 仍支持原生录制。

### Genesis 声明拓扑 FEM

Genesis 1.3.3 的公开导入接口会重新生成网格，无法保证声明的节点顺序和单元连接关系。UniSim 将其薄壳和四面体场景均标为 unsupported。

### EnJade 可移植薄壳和四面体

EnJade 的 MJCF 接口接收单个网格，URDF 接口可同时接收薄壳和四面体。四面体需要支持 `SolidMaterial` 和 `SolidCfg` 的 EnJade 以及重新构建的原生内核。EnJade 根据静止体积和密度计算每个单元的质量，向四个节点各分配四分之一。有非零电机惯量时，必须以 `enjade_ignore_armature=True` 明确允许近似动力学。

### libuipc 刚柔耦合关节体

通过 `create_backend("libuipc", scene, num_envs, sim_dt, libuipc_device_id=0)` 仿真固定基座 MJCF 标量滑动关节、有限位转动关节、固定连杆和基本碰撞几何。关节体和 FEM 约束共享一个 CUDA IPC world，环境通过子场景隔离。公开标量关节坐标由原生仿射变换投影得到，刚体与关节约束刚度为近似参数。位置驱动目标通过 CUDA Torch PD 控制转为原生关节力。官方 pyuipc 1.0.1 运行时使用可计量的主机关节力和状态重置入口，并以 D2D 复制发布公开状态。可选的 `libuipc_device_io=True` 配置需要扩展 SDK 的设备状态与设备力功能。它在 CUDA 存储之间直接传输关节力、节点力和选定状态数据，选行重置索引仍经主机选择原生地址区间。`get_tensor_transfer_stats()` 提供实测 D2H、H2D、D2D 次数及字节数。两种配置均不提供求解器状态的直接别名。

默认主机桥接模式下，`get_state_views()` 返回 CPU 快照，显式指定 CUDA 设备则返回该设备上的快照。持续读取可使用 `bind_host_bridge_io` 绑定的打包计划。直接设备模式返回持续更新的设备视图。两种模式均在更新控制前检查有限性，每批控制回读一个字节的校验标志，物理子步共用该结果。

扩展 SDK 的 Python 绑定需要 `AffineBodyDeviceStateFeature`、`FiniteElementDeviceStateFeature`、`FiniteElementForceDeviceFeature`、`PrismaticJointEffortDeviceFeature` 和 `RevoluteJointEffortDeviceFeature`。本地验证使用重新编译的 CUDA backend 及 CPython 3.12 验证绑定；标准 wheel 仍可用于默认主机入口配置。原生耦合配置拒绝可移动基座、不支持的关节、接触排除、受支持的站点 framepos 以外的传感器与固定变体。

## 运行时配置

| 运行时 | 配置 | 仿真和数据通道 |
|---|---|---|
| Newton 1.5.1 | `uv sync --extra newton`；显式指定 `device="cuda:0"` 或绑定进程设备 | SolverMuJoCo 和 VBD 共用原生设备视图 |
| Isaac Sim 5.1 | 独立 Python 3.11 Isaac Sim/IsaacLab 运行时，通过 `UNISIM_ISAACSIM_PYTHON` 或 `UNISIM_ISAACSIM_HOME` 发现 | PhysX 实体场景通过 CUDA IPC 发布状态 |
| libuipc | 在主机环境安装支持 CUDA 的 `pyuipc` Python 发行包（导入 `uipc`）；`libuipc` 是 UniSim 空 extra | 原生稳定 Neo-Hookean 四面体、Neo-Hookean 薄壳及离散薄壳弯曲；一个 CUDA 世界中的原生碰撞隔离子场景，有限元状态访问器 |

Newton 的壳体和体网格共用 `deformable_iterations`、`deformable_contact_radius` 和 `deformable_contact_margin`。接触半径默认使用共用的 `flex_radius`，未声明时为 0.001 米。显式声明 `flex_radius` 时，默认搜索余量为有效接触半径的六倍，否则为 0.05 米。应根据每步预期位移选择余量，且余量至少是半径的两倍。接触响应使用原生刚度和阻尼默认值。libuipc 支持 `device_id` 和 `workspace`，会在指定目录或 `~/.cache/unisim/libuipc` 下创建独占工作目录，在关闭时清理。Isaac Sim 支持 `device_id` 和 `worker_timeout_s`。

### 派生软体命名传感器

每个实现了 `get_deformable_views` 的刚柔耦合适配器都通过 `get_sensor_view` 提供相同的派生命名传感器命名空间，下游命名传感器消费者因此无需后端私有传感器类型即可读取软体状态。`deformable:<mesh>` 按 EnJade `deformable` 顺序发布地址固定的 `(num_envs, 12)` 摘要：质心、平均速度、逐元素 `amin` 和 `amax`。`vertex:<mesh>:<i>` 以节点缓冲区别名的形式发布一个节点位置，形状为 `(num_envs, 3)`。`get_sensor_names()` 和 `get_sensor_inventory()` 包含这两类名称。摘要在每步或状态提交后的首次读取时原地重新发布，因此只标记 stale 的步进边界仍能提供当前值，且摘要地址在刷新之间保持不变。EnJade 自身的 CUDA graph `deformable` 和 `vertex_position` 传感器类型保留其 graph 发布路径；它们的名称保留 `deformable:` 和 `vertex:` 前缀，私有传感器不会遮蔽派生命名空间。

## 验证

`assert_deformable_backend_conformance(backend)` 按声明的能力验证设备视图地址、传感器发布和选行重置隔离。

Newton 和 Isaac Sim 的 `tests/adapters/<engine>/test_coupled_deformables.py` 覆盖关节体接触。`tests/adapters/libuipc/test_coupled_backend.py` 验证 libuipc 的控制和选行重置。

配套 UniLab `soft_gripper_lift` 训练配置也已在本地 RTX 4090 上使用 Torch 2.14.0 和相同引擎版本验证。Newton 使用 32 个环境、256 个环境步完成一次 PPO 学习迭代，Isaac Sim 使用 8 个环境、64 个环境步完成一次迭代，两者均保存了 checkpoint。任务包含三个滑动关节的夹爪和一个四面体软体，覆盖场景构建、packed episode reset、设备端观测、驱动策略与学习器更新。

libuipc 的 UniLab 训练配置分别在官方 SDK 和重编译的直接设备 SDK 下，以八个环境、64 个环境步完成一次 PPO 学习迭代。两者均通过双环境 Manager 选行重置隔离与设备视图地址稳定测试；直接设备配置额外验证关节力及节点力 D2D 传输，控制步中无 D2H 数据传输。
