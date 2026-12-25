# FEM 软体仿真

[English](../en/deformable-simulation.md) | [中文](deformable-simulation.md)

UniSim 为 Newton VBD、Isaac Sim PhysX、libuipc、Genesis FEM、SuperDex 和 EnJade 提供有限元网格场景契约。通过 `create_deformable_backend()` 创建独立软体场景，或将 `DeformableSceneCfg` 传入标准 `create_backend()` 工厂。两者均返回 `DeformableBackend` 契约。使用 `SceneCfg.deformable_meshes` 和现有 `SimBackend` 生命周期，在支持的刚柔耦合配置中同时仿真软体网格和关节机器人。

MuJoCo 4.2 和 MJWarp 使用与刚体任务相同的 UniLab 场景交互路径。`SceneCfg.deformable_meshes` 在 MJCF 场景片段合并后注入 `MjSpec`：每个节点成为一个 free-joint body，网格成为带 Neo-Hookean 体积或薄壳弹性的原生 flex。任务的 `model_file`、`entity_assets`、`entities`、site 传感器、动作和 Manager reset 逻辑保持不变；适配器只负责 flex 翻译和节点外力生命周期。

## 构建和推进场景

```python
import numpy as np
from unisim import DeformableMesh, DeformableSceneCfg, create_deformable_backend

solid = DeformableMesh(
    name="solid",
    vertices=np.array([[0, 0, 0.3], [0.1, 0, 0.3], [0, 0.1, 0.3], [0, 0, 0.4]]),
    elements=np.array([[0, 1, 2, 3]]),
    youngs_modulus=1e4,
    poisson_ratio=0.3,
    density=1000.0,
)
scene = DeformableSceneCfg(meshes=(solid,), gravity=-9.81, ground=True)
with create_deformable_backend("newton", scene, num_envs=2, sim_dt=0.01, device="cuda:0") as sim:
    sim.step(2)
    state = sim.get_deformable_state("solid")
    sim.reset([1])
```

每个网格声明不可变的节点坐标（米）、整数三角形或四面体连接关系、杨氏模量（帕斯卡）、泊松比 `[0, 0.5)` 以及体密度（kg/m³）。三角形薄壳还需要以米为单位的材料完整厚度 `thickness`。所有四面体必须具有正的有向体积。声明的节点顺序即公共状态的节点顺序。重力沿 Z 轴作用，可选地面位于 Z=0。

`get_deformable_state(name)` 返回独立的 float32 NumPy 位置和速度，形状均为 `(num_envs, num_vertices, 3)`。状态使用环境局部世界坐标（米及米/秒），公共状态中没有克隆环境的偏移量。

`set_deformable_state({name: DeformableState(positions, velocities)}, env_ids)` 按选择器给出的顺序写入指定环境。省略 `env_ids` 表示所有环境。多个对象的写入在提交给引擎前全部验证；原生提交过程中失败会将后端置为故障状态。`reset(env_ids)` 将所有已声明网格恢复到静止位置，并将节点速度置零。成功重置后可直接读取权威状态，无需额外的物理步进。

## 刚柔耦合训练场景

按原有方式声明刚体来源，在 `entity_assets` 中指定固定或浮动基座关节体，并向场景添加具名网格。以下示例复用上述 `solid` 网格。

```python
import torch
from unisim import create_backend
from unisim.dr.types import ModelSourceDescriptor
from unisim.scene import SceneCfg
from unisim.scene.entities import SceneEntitySpec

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
| Genesis 1.3.3 | 声明拓扑的四面体和三角薄壳与 MJCF 关节体处于同一场景；原生 FEM/刚体耦合 | 每步后从求解器帧重新发布的持久设备缓存；选定提交会暂存完整帧 | 不支持；求解器仅提供均匀体力 |
| EnJade | 三角薄壳以原生方式写入 `SceneCfg`；四面体需要原生 `.npz` 模型 | CUDA graph 发布的实时视图 | 不支持；原生张量 I/O 对软体只读 |

Newton 复用现有适配器的刚体导入、驱动控制、packed reset 和刚体状态视图。proxy 求解器使用原生滞后反馈，且子求解器内部具有独立状态；瞬时冲击和薄壳可能需要更小的时间步或适当的接触参数。刚柔耦合 Newton 接受 `deformable_iterations`、`deformable_contact_radius` 和 `deformable_contact_margin`。Isaac 要求 `entity_assets`，并通过工厂设置 `isaacsim_tensor_cuda_ipc=True`，使用 5.1 worker。`get_deformable_capabilities(engine, profile="coupled")` 声明可移植配置，`sim.get_deformable_capabilities()` 报告实例能力。任务需要时协商 `deformable.state.alias`、`deformable.force.tensor`，以及分别声明的 `deformable.articulation.volume_feedback` 和 `deformable.articulation.surface_feedback`。

### Genesis 声明拓扑 FEM

Genesis 1.3.3 构建每个原生 `FEMEntity` 时都会用 TetGen 对其 morph 重新四面体化并拆分表面四面体，因此仿真顶点永远不会与调用方声明的网格一致。UniSim 适配器改为注册声明拓扑实体：`sample()` 用声明的顶点和单元调用 `instantiate`，并从声明边界蒙皮一个可视几何体，因此顶点顺序、单元连接以及发布的 `(num_envs, V, 3)` 节点帧都严格遵循 `DeformableMesh`。缺少该实体接口的 Genesis 版本以 `DeclaredTopologyUnsupportedError` 失败关闭。Genesis 除逐帧的 `get_frame` 外没有节点速度查询，适配器在每步后将其复制到持久设备缓存；节点视图是发布的快照，不是别名。选定状态提交会暂存当前帧、散射请求行，并通过原生逐顶点 kernel 写回完整帧。

### EnJade 可移植薄壳

EnJade 在 `SceneCfg.deformable_meshes` 中接受与 URDF 并列的可移植三角薄壳，并将它们连同声明的 SI 材料映射为原生 `ClothCfg` 条目；它们通过原生 `SceneCfg` 编译路径与关节体合并。四面体网格会被拒绝并提示使用原生 `.npz` 模型，因为 EnJade 的 `SceneCfg` 编译路径只能编写薄壳。同时提供 `.npz` 模型和 `deformable_meshes` 会报错，而不是静默重复。

### SuperDex 独立 FEM

`create_deformable_backend("superdex", scene, num_envs, sim_dt)` 在每个环境一个 CPU `Scene` 上仿真四面体网格。SuperDex 的 `SceneBatchExecutor` 拒绝包含 soft actor 的场景，因此该配置不复用刚体适配器的批量执行器，也不与关节机器人耦合。SuperDex 没有节点速度查询；发布的速度是对上一次推进的后向有限差分，声明为 `APPROXIMATE`。节点力被拒绝，因为 `set_external_forces_on_dofs` 拒绝体积 soft actor。薄壳不可用，因为 1.3.0 wheel 未发布 shell actor 绑定。`material_model` 选择 `neo_hookean`（默认）或 `st_venant_kirchhoff`。

### libuipc 刚柔耦合关节体

通过 `create_backend("libuipc", scene, num_envs, sim_dt, libuipc_device_id=0)` 仿真固定基座 MJCF 标量滑动关节、有限位转动关节、固定连杆和基本碰撞几何。关节体和 FEM 约束共享一个 CUDA IPC world，环境通过子场景隔离。公开标量关节坐标由原生仿射变换投影得到，刚体与关节约束刚度为近似参数。位置驱动目标通过 CUDA Torch PD 控制转为原生关节力。官方 pyuipc 1.0.1 运行时使用可计量的主机关节力和状态重置入口，并以 D2D 复制发布公开状态。可选的 `libuipc_device_io=True` 配置需要扩展 SDK 的设备状态与设备力功能。它在 CUDA 存储之间直接传输关节力、节点力和选定状态数据，选行重置索引仍经主机选择原生地址区间。`get_tensor_transfer_stats()` 提供实测 D2H、H2D、D2D 次数及字节数。两种配置均不提供求解器状态的直接别名。

扩展 SDK 的 Python 绑定需要 `AffineBodyDeviceStateFeature`、`FiniteElementDeviceStateFeature`、`FiniteElementForceDeviceFeature`、`PrismaticJointEffortDeviceFeature` 和 `RevoluteJointEffortDeviceFeature`。本地验证使用重新编译的 CUDA backend 及 CPython 3.12 验证绑定；标准 wheel 仍可用于默认主机入口配置。原生耦合配置拒绝可移动基座、不支持的关节、接触排除、声明式传感器与固定变体。

## 运行时配置

| 运行时 | 配置 | 仿真和数据通道 |
|---|---|---|
| Newton 1.5.1 | `uv sync --extra newton`；显式指定 `device="cuda:0"` 或绑定进程设备 | 一个 VBD 模型，使用原生世界分组；显式 Warp 到主机的节点快照 |
| Isaac Sim 5.1 | 独立 Python 3.11 Isaac Sim/IsaacLab 运行时，通过 `UNISIM_ISAACSIM_PYTHON` 或 `UNISIM_ISAACSIM_HOME` 发现 | 实验性 PhysX beta 体积及表面软体；单个外置 Kit worker，主机共享内存打包状态 |
| libuipc | 在主机环境安装支持 CUDA 的 `pyuipc` Python 发行包（导入 `uipc`）；`libuipc` 是 UniSim 空 extra | 原生稳定 Neo-Hookean 四面体、Neo-Hookean 薄壳及离散薄壳弯曲；一个 CUDA 世界中的原生碰撞隔离子场景，有限元状态访问器 |
| Genesis 1.3.3 | `uv sync --extra genesis`；使用刚体适配器精确的 CUDA 或 AMDGPU 零拷贝配置 | 声明拓扑 FEM 实体与 MJCF 关节体同步推进；从求解器帧重新发布的持久设备节点缓存 |
| SuperDex 1.3.0 | `uv sync --extra superdex`（CPython 3.12 或 3.13，`superdex-uni` wheel） | 每环境一个 CPU `Scene`，原生 Neo-Hookean 或 StVK 四面体；主机 NumPy 状态 |

Newton 的软体工厂支持 `iterations`、`contact_radius` 和 `contact_margin`。默认接触半径为 0.001 米，碰撞搜索余量为 0.05 米。应根据每步预期位移选择余量，且余量至少是半径的两倍。接触响应使用原生刚度和阻尼默认值。libuipc 支持 `device_id` 和 `workspace`，会在指定目录或 `~/.cache/unisim/libuipc` 下创建独占工作目录，在关闭时清理。Isaac Sim 支持 `device_id`、`python` 和 `worker_timeout_s`。

### 派生软体命名传感器

每个实现了 `get_deformable_views` 的刚柔耦合适配器都通过 `get_sensor_view` 提供相同的派生命名传感器命名空间，下游命名传感器消费者因此无需后端私有传感器类型即可读取软体状态。`deformable:<mesh>` 按 EnJade `deformable` 顺序发布地址固定的 `(num_envs, 12)` 摘要：质心、平均速度、逐元素 `amin` 和 `amax`。`vertex:<mesh>:<i>` 以节点缓冲区别名的形式发布一个节点位置，形状为 `(num_envs, 3)`。`get_sensor_names()` 和 `get_sensor_inventory()` 包含这两类名称。摘要在每步或状态提交后的首次读取时原地重新发布，因此只标记 stale 的步进边界仍能提供当前值，且摘要地址在刷新之间保持不变。EnJade 自身的 CUDA graph `deformable` 和 `vertex_position` 传感器类型保留其 graph 发布路径；它们的名称保留 `deformable:` 和 `vertex:` 前缀，私有传感器不会遮蔽派生命名空间。

`DEFORMABLE_BACKEND_SPECS` 列出无需 SDK 的后端标识。`get_deformable_capabilities(name)` 返回体积、薄壳、主机状态、选定环境重置和原生材料模型的能力声明。两个工厂均可传入 `SemanticRequirements(profile="deformable", features=(...))` 进行无需 SDK 的能力预检查。不同的本构模型、求解器容差和接触模型即使使用相同的材料参数，也可能产生不同的轨迹。材料语义声明为近似支持。独立 libuipc CUDA FEM accessor 还提供 `get_deformable_state_tensor(name)` 设备到设备快照，以及 `set_deformable_nodal_force(name, forces, env_ids)` 持久主机节点力写入。这些能力分别独立于刚柔耦合实时张量视图与设备端力控制。暂不提供可移植软体渲染投影。

## 验证

`assert_deformable_backend_conformance(backend)` 验证具名网格顺序、状态形状、选定状态写入、独立主机快照和重置隔离。按运行时启用的测试 `tests/adapters/test_deformable_backends.py` 还通过真实求解器验证下落、非均匀节点速度产生的形变及地面接触。请在各个可选运行时环境执行该测试；基础测试套件覆盖无需 SDK 的契约验证，不会安装引擎 SDK。Isaac Sim 源码接入和 worker IPC 可独立于 SDK 测试。真实求解器测试已在本地 NVIDIA RTX 4090 上通过，使用 Newton 1.5.1、Isaac Sim 5.1.0 / IsaacLab 2.3.0 和 pyuipc 1.0.1，包含 Isaac 环境物理重叠时的碰撞隔离检查。

运行时测试 `tests/adapters/newton/test_coupled_deformables.py` 和 `tests/adapters/isaacsim/test_coupled_deformables.py` 在两个环境中验证固定基座滑动关节平板与声明的四面体和三角网格接触，检查设备发布地址、选行节点写入与联合重置，并测量关节体接触反馈。Newton 测试覆盖常规步进、原生 CUDA Graph capture、持久设备节点力及薄壳持续接触载荷。Isaac 测试验证体积软体反作用与薄壳碰撞；独立 libuipc 测试 `tests/adapters/libuipc/test_deformable_runtime.py` 验证原生 CUDA 快照、主机力写入及双向原生 affine/FEM 接触。

配套 UniLab `soft_gripper_lift` 训练配置也已在本地 RTX 4090 上使用 Torch 2.14.0 和相同引擎版本验证。Newton 使用 32 个环境、256 个环境步完成一次 PPO 学习迭代，Isaac Sim 使用 8 个环境、64 个环境步完成一次迭代，两者均保存了 checkpoint。任务包含三个滑动关节的夹爪和一个四面体软体，覆盖场景构建、packed episode reset、设备端观测、驱动策略与学习器更新。

libuipc 的 UniLab 训练配置分别在官方 SDK 和重编译的直接设备 SDK 下，以八个环境、64 个环境步完成一次 PPO 学习迭代。两者均通过双环境 Manager 选行重置隔离与设备视图地址稳定测试；直接设备配置额外验证关节力及节点力 D2D 传输，控制步中无 D2H 数据传输。
