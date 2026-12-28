# EnJade CUDA 后端

[English](../en/enjade.md) | [中文](enjade.md)

导入时可用 `enjade_affine_stiffness` 指定正的仿射刚度。MJCF 场景可用 `enjade_analytic_static_boxes` 独立设置静态盒子的碰撞表示，省略时沿用机器人配置。两种表示都保留有限尺寸。

## 安装

使用 Linux、NVIDIA GPU、CUDA 版 Torch 和针对可见 GPU 架构编译的 EnJade。适配器面向 EnJade 0.1.0（产物 ABI 5），需要批量关节读写、掩码重置和接触力核函数。请从同一份源码构建原生产物和 Python 包。请按 EnJade 构建指南安装引擎和机器人依赖。编译需要 Python 3.13、CUDA Toolkit 13+、Clang 22+、CMake 和 Ninja。`enjade` 是标识外部运行环境的空 extra，不会安装 SDK 或 Torch。

在已安装 CUDA Torch 的环境中，进入 UniSim 仓库，假设 EnJade 仓库与它同级，运行以下命令。

```bash
python -m pip install -e '.[enjade]' '../enjade[robot]'
python scripts/diagnostics/check_support.py --runtime enjade
```

## 导入 MJCF

可使用固定基座的 MJCF 关节机构或装在滑轨上的机器人。原生 MJCF 加载器读取安装位姿和关节关键帧。位置控制要求每个关节对应一个单位传动比的位置伺服器，读取 MJCF 的增益和控制范围。显式设置的 `enjade_kp` 和 `enjade_kd` 可覆盖对应增益。原生关节控制器不执行 MJCF 的输出力限制。命名站点和以世界坐标系为参考的站点 `framepos` 传感器均可读出位置。同名站点和位置传感器必须引用同一个站点。

MJCF 路径支持一个三角形壳体。机器人以外的静态平面和盒体保留世界位姿，盒体保留有限尺寸。未声明地面时不会自动添加地面。可通过 `enjade_planes` 补充原生平面。对 MJCF 和 URDF，可使用布尔参数 `enjade_analytic` 和 `enjade_self_collision` 选择解析几何碰撞和机器人自碰撞。省略参数时采用原生加载器默认值。关闭机器人自碰撞不会禁用与地面或软体的接触。

## 运行批量仿真

适配器支持无渲染运行。`auto` 和 `none` 回放模式均返回不渲染的执行计划，调用方可以直接评估策略。目前不支持交互渲染和视频录制。

示例包含测试机械臂、地面和一块自由布料。省略两个映射即可只仿真机器人。启动 Python 前可用 `CUDA_VISIBLE_DEVICES` 选择显卡。EnJade 使用逻辑设备 `cuda:0`。

```python
import enjade
import torch
from unisim import create_backend
from unisim.scene import SceneCfg

backend = create_backend(
    "enjade",
    SceneCfg(model_file="tests/contract/fixtures/enjade_arm.urdf"),
    num_envs=2,
    sim_dt=1 / 120,
    enjade_sweeps=5,
    enjade_solver_inner=10,
    enjade_cloth={"sheet": enjade.ClothCfg(position=(0.3, 0, 0.15))},
    enjade_planes={"floor": enjade.PlaneCfg()},
)
try:
    state = backend.get_state_views()
    sheet = backend.get_deformable_views("sheet")
    ctrl = torch.tensor([[-0.3], [0.3]], dtype=torch.float32, device="cuda:0")
    backend.step_tensor(ctrl, nsteps=4)
    print(state["qpos"], sheet["positions"].shape)
    backend.reset_default(mask=torch.tensor([True, False], device="cuda:0"))
finally:
    backend.close()
```

## EnJade 原生输入

```python
import enjade
from unisim import create_backend

scene = enjade.SceneCfg(robot=enjade.URDFCfg(
    path="tests/contract/fixtures/enjade_slider.urdf",
    fixed_base=False, self_collision=False, position=(0, 0, 0.6),
))
cfg = enjade.SimulationCfg(dt=1 / 240, sweeps=5)
backend = create_backend("enjade", scene, num_envs=16, enjade_simulation_cfg=cfg)
backend.close()

model = scene.to_model()  # or enjade.Model.load("g1.npz")
backend = create_backend("enjade", model, num_envs=16, enjade_simulation_cfg=cfg,
                         enjade_kp=20, enjade_kd=1)
backend.close()
```

公共工厂的 `scene` 类型提示只声明 UniSim 的 `SceneCfg`。直接传原生对象时，静态检查器可能报类型错误。需要原生类型提示时可调用 `unisim.EnJadeBackend(model, num_envs=16, enjade_simulation_cfg=cfg)`。

在原来传 UniSim `SceneCfg` 的位置直接传原生场景或模型。基座位姿、布料和地面由原生输入定义。重复传这些参数或传入冲突的 `enjade_fixed_base` 会报错。显式传入的 `sim_dt`、`enjade_sweeps` 和 `enjade_solver_inner` 优先，调用方的原生配置保持不变。未传仿真配置时，默认步长为 0.01 秒。

编译模型保留碰撞排除关系和各关节的位置控制增益，包括零增益。可显式覆盖增益。模型没有源文件路径。当前支持以米为单位、由旋转或移动关节连接的单棵具名关节树，使用 6D 刚体，不含 MPM 粒子。缺少 link 变换时会发出警告，对应刚体使用质心坐标系。解析碰撞支持步进，暂不支持接触力和力矩查询。

要保留文件路径，可用 `SceneCfg(model_file="robot.npz")` 传入由 `enjade.Model.save` 保存的原生模型。模型提供初始姿态、平面和各关节增益。直接传入内存中的模型时没有源文件路径。

## 独立环境错误与原生指令

默认步进失败会抛出 `BackendError`。启用 `enjade_recover_world_errors=True` 后，数值错误（非有限状态 2、局部 PCG 16、DAT 32 或其组合）会在发布状态前仅重置出错环境。支持单环境，多环境要求独立时钟。容量不足、未知错误码、多环境共享时钟错误和重置失败仍会中断执行。

发生恢复时，`step_tensor` 和 `step_joint_commands` 返回长度为 `num_envs` 的 CUDA int32 向量 `simulation_error` 与 `failed_frame`。零表示未受影响。调用方应终止错误码非零的回合，丢弃当步奖励并重置任务历史。正常步进返回 `None`。

使用 `enjade_joint_io=False` 的固定基座编译模型也支持仿射刚体。可选的 `enjade_model_variant(index, model)` 在捕获前修改各环境的独立模型副本，须保持状态布局。`enjade_cache_capacity` 设置搜索缓存容量。位置模式下，`step_joint_commands` 接收形状为 [环境数, 关节数, 5] 的连续 CUDA float32 指令，依次为位置、速度、前馈、kp、kd。可用主机布尔序列 `active` 暂停未选中的环境。`get_native_state()` 在 CUDA 上生成 position_data、body_pose 和 joint_state 的快照。

在位置模式和 `enjade_joint_io=False` 下，通过 `enjade_controller` 传入 EnJade 设备端控制器，并指定正整数 `enjade_record_frames`。控制器负责生成指令。使用 `step_trajectory(nsteps, active=...)` 推进，使用 `get_trajectory_records()` 借用原生记录。各环境只有截至最后完成帧的记录有效，重置或关闭前请先复制。错误处理与张量步进一致。绑定控制器时，`get_tensor_capabilities().stepping` 为 `False`，`step_tensor` 拒绝外部控制。

## 控制与状态

- 每个可动 URDF 关节对应一个控制量，按 `get_actuator_joint_names()` 排列。输入为连续、数值有限的 float32 CUDA 张量，形状为 `[num_envs, num_actuators]`。一次调用的所有子步使用同一条指令。
- `enjade_control_mode="position"` 使用弧度或米，标量增益默认为 `enjade_kp=20`、`enjade_kd=1`。选择 `"effort"` 可关闭 PD，直接输入力矩或力。严格检查驱动器能力时需指定对应的 `actuator_mapping` 条件。
- `qpos`、`qvel` 和 `ctrl` 是实时更新的只读视图。速度由 EnJade 用提交的关节位置差除以时间步长计算。布料的 `positions` 和 `velocities` 形状为 `[num_envs, vertices, 3]`。需要快照时请克隆张量。
- 默认采用混合布局。EnJade 在求解内核中直接读取动作、写入连续的关节状态缓冲区，Torch 通过 DLPack 共享这些缓冲区。适配器仍会复制外部控制输入并聚合布料视图。调用返回前会同步，跨 Torch 流的顺序由调用方管理。更新 SDK 后请重新编译 EnJade 原生内核。旧版本可显式设置 `enjade_joint_io=False` 使用原来的逐环境传输路径。
- 默认固定基座。设置 `enjade_fixed_base=False` 开启浮动基座。可用 `enjade_base_position` 和 `enjade_base_quaternion` 指定初始位置和 wxyz 单位四元数。浮动时，关节位置前增加根 link 的世界位置和 wxyz，关节速度前增加世界线速度和根坐标系角速度。浮动状态和 link 视图在 GPU 上重排，只有固定基座的关节状态可直接共享原生缓冲区。

## 选择性重置与观测

以下示例复用上面的导入。索引模式 `set_state_tensor` 接收唯一的 CUDA int64 环境编号及对应行。掩码模式使用全批次数据。两者均要求连续、有限的 CUDA float32 状态。选中环境的布料、控制和接触历史一并重置。未指定的随机化参数保留当前值，`reset_default([0])` 则恢复构造时的默认值。

```python
from unisim.dr.types import TensorResetRandomizationPayload

backend = create_backend(
    "enjade",
    SceneCfg(model_file="tests/contract/fixtures/enjade_slider.urdf"),
    num_envs=2,
    sim_dt=1 / 240,
    enjade_fixed_base=False,
    enjade_base_position=(0, 0, 0.08),
    enjade_planes={"floor": enjade.PlaneCfg()},
)
try:
    state = backend.get_state_views()
    links = backend.get_tracked_body_views(("base", "tip"))
    contacts = backend.get_contact_wrench_views()
    mask = torch.tensor([True, False], device="cuda")
    payload = TensorResetRandomizationPayload(
        gravity=torch.tensor([[0.0, 0.0, -8.0], [0.0, 0.0, -9.81]], device="cuda")
    )
    backend.set_state_tensor_mask(mask, state["qpos"].clone(), state["qvel"].clone(), payload)
    backend.step_tensor(torch.zeros_like(state["ctrl"]), 40)
    print(links.pos_w, contacts.wrench_w, contacts.count)
finally:
    backend.close()
```

重置时可指定重力、绝对刚体质量及位置模式下的 kp、kd 和增益列掩码。跟踪视图按 link 原点返回世界位姿和速度。固定连接的 link 可共享刚体 ID。接触按合并后的刚体统计，返回世界系合力、相对目标 link 原点的力矩、接触数和平均接触中点。首次查询可为每个刚体指定目标 ID，-1 表示忽略。

读取刚体状态直接使用 EnJade 已提交的最大坐标。适配器只做质心与 link 原点之间的坐标转换和张量布局转换。以关节状态重置时，EnJade 复用轨迹驱动的关节变换生成刚体状态。接触力查询在 GPU 上用 CuTe DSL 聚合原生接触数据。升级后请重新编译 EnJade。

构造后端、首次绑定视图、步进和重置可以在 Torch 的普通模式与 `torch.inference_mode()` 之间切换。首次调用 `get_contact_wrench_views(geom_body)` 会保存一份独立的映射。后续调用可省略参数或传入内容相同的整数数组。传入不同内容会报错，包括修改后再次传入原数组。修改调用方数组不会改变已经绑定的映射。

## 具名传感器与批量重置

启用关节缓冲区时，可向 `create_backend` 传入 `enjade_sensors`。每个名称对应 `kind`、刚体连杆 `link` 或变形体 `object` 及该类型的选项。`track_` 前缀保留给内置连杆视图。

| 类型 | 输出与选项 |
| --- | --- |
| `position`、`quaternion` | 世界位置或 wxyz 姿态。位置可指定以米为单位的连杆局部偏移 `offset`。 |
| `gyro`、`upvector` | 局部角速度（rad/s），可用 `cutoff` 对各分量限幅，或局部 +Z 轴的世界方向。 |
| `velocimeter` | 连杆局部偏移 `offset` 处的局部速度（m/s），包含绕连杆原点旋转产生的速度。 |
| `plane_contact` | 纯解析刚体上球体的原生平面接触标记。指定刚体内从零开始的 `primitive` 索引，可选 `plane` 索引，默认为 0。 |
| `deformable` | 按顺序返回世界系下的顶点平均位置、平均速度、各轴最小值和最大值，共四组 xyz，单位为米和米每秒。用布料名选择布料，无具名壳体的四面体模型用模型名称选择整个变形体。 |
| `vertex_position` | 读取同一 `object` 内从零开始的 `vertex` 对应的实时 xyz 视图。 |

例如，`enjade_sensors={"imu": {"kind": "gyro", "link": "base"}}` 绑定一个陀螺仪。调用 `backend.get_sensor_view("imu")` 获取实时 CUDA 张量，调用 `bind_sensor_data` 显式读取主机快照。平面接触标记不提供接触力。

通过 `bind_packed_reset(device="cuda:0")` 可为选中环境批量写入状态和模型参数。可用字段见 `get_tensor_capabilities().packed_reset_fields`。关节自由度索引相对于关节区段。完整状态索引包含浮动基座的七个位置列和六个速度列。

## 限制

每个环境支持一棵含可动关节的关节树。接触查询适用于未压缩网格与平面。旧路径 `enjade_joint_io=False` 仅支持固定基座步进和默认重置。加载器拒绝 mimic 和 transmission，不强制关节限位和力矩限幅。暂不支持 MJCF、任意布料状态写入、步间域随机化和外部 Torch 图捕获。
