# ADR：UniSim × UniRaster × UniRay 感知架构 Co-Design

[English](../en/adr-perception-codesign.md) | [中文](adr-perception-codesign.md)

## 状态

已接受，适用于 2.x 感知契约（#632）。修订了 [#472](adr-ray-perception-queries.md) 的 ray 几何决策与 batch render 契约的插件边界；收窄了 #474 的 terrain 后续工作与 #614 的消费者工作。两个插件仓库的影响评估均链接回本页。

## 背景

UniSim 拥有两个插件契约 `RayCaster` 与 `BatchRenderer`，以及它们消费的描述符。UniRay 与 UniRaster 各自实现了半套生产者侧，三个仓库之间已经出现漂移：

- ray caster 与 renderer 各以自己的方式获取 body pose。UniRaster 直接读取引擎张量，UniRay 按后端绑定 pose layout，而 host-bridge 后端只能通过同时携带 state 与 sensor 的 packet 暴露 pose。
- 后端只能通过抛出 `NotImplementedError` 来表明自己不提供某个感知投影。消费者在构造任何东西之前无法询问后端提供了什么。
- UniRay 为每个场景 builder 保留了一份副本。它的 Motrix builder 读取编译后的 `motrixsim.SceneModel`，而 UniSim 投影重新解析源 MJCF，于是同一个场景会产生两个不同的碰撞世界。
- world、table 等静态 body 不在 pose plane 中，因为只有被追踪的 body 才能发布。
- UniRaster 文档中的 MuJoCo 路径通过 demo bridge 读取 `mjModel` 与 `mjData`，而不是公共投影；其清单状态仍是 `planned`。
- 参考渲染器与 UniRaster 中的固定相机都忽略 `env_origins`。
- UniSim 与其插件之间的契约没有任何版本标识。

对 Motrix 运行时的探测确定了几何问题：MuJoCo plane 保留源尺寸但按无限平面参与碰撞，heightfield 的高程被重新归一化且行序被翻转，heightfield 的射线检测只认其双面顶面而没有 `mj_ray` 相交的裙墙与底座，fragment 与生成的 terrain 只存在于编译后的模型中。重新解析源文件描述的是另一个世界。

## 决策

**转换只有一个归属。** UniSim 把引擎状态转换为公共描述符。插件保持引擎无关：冷路径消费一个 detached 的场景，热路径消费一个调用方拥有的 pose view，绝不接触原生模型。

**最小公共接口。** 提供感知能力的后端在 `SimBackend` 上实现四个冷路径投影与一个绑定：`get_ray_collision_description()`、`get_render_scene_description()`、`get_render_cameras()`、有 site 时的 `get_ray_site_frames()`，以及 `bind_body_pose()`。提供者角色是 `unisim.perception.providers` 中的 typing protocol（`BodyPoseProvider`、`RenderSceneProvider`、`RayCollisionProvider`、`TrackedBodyStateProvider`），而不是第二套方法：后端只保留一个实现面，消费者可以按自己需要的角色来标注类型。

**render 与 ray 共用一条数据平面。** `bind_body_pose()` 一次性绑定一个 `BodyPoseSource`，此后每次 `pose_view()` 都返回一个稳定的 float32 `PoseTensorView`，包含 `(num_envs, num_bodies, 3)` 位置与单位 `wxyz` 四元数，并对最近完成的 step 或 reset 具有权威性。选择、顺序与缺失 body 在绑定时解析。body 轴把物理无法移动的 body 作为常量行包含进来：world 为单位位姿，静态 body 保持其建模位姿，因此一个 pose plane 可以承载场景中的全部 body。`PoseTensorView.select()` 返回一段零拷贝的连续区间并拒绝 gather。每个 source 都通过 `PoseTransfer` 声明自己的发布方式，并在 `transfer_stats` 中计数：

| 传输方式 | 执行方式 | 一次读取 | 声明的计数器 |
| --- | --- | --- | --- |
| `ALIASED` | `DEVICE_RESIDENT`（MJWarp）或纯 host 后端 | 别名后端拥有的存储；不传输 | `h2d_*`、`d2h_*`、`synchronization_count` 保持为零 |
| `PACKED_PACKET` | `HOST_BRIDGE`（MuJoCo、Motrix） | 对 pose block 做一次公共 packed 读取；source 共享调用方的 packet 时不传输 | plan 的 `h2d_count`、`h2d_bytes`、`d2h_count`、`synchronization_count` |

一次读取绝不隐藏 host 传输、逐 body 传输或同步。无法给出所请求 body 位姿的后端会带着修复方法 fail closed，而不是发布过期位姿。

**几何、身份与运行时位姿只有一个权威。** 运行物理的后端负责投影场景。Motrix 现在通过 `unisim.backend.motrix.ray_scene` 读取其编译后的 `SceneModel`，该模块把它呈现给 MuJoCo 与 MJWarp 使用的同一套 MuJoCo family 投影，因此三个引擎共用一份 ray 与 render 实现。UniRay 的原生 builder 委托给这些投影，其私有副本被移除（#632 在 UniRay 仓库中跟进）。不支持的几何在投影中 fail closed，并在任何调用之前被声明：Motrix 投影 plane、primitive 与 heightfield，拒绝 mesh、SDF geom 以及逐行 variant 几何。

**先协商，再构造。** `SimBackend.get_perception_capabilities()` 返回 `perception.*` 声明，这些声明由后端类实现的方法与其记录的实例限制推导而来，因此声明不会偏离它所描述的接口。这些声明同时出现在 `get_capabilities()` 与无 SDK 的 inventory 中。`require_perception_support()` 会 fail closed 并列出每个缺失特性及其原因。公共矩阵：

| 特性 | fake | mujoco | mjwarp | motrix |
| --- | --- | --- | --- | --- |
| `ray_collision` | 契约场景 | exact | exact | exact，编译后的模型 |
| `ray_collision.mesh` | 场景中没有 | exact | exact | unsupported |
| `ray_collision.heightfield` | 场景中没有 | exact | exact | exact |
| `ray_scene` | 契约场景 | exact | exact | primitive；含 heightfield 时 fail closed |
| `ray_geometry_state`、`ray_site_frames` | 仅 frame | exact | exact | unsupported |
| `render_scene`、`render_cameras` | 契约场景 | exact | exact | unsupported |
| `body_pose` | host | `PACKED_PACKET` | `ALIASED` | `PACKED_PACKET` |

**冻结的参考消费者。** `PerceptionStack` 把一个 ray caster 与一个 batch renderer 经由一条 pose plane 绑定到同一个后端。它先协商、投影，把每个描述符交给构建对应插件的工厂，在共享 body 轴上绑定 pose plane（render mover 在前，使 render layout 成为零拷贝前缀，ray scene 也投影到同一轴上），并在每个物理边界之后向两者发布同一份 view。它不包含任何引擎分支，也不接触原生模型。`unisim.perception.contract_scene` 的规范场景由 `FakeBackend(perception=True)` 解析地提供，并以 MJCF 形式由每个 MuJoCo family 引擎提供；它的冻结向量覆盖 body 顺序、四元数约定、静态与动态行、选中行、reset、rebuild、device 与 close。`assert_body_pose_provider_conformance()` 与 `assert_perception_stack_conformance()` 是共享的测试核心；UniRay 与 UniRaster 用同一组函数检验各自的插件。

**注册、版本与诊断。** `uniraster` 变为 `available`。`PERCEPTION_CONTRACT_VERSION` 为插件契约标注版本；插件包通过 `UNISIM_PERCEPTION_CONTRACT_VERSION` 声明它构建时所依据的版本，工厂拒绝其他版本，未声明的包在被接受时附带 `DeprecationWarning`，直到 UniSim 3.0。`describe_plugin()` 在不导入包的情况下报告状态、已安装版本以及创建时会抛出的错误。`RayCaster.rebuild()` 连同其 `supports_rebuild` 标志加入契约，与 renderer 保持一致。

**与 #614、#474 的关系。** #614 负责 UniLab 的 read-plan 与 observation 消费者；本决策止于插件边界，不把 UniLab 纳入契约。#474 要求公共 terrain 投影；读取编译后的 Motrix 模型即可在 Motrix 上提供生成的 terrain 与源 heightfield，其余 terrain 工作仍归 #474。

## 后果

消费者为所有引擎只写一条代码路径，并在绑定任何东西之前就能得知后端提供了什么。render 与 ray 不可能在 body 的位置上产生分歧，因为它们读取的是同一份 view。host-bridge 与 device-resident 的传输保持区分并被计数，因此 collector 可以在 state、sensor 与 pose plane 之间共享同一个 packed packet。

pose plane 比被追踪 body 的命名空间更宽：未知 body 抛出 `KeyError`，其措辞与 ray、render 投影已有的场景措辞一致；后端未追踪的可动 body 会 fail closed，而不是发布零值。

Motrix 获得了一条覆盖生成 terrain 与 heightfield 的 ray 链路，且没有任何损失：此前因为缺少忠实投影而被拒绝的场景，现在从它所仿真的模型中读取。它的 mesh 仍然 fail closed，fixed variant 与逐行 mesh variant 仍在 capability 层被拒绝。

规范场景及其向量从此属于契约的一部分。描述符、pose source 或投影的改动若改变了任一冻结答案，就是契约变更，并需要提升 `PERCEPTION_CONTRACT_VERSION`。

UniSim 仍然没有 Motrix render 投影、mesh 顶点流式传输与逐环境场景；这些仍是 #632 的后续工作。

## 相关决策

- [感知就绪的 ray 几何 ADR](adr-ray-perception-queries.md) 定义了本决策保留为唯一 ray 场景权威的 collision companion。
- [Batch render 契约 ADR](adr-batch-render.md) 定义了视觉场景与相机 spec；本决策把 `uniraster` 提升为 `available`，并修正固定相机使其遵循 `env_origins`。
- [能力 ADR](adr-capabilities.md) 定义了 `perception.*` 特性复用的声明类型。
