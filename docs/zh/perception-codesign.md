# 感知 Co-Design：render 与 ray 共用一条 pose plane

[English](../en/perception-codesign.md) | [中文](perception-codesign.md)

UniSim 负责把物理引擎状态转换为两个感知插件契约，即 ray caster 与 batch renderer。UniRay 与 UniRaster 消费这些契约，并保持引擎无关。本页是这一边界的用户指南；决策及其理由见[感知 co-design ADR](adr-perception-codesign.md)。

## 先询问后端提供了什么

每个后端都以 `perception.*` capability 特性的形式报告自己提供的感知投影。声明由后端类实现的方法与所构造实例的限制推导而来，因此不会偏离其背后的代码。

```python
import unisim

backend = unisim.create_backend("mjwarp", scene, num_envs=64, body_state_required=True)
report = backend.get_perception_capabilities()
report.get("perception.body_pose").support        # SupportLevel.EXACT
report.get("perception.body_pose.transfer").reason  # pose plane 的发布方式

unisim.require_perception_support(
    report, "body_pose", "ray_collision", "render_scene"
)  # 抛出 UnsupportedCapabilityError，并列出每个缺失特性
```

同样的特性也出现在 `backend.get_capabilities()` 与无 SDK 的 inventory `unisim.get_adapter_capabilities(name)` 中，因此启动器可以在构造任何东西之前拒绝一个后端。

## 一次性绑定 body-pose plane

`bind_body_pose()` 返回一个 `BodyPoseSource`：对消费者指定的公共 body 的一次持久、仅含位姿的读取。每次 `pose_view()` 都返回同一组稳定的 float32 张量，即 `(num_envs, num_bodies, 3)` 位置与单位 `wxyz` `(num_envs, num_bodies, 4)` 四元数，并对最近完成的 step 或 reset 具有权威性。

```python
source = backend.bind_body_pose(("base", "world", "table"), device="cuda")
view = source.pose_view()
view.body_names                 # ('base', 'world', 'table')
view.select(("base",))          # 零拷贝前缀；其他任何区间都会 fail closed
source.transfer                 # MJWarp 上为 PoseTransfer.ALIASED，MuJoCo 与 Motrix 上为 PACKED_PACKET
source.transfer_stats           # 发布、h2d/d2h 与同步计数器
```

body 轴把物理无法移动的 body 作为常量行保存：world 为单位位姿，静态 body 保持其建模位姿。未知 body 在绑定时抛出 `KeyError`；物理会驱动但后端未追踪的 body 会带着修复方法 fail closed，而不是发布零值。

两种传输方式保持区分并被计数。`DEVICE_RESIDENT` 后端别名自己的张量，读取不传输任何数据。`HOST_BRIDGE` 后端把 pose block 发布在一个 packed packet 之内；拥有 packet 的 source 每次 `pose_view()` 执行一次公共 packed 读取，而绑定在 collector packet 之上的 source（`bind_body_pose(..., packet=plan)`）从不自行传输。

## 用参考消费者绑定插件

`PerceptionStack` 是冻结的参考消费者：一个后端、一条 pose plane，以及读取它的插件。它先协商 capability、投影描述符，把每个描述符交给构建对应插件的工厂，在共享 body 轴上绑定 pose plane，并在每个物理边界之后向两者发布同一份 view。

```python
from unisim.perception import PerceptionStack

stack = PerceptionStack(
    backend,
    ray_caster=lambda collision: unisim.create_ray_caster(
        "uniray", num_envs=64, num_rays=32, collision=collision
    ),
    renderer=lambda scene: unisim.create_batch_renderer(
        "uniraster", num_envs=64, num_cameras=1, width=128, height=128
    ),
    device="cuda",
)
(camera,) = backend.get_render_cameras(("top",), width=128, height=128)
stack.renderer.bind_cameras((camera,))
for ctrl in policy:
    backend.step_tensor(ctrl)
    stack.publish()  # 一次读取同时供给 caster 与 renderer
    hits = stack.ray_caster.trace_tensor(origins, directions, 10.0)
    image = stack.renderer.render_tensor()
stack.close()
```

render mover 在轴的最前，因此 renderer 的 layout 是 view 的零拷贝前缀，ray scene 也投影到同一轴上。stack 拥有它构建的插件与它绑定的 pose source；后端仍归调用方所有。代码中没有任何引擎分支：同样几行代码驱动 MuJoCo、MJWarp、Motrix 与参考后端。

## 对照契约检验生产者或插件

`unisim.perception.contract_scene` 的规范场景小巧、不对称且可解析：一个无限地面、一个旋转了四分之一圈的静态 body，以及一个带偏轴碰撞立方体、可滑动并可偏航的动态 body。`FakeBackend(perception=True)` 无需引擎即可提供它，`CONTRACT_SCENE_XML` 把它提供给每个 MuJoCo family 引擎；一项测试逐字段固定了两套投影。

```python
from unisim.conformance import assert_body_pose_provider_conformance, assert_perception_stack_conformance

assert_body_pose_provider_conformance(backend)
assert_perception_stack_conformance(
    backend,
    set_qpos,
    reset,
    ray_caster=lambda collision: unisim.create_ray_caster("uniray", num_envs=4, num_rays=9, collision=collision),
)
```

冻结向量覆盖 body 顺序、四元数约定、静态与动态行、选中行、reset、rebuild、device 声明与 close。UniRay 与 UniRaster 在各自的测试套件中运行同一组函数，这正是插件与 UniSim 一致的依据。

## 插件注册与版本

`uniray` 与 `uniraster` 均声明为 `available`，由 `create_ray_caster()` 与 `create_batch_renderer()` 惰性分发。插件包通过 `UNISIM_PERCEPTION_CONTRACT_VERSION` 声明它构建时所依据的感知契约版本；工厂拒绝其他版本，对未声明的包则在接受时附带 `DeprecationWarning`。`unisim.describe_plugin(spec, kind=...)` 在不导入包的情况下报告状态、已安装版本以及创建时会抛出的错误。

## 公共支持矩阵

| 特性 | fake | mujoco | mjwarp | motrix |
| --- | --- | --- | --- | --- |
| `ray_collision` | 契约场景 | exact | exact | exact，编译后的模型 |
| `ray_collision.mesh` | 场景中没有 | exact | exact | unsupported |
| `ray_collision.heightfield` | 场景中没有 | exact | exact | exact |
| `ray_scene` | 契约场景 | exact | exact | primitive；含 heightfield 时 fail closed |
| `ray_geometry_state`、`ray_site_frames` | 仅 frame | exact | exact | unsupported |
| `render_scene`、`render_cameras` | 契约场景 | exact | exact | unsupported |
| `body_pose` | host | `PACKED_PACKET` | `ALIASED` | `PACKED_PACKET` |

已构造的后端会在类级别一行的基础上收窄：针对实例请查询 `get_perception_capabilities()`，例如 Motrix 上含 mesh 的场景，或构造时未要求 body-state 追踪的后端。

每个引擎投影的都是其自身射线检测所读取的 heightfield：MuJoCo 与 MJWarp 上是 `mj_ray` 相交的闭合实体，Motrix 上则是双面顶面，既没有裙墙也没有底座。

## 不在范围内

UniSim 没有 Motrix render 投影、mesh 顶点流式传输与逐环境场景。UniLab 的 read-plan 与 observation 消费者归 #614，其余 terrain 工作归 #474。

## 相关页面

- [感知 co-design ADR](adr-perception-codesign.md) 记录了各项决策、它们回答的七个问题及其后果。
- [Ray-query 插件契约](ray-query.md)与 [batch-render 插件契约](batch-render.md)记录了两个插件契约。
- [能力 ADR](adr-capabilities.md) 定义了 `perception.*` 特性复用的声明类型。
