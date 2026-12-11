# Batch-Render 插件契约

[English](../en/batch-render.md) | [中文](batch-render.md)

UniSim 定义了 backend-neutral 的批量相机渲染契约，使渲染器实现可以在不暴露引擎私有类型的前提下，基于公开的场景与位姿数据产出多环境、多相机的 RGB-D 图像。一个渲染器持有固定的输出形状，并为所有环境渲染同一个 canonical 视觉场景。本阶段交付契约、MuJoCo family 的场景投影以及一个 NumPy 参考渲染器；尚未发布或验证任何 GPU 渲染器插件，并且仅支持不含逐环境 variant 与视觉 domain randomization 的单一 canonical 场景。

## 公开接口

以下名称均可从 `unisim` 包根安全地惰性导出，MuJoCo family 后端通过 `SimBackend` 提供投影：

- `BatchRenderer` —— 抽象的插件生命周期：`materialize(scene)` → pose 更新 → `bind_cameras(cameras)` → `render()` / `render_tensor()` → `rebuild(scene)` → `close()`。
- `RenderSceneDescription` —— 冷路径消费的 detached 视觉场景。
- `GeomType` / `geom_type(...)` —— 几何类型（`plane`、`sphere`、`box`、`cylinder`、`capsule`、`ellipsoid`、`mesh`），以及从类型名或 MuJoCo geom code 出发、fail-closed 的映射，与 ray-query 契约共享。
- `MeshDescription` / `PoseTensorView` / `SiteFrameDescription` —— mesh asset、调用方持有的 Torch 位姿 view 与 site 坐标系，与 ray-query 契约共享。
- `CameraSpec` / `CameraAxes` / `camera_axes_vectors(...)` —— 单个针孔相机、其坐标轴约定，以及每种约定的单位坐标轴。
- `RendererCapabilities` —— 细粒度的 capability 声明。
- `RenderOutputSpec` / `RenderResult` / `RenderTensorResult` —— 固定的输出格式，以及 host 与 Torch 结果容器。
- `require_render_scene_support(...)` / `require_camera_support(...)` —— fail-closed 的协商辅助函数。
- `BATCH_RENDERER_SPECS` / `batch_renderer_spec(...)` —— 已声明的插件清单，是由 `PluginSpec` 记录组成的 tuple。
- `create_batch_renderer(...)` —— 惰性工厂分发。
- `FakeBatchRenderer` —— NumPy 解析参考渲染器。
- `assert_batch_renderer_conformance(...)` —— 供插件作者复用的一致性检查。
- `SimBackend.get_render_scene_description(...)` / `SimBackend.get_render_cameras(...)` —— 后端的冷路径投影。

## 类型边界

host profile 只使用 NumPy：场景、相机、位姿、环境原点与 `render()` 结果都是 NumPy 数组。tensor profile 通过 `update_pose_tensor()` 与 `render_tensor()` 接收并返回 Torch tensor，但不改变包导入行为。引擎原生 model 与 data、Warp 数组、CUDA 指针、stream、event、光场 capsule 以及任何其他渲染器私有类型都不得出现在签名或结果中。导入 `unisim` 不会导入任何引擎 SDK 或 Torch；契约位于 `unisim.perception.batch_render`，参考渲染器位于 `unisim.perception.fake_render`，MuJoCo family 投影位于 `unisim.backend.render_scene`。与 ray-query 契约共享的 descriptor 与表校验位于 `unisim.perception.descriptors`，tensor profile 规则与 Torch 设备标签文法位于 `unisim.utils.tensor_profile`，插件清单记录与分发位于 `unisim.manifest` 与 `unisim.factory`；它们同样不导入任何引擎 SDK 或 Torch。插件包由 `create_batch_renderer()` 惰性导入，tensor 方法惰性导入 Torch，缺失的包或入口会 fail closed。渲染器可以只实现 device-resident tensor profile；NumPy 位姿写入和 host readback 是彼此独立的可选能力。

## 场景描述

`RenderSceneDescription` 是经过校验、detached 且写保护的 SoA 结构，为每个 geom 携带一条记录：`geom_types`、`geom_sizes` `(G, 3)`、`geom_local_pos` `(G, 3)`、`geom_local_quat` `(G, 4)`（单位 `wxyz`）、`geom_body_ids` `(G,)` 与 `geom_colors` `(G, 4)`，外加动态 body 轴 `body_names`。尺寸沿用 ray-query 场景的 MuJoCo 风格基元约定。`geom_body_ids` 为 `-1` 的 geom 是静态的：其位姿已经表达在环境局部坐标系中，渲染器把它烘焙进背景。其余每个 geom 属于它所指名的动态 body，表达在该 body 的坐标系中，渲染器按 body 把这些 geom 归入 dynamic registry，并用公开的位姿来源对其摆位姿。`geom_names` 默认为 `geom_<i>`，`geom_tags` 是 opaque 且 source-qualified 的标签，`body_parent_ids` 是可选的无环动态 body ancestry，`approximations` 列出与原生渲染器不一致的冷路径转换的 opaque 标签。

`geom_colors` 是 `[0, 1]` 内已解析的 display-referred sRGB RGBA 值；小于 1 的 alpha 即透明度，渲染器必须声明该能力。plane 是其 geom 坐标系中法线为 `+z` 的无限 `z = 0` 平面，并忽略自身尺寸。mesh geom 通过 `geom_mesh_ids` 引用一个去重后的 `MeshDescription` asset；其 float32 点与扁平三角形索引位于 geom 坐标系中，零面积三角形会被拒绝。mesh asset 是两条感知契约共享的 descriptor 之一，因此消费者为 ray 路径与 render 路径绑定同一份 mesh 表示，并且两个场景描述用同一套规则校验各自的表。`geom_types` 可以由类型名、`GeomType` 成员或 MuJoCo geom code 构造，并始终以 `GeomType` 成员存储；`axes` 与 `camera_axes` 始终以 `CameraAxes` 成员存储。

## 相机

`CameraSpec` 独立于任何场景描述一个透视针孔相机：以像素计的 `width` 与 `height`、以度计的垂直视场角 `fov_y`、主点位于图像中心的方形像素，以及自左上角起按行优先在像素中心采样的像素。`offset_pos` 与 `offset_quat` 把相机坐标系放置在其挂载坐标系中。唯一的相机坐标约定是 `opengl`：沿 `-Z` 观察、`+Y` 向上、`+X` 向右，与 MuJoCo 和 Vulkan 一致。`mount_body=None` 是固定在环境局部坐标系中的相机；其他取值使相机跟随该动态 body 的世界位姿，并可选择经由 site 坐标系 `mount_site`。`far` 是以米计的裁剪距离，不得超过 `float16` 深度通道的有限范围；在 `far` 内没有表面的像素恰好报告 `far`。`hidden_body_names` 隐藏列出的 body 及其所有后代 body 所拥有的全部 geom，`hidden_geom_names` 按名称隐藏 geom；两者共同构成相机的自遮挡 filter。

## 生命周期

输出形状 `(num_envs, num_cameras, height, width, 4)` 在构造时固定，之后的每次调用都据此校验。

1. `materialize(scene)` 在冷路径绑定视觉场景。场景含有渲染器未声明的特性时 fail closed，重复 materialize 会失败，并且在 pose 更新写入之前，每个动态 body 的位姿都是单位位姿。
2. `bind_pose_layout(body_names)` 固定 tensor profile 的动态 body 身份轴。名称必须等于场景的 `body_names`，且 layout 只绑定一次。
3. `bind_cameras(cameras)` 恰好绑定 `num_cameras` 个相机，它们与渲染器分辨率一致、使用已声明的坐标轴约定，并且只指名已 materialize 场景中的 body。挂载与 filter 名称在此一次性解析；渲染从不解析名称。再次绑定会替换之前的相机集合。
4. `update_pose_tensor(pose)` 为整个 batch alias 一个调用方持有的 `PoseTensorView`。同时声明 NumPy 位姿同步的渲染器也通过 `update_pose(body_pos, body_quat, env_ids=None)` 接受世界坐标系的 `(rows, num_bodies, 3)` 与 `(rows, num_bodies, 4)` 数组。
5. `render_tensor(env_origins=None, env_ids=None)` 返回持久的设备 view。同时声明 host readback 的渲染器也通过 `render(env_ids=None, env_origins=None)` 返回 detached 的 host 结果。`env_origins` 是环境坐标系原点在世界坐标系中的 `(num_envs, 3)` 数组，`None` 表示零原点；`env_ids` 选取经校验的行子集，结果行遵循该顺序。
6. `rebuild(scene)` 在冷路径替换场景。拓扑、尺寸与 mesh asset 只能在此改变，替换会使 pose layout、已绑定的相机以及此前返回的每个 view 失效。
7. `close()` 释放渲染器，可重复调用，并使之后的每次调用都失败。

```python
renderer = create_batch_renderer("fake", num_envs=64, num_cameras=2, width=128, height=128)
renderer.materialize(scene)                  # 冷路径：校验并构建
renderer.bind_pose_layout(scene.body_names)  # 冷路径：固定动态 body 轴
renderer.bind_cameras(cameras)               # 冷路径：一次性解析挂载与 filter
renderer.update_pose(body_pos, body_quat)    # 热路径：已校验的数组
result = renderer.render()                   # 热路径：固定形状，无无界分配
renderer.close()
```

## 输出与位姿所有权

通道依次为 `[0, 1]` 内的 R、G、B，其后是沿光轴以米计量的 z 深度。host profile 返回 `RenderResult`，其 float32 `rgbd` 数组与渲染器 detached，因此后续调用不会覆盖它。tensor profile 返回 `RenderTensorResult`，其 `rgbd` 是指向渲染器持有的持久 buffer 的 `float16` view：下一次行数相同的 `render_tensor()` 会复用它，不同的行数会获得各自的 buffer，需要跨调用保留结果的消费者应把它拷贝到自己持有的存储中。因此 tensor profile 的 RGB 值带有 `float16` 精度。

`update_pose_tensor()` alias 调用方的存储而不是拷贝。该 view 必须与已绑定的 layout 完全一致，在受支持的设备上持有形状为 `(num_envs, num_bodies, 3)` 与 `(num_envs, num_bodies, 4)`、单位 `wxyz` 四元数的 float32 tensor，并且具有正的、互不重叠的 stride 且最内层 stride 为 1，因此 packed host-bridge packet 可以原样接受。渲染器不得显式物化 `.contiguous()`、创建渲染专属的位姿传输，或同步调用方的 stream。`render_tensor()` 在调用方的当前 stream 上启动，不进行 host readback，也不做隐式同步。

## 能力与 fail-closed 协商

`get_render_capabilities()` 返回不可变的 `RendererCapabilities`。未声明的 capability 会在需要它的调用处 fail closed 并抛出 `UnsupportedCapabilityError`，绝不会通过丢弃几何或静默降级来代替。

| 字段 | 声明的内容 |
| --- | --- |
| `supports_host_readback` / `supports_pose_sync` | `render()` 的 NumPy 结果路径与 `update_pose()` 的 NumPy 位姿写入 |
| `supports_dynamic_bodies` / `supports_primitives` / `supports_meshes` / `supports_plane` / `supports_transparency` | 可渲染的场景特性；含未声明特性的场景在 `materialize()` 处失败 |
| `supports_camera_filter` / `supports_rebuild` | 逐相机的自遮挡 filter 与冷路径的 `rebuild()` 替换 |
| `supports_tensor_pose_sync` / `supports_tensor_render` / `supports_device_output` | `update_pose_tensor()` 与 `render_tensor()` 的 Torch-native profile |
| `torch_devices` / `stream_event_ownership` | 精确接受的 Torch 设备与排序策略，后者只能是 `caller` |
| `supports_cuda_graph` | 两个 tensor 操作都可以被 capture 与 replay |
| `camera_axes` / `camera_chunking` / `min_depth` | OpenGL 坐标约定、相机是否按 `none`、`fixed` 或 `adaptive` chunk 渲染，以及可报告的最小 z 深度 |
| `supports_variants` / `supports_dynamic_geometry` | 预留；两者必须保持 `False`，因为本阶段没有逐环境场景轴，也没有运行时几何传输 |

## MuJoCo family 投影

`SimBackend.get_render_scene_description(visual_groups=(0, 1, 2), textures="reject")` 与 `SimBackend.get_render_cameras(camera_names, width=..., height=..., far=...)` 在冷路径投影 canonical 视觉场景。MuJoCo 后端读取其 playback model，即 body 与 ancestry 同物理模型一致的 visual twin；MJWarp 后端以同样的方式编译已校验的 playback 文件。当一个场景无法描述所有环境时，两者都 fail closed：逐环境 fixed variant 与生成地形会被拒绝。

两个后端运行的是同一个 `RenderProjection` 实现，各自只提供彼此不同的四项事实：视觉 model、物理 model、当前的物理 `geom_size` 表，以及各环境是否不同。该投影与 ray-collision 投影通过 `unisim.backend.mujoco_projection` 中同一组读取器读取 model——body 别名、geom 表、geom 名称与标签、mesh asset 以及 heightfield 三角化——因此同一个 model 的两份 descriptor 在 asset 上绝不会不一致。

当 geom 的 group 位于 `visual_groups` 中（MuJoCo 默认可见的 group 为 0 到 2）且解析后的 alpha 为正时，该 geom 被启用，因此纯碰撞 geom 绝不会在渲染中留下残影。静态 body 的 geom 被烘焙进环境局部坐标系，带关节或 mocap 的 body 的 geom 挂接到该 body，焊接在其上的 body 的 geom 并入该 body，因此动态轴只包含物理能够摆位姿的 body。每个被摆位姿的 body 都必须在物理模型中以同名存在、在物理模型中同样带关节或为 mocap，并且相对于其被摆位姿的父级保持相同的偏移；物理无法驱动的被摆位姿 body 会使投影失败，而不是产出永远不会动的几何。

| 源特性 | 本阶段的处理 |
| --- | --- |
| Sphere、box、capsule、cylinder、ellipsoid | 带编译尺寸的解析基元 |
| Plane | 无限平面；MuJoCo 自身的渲染器绘制的是有限四边形 |
| Mesh | 通过共享的 `geom_mesh` 提取编译后的 mesh，位于 geom 坐标系中，并丢弃零面积三角形 |
| Heightfield | 把顶面三角化为 mesh asset `mujoco:hfield:<name>` |
| 颜色 | geom 自身的 rgba；当 geom 保持默认灰色时取其 material 的 rgba |
| 纹理 | 拒绝；`textures="base_color"` 将其展平为解析后的颜色，并在 `approximations` 中记录 `mujoco:texture:base_color` |
| 透明度 | 以 alpha 携带，只有声明了 `supports_transparency` 的渲染器才渲染 |
| 固定相机 | 投影为 `opengl` 坐标轴与 MuJoCo 的垂直视场角；静态 body 上的相机成为环境固定相机 |
| 跟踪相机 | 拒绝，因为其视点不只是挂载的函数 |
| Geom group | 逐 geom 记录为标签 `mujoco:geom_group:<n>` |

投影是 playback model 的静态快照，因此不支持视觉 domain randomization。在各 reset term 中，只有 `geom_size` 会改变渲染几何，且仅对同时被渲染并被仿真的基元生效。场景投影之后，后端会固定这些 geom 的原始尺寸：已被 reset randomization 改过的尺寸会使投影失败，之后会改变其中某个 geom 尺寸的 `geom_size` 写入会 fail closed，而保持原始尺寸的写入照常通过，因此纯碰撞 geom 仍可随机化。这样的 geom 必须有名称，因为其在物理模型中的对应项是按名称查找的。

## 参考实现与一致性检查

`FakeBatchRenderer` 是基于 `FakeRayCaster` 构建的 NumPy 解析渲染器；两个 fake 的 body 位姿与 CPU tensor 输入校验都取自 `unisim.perception.fake_tensor`，因此它们接受同一套 tensor profile，并给出相同的诊断。它声明 host readback、pose sync、动态 body、基元、mesh、plane、相机 filter、rebuild、CPU 上完整的 tensor profile、OpenGL 坐标约定以及固定相机 chunk。它的深度对契约中的解析曲面是精确的；它的 RGB 是对 `geom_colors` 的头灯 Lambert 着色，并不与任何引擎渲染器物理一致，因此一致性检查比较的是深度与表面身份，从不比较 RGB 值。`assert_batch_renderer_conformance(renderer, depth_atol=0.02)` 用一个 canonical 场景（一块无限地面上方悬着一块由单个动态 body 持有的宽大薄板，由位于其上方两米处的相机观察）走完整个生命周期：特性协商、相机绑定、行选择、环境原点、在 `far` 处的裁剪、pose sync、相机 filter、Torch 可用时的 tensor profile、rebuild 与 close。它会修改并关闭渲染器，因此应在专用实例上运行；`depth_atol` 为背景是近似的渲染器放宽深度检查。

## 插件发现

`BATCH_RENDERER_SPECS` 以包名 `uniraster`、状态 `planned` 声明 `uniraster`：该包尚未发布，`create_batch_renderer("uniraster")` 会在任何导入之前以 `BackendError` fail closed。插件需暴露 `create_batch_renderer(num_envs=..., num_cameras=..., width=..., height=..., **kwargs) -> BatchRenderer`。工厂在导入任何内容之前先校验四个形状整数，惰性导入可用的插件，在包或入口缺失时抛出 `OptionalDependencyError`，并在插件返回的不是 `BatchRenderer` 或其形状与请求不符时抛出 `BackendError`。`"fake"` 选择包内的参考渲染器。清单记录是 `PluginSpec`，所用的分发与 `create_ray_caster()` 运行的是同一个；只有已声明的插件族不同。该状态在接纳此插件的 UniSim 变更中变为 `available`。

## 本阶段的范围

本阶段涵盖契约、MuJoCo family 投影与参考渲染器。逐环境场景与 variant、运行时几何传输、视觉 domain randomization、带纹理的基于物理的材质以及形变均不在范围内，它们会 fail closed 或保持预留。UniRaster 插件、资产减面以及 UniLab 的 read-plan 与 observation 消费是由 #614 跟踪的独立工作包。
