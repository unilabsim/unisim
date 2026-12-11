# ADR：backend-neutral 的批量渲染契约

[English](../en/adr-batch-render.md) | [中文](adr-batch-render.md)

## 状态

已接纳为 2.x 的 batch-render 契约（#614 工作包 A）。以下决策正是 #614 留待维护者确认的事项；合并本 ADR 即表示确认它们。

## 背景

机器人学习需要从批量仿真中获得相机观测，但 UniSim 此前没有对相机所见内容的公开描述。`RayCollisionDescription` 只覆盖碰撞几何，因此无法说明哪些 geom 可见、哪些 mesh 是纯视觉的，以及它们是什么颜色。playback model 可以在冷路径提供 canonical 视觉资产，但它不反映 reset 时的模型随机化，基于它构建的渲染器会在物理已经改变之后继续静默显示原始几何。SpatialRT 渲染的是一个 canonical 光场背景加一份共享的动态 mesh 拓扑，因此同样无法表达逐环境场景。

ray-query 插件契约已经确立了这项工作所需的生命周期：固定的 batch 形状、冷路径的 materialize 与 rebuild、具名的 pose layout、持久输出、调用方持有的 stream，以及 fail-closed 的能力协商。

## 决策

### 单一 canonical 场景，划分为静态与动态几何

`RenderSceneDescription` 是对视觉场景的 detached SoA 描述，独立于 collision descriptor。一个场景描述所有环境。由 body `-1` 持有的 geom 是静态的，被烘焙进渲染器背景的环境局部坐标系；其余每个 geom 都属于一个动态 body，渲染器把它归入 dynamic registry，并用公开的 body 位姿对其摆位姿。`env_origins` 把每个环境的坐标系放置在世界坐标系中。

MuJoCo family 后端在冷路径从 playback model 投影场景，并在一个场景无法描述所有环境时 fail closed，因此逐环境 fixed variant 与生成地形会被拒绝。视觉 domain randomization 不受支持，并在它会影响像素之处予以强制执行：`geom_size` 是唯一会改变渲染几何的 reset term，因此后端固定同时被渲染并被仿真的 geom 的原始尺寸，而纯碰撞 geom 仍可随机化。

mesh asset 就是共享的 `MeshDescription`；本契约不引入第二种 mesh 类型。

### 共享核心与中立命名，直接切换、不留别名

batch-render 契约建立在 ray-query 契约之上，而不是复制它。两条契约共同消费的 descriptor——几何类型、mesh asset、pose tensor view 与 site 坐标系——以中立名称（`GeomType`、`geom_type`、`MeshDescription`、`PoseTensorView`、`SiteFrameDescription`）位于 `unisim.perception.descriptors`；两个场景描述的表校验是同一份实现；tensor profile 规则与 Torch 设备标签文法是 `unisim.utils.tensor_profile` 中的同一份实现；插件清单记录是 `unisim.manifest` 中的同一份实现，分发是 `unisim.factory` 中的同一份实现；两个参考实现在 `unisim.perception.fake_tensor` 中共享同一个位姿来源；两个 MuJoCo family 投影通过 `unisim.backend.mujoco_projection` 读取 model。

这次重命名是不留别名的直接切换，正如移除策略在发布边界所允许的那样：别名会让一个类型拥有两个名称，并把迁移分散到每个消费者方便的时候，而不是收敛到一次发布。UniLab 在采纳本版本的发布中迁移这两个被重命名类型的消费者。

复制 MuJoCo 投影有过切实的代价：ray-collision 投影用扁平区间去切编译后的面表，无法投影含多个 mesh asset 的 model，而 render 投影读取同一张表是正确的。一份读取器消除了这一类分歧。

### 相机在冷路径绑定

#614 的草案在热路径把 `cameras` 传给 `render_tensor()`。`CameraSpec` 按名称指明挂载 body、可选的挂载 site，以及要隐藏的 body 与 geom，因此若每次调用都解析，就会把名称解析放到热路径上，并破坏 step 与 reset 阶段的不变量。所以 `bind_cameras()` 只解析一次相机集合，渲染使用已绑定的集合，同时输出形状保持固定为 `(num_envs, num_cameras, height, width, 4)`。

MuJoCo 相机是一个 OpenGL 坐标系，沿 `-Z` 观察、`+Y` 向上。契约只保留 `opengl` 这一种约定，使相机语义只有一个 canonical 定义。

### 持久输出、调用方持有的位姿与 stream

tensor profile 沿用 ray tensor 生命周期。`update_pose_tensor()` alias 一个调用方持有的位姿 view 且从不拷贝；`render_tensor()` 在调用方的当前 stream 上启动，不进行 host readback，也不做隐式同步；其结果是指向渲染器持有 buffer 的 `float16` view，下一次行数相同的渲染会复用它。需要保留结果的消费者自行拷贝。device-only 渲染器无需实现 NumPy 位姿写入或 host readback，这些 host 能力独立于 tensor profile。`supports_variants` 与 `supports_dynamic_geometry` 为预留且必须保持 `False`：拓扑变化经由 `rebuild()` 进行，且本阶段没有逐环境场景轴。

### 已声明的插件身份不等于已发布的插件

`BATCH_RENDERER_SPECS` 以状态 `planned` 声明 `uniraster`。基础包记录并分发插件边界，但在插件包发布并验证之前，它不声称该渲染器已经存在。该状态在接纳此插件的 UniSim 变更中变为 `available`。

## 影响

消费者无需引擎 model 即可基于公开 descriptor 绑定批量渲染器，插件作者则获得一项以解析真值比较深度与表面身份的一致性检查。单一 canonical 场景使首个阶段保持诚实：任何逐环境的内容都会 fail closed，而不是渲染原始几何。

这份契约刻意保持狭窄。带纹理的基于物理的材质、超出 alpha 通道的透明度、形变、逐环境 variant 以及运行时几何传输仍不在范围内。参考渲染器运行在 CPU 上，其 RGB 着色仅作示意，因此性能、CUDA Graph capture 与视觉保真度是 UniRaster 插件的验收项，而不是本契约的验收项。UniLab 拥有 read-plan 与 observation 消费者。

## 相关决策

- [Ray tensor 生命周期 ADR](adr-ray-tensor-lifecycle.md) 定义了本契约所遵循的位姿所有权、调用方 stream 与持久 tensor 输出。
- [感知就绪的 ray 几何 ADR](adr-ray-perception-queries.md) 定义了本契约复用的 mesh 描述与标签约定。
- [Batch-render 插件契约](batch-render.md) 记录了公开接口。
