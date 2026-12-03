# MJWarp 逐 body 接触 wrench

[English](../en/mjwarp-contact-wrench.md) | [中文](mjwarp-contact-wrench.md)

`MjwarpBackend.get_contact_wrench_views()` 对全部原生接触做一次设备端聚合，无需声明 contact sensor，也无需任务侧再执行 `index_add_` 归约。结果取最后一次已完成的 MuJoCo-Warp 求解中的力与力矩。

## 绑定与返回视图

首次调用传入整数 `geom_body` 表，每个 model geom 对应一项。`b >= 0` 表示把该 geom 归属到 body `b`，`-1` 表示排除该 geom。如果奖励或观测定义在父 link 上，应把固定子 body 的 geom 归入该父 link。后端在冷路径复制此表。后续调用可省略该表；再次传表只接受原对象，不同赋值会直接报错，不会静默改变已发布视图的语义。

```python
# 任务持有编译后的 CPU MuJoCo model，并自行确定固定子 body 的归属。
geom_body = task_geom_to_link.astype(np.int32)  # 形状：(model.ngeom,)
views = backend.get_contact_wrench_views(geom_body)  # 冷路径绑定；须在 capture 前完成

# 每个 outer step 后，同一存储描述最后一个原生子步。
result = backend.step_tensor(ctrl)
result["completion"].wait_before_read()  # 主机读取前必须等待
views = backend.get_contact_wrench_views()
```

返回的 `ContactWrenchViews` 包含地址稳定、逻辑只读的 Torch tensor：

| 字段 | 形状 | 类型 | 含义 |
| --- | --- | --- | --- |
| `wrench_w` | `(num_envs, nbody, 6)` | float32 | 世界系力位于 `0:3` 列，其后为世界系力矩；力矩参考每个归属 body 的 **link 原点**（`xpos`），不是质心 |
| `count` | `(num_envs, nbody)` | int32 | 归属到该 body 的原生接触数；两个 geom 都归属同一 body 的接触只计一次 |
| `position_w` | `(num_envs, nbody, 3)` | float32 | 原生世界系接触中点的算术平均；`count == 0` 时为零 |

每个原生接触对 geom1 取负力/负力矩，对 geom2 取正力/正力矩。力矩同时包含转换到世界系的原生接触坐标系力矩（包括 condim 4–6 的扭转/滚转项）以及 `cross(contact.pos - xpos[body], force)`。`position_w` 是不加权平均，不是按力加权的作用中心。

body 轴采用编译后 MuJoCo body ID 顺序。被排除的 geom 不贡献力、力矩、接触数或位置；两个 geom 均未归属的接触会被忽略。

## step、graph 与 reset 生命周期

首次绑定分配固定容量的接触力与输出存储，并把后端自有的提取 graph 与既有 step/reset/末态 graph 族一起捕获。必须在进入外部 Torch CUDA capture 前完成绑定。每个 outer tensor step 在最后一个原生子步后启动一次提取 graph；外部 capture 或 backend graph 禁用时，同一组 `contact_force`、清零、归约和归一化 kernel 以 eager 方式启动。每个 step 不进行接触结果主机回读，也不重新上传映射表。

选中行 reset 与全宽 mask reset 会立即清零 reset 行的三个字段，并保留其他行的已完成值。reset 行第一次读取仍为零，不会从过期的原生接触记录重新发布；下一次 physics step（或显式完整 sensor refresh）会重新求解并发布这些行。`full_refresh=True` 的 mask reset 也遵循此规则。

只接受后端所在的确切 CUDA 设备。与其他设备驻留视图一样，调用方可长期持有该 dataclass 及其 tensor 地址；这些值不是历史序列，也不是脱离后端的快照。
