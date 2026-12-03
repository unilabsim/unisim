# MJWarp 显存与向量宽度

[English](../en/mjwarp-memory.md)

## 哪些内容随 `nworld` 增长

MJWarp 在构造期间分配持久的 `Model` 与 `Data` 数组。状态、接触存储、约束行、稀疏 Jacobian 非零项以及扩展后的逐 world 模型字段都随 world 数增长。在 MuJoCo-Warp 4.0 中，`nconmax` 是逐 world 的分配倍率：接触记录位于一个全局异构数组，其容量为 `naconmax = nworld * nconmax`，因此只要整批总量未超限，单个 world 可以使用超过 `nconmax` 的记录。`njmax` 则预留逐 world 的约束行硬上限。两者都不是当前占用量。Fixed variants 还会把 variant 字段扩展为每个 world 一行，但不会为每个 task 保留一张完整的设备模型。

最大分配项不一定是 mesh 资产。在实测的真实 H2R 场景中，当 world 数为 2048、`njmax=1536`、每个 world 有 33,892 个 Jacobian 非零项时，稀疏 `efc.J` 与 `efc.J_colind` 数组分别占用 264.78 MiB。两者合计 529.56 MiB，占 1033.5 MiB 持久 `Data` 分配的大部分。Variant 模型行比对应单模型多占 32.0 MiB。

CUDA graph 捕获还会形成独立的进程级、与图关联的分配器高水位。捕获期间使用的求解器和碰撞临时工作区不会继续作为活跃 Warp 数组存在，但其设备预留仍可通过 `nvidia-smi` 看到。因此，首次图步进后的 `nvidia-smi` 读数可能比构造完成时以及活跃 `Model`/`Data` 数组之和高出数 GiB。禁用图回放会消除这部分预留，eager 执行没有相同的首步增长。

## 实测分配点

测量环境为 RTX 4090、MuJoCo/MuJoCo-Warp 4.0.1、Warp 1.17.0、`nconmax=384`、`njmax=1536`。两个 fixed variants 使用 canonical-layout 的 TACO `seq_121` 与 OakInk2 `scene_02` 场景。进程显存是 CUDA 初始化后的 `nvidia-smi` 增量，不是进程总显存。UniLab 测量使用零控制和 200 次重复 `step_tensor` 调用。

| 配置 | World 数 | 持久 `Model` + `Data` | 构造完成 | Eager 第 1 与第 200 步 | CUDA graph 第 1 与第 200 步 |
| --- | ---: | ---: | ---: | ---: | ---: |
| OakInk2 单模型 | 205 | 116.2 MiB | +220 MiB | 未测量 | +798 MiB |
| OakInk2 单模型 | 2048 | 1086.7 MiB | +1392 MiB | 未测量 | +7122 MiB |
| TACO + OakInk2 fixed variants | 2048 | 1118.7 MiB | +1424 MiB | +1426 MiB | +7154 MiB |

2048-world variant 构造结果中只有 1.27 GiB 活跃且可跟踪的 Warp 分配。其持久 `Model` 与 `Data` 数组合计 1118.7 MiB，即每 world 0.546 MiB；单模型为每 world 0.531 MiB。首次图步进增加约 5.7 GiB，但活跃 Warp 分配没有增加，并且该预留在第 200 步保持不变。这证明它是与图关联的分配器高水位，而不是不断增长的状态泄漏。

作为对照，现有 FlashDexRetarget 多模型基准在两个 1024-world 模型时预留 4056 MiB，在十个约 205-world 模型时预留 1872 MiB，两者总 world 数都是 2048。因此，较小的逐模型图工作区比一个大向量节省总显存。这些运行使用 FlashDexRetarget 的降采样控制步与接触读取基准，所以其耗时和显存不应被视为与上述 UniLab 纯 `step_tensor` 测量的新端到端对比。

## 求解器占用与溢出

`get_solver_occupancy_views()` 在 CUDA 上根据 `contact.worldid` 重新计算每个 world 已存储的接触数，返回 live `nacon`、`nefc`、原生整批 `nacon_total` 与原生逐 world `overflow` 视图，以及 `nconmax`、`njmax`、`naconmax`；该调用不做 host 读取。`get_solver_occupancy()` 在显式同步边界返回相同字段的独立 NumPy 快照。正常步进时，`nacon_total` 等于逐 world `nacon` 之和；接触存储溢出后，原生计数与已存储记录可能被截断，因此应依据溢出诊断，不能把这些计数当作未截断的尝试接触数。

设置 `overflow_check_interval=N` 后，每 N 个公共控制步快照一次原生 `Data.overflow` 位与占用。默认 0 不增加 kernel、传输、host transition 或同步。只有容量位（`OverflowType.ALL & ~(ITERATIONS | LS_ITERATIONS)`）会抛出 `MjwarpCapacityError` 并使后端 fault。求解器迭代上限位仍可通过 occupancy 的 `overflow` 字段观察，不会中断步进；与原生字段一样，达到上限后这些位可能保持置位。Host step 在已有屏障发布检查；tensor stepping 保持异步，并在阻塞 host 的 `completion.wait_before_read()` 或显式 `flush_tensor_validation()` 中发布。容量错误包含首个溢出 environment、分别解码的容量位与任何迭代上限位、逐 world 接触/约束计数与配置容量，以及全局接触分配。设备端计数器使同一 N 步调度在 external CUDA graph 内同样有效；仍需按现有捕获契约回放 host transition。

### 2048-world 验收实测

在 RTX 4090 上启用 backend CUDA graph 并设置 `validate_tensor_finite=False`，对单球/地面场景（`nconmax=1`、`njmax=64`）进行 30 步预热和 200 步 `step_tensor` 测量，每步均执行阻塞 host 的 completion wait，结果如下。每个受检步都包含设备端占用刷新与溢出回读。

| `overflow_check_interval` | 平均值 | 中位数 | p95 | 200 步总计 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.1897 ms | 0.1904 ms | 0.1922 ms | 37.947 ms |
| 1 | 0.2152 ms | 0.2147 ms | 0.2192 ms | 43.032 ms |

单步平均耗时增加 0.0254 ms（13.4%）。合成场景峰值为 `nacon=1`、`nefc=4`；这是隔离的监控开销测量，不代表真实任务吞吐。

真实生成的 H2R 场景也在 2048 world、`nconmax=384`、`njmax=1536` 下测量了 200 个零控制步。表中数值是跨 world 和时间的峰值；`naconmax` 为 786,432，未出现溢出 world。这些是初始状态下的零控制占用测量，不是策略 rollout 峰值。

| 场景 | 逐 world `nacon` 峰值 | 逐 world `nefc` 峰值 | `nconmax` | `njmax` |
| --- | ---: | ---: | ---: | ---: |
| TACO `seq_121`（`seq_20230930_121`） | 35 | 189 | 384 | 1536 |
| OakInk2 `scene_02`（`scene_02__A007++seq__79e821de8b915a202231__2023-04-19-09-48-20__st01`） | 61 | 293 | 384 | 1536 |

## 如何选择布局

- 在选择 `nconmax` 与 `njmax` 前测量实际接触和约束峰值。降低过大的容量会直接减少持久的逐 world 存储，尤其是稀疏 Jacobian 数组；但容量不足会使仿真失败，不能把偏小容量当成安全的默认省显存方式。
- 控制步延迟优先时，使用单个 fixed-variant 向量。与共享 `Data` 和图工作区成本相比，其 variant 行开销很小。
- 显存优先时，把 task 拆成较小模型。这会减少逐图工作区预留，但实测十个模型的控制步耗时为 38.406 ms，两个模型为 12.794 ms；模型拆分是在用启动开销换显存。
- 如果固定应用必须保留一个大模型、但无法承担图预留，eager 执行是当前的省显存回退。在实测的 2048-world variant 场景中，其显存保持为 1426 MiB，而图执行为 7154 MiB。这是执行耗时上的权衡，不是透明的容量优化。
- 透明的分块或持久图工作区优化应放在 MJWarp 的求解器/碰撞分配层。后续方向是在被捕获操作之间复用一个持久工作区，而不是保留捕获高水位；UniSim 的 fixed-variant 行布局并不拥有这些临时缓冲。

使用 `warp.ScopedMemoryTracker` 或 `warp.print_memory_report` 区分活跃 Warp 分配与 `nvidia-smi` 报告的进程级预留。分别记录构造完成、第 1 步和后续稳定步：只看构造会漏掉图高水位，首次图步进则能揭示它。
