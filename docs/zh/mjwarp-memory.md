# MJWarp 显存与向量宽度

[English](../en/mjwarp-memory.md)

## 哪些内容随 `nworld` 增长

MJWarp 在构造期间分配持久的 `Model` 与 `Data` 数组。状态、接触存储、约束行、稀疏 Jacobian 非零项以及扩展后的逐 world 模型字段都随 world 数增长。`nconmax` 为每个 world 预留接触容量，`njmax` 为每个 world 预留约束容量；它们是容量上限，不是当前接触或约束数量。Fixed variants 还会把 variant 字段扩展为每个 world 一行，但不会为每个 task 保留一张完整的设备模型。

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

## 如何选择布局

- 在选择 `nconmax` 与 `njmax` 前测量实际接触和约束峰值。降低过大的容量会直接减少持久的逐 world 存储，尤其是稀疏 Jacobian 数组；但容量不足会使仿真失败，不能把偏小容量当成安全的默认省显存方式。
- 控制步延迟优先时，使用单个 fixed-variant 向量。与共享 `Data` 和图工作区成本相比，其 variant 行开销很小。
- 显存优先时，把 task 拆成较小模型。这会减少逐图工作区预留，但实测十个模型的控制步耗时为 38.406 ms，两个模型为 12.794 ms；模型拆分是在用启动开销换显存。
- 如果固定应用必须保留一个大模型、但无法承担图预留，eager 执行是当前的省显存回退。在实测的 2048-world variant 场景中，其显存保持为 1426 MiB，而图执行为 7154 MiB。这是执行耗时上的权衡，不是透明的容量优化。
- 透明的分块或持久图工作区优化应放在 MJWarp 的求解器/碰撞分配层。后续方向是在被捕获操作之间复用一个持久工作区，而不是保留捕获高水位；UniSim 的 fixed-variant 行布局并不拥有这些临时缓冲。

使用 `warp.ScopedMemoryTracker` 或 `warp.print_memory_report` 区分活跃 Warp 分配与 `nvidia-smi` 报告的进程级预留。分别记录构造完成、第 1 步和后续稳定步：只看构造会漏掉图高水位，首次图步进则能揭示它。
