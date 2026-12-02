# MJWarp memory and vector width

[中文](../zh/mjwarp-memory.md)

## What scales with `nworld`

MJWarp allocates persistent `Model` and `Data` arrays during construction. State, contact storage, constraint rows, sparse Jacobian nonzeros, and expanded per-world model fields scale with the world count. `nconmax` reserves contact capacity per world and `njmax` reserves constraint capacity per world; they are capacity limits, not measurements of the current contact or constraint count. Fixed variants additionally expand their variant fields to one row per world, but do not retain one complete device model per task.

The largest allocations are not always the mesh assets. In the measured real H2R scene, the sparse `efc.J` and `efc.J_colind` arrays each occupied 264.78 MiB at 2048 worlds with `njmax=1536` and 33,892 Jacobian nonzeros per world. Together they accounted for 529.56 MiB of the 1033.5 MiB persistent `Data` allocation. Variant model rows added 32.0 MiB over the corresponding single model.

CUDA graph capture adds a separate process-level, graph-associated allocator high-water mark. Temporary solver and collision workspaces used while capturing do not remain live Warp arrays, but their device reservations remain visible through `nvidia-smi`. Consequently, `nvidia-smi` after the first graphed step can be several GiB above both the construction measurement and the sum of live `Model`/`Data` arrays. Disabling graph replay removes this reservation; eager execution does not show the same first-step growth.

## Measured allocation points

Measurements used an RTX 4090, MuJoCo/MuJoCo-Warp 4.0.1, Warp 1.17.0, `nconmax=384`, and `njmax=1536`. The two fixed variants were the canonical-layout TACO `seq_121` and OakInk2 `scene_02` scenes. Process memory is the `nvidia-smi` delta after CUDA initialization, not total process memory. UniLab measurements used zero controls and 200 repeated `step_tensor` calls.

| Configuration | Worlds | Persistent `Model` + `Data` | After construction | Eager, first and 200th step | CUDA graphs, first and 200th step |
| --- | ---: | ---: | ---: | ---: | ---: |
| OakInk2 single model | 205 | 116.2 MiB | +220 MiB | not measured | +798 MiB |
| OakInk2 single model | 2048 | 1086.7 MiB | +1392 MiB | not measured | +7122 MiB |
| TACO + OakInk2 fixed variants | 2048 | 1118.7 MiB | +1424 MiB | +1426 MiB | +7154 MiB |

The 2048-world variant construction contained only 1.27 GiB of live tracked Warp allocations. Its persistent `Model` and `Data` arrays accounted for 1118.7 MiB, or 0.546 MiB per world; the single model accounted for 0.531 MiB per world. The graphed first step added about 5.7 GiB without increasing live Warp allocations, and the reservation stayed flat through step 200. This identifies a graph-associated allocator high-water mark rather than a growing state leak.

For comparison, the existing FlashDexRetarget multi-model benchmark reserved 4056 MiB for two 1024-world models and 1872 MiB for ten approximately 205-world models, with 2048 total worlds in both cases. Smaller per-model graph workspaces therefore cost less total memory than one large vector. Those runs used FlashDexRetarget's decimated control-step and contact-read benchmark, so their timings and memory should not be treated as a new end-to-end comparison with the UniLab `step_tensor`-only measurements above.

## Choosing a layout

- Measure actual contact and constraint peaks before choosing `nconmax` and `njmax`. Reducing excessive capacities directly reduces persistent per-world storage, especially sparse Jacobian arrays, but an undersized capacity fails the simulation and is not a safe memory-saving default.
- Use a single fixed-variant vector when control-step latency is the priority. Its variant-row overhead is small compared with the shared `Data` and graph workspace costs.
- Split tasks into smaller models when device memory is the priority. This reduces per-graph workspace reservations, but the measured ten-model control step took 38.406 ms versus 12.794 ms for two models; model splitting trades launch overhead for memory.
- If a fixed application must retain one large model but cannot afford graph reservations, eager execution is the current memory-saving fallback. On the measured 2048-world variant scene it stayed at 1426 MiB instead of 7154 MiB. This is an execution-time tradeoff, not a transparent capacity optimization.
- A transparent chunking or persistent-graph-workspace optimization belongs in MJWarp's solver/collision allocation layer. Reusing one persistent workspace across captured operations, rather than retaining capture high-water reservations, is the relevant follow-up; UniSim's fixed-variant row layout does not own those temporary buffers.

Use `warp.ScopedMemoryTracker` or `warp.print_memory_report` to separate live Warp allocations from the process-level reservation reported by `nvidia-smi`. Record construction, the first step, and a later steady-state step: construction alone misses the graph high-water mark, while the first graphed step reveals it.
