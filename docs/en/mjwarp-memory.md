# MJWarp memory and vector width

[中文](../zh/mjwarp-memory.md)

## What scales with `nworld`

MJWarp allocates persistent `Model` and `Data` arrays during construction. State, contact storage, constraint rows, sparse Jacobian nonzeros, and expanded per-world model fields scale with the world count. In MuJoCo-Warp 4.0, `nconmax` is a per-world allocation multiplier: contact records occupy one heterogeneous global array whose capacity is `naconmax = nworld * nconmax`, so one world may use more than `nconmax` records when the batch total fits. `njmax` reserves a hard per-world constraint-row limit. Neither setting measures current occupancy. Fixed variants additionally expand their variant fields to one row per world, but do not retain one complete device model per task.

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

## Solver occupancy and overflow

`get_solver_occupancy_views()` recomputes each world's stored contact count from `contact.worldid` on CUDA and returns live `nacon`, `nefc`, native batch `nacon_total`, and native per-world `overflow` views together with `nconmax`, `njmax`, and `naconmax`; it performs no host read. `get_solver_occupancy()` returns the same fields as a detached NumPy snapshot at an explicit synchronization boundary. On a normal step `nacon_total` equals the sum of per-world `nacon`; after contact storage overflows, native counters and stored records can be truncated, so use the overflow diagnostic rather than treating the counts as an unclipped attempted-contact measurement.

Set `overflow_check_interval=N` to snapshot native `Data.overflow` bits and occupancy every N public control steps. The default zero adds no kernels, transfers, host transitions, or synchronization. Only capacity bits (`OverflowType.ALL & ~(ITERATIONS | LS_ITERATIONS)`) raise `MjwarpCapacityError` and fault the backend. Solver iteration-limit bits remain visible in the occupancy `overflow` field without interrupting stepping; like the native field, they can remain set after the limit was reached. Host steps publish the check at their existing barrier. Tensor stepping remains asynchronous and publishes through host-blocking `completion.wait_before_read()` or explicit `flush_tensor_validation()`. The capacity error identifies the first overflowing environment, decoded capacity bits and any iteration-limit bits separately, per-world contact/constraint counts and configured capacities, and the global contact allocation. Device counters make the same N-step schedule valid inside an external CUDA graph; replay its host transitions as required by the existing capture contract.

### 2048-world acceptance measurements

On an RTX 4090 with backend CUDA graphs enabled and `validate_tensor_finite=False`, 30 warmup plus 200 measured `step_tensor` calls with host-blocking completion waits produced the following overhead on a one-sphere/plane scene (`nconmax=1`, `njmax=64`). Each checked step includes its device occupancy refresh and overflow readback.

| `overflow_check_interval` | Mean | Median | p95 | Total, 200 steps |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.1897 ms | 0.1904 ms | 0.1922 ms | 37.947 ms |
| 1 | 0.2152 ms | 0.2147 ms | 0.2192 ms | 43.032 ms |

The per-step mean increased by 0.0254 ms (13.4%). The synthetic scene's peaks were `nacon=1` and `nefc=4`; this is an isolated monitoring-cost measurement, not a real-task throughput claim.

Real generated H2R scenes were also measured for 200 zero-control steps at 2048 worlds with `nconmax=384` and `njmax=1536`. Values are the maxima across worlds and time; `naconmax` was 786,432 and no world overflowed. These are initial-state zero-control occupancy measurements, not policy-rollout peaks.

| Scene | Peak per-world `nacon` | Peak per-world `nefc` | `nconmax` | `njmax` |
| --- | ---: | ---: | ---: | ---: |
| TACO `seq_121` (`seq_20230930_121`) | 35 | 189 | 384 | 1536 |
| OakInk2 `scene_02` (`scene_02__A007++seq__79e821de8b915a202231__2023-04-19-09-48-20__st01`) | 61 | 293 | 384 | 1536 |

## Choosing a layout

- Measure actual contact and constraint peaks before choosing `nconmax` and `njmax`. Reducing excessive capacities directly reduces persistent per-world storage, especially sparse Jacobian arrays, but an undersized capacity fails the simulation and is not a safe memory-saving default.
- Use a single fixed-variant vector when control-step latency is the priority. Its variant-row overhead is small compared with the shared `Data` and graph workspace costs.
- Split tasks into smaller models when device memory is the priority. This reduces per-graph workspace reservations, but the measured ten-model control step took 38.406 ms versus 12.794 ms for two models; model splitting trades launch overhead for memory.
- If a fixed application must retain one large model but cannot afford graph reservations, eager execution is the current memory-saving fallback. On the measured 2048-world variant scene it stayed at 1426 MiB instead of 7154 MiB. This is an execution-time tradeoff, not a transparent capacity optimization.
- A transparent chunking or persistent-graph-workspace optimization belongs in MJWarp's solver/collision allocation layer. Reusing one persistent workspace across captured operations, rather than retaining capture high-water reservations, is the relevant follow-up; UniSim's fixed-variant row layout does not own those temporary buffers.

Use `warp.ScopedMemoryTracker` or `warp.print_memory_report` to separate live Warp allocations from the process-level reservation reported by `nvidia-smi`. Record construction, the first step, and a later steady-state step: construction alone misses the graph high-water mark, while the first graphed step reveals it.
