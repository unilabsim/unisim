# 声明式浮动根 SE(3) 位姿伺服

[English](../en/floating-root-servo.md) | [中文](floating-root-servo.md)

`SimBackend.configure_floating_root_servo()` 为 free joint 根或规范的三 slide+ball 复合根声明固定的弹簧阻尼程序。MuJoCo CPU 与 MJWarp 已实现；其他适配器在声明时以 `NotImplementedError` 明确拒绝。调用方可以通过 `TensorLifecycleCapabilities.floating_root_servo` 和聚合的 `tensor.floating_root_servo` 声明查询支持情况，无需探测 SDK。

## 声明与持续输入

```python
import numpy as np
from unisim import FloatingRootServoConfig, FloatingRootServoGainRandomization

backend.configure_floating_root_servo(
    FloatingRootServoConfig(
        "hand/mount_x",  # 原生 free joint 则使用对应 free body 名称
        kp_t=120.0,      # N/m，各向同性
        kd_t=22.0,       # N*s/m，各向同性
        kp_r=8.0,        # N*m/rad，各向同性
        kd_r=1.2,        # N*m*s/rad，各向同性
        max_force=100.0, # 可选的力向量欧氏范数上限，N
        max_torque=20.0, # 可选的力矩向量欧氏范数上限，N*m
        reset_randomization=FloatingRootServoGainRandomization(
            kp_t=(100.0, 140.0),
            kd_t=(18.0, 24.0),
            kp_r=(6.0, 10.0),
            kd_r=(1.0, 1.4),
            seed=582,
        ),
    )
)

# 世界系 xyz，加根 body 坐标系的 wxyz 四元数。
backend.set_floating_root_servo_target(
    "hand/mount_x",
    np.array([0.2, 0.0, 0.4, 1.0, 0.0, 0.0, 0.0]),
)
backend.set_floating_root_servo_gains(
    "hand/mount_x", kp_t=np.array([110.0, 130.0]), env_ids=np.array([0, 1])
)
```

目标由七个数 `(x, y, z, qw, qx, qy, qz)` 组成。单个位姿广播到全部选中行；二维位姿按选中环境逐行提供。非零目标四元数在写入时归一化。目标持续生效直到被覆盖，reset 不会清除它。声明时的初始目标是各环境当前根位姿。

四个增益均接受标量、每个选中行一个值，或 MJWarp 上对应的设备张量。未提供的增益参数保持不变。增益必须有限且非负。reset 范围为每个环境、每个增益独立采样均匀分布；`low == high` 表示固定值。selected host、tensor、mask 和 entity reset 只随机化选中行，没有范围的增益保持不变。在 owner graph 能预注册伺服的 generator state 之前，外部 Torch CUDA graph capture 会拒绝 reset 随机化；eager 与 backend-owned graph 路径仍可使用。

复合基座使用链式根 body（拥有首个 slide joint 的 body）的名称。UniSim 把公共 7/6 根状态列映射到三个 slide 和终端 ball，并把 wrench 施加到终端 ball body。其公共语义与原生 free joint 一致，不会把 slide 位置或 ball 四元数当作另一套坐标处理。

## 逐物理子步控制律

每个物理子步，以根原点位置 `p`、归一化的当前 wxyz 四元数 `q`、世界系原点线速度 `v`、本体系角速度 `ω` 计算：

```text
F = kp_t * (p_target - p) - kd_t * v       世界系，作用于 body 原点
e = Log(q^-1 * q_target)                   本体系旋转向量
τ = kp_r * e - kd_r * ω                    本体系
```

相对四元数经过符号规范化，因此转动取最短路径，`q_target` 与 `-q_target` 等价。恰好相差 180° 时，转轴取相对四元数虚部方向。为在该奇异点同时保证符号等价和确定性，当标量部恰好为零时，UniSim 还按首个非零虚部分量的符号进行规范化。主机与设备使用相同规则。

力和可选力限幅作用于根 body 原点，而不是质心。力矩及其限幅使用本体系。为通过 MuJoCo 以质心为基准的外力通道进行加性合成，适配器计算等价的世界系力矩：

```text
τ_world = R(q) * τ + (p_origin - p_com) × F
```

质心偏移使用当前根姿态和每个环境实际生效的 `body_ipos`，包括 reset 随机化结果。因此质心偏离原点时会产生物理上正确的平移—转动耦合。

伺服输出与执行器 `ctrl`、`joint_f`、持久 `body_f`、pre-step callback wrench 以及区间 wrench 相加，绝不覆盖这些通道。`nsteps=k` 在每个内部子步重新计算伺服，等价于连续 k 次单子步调用。MuJoCo CPU 在 mjbatch 工作线程中原生求值伺服（`mjbatch-uni` 0.3.4 的 `floating_root_servo()`），每个子步一次、无 Python 回调，因此 `nsteps=k` 仍是一次批调度，且对积分器没有限制；适配器的 NumPy 实现保留为参照控制律，每次写入都会镜像到原生增益/目标视图，并在适配器测试套件中逐子步对比。MJWarp 完全在固定地址设备 kernel 中求值，包括内部 CUDA graph 回放，不需要逐子步 host 读回或上传。未声明伺服时保留原执行路径。

MuJoCo CPU 自 `mjbatch-uni==0.3.4` 起原生执行伺服（#587，unilabsim/mjbatch_uni#51）：批工作线程在每个子步前求值该固定形式程序，不运行任何 Python 回调，`nsteps=k` 的代价就是一次批调度。NumPy 实现仍是规范参照；`tensor.floating_root_servo=exact` 同时描述语义与这种原生执行方式。

共享的 `FloatingRootServo.evaluate()` 也具有真正的编译实现（#599）。`mujoco` extra 会安装 Numba，求值在首次调用时按输入布局和 dtype 惰性 JIT 编译标量循环 kernel，后续调用直接接收 NumPy 数组，无需 Torch 转换。`evaluate_numpy()` 保留原向量化实现作为规范参照；`evaluate_compiled()` 要求 Numba，缺少时抛出 `OptionalDependencyError`。自动 `evaluate()` 在缺少 Numba 时会为每个伺服发出一次 `RuntimeWarning`，随后使用相同的 NumPy 控制律；`use_compiled=False` 可显式选择 NumPy。除缺少可选依赖导入之外的编译失败会直接抛出，不会静默回退。该实现不会替代上述更快的 mjbatch 原生 worker 路径，MJWarp 设备实现也不变。基础 wheel 仍仅依赖 NumPy，包导入时不会导入 Numba。

在 MuJoCo CPU 上，声明式伺服只读取 `qpos` 和 `qvel`，其自身不会请求 split-substep tracked-body 传感器拷出。因此在 Euler、`implicitfast`、`implicit` 和 RK4 下都可以保留 body sensors 以及默认的 `refresh_pre_step_body_state=True`。该 refresh 选项只作用于注册了宿主 `set_pre_step_control()` 回调的路径；该回调路径启用 tracked-body 拷出时仍要求 Euler；其他积分器会在回调注册时报错（延迟传感器设置则由首次 step 兜底检查），并指引只使用广义状态的回调设置 `refresh_pre_step_body_state=False`。

## 施加 wrench 读回与张量写入

```python
wrench = backend.get_floating_root_servo_wrench("hand/mount_x")
force = wrench.force    # (num_envs, 3)，作用于根原点的世界系力
torque = wrench.torque  # (num_envs, 3)，本体系力矩
```

读回值是最近完成物理子步中经过限幅的伺服输出，不是所有控制通道的总受力。reset 不会伪造一个新的已完成子步数值。

两个后端提供相同的 NumPy 声明、目标、增益和读回方法。MJWarp 另外提供设备驻留、固定地址接口：

- `set_floating_root_servo_target_tensor(body_name, pose, env_indices=None)`：全量 `(num_envs, 7)` 或选中行 `(len(env_indices), 7)` 的 float32 张量；
- `set_floating_root_servo_gains_tensor(body_name, gains, env_indices=None)`：全量或选中行 `(..., 4)` 张量，列序为 `(kp_t, kd_t, kp_r, kd_r)`；
- `get_floating_root_servo_wrench_tensor(body_name)`：返回最近子步力和力矩的稳定 Torch 活跃视图。

其他适配器不支持的 tensor 方法会明确拒绝，不会静默退回 host 传输。

## Conformance

`assert_floating_root_servo_conformance(backend, body_name)` 检查能力门控声明、持续目标/增益写入、零输出步进、wrench 读回和 selected reset 随机化。该检查会声明伺服并修改状态，应在独立 fixture 上运行。编译控制律测试在 float32/float64、非连续根索引、逐环境写入、恰好 180° 的符号等价目标、启用/禁用限幅、COM 转换和读回下比较 `evaluate()` 与 `evaluate_numpy()`，并验证真实 JIT 分派及缺少编译器时的行为。适配器验收套件还在每个记录的子步对照独立宿主 pre-step 基准，并覆盖单步与多子步、free/复合根、最短路径和 180°、COM 耦合、加性控制通道，以及 MJWarp eager/CUDA graph 执行。MuJoCo 套件检查声明式伺服的单次批调度、无 Python 回调、无传感器拆分的执行方式，覆盖 tracked body sensors 与非 Euler 积分器、Euler `nsteps` 1/2/4 的解析参照，以及独立的宿主回调 split-copyout 路径和诊断。
