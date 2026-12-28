import numpy as np
import pytest

import unisim
from unisim.errors import OptionalDependencyError


def test_manifest_covers_all_current_backends():
    names = {spec.name for spec in unisim.ADAPTER_SPECS}
    assert names == {
        "mujoco",
        "motrix",
        "motrix_gpu",
        "drake",
        "mjwarp",
        "enjade",
        "newton",
        "libuipc",
        "superdex",
        "genesis",
        "isaacgym",
        "isaacsim",
    }
    assert all(spec.status == "available" for spec in unisim.ADAPTER_SPECS)


@pytest.mark.parametrize(
    ("backend_type", "export_name"),
    [
        ("mujoco", "MuJoCoBackend"),
        ("motrix", "MotrixBackend"),
        ("motrix_gpu", "MotrixGpuBackend"),
        ("drake", "DrakeBackend"),
        ("mjwarp", "MjwarpBackend"),
        ("enjade", "EnJadeBackend"),
        ("newton", "NewtonBackend"),
        ("libuipc", "LibuipcBackend"),
        ("superdex", "SuperDexBackend"),
        ("genesis", "GenesisBackend"),
        ("isaacgym", "IsaacGymBackend"),
        ("isaacsim", "IsaacSimBackend"),
    ],
)
def test_every_manifest_adapter_has_a_lazy_public_class(backend_type: str, export_name: str):
    spec = unisim.adapter_spec(backend_type)
    adapter = getattr(unisim, export_name)

    assert spec.status == "available"
    assert isinstance(adapter, type)
    assert adapter.__module__.startswith("unisim.backend.")


@pytest.mark.parametrize(
    "backend_type",
    [
        "mujoco",
        "motrix",
        "motrix_gpu",
        "drake",
        "mjwarp",
        "newton",
        "libuipc",
        "genesis",
        "superdex",
        "enjade",
    ],
)
def test_in_process_adapters_require_scene(backend_type):
    with pytest.raises(ValueError, match="requires a SceneCfg"):
        unisim.create_backend(backend_type)


def test_motrix_gpu_reports_missing_runtime_without_importing_it(tmp_path, monkeypatch):
    from unisim.backend.motrix_gpu import dependencies
    from unisim.scene import SceneCfg

    monkeypatch.setattr(dependencies, "_dependency_problem", lambda: "requires motrixsim-gpu")
    with pytest.raises(OptionalDependencyError, match="unisim-core\\[motrix-gpu\\]"):
        unisim.create_backend("motrix_gpu", scene=SceneCfg(model_file=str(tmp_path / "robot.xml")))


@pytest.mark.parametrize("backend_type", ["isaacgym", "isaacsim"])
def test_worker_adapters_fail_closed_without_runtime(backend_type, monkeypatch):
    monkeypatch.delenv("UNISIM_ISAACGYM_PYTHON", raising=False)
    monkeypatch.delenv("UNISIM_ISAACSIM_PYTHON", raising=False)
    with pytest.raises(OptionalDependencyError):
        unisim.create_backend(backend_type)


def test_factory_drake_warns_and_ignores_mujoco_only_options(tmp_path, monkeypatch):
    from unisim.backend.drake import backend as drake_backend
    from unisim.scene import SceneCfg

    calls: list[dict[str, object]] = []

    class _RoutedBackend:
        def __init__(self, *args: object, **kwargs: object) -> None:
            calls.append({"args": args, "kwargs": kwargs})

    # Stubbing the adapter class keeps this factory test free of the optional
    # Drake SDK; the constructor never runs the real DrakeUni loader.
    monkeypatch.setattr(drake_backend, "DrakeBackend", _RoutedBackend)
    scene = SceneCfg(model_file=str(tmp_path / "drake.xml"))
    with pytest.warns(
        UserWarning,
        match=r"drake ignores non-default MuJoCo-only backend options: "
        r"post_step_forward_sensor=True, iterations=4, chunk_size=8, cpu_ids=\[0, 1\], "
        r"bench_nsteps=3",
    ):
        unisim.create_backend(
            "drake",
            scene=scene,
            num_envs=2,
            sim_dt=0.002,
            post_step_forward_sensor=True,
            iterations=4,
            chunk_size=8,
            cpu_ids=[0, 1],
            bench_nsteps=3,
        )

    assert len(calls) == 1
    kwargs = calls[0]["kwargs"]
    assert kwargs == {"drake_backend_mode": "batch"}


@pytest.mark.parametrize(
    ("option", "expected"),
    [(None, None), (True, True), (False, False)],
)
def test_factory_routes_mjwarp_validate_tensor_finite(tmp_path, monkeypatch, option, expected):
    from unisim.backend.mjwarp import backend as mjwarp_backend
    from unisim.scene import SceneCfg

    calls: list[dict[str, object]] = []

    class _RoutedBackend:
        def __init__(self, *args: object, **kwargs: object) -> None:
            calls.append(kwargs)

    # Stubbing the adapter class keeps this routing test free of CUDA/Warp.
    monkeypatch.setattr(mjwarp_backend, "MjwarpBackend", _RoutedBackend)
    unisim.create_backend(
        "mjwarp",
        scene=SceneCfg(model_file=str(tmp_path / "mjwarp.xml")),
        num_envs=2,
        sim_dt=0.002,
        mjwarp_validate_tensor_finite=option,
    )

    assert len(calls) == 1
    assert "mjwarp_validate_tensor_finite" not in calls[0]
    assert calls[0].get("validate_tensor_finite") is expected


def test_factory_rejects_non_bool_mjwarp_validate_tensor_finite(tmp_path):
    from unisim.scene import SceneCfg

    with pytest.raises(TypeError, match="mjwarp_validate_tensor_finite must be bool"):
        unisim.create_backend(
            "mjwarp",
            scene=SceneCfg(model_file=str(tmp_path / "mjwarp.xml")),
            num_envs=2,
            sim_dt=0.002,
            mjwarp_validate_tensor_finite=1,
        )


def test_factory_drops_mjwarp_validate_tensor_finite_for_other_backends(tmp_path, monkeypatch):
    from unisim.backend.drake import backend as drake_backend
    from unisim.scene import SceneCfg

    calls: list[dict[str, object]] = []

    class _RoutedBackend:
        def __init__(self, *args: object, **kwargs: object) -> None:
            calls.append(kwargs)

    monkeypatch.setattr(drake_backend, "DrakeBackend", _RoutedBackend)
    unisim.create_backend(
        "drake",
        scene=SceneCfg(model_file=str(tmp_path / "drake.xml")),
        num_envs=2,
        sim_dt=0.002,
        mjwarp_validate_tensor_finite=False,
    )

    assert calls == [{"drake_backend_mode": "batch"}]


@pytest.mark.parametrize(
    ("option", "expected"),
    [(None, None), (True, True), (False, False)],
)
def test_factory_routes_mjwarp_skip_intermediate_sensors(tmp_path, monkeypatch, option, expected):
    from unisim.backend.mjwarp import backend as mjwarp_backend
    from unisim.scene import SceneCfg

    calls: list[dict[str, object]] = []

    class _RoutedBackend:
        def __init__(self, *args: object, **kwargs: object) -> None:
            calls.append(kwargs)

    monkeypatch.setattr(mjwarp_backend, "MjwarpBackend", _RoutedBackend)
    unisim.create_backend(
        "mjwarp",
        scene=SceneCfg(model_file=str(tmp_path / "mjwarp.xml")),
        num_envs=2,
        sim_dt=0.002,
        mjwarp_skip_intermediate_sensors=option,
    )

    assert len(calls) == 1
    assert "mjwarp_skip_intermediate_sensors" not in calls[0]
    assert calls[0].get("skip_intermediate_sensors") is expected


def test_factory_rejects_non_bool_mjwarp_skip_intermediate_sensors(tmp_path):
    from unisim.scene import SceneCfg

    with pytest.raises(TypeError, match="mjwarp_skip_intermediate_sensors must be bool"):
        unisim.create_backend(
            "mjwarp",
            scene=SceneCfg(model_file=str(tmp_path / "mjwarp.xml")),
            num_envs=2,
            sim_dt=0.002,
            mjwarp_skip_intermediate_sensors=1,
        )


def test_factory_routes_mjwarp_overflow_check_interval(tmp_path, monkeypatch):
    from unisim.backend.mjwarp import backend as mjwarp_backend
    from unisim.scene import SceneCfg

    calls: list[dict[str, object]] = []

    class _RoutedBackend:
        def __init__(self, *args: object, **kwargs: object) -> None:
            calls.append(kwargs)

    monkeypatch.setattr(mjwarp_backend, "MjwarpBackend", _RoutedBackend)
    unisim.create_backend(
        "mjwarp",
        scene=SceneCfg(model_file=str(tmp_path / "mjwarp.xml")),
        num_envs=2,
        sim_dt=0.002,
        mjwarp_overflow_check_interval=np.int64(4),
    )

    assert len(calls) == 1
    assert "mjwarp_overflow_check_interval" not in calls[0]
    assert calls[0]["overflow_check_interval"] == 4


def test_factory_validates_mjwarp_overflow_check_interval(tmp_path):
    from unisim.scene import SceneCfg

    scene = SceneCfg(model_file=str(tmp_path / "mjwarp.xml"))
    for invalid in (True, np.bool_(False)):
        with pytest.raises(TypeError, match="mjwarp_overflow_check_interval must be an integer"):
            unisim.create_backend(
                "mjwarp",
                scene=scene,
                num_envs=2,
                sim_dt=0.002,
                mjwarp_overflow_check_interval=invalid,
            )
    with pytest.raises(ValueError, match="mjwarp_overflow_check_interval must be non-negative"):
        unisim.create_backend(
            "mjwarp", scene=scene, num_envs=2, sim_dt=0.002, mjwarp_overflow_check_interval=-1
        )


@pytest.mark.parametrize(
    ("option", "expected"),
    [(None, None), (True, True), (False, False)],
)
def test_factory_routes_mjwarp_enable_internal_cuda_graphs(tmp_path, monkeypatch, option, expected):
    from unisim.backend.mjwarp import backend as mjwarp_backend
    from unisim.scene import SceneCfg

    calls: list[dict[str, object]] = []

    class _RoutedBackend:
        def __init__(self, *args: object, **kwargs: object) -> None:
            calls.append(kwargs)

    monkeypatch.setattr(mjwarp_backend, "MjwarpBackend", _RoutedBackend)
    unisim.create_backend(
        "mjwarp",
        scene=SceneCfg(model_file=str(tmp_path / "mjwarp.xml")),
        num_envs=2,
        sim_dt=0.002,
        mjwarp_enable_internal_cuda_graphs=option,
    )

    assert len(calls) == 1
    assert "mjwarp_enable_internal_cuda_graphs" not in calls[0]
    assert calls[0].get("enable_internal_cuda_graphs") is expected


def test_factory_rejects_non_bool_mjwarp_enable_internal_cuda_graphs(tmp_path):
    from unisim.scene import SceneCfg

    with pytest.raises(TypeError, match="mjwarp_enable_internal_cuda_graphs must be bool"):
        unisim.create_backend(
            "mjwarp",
            scene=SceneCfg(model_file=str(tmp_path / "mjwarp.xml")),
            num_envs=2,
            sim_dt=0.002,
            mjwarp_enable_internal_cuda_graphs=0,
        )


@pytest.mark.parametrize(
    ("option", "expected"),
    [(None, None), ((), ()), (("geom_friction", "geom_pos"), ("geom_friction", "geom_pos"))],
)
def test_factory_routes_mjwarp_expanded_model_fields(tmp_path, monkeypatch, option, expected):
    from unisim.backend.mjwarp import backend as mjwarp_backend
    from unisim.scene import SceneCfg

    calls: list[dict[str, object]] = []

    class _RoutedBackend:
        def __init__(self, *args: object, **kwargs: object) -> None:
            calls.append(kwargs)

    monkeypatch.setattr(mjwarp_backend, "MjwarpBackend", _RoutedBackend)
    unisim.create_backend(
        "mjwarp",
        scene=SceneCfg(model_file=str(tmp_path / "mjwarp.xml")),
        num_envs=2,
        sim_dt=0.002,
        mjwarp_expanded_model_fields=option,
    )

    assert len(calls) == 1
    assert "mjwarp_expanded_model_fields" not in calls[0]
    assert calls[0].get("expanded_model_fields") == expected


def test_factory_rejects_invalid_mjwarp_expanded_model_fields(tmp_path):
    from unisim.scene import SceneCfg

    with pytest.raises(TypeError, match="mjwarp_expanded_model_fields must be a sequence"):
        unisim.create_backend(
            "mjwarp",
            scene=SceneCfg(model_file=str(tmp_path / "mjwarp.xml")),
            num_envs=2,
            sim_dt=0.002,
            mjwarp_expanded_model_fields="geom_friction",
        )


def test_factory_drops_new_mjwarp_options_for_other_backends(tmp_path, monkeypatch):
    from unisim.backend.drake import backend as drake_backend
    from unisim.scene import SceneCfg

    calls: list[dict[str, object]] = []

    class _RoutedBackend:
        def __init__(self, *args: object, **kwargs: object) -> None:
            calls.append(kwargs)

    monkeypatch.setattr(drake_backend, "DrakeBackend", _RoutedBackend)
    unisim.create_backend(
        "drake",
        scene=SceneCfg(model_file=str(tmp_path / "drake.xml")),
        num_envs=2,
        sim_dt=0.002,
        mjwarp_expanded_model_fields=("geom_friction",),
        mjwarp_enable_internal_cuda_graphs=False,
    )

    assert calls == [{"drake_backend_mode": "batch"}]


def test_protocol_round_trip():
    from unisim.backend.subprocess_ipc.protocol import decode_message, pack_message

    assert decode_message(pack_message("PING", {"value": 1})) == {
        "cmd": "PING",
        "payload": {"value": 1},
    }


def test_enjade_uses_common_factory_options(monkeypatch):
    from unisim.backend.enjade import backend as adapter

    calls = []
    monkeypatch.setattr(adapter, "EnJadeBackend", lambda *a, **kw: calls.append((a, kw)))
    source, cfg = object(), object()
    with pytest.warns(UserWarning, match="enjade ignores non-default MuJoCo-only"):
        unisim.create_backend(
            "enjade",
            source,
            iterations=4,
            mjwarp_validate_tensor_finite=False,
            enjade_simulation_cfg=cfg,
            body_state_required=True,
            tracked_body_names=("base",),
        )
    assert calls == [
        (
            (source, 1, None),
            {
                "enjade_simulation_cfg": cfg,
                "body_state_required": True,
                "tracked_body_names": ("base",),
            },
        )
    ]
    with pytest.raises(TypeError, match="mjwarp_validate_tensor_finite must be bool"):
        unisim.create_backend("enjade", source, mjwarp_validate_tensor_finite=1)
