from __future__ import annotations

import ast
from pathlib import Path

LEGACY_METHODS = frozenset(
    {
        "step",
        "reset",
        "get_state",
        "set_state",
        "get_base_pos",
        "get_base_quat",
        "get_base_lin_vel",
        "get_base_ang_vel",
        "get_dof_pos",
        "get_dof_vel",
        "get_body_pos_w",
        "get_body_quat_w",
        "get_body_pose_w",
        "get_body_lin_vel_w",
        "get_body_vel_w",
        "get_body_ang_vel_w",
        "get_body_state_w",
        "copy_body_state_w",
        "get_body_pose_w_rows",
        "get_body_lin_vel_w_rows",
        "get_body_ang_vel_w_rows",
        "get_body_pos_b",
        "get_body_quat_b",
        "get_body_lin_vel_b",
        "get_body_ang_vel_b",
        "get_sensor_data",
        "get_sensor_data_rows",
        "get_sensor_data_batch",
    }
)


def test_concrete_backends_do_not_republish_numpy_lifecycle() -> None:
    root = Path(__file__).resolve().parents[2] / "src" / "unisim"
    paths = [root / "backend" / "fake.py", *(root / "backend").glob("*/backend.py")]
    assert paths
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef) or not node.name.endswith("Backend"):
                continue
            methods = {
                item.name
                for item in node.body
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
            assert not methods & LEGACY_METHODS, f"{path}:{node.name}"


def test_base_contract_has_no_numpy_lifecycle() -> None:
    from unisim.backend.base import SimBackend

    assert not LEGACY_METHODS.intersection(SimBackend.__dict__)


def test_disallowed_prefix_cannot_return_to_runtime_or_tests() -> None:
    repository = Path(__file__).resolve().parents[2]
    forbidden = "_".join(("", "legacy", ""))
    roots = (repository / "src" / "unisim", repository / "tests")
    paths = [path for root in roots for path in root.rglob("*.py")]
    assert paths
    for path in paths:
        source = path.read_text(encoding="utf-8")
        assert forbidden not in source, path


def test_source_has_no_unilab_environment_keys() -> None:
    # The single environment-variable spelling owned by this package is
    # UNISIM_*; pinning that no UNILAB_-prefixed key string exists in the
    # source covers os.environ/os.getenv lookups whether the key is written
    # as a literal or behind a module-level constant.
    root = Path(__file__).resolve().parents[2] / "src" / "unisim"
    paths = sorted(root.rglob("*.py"))
    assert paths
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert not node.value.startswith("UNILAB_"), f"{path}:{node.lineno}"


def test_public_subprocess_alias_is_removed() -> None:
    import unisim

    assert not hasattr(unisim, "SubprocessBackend")


def test_normalized_backend_contract_names_are_exported() -> None:
    from unisim import PackedResetTransaction
    from unisim.backend import base

    for name in (
        "MocapPoseBinding",
        "TerrainSpawnData",
        "RootStateLayout",
        "SensorView",
        "PlayCapabilities",
        "HeightScanner",
        "PlayRenderPlan",
    ):
        assert hasattr(base, name)

    assert PackedResetTransaction.__name__ == "PackedResetTransaction"
    assert not hasattr(base, "BackendMocapPoseBinding")


def test_documented_host_protocol_remains_protected() -> None:
    from unisim.backend.base import SimBackend

    for name in (
        "_host_get_state",
        "_host_reset",
        "_host_set_state",
        "_host_reset_default",
    ):
        assert hasattr(SimBackend, name)
        assert not hasattr(SimBackend, name.removeprefix("_"))


def test_backend_namespace_does_not_reexport_implementation_imports() -> None:
    import unisim.backend as backend

    for leaked in ("np", "abc", "math", "re"):
        assert not hasattr(backend, leaked)


def test_subpackages_export_their_public_names() -> None:
    import importlib

    import unisim

    for module_name in ("unisim.capabilities", "unisim.perception", "unisim.scene"):
        module = importlib.import_module(module_name)
        namespace: dict[str, object] = {}
        exec(f"from {module_name} import *", {}, namespace)
        assert set(module.__all__) == set(namespace), module_name
        # A name the package root exports as well is the same object, not a copy.
        for name in set(module.__all__) & set(unisim.__all__):
            assert getattr(unisim, name) is getattr(module, name), f"{module_name}.{name}"


def test_former_top_level_module_paths_stay_cut() -> None:
    import importlib.util

    # Regrouped into the subpackages without aliases; a module reappearing at
    # the top level would reintroduce the flat layout these were cut from.
    for name in (
        "adapters",
        "batch_render",
        "benchmark",
        "contract",
        "descriptors",
        "dtype",
        "entities",
        "entity_state",
        "fake",
        "fake_ray",
        "fake_render",
        "fake_tensor",
        "floating_root_servo",
        "inspection",
        "mjcf_compiler",
        "optional",
        "plugin_dispatch",
        "progress",
        "ray_query",
        "scene_compiler",
        "scene_layout",
        "support",
        "tensor_profile",
        "validation",
    ):
        assert importlib.util.find_spec(f"unisim.{name}") is None, name
