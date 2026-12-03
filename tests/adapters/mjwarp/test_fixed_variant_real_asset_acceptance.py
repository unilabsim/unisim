"""Real-asset acceptance for MJWarp fixed-variant supersets (#597).

These tests never substitute generated geometry for a bench task.  Set
``UNISIM_MJWARP_REAL_ASSET_CATALOG`` to a JSON catalog containing preserved,
canonical-layout task XML and the corresponding independently sealed XML.  A
catalog has ``schema_version: 1``, ``sim_dt: 0.004166666666666667``,
``control_decimation: 4``, ``steps: 960``, ``nconmax: 384``, ``njmax: 1536``,
``canonical_task``, ``performance_tasks``, ``parked_qpos`` and ``tasks``.
Paths are resolved relative to the catalog.  ``performance_tasks`` must name
exactly the ten ARCTIC training tasks in ``ARCTIC_TRAINING_TASKS`` below.

Each task entry has this shape::

    {
      "id": "s01-box_use_01",
      "dataset": "arctic",
      "kind": "articulated",
      "roles": ["parity_arctic", "lazy_articulated"],
      "normalized_model": "normalized/s01-box.xml",
      "sealed_model": "sealed/s01-box/scene.xml",
      "objects": [{
        "slot": "object_0",
        "normalized_root": "object_0_root",
        "sealed_root": "box_root",
        "normalized_hinges": {"object_0_lid": "box_lid"}
      }]
    }

``canonical_model`` and ``performance_canonical_model`` optionally name union
layout XML that defines every optional mesh slot without being assigned to an
environment.  ``performance_normalized_model`` optionally selects a smaller
ARCTIC-only layout for the performance baseline and superset.  The preparation
entry point in ``prepare_fixed_variant_real_assets.py`` generates all three from
a sealed H2R suite and writes only disposable copies.

``kind`` is ``rigid``, ``articulated`` or ``composite``.  The required roles
are ``parity_arctic``, ``parity_oakink2``, ``lazy_rigid`` and
``lazy_articulated``; the OakInk2 parity task must be composite and contain at
least two objects.  ``parked_qpos`` maps every canonical object-slot joint name
to its complete parked qpos block (seven values for a free root, one for a
hinge).  It supplies only absent-slot state: real joints always come from the
sealed model's ``qpos0``.  Robot and actuator names/order must be shared, as
required by the fixed-variant contract.  Controls are the sealed default joint
targets used by #588.  Dummy slots must not be referenced by authored sensors.

Run with a CUDA-enabled Torch installation and the ``mjwarp`` extra, for
example ``uv run --no-sync pytest -q -m real_assets
tests/adapters/mjwarp/test_fixed_variant_real_asset_acceptance.py -s``.
Performance workers run in clean subprocesses and print JSON records containing
model widths, process GPU-memory deltas, control-step timings and both required
ratios.  No result is emitted unless the corresponding real rollout completes.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from unisim import MjwarpBackend  # noqa: E402
from unisim.dr.types import (  # noqa: E402
    FixedVariantLayout,
    FixedVariantPlan,
    ModelSourceDescriptor,
)
from unisim.scene import SceneCfg  # noqa: E402

pytestmark = [pytest.mark.real_assets, pytest.mark.slow]

QPOS_ATOL = 1e-5
QVEL_ATOL = 1e-4
PARKED_ATOL = 1e-5
MULTIMODEL_BASELINE_MS = 38.4
ARCTIC_TRAINING_TASKS = (
    "s01-box_use_01",
    "s07-capsulemachine_use_02",
    "s01-espressomachine_use_02",
    "s01-ketchup_use_02",
    "s06-laptop_use_01_retake",
    "s04-microwave_use_02",
    "s01-mixer_use_01",
    "s07-notebook_use_01",
    "s10-phone_use_01_retake",
    "s09-waffleiron_use_02",
)
REQUIRED_ROLES = (
    "parity_arctic",
    "parity_oakink2",
    "lazy_rigid",
    "lazy_articulated",
)


@dataclass(frozen=True)
class RealObject:
    slot: str
    normalized_root: str
    sealed_root: str
    normalized_hinges: dict[str, str]

    @property
    def normalized_joints(self) -> tuple[str, ...]:
        return (self.normalized_root, *self.normalized_hinges)


@dataclass(frozen=True)
class TaskAsset:
    task_id: str
    dataset: str
    kind: str
    roles: frozenset[str]
    normalized_model: Path
    performance_model: Path
    sealed_model: Path
    objects: tuple[RealObject, ...]

    @property
    def hinge_count(self) -> int:
        return sum(len(item.normalized_hinges) for item in self.objects)


@dataclass(frozen=True)
class AssetCatalog:
    path: Path
    sim_dt: float
    control_decimation: int
    steps: int
    nconmax: int
    njmax: int
    canonical_task: str
    canonical_model: Path | None
    performance_canonical_model: Path | None
    spring_task: TaskAsset | None
    spring_canonical_model: Path | None
    performance_tasks: tuple[str, ...]
    parked_qpos: dict[str, tuple[float, ...]]
    tasks: tuple[TaskAsset, ...]

    def task(self, task_id: str) -> TaskAsset:
        return next(task for task in self.tasks if task.task_id == task_id)

    def role(self, role: str) -> TaskAsset:
        return next(task for task in self.tasks if role in task.roles)

    @property
    def n_max(self) -> int:
        return max(len(self.task(task_id).objects) for task_id in self.performance_tasks)

    @property
    def h_max(self) -> int:
        return max(
            max(
                (len(obj.normalized_hinges) for obj in self.task(task_id).objects),
                default=0,
            )
            for task_id in self.performance_tasks
        )


@dataclass(frozen=True)
class JointPair:
    name: str
    actual_qpos: np.ndarray
    expected_qpos: np.ndarray
    actual_qvel: np.ndarray
    expected_qvel: np.ndarray
    hinge: bool


@dataclass
class JointMetric:
    qpos: float = 0.0
    qvel: float = 0.0
    reference_range: float = 0.0


@dataclass(frozen=True)
class DummySlots:
    qpos: np.ndarray
    qvel: np.ndarray
    geoms: frozenset[int]
    bodies: frozenset[int]


def _resolve(base: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else base / path


def _parse_task(item: dict[str, Any], base: Path) -> TaskAsset:
    objects = tuple(
        RealObject(
            slot=obj["slot"],
            normalized_root=obj["normalized_root"],
            sealed_root=obj["sealed_root"],
            normalized_hinges=dict(obj.get("normalized_hinges", {})),
        )
        for obj in item["objects"]
    )
    if len({obj.slot for obj in objects}) != len(objects):
        raise ValueError(f"task {item['id']!r} repeats an object slot")
    return TaskAsset(
        task_id=item["id"],
        dataset=item["dataset"],
        kind=item["kind"],
        roles=frozenset(item.get("roles", ())),
        normalized_model=_resolve(base, item["normalized_model"]),
        performance_model=_resolve(
            base, item.get("performance_normalized_model", item["normalized_model"])
        ),
        sealed_model=_resolve(base, item["sealed_model"]),
        objects=objects,
    )


def _parse_catalog(raw: dict[str, Any], path: Path) -> AssetCatalog:
    if raw.get("schema_version") != 1:
        raise ValueError("real-asset catalog schema_version must be 1")
    if raw.get("steps") != 960:
        raise ValueError("real-asset acceptance requires exactly 960 physics steps")
    if raw.get("control_decimation") != 4:
        raise ValueError(
            "real-asset performance acceptance requires four substeps per control step"
        )
    if raw.get("nconmax") != 384 or raw.get("njmax") != 1536:
        raise ValueError("real-asset acceptance uses the #588 nconmax=384 and njmax=1536 budgets")
    sim_dt = float(raw["sim_dt"])
    if sim_dt != pytest.approx(1.0 / 240.0, abs=0.0):
        raise ValueError("real-asset acceptance requires sim_dt=1/240")
    performance_tasks = tuple(raw["performance_tasks"])
    if len(performance_tasks) != 10 or set(performance_tasks) != set(ARCTIC_TRAINING_TASKS):
        raise ValueError("performance_tasks must be exactly the ten FlashDexRetarget ARCTIC tasks")
    base = path.parent
    tasks = [_parse_task(item, base) for item in raw["tasks"]]
    catalog = AssetCatalog(
        path=path,
        sim_dt=sim_dt,
        control_decimation=4,
        steps=960,
        nconmax=384,
        njmax=1536,
        canonical_task=raw["canonical_task"],
        canonical_model=(
            _resolve(base, raw["canonical_model"]) if "canonical_model" in raw else None
        ),
        performance_canonical_model=(
            _resolve(base, raw["performance_canonical_model"])
            if "performance_canonical_model" in raw
            else None
        ),
        spring_task=_parse_task(raw["spring_task"], base) if "spring_task" in raw else None,
        spring_canonical_model=(
            _resolve(base, raw["spring_canonical_model"])
            if "spring_canonical_model" in raw
            else None
        ),
        performance_tasks=performance_tasks,
        parked_qpos={name: tuple(values) for name, values in raw["parked_qpos"].items()},
        tasks=tuple(tasks),
    )
    task_ids = [task.task_id for task in catalog.tasks]
    if len(task_ids) != len(set(task_ids)):
        raise ValueError("real-asset catalog task ids must be unique")
    if catalog.canonical_task not in performance_tasks:
        raise ValueError("canonical_task must belong to the ARCTIC performance group")
    for task_id in performance_tasks:
        if catalog.task(task_id).dataset != "arctic":
            raise ValueError(f"performance task {task_id!r} is not an ARCTIC task")
    for role in REQUIRED_ROLES:
        matches = [task for task in catalog.tasks if role in task.roles]
        if len(matches) != 1:
            raise ValueError(f"real-asset catalog requires exactly one {role!r} task")
    arctic = catalog.role("parity_arctic")
    if arctic.dataset != "arctic" or arctic.kind != "articulated" or not arctic.hinge_count:
        raise ValueError("parity_arctic must name a real articulated ARCTIC task")
    oak = catalog.role("parity_oakink2")
    if oak.dataset != "oakink2" or oak.kind != "composite" or len(oak.objects) < 2:
        raise ValueError(
            "parity_oakink2 must name a composite OakInk2 task with at least two objects"
        )
    if not oak.hinge_count:
        raise ValueError("parity_oakink2 must include a real articulated hinge")
    if catalog.canonical_task in {arctic.task_id, oak.task_id}:
        raise ValueError("both parity tasks must be non-canonical rows")
    if catalog.role("lazy_rigid").kind != "rigid":
        raise ValueError("lazy_rigid must name a real rigid-body task")
    if catalog.role("lazy_articulated").kind not in {"articulated", "composite"}:
        raise ValueError("lazy_articulated must name a real articulated task")
    slot_roots: dict[str, str] = {}
    slot_joints: set[str] = set()
    for task in catalog.tasks:
        for obj in task.objects:
            previous = slot_roots.setdefault(obj.slot, obj.normalized_root)
            if previous != obj.normalized_root:
                raise ValueError(f"object slot {obj.slot!r} changes its normalized root")
            slot_joints.update(obj.normalized_joints)
    if slot_joints != set(catalog.parked_qpos):
        missing = sorted(slot_joints - set(catalog.parked_qpos))
        extra = sorted(set(catalog.parked_qpos) - slot_joints)
        raise ValueError(
            f"parked_qpos must cover exactly the object-slot joints; {missing=}, {extra=}"
        )
    return catalog


def _load_catalog(path: Path) -> AssetCatalog:
    catalog = _parse_catalog(json.loads(path.read_text()), path)
    for path in (
        catalog.canonical_model,
        catalog.performance_canonical_model,
        catalog.spring_canonical_model,
    ):
        if path is not None and not path.is_file():
            raise ValueError(f"canonical layout XML does not exist: {path}")
    tasks = (*catalog.tasks, *((catalog.spring_task,) if catalog.spring_task else ()))
    for task in tasks:
        if not task.normalized_model.is_file() or not task.sealed_model.is_file():
            raise ValueError(f"task {task.task_id!r} is missing normalized or sealed XML")
        if task.normalized_model.resolve() == task.sealed_model.resolve():
            raise ValueError(f"task {task.task_id!r} sealed reference must be an independent XML")
    return catalog


@pytest.fixture(scope="session")
def catalog() -> AssetCatalog:
    value = os.environ.get("UNISIM_MJWARP_REAL_ASSET_CATALOG")
    if not value:
        pytest.skip(
            "real ARCTIC/OakInk2 acceptance requires UNISIM_MJWARP_REAL_ASSET_CATALOG"
        )
    return _load_catalog(Path(value).resolve())


def _require_cuda() -> Any:
    torch = pytest.importorskip("torch")
    warp = pytest.importorskip("warp")
    pytest.importorskip("mujoco_warp")
    warp.init()
    if not torch.cuda.is_available() or not bool(warp.get_device().is_cuda):
        pytest.skip("real-asset MJWarp acceptance requires an active CUDA device")
    return torch


def _ordered_tasks(catalog: AssetCatalog) -> tuple[TaskAsset, ...]:
    canonical = catalog.task(catalog.canonical_task)
    return (canonical, *(task for task in catalog.tasks if task.task_id != canonical.task_id))


def _validate_catalog_models(catalog: AssetCatalog) -> None:
    canonical = mujoco.MjModel.from_xml_path(
        str(catalog.task(catalog.canonical_task).normalized_model)
    )
    for task in catalog.tasks:
        normalized = mujoco.MjModel.from_xml_path(str(task.normalized_model))
        sealed = mujoco.MjModel.from_xml_path(str(task.sealed_model))
        if catalog.canonical_model is None and int(normalized.ngeom) > int(canonical.ngeom):
            raise ValueError("canonical_task must have the maximum normalized ngeom")
        if task.task_id == catalog.canonical_task:
            continue
        if task.normalized_model == catalog.task(catalog.canonical_task).normalized_model:
            raise ValueError("parity tasks must be non-canonical rows")
        for obj in task.objects:
            for normalized_name, sealed_name in (
                (obj.normalized_root, obj.sealed_root),
                *obj.normalized_hinges.items(),
            ):
                if normalized.joint(normalized_name).type != sealed.joint(sealed_name).type:
                    raise ValueError(
                        f"task {task.task_id!r} changes joint type for {normalized_name}"
                    )


def _make_backend(
    catalog: AssetCatalog,
    model: Path,
    num_envs: int,
    plan: FixedVariantPlan | None = None,
) -> MjwarpBackend:
    return MjwarpBackend(
        SceneCfg(model_file=str(model), fixed_variant_plan=plan),
        num_envs=num_envs,
        sim_dt=catalog.sim_dt,
        nconmax=catalog.nconmax,
        njmax=catalog.njmax,
        defer_tensor_validation=True,
    )


def _pooled_backend(catalog: AssetCatalog, task: TaskAsset, num_envs: int = 2) -> MjwarpBackend:
    tasks = _ordered_tasks(catalog)
    target = next(index for index, item in enumerate(tasks) if item.task_id == task.task_id)
    paths = [item.normalized_model for item in tasks]
    if catalog.canonical_model is not None:
        paths.insert(0, catalog.canonical_model)
        target += 1
    plan = FixedVariantPlan(
        assignment=np.full(num_envs, target, dtype=np.int32),
        variants=tuple(ModelSourceDescriptor(str(path)) for path in paths),
        layout=FixedVariantLayout.UNIFORM_PUBLIC_LAYOUT,
    )
    return _make_backend(catalog, paths[0], num_envs, plan)


def _joint_id(model: Any, name: str) -> int:
    joint = model.joint(name)
    if joint is None or int(joint.id) < 0:
        raise ValueError(f"joint {name!r} is absent")
    return int(joint.id)


def _joint_qpos_width(model: Any, joint: int) -> int:
    return {int(mujoco.mjtJoint.mjJNT_FREE): 7, int(mujoco.mjtJoint.mjJNT_BALL): 4}.get(
        int(model.jnt_type[joint]), 1
    )


def _joint_qvel_width(model: Any, joint: int) -> int:
    return {int(mujoco.mjtJoint.mjJNT_FREE): 6, int(mujoco.mjtJoint.mjJNT_BALL): 3}.get(
        int(model.jnt_type[joint]), 1
    )


def _qpos_indices(model: Any, name: str) -> np.ndarray:
    joint = _joint_id(model, name)
    start = int(model.jnt_qposadr[joint])
    return np.arange(start, start + _joint_qpos_width(model, joint), dtype=np.intp)


def _qvel_indices(model: Any, name: str) -> np.ndarray:
    joint = _joint_id(model, name)
    start = int(model.jnt_dofadr[joint])
    return np.arange(start, start + _joint_qvel_width(model, joint), dtype=np.intp)


def _joint_names(model: Any) -> list[str]:
    names = [model.joint(index).name for index in range(int(model.njnt))]
    if any(not name for name in names) or len(names) != len(set(names)):
        raise ValueError("real-asset acceptance requires unique non-empty joint names")
    return names


def _initial_qpos(
    target: Any,
    sealed: Any,
    task: TaskAsset,
    parked: dict[str, tuple[float, ...]],
) -> np.ndarray:
    result = np.asarray(target.qpos0, dtype=np.float32).copy()
    real_to_sealed = {
        normalized: sealed_name
        for obj in task.objects
        for normalized, sealed_name in (
            (obj.normalized_root, obj.sealed_root),
            *obj.normalized_hinges.items(),
        )
    }
    sealed_names = set(_joint_names(sealed))
    consumed: set[str] = set()
    for name in _joint_names(target):
        source = real_to_sealed.get(name, name if name in sealed_names else None)
        if source is not None:
            source_id = _joint_id(sealed, source)
            target_id = _joint_id(target, name)
            if target.jnt_type[target_id] != sealed.jnt_type[source_id]:
                raise ValueError(
                    f"joint {name!r} changes type between normalized and sealed models"
                )
            result[_qpos_indices(target, name)] = sealed.qpos0[_qpos_indices(sealed, source)]
            consumed.add(source)
        elif name in parked and name not in real_to_sealed:
            values = np.asarray(parked[name], dtype=np.float32)
            indices = _qpos_indices(target, name)
            if values.shape != indices.shape:
                raise ValueError(f"parked qpos for {name!r} has the wrong width")
            result[indices] = values
        else:
            raise ValueError(f"normalized joint {name!r} has neither sealed state nor parked state")
    if consumed != sealed_names:
        raise ValueError(f"sealed joints were not mapped: {sorted(sealed_names - consumed)}")
    return result


def _default_ctrl(model: Any, qpos: np.ndarray) -> np.ndarray:
    if np.any(model.actuator_trntype != mujoco.mjtTrn.mjTRN_JOINT):
        raise ValueError("real-asset default controls require joint actuators, as in #588")
    joints = np.asarray(model.actuator_trnid[:, 0], dtype=np.intp)
    return np.asarray(qpos[model.jnt_qposadr[joints]], dtype=np.float32)


def _initialize(backend: MjwarpBackend, qpos: np.ndarray, ctrl: np.ndarray) -> None:
    import torch

    views = backend.get_state_views(("qpos", "qvel", "ctrl"))
    device = views["qpos"].device
    views["qpos"][:] = torch.as_tensor(qpos, dtype=torch.float32, device=device)
    views["qvel"].zero_()
    views["ctrl"][:] = torch.as_tensor(ctrl, dtype=torch.float32, device=device)


def _pairs(actual: Any, expected: Any, task: TaskAsset, sealed_names: bool) -> list[JointPair]:
    pairs = []
    for obj in task.objects:
        names = [(obj.normalized_root, obj.sealed_root if sealed_names else obj.normalized_root)]
        names.extend(
            (normalized, sealed if sealed_names else normalized)
            for normalized, sealed in obj.normalized_hinges.items()
        )
        for actual_name, expected_name in names:
            joint = _joint_id(actual, actual_name)
            pairs.append(
                JointPair(
                    name=actual_name,
                    actual_qpos=_qpos_indices(actual, actual_name),
                    expected_qpos=_qpos_indices(expected, expected_name),
                    actual_qvel=_qvel_indices(actual, actual_name),
                    expected_qvel=_qvel_indices(expected, expected_name),
                    hinge=actual.jnt_type[joint] == mujoco.mjtJoint.mjJNT_HINGE,
                )
            )
    return pairs


def _subtree_bodies(model: Any, root_joint: str) -> frozenset[int]:
    root = int(model.jnt_bodyid[_joint_id(model, root_joint)])
    bodies = {root}
    for body in range(1, int(model.nbody)):
        ancestor = body
        while ancestor:
            ancestor = int(model.body_parentid[ancestor])
            if ancestor == root:
                bodies.add(body)
                break
    return frozenset(bodies)


def _dummy_slots(model: Any, catalog: AssetCatalog, task: TaskAsset) -> DummySlots:
    real = {name for obj in task.objects for name in obj.normalized_joints}
    dummy_names = sorted(set(catalog.parked_qpos) - real)
    dummy_bodies: set[int] = set()
    qpos = []
    qvel = []
    for name in dummy_names:
        dummy_bodies.update(_subtree_bodies(model, name))
        qpos.extend(_qpos_indices(model, name))
        qvel.extend(_qvel_indices(model, name))
    geoms = frozenset(
        geom for geom in range(int(model.ngeom)) if int(model.geom_bodyid[geom]) in dummy_bodies
    )
    return DummySlots(
        qpos=np.asarray(qpos, dtype=np.intp),
        qvel=np.asarray(qvel, dtype=np.intp),
        geoms=geoms,
        bodies=frozenset(dummy_bodies),
    )


def _assert_no_dummy_sensors(model: Any, dummy: DummySlots) -> None:
    referenced: list[str] = []
    for sensor in range(int(model.nsensor)):
        for type_field, id_field in (
            ("sensor_objtype", "sensor_objid"),
            ("sensor_reftype", "sensor_refid"),
        ):
            objtype = int(getattr(model, type_field)[sensor])
            objid = int(getattr(model, id_field)[sensor])
            if objid < 0:
                continue
            body = -1
            if objtype == mujoco.mjtObj.mjOBJ_BODY:
                body = objid
            elif objtype == mujoco.mjtObj.mjOBJ_JOINT:
                body = int(model.jnt_bodyid[objid])
            elif objtype == mujoco.mjtObj.mjOBJ_GEOM:
                body = int(model.geom_bodyid[objid])
            elif objtype == mujoco.mjtObj.mjOBJ_SITE:
                body = int(model.site_bodyid[objid])
            if body in dummy.bodies:
                referenced.append(model.sensor(sensor).name)
    if referenced:
        raise AssertionError(f"dummy slots are referenced by sensors: {sorted(set(referenced))}")


def _contact_geoms(backend: MjwarpBackend) -> np.ndarray:
    count = int(np.asarray(backend._device_data.nacon.numpy()).reshape(-1)[0])
    return np.asarray(backend._device_data.contact.geom.numpy()[:count], dtype=np.intp)


def _emit(kind: str, payload: dict[str, Any]) -> None:
    print(
        f"REAL_ASSET_ACCEPTANCE {json.dumps({'kind': kind, **payload}, sort_keys=True)}", flush=True
    )


def _rollout(
    catalog: AssetCatalog,
    actual: MjwarpBackend,
    expected: MjwarpBackend,
    pairs: list[JointPair],
    *,
    dummy: DummySlots | None = None,
    contact_bodies: dict[str, frozenset[int]] | None = None,
) -> dict[str, Any]:
    metrics = {pair.name: JointMetric() for pair in pairs}
    reference_initial = {
        pair.name: np.asarray(expected._device_data.qpos.numpy()[0, pair.expected_qpos]).copy()
        for pair in pairs
    }
    dummy_initial = None
    if dummy is not None:
        dummy_initial = np.asarray(actual._device_data.qpos.numpy()[0, dummy.qpos]).copy()
    dummy_drift = 0.0
    dummy_velocity = 0.0
    dummy_contacts = 0
    object_contacts = {name: False for name in (contact_bodies or {})}
    contact_mismatches = 0
    max_contact_count_delta = 0
    first_contact_mismatch = None
    for _step in range(catalog.steps):
        actual.step_tensor(actual.get_state_views(("ctrl",))["ctrl"], nsteps=1)
        expected.step_tensor(expected.get_state_views(("ctrl",))["ctrl"], nsteps=1)
        actual_qpos = np.asarray(actual._device_data.qpos.numpy()[0])
        actual_qvel = np.asarray(actual._device_data.qvel.numpy()[0])
        expected_qpos = np.asarray(expected._device_data.qpos.numpy()[0])
        expected_qvel = np.asarray(expected._device_data.qvel.numpy()[0])
        if not all(
            np.isfinite(value).all()
            for value in (actual_qpos, actual_qvel, expected_qpos, expected_qvel)
        ):
            raise AssertionError("non-finite state during real-asset rollout")
        actual_count = int(actual._device_data.nacon.numpy()[0])
        expected_count = int(expected._device_data.nacon.numpy()[0])
        if actual_count != expected_count:
            contact_mismatches += 1
            max_contact_count_delta = max(
                max_contact_count_delta, abs(actual_count - expected_count)
            )
            if first_contact_mismatch is None:
                first_contact_mismatch = {
                    "step": _step + 1,
                    "pooled": actual_count,
                    "sealed": expected_count,
                }
        for pair in pairs:
            metric = metrics[pair.name]
            delta = np.abs(actual_qpos[pair.actual_qpos] - expected_qpos[pair.expected_qpos])
            metric.qpos = max(metric.qpos, float(np.max(delta, initial=0.0)))
            delta = np.abs(actual_qvel[pair.actual_qvel] - expected_qvel[pair.expected_qvel])
            metric.qvel = max(metric.qvel, float(np.max(delta, initial=0.0)))
            delta = np.abs(expected_qpos[pair.expected_qpos] - reference_initial[pair.name])
            metric.reference_range = max(metric.reference_range, float(np.max(delta, initial=0.0)))
        contacts = _contact_geoms(actual)
        expected_contacts = _contact_geoms(expected)
        if dummy is not None:
            if dummy.geoms and np.isin(contacts, tuple(dummy.geoms)).any():
                dummy_contacts += 1
            if dummy.qpos.size:
                dummy_drift = max(
                    dummy_drift,
                    float(np.max(np.abs(actual_qpos[dummy.qpos] - dummy_initial), initial=0.0)),
                )
            if dummy.qvel.size:
                dummy_velocity = max(
                    dummy_velocity, float(np.max(np.abs(actual_qvel[dummy.qvel]), initial=0.0))
                )
        if contact_bodies:
            body_by_geom = np.asarray(expected._cpu_model.geom_bodyid, dtype=np.intp)
            contact_body_ids = set(body_by_geom[expected_contacts.reshape(-1)].tolist())
            for name, bodies in contact_bodies.items():
                object_contacts[name] |= bool(contact_body_ids & bodies)
    serialized = {
        name: {
            "max_qpos_delta": metric.qpos,
            "max_qvel_delta": metric.qvel,
            "reference_qpos_range": metric.reference_range,
            "hinge": next(pair.hinge for pair in pairs if pair.name == name),
        }
        for name, metric in metrics.items()
    }
    errors = []
    if contact_mismatches:
        errors.append(
            f"contact counts differ on {contact_mismatches}/{catalog.steps} steps: "
            f"first={first_contact_mismatch}, max_delta={max_contact_count_delta}"
        )
    for pair in pairs:
        metric = metrics[pair.name]
        if metric.qpos > QPOS_ATOL or metric.qvel > QVEL_ATOL:
            errors.append(f"rollout mismatch for {pair.name}: {serialized[pair.name]}")
    if dummy is not None and (
        dummy_contacts or dummy_drift > PARKED_ATOL or dummy_velocity > PARKED_ATOL
    ):
        errors.append(
            f"dummy-slot violation: contacts={dummy_contacts}, drift={dummy_drift}, "
            f"velocity={dummy_velocity}"
        )
    return {
        "steps": catalog.steps,
        "joints": serialized,
        "dummy_contacts": dummy_contacts,
        "dummy_qpos_drift": dummy_drift,
        "dummy_qvel_max": dummy_velocity,
        "object_contacts": object_contacts,
        "contact_mismatches": contact_mismatches,
        "first_contact_mismatch": first_contact_mismatch,
        "max_contact_count_delta": max_contact_count_delta,
        "errors": errors,
    }


def _assert_hinge_evidence(task: TaskAsset, sealed: Any, result: dict[str, Any]) -> bool:
    for obj in task.objects:
        if not result["object_contacts"].get(obj.slot, False):
            continue
        for normalized in obj.normalized_hinges:
            hinge = _joint_id(sealed, obj.normalized_hinges[normalized])
            dof = int(sealed.jnt_dofadr[hinge])
            passive = (
                float(sealed.jnt_stiffness[hinge]) > 0.0
                and float(sealed.dof_damping[dof]) > 0.0
                and float(sealed.dof_frictionloss[dof]) > 0.0
            )
            if passive and result["joints"][normalized]["reference_qpos_range"] > 0.0:
                return True
    return False


def _spring_rollout(catalog: AssetCatalog) -> tuple[TaskAsset, Any, dict[str, Any]]:
    task = catalog.spring_task
    assert task is not None and catalog.spring_canonical_model is not None
    plan = FixedVariantPlan(
        assignment=np.asarray([1, 1], dtype=np.int32),
        variants=(
            ModelSourceDescriptor(str(catalog.spring_canonical_model)),
            ModelSourceDescriptor(str(task.normalized_model)),
        ),
        layout=FixedVariantLayout.UNIFORM_PUBLIC_LAYOUT,
    )
    pooled = _make_backend(catalog, catalog.spring_canonical_model, 2, plan)
    sealed = _make_backend(catalog, task.sealed_model, 2)
    try:
        sealed_model = mujoco.MjModel.from_xml_path(str(task.sealed_model))
        pooled_qpos = _initial_qpos(pooled._cpu_model, sealed_model, task, catalog.parked_qpos)
        sealed_qpos = np.asarray(sealed_model.qpos0, dtype=np.float32)
        _initialize(pooled, pooled_qpos, _default_ctrl(pooled._cpu_model, pooled_qpos))
        _initialize(sealed, sealed_qpos, _default_ctrl(sealed_model, sealed_qpos))
        contact_bodies = {
            obj.slot: _subtree_bodies(sealed_model, obj.sealed_root)
            for obj in task.objects
            if obj.normalized_hinges
        }
        result = _rollout(
            catalog,
            pooled,
            sealed,
            _pairs(pooled._cpu_model, sealed_model, task, sealed_names=True),
            contact_bodies=contact_bodies,
        )
        _emit("spring_parity", {"task": task.task_id, **result})
        return task, sealed_model, result
    finally:
        sealed.close()
        pooled.close()


def test_real_noncanonical_rollout_parity(catalog: AssetCatalog) -> None:
    _require_cuda()
    _validate_catalog_models(catalog)
    hinge_evidence = []
    for role in ("parity_arctic", "parity_oakink2"):
        task = catalog.role(role)
        pooled = _pooled_backend(catalog, task)
        sealed = _make_backend(catalog, task.sealed_model, 2)
        try:
            sealed_model = mujoco.MjModel.from_xml_path(str(task.sealed_model))
            pooled_qpos = _initial_qpos(pooled._cpu_model, sealed_model, task, catalog.parked_qpos)
            sealed_qpos = np.asarray(sealed_model.qpos0, dtype=np.float32)
            _initialize(pooled, pooled_qpos, _default_ctrl(pooled._cpu_model, pooled_qpos))
            _initialize(sealed, sealed_qpos, _default_ctrl(sealed_model, sealed_qpos))
            contact_bodies = {
                obj.slot: _subtree_bodies(sealed_model, obj.sealed_root)
                for obj in task.objects
                if obj.normalized_hinges
            }
            result = _rollout(
                catalog,
                pooled,
                sealed,
                _pairs(pooled._cpu_model, sealed_model, task, sealed_names=True),
                contact_bodies=contact_bodies,
            )
            _emit("parity", {"task": task.task_id, "role": role, **result})
            assert not result["errors"], result["errors"]
            hinge_evidence.append(_assert_hinge_evidence(task, sealed_model, result))
        finally:
            sealed.close()
            pooled.close()
    if catalog.spring_task is not None:
        spring_task, spring_model, spring_result = _spring_rollout(catalog)
        assert not spring_result["errors"], spring_result["errors"]
        hinge_evidence.append(_assert_hinge_evidence(spring_task, spring_model, spring_result))
    assert any(hinge_evidence), (
        "neither real comparison had a moving hinge with contact and nonzero spring, damping, "
        "and friction loss"
    )


def test_real_superset_slots_are_inert(catalog: AssetCatalog) -> None:
    _require_cuda()
    _validate_catalog_models(catalog)
    failures = []
    for role in ("lazy_rigid", "lazy_articulated"):
        task = catalog.role(role)
        pooled = _pooled_backend(catalog, task)
        single = _make_backend(catalog, task.normalized_model, 2)
        try:
            sealed_model = mujoco.MjModel.from_xml_path(str(task.sealed_model))
            pooled_qpos = _initial_qpos(pooled._cpu_model, sealed_model, task, catalog.parked_qpos)
            single_qpos = _initial_qpos(single._cpu_model, sealed_model, task, catalog.parked_qpos)
            _initialize(pooled, pooled_qpos, _default_ctrl(pooled._cpu_model, pooled_qpos))
            _initialize(single, single_qpos, _default_ctrl(single._cpu_model, single_qpos))
            dummy = _dummy_slots(pooled._cpu_model, catalog, task)
            assert dummy.qpos.size, f"task {task.task_id} has no dummy slots in the full superset"
            _assert_no_dummy_sensors(pooled._cpu_model, dummy)
            result = _rollout(
                catalog,
                pooled,
                single,
                _pairs(pooled._cpu_model, single._cpu_model, task, sealed_names=False),
                dummy=dummy,
            )
            _emit("inert", {"task": task.task_id, "role": role, **result})
            failures.extend(f"{task.task_id}: {error}" for error in result["errors"])
        finally:
            single.close()
            pooled.close()
    assert not failures, failures


def test_real_packed_dr_reset_preserves_dummy_slots(catalog: AssetCatalog) -> None:
    torch = _require_cuda()
    _validate_catalog_models(catalog)
    for role in ("lazy_rigid", "lazy_articulated"):
        task = catalog.role(role)
        backend = _pooled_backend(catalog, task, num_envs=2)
        try:
            model = backend._cpu_model
            sealed_model = mujoco.MjModel.from_xml_path(str(task.sealed_model))
            qpos = _initial_qpos(model, sealed_model, task, catalog.parked_qpos)
            ctrl = _default_ctrl(model, qpos)
            _initialize(backend, np.stack((qpos, qpos)), np.stack((ctrl, ctrl)))
            dummy = _dummy_slots(model, catalog, task)
            assert dummy.qpos.size
            before_mass = np.asarray(backend._device_model.body_mass.numpy()).copy()
            real_bodies = np.asarray(
                [body for body in range(int(model.nbody)) if body not in dummy.bodies],
                dtype=np.int64,
            )
            transaction = backend.bind_packed_reset()
            transaction.validation = "strict"
            device = backend.get_state_views(("qpos",))["qpos"].device
            rows = torch.tensor([0], dtype=torch.int64, device=device)
            default_qpos = torch.as_tensor(qpos, dtype=torch.float32, device=device)
            default_qvel = torch.zeros(int(model.nv), dtype=torch.float32, device=device)
            transaction.set_state_default(default_qpos, default_qvel)
            transaction.begin_state(rows)
            real_qpos = np.asarray(
                [index for index in range(int(model.nq)) if index not in set(dummy.qpos)],
                dtype=np.int64,
            )
            real_qvel = np.asarray(
                [index for index in range(int(model.nv)) if index not in set(dummy.qvel)],
                dtype=np.int64,
            )
            transaction.write_state(
                rows,
                qpos_columns=torch.as_tensor(real_qpos, device=device),
                qpos_values=torch.as_tensor(qpos[real_qpos][None], device=device),
                qvel_columns=torch.as_tensor(real_qvel, device=device),
                qvel_values=torch.zeros((1, len(real_qvel)), dtype=torch.float32, device=device),
            )
            body_columns = torch.as_tensor(real_bodies, device=device)
            mass = torch.as_tensor(before_mass[0, real_bodies] * 1.01, device=device)[None]
            transaction.write_model_field("body_mass", rows, mass, columns=body_columns)
            transaction.commit(rows)
            after_qpos = np.asarray(backend._device_data.qpos.numpy())
            after_qvel = np.asarray(backend._device_data.qvel.numpy())
            after_mass = np.asarray(backend._device_model.body_mass.numpy())
            np.testing.assert_allclose(
                after_qpos[0, dummy.qpos], qpos[dummy.qpos], atol=PARKED_ATOL, rtol=0
            )
            np.testing.assert_allclose(after_qvel[0, dummy.qvel], 0.0, atol=PARKED_ATOL, rtol=0)
            np.testing.assert_array_equal(after_qpos[1], qpos)
            np.testing.assert_array_equal(after_qvel[1], 0.0)
            np.testing.assert_allclose(
                after_mass[0, real_bodies], before_mass[0, real_bodies] * 1.01
            )
            dummy_bodies = np.asarray(sorted(dummy.bodies), dtype=np.intp)
            np.testing.assert_array_equal(after_mass[:, dummy_bodies], before_mass[:, dummy_bodies])
            np.testing.assert_array_equal(after_mass[1], before_mass[1])
            _emit(
                "packed_reset",
                {
                    "task": task.task_id,
                    "role": role,
                    "real_body_columns": len(real_bodies),
                    "dummy_bodies": len(dummy.bodies),
                    "dummy_qpos_columns": len(dummy.qpos),
                },
            )
        finally:
            backend.close()


def _process_mib() -> int:
    output = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
        text=True,
    )
    for line in output.splitlines():
        pid, separator, memory = line.partition(",")
        if separator and int(pid.strip()) == os.getpid():
            return int(memory.strip())
    raise RuntimeError("nvidia-smi did not report this process")


def _performance_worker(catalog: AssetCatalog, mode: str) -> dict[str, Any]:
    import torch
    import warp

    warp.init()
    if not torch.cuda.is_available() or not bool(warp.get_device().is_cuda):
        raise RuntimeError("performance acceptance requires CUDA")
    torch.cuda.set_device(0)
    torch.zeros(1, device="cuda")
    torch.cuda.synchronize()
    time.sleep(1.0)
    baseline_mib = _process_mib()
    canonical = catalog.task(catalog.canonical_task)
    if mode == "single":
        backend = _make_backend(catalog, canonical.performance_model, 2048)
        initial_tasks = [canonical]
    elif mode == "superset":
        initial_tasks = [catalog.task(task_id) for task_id in catalog.performance_tasks]
        tasks = (
            canonical,
            *(task for task in initial_tasks if task.task_id != canonical.task_id),
        )
        performance_assignment = np.arange(2048, dtype=np.int32) % len(initial_tasks)
        offset = int(catalog.performance_canonical_model is not None)
        assignment = np.asarray(
            [
                offset
                + next(
                    i
                    for i, task in enumerate(tasks)
                    if task.task_id == initial_tasks[group_index].task_id
                )
                for group_index in performance_assignment
            ],
            dtype=np.int32,
        )
        paths = [task.performance_model for task in tasks]
        if catalog.performance_canonical_model is not None:
            paths.insert(0, catalog.performance_canonical_model)
        plan = FixedVariantPlan(
            assignment=assignment,
            variants=tuple(ModelSourceDescriptor(str(path)) for path in paths),
            layout=FixedVariantLayout.UNIFORM_PUBLIC_LAYOUT,
        )
        backend = _make_backend(catalog, paths[0], 2048, plan)
    else:
        raise ValueError(mode)
    try:
        if not backend._cuda_graph_enabled:
            raise RuntimeError(f"CUDA graphs unavailable: {backend._cuda_graph_disable_reason}")
        construction_mib = _process_mib() - baseline_mib
        sealed_models = {
            task.task_id: mujoco.MjModel.from_xml_path(str(task.sealed_model))
            for task in initial_tasks
        }
        initial = {
            task.task_id: _initial_qpos(
                backend._cpu_model, sealed_models[task.task_id], task, catalog.parked_qpos
            )
            for task in initial_tasks
        }
        if mode == "single":
            qpos = np.repeat(initial[canonical.task_id][None], 2048, axis=0)
        else:
            qpos = np.stack(
                [initial[initial_tasks[index].task_id] for index in performance_assignment]
            )
        ctrl = np.stack([_default_ctrl(backend._cpu_model, row) for row in qpos])
        _initialize(backend, qpos, ctrl)
        views = backend.get_state_views(("qpos", "qvel", "ctrl"))

        def control_step() -> None:
            backend.step_tensor(views["ctrl"], nsteps=catalog.control_decimation)
            backend.get_state_views(("qpos", "qvel", "sensordata"))

        for _ in range(20):
            control_step()
        torch.cuda.synchronize()
        samples = []
        for _ in range(5):
            started = time.perf_counter()
            for _ in range(100):
                control_step()
            torch.cuda.synchronize()
            samples.append((time.perf_counter() - started) * 10.0)
        if not bool(torch.isfinite(views["qpos"]).all() and torch.isfinite(views["qvel"]).all()):
            raise AssertionError("non-finite state after performance rollout")
        steady_mib = _process_mib() - baseline_mib
        return {
            "mode": mode,
            "num_envs": 2048,
            "task_count": 1 if mode == "single" else 10,
            "N_max": catalog.n_max,
            "H_max": catalog.h_max,
            "nq": int(backend._cpu_model.nq),
            "nv": int(backend._cpu_model.nv),
            "ngeom": int(backend._cpu_model.ngeom),
            "control_step_ms": min(samples),
            "control_step_samples_ms": samples,
            "gpu_construction_delta_mib": construction_mib,
            "gpu_steady_delta_mib": steady_mib,
        }
    finally:
        backend.close()


def test_catalog_rejects_surrogate_training_group(tmp_path: Path) -> None:
    raw = {
        "schema_version": 1,
        "sim_dt": 1.0 / 240.0,
        "control_decimation": 4,
        "steps": 960,
        "nconmax": 384,
        "njmax": 1536,
        "canonical_task": "surrogate",
        "performance_tasks": ["surrogate"] * 10,
        "parked_qpos": {},
        "tasks": [],
    }
    with pytest.raises(ValueError, match="exactly the ten FlashDexRetarget ARCTIC tasks"):
        _parse_catalog(raw, tmp_path / "catalog.json")


def test_real_ten_task_performance(catalog: AssetCatalog) -> None:
    _require_cuda()
    _validate_catalog_models(catalog)
    results = {}
    for mode in ("single", "superset"):
        completed = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--performance-worker", mode],
            env=os.environ.copy(),
            capture_output=True,
            text=True,
            timeout=1800,
            check=False,
        )
        if completed.returncode:
            raise AssertionError(
                f"{mode} performance worker failed:\n{completed.stdout}\n{completed.stderr}"
            )
        records = [
            json.loads(line.removeprefix("REAL_ASSET_ACCEPTANCE "))
            for line in completed.stdout.splitlines()
            if line.startswith("REAL_ASSET_ACCEPTANCE ")
        ]
        if len(records) != 1:
            raise AssertionError(f"{mode} worker emitted no unique result: {completed.stdout}")
        results[mode] = records[0]["result"]
    ratio = results["superset"]["control_step_ms"] / results["single"]["control_step_ms"]
    multimodel_ratio = results["superset"]["control_step_ms"] / MULTIMODEL_BASELINE_MS
    _emit(
        "performance",
        {
            **results,
            "superset_to_single_ratio": ratio,
            "superset_to_flashdex_multimodel_ratio": multimodel_ratio,
            "flashdex_multimodel_ms": MULTIMODEL_BASELINE_MS,
        },
    )
    assert ratio <= 1.5, f"superset/single control-step ratio {ratio} exceeds 1.5"


def _performance_main() -> None:
    if len(sys.argv) != 3 or sys.argv[1] != "--performance-worker":
        raise SystemExit("use --performance-worker single|superset")
    value = os.environ.get("UNISIM_MJWARP_REAL_ASSET_CATALOG")
    if not value:
        raise SystemExit("UNISIM_MJWARP_REAL_ASSET_CATALOG is required")
    result = _performance_worker(_load_catalog(Path(value).resolve()), sys.argv[2])
    print(f"REAL_ASSET_ACCEPTANCE {json.dumps({'result': result}, sort_keys=True)}", flush=True)


if __name__ == "__main__":
    _performance_main()
