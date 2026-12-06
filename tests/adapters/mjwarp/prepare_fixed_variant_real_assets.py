"""Build #597 canonical XML copies and a catalog from a sealed H2R suite.

Example::

    uv run --no-sync python tests/adapters/mjwarp/prepare_fixed_variant_real_assets.py \
      --suite /path/to/h2r_bench/runs/suites/261202-0516-h2r-v1-local50 \
      --output /tmp/unisim-issue-597

The sealed suite is read-only. Generated XML contains absolute asset paths and
is not intended for submission. Object roots are ordered by their sealed free
joints. Every combined-layout row has two free object slots and one slot-0
hinge; empty geometry subtrees are real fixed-variant dummy slots. Performance
copies retain the ARCTIC group's actual single-object layout. An independent
right-hand OakInk2 tongs comparison supplies nonzero spring evidence without
mixing robot layouts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from copy import deepcopy
from pathlib import Path

import mujoco
import numpy as np

from unisim.backend.mjwarp.variants import prepare_fixed_variants
from unisim.dr.types import FixedVariantLayout, FixedVariantPlan, ModelSourceDescriptor

ARCTIC_TASKS = (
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
OAK_TASK = "scene_04__A005++seq__5d49e661a8fd8b21f4e1__2023-04-25-20-21-13__st03"
RIGID_TASK = "seq_20230930_121"
SPRING_TASK = "scene_01__A005++seq__529d7c756240d5a9d5b3__2023-04-24-18-30-05__st06"
TASKS = (
    *(("arctic", task_id) for task_id in ARCTIC_TASKS),
    ("oakink2", OAK_TASK),
    ("taco", RIGID_TASK),
)
PARKED_QPOS = {
    "object_0_root": [20.0, 20.0, 20.0, 1.0, 0.0, 0.0, 0.0],
    "object_0_hinge": [0.0],
    "object_1_root": [23.0, 20.0, 20.0, 1.0, 0.0, 0.0, 0.0],
}


def _dummy_body(slot: int, *, root: bool) -> ET.Element:
    suffix = "" if root else "_part"
    body = ET.Element("body", name=f"object_{slot}{suffix}", gravcomp="1")
    if root:
        body.set("pos", f"{20 + 3 * slot} 20 20")
    epsilon = str(float(np.finfo(np.float32).eps))
    ET.SubElement(
        body,
        "inertial",
        pos="0 0 0",
        mass=epsilon,
        diaginertia=f"{epsilon} {epsilon} {epsilon}",
    )
    if root:
        ET.SubElement(body, "joint", name=f"object_{slot}_root", type="free")
    else:
        ET.SubElement(
            body,
            "joint",
            name=f"object_{slot}_hinge",
            type="hinge",
            axis="0 0 1",
            limited="true",
            range="-0.5 0.5",
        )
    return body


def _quat_multiply(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = first
    w2, x2, y2, z2 = second
    return np.asarray(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


def _rotate(quaternion: np.ndarray, vector: np.ndarray) -> np.ndarray:
    pure = np.concatenate(([0.0], vector))
    inverse = quaternion * np.asarray([1.0, -1.0, -1.0, -1.0])
    return _quat_multiply(_quat_multiply(quaternion, pure), inverse)[1:]


def _vector(value: str | None, default: tuple[float, ...]) -> np.ndarray:
    return np.asarray(default if value is None else [float(item) for item in value.split()])


def _bake_body_frame(body: ET.Element) -> None:
    position = _vector(body.get("pos"), (0.0, 0.0, 0.0))
    quaternion = _vector(body.get("quat"), (1.0, 0.0, 0.0, 0.0))
    if np.array_equal(position, np.zeros(3)) and np.array_equal(
        quaternion, np.asarray([1.0, 0.0, 0.0, 0.0])
    ):
        return
    for joint in body.findall("joint"):
        anchor = _vector(joint.get("pos"), (0.0, 0.0, 0.0))
        axis = _vector(joint.get("axis"), (0.0, 0.0, 1.0))
        joint.set("pos", " ".join(map(str, position + _rotate(quaternion, anchor))))
        joint.set("axis", " ".join(map(str, _rotate(quaternion, axis))))
    for inertial in body.findall("inertial"):
        center = _vector(inertial.get("pos"), (0.0, 0.0, 0.0))
        orientation = _vector(inertial.get("quat"), (1.0, 0.0, 0.0, 0.0))
        inertial.set("pos", " ".join(map(str, position + _rotate(quaternion, center))))
        inertial.set("quat", " ".join(map(str, _quat_multiply(quaternion, orientation))))
    for geom in body.findall("geom"):
        center = _vector(geom.get("pos"), (0.0, 0.0, 0.0))
        orientation = _vector(geom.get("quat"), (1.0, 0.0, 0.0, 0.0))
        geom.set("pos", " ".join(map(str, position + _rotate(quaternion, center))))
        geom.set("quat", " ".join(map(str, _quat_multiply(quaternion, orientation))))
    body.set("pos", "0 0 0")
    body.set("quat", "1 0 0 0")


def _rename_object(
    root: ET.Element,
    slot: int,
    hinge_body_name: str | None,
    mesh_assets: dict[str, ET.Element],
    renames: dict[str, str],
) -> tuple[str, str, dict[str, str]]:
    old_root = root.get("name", "")
    root_joint = next(joint for joint in root.findall("joint") if joint.get("type") == "free")
    old_root_joint = root_joint.get("name", "")
    root.set("name", f"object_{slot}")
    root.set("pos", f"{20 + 3 * slot} 20 20")
    root.set("quat", "1 0 0 0")
    root_joint.set("name", f"object_{slot}_root")
    renames[old_root] = root.get("name", "")
    part = None
    if hinge_body_name is not None:
        part = next(body for body in root.findall("body") if body.get("name") == hinge_body_name)
        _bake_body_frame(part)
        renames[hinge_body_name] = f"object_{slot}_part"
        part.set("name", f"object_{slot}_part")
    elif slot == 0:
        part = _dummy_body(slot, root=False)
        root.append(part)
    old_hinge = ""
    hinge_map = {}
    if part is not None:
        hinge = next(joint for joint in part.findall("joint") if joint.get("type") != "free")
        old_hinge = hinge.get("name", "")
        hinge.set("name", f"object_{slot}_hinge")
        if hinge_body_name is not None:
            hinge_map = {f"object_{slot}_hinge": old_hinge}

    owners = [(root, False)] if part is None else [(root, False), (part, True)]
    for owner, is_part in owners:
        counters = {"visual": 0, "collision": 0}
        prefix = f"object_{slot}{'_part' if is_part else ''}"
        for geom in owner.findall("geom"):
            kind = (
                "visual"
                if geom.get("contype") == "0" and geom.get("conaffinity") == "0"
                else "collision"
            )
            ordinal = counters[kind]
            counters[kind] += 1
            suffix = "visual" if kind == "visual" else f"collision_{ordinal}"
            name = f"{prefix}_{suffix}"
            old_mesh = geom.get("mesh")
            if old_mesh:
                mesh_assets[old_mesh].set("name", name)
                geom.set("mesh", name)
            geom.set("name", name)
    return old_root_joint, old_hinge, hinge_map


def _normalize(
    scene: Path,
    destination: Path,
    *,
    slot_count: int,
) -> tuple[list[dict], dict[str, int]]:
    model = mujoco.MjModel.from_xml_path(str(scene))
    free_bodies = [
        (model.joint(joint).name, model.body(int(model.jnt_bodyid[joint])).name)
        for joint in range(int(model.njnt))
        if model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE
        and model.body(int(model.jnt_bodyid[joint])).name.startswith("object_")
    ]
    if len(free_bodies) > slot_count:
        raise ValueError(
            f"{scene} has {len(free_bodies)} free objects, expected at most {slot_count}"
        )
    hinge_bodies = {
        model.body(int(model.body_parentid[int(model.jnt_bodyid[joint])])).name: model.body(
            int(model.jnt_bodyid[joint])
        ).name
        for joint in range(int(model.njnt))
        if model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_HINGE
        and model.joint(joint).name.startswith("object_")
    }
    tree = ET.parse(scene)
    root_element = tree.getroot()
    world = root_element.find("worldbody")
    assets = root_element.find("asset")
    if world is None or assets is None:
        raise ValueError(f"{scene} has no worldbody/asset")
    mesh_assets = {mesh.get("name", ""): mesh for mesh in assets.findall("mesh")}
    for mesh in mesh_assets.values():
        file = mesh.get("file")
        if file:
            mesh.set("file", str((scene.parent / file).resolve()))
    for key in root_element.findall("keyframe"):
        root_element.remove(key)

    renames: dict[str, str] = {}
    objects = []
    old_roots = []
    for slot, (old_root_joint, old_root_body) in enumerate(free_bodies):
        body = next(body for body in world.findall("body") if body.get("name") == old_root_body)
        old_roots.append(body)
        _, old_hinge, hinge_map = _rename_object(
            body,
            slot,
            hinge_bodies.get(old_root_body),
            mesh_assets,
            renames,
        )
        objects.append(
            {
                "slot": f"object_{slot}",
                "normalized_root": f"object_{slot}_root",
                "sealed_root": old_root_joint,
                "normalized_hinges": hinge_map,
            }
        )
        if old_hinge:
            renames[old_hinge] = f"object_{slot}_hinge"
    for slot in range(len(free_bodies), slot_count):
        dummy = _dummy_body(slot, root=True)
        if slot == 0:
            dummy.append(_dummy_body(slot, root=False))
        first_robot = next(
            body for body in world.findall("body") if not body.get("name", "").startswith("object_")
        )
        world.insert(list(world).index(first_robot), dummy)
    used_geom_names = {geom.get("name") for geom in world.iter("geom") if geom.get("name")}
    for geom in world.iter("geom"):
        if not geom.get("name"):
            mesh = geom.get("mesh")
            base = f"{mesh}_geom" if mesh else "unnamed_robot_geom"
            name = base
            ordinal = 1
            while name in used_geom_names:
                name = f"{base}_{ordinal}"
                ordinal += 1
            geom.set("name", name)
            used_geom_names.add(name)
    contact = root_element.find("contact")
    if contact is None:
        contact = ET.SubElement(root_element, "contact")
        actuator = root_element.find("actuator")
        if actuator is not None:
            root_element.remove(contact)
            root_element.insert(list(root_element).index(actuator), contact)
    for exclusion in list(contact.findall("exclude")):
        if exclusion.get("body1", "").startswith("object_") or exclusion.get(
            "body2", ""
        ).startswith("object_"):
            contact.remove(exclusion)
    exclusion = ET.Element("exclude", body1="object_0", body2="object_0_part")
    contact.insert(0, exclusion)
    for exclusion in contact.findall("exclude"):
        for field in ("body1", "body2"):
            old = exclusion.get(field, "")
            if old in renames:
                exclusion.set(field, renames[old])
    ET.indent(tree, space="  ")
    destination.parent.mkdir(parents=True, exist_ok=True)
    tree.write(destination, encoding="unicode", xml_declaration=False)
    compiled = mujoco.MjModel.from_xml_path(str(destination))
    dimensions = {"nq": int(compiled.nq), "nv": int(compiled.nv), "ngeom": int(compiled.ngeom)}
    return objects, dimensions


def _union_layout(base: Path, sources: list[Path], destination: Path) -> None:
    tree = ET.parse(base)
    world = tree.getroot().find("worldbody")
    assets = tree.getroot().find("asset")
    assert world is not None and assets is not None
    target_bodies = {body.get("name"): body for body in world.iter("body")}
    target_geoms = {geom.get("name") for geom in world.iter("geom")}
    target_meshes = {mesh.get("name") for mesh in assets.findall("mesh")}
    for source in sources:
        source_root = ET.parse(source).getroot()
        source_world = source_root.find("worldbody")
        source_assets = source_root.find("asset")
        assert source_world is not None and source_assets is not None
        source_meshes = {mesh.get("name"): mesh for mesh in source_assets.findall("mesh")}
        for body in source_world.iter("body"):
            name = body.get("name", "")
            if not name.startswith("object_"):
                continue
            target_body = target_bodies[name]
            for geom in body.findall("geom"):
                geom_name = geom.get("name", "")
                if geom_name in target_geoms:
                    continue
                target_body.append(deepcopy(geom))
                target_geoms.add(geom_name)
                mesh_name = geom.get("mesh")
                if mesh_name and mesh_name not in target_meshes:
                    assets.append(deepcopy(source_meshes[mesh_name]))
                    target_meshes.add(mesh_name)
    ET.indent(tree, space="  ")
    tree.write(destination, encoding="unicode", xml_declaration=False)
    mujoco.MjModel.from_xml_path(str(destination))


def _validate_plan(canonical: Path, paths: list[Path], layout: FixedVariantLayout) -> None:
    sources = (canonical, *paths)
    plan = FixedVariantPlan(
        assignment=np.arange(1, len(sources), dtype=np.int32),
        variants=tuple(ModelSourceDescriptor(str(path)) for path in sources),
        layout=layout,
    )
    prepare_fixed_variants(plan, sim_dt=1.0 / 240.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    suite = args.suite.resolve()
    output = args.output.resolve()
    tasks = []
    combined_paths = []
    performance_paths = []
    for dataset, task_id in TASKS:
        sealed = suite / "tasks" / dataset / task_id / "sharpa_wave" / "scene.xml"
        metadata = json.loads((sealed.parent / "task.json").read_text())
        portable = sealed.read_text()
        for kind in ("demo", "robot"):
            portable = portable.replace(f'file="{metadata[kind]["path"]}/', f'file="{kind}/')
        digest = hashlib.sha256(portable.encode()).hexdigest()
        compiled_digest = hashlib.sha256((sealed.parent / "compiled.json").read_bytes()).hexdigest()
        if digest != metadata["scene_sha256"] or compiled_digest != metadata["compiled_sha256"]:
            raise ValueError(f"sealed scene hash mismatch for {dataset}/{task_id}")
        if metadata["robot"]["path"] != "../../../../robots/sharpa_wave-left-right":
            raise ValueError(f"{dataset}/{task_id} does not use the shared left-right robot")
        combined = output / "combined" / dataset / f"{task_id}.xml"
        objects, dimensions = _normalize(sealed, combined, slot_count=2)
        combined_paths.append(combined)
        entry = {
            "id": task_id,
            "dataset": dataset,
            "kind": "composite"
            if dataset == "oakink2"
            else "articulated"
            if dataset == "arctic"
            else "rigid",
            "roles": [],
            "normalized_model": str(combined),
            "sealed_model": str(sealed),
            "objects": objects,
            "dimensions": dimensions,
        }
        if dataset == "arctic":
            performance = output / "performance" / f"{task_id}.xml"
            _normalize(sealed, performance, slot_count=1)
            performance_paths.append(performance)
            entry["performance_normalized_model"] = str(performance)
        tasks.append(entry)
    combined_canonical = output / "combined" / "layout.xml"
    performance_canonical = output / "performance" / "layout.xml"
    _union_layout(combined_paths[-2], combined_paths, combined_canonical)
    _union_layout(performance_paths[0], performance_paths, performance_canonical)
    _validate_plan(combined_canonical, combined_paths, FixedVariantLayout.UNIFORM_PUBLIC_LAYOUT)
    _validate_plan(
        performance_canonical, performance_paths, FixedVariantLayout.UNIFORM_PUBLIC_LAYOUT
    )
    spring_sealed = suite / "tasks" / "oakink2" / SPRING_TASK / "sharpa_wave" / "scene.xml"
    spring_metadata = json.loads((spring_sealed.parent / "task.json").read_text())
    spring_portable = spring_sealed.read_text()
    for kind in ("demo", "robot"):
        spring_portable = spring_portable.replace(
            f'file="{spring_metadata[kind]["path"]}/', f'file="{kind}/'
        )
    spring_digest = hashlib.sha256(spring_portable.encode()).hexdigest()
    spring_compiled_digest = hashlib.sha256(
        (spring_sealed.parent / "compiled.json").read_bytes()
    ).hexdigest()
    if (
        spring_digest != spring_metadata["scene_sha256"]
        or spring_compiled_digest != spring_metadata["compiled_sha256"]
    ):
        raise ValueError("sealed scene hash mismatch for the spring OakInk2 task")
    if spring_metadata["robot"]["path"] != "../../../../robots/sharpa_wave-right":
        raise ValueError("spring OakInk2 task must use the independent right-hand robot")
    spring_normalized = output / "spring" / f"{SPRING_TASK}.xml"
    spring_objects, spring_dimensions = _normalize(spring_sealed, spring_normalized, slot_count=2)
    spring_canonical = output / "spring" / "layout.xml"
    _union_layout(spring_normalized, [spring_normalized], spring_canonical)
    _validate_plan(spring_canonical, [spring_normalized], FixedVariantLayout.UNIFORM_PUBLIC_LAYOUT)
    spring_task = {
        "id": SPRING_TASK,
        "dataset": "oakink2",
        "kind": "composite",
        "roles": ["spring_oakink2"],
        "normalized_model": str(spring_normalized),
        "sealed_model": str(spring_sealed),
        "objects": spring_objects,
        "dimensions": spring_dimensions,
    }
    for task in tasks:
        if task["id"] == "s01-mixer_use_01":
            task["roles"] = ["parity_arctic", "lazy_articulated"]
        elif task["id"] == OAK_TASK:
            task["roles"] = ["parity_oakink2"]
        elif task["id"] == RIGID_TASK:
            task["roles"] = ["lazy_rigid"]
    catalog = {
        "schema_version": 1,
        "sim_dt": 1.0 / 240.0,
        "control_decimation": 4,
        "steps": 960,
        "nconmax": 384,
        "njmax": 1536,
        "canonical_task": "s01-box_use_01",
        "canonical_model": str(combined_canonical),
        "performance_canonical_model": str(performance_canonical),
        "spring_task": spring_task,
        "spring_canonical_model": str(spring_canonical),
        "performance_tasks": list(ARCTIC_TASKS),
        "parked_qpos": PARKED_QPOS,
        "source_suite": str(suite),
        "tasks": tasks,
    }
    output.mkdir(parents=True, exist_ok=True)
    path = output / "catalog.json"
    path.write_text(json.dumps(catalog, indent=2) + "\n")
    print(path)


if __name__ == "__main__":
    main()
