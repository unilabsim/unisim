"""Wall-clock G1 rollout ablation on one EnJade run, excluding setup and warmup."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from unisim import create_backend
from unisim.scene import SceneCfg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-file", type=Path, required=True)
    parser.add_argument("--envs", type=int, default=16)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.envs, args.repeats) < 1 or args.steps < 16:
        parser.error("Use positive counts and at least 16 steps")

    import enjade
    import torch

    options = dict(
        num_envs=args.envs,
        sim_dt=1 / 240,
        enjade_fixed_base=False,
        enjade_base_position=(0, 0, 0.795),
        enjade_sweeps=5,
        enjade_solver_inner=10,
        enjade_kp=20.0,
        enjade_kd=1.0,
    )
    model = args.model_file.resolve()
    backend = create_backend(
        "enjade",
        SceneCfg(model_file=str(model)),
        **options,
        enjade_planes={"floor": enjade.PlaneCfg()},
    )
    try:
        with torch.inference_mode():
            results = measure(backend, args, torch)
        report = dict(
            model=str(model),
            sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
            sdk=enjade.__file__,
            seed=42,
            initial_qpos=backend.get_default_qpos().tolist(),
            tracked_links=["pelvis", "left_ankle_roll_link", "right_ankle_roll_link"],
            control="zero position targets",
            reset_worlds=max(1, args.envs // 8),
            gpu=torch.cuda.get_device_name(0),
            torch_version=torch.__version__,
            settings=options,
            steps=args.steps,
            repeats=args.repeats,
            results=results,
        )
        with args.output.open("x") as output:
            json.dump(report, output, indent=2)
    finally:
        backend.close()


def measure(b, args, torch):
    # Native calls bypass the adapter on this exact solver graph. Each case
    # adds one persistent binding. Nothing is unbound between timing windows.
    state = b.get_state_views()
    ctrl = torch.zeros_like(state["ctrl"])
    assert ctrl.shape == (args.envs, 29)
    q0, v0 = state["qpos"].clone(), state["qvel"].clone()
    rng = torch.Generator(device=ctrl.device).manual_seed(42)
    resets = {}
    for i in range(8, args.steps, 8):
        ids = torch.randperm(args.envs, generator=rng, device=ctrl.device)[: max(1, args.envs // 8)]
        mask = torch.zeros(args.envs, device=ctrl.device, dtype=torch.bool)
        mask[ids] = True
        q = q0.clone()
        q[:, 7:].uniform_(-0.005, 0.005, generator=rng)
        resets[i] = (mask, q, v0)

    reset_ms = []

    def rollout(case, contact_counts=None):
        for i in range(args.steps):
            if case == "native":
                # Identical zero action already resident after reset_default.
                if b._run.launch(1).result()["error"]:
                    raise RuntimeError("EnJade run failed")
            else:
                if case == "reset" and i in resets:
                    before = perf_counter()
                    b.set_state_tensor_mask(*resets[i])
                    reset_ms.append(1000 * (perf_counter() - before))
                b.step_tensor(ctrl)
                if contact_counts is not None:
                    contact_counts.append(int(contacts.count.sum()))

    results = {}
    reference = None
    contacts = None
    for case in ("native", "adapter", "tracked", "contact", "reset"):
        if case == "tracked":
            b.get_tracked_body_views(("pelvis", "left_ankle_roll_link", "right_ankle_roll_link"))
        if case == "contact":
            contacts = b.get_contact_wrench_views()
        counts = []
        samples = []
        for trial in range(args.repeats + 1):
            if trial == 1:
                reset_ms.clear()
            b.reset_default()
            torch.cuda.synchronize()
            start = perf_counter()
            rollout(case, counts if not trial and contacts is not None else None)
            torch.cuda.synchronize()
            elapsed = perf_counter() - start
            if trial:
                samples.append(elapsed * 1000 / args.steps)
            # Include native COM state in the check, since the native case
            # deliberately skips publication of packed floating-base views.
            final = [b._io.views[k] for k in ("qpos", "qvel")]
            final.extend(torch.from_dlpack(w.body_pose) for w in b._sim.worlds)
            packed = torch.cat([x.flatten() for x in final])
            assert torch.isfinite(packed).all()
            if reference is None:
                reference = packed.clone()
            if case != "reset":
                torch.testing.assert_close(packed, reference, atol=1e-5, rtol=1e-5)
            if contacts is not None:
                assert torch.isfinite(contacts.wrench_w).all()
                assert max(counts) > 0, "No contact during warmup"
        ms = median(samples)
        results[case] = dict(
            ms_per_batch=ms,
            world_steps_s=1000 * args.envs / ms,
            samples_ms=samples,
            warmup_contacts=counts,
            resets_per_trial=len(resets) if case == "reset" else 0,
            reset_ms=median(reset_ms) if reset_ms else None,
        )
        print(case, results[case], flush=True)
    return results


if __name__ == "__main__":
    main()
