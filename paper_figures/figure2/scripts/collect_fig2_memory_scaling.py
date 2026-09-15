"""Count rematerialization residuals and check three small GPU executions."""
import json
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np

from fig2_collect_common import load_physics, parser, write_csv, write_json
from fig2_production import MemorySampler, gpu_info


def residual_bytes(entries):
    # Closed-over constants are shared by the scan, not stored once per step.
    return sum(int(np.prod(aval.shape))*np.dtype(aval.dtype).itemsize
               for aval, source in entries if "constant" not in source)


def schedule_bytes(n, level, state_bytes, tape_bytes):
    """Peak simultaneously retained residuals across the reverse scan phases."""
    if level in (1, 2):
        chunks, tail = divmod(n, 320)
        inner_slots = max(320 if chunks else 0, tail)
        return chunks*state_bytes + inner_slots*(tape_bytes if level == 1 else state_bytes)
    blocks, remainder = divmod(n, 2048)
    chunks, tail = divmod(remainder, 32)
    slots = max(blocks+chunks+tail,
                blocks+chunks+32 if chunks else 0,
                blocks+64+32 if blocks else 0)
    return slots*state_bytes


def write_estimate_table(metadata, output_dir):
    """Regenerate plotting data offline from the retained calibration metadata."""
    grid = sorted(set(list(range(32, 20001, 128)) + [8, 128, 512, 2048, 14167, 20000]))
    data = [dict(steps=n, level=level,
                 estimated_memory_gb=(metadata["fixed_bytes"] + schedule_bytes(
                     n, level, metadata["state_bytes"], metadata["step_tape_bytes"]))/1e9,
                 gpu_memory_limit_gb=metadata["gpu_memory_limit_gb"],
                 production_steps=metadata["production_steps"])
            for level in (1, 2, 3) for n in grid]
    write_csv(Path(output_dir) / "fig2b_level_memory_scaling.csv", data)


def worker(args):
    import jax
    import jax.numpy as jnp
    from jax._src.ad_checkpoint import saved_residuals
    problem, parameters, solver = load_physics(args)
    power = jnp.full((134,), 150., dtype=jnp.float32)
    sizes = {}

    def inspect_step(step, initial, n_steps, **kwargs):
        sizes["state_bytes"] = residual_bytes(saved_residuals(jax.checkpoint(step), initial, jnp.int32(0)))
        sizes["step_tape_bytes"] = residual_bytes(saved_residuals(step, initial, jnp.int32(0)))
        sizes["carry_bytes"] = sum(np.asarray(x).nbytes for x in jax.tree_util.tree_leaves(initial))
        return initial

    common = dict(capacity=16, backward_kind="time_only", q_occ_max=.1,
                  pf_integrator="custom_vjp", fixed_pf_parameters=parameters,
                  remat_chunk_steps=320, remat_inner_steps=32, remat_chunks_per_block=64)
    with patch.object(solver, "_three_level_rematerialized_scan", inspect_step):
        solver.make_hard_v2_backward_forward(problem, n_steps=1, remat_mode="three_level", **common)(power, parameters)
    forward = solver.make_hard_v2_backward_forward(
        problem, n_steps=args.steps, remat_mode={1:"one_level", 2:"two_level", 3:"three_level"}[args.level], **common)

    def objective(p):
        result = forward(p, parameters)
        return jnp.mean(result["eta"]**2)

    compiled = jax.jit(jax.value_and_grad(objective)).lower(power).compile()
    memory = compiled.memory_analysis()
    planned_bytes = memory.temp_size_in_bytes+memory.argument_size_in_bytes+memory.output_size_in_bytes-memory.alias_size_in_bytes
    if planned_bytes > gpu_info(args.gpu)["total_gb"]*1e9:
        write_json(args.output_dir / f"sanity_l{args.level}.json", dict(
            status="stopped_compiled_memory_exceeds_device", level=args.level,
            steps=args.steps, compiled_buffer_bytes=planned_bytes, **sizes))
        raise RuntimeError("STOP: compiled allocation exceeds physical GPU capacity")
    sampler = MemorySampler(args.gpu)
    sampler.start()
    started = time.perf_counter()
    try:
        loss, grad = jax.block_until_ready(compiled(power))
        seconds = time.perf_counter()-started
    finally:
        measured = sampler.stop()
    assert np.isfinite(loss) and np.isfinite(grad).all()
    record = dict(level=args.level, steps=args.steps, measured_peak_gb=measured,
                  seconds=seconds, **sizes,
                  compiled_buffer_bytes=memory.temp_size_in_bytes+memory.argument_size_in_bytes+
                      memory.output_size_in_bytes-memory.alias_size_in_bytes,
                  objective="mean(full-domain eta squared); production physics and checkpoint schedule")
    write_json(args.output_dir / f"sanity_l{args.level}.json", record)
    print(json.dumps(record), flush=True)


def main():
    cli = parser(__doc__)
    for action in cli._actions:
        if action.dest == "frozen":
            action.required = False
    cli.add_argument("--reuse-metadata", type=Path,
                     help="Regenerate estimates offline; do not run any GPU check")
    cli.add_argument("--level", type=int)
    cli.add_argument("--steps", type=int)
    args = cli.parse_args()
    args.output_dir = args.output_dir.resolve()
    if args.reuse_metadata:
        write_estimate_table(json.loads(args.reuse_metadata.read_text()), args.output_dir)
        return
    if args.frozen is None:
        cli.error("--frozen is required for GPU collection")
    args.frozen = args.frozen.resolve()
    if args.level:
        worker(args)
        return
    args.output_dir.mkdir(parents=True, exist_ok=False)
    gpu = gpu_info(args.gpu)
    checks = []
    for level, steps in ((2, 128), (1, 8), (3, 2048)):
        subprocess.run([sys.executable, str(Path(__file__).resolve()),
                        "--frozen", str(args.frozen), "--output-dir", str(args.output_dir),
                        "--gpu", str(args.gpu), "--level", str(level), "--steps", str(steps)], check=True)
        checks.append(json.loads((args.output_dir / f"sanity_l{level}.json").read_text()))
    state_bytes, tape_bytes = checks[0]["state_bytes"], checks[0]["step_tape_bytes"]
    assert all(c["state_bytes"] == state_bytes and c["step_tape_bytes"] == tape_bytes for c in checks)
    calibration = checks[0]
    fixed_bytes = max(0., calibration["measured_peak_gb"]*1e9 - schedule_bytes(128, 2, state_bytes, tape_bytes))
    for check in checks:
        estimate = (fixed_bytes + schedule_bytes(check["steps"], check["level"], state_bytes, tape_bytes))/1e9
        check.update(estimated_memory_gb=estimate, estimate_over_measured=estimate/check["measured_peak_gb"],
                     used_for_fixed_overhead_calibration=check["level"] == 2)
    grid = sorted(set(list(range(32, 20001, 128)) + [8, 128, 512, 2048, 14167, 20000]))
    data = [dict(steps=n, level=level, estimated_memory_gb=(fixed_bytes+schedule_bytes(n, level, state_bytes, tape_bytes))/1e9,
                 gpu_memory_limit_gb=gpu["total_gb"], production_steps=14167)
            for level in (1, 2, 3) for n in grid]
    write_csv(args.output_dir / "fig2b_level_memory_scaling.csv", data)
    write_json(args.output_dir / "fig2b_memory_metadata.json", dict(
        method="maximum concurrently retained residual bytes across actual nested reverse-scan phases, including remainders; common overhead calibrated at Level 2 / 128 steps",
        state_bytes=state_bytes, step_tape_bytes=tape_bytes, fixed_bytes=fixed_bytes,
        gpu=gpu, gpu_memory_limit_gb=gpu["total_gb"], production_steps=14167,
        sanity_checks=checks, precision="float32",
        limitations="Conservative schedule allocation estimate, not an exact XLA liveness or compilation-peak prediction. Sanity workload uses a full-field scalar reduction, not WD."))


if __name__ == "__main__":
    main()
