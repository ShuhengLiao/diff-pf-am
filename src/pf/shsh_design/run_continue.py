"""Continue one SHSH case, restoring optimizer state when available."""

import argparse
import json
from pathlib import Path

import numpy as np

from src.pf.shsh_design import config


def _normalization_metadata(report_path):
    with Path(report_path).open(encoding="utf-8") as stream:
        report = json.load(stream)
    scales = report["loss_normalization_scales"]
    return (
        np.asarray(
            (
                scales["correlations"],
                scales["variogram"],
                scales["variation"],
            ),
            dtype=np.float32,
        ),
        float(report.get("reference_initial_loss", report["initial_loss"])),
    )


def run(
    output_directory,
    checkpoint_path,
    normalization_report,
    candidate_seed,
    iterations,
):
    from src.pf.shsh_design.optimize import (
        load_training_checkpoint,
        run_stage,
    )
    from src.pf.shsh_design.problem import build_forward_problem
    from src.pf.shsh_design.workflow import prepare_target

    target = prepare_target()
    candidate = (
        target.problem
        if candidate_seed == target.problem.seed
        else build_forward_problem(candidate_seed)
    )
    parameters, optimizer_state, checkpoint_metadata = (
        load_training_checkpoint(checkpoint_path)
    )
    scales, reference_initial_loss = _normalization_metadata(
        normalization_report
    )
    stage_name = (
        "same_init_continue"
        if candidate_seed == target.problem.seed
        else "different_init_continue"
    )
    result = run_stage(
        stage_name=stage_name,
        target_problem=target.problem,
        candidate_problem=candidate,
        parameters=parameters,
        output_directory=output_directory,
        iterations=iterations,
        roi=target.roi,
        target_eta=target.eta,
        target_descriptor=target.descriptor,
        warm_start_source=checkpoint_path,
        fixed_normalization_scales=scales,
        reference_initial_loss=reference_initial_loss,
        initial_optimizer_state=optimizer_state,
    )

    report_path = Path(output_directory) / "reports" / "report.json"
    with report_path.open(encoding="utf-8") as stream:
        report = json.load(stream)
    report["continuation"] = {
        "parent_checkpoint": str(checkpoint_path),
        "parent_iteration": checkpoint_metadata["iteration"],
        "parent_loss": checkpoint_metadata["loss"],
        "parent_checkpoint_version": checkpoint_metadata[
            "checkpoint_version"
        ],
        "normalization_report": str(normalization_report),
        "normalization_scales_reused": True,
        "optimizer_state_restored": checkpoint_metadata[
            "optimizer_state_available"
        ],
    }
    with report_path.open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    result["report"] = report
    print(json.dumps({"continuation": report["continuation"]}, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--normalization-report",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--candidate-seed",
        type=int,
        choices=(1, 2),
        required=True,
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=config.DEFAULT_ITERATIONS,
    )
    options = parser.parse_args()
    run(
        options.output_dir,
        options.checkpoint,
        options.normalization_report,
        options.candidate_seed,
        options.iterations,
    )


if __name__ == "__main__":
    main()
