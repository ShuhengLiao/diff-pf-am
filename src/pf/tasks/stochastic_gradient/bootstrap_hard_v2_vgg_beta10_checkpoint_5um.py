"""Replay Stage V2-4K gradients and bootstrap the update-50 Adam checkpoint."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_50step_5um import (
    ADAM_EPSILON,
    BETA1,
    BETA2,
    CSV_FIELDS,
    adam_checkpoint_configuration,
    load_adam_checkpoint,
    save_adam_checkpoint,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_beta10_50step_5um import (
    BOUNDARY_BETA,
    EXPECTED_NORMALIZERS,
    LEARNING_RATE,
    N_UPDATES,
    POC_N_STEPS,
)


SIDECAR_FILENAME = "beta10_segment_0000_0050_raw.csv"
CHECKPOINT_FILENAME = "vgg_spatial_induction_beta10_latest.npz"


def read_csv_rows(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def enrich_old_segment_rows(rows, normalizers):
    scales = np.asarray(normalizers, dtype=np.float64)
    if len(rows) != N_UPDATES + 1:
        raise RuntimeError("old beta10 segment must contain 51 states")
    if [int(row["update"]) for row in rows] != list(range(N_UPDATES + 1)):
        raise RuntimeError("old beta10 segment updates must be exactly 0..50")
    enriched = []
    for source in rows:
        row = dict(source)
        update = int(source["update"])
        row.update(
            {
                "global_update": update,
                "segment_update": update,
                "boundary_beta": BOUNDARY_BETA,
                "style_loss_raw": float(source["normalized_style"]) * scales[0],
                "content_loss_raw": float(source["normalized_content"]) * scales[1],
                "boundary_mse_raw": float(source["normalized_boundary"]) * scales[2],
                "S0": scales[0],
                "C0": scales[1],
                "B0": scales[2],
            }
        )
        closure = (
            0.5 * float(row["style_loss_raw"]) / scales[0]
            + 0.5 * float(row["content_loss_raw"]) / scales[1]
            + float(row["boundary_mse_raw"]) / scales[2]
        )
        if not np.isclose(
            closure, float(source["image_loss"]), rtol=1.0e-12, atol=1.0e-12
        ):
            raise RuntimeError(f"raw objective closure failed at update {update}")
        enriched.append({field: row[field] for field in CSV_FIELDS})
    if enriched[-1]["gradient_qP"] != "":
        raise RuntimeError("old update 50 must be pure-hard without a gradient")
    return enriched


def replay_adam_history(rows, *, learning_rate=LEARNING_RATE):
    optimizer = optax.adam(
        learning_rate, b1=BETA1, b2=BETA2, eps=ADAM_EPSILON
    )
    q = jnp.zeros((2,), dtype=jnp.float32)
    optimizer_state = optimizer.init(q)
    maximum_error = 0.0
    for update, row in enumerate(rows[:-1]):
        expected = np.asarray((row["qP"], row["qv"]), dtype=np.float32)
        actual = np.asarray(jax.device_get(q), dtype=np.float32)
        maximum_error = max(
            maximum_error,
            float(np.max(np.abs(actual.astype(np.float64) - expected.astype(np.float64)))),
        )
        if not np.array_equal(actual, expected):
            raise RuntimeError(f"Adam replay q mismatch at update {update}")
        gradient = jnp.asarray(
            (float(row["gradient_qP"]), float(row["gradient_qv"])),
            dtype=jnp.float32,
        )
        updates, optimizer_state = optimizer.update(
            gradient, optimizer_state, q
        )
        q = optax.apply_updates(q, updates)
    expected_final = np.asarray(
        (rows[-1]["qP"], rows[-1]["qv"]), dtype=np.float32
    )
    actual_final = np.asarray(jax.device_get(q), dtype=np.float32)
    maximum_error = max(
        maximum_error,
        float(
            np.max(
                np.abs(
                    actual_final.astype(np.float64)
                    - expected_final.astype(np.float64)
                )
            )
        ),
    )
    if not np.array_equal(actual_final, expected_final):
        raise RuntimeError("Adam replay q mismatch at update 50")
    return q, optimizer_state, maximum_error


def bootstrap(source_csv, source_summary, output_dir):
    output = Path(output_dir).resolve()
    sidecar_path = output / "reports" / SIDECAR_FILENAME
    checkpoint_path = output / "checkpoints" / CHECKPOINT_FILENAME
    report_path = output / "reports" / "beta10_bootstrap_report.json"
    if any(path.exists() for path in (sidecar_path, checkpoint_path, report_path)):
        raise FileExistsError("refusing to overwrite bootstrap artifacts")
    rows = read_csv_rows(source_csv)
    with Path(source_summary).open(encoding="utf-8") as stream:
        summary = json.load(stream)
    normalizers = np.asarray(
        [
            summary["normalizers"]["S0"],
            summary["normalizers"]["C0"],
            summary["normalizers"]["B0"],
        ],
        dtype=np.float64,
    )
    if not np.allclose(
        normalizers, EXPECTED_NORMALIZERS, rtol=1.0e-5, atol=1.0e-6
    ):
        raise RuntimeError("old segment beta10 normalizers changed")
    if float(summary["configuration"]["boundary_beta"]) != BOUNDARY_BETA:
        raise RuntimeError("old segment is not beta10")
    enriched = enrich_old_segment_rows(rows, normalizers)
    q, optimizer_state, maximum_error = replay_adam_history(enriched)
    sidecar_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = sidecar_path.with_suffix(sidecar_path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(enriched)
    temporary.replace(sidecar_path)
    configuration = adam_checkpoint_configuration(
        n_steps=POC_N_STEPS,
        learning_rate=LEARNING_RATE,
        boundary_beta=BOUNDARY_BETA,
        normalizers=normalizers,
    )
    save_adam_checkpoint(
        checkpoint_path,
        q=q,
        previous_q=np.asarray(
            (enriched[-2]["qP"], enriched[-2]["qv"]), dtype=np.float32
        ),
        optimizer_state=optimizer_state,
        next_update=N_UPDATES,
        segment_start=N_UPDATES,
        history=[],
        best_image=None,
        best_boundary=None,
        refreshes={"image": [], "boundary": []},
        configuration=configuration,
        accumulated_seconds=0.0,
        resume_count=0,
        resume_reference=enriched[-1],
    )
    restored = load_adam_checkpoint(checkpoint_path, configuration)
    adam_state = optimizer_state[0]
    if not np.array_equal(restored["q"], np.asarray(jax.device_get(q))):
        raise RuntimeError("checkpoint q round-trip failed")
    if int(restored["optimizer_state"][0].count) != int(adam_state.count):
        raise RuntimeError("checkpoint Adam count round-trip failed")
    if not np.array_equal(
        restored["optimizer_state"][0].mu,
        np.asarray(jax.device_get(adam_state.mu)),
    ) or not np.array_equal(
        restored["optimizer_state"][0].nu,
        np.asarray(jax.device_get(adam_state.nu)),
    ):
        raise RuntimeError("checkpoint Adam moment round-trip failed")
    report = {
        "complete": True,
        "source_csv": str(Path(source_csv).resolve()),
        "source_summary": str(Path(source_summary).resolve()),
        "source_untouched": True,
        "backend": jax.default_backend(),
        "device": str(jax.devices()[0]),
        "maximum_q_replay_error": maximum_error,
        "checkpoint_roundtrip_exact": True,
        "q50": np.asarray(jax.device_get(q), dtype=np.float32).tolist(),
        "adam_count": int(adam_state.count),
        "adam_mu": np.asarray(jax.device_get(adam_state.mu), dtype=np.float32).tolist(),
        "adam_nu": np.asarray(jax.device_get(adam_state.nu), dtype=np.float32).tolist(),
        "normalizers": normalizers.tolist(),
        "sidecar": str(sidecar_path),
        "checkpoint": str(checkpoint_path),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_report = report_path.with_suffix(report_path.suffix + ".tmp")
    temporary_report.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary_report.replace(report_path)
    print(json.dumps({"event": "bootstrap_complete", **report}), flush=True)
    return report


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-csv", required=True)
    parser.add_argument("--source-summary", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def main():
    arguments = _parse_args()
    bootstrap(
        arguments.source_csv, arguments.source_summary, arguments.output_dir
    )


if __name__ == "__main__":
    main()
