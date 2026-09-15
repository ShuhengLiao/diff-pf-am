"""Small shared I/O and frozen-physics loader for figure-local diagnostics."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--frozen", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--observation-module", type=Path)
    return p


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_csv(path, data):
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def load_physics(args):
    args.frozen = args.frozen.resolve()
    args.output_dir = args.output_dir.resolve()
    production = args.frozen / "production"
    config = json.loads((args.frozen / "output/reports/config.json").read_text())
    assert config["production_commit"] == "0eae814db3faeea490a4376ce3c4ad75a6bd2715"
    os.chdir(production)
    sys.path.insert(0, str(production))
    import jax
    from src.pf.tasks.stochastic_gradient.run_hard_v2_fixed_bbox_different_init_50step_2um import build_different_init_problems
    from src.pf.tasks.stochastic_gradient import diagnose_600w200w_wd_forward_2um as reference
    from src.pf.gaussian_nucleation.hard_v2 import backward_solver
    assert Path(backward_solver.__file__).resolve().is_relative_to(production)
    assert not jax.config.jax_enable_x64 and jax.devices()[0].platform == "gpu"
    candidate, _, provenance = build_different_init_problems(args.frozen / "inputs/seed2_raster.tesr")
    problem, _, _ = reference.build_forward(candidate)
    parameters = problem["parameters"]._replace(mean_undercooling_K=8., std_undercooling_K=4.)
    return problem, parameters, backward_solver


def fixed_directions(size, count, seed):
    rng = np.random.default_rng(seed)
    result = rng.normal(size=(count, size))
    return result / np.linalg.norm(result, axis=1, keepdims=True)


def derivative_metrics(fd, ad):
    fd, ad = np.asarray(fd, float), np.asarray(ad, float)
    assert np.isfinite(fd).all() and np.isfinite(ad).all()
    comparable = (fd != 0) & (ad != 0)
    agreed = int(np.sum(np.sign(fd[comparable]) == np.sign(ad[comparable])))
    n = int(comparable.sum())
    denominator = np.linalg.norm(fd)*np.linalg.norm(ad)
    return dict(sign_agree_count=agreed, comparable_nonzero_count=n,
                sign_agreement=agreed/n if n else None,
                fd_zero_only_count=int(np.sum((fd == 0) & (ad != 0))),
                ad_zero_only_count=int(np.sum((ad == 0) & (fd != 0))),
                both_zero_count=int(np.sum((ad == 0) & (fd == 0))),
                cosine_similarity=float(fd@ad/denominator) if denominator else None,
                fd_l2=float(np.linalg.norm(fd)), ad_l2=float(np.linalg.norm(ad)))
