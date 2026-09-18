"""Sequential 100D GP + EI on the frozen Recover forward model."""
import time


def optimize(ctx):
    import numpy as np
    import torch
    from botorch.acquisition.analytic import LogExpectedImprovement
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from botorch.models.transforms.outcome import Standardize
    from botorch.optim import optimize_acqf
    from gpytorch.mlls import ExactMarginalLogLikelihood
    from recover_walltime_common import check_budget, evaluate, initial_candidates

    torch.set_num_threads(4)
    torch.manual_seed(0)
    xs, ys = [], []
    for q in initial_candidates():
        ys.append(evaluate(ctx, q))
        xs.append(q.copy())
    bounds = torch.stack([torch.zeros(100), torch.ones(100)]).double()
    while True:
        check_budget(ctx)
        x = torch.tensor(np.asarray(xs), dtype=torch.double, device='cpu')
        y = torch.tensor(ys, dtype=torch.double, device='cpu').unsqueeze(-1)
        model = SingleTaskGP(x, y, outcome_transform=Standardize(m=1))
        fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
        check_budget(ctx)
        acq = LogExpectedImprovement(model, best_f=y.min(), maximize=False)
        q, _ = optimize_acqf(acq, bounds=bounds, q=1, num_restarts=5,
                             raw_samples=128, options={'maxiter': 200, 'batch_limit': 5})
        check_budget(ctx)
        candidate = q.detach().cpu().numpy().reshape(100).astype(np.float32)
        ys.append(evaluate(ctx, candidate))
        xs.append(candidate)


if __name__ == '__main__':
    started = time.monotonic()
    import os
    if 'RECOVER_STARTED_EPOCH' in os.environ:
        started -= max(0., time.time() - float(os.environ['RECOVER_STARTED_EPOCH']))
    from recover_walltime_common import execute
    execute('bo', started, optimize)
