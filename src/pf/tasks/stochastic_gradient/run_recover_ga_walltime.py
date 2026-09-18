"""Real-valued, single-objective GA on the frozen 100D Recover model."""
import time


def optimize(ctx):
    from pymoo.algorithms.soo.nonconvex.ga import GA
    from pymoo.core.problem import Problem
    from pymoo.core.termination import NoTermination
    from recover_walltime_common import check_budget, evaluate, initial_candidates

    problem = Problem(n_var=100, n_obj=1, xl=0., xu=1.)
    algorithm = GA(pop_size=20, n_offsprings=20, sampling=initial_candidates())
    algorithm.setup(problem, seed=0, termination=NoTermination(), verbose=False)
    while True:
        check_budget(ctx)
        candidates = algorithm.ask()
        for individual in candidates:
            individual.set('F', [evaluate(ctx, individual.X)])
            individual.evaluated.add('F')
        algorithm.tell(infills=candidates)


if __name__ == '__main__':
    started = time.monotonic()
    import os
    if 'RECOVER_STARTED_EPOCH' in os.environ:
        started -= max(0., time.time() - float(os.environ['RECOVER_STARTED_EPOCH']))
    from recover_walltime_common import execute
    execute('ga', started, optimize)
