"""Native NLopt MMA from Mirror d1; trial and model callbacks remain distinct."""
import json
import numpy as np

from mirror_d1_evaluator import (EvaluationBudgetReached, NoPhysicalDisplacement,
                                  production_evaluator, write_csv)


OPTIONS = dict(inner_gradients=0, always_improve=1, inner_maxeval=0)


def solve_mma(evaluator):
    import nlopt

    q0 = evaluator.points[0]['q']
    opt = nlopt.opt(nlopt.LD_MMA, q0.size)
    opt.set_lower_bounds(np.zeros(q0.size))
    opt.set_upper_bounds(np.ones(q0.size))
    for key, value in OPTIONS.items():
        opt.set_param(key, value)
    models = [dict(model_update=0, native_evals=0, **evaluator.describe(q0))]
    initial_request = True
    stop_reason = None

    def objective(q, gradient):
        nonlocal initial_request, stop_reason
        try:
            if not gradient.size:
                return evaluator.value(q)
            value, g = evaluator.value_and_grad(q)
            gradient[:] = g
            if initial_request:
                np.testing.assert_array_equal(np.asarray(q, np.float32), q0)
                initial_request = False
            else:
                current = evaluator.points[models[-1]['point_id']]['q']
                if np.array_equal(np.asarray(q, np.float32), current):
                    raise NoPhysicalDisplacement('FP32 no physical displacement')
                # In 2.11.0 with no nonlinear constraints, a normally returning
                # gradient refresh is followed directly by the model copy.
                # Never force-stop here after finishing the fifth gradient.
                row = dict(model_update=len(models), native_evals=opt.get_numevals(),
                           **evaluator.describe(q))
                models.append(row)
                if evaluator.output:
                    write_csv(evaluator.output/'models.csv', models)
                print(json.dumps(dict(stage='mma_model', **row)), flush=True)
            return value
        except (EvaluationBudgetReached, NoPhysicalDisplacement) as exc:
            stop_reason = str(exc)
            raise nlopt.ForcedStop(stop_reason) from exc

    opt.set_min_objective(objective)
    evaluator.metadata.update(optimizer='NLopt MMA', nlopt_version=nlopt.__version__,
                              optimizer_options=OPTIONS)
    failure = None
    try:
        result = opt.optimize(q0.astype(np.float64))
        np.testing.assert_array_equal(np.asarray(result, np.float32),
                                      evaluator.points[models[-1]['point_id']]['q'])
        reason = 'native_termination'
    except nlopt.ForcedStop:
        reason = stop_reason or 'native_forced_stop'
    except nlopt.RoundoffLimited:
        reason = 'native_roundoff_limited'
    except Exception as exc:
        reason = f'execution_failure: {type(exc).__name__}: {exc}'
        failure = exc
    native = dict(reason=opt.last_optimize_result(), evaluations=opt.get_numevals(),
                  last_optimum_value=opt.last_optimum_value())
    summary = evaluator.finish(models, reason, native)
    if failure is not None:
        raise failure
    return summary, models


if __name__ == '__main__':
    solve_mma(production_evaluator())
