"""Native PETSc TAO BQNLS and the paper line-search settings."""
import json
import tempfile
from pathlib import Path
import numpy as np
from core.evaluator import EvaluationBudgetReached, NoPhysicalDisplacement
from utils.io import write_json, write_csv

OPTIONS = dict(tao_bnk_max_cg_its=0, tao_ls_type='armijo', tao_ls_max_funcs=10,
    tao_ls_armijo_memory_size=5, tao_ls_armijo_reference_policy=1,
    tao_ls_armijo_replacement_policy=1, tao_ls_armijo_beta=.5,
    tao_ls_armijo_sigma=1e-4, tao_ls_armijo_alpha=1.,
    tao_ls_armijo_nondescending=False)


def require_petsc():
    try:
        from petsc4py import PETSc
    except ImportError as exc:
        raise RuntimeError("This experiment requires PETSc and petsc4py 3.25.5. "
                           "Install with uv sync --locked --extra tao. A C compiler, make, BLAS and LAPACK are required.") from exc
    if PETSc.Sys.getVersion() != (3, 25, 5):
        raise RuntimeError("Paper TAO settings were verified with PETSc 3.25.5")
    return PETSc


def solve_tao(evaluator, max_updates=None, on_model=None, lmvm_history_size=None,
              initial_line_search_step=None, before_evaluate=None, variable_bounds=None):
    PETSc = require_petsc()

    q0 = evaluator.points[0]['q']
    x = PETSc.Vec().createWithArray(q0.astype(np.float64), comm=PETSc.COMM_SELF)
    lower, upper, gradient = x.duplicate(), x.duplicate(), x.duplicate()
    lower.set(0.)
    upper.set(1.)
    if variable_bounds is not None:
        lower.getArray()[:] = variable_bounds[0]
        upper.getArray()[:] = variable_bounds[1]
    tao = PETSc.TAO().create(comm=PETSc.COMM_SELF)
    tao.setType('bqnls')
    tao.setSolution(x)
    tao.setVariableBounds((lower, upper))

    def objective(t, point):
        if before_evaluate is not None:
            before_evaluate(t, point, False)
        return evaluator.value(point.getArray(readonly=True))

    def grad(t, point, output):
        if before_evaluate is not None:
            before_evaluate(t, point, True)
        _, g = evaluator.value_and_grad(point.getArray(readonly=True))
        output.getArray()[:] = g

    def objective_gradient(t, point, output):
        if before_evaluate is not None:
            before_evaluate(t, point, True)
        value, g = evaluator.value_and_grad(point.getArray(readonly=True))
        output.getArray()[:] = g
        return value

    tao.setObjective(objective)
    tao.setGradient(grad, gradient)
    tao.setObjectiveGradient(objective_gradient, gradient)
    for key, value in OPTIONS.items():
        PETSc.Options()[key] = value
    history_key = 'tao_bqnls_mat_lmvm_hist_size'
    previous_history = (PETSc.Options().getString(history_key)
                        if PETSc.Options().hasName(history_key) else None)
    if lmvm_history_size is not None:
        assert lmvm_history_size in (1, 2, 3)
        PETSc.Options()[history_key] = lmvm_history_size
    tao.setFromOptions()
    if initial_line_search_step is not None:
        tao.getLineSearch().setInitialStepLength(initial_line_search_step)
    if max_updates is not None:
        tao.setMaximumIterations(max_updates)
    models = []

    def save_view(obj, name):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'view.txt'
            viewer = PETSc.Viewer().createASCII(str(path), comm=PETSc.COMM_SELF)
            obj.view(viewer)
            viewer.destroy()
            value = path.read_text()
        if evaluator.output and name is not None:
            (evaluator.output/name).write_text(value)
        return value

    import petsc4py
    configured = PETSc.Options().getAll()
    matrix = tao.getLMVMMat()
    snapshot = dict(petsc_version=list(PETSc.Sys.getVersion()),
        petsc4py_version=petsc4py.__version__, tao_type=tao.getType(),
        variable_bounds=dict(lower=float(lower.getArray()[0]), upper=float(upper.getArray()[0])),
        control_dimension=int(q0.size), max_updates=max_updates,
        native_max_iterations=tao.getMaximumIterations(),
        native_max_function_evaluations=tao.getMaximumFunctionEvaluations(),
        native_tolerances=dict(zip(('gatol','grtol','gttol'), tao.getTolerances())),
        line_search_type=tao.getLineSearch().getType(),
        initial_line_search_step=initial_line_search_step,
        initial_step_interface='TAOLineSearch.setInitialStepLength' if initial_line_search_step is not None else 'native default',
        options={k:v for k,v in configured.items() if k.startswith(('tao_', 'mat_lmvm_'))},
        lmvm=dict(type=matrix.getType(), options_prefix=matrix.getOptionsPrefix(),
                  history_size_override=lmvm_history_size,
                  defaults='Unspecified parameters use this PETSc version native defaults'),
        experiment=evaluator.metadata.get('experiment'),
        callback_precision='float32', native_precision=str(np.dtype(PETSc.ScalarType)))
    if variable_bounds is not None:
        snapshot["variable_bounds"] = dict(lower=lower.getArray().tolist(), upper=upper.getArray().tolist())
    if evaluator.output:
        write_json(evaluator.output/'tao_config.json', snapshot)
    if initial_line_search_step is not None:
        print(json.dumps(dict(stage='tao_configuration', **snapshot)), flush=True)

    def read_lmvm_configuration(t):
        # The matrix may still be unallocated at u0. Only read after PETSc's own
        # initialization; never allocate/reset it merely to complete a snapshot.
        view = save_view(t.getLMVMMat(), None)
        for line in view.splitlines():
            key, separator, value = line.strip().partition(':')
            if key == 'Max. storage' and separator:
                snapshot['lmvm']['history_size'] = int(value)
            elif 'scal' in key.lower() and separator:
                snapshot['lmvm'].setdefault('scaling', {})[key] = value.strip()
        write_json(evaluator.output/'tao_config.json', snapshot)

    if lmvm_history_size is not None:
        matrix = tao.getLMVMMat()
        matrix.allocateLMVM(x, gradient)
        matrix.setUp()
        initial_view = save_view(matrix, 'lmvm_initial.txt')
        assert f'Max. storage: {lmvm_history_size}\n' in initial_view
        assert 'Used storage: 0\n' in initial_view
        evaluator.metadata.update(lmvm_history_size=lmvm_history_size,
                                  lmvm_initial_used_storage=0)

    def monitor(t):
        iteration = t.getIterationNumber()
        if models and iteration == models[-1]['native_iteration']:
            return
        q = np.asarray(t.getSolution().getArray(readonly=True), np.float32)
        if models and np.array_equal(q, evaluator.points[models[-1]['point_id']]['q']):
            if int(t.getConvergedReason()) < 0:
                return  # A native failed search is not a new accepted point.
            raise NoPhysicalDisplacement('FP32 no physical displacement')
        row = dict(model_update=len(models), native_iteration=iteration, **evaluator.describe(q))
        row['accepted_line_search_step'] = float(t.getSolutionStatus()[4]) if iteration else None
        models.append(row)
        if len(models) == 1 and evaluator.output:
            read_lmvm_configuration(t)
        if on_model is not None:
            on_model(evaluator, row)
        if evaluator.output:
            write_csv(evaluator.output/'models.csv', models)
        print(json.dumps(dict(stage='tao_model', **row)), flush=True)

    tao.setMonitor(monitor)
    evaluator.metadata.update(optimizer='TAO BQNLS', petsc_version=list(PETSc.Sys.getVersion()),
                              optimizer_options=OPTIONS)
    if max_updates is not None:
        evaluator.metadata.update(max_model_updates=max_updates,
                                  native_tolerances=list(tao.getTolerances()))
    failure = None
    try:
        tao.solve()
        reason = 'native_convergence' if int(tao.getConvergedReason()) > 0 else 'native_solver_failure'
        if max_updates is not None and len(models)-1 == max_updates:
            reason = 'model_update_limit_reached'
    except (EvaluationBudgetReached, NoPhysicalDisplacement) as exc:
        reason = str(exc)
    except Exception as exc:
        # petsc4py 3.25.5 wraps callback exceptions in PETSc.Error (101),
        # preserving the original Python exception as its direct cause.
        if isinstance(exc.__cause__, (EvaluationBudgetReached, NoPhysicalDisplacement)):
            reason = str(exc.__cause__)
        else:
            reason = f'execution_failure: {type(exc).__name__}: {exc}'
            failure = exc
    native_code = int(tao.getConvergedReason())
    native = dict(reason=native_code, iterations=tao.getIterationNumber(),
        reason_name=next((name for name in dir(PETSc.TAO.ConvergedReason)
                          if name.isupper() and getattr(PETSc.TAO.ConvergedReason, name) == native_code),
                         str(native_code)))
    if not models:
        models.append(dict(model_update=0, native_iteration=0, **evaluator.describe(q0)))
    if lmvm_history_size is not None:
        save_view(tao, 'tao_final.txt')
    if evaluator.output and 'history_size' not in snapshot['lmvm']:
        read_lmvm_configuration(tao)
    summary = evaluator.finish(models, reason, native)
    tao.destroy()
    for vector in (lower, upper, gradient, x):
        vector.destroy()
    if lmvm_history_size is not None:
        if previous_history is None:
            del PETSc.Options()[history_key]
        else:
            PETSc.Options()[history_key] = previous_history
    if failure is not None:
        raise failure
    return summary, models
