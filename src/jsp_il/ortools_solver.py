from ortools.sat.python import cp_model
import numpy as np


def solve_jsp_ortools(instance: np.ndarray, time_limit_sec: float = 10.0) -> tuple[list[int], int]:
    """
    Solves JSP with CP-SAT.

    Returns:
      ordered_ops: operation ids sorted by expert start time
      makespan
    """
    machine_order = instance[0]
    proc_times = instance[1]
    _, n_jobs, n_machines = instance.shape

    model = cp_model.CpModel()

    horizon = int(proc_times.sum())

    starts = {}
    ends = {}
    intervals = {}
    machine_to_intervals = {m: [] for m in range(n_machines)}

    for j in range(n_jobs):
        for k in range(n_machines):
            m = int(machine_order[j, k])
            p = int(proc_times[j, k])

            suffix = f"j{j}_o{k}"
            start = model.NewIntVar(0, horizon, f"start_{suffix}")
            end = model.NewIntVar(0, horizon, f"end_{suffix}")
            interval = model.NewIntervalVar(start, p, end, f"interval_{suffix}")

            starts[(j, k)] = start
            ends[(j, k)] = end
            intervals[(j, k)] = interval
            machine_to_intervals[m].append(interval)

    for j in range(n_jobs):
        for k in range(n_machines - 1):
            model.Add(starts[(j, k + 1)] >= ends[(j, k)])

    for m in range(n_machines):
        model.AddNoOverlap(machine_to_intervals[m])

    makespan = model.NewIntVar(0, horizon, "makespan")
    model.AddMaxEquality(makespan, [ends[(j, n_machines - 1)] for j in range(n_jobs)])
    model.Minimize(makespan)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit_sec)
    solver.parameters.num_search_workers = 8

    status = solver.Solve(model)

    if status not in [cp_model.OPTIMAL, cp_model.FEASIBLE]:
        raise RuntimeError("OR-Tools failed to find feasible schedule.")

    op_start_pairs = []
    for j in range(n_jobs):
        for k in range(n_machines):
            op_id = j * n_machines + k
            op_start_pairs.append((op_id, solver.Value(starts[(j, k)])))

    op_start_pairs.sort(key=lambda x: (x[1], x[0]))
    ordered_ops = [op_id for op_id, _ in op_start_pairs]

    return ordered_ops, int(solver.Value(makespan))