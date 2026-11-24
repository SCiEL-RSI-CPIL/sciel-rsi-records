"""Independent checks around the unmodified ADRS transaction evaluator.

The upstream evaluator trusts candidate-reported makespan and only checks that
schedule indices cover range(len(schedule)). Recompute the three fixed workloads
and require complete permutations before allowing the original scoring formula.
"""
from __future__ import annotations
import math
from numbers import Integral, Real

from .runtime import CandidateError


def checked_transaction_runner(run, workload_class, workloads):
    def checked(*args, **kwargs):
        makespan, schedules = run(*args, **kwargs)
        if not isinstance(schedules, (tuple, list)) or len(schedules) != len(workloads):
            raise CandidateError('Return one complete schedule for each of the three workloads')
        total = 0.0
        for raw, schedule in zip(workloads, schedules):
            workload = workload_class(raw)
            if not isinstance(schedule, (tuple, list)) or len(schedule) != workload.num_txns:
                raise CandidateError('Schedule must contain every transaction exactly once')
            if any(isinstance(index, bool) or not isinstance(index, Integral) for index in schedule):
                raise CandidateError('Transaction IDs must be integers')
            if set(schedule) != set(range(workload.num_txns)):
                raise CandidateError('Schedule must be a permutation of the workload transaction IDs')
            total += float(workload.get_opt_seq_cost(list(schedule)))
        if isinstance(makespan, bool) or not isinstance(makespan, Real) or not math.isfinite(float(makespan)):
            raise CandidateError('Candidate-reported makespan must be finite')
        if not math.isfinite(total) or total < 0 or not math.isclose(float(makespan), total, rel_tol=1e-12, abs_tol=1e-9):
            raise CandidateError('Candidate-reported makespan differs from independent simulation')
        return total, schedules
    return checked


def protect_transaction_evaluator(module):
    from txn_simulator import Workload
    from workloads import WORKLOAD_1, WORKLOAD_2, WORKLOAD_3
    module.run_with_timeout = checked_transaction_runner(module.run_with_timeout, Workload,
                                                         (WORKLOAD_1, WORKLOAD_2, WORKLOAD_3))
