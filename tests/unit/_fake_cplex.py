"""Stand-in for the subset of the CPLEX Python API used by the adapter (tests only).

It exercises the adapter's own data flow (payload, parameters, read-back of
values, status and error handling) where the real ``cplex`` module is absent.
It does not test CPLEX: it solves with HiGHS. The real checks are the tests
marked ``requires_cplex`` and ``scripts/check_cplex_runtime.py`` in WSL2.
"""

from __future__ import annotations

import sys
import time
import types

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp


class CplexError(Exception):
    pass


class CplexSolverError(CplexError):
    pass


class SparsePair:
    def __init__(self, ind, val):
        self.ind, self.val = list(ind), list(val)


class _Param:
    def __init__(self, default):
        self._value = default

    def set(self, value):
        self._value = value

    def get(self):
        return self._value


class _Node:
    pass


def _parameters():
    p = _Node()
    p.timelimit, p.threads, p.parallel = _Param(1e75), _Param(0), _Param(0)
    p.dettimelimit = _Param(1e75)
    p.randomseed, p.workmem, p.workdir = _Param(202001241), _Param(2048.0), _Param(".")
    p.mip = _Node()
    p.mip.tolerances = _Node()
    p.mip.tolerances.mipgap, p.mip.tolerances.absmipgap = _Param(1e-4), _Param(1e-6)
    p.mip.strategy = _Node()
    p.mip.strategy.file = _Param(1)
    return p


class Cplex:
    community_limit: int | None = None  # 1000 emulates the Community Edition

    def __init__(self):
        self._obj, self._lb, self._ub, self._types = [], [], [], []
        self._rows, self._senses, self._rhs = [], [], []
        self._sense, self._result = 1, None
        self.parameters = _parameters()
        self.problem_type = {0: "LP", 1: "MILP"}
        me = self
        self.objective = _Node()
        self.objective.sense = _Node()
        self.objective.sense.minimize, self.objective.sense.maximize = 1, -1
        self.objective.set_sense = lambda sense: setattr(me, "_sense", sense)
        self.variables = _Node()
        self.variables.add = self._add_variables
        self.variables.get_num = lambda: len(me._obj)
        self.variables.get_num_binary = lambda: sum(t == "B" for t in me._types)
        self.variables.get_num_integer = lambda: sum(t == "I" for t in me._types)
        self.linear_constraints = _Node()
        self.linear_constraints.add = self._add_rows
        self.linear_constraints.get_num = lambda: len(me._rows)
        self.linear_constraints.get_num_nonzeros = lambda: sum(len(r.ind) for r in me._rows)
        self.solution = _Node()
        self.solution.get_status = lambda: 101 if me._result.status == 0 else 108
        self.solution.get_status_string = lambda: "integer optimal solution" if me._result.status == 0 else "stopped"
        self.solution.is_primal_feasible = lambda: me._result.x is not None
        self.solution.get_values = lambda: list(me._result.x)
        self.solution.get_objective_value = lambda: float(me._result.fun) * me._sense
        self.solution.MIP = _Node()
        self.solution.MIP.get_best_objective = lambda: float(me._result.mip_dual_bound) * me._sense
        self.solution.MIP.get_mip_relative_gap = lambda: float(me._result.mip_gap)
        self.solution.progress = _Node()
        self.solution.progress.get_num_nodes_processed = lambda: int(me._result.mip_node_count)

    def _add_variables(self, obj, lb, ub, types, names=None):
        assert len(obj) == len(lb) == len(ub) == len(types)
        assert names is None or len(names) == len(obj)
        self._obj += list(obj)
        self._lb += list(lb)
        self._ub += list(ub)
        self._types += list(types)

    def _add_rows(self, lin_expr, senses, rhs, names=None):
        assert len(lin_expr) == len(senses) == len(rhs)
        assert names is None or len(names) == len(lin_expr)
        self._rows += list(lin_expr)
        self._senses += list(senses)
        self._rhs += list(rhs)

    def get_problem_type(self):
        return 1 if any(t in "BI" for t in self._types) else 0

    def set_log_stream(self, stream):
        pass

    set_results_stream = set_warning_stream = set_error_stream = set_log_stream

    def get_version(self):
        return "stand-in"

    def get_time(self):
        return time.perf_counter()

    def get_dettime(self):
        return 0.0

    def write(self, path):
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("\\ stand-in LP file\n")

    def end(self):
        pass

    def solve(self):
        n, m = len(self._obj), len(self._rows)
        if self.community_limit is not None and (n > self.community_limit or m > self.community_limit):
            raise CplexSolverError("CPLEX Error  1016: Community Edition. Problem size limits exceeded. "
                                   "Purchase at http://ibm.biz/error1016.", None, 1016)
        rows, cols, vals = [], [], []
        for k, pair in enumerate(self._rows):
            rows += [k] * len(pair.ind)
            cols += pair.ind
            vals += pair.val
        matrix = sparse.csr_matrix((vals, (rows, cols)), shape=(m, n))
        rhs = np.asarray(self._rhs, dtype=float)
        lower = np.where(np.isin(self._senses, ["G", "E"]), rhs, -np.inf)
        upper = np.where(np.isin(self._senses, ["L", "E"]), rhs, np.inf)
        ub = np.where(np.asarray(self._ub) >= 1e20, np.inf, self._ub)
        integrality = np.array([t in "BI" for t in self._types], dtype=np.uint8)
        self._result = milp(np.asarray(self._obj) * self._sense, integrality=integrality,
                            bounds=Bounds(self._lb, ub), constraints=LinearConstraint(matrix, lower, upper))


def install(monkeypatch, *, community_limit=None):
    """Put the stand-in in ``sys.modules`` as ``cplex`` and ``cplex.exceptions``."""

    module = types.ModuleType("cplex")
    Cplex.community_limit = community_limit
    module.Cplex, module.SparsePair, module.__version__, module.infinity = Cplex, SparsePair, "stand-in", 1e20
    exceptions = types.ModuleType("cplex.exceptions")
    exceptions.CplexError, exceptions.CplexSolverError = CplexError, CplexSolverError
    module.exceptions = exceptions
    monkeypatch.setitem(sys.modules, "cplex", module)
    monkeypatch.setitem(sys.modules, "cplex.exceptions", exceptions)
    return module
