"""Read-only numerical checks behind ``docs/stage2-compliance-audit.md``.

Nothing in the repository is written. Run from the project root::

    python scripts/audit_stage2_compliance.py            # summary on screen
    python scripts/audit_stage2_compliance.py --json out.json

Checks (section numbers refer to the audit report):

1. the reference timing case of the audit brief (``Q = 9``, ``F = 10``,
   ``A = 3``, ``s = 2``) under the supervisor's convention and under the
   simulator, with the naive and the aligned index mapping (section 5.2);
2. randomised equivalence between the supervisor's per-TTI recursion
   (Eqs. (10), (26), (28)) and ``BufferSimulator`` driven through the adapter
   (a leading zero-service step; ``Q_i`` read after service) (section 5.2);
3. the drop weight of ``fl_downlink.milp`` against ``Omega = 1 + T sum_j F_j``
   (Eq. (38)) (section 4.4);
4. identical lexicographic optima for the backlog measured after admission
   (current model) and after transmission (Eq. (13)) (section 4.4);
5. effect of the planning window on the first decision: current window versus
   the literal adaptation of Eq. (40) over TTIs ``t .. t + H - 1`` (section 5.3);
6. variables and rows of a direct implementation of Eq. (40) against the
   CPLEX Community Edition limits (section 8);
7. INGARCH integer rule: ``max(0, rint(mean))`` versus the Poisson median of
   the same mean on the exported forecasts of notebook 17 (section 6).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import poisson

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fl_downlink import buffers as b  # noqa: E402
from fl_downlink import milp as m  # noqa: E402

SEED = 20261202
COMMUNITY_EDITION_LIMIT = 1000  # variables and constraints


def supervisor_tti(q_prev, arrivals, service, capacity):
    """One TTI of the supervisor's convention: arrivals, tail drop, then transmission."""

    drop = np.maximum(0, q_prev + arrivals - capacity)          # Eq. (28)
    admitted = q_prev + arrivals - drop                          # Eq. (10)
    if np.any(service > admitted):
        raise ValueError("service exceeds the admitted queue")   # Eq. (24)
    return drop, admitted, admitted - service                    # Eq. (26)


def reference_case() -> dict:
    drop, admitted, final = supervisor_tti(np.array([9]), np.array([3]), np.array([2]), np.array([10]))
    config = b.BufferConfig(n_users=1, buffer_capacity=(10,), service_capacity=10)
    naive = b.BufferSimulator(config, initial_queue=[9]).step([2], [3])
    simulator = b.BufferSimulator(config, initial_queue=[9])
    admission = simulator.step([0], [3])
    service = simulator.step([2], [0])
    return {
        "supervisor": {"drops": int(drop[0]), "queue_after_admission": int(admitted[0]),
                       "queue_after_transmission": int(final[0])},
        "simulator_naive": {"dropped": int(naive.dropped[0]), "queue_after": int(naive.queue_after[0])},
        "simulator_aligned": {"dropped": int(admission.dropped[0]),
                              "queue_after_admission": int(admission.queue_after[0]),
                              "queue_after_transmission": int(service.queue_before[0] - service.served[0])},
    }


def adapter_equivalence(rng: np.random.Generator, trajectories: int = 10_000, horizon: int = 10,
                        users: int = 3) -> dict:
    mismatches = compared = 0
    for _ in range(trajectories):
        capacity = rng.integers(1, 16, users)
        q_prev = rng.integers(0, capacity + 1)
        arrivals = rng.integers(0, 9, (horizon, users))
        config = b.BufferConfig(n_users=users, buffer_capacity=tuple(int(v) for v in capacity),
                                service_capacity=10**6)
        simulator = b.BufferSimulator(config, initial_queue=q_prev)
        previous = simulator.step([0] * users, arrivals[0])
        for i in range(horizon):
            drop, admitted, _ = supervisor_tti(q_prev, arrivals[i], np.zeros(users, dtype=int), capacity)
            service = rng.integers(0, admitted + 1)
            q_next = admitted - service
            following = arrivals[i + 1] if i + 1 < horizon else np.zeros(users, dtype=int)
            outcome = simulator.step(service, following)
            same = (np.array_equal(previous.dropped, drop) and np.array_equal(outcome.queue_before, admitted)
                    and np.array_equal(outcome.queue_before - outcome.served, q_next))
            mismatches += int(not same)
            compared += 1
            previous, q_prev = outcome, q_next
    return {"trajectories": trajectories, "tti_compared": compared, "mismatches": mismatches}


def omega_check(rng: np.random.Generator, instances: int = 200) -> dict:
    equal = 0
    for _ in range(instances):
        users, horizon = int(rng.integers(1, 5)), int(rng.integers(1, 6))
        buffers = rng.integers(1, 30, users)
        instance = m.PlanningInstance(queue=rng.integers(0, buffers + 1), buffer_capacity=buffers,
                                      capacity=rng.integers(0, 20, horizon),
                                      arrivals=rng.integers(0, 8, (users, horizon)))
        equal += int(m.sufficient_drop_weight(instance) == 1 + horizon * int(buffers.sum()))
    return {"instances": instances, "equal_to_omega": equal}


def _metrics(instance: m.PlanningInstance, plan: np.ndarray) -> tuple[float, float, float, float]:
    r = m.rollout(instance, plan)
    drops = r.drops.sum(axis=0)                         # drop caused by the arrival after step k
    s_current = float(r.queue[:, 1:].sum())             # current S: queues after admission
    phi = float((r.queue[:, :-1] - r.service).sum())    # Eq. (13): queues after transmission, TTIs t..t+H-1
    return float(drops.sum()), s_current, float(drops[:-1].sum()), phi


def _optimal(keys: dict) -> set:
    best = min(keys.values())
    return {k for k, v in keys.items() if v == best}


def objective_and_window(rng: np.random.Generator) -> dict:
    out = {}
    for horizon, instances in ((1, 500), (3, 200)):
        same_optimum = differ = disjoint = 0
        for _ in range(instances):
            users = 3
            buffers = rng.integers(2, 6, users)
            instance = m.PlanningInstance(queue=rng.integers(0, buffers + 1), buffer_capacity=buffers,
                                          capacity=rng.integers(1, 5, horizon),
                                          arrivals=rng.integers(0, 4, (users, horizon)))
            current, same_window, literal = {}, {}, {}
            for plan in m.enumerate_service_plans(instance):
                key = plan.tobytes()
                drops, s_current, drops_literal, phi = _metrics(instance, plan)
                current[key], same_window[key], literal[key] = (drops, s_current), (drops, phi), (drops_literal, phi)
            same_optimum += int(_optimal(current) == _optimal(same_window))

            def first(keys):
                return {np.frombuffer(k, dtype=np.int64).reshape(users, horizon)[:, 0].tobytes() for k in keys}

            a, c = first(_optimal(current)), first(_optimal(literal))
            differ += int(a != c)
            disjoint += int(not (a & c))
        out[f"H={horizon}"] = {"instances": instances, "S_vs_Phi_same_optimal_set": same_optimum,
                               "first_decision_sets_differ": differ, "first_decision_sets_disjoint": disjoint}
    return out


def eq40_size(T: int, N: int, J: int, M: int) -> dict:
    variables = T * (N * J * M + 4 * J + 2)   # x; s, Q, d, z; b, omega
    rows = T * (N + 9 * J + 3)               # upper bound: (40b); (40c)-(40j) with (40f) as two rows; (40k) as two rows and (40l)
    fits = variables <= COMMUNITY_EDITION_LIMIT and rows <= COMMUNITY_EDITION_LIMIT
    return {"T": T, "N": N, "J": J, "M_plus": M, "variables": variables, "rows": rows,
            "fits_community_edition": fits}


def ingarch_rule() -> list[dict]:
    directory = ROOT / "results" / "multi_step_forecasting"
    observed = pd.read_csv(directory / "evaluation_observed_arrivals.csv.gz")
    keys = ["scenario", "seed", "bs_id", "user_id", "target_tti"]
    rows = []
    for scenario in ("stationary", "gradual", "abrupt"):
        frame = pd.read_csv(directory / f"optimiser_forecasts_{scenario}.csv.gz")
        frame = frame[frame.model.str.startswith("ingarch")].merge(observed, on=keys)
        for (model, horizon), part in frame.groupby(["model", "horizon"]):
            median = poisson.median(part.forecast.to_numpy()).astype(np.int64)
            rounded = part.forecast_count.to_numpy()
            y = part.observed_arrivals.to_numpy()
            rows.append({"scenario": scenario, "model": model, "horizon": int(horizon), "forecasts": len(part),
                         "disagree_pct": round(100 * float(np.mean(median != rounded)), 2),
                         "mean_rint_minus_median": round(float(np.mean(rounded - median)), 4),
                         "mae_rint": round(float(np.mean(np.abs(rounded - y))), 4),
                         "mae_poisson_median": round(float(np.mean(np.abs(median - y))), 4)})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", type=Path, help="also write the results to this JSON file")
    args = parser.parse_args()
    rng = np.random.default_rng(SEED)
    report = {
        "reference_case": reference_case(),
        "adapter_equivalence": adapter_equivalence(rng),
        "omega": omega_check(rng),
        "objective_and_window": objective_and_window(rng),
        "eq40_size": [eq40_size(*p) for p in [(3, 8, 3, 4), (3, 16, 3, 4), (3, 16, 3, 8),
                                              (10, 8, 3, 4), (50, 8, 3, 4), (100, 16, 3, 8)]],
        "ingarch_rule": ingarch_rule(),
    }
    print(json.dumps(report, indent=1))
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
