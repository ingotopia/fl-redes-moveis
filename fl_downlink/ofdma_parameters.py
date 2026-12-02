"""Parameters of the base article and of the supervisor's extension: sources, units and gaps.

Base article: J. A. de Carvalho, J. V. Saraiva, F. R. M. Lima, T. F. Maciel and
F. R. P. Cavalcanti, "Resource Allocation for OFDMA Systems and Energy
Harvesting Communications in Multi-User Offline Scenarios", XXXV Simpósio
Brasileiro de Telecomunicações e Processamento de Sinais (SBrT 2017),
pp. 323-327, https://biblioteca.sbrt.org.br/articlefile/868.pdf.

Rules followed here (decision 2 of the supervisor's decision document):

* nothing is invented: every published value keeps the unit *as printed* and
  its source; quantities the article does not give are listed in ``PENDING``
  and have no default anywhere in the code;
* unit readings that are inferred rather than printed are marked
  ``status="inferred"`` and explained;
* the only numbers that are not published are those of
  :func:`synthetic_scale_fixture`, a solver fixture labelled as such.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .ofdma_milp import Eq40Instance

__all__ = [
    "ARTICLE_MCS_TABLE",
    "ARTICLE_PARAMETERS",
    "ARTICLE_SOURCE",
    "FIXTURE_LABEL",
    "LTE_CQI_EFFICIENCY",
    "PENDING",
    "Parameter",
    "RESOURCE_ELEMENTS_PER_RB_PAIR",
    "article_mcs",
    "energy_per_tti_j",
    "random_tiny_fixture",
    "sample_markov_harvest",
    "synthetic_scale_fixture",
]

ARTICLE_SOURCE = "Carvalho et al. (2017), SBrT, simulation section; https://biblioteca.sbrt.org.br/articlefile/868.pdf"
DOCUMENT_A = "Document A (proposta_redes_moveis.pdf), Table 2"

# Set D of the article, as printed: (gamma, r) pairs in this order. gamma is
# printed without a unit; the article states "r in bps".
ARTICLE_MCS_TABLE = (
    (0.0, 0), (0.3, 25), (0.4, 39), (0.6, 63), (0.9, 101), (1.4, 147), (2.1, 197), (3.5, 248), (5.1, 321),
    (7.8, 404), (12.3, 458), (19.1, 558), (28.8, 655), (42.7, 759), (79.4, 859), (109.6, 933),
)

# 3GPP TS 36.213, Table 7.2.3-1 (4-bit CQI table), efficiency of CQI 1..15 in
# information bits per resource element. Used only to explain the unit of r.
LTE_CQI_EFFICIENCY = (0.1523, 0.2344, 0.3770, 0.6016, 0.8770, 1.1758, 1.4766, 1.9141, 2.4063, 2.7305, 3.3223,
                      3.9023, 4.5234, 5.1152, 5.5547)
RESOURCE_ELEMENTS_PER_RB_PAIR = 168  # 12 subcarriers x 14 OFDM symbols (normal cyclic prefix), 1 ms


@dataclass(frozen=True)
class Parameter:
    symbol: str
    value: object
    unit: str
    source: str
    status: str  # "published" (printed), "inferred" (reading of a printed value), "derived"
    note: str = ""


ARTICLE_PARAMETERS = {
    "M": Parameter("M", 16, "MCS levels, zero-rate level included", ARTICLE_SOURCE, "published",
                   "Eq. (40) uses M+ = 15 positive-rate levels; the zero level is 'no assignment'."),
    "N": Parameter("N", 15, "subcarriers", ARTICLE_SOURCE, "published"),
    "J": Parameter("J", 10, "users", ARTICLE_SOURCE, "published"),
    "T": Parameter("T", (3, 12), "TTIs (range simulated)", ARTICLE_SOURCE, "published"),
    "instances_per_setting": Parameter("-", 3000, "instances", ARTICLE_SOURCE, "published"),
    "cell_radius_m": Parameter("R", 467.0, "m", ARTICLE_SOURCE, "published", "circular cell"),
    "min_distance_m": Parameter("-", 70.0, "m", ARTICLE_SOURCE, "published", "minimum user-BS distance"),
    "noise_power_w": Parameter("sigma^2", 4.74e-16, "W", ARTICLE_SOURCE, "published",
                               "noise power per subcarrier (Document A, Table 2)"),
    "gain_range": Parameter("alpha", (1e-10, 1e-8), "linear (no unit printed)", ARTICLE_SOURCE, "published",
                            "range only; path loss, shadowing and fading are not described"),
    "h_max": Parameter("H_max", 112.0, "mW (as printed)", ARTICLE_SOURCE, "published",
                       "printed as a power: energy per TTI is H_max * tau, so tau cancels in the energy rows "
                       "only if every energy is converted with the same tau"),
    "b_max": Parameter("B_max", 208.0, "mW (as printed)", ARTICLE_SOURCE, "published", "same remark as H_max"),
    "markov_states": Parameter("S", 7, "states", ARTICLE_SOURCE, "published",
                               "each state is an interval of 16 mW (= 112 / 7), Eq. (7) of Document A"),
    "solver": Parameter("-", "CPLEX", "-", ARTICLE_SOURCE, "published"),
    "gamma_unit": Parameter(
        "gamma_m", "linear", "-", ARTICLE_SOURCE, "inferred",
        "printed without a unit; as linear ratios 0.3..109.6 span -5.2..20.4 dB, the usual LTE CQI SINR range, "
        "whereas 109.6 dB would be implausible. Document A requires linear values in Eq. (2)."),
    "rate_reading": Parameter(
        "r_m", "floor(168 x CQI efficiency)", "bits per resource-block pair per 1 ms", ARTICLE_SOURCE, "derived",
        "every printed r equals floor(168 x LTE CQI efficiency), i.e. bits carried by one resource-block pair "
        "(12 x 14 resource elements) in a 1 ms subframe, which is kbit/s per resource block. The article "
        "prints 'r in bps'; the choice between the two readings is pending."),
}

PENDING = {
    "tau_s": "TTI duration tau: not given (used only as a conversion factor).",
    "rate_unit": "Unit of r: printed 'in bps', but the values are bits per resource block per 1 ms (see rate_reading).",
    "packet_size_bits": "ell: extension parameter of Document A; no value.",
    "initial_battery_j": "b0: not given numerically.",
    "transition_matrix": "P_{l,k} of Eq. (6): defined symbolically only.",
    "initial_state_distribution": "Marginal vector of the harvest chain: not given.",
    "channel_model": "Model behind alpha (path loss, shadowing, fading, per-subcarrier variation): only the range "
                     "1e-10..1e-8 is printed.",
    "buffer_capacity": "F_j: extension parameter of Document A; no value.",
    "arrivals_source": "A_{i,j}: extension parameter; which traffic (Stage I synthetic traffic?) feeds Eq. (40).",
    "initial_queue": "Q_{0,j}: extension parameter; no value.",
    "max_transmit_power": "Not given in the article; not used by Eq. (40).",
}


def article_mcs(*, rate_unit: str) -> tuple:
    """Rates (bit/s) and linear SNR thresholds of the 15 positive-rate MCSs of the article.

    ``rate_unit`` has no default because the unit of ``r`` is a pending decision:
    ``"as_printed"`` takes the numbers as bit/s, ``"kbit_per_s_per_resource_block"``
    multiplies them by 1000 (bits per resource block per 1 ms TTI).
    """

    scale = {"as_printed": 1.0, "kbit_per_s_per_resource_block": 1000.0}.get(rate_unit)
    if scale is None:
        raise ValueError("rate_unit must be 'as_printed' or 'kbit_per_s_per_resource_block'.")
    table = np.asarray(ARTICLE_MCS_TABLE[1:], dtype=float)
    return scale * table[:, 1], table[:, 0]


def energy_per_tti_j(power_mw: float, tau_s: float) -> float:
    """Energy of one TTI in joules for a quantity printed in mW: ``power * 1e-3 * tau``."""

    if not tau_s > 0:
        raise ValueError("tau_s must be positive.")
    return float(power_mw) * 1e-3 * float(tau_s)


def sample_markov_harvest(transition_matrix, initial_distribution, h_max_j: float, n_tti: int, rng) -> tuple:
    """Harvest profile of Document A, Eqs. (6)-(7); every input is required (none is published).

    ``K_1 ~ initial_distribution``, ``K_i | K_{i-1} = l ~ P[l, :]`` and
    ``H_i | K_i = k ~ U((k - 1) H_max / S, k H_max / S)``. States are returned 1-based.
    """

    P = np.asarray(transition_matrix, dtype=float)
    start = np.asarray(initial_distribution, dtype=float)
    if P.ndim != 2 or P.shape[0] != P.shape[1]:
        raise ValueError("transition_matrix must be square (S x S).")
    if np.any(P < 0) or not np.allclose(P.sum(axis=1), 1.0):
        raise ValueError("transition_matrix must be row-stochastic.")
    if start.shape != (P.shape[0],) or np.any(start < 0) or not np.isclose(start.sum(), 1.0):
        raise ValueError("initial_distribution must be a probability vector of length S.")
    S = P.shape[0]
    states = np.empty(n_tti, dtype=np.int64)
    state = rng.choice(S, p=start)
    for i in range(n_tti):
        if i > 0:
            state = rng.choice(S, p=P[state])
        states[i] = state + 1
    width = float(h_max_j) / S
    harvest = (states - 1) * width + rng.uniform(0.0, width, n_tti)
    return states, harvest


def random_tiny_fixture(rng, *, T=None, N=None, J=None, M=None) -> Eq40Instance:
    """Small random Eq. (40) instance for validation against exhaustive enumeration.

    Synthetic and dimensionless in spirit (tau = 10 ms, sigma^2 = 1 W, packets of
    100 bits): it tests the formulation, not a scenario. Dimensions default to
    1 or 2 each; about 15% of the links are disabled (zero gain).
    """

    T = T or int(rng.integers(1, 3))
    N = N or int(rng.integers(1, 3))
    J = J or int(rng.integers(1, 3))
    M = M or int(rng.integers(1, 3))
    gains = rng.uniform(0.5, 2.0, (T, N, J)) * (rng.random((T, N, J)) > 0.15)
    rates = np.sort(rng.choice([10_000.0, 20_000.0, 30_000.0], M, replace=False))
    gammas = np.sort(rng.choice([0.5, 1.0, 2.0, 4.0], M, replace=False))
    bmax = float(rng.uniform(0.03, 0.1))
    capacity = rng.integers(1, 4, J)
    return Eq40Instance(
        tau_s=0.01, rates_bps=rates, snr_thresholds=gammas, gains=gains, noise_power_w=1.0,
        harvest_j=rng.uniform(0.0, 0.06, T), battery_capacity_j=bmax, initial_battery_j=float(rng.uniform(0, bmax)),
        packet_size_bits=100.0, arrivals=rng.integers(0, 4, (T, J)), buffer_capacity=capacity,
        initial_queue=[int(rng.integers(0, c + 1)) for c in capacity],
    )


FIXTURE_LABEL = (
    "SYNTHETIC SOLVER FIXTURE - NOT AN EXPERIMENTAL SCENARIO. It exercises the solvers at the base article's "
    "dimensions; values marked 'placeholder' are not parameters of the article or of the extension, and its "
    "results must not be reported as experimental results.")


def synthetic_scale_fixture(T: int, *, seed: int, energy_scale: float = 1.0, mean_arrivals: float = 2.0) -> tuple:
    """An Eq. (40) instance with the article's N, J and MCS table, for solver sizing only.

    Published values: N = 15, J = 10, the 15 positive-rate MCSs, sigma^2, the
    gain range, H_max and B_max (as printed). Placeholders, chosen only so that
    the instance is well posed: tau = 1 ms, r read as kbit/s per resource block,
    ell = 400 bits, gains log-uniform over the printed range, harvest i.i.d.
    uniform on [0, H_max tau] (the article's Markov chain is not published),
    b0 = 0, F = 10, Q0 = 0 and Poisson(``mean_arrivals``) arrivals per user and
    TTI. ``energy_scale`` multiplies the harvest and the battery capacity, and
    ``mean_arrivals`` sets the load; both only make the instance harder to solve.
    """

    rng = np.random.default_rng(seed)
    N, J = ARTICLE_PARAMETERS["N"].value, ARTICLE_PARAMETERS["J"].value
    rates, gammas = article_mcs(rate_unit="kbit_per_s_per_resource_block")
    tau, ell, buffer = 1e-3, 400.0, 10
    low, high = ARTICLE_PARAMETERS["gain_range"].value
    gains = 10.0 ** rng.uniform(np.log10(low), np.log10(high), (T, N, J))
    h_max = energy_per_tti_j(ARTICLE_PARAMETERS["h_max"].value, tau) * energy_scale
    harvest = rng.uniform(0.0, h_max, T)
    b_max = energy_per_tti_j(ARTICLE_PARAMETERS["b_max"].value, tau) * energy_scale
    arrivals = rng.poisson(mean_arrivals, (T, J))
    instance = Eq40Instance(
        tau_s=tau, rates_bps=rates, snr_thresholds=gammas, gains=gains,
        noise_power_w=ARTICLE_PARAMETERS["noise_power_w"].value, harvest_j=harvest, battery_capacity_j=b_max,
        initial_battery_j=0.0, packet_size_bits=ell, arrivals=arrivals, buffer_capacity=np.full(J, buffer),
        initial_queue=np.zeros(J, dtype=np.int64),
    )
    published, placeholder = "published", "placeholder"
    choices = {
        "N": {"value": N, "status": published}, "J": {"value": J, "status": published},
        "mcs": {"value": "15 positive-rate levels of set D", "status": published},
        "noise_power_w": {"value": instance.noise_power_w, "status": published},
        "rate_unit": {"value": "kbit_per_s_per_resource_block", "status": placeholder},
        "tau_s": {"value": tau, "status": placeholder},
        "packet_size_bits": {"value": ell, "status": placeholder},
        "gains": {"value": "log-uniform over the printed range 1e-10..1e-8", "status": placeholder},
        "harvest_j": {"value": "i.i.d. uniform on [0, H_max * tau * energy_scale]", "status": placeholder},
        "battery_capacity_j": {"value": b_max, "status": "derived",
                               "note": "B_max as printed times tau (placeholder) times energy_scale"},
        "initial_battery_j": {"value": 0.0, "status": placeholder},
        "buffer_capacity": {"value": buffer, "status": placeholder},
        "initial_queue": {"value": 0, "status": placeholder},
        "arrivals": {"value": f"Poisson({float(mean_arrivals):g}) per user and TTI", "status": placeholder},
        "energy_scale": {"value": float(energy_scale), "status": placeholder},
    }
    return instance, {"label": FIXTURE_LABEL, "seed": int(seed), "T": int(T), "choices": choices}
