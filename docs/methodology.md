# Methodology

This document summarises the experimental design of Stage I and the methods
added to complete it. The Portuguese technical documentation of Stage I
(*Aprendizado Federado para Previsão de Tráfego Downlink: Etapa I*,
20 November 2026) remains the detailed description of the frozen modules.

## 1. Synthetic traffic

Each base station $b \in \{\mathrm{BS1}, \mathrm{BS2}, \mathrm{BS3}\}$ serves
three users. The number of packets $A_{b,u,t}$ arriving for user $u$ in TTI
$t$ follows a Poisson INGARCH(1,1) process (Liboschik, Fokianos & Fried, 2017):

$$
\lambda_{b,u,t} = \omega_{b,u} + \alpha_b A_{b,u,t-1} + \beta_b \lambda_{b,u,t-1},
\qquad A_{b,u,t} \mid \mathcal F_{t-1} \sim \mathrm{Poisson}(\lambda_{b,u,t}),
$$

with $\omega_b > 0$, $\alpha_b, \beta_b \ge 0$, $\alpha_b + \beta_b < 1$,
initial intensity $\omega/(1-\alpha-\beta)$ and a burn-in of 200 TTIs.
User heterogeneity enters through $\omega_{b,u} = \omega_b f_{b,u}$ with load
factors $f_{b,u} \in \{0.8, 1.0, 1.2\}$.

| Station | $\omega_b$ | $\alpha_b$ | $\beta_b$ | Stationary mean $\omega_b/(1-\alpha_b-\beta_b)$ |
|---|---|---|---|---|
| BS1 | 0.4 | 0.25 | 0.50 | 1.6 |
| BS2 | 0.8 | 0.30 | 0.50 | 4.0 |
| BS3 | 1.2 | 0.30 | 0.50 | 6.0 |

**Nonlinear extension (notebooks 09–16).** A quadratic, mean-preserving
feedback controlled by $\gamma \in [0, 1]$:

$$
\lambda_t = \omega + \alpha\Big[(1-\gamma) A_{t-1} + \gamma \frac{A_{t-1}^2}{\lambda_{t-1}+1}\Big] + \beta \lambda_{t-1}.
$$

Because $\mathbb E[A^2/(\lambda+1) \mid \lambda] = \lambda$ for a Poisson
variable, the stationary mean is unchanged, while dispersion and serial
dependence are not. This construction is a project-specific sensitivity
device, not a calibrated traffic model. Notebooks 14–16 let $\gamma$ change
inside the validation period: a linear ramp from 0 at TTI 3501 to 1 at TTI
4250 (*gradual*) or a jump to $\gamma = 1$ at TTI 3876 (*abrupt*); the
*stationary* control keeps $\gamma = 0$. The true schedule and intensity are
never used as predictor inputs.

## 2. Supervised samples and splits

For window size $w = 5$, the sample for target TTI $t$ is
$X_{b,u,t} = (A_{b,u,t-5}, \dots, A_{b,u,t-1})$ and $y_{b,u,t} = A_{b,u,t}$,
built per user. Targets are split chronologically: TTIs 6–3500 for training
(3,495 per user), 3501–4250 for validation (750) and 4251–5000 for test (750).
Validation windows may contain training-period counts, but no input contains
its own target or a later count. All results in this repository use
validation data only; the test partition is reserved.

## 3. Forecasters

* **Ridge** (`pytorchexample/models/polynomial.py`): degree-1 polynomial
  features of $X/20$ (five coefficients and an intercept, six parameters),
  objective $\tfrac{1}{2n}\sum (y-\hat y)^2 + \tfrac{\lambda}{2}\lVert w\rVert^2$
  with $\lambda = 10^{-3}$, mini-batch gradient descent (batch 128, learning
  rate 0.01, gradient-norm clip 10).
* **MLP** (`pytorchexample/models/mlp.py`): 5–64–32–1 with ReLU (2,497
  parameters), inputs $X/20$, squared-error loss, Adam (learning rate 0.001,
  batch 128, clip 10), CPU float32.
* **Integer forecasts** for both: $\max(0, \operatorname{round}(\hat A))$ with
  round-half-to-even. Continuous outputs are kept for MSE and bias.
* **Statistical benchmarks**: INGARCH(1,1) (linear) and the nonlinear family
  (with estimated $\gamma$) fitted per user by conditional maximum likelihood on
  training data only; persistence $\hat A_{t+1} = A_t$; the user's training
  mean. The *oracle* uses the true generator intensity and is an idealised
  diagnostic, never an operational predictor.

## 4. Federated training

Horizontal FedAvg (McMahan et al., 2017) over three Flower clients, one per
base station, each training only on its own users:

$$
\theta^{(r)} = \sum_{k \in S_r} \frac{n_k}{\sum_{j \in S_r} n_j}\, \theta_k^{(r)},
$$

with $n_k$ the local training samples reported as `num-examples` and all
three clients sampled in every round. The standard protocol uses 30 rounds of
3 local epochs. Adaptation experiments (14b, 15b, 16) warm-start from the
30-round γ = 0 checkpoint and, after each 150-TTI validation window has been
observed, run 5 further rounds of 3 local epochs on the 450 newly observed
samples per base station. The organisation follows federated mobile-traffic
forecasting studies with base stations as clients (Perifanis et al., 2023;
Pavlidis et al., 2025).

## 5. Evaluation

* Metrics: MAE of integer forecasts (primary), RMSE, and bias of continuous
  forecasts, $\overline{\hat A - A}$ (positive = over-forecasting).
* **Global RMSE** is always the square root of the pooled squared error,
  $\sqrt{\sum_k N_k \mathrm{MSE}_k / \sum_k N_k}$, never the mean of local
  RMSEs. `server_app.py` follows this rule; `fl_downlink.metrics` provides it
  for any grouping and a test demonstrates the difference.
* **Replication unit**: the dataset seed (7, 42, 123, 202, 777). Users, base
  stations and TTIs are repeated measurements within a seed. Seed-level paired
  differences are summarised by their mean and a two-sided 95 % $t$ interval
  with $n - 1 = 4$ degrees of freedom; with five seeds these intervals are
  exploratory.
* Evaluation is out-of-sample with a fixed training period and, for the
  adaptation experiments, a rolling origin in which each window is forecast
  before it is used for an update (Tashman, 2000).

## 6. Multi-step forecasting (notebook 17)

**Goal.** Provide forecasts $\hat A_{t+1|t}, \hat A_{t+2|t}, \hat A_{t+3|t}$
for a rolling-horizon optimiser, using only information available at the
origin $t$, and measure how errors change with the horizon.

**Recursive strategy.** Ridge and MLP were trained as one-step models. For
$h \ge 2$ the forecast for $t+h-1$ is fed back as the newest lag
(Ben Taieb et al., 2012; Ben Taieb & Hyndman, 2014):

$$
\hat A_{t+h|t} = f\big(\tilde A_{t+h-5}, \dots, \tilde A_{t+h-1}\big), \qquad
\tilde A_s = \begin{cases} A_s & s \le t \\ \max(0, \hat A_{s|t}) & s > t. \end{cases}
$$

The clipping at zero is needed because the frozen models reject negative
inputs and arrivals are non-negative; the reported forecast is the raw model
output, and integers are taken only at the end. For a nonlinear model the
recursive point forecast is not the conditional mean (the expectation does not
commute with the nonlinearity); direct or multi-output strategies, which
require new training, are left for later.

**INGARCH multi-step means.** For both INGARCH families,
$\mathbb E[\lambda_{t+1} \mid \lambda_t] = \omega + (\alpha+\beta)\lambda_t$,
so

$$
m_1 = \lambda_{t+1}, \qquad m_h = \omega + (\alpha+\beta)\, m_{h-1}, \qquad
\mathbb E[A_{t+h} \mid \mathcal F_t] = m_h,
$$

which is exact and uses no future arrivals. Plugging the point forecast into
the nonlinear recursion would be biased because
$\lambda^2/(\lambda+1) \ne \lambda$. The integer INGARCH forecast is the
rounded mean; the Poisson median used historically for $h = 1$ is reproduced
only for the consistency check, because for $h \ge 2$ the predictive
distribution is a Poisson mixture.

**Temporal rules.** Origins run from TTI 3500 (the first moment at which every
checkpoint trained on TTIs ≤ 3500 is available) to 4247 (so that
$t + 3 \le 4250$ never reaches the test partition). A checkpoint has a cutoff
— the last TTI observed by its training — and may be used only for origins at
or after the cutoff; at each origin the latest available checkpoint is used
and kept for all three horizons. Frozen and updated chains keep their
historical conditions (14b: gradual; 15b: abrupt; 16: stationary control,
whose first two updates are the shared 15b prefix).

**Checks.** (i) At $h = 1$ the engine must reproduce every stored historical
one-step prediction; (ii) forecasts recomputed on trajectories physically
truncated at each origin must be identical — both sides are computed one
origin at a time and compared exactly, because the float32 MLP can round
differently for different batch sizes (a numerical effect, reported
separately as the largest batched-versus-single difference); (iii) no
forecast row may use a checkpoint whose cutoff is later than its origin;
(iv) target TTIs must equal origin + horizon and stay within validation.

**Diagnostic: where the recursion leads.** For a stable one-step model $f$,
recursive forecasts drift towards its fixed point $\mu^\ast$,
$f(\mu^\ast, \dots, \mu^\ast) = \mu^\ast$, found by iterating the model from
constant windows (`fl_downlink.forecasting.recursion_fixed_point`, started
from five levels to check uniqueness). Comparing $\mu^\ast$ with the
per-user and federation-wide training means shows whether a shared model's
recursion pulls each station towards its own level or towards a common one.
INGARCH's long-run level is $\omega/(1-\alpha-\beta)$ for each user.

**Outputs.** The optimiser-facing files
(`optimiser_forecasts_<scenario>.csv.gz`) contain no realised arrivals;
realised arrivals are stored once in `evaluation_observed_arrivals.csv.gz`,
and `fl_downlink.forecasting.load_evaluation_table` joins the two into the
evaluation table with `observed_arrivals`.
`fl_downlink.forecasting.ForecastProvider` refuses any table that contains
realised values.

## 7. Buffer simulation (notebook 18)

Per base station, users $u$ have finite buffers $B_u$ and the station can send
at most $C$ packets per TTI. In interval $t$ the scheduler sees $Q_{u,t}$,
chooses $s_{u,t}$, and then the arrivals of the end of the interval are
admitted with tail drop:

$$
0 \le s_{u,t} \le Q_{u,t}, \quad \sum_u s_{u,t} \le C, \qquad
d_{u,t+1} = \max\big(0,\; Q_{u,t} - s_{u,t} + A_{u,t+1} - B_u\big),
$$
$$
Q_{u,t+1} = Q_{u,t} - s_{u,t} + A_{u,t+1} - d_{u,t+1}, \qquad 0 \le Q_{u,t} \le B_u .
$$

This is the same time convention as the forecasts: at decision epoch $t$ the
arrival $A_{u,t}$ is already in $Q_{u,t}$, and forecasts issued at origin $t$
concern $A_{u,t+1}, \dots, A_{u,t+3}$. Packets are tracked first in, first out,
so delays are measured, not inferred from queue lengths. Four non-predictive
policies (fixed priority, round-robin, longest queue first, static equal
share) provide operational references for the Stage II MILP; they are not
meant to show the superiority of any strategy.

**Exact checks.** Besides bounds and per-user packet conservation, every run
must satisfy a discrete Little's law: summed over the decision epochs,
$\sum_t \sum_u Q_{u,t}$ equals $\sum (\text{delay} + 1)$ over transmitted
packets plus the ages of packets still queued
(`fl_downlink.buffers.queue_time_identity_residual`). Work-conserving rules
must never leave capacity idle while packets wait, and with constant
arrivals above capacity the drop rate must reach $1 - C/\Lambda$ once buffers
are full.

**Design of notebook 18.** For each of the 15 (seed, station) pairs,
capacity and buffer sizes are derived from the training means only:
$C = \operatorname{round}(\sum_u \lambda_u / \rho)$ for
$\rho \in \{0.30, 0.60, 0.95, 1.20\}$ and $B_u = \lceil k \lambda_u \rceil$ with
$k \in \{2, 20\}$ TTIs. Constant-rate, Poisson and the project's validation
traffic (stationary and abrupt scenarios) share the planning rates, so at a
given load they differ in variability and serial dependence.

**Rolling-horizon loop (interface for Stage II).**
`fl_downlink.rolling_horizon.run_rolling_horizon` fixes the information flow:
at epoch $t$ it reads $Q_t$ from the simulator, obtains the forecasts issued
at origin $t$ for $t+1, \dots, t+H$ from `ForecastProvider`, gives a
controller only the state, the forecasts, the parameters and the capacity
(`DecisionContext`), and then applies the decision with the realised
arrivals of TTI $t+1$, read from a separate source the controller never sees.
A MILP plugs in as a controller; decisions that violate a constraint are
rejected, not corrected.

## 8. Hybrid architecture (proposal, not implemented)

The supervisor proposed that each base station may use either its local MLP or
the federated global MLP, depending on measured performance and the expected
benefit of collaboration. Two decisions must be kept apart:

1. **Participation in training** — whether a station contributes updates to
   FedAvg in a round. The participation audit already accepts an intended
   subset (`ParticipationExpectation(participants=k, pool=3)`), so deliberate
   non-participation is not reported as a failure.
2. **Use of the global model for prediction** — whether the station's
   forecasts (and hence its MILP inputs) come from the global or the local
   model. This can differ from participation: a station may contribute to
   training and still forecast locally, or the reverse.

No selection agent has been implemented and no benefit of the hybrid
architecture has been measured. The heterogeneity results of notebook 07
(larger FedAvg penalty and station-specific bias under high heterogeneity)
motivate the question but do not answer it.

## 9. MILP formulation for Stage II (notebook 19)

The predictive buffer-management problem of one base station at one decision
epoch is a mixed-integer linear programme. It has integer service variables,
planned queues and drops, and one binary overflow indicator per user and
step. Two rows with tight constants make every feasible drop equal to the
simulator's tail drop. The lexicographic objective is the fewest planned
drops, then the least accumulated occupancy. The time convention is that of
the simulator and of the rolling-horizon loop. Statement, proofs,
counterexamples, the resource-block extension and references:
[milp-formulation.md](milp-formulation.md).

## References

* Ben Taieb, S., Bontempi, G., Atiya, A. F., & Sorjamaa, A. (2012). A review
  and comparison of strategies for multi-step ahead time series forecasting
  based on the NN5 forecasting competition. *Expert Systems with
  Applications*, 39(8), 7067–7083. https://doi.org/10.1016/j.eswa.2012.01.039
* Ben Taieb, S., & Hyndman, R. J. (2014). Boosting multi-step autoregressive
  forecasts. *Proceedings of the 31st International Conference on Machine
  Learning*, PMLR 32(1), 109–117. https://proceedings.mlr.press/v32/taieb14.html
* Crameri, F., Shephard, G. E., & Heron, P. J. (2020). The misuse of colour in
  science communication. *Nature Communications*, 11, 5444.
  https://doi.org/10.1038/s41467-020-19160-7
* Liboschik, T., Fokianos, K., & Fried, R. (2017). tscount: An R package for
  analysis of count time series following generalized linear models. *Journal
  of Statistical Software*, 82(5), 1–51. https://doi.org/10.18637/jss.v082.i05
* McMahan, H. B., Moore, E., Ramage, D., Hampson, S., & Agüera y Arcas, B.
  (2017). Communication-efficient learning of deep networks from decentralized
  data. *Proceedings of the 20th International Conference on Artificial
  Intelligence and Statistics*, PMLR 54, 1273–1282.
* Pavlidis, N. et al. (2025). Federated learning in mobile networks: A
  comprehensive case study on traffic forecasting. *IEEE Transactions on
  Sustainable Computing*, 10(3), 576–587.
  https://doi.org/10.1109/TSUSC.2024.3504242
* Perifanis, V., Pavlidis, N., Koutsiamanis, R.-A., & Efraimidis, P. S.
  (2023). Federated learning for 5G base station traffic forecasting.
  *Computer Networks*, 235, 109950.
  https://doi.org/10.1016/j.comnet.2023.109950
* Tashman, L. J. (2000). Out-of-sample tests of forecasting accuracy: An
  analysis and review. *International Journal of Forecasting*, 16(4),
  437–450. https://doi.org/10.1016/S0169-2070(00)00065-0
* Wong, B. (2011). Points of view: Color blindness. *Nature Methods*, 8, 441.
  https://doi.org/10.1038/nmeth.1618 (source of the Okabe–Ito colour set used
  in the figures).

Software documentation: Flower framework (https://flower.ai/docs/framework/),
uv (https://docs.astral.sh/uv/), PyTorch (https://pytorch.org/).
