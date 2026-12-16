"""
Hardware-Realistic Drift from Wu et al. (arXiv:2610.11477)
==========================================================
Drift models and a per-parameter drift profile built from the calibration-drift record in
Wu et al., Sec. III, Table 1. They track 26 qubits and 36 couplers of a 66-qubit
tunable-coupler device for 44-48 h, recalibrating f01 and the CZ dynamic phase hourly and
everything else every 6 h.

Usage (after the env is built, before any StreamingQECEnv.reset):

    env.equalize_sensitivities()                 # the conversion below assumes it
    profile = wu_profile(env, t_cal_h=0.5, seed=1)
    install_wu(env, profile, seed=1, max_epochs=total_cycles / cycles_per_epoch)

From the paper's numbers to repo units
--------------------------------------
For each parameter class the paper gives:

  - Delta: a diffusion rate. Delta^2 = (1 h / T_total) * sum_j (x_{j+1} - x_j)^2, the
    rms change over 1 h if the parameter random-walks.
  - sigma: the noise of one calibration (fit uncertainty).
  - tau: the tolerance, the offset that doubles the base error (base error is 1e-2 for CZ, 1e-3
    for 1q), under the quadratic model eps = kappa * (dx)^2 (App. D). 

1. Separate real drift from calibration noise. Each recorded change carries noise of
   variance 2 sigma^2, so E[Delta^2] = D * 1 h + 2 sigma^2 * n_steps / T_total. The real
   drift rate is D = Delta^2 - 2 sigma^2 n_steps / T_total (clipped at 0), and sigma itself
   becomes the calibration-noise floor sigma_cal.

2. Physical units -> paper tolerances: divide by tau.

3. Paper tolerances -> repo tolerances ("rel" scaling). A repo tolerance unit is the
   mis-set that adds one error budget (env.error_budget) of physical error, after
   env.equalize_sensitivities(). The two devices have different base error rates, so the
   conversion needs an assumption about how sensitive our device is to the same physical
   offset. "rel" assumes drift costs the same *share* of the base error on both devices:
   kappa_repo = kappa_paper * base_repo / base_paper. One paper tolerance is then

       to_repo = sqrt(budget_paper / error_budget) * sqrt(base_repo / base_paper)

   repo tolerances, with base_paper from Wu (CZ 6e-3, 1q 1e-3) and base_repo the env's
   SI1000 rates (2q = base_error, 1q = base_error / 10). With error_budget = base_error the
   scale cancels: x1.29 for 2q, x0.316 for 1q and f01. This matches the repo's relative
   error model, where a mis-set multiplies a source's base rate. (The other limit, "abs",
   keeps kappa fixed, i.e. the same absolute error per physical offset. It gives
   7.5-12.5x more drift relative to the error budget and isn't implemented here.)

4. Drift process per parameter: a static offset plus a random walk (1/f^2, no mean
   reversion), the reading Eq. 3 assumes:

       p_opt_i(t) = o_i + sqrt(D_i) W_i(t),   o_i ~ N(0, sigma_cal^2 + D_i * t_cal)

   t_cal is the calibration's age when the run starts. Each parameter's sqrt(D) gets a
   log-normal factor m = exp(s z - s^2), z ~ N(0, 1) (s = `spread`). The parameters drift
   independently: no common mode and no jumps.

Resulting values ("rel", tolerance units):

  | class (repo slot)          | Delta/sigma | real share of Delta^2 | sqrt(D) per sqrt(h) | sigma_cal |
  |----------------------------|-------------|-----------------------|---------------------|-----------|
  | CZ coupling g  (2q, slot 0)| 2.58        | 95 %                  | 0.33                | 0.13      |
  | CZ dyn. phase  (2q, slot 1)| 1.14        | ~0 % (D = 0)          | 0                   | 0.19      |
  | f01            (qubit)     | 4.35        | 90 %                  | 0.059               | 0.014     |
  | DRAG           (1q, slot 0)| 3.26        | 97 %                  | 0.022               | 0.0068    |
  | pi amplitude   (1q, slot 1)| 1.39        | 83 %                  | 0.0049              | 0.0039    |


Caveats: Wu samples hourly at best, so nothing below 1 h is measured. Per-qubit spread
isn't reported (the log-normal spread is assumed). f01 is mapped through its 1q-gate error
only; idle dephasing from a frequency offset would make it costlier.
"""

from typing import Callable, Dict, Optional, Sequence

import numpy as np

# delta: one-hour-equivalent drift (Eq. 3); sigma: per-point calibration uncertainty; tau: deviation that
# spends the paper's error budget (App. D); R: (delta / tau)^2 from Table 1; steps / hours: calibration-to-
# calibration changes in the record (hourly over 44 h, or 9 iterations over 48 h).
PAPER = {
    "cz_g":         dict(delta=0.20050,  sigma=0.07772,  unit="MHz", tau=0.77,   budget=1e-2, R=0.0678,  steps=8,  hours=48),
    "f01":          dict(delta=0.03140,  sigma=0.007222, unit="MHz", tau=0.16,   budget=1e-3, R=0.0385,  steps=43, hours=44),
    "cz_phase":     dict(delta=0.04354,  sigma=0.03833,  unit="rad", tau=0.26,   budget=1e-2, R=0.0280,  steps=43, hours=44),
    "drag":         dict(delta=0.03506,  sigma=0.01075,  unit="",    tau=None,   budget=1e-3, R=0.00492, steps=8,  hours=48),
    "pi_amp":       dict(delta=5.279e-5, sigma=3.8e-5,   unit="",    tau=3.1e-3, budget=1e-3, R=0.00029, steps=8,  hours=48),
    "cz_detuning":  dict(delta=0.12376,  sigma=0.25384,  unit="MHz", tau=2.26,   budget=1e-2, R=0.003,   steps=8,  hours=48),
    "coupler_bias": dict(delta=1.097e-4, sigma=1.681e-3, unit="",    tau=None,   budget=1e-2, R=0.00002, steps=8,  hours=48),
}
# Wu's base error rates: CZ 0.54-0.91 % (Fig. 2d), 1q below 0.4 % (taken as 1e-3)
PAPER_BASE = {1e-2: 6e-3, 1e-3: 1e-3}

# (parameter kind, slot within its owner) -> paper row
SLOTS = {("2q", 0): "cz_g", ("2q", 1): "cz_phase", ("1q", 0): "drag", ("1q", 1): "pi_amp", ("qubit", 0): "f01"}
CLASS_ORDER = ["cz_g", "cz_phase", "f01", "drag", "pi_amp"]


# ---------------------------------------------------------------------- drift models

class RandomWalkDrift:
    """
    Gaussian random walk from 0, sampled every `dt` epochs and linearly interpolated.
    `rms_per_sqrt_epoch` is one value or one per parameter (rms change over one epoch).
    """

    def __init__(self, rms_per_sqrt_epoch, dt: float = 1.0, max_epochs: float = 1000.0):
        self.rms_per_sqrt_epoch = np.asarray(rms_per_sqrt_epoch, dtype=float)
        self.dt, self.max_epochs = float(dt), float(max_epochs)

    def build(self, num_params: int, params_per_owner: int, rng: np.random.Generator) -> Callable[[float], np.ndarray]:
        n = int(np.ceil(self.max_epochs / self.dt)) + 2
        steps = rng.standard_normal((n - 1, num_params)) * (self.rms_per_sqrt_epoch * np.sqrt(self.dt))
        walk = np.vstack([np.zeros(num_params), np.cumsum(steps, axis=0)]).astype(np.float32)
        dt = self.dt

        def p_opt(t: float) -> np.ndarray:
            u = min(max(float(t), 0.0) / dt, n - 1.0)
            i = min(int(u), n - 2)
            f = u - i
            return (1.0 - f) * walk[i] + f * walk[i + 1]
        return p_opt


class JumpDrift:
    """
    Sudden shifts of the optimum,
    At each event time, `per_event` parameters that haven't jumped yet shift by
    +-amplitude and stay there. `p_opt.events` lists (time, indices, shifts).
    """

    def __init__(self, event_epochs: Sequence[float], per_event: int = 3, amplitude: float = 1.5):
        self.event_epochs = list(event_epochs)
        self.per_event = int(per_event)
        self.amplitude = float(amplitude)

    def build(self, num_params: int, params_per_owner: int, rng: np.random.Generator) -> Callable[[float], np.ndarray]:
        order = rng.permutation(num_params)
        events = []
        for k, t in enumerate(self.event_epochs):
            idx = order[k * self.per_event:(k + 1) * self.per_event]
            events.append((t, idx, (rng.choice([-1.0, 1.0], size=len(idx)) * self.amplitude).astype(np.float32)))

        def p_opt(t: float) -> np.ndarray:
            out = np.zeros(num_params, dtype=np.float32)
            for t_k, idx, shift in events:
                if t >= t_k:
                    out[idx] += shift
            return out
        p_opt.events = events
        return p_opt


class SumDrift:
    """The sum of several drift models' optima (e.g. a random walk plus TLS jumps)."""

    def __init__(self, *drifts):
        self.drifts = drifts

    def build(self, num_params: int, params_per_owner: int, rng: np.random.Generator) -> Callable[[float], np.ndarray]:
        parts = [d.build(num_params, params_per_owner, rng) for d in self.drifts]
        p_opt = lambda t: np.sum([f(t) for f in parts], axis=0).astype(np.float32)
        p_opt.parts = parts
        return p_opt


# ---------------------------------------------------------------------- Wu profile

def magnitudes(base_error: float, error_budget: float) -> Dict[str, Dict[str, float]]:
    """Per paper row, "rel" scaling: noise-corrected drift rate (tol / sqrt(h)) and calibration noise (tol)."""
    repo_base = {1e-2: base_error, 1e-3: base_error / 10}  # SI1000: 1q = 2q / 10
    rows = {}
    for name, p in PAPER.items():
        tau = p["tau"] if p["tau"] else p["delta"] / np.sqrt(p["R"])
        to_repo = np.sqrt(p["budget"] / error_budget) * np.sqrt(repo_base[p["budget"]] / PAPER_BASE[p["budget"]])
        real2 = p["delta"] ** 2 - 2 * p["sigma"] ** 2 * p["steps"] / p["hours"]
        rows[name] = dict(tau=tau, real_fraction=max(real2, 0.0) / p["delta"] ** 2,
                          drift=np.sqrt(max(real2, 0.0)) / tau * to_repo,
                          sigma_cal=p["sigma"] / tau * to_repo)
    return rows


def param_classes(env) -> np.ndarray:
    """Each parameter's Wu class ("" if it has none), from its gate kind and its slot on that gate."""
    gates = env.blocks[0]
    kinds = np.full(env.num_params, "qubit", dtype=object)
    kinds[env.gate_param_slice] = np.repeat([src.kind for src in gates.owners], gates.params_per_owner)
    slot = np.zeros(env.num_params, dtype=int)
    slot[env.gate_param_slice] = np.arange(env.num_gate_params) % gates.params_per_owner
    slot[env.qubit_param_slice] = np.arange(env.num_params - env.num_gate_params) % max(1, env.blocks[1].params_per_owner)
    return np.array([SLOTS.get((k, s), "") for k, s in zip(kinds, slot)], dtype=object)


def wu_profile(env, t_cal_h: float = 0.5, spread: float = 0.5, seed: int = 0,
               cycles_per_epoch: float = 1e6, cycle_s: float = 1e-6) -> Dict[str, np.ndarray]:
    """
    Per-parameter Wu drift for `env`. 
    Returns arrays over the parameters: cls (Wu class or ""), D (tol^2 per epoch), D_h (tol^2 per hour),
    s_cal (calibration noise), P0 = s_cal^2 + D t_cal (prior offset variance) and the drawn
    static offsets. Assumes env.equalize_sensitivities() has been called.
    """
    cls = param_classes(env)
    mag = magnitudes(env.base_error, env.error_budget)
    rng = np.random.default_rng([seed, 11])
    m = np.exp(spread * rng.standard_normal(env.num_params) - spread ** 2)  # log-normal, E[m^2] = 1
    D_h = np.array([mag[c]["drift"] ** 2 if c else 0.0 for c in cls]) * m ** 2
    s_cal = np.array([mag[c]["sigma_cal"] if c else 0.0 for c in cls])
    P0 = s_cal ** 2 + D_h * t_cal_h
    offsets = np.sqrt(P0) * rng.standard_normal(env.num_params)
    epochs_per_hour = 3600.0 / (cycles_per_epoch * cycle_s)
    return dict(cls=cls, D=D_h / epochs_per_hour, D_h=D_h, s_cal=s_cal, P0=P0, offsets=offsets,
                t_cal_h=t_cal_h, epochs_per_hour=epochs_per_hour)


def install_wu(env, profile: Dict[str, np.ndarray], seed: int, max_epochs: float, dt: float = 0.1,
               extra_qubit_drift: Optional[object] = None):
    """
    Replaces env's drift with the profile's: p_opt(t) = offsets + sqrt(D) W(t), a random walk
    sampled every `dt` epochs. `extra_qubit_drift` (e.g. a JumpDrift) is added on the qubit
    parameters. Call before any StreamingQECEnv.reset.
    """
    rng = np.random.default_rng([seed, 12])
    walk = RandomWalkDrift(np.sqrt(profile["D"]), dt=dt, max_epochs=max_epochs).build(env.num_params, 1, rng)
    ng = env.num_gate_params
    qubit = lambda t: walk(t)[ng:]
    if extra_qubit_drift is not None:
        extra = extra_qubit_drift.build(env.num_params - ng, env.blocks[1].params_per_owner, np.random.default_rng([seed, 13]))
        qubit = lambda t: walk(t)[ng:] + extra(t)
    env._drift_opts = [lambda t: walk(t)[:ng], qubit]
    env.initial_offsets = np.asarray(profile["offsets"], dtype=np.float32)
