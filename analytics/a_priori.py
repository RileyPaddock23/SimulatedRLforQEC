"""
A-Priori Steering Predictions from the Detector Error Model
===========================================================
Everything here is computed before any closed-loop run, from the env's detector error
model (DEM) and a drift profile (e.g. code_envs.noise_envs_wu.wu_profile). It works for any
code the streaming env runs.

  - response_constants: per parameter i, the response k_i (the expected masked gradient is
    E[g_i] = -k_i e_i for a mis-set e_i, to first order) and the per-cycle variance V1_i of
    the masked detector rate the gradient is built from. Other parameters' mis-sets shift
    that rate's mean but not the expected gradient (their probes are independent of z_i,
    and antithetic pairs cancel the shift), so k is all the response there is.
  - offset_noise: R_i, the variance of one update's estimate of the offset, -g_i / k_i.
  - gain_schedule: a per-parameter learning-rate schedule for the gradient agent. Setting
    agent.lr_mu = g_i(n) / k_i makes update n move parameter i a fraction g_i(n) of the
    way toward its measured optimum. The sequence is the scalar Kalman gain
    g = P / (P + R), P <- P (1 - g) + Q for a random walk (increment Q per update) seen
    through noise R from a prior P0: near 1 while a stale offset dominates, then decaying
    to a steady value (~sqrt(Q / R)) that trades tracking against noise. Only the step
    size is scheduled; the controller is still the PEPG gradient agent.
  - variance_under: expected e^2 in force at each update under any gain schedule.
  - predict: per-parameter predicted excess of holding the calibration and of steering,
    and the selection mask (steer only where steering is predicted to cost less).

All predictions assume the "wait" schedule (run_streaming_trial): every update period is
T_u = B S + max(latency over steered parameters), and an update lands before the next batch.
"""

import hashlib
import os
from typing import Dict, Optional

import numpy as np
import stim

CACHE_DIR = "runs/a_priori"


# ---------------------------------------------------------------------- detector statistics from the DEM

def _dem(stream, eps: np.ndarray, cycles: int):
    """(probabilities, detector index lists) of the DEM of prefix + `cycles` bodies at rates eps."""
    circ = stim.Circuit(stream._fill("prefix", eps) + stream._fill("body", eps) * cycles)
    dem = circ.detector_error_model(decompose_errors=False, approximate_disjoint_errors=True)
    ps, dets = [], []
    for ins in dem.flattened():
        if ins.type == "error":
            ps.append(ins.args_copy()[0])
            dets.append([t.val for t in ins.targets_copy() if t.is_relative_detector_id()])
    return np.array(ps), dets


def detector_rates(stream, eps: np.ndarray, cycles: int = 6, c: int = 3) -> np.ndarray:
    """Exact detection probability of each of cycle c's detectors (independent DEM mechanisms)."""
    d0, D, _ = stream.chunk_sizes
    ps, dets = _dem(stream, eps, cycles)
    lo = d0 + (c - 1) * D
    lens = np.fromiter((len(d) for d in dets), dtype=int, count=len(dets))
    flat = np.fromiter((x for d in dets for x in d), dtype=int, count=int(lens.sum()))
    mech = np.repeat(np.arange(len(ps)), lens)
    keep = (flat >= lo) & (flat < lo + D)
    L = np.bincount(flat[keep] - lo, weights=np.log1p(-2 * ps[mech[keep]]), minlength=D)
    return 0.5 * (1 - np.exp(L))


def detector_covariance(stream, eps: np.ndarray, cycles: int = 6, c: int = 3):
    """Detection probabilities of cycle c, and covariances within cycle c (C0) and between c and c + 1 (C1)."""
    d0, D, _ = stream.chunk_sizes
    ps, dets = _dem(stream, eps, cycles)
    lo = d0 + (c - 1) * D
    L = np.zeros(2 * D)
    J = np.zeros((2 * D, 2 * D))
    for p, ds in zip(ps, dets):
        hit = [d - lo for d in ds if lo <= d < lo + 2 * D]
        if hit:
            lg = np.log1p(-2 * p)
            L[hit] += lg
            J[np.ix_(hit, hit)] += lg
    E1 = np.exp(L)
    o = 0.5 * (1 - E1)
    cov = 0.25 * np.outer(E1, E1) * (np.exp(-2 * J) - 1)
    np.fill_diagonal(cov, o * (1 - o))
    return o[:D], cov[:D, :D], cov[:D, D:]


def rate_derivatives(stream, eps: np.ndarray, rel: float = 0.05) -> np.ndarray:
    """Dm[j, s] = d o_j / d eps_s for one steady-state cycle's detectors (central differences)."""
    out = np.zeros((stream.chunk_sizes[1], len(eps)))
    for s in range(len(eps)):
        h = rel * eps[s]
        up, dn = eps.copy(), eps.copy()
        up[s] += h
        dn[s] -= h
        out[:, s] = (detector_rates(stream, up) - detector_rates(stream, dn)) / (2 * h)
    return out


def _cache_key(env, stream, eps0) -> str:
    h = hashlib.sha1()
    h.update(type(env).__name__.encode())
    h.update(str(stream.chunk_sizes).encode())
    for a in (eps0, env.curvature, stream.M):
        h.update(np.ascontiguousarray(a, dtype=np.float64).tobytes())
    return h.hexdigest()[:16]


def response_constants(env, stream, cache_dir: Optional[str] = CACHE_DIR, force: bool = False) -> Dict[str, np.ndarray]:
    """
    k (response), V1 (per-cycle variance of the masked rate) and n (detectors per
    parameter), over all parameters, at the calibrated operating point
    (params = 0, so every source at its base rate). Cached in `cache_dir` under a hash of
    the code, rates, sensitivities and mask; the first call for a new device costs two DEM
    builds per noise source.
    """
    eps0 = env.param_base_errors.astype(float)
    path = None
    if cache_dir:
        path = os.path.join(cache_dir, f"{type(env).__name__}_{_cache_key(env, stream, eps0)}.npz")
        if os.path.exists(path) and not force:
            return dict(np.load(path))
    _, C0, C1 = detector_covariance(stream, eps0)
    Dm = rate_derivatives(stream, eps0)
    M = stream.M.astype(float)
    n = np.maximum(M.sum(axis=0), 1.0)
    G = Dm @ env.curvature.astype(float)  # G[j, i] = d o_j / d e_i^2
    k = 2 * (M * G).sum(axis=0) / n  # d(masked rate of i) / d e_i^2, times 2 e_i sigma / sigma^2 from the probe
    Cs = C0 + C1 + C1.T  # per-cycle covariance of the time-averaged rates, times T
    V1 = np.einsum("ji,jk,ki->i", M, Cs, M) / n ** 2
    out = dict(k=k, V1=V1, n=n)
    if path:
        os.makedirs(cache_dir, exist_ok=True)
        np.savez(path, **out)
    return out


# ---------------------------------------------------------------------- predictions

def offset_noise(V1: np.ndarray, k: np.ndarray, B: int, S: int, sigma: float, discard: int = 1) -> np.ndarray:
    """R_i: variance of one update's offset estimate -g_i / k_i (shot noise only)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(k > 0, V1 / ((S - discard) * B * sigma ** 2) / k ** 2, np.inf)


def gain_schedule(P0, R, Q, n: int):
    """Per-parameter gains g[n, i] (see the module docstring) and the prior variance P[n, i] in force at update n."""
    P = np.array(P0, dtype=float)
    gains, prior = np.empty((n, len(P))), np.empty((n, len(P)))
    for j in range(n):
        prior[j] = P
        g = P / (P + R)
        gains[j] = g
        P = P * (1 - g) + Q
    return gains, prior


def variance_under(gains, P0, R, Q) -> np.ndarray:
    """E[e^2] in force at each update for an arbitrary gain schedule (linear model): V' = (1-g)^2 V + g^2 R + Q."""
    V = np.array(P0, dtype=float)
    out = np.empty_like(gains)
    for j in range(len(gains)):
        out[j] = V
        g = gains[j]
        V = (1 - g) ** 2 * V + g ** 2 * R + Q
    return out


def update_period(B: int, S: int, latency, steered: np.ndarray) -> float:
    """Cycles per update under the "wait" schedule: the batch plus the longest latency among steered parameters."""
    lat = np.broadcast_to(np.asarray(latency), steered.shape)
    return float(B * S + (lat[steered].max() if steered.any() else 0))


def predict(profile: Dict[str, np.ndarray], consts: Dict[str, np.ndarray], active: np.ndarray, unit: np.ndarray,
            B: int, S: int, sigma: float, latency, cycles: float, cycles_per_epoch: float,
            discard: int = 1) -> Dict[str, np.ndarray]:
    """
    Per-parameter predicted excess (budgets) of holding the calibration (hold) and of steering
    with gain_schedule (steer, including the probe cost sigma^2 * duty), the candidates
    (drifting, observed, finite R) and the selection mask (candidates where steer < hold).
    `unit` converts e^2 to budgets (env.curvature.sum(0) / env.error_budget; 1 after
    equalization). `latency` is one value or one per parameter, in cycles.
    """
    k, V1 = consts["k"], consts["V1"]
    R = offset_noise(V1, k, B, S, sigma, discard)
    cand = (profile["cls"] != "") & active & np.isfinite(R)
    T_u = update_period(B, S, latency, cand)
    duty = B * S / T_u
    n = int(np.ceil(cycles / T_u))
    D_cyc = profile["D"] / cycles_per_epoch  # tol^2 per cycle
    Q = D_cyc * T_u
    g, prior = gain_schedule(profile["P0"], np.where(cand, R, 1.0), Q, n)
    steer = unit * (prior.mean(axis=0) + Q / 2 + sigma ** 2 * duty)  # + drift within an update period
    hold = unit * (profile["P0"] + D_cyc * cycles / 2)
    selected = cand & (steer < hold)
    return dict(R=R, cand=cand, selected=selected, steer=np.where(cand, steer, hold), hold=hold, gains=g, n=n,
                T_u=T_u, duty=duty, Q=Q)
