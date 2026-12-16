"""
The steering filter predicted before any run, from the device model alone
=========================================================================
The PEPG agent's gradient for parameter i is  g_i = (1/B) sum_k A_ki z_ki / sigma  with
A_ki = -(1/n_i) sum_{j in N(i)} o_kj  (masked detector rates, baseline cancels in antithetic pairs).
For the env's quadratic error model the antithetic pair difference is exact, so

    E[g_i]        = -k_i e_i,            k_i  = (2/n_i) sum_{j in N(i)} sum_s (d o_j / d eps_s) curv[s, i]
    Var[g_i]      = V_i / (B sigma^2)                        (shot noise of the detection rates)
                  + (2/B) sum_{l != i} K_il^2 <e_l^2>        (cross-talk from the other probes)
                  + (4/B) k_i^2 <e_i^2>                      (z^2 fluctuation of the own signal)

V_i = Var of the masked rate over one candidate's S - discard cycles, from the exact detector covariances
of the circuit's detector error model (same cycle and adjacent cycles), and d o_j / d eps_s by finite
differences of the exact detector rates. Nothing here is sampled or fitted.

Then the filter: SGD (step lr / k_ctrl * g):  g = lr k / k_ctrl,  step noise lr s / k_ctrl.
Adam (noise-dominated): g = lr k / sqrt(s^2 + k^2 <e^2>), step noise lr sqrt((1-b1)/(1+b1)), momentum b1.

    python analytics/a_priori_filter.py constants    # a-priori k, s vs measured
    python analytics/a_priori_filter.py validate     # predicted r on the 50M runs from a-priori constants
"""

import argparse
import json
import os
import sys

import numpy as np
import stim

if not hasattr(np, "trapz"):  # removed in NumPy 2.x; also used by steer_kernel
    np.trapz = np.trapezoid

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from drift_filter import BETA1, GEOM, ID_DIR, KINDS, STREAM_CFG, T_U, VAL_DIR, VAL_JOBS, load_trace_dir, replay, trace_r  # noqa: E402

CONST_OUT = "runs/streaming/drift_filter/a_priori_constants.npz"
RESP = "runs/streaming/schedule_sweep_response.json"


# ---------------------------------------------------------------------- detector statistics from the DEM

def build(seed=1):
    from streaming_schedule_sweep import STEER, make_env, make_stream
    from run_streaming_experiment import param_kinds, steer_mask
    c = STREAM_CFG
    env = make_env(seed, 1e8, c["amplitude"], c["scale"], "sin", c["sensitivity"], 1e6)
    stream = make_stream(env, seed, 1e8)
    tracked = steer_mask(env, STEER) & stream.active_params
    return env, stream, tracked, param_kinds(env)


def dem_mechanisms(stream, eps, cycles=6):
    """(probabilities, detector index lists) of the DEM of prefix + `cycles` bodies at rates eps."""
    circ = stim.Circuit(stream._fill("prefix", eps) + stream._fill("body", eps) * cycles)
    dem = circ.detector_error_model(decompose_errors=False, approximate_disjoint_errors=True)
    ps, dets = [], []
    for ins in dem.flattened():
        if ins.type == "error":
            ps.append(ins.args_copy()[0])
            dets.append([t.val for t in ins.targets_copy() if t.is_relative_detector_id()])
    return np.array(ps), dets, circ.num_detectors


def rates_and_cov(stream, eps, cycles=6, c=3):
    """Exact detection probabilities of cycle c's detectors, and covariances within cycle c (C0) and
    between cycle c and c + 1 (C1), for independent DEM mechanisms."""
    d0, D, _ = stream.chunk_sizes
    ps, dets, nd = dem_mechanisms(stream, eps, cycles)
    lo = d0 + (c - 1) * D  # bodies are cycles 1..; detectors of body c start here
    idx = np.arange(lo, lo + 2 * D)  # cycle c and c + 1
    pos = {d: k for k, d in enumerate(idx)}
    L = np.zeros(2 * D)
    J = np.zeros((2 * D, 2 * D))
    for p, ds in zip(ps, dets):
        lg = np.log1p(-2 * p)
        hit = [pos[d] for d in ds if d in pos]
        for a in hit:
            L[a] += lg
        for a in hit:
            for b in hit:
                J[a, b] += lg
    E1 = np.exp(L)
    o = 0.5 * (1 - E1)
    cov = 0.25 * np.outer(E1, E1) * (np.exp(-2 * J) - 1)
    np.fill_diagonal(cov, o * (1 - o))
    return o[:D], cov[:D, :D], cov[:D, D:]


def rate_derivatives(stream, eps, rel=0.05):
    """D[j, s] = d o_j / d eps_s for one steady-state cycle's detectors (central differences)."""
    D = stream.chunk_sizes[1]
    out = np.zeros((D, len(eps)))
    for s in range(len(eps)):
        h = rel * eps[s]
        up, dn = eps.copy(), eps.copy()
        up[s] += h
        dn[s] -= h
        out[:, s] = (rates_and_cov(stream, up)[0] - rates_and_cov(stream, dn)[0]) / (2 * h)
    return out


def constants(seed=1, force=False):
    if os.path.exists(CONST_OUT) and not force:
        return dict(np.load(CONST_OUT, allow_pickle=True))
    env, stream, tracked, kinds = build(seed)
    eps0 = env.param_base_errors.astype(float)
    o, C0, C1 = rates_and_cov(stream, eps0)
    Dm = rate_derivatives(stream, eps0)
    M = stream.M.astype(float)
    n = np.maximum(M.sum(axis=0), 1.0)
    G = Dm @ env.curvature.astype(float)  # d o_j / d e_l^2  (detectors x params)
    K = 2 * (M.T @ G) / n[:, None]  # K[i, l] = d E[g_i] / d e_l ... per unit e_l (sign: E g_i = -sum_l K_il e_l?)
    Cs = C0 + C1 + C1.T  # per-cycle covariance of the time-averaged rates, times T
    V1 = np.einsum("ji,jk,ki->i", M, Cs, M) / n ** 2  # Var(A_i) * T
    out = dict(k=np.diag(K)[tracked], K=K[np.ix_(tracked, tracked)], V1=V1[tracked], kinds=kinds[tracked],
               o=o, n=n[tracked])
    np.savez(CONST_OUT, **out)
    return out


_MODEL = {}


def shot_var_at(e2, sigma):
    """Var(A_i) * T at the operating point: error rates raised by the mean tracking error e2 (per tracked
    parameter) and the probes (sigma^2), eps = eps0 + curv @ (e2 + sigma^2)."""
    if "env" not in _MODEL:
        _MODEL["env"], _MODEL["stream"], _MODEL["tracked"], _ = build()
    env, stream, tracked = _MODEL["env"], _MODEL["stream"], _MODEL["tracked"]
    eps = env.param_base_errors.astype(float) + env.curvature[:, tracked].astype(float) @ (np.asarray(e2) + sigma ** 2)
    _, C0, C1 = rates_and_cov(stream, eps)
    M = stream.M.astype(float)
    n = np.maximum(M.sum(axis=0), 1.0)
    return (np.einsum("ji,jk,ki->i", M, C0 + C1 + C1.T, M) / n ** 2)[tracked]


def noise_var(c, B, S, sigma, e2=None, discard=1, operating_point=False):
    """Per-parameter gradient noise variance s_i^2 per update; e2 = <e_l^2> per tracked parameter (or None).
    operating_point: evaluate the shot noise at the error rates the tracking error e2 leads to."""
    V1 = shot_var_at(e2, sigma) if (operating_point and e2 is not None) else c["V1"]
    s2 = V1 / (S - discard) / (B * sigma ** 2)
    if e2 is not None:
        K2 = c["K"] ** 2
        np.fill_diagonal(K2, 0.0)
        s2 = s2 + 2 * K2 @ e2 / B + 4 * c["k"] ** 2 * e2 / B
    return s2


# ---------------------------------------------------------------------- comparison with the measured constants

def cmd_constants(args):
    c = constants(force=args.force)
    B, S, sig = STREAM_CFG["B"], STREAM_CFG["S"], STREAM_CFG["sigma"]
    N = B * S
    meas = json.load(open(os.path.join(VAL_DIR, "summary.json")))["constants"]
    resp = json.load(open(RESP))
    kinds = c["kinds"].astype(str)
    print(f"{'kind':6s} {'k a-priori':>11s} {'k_json':>9s} {'k step':>9s} | {'a a-priori':>11s} {'a fit':>9s} | "
          f"{'b a-priori':>10s} {'b fit':>8s} | {'s(e=0)':>8s} {'s step':>8s}")
    for kd in KINDS:
        m = kinds == kd
        k = c["k"][m].mean()
        s2_shot = noise_var(c, B, S, sig)[m].mean()
        a_pred = s2_shot * N / k ** 2
        # cross-talk coefficient: every tracked parameter mis-set with the same e_rms (cosine runs)
        ones = np.ones(len(kinds))
        s2_ct = (noise_var(c, B, S, sig, ones) - noise_var(c, B, S, sig))[m].mean()
        b_pred = s2_ct * B / k ** 2
        print(f"{kd:6s} {k:11.4g} {resp['k'][kd]:9.4g} {meas[kd]['k']:9.4g} | {a_pred:11.4g} {resp['fits'][kd][0]:9.4g} | "
              f"{b_pred:10.4g} {resp['fits'][kd][1]:8.4g} | {np.sqrt(s2_shot):8.4g} {meas[kd]['s']:8.4g}")


def law(c, opt, lr, B, S, sigma, e2=None, k_ctrl=None, operating_point=True):
    """Per-parameter gain g, step-noise variance q and momentum for the given optimizer.
    k_ctrl: the per-parameter response the SGD controller divides by (default: the a-priori k)."""
    s2 = noise_var(c, B, S, sigma, e2, operating_point=operating_point)
    k = c["k"]
    if opt == "sgd":
        kc = k if k_ctrl is None else k_ctrl
        return dict(g=lr * k / kc, q=lr ** 2 * s2 / kc ** 2, beta=0.0)
    v = s2 + (k ** 2 * e2 if e2 is not None else 0.0)  # Adam's second moment sees signal + noise
    return dict(g=lr * k / np.sqrt(v), q=np.full_like(k, lr ** 2 * (1 - BETA1) / (1 + BETA1)), beta=BETA1)


def replay_arr(p, mu0, L, rng, delay=0):
    """Linear surrogate driven by the recorded optimum p (updates x params), per-parameter law L.
    The gradient of update n sees p[n] (the batch); with momentum it is the Adam-style EMA."""
    g, sq, beta = L["g"], np.sqrt(L["q"]), L["beta"]
    mu, m = mu0.copy(), np.zeros_like(mu0)
    out = np.empty_like(p)
    for n in range(len(p)):
        out[n] = mu
        e = mu - p[n]
        if beta:
            xi = rng.standard_normal(len(mu)) * sq / np.sqrt((1 - beta) / (1 + beta))
            m = beta * m + (1 - beta) * (g * e + xi)
            mu = mu - m / (1 - beta ** (n + 1))
        else:
            mu = mu - g * e + sq * rng.standard_normal(len(mu))
    return out


def predict_run(c, opt, lr, p, mu0, curv, burn, k_ctrl, B=None, S=None, sigma=None, iters=2, seeds=4):
    """r predicted from a-priori constants, cross-talk made self-consistent with the predicted tracking error."""
    B = B or STREAM_CFG["B"]
    S = S or STREAM_CFG["S"]
    sigma = sigma or STREAM_CFG["sigma"]
    e2 = None
    for _ in range(iters + 1):
        L = law(c, opt, lr, B, S, sigma, e2, k_ctrl)
        mus = [replay_arr(p, mu0, L, np.random.default_rng(s)) for s in range(seeds)]
        e2 = np.mean([((m - p) ** 2)[burn:].mean(axis=0) for m in mus], axis=0)
    return float(np.mean([trace_r(m, p, mu0, curv, burn)[0] for m in mus])), L


FIG_VALIDATE = "figures/streaming/a_priori_validate.png"


def cmd_validate(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = constants()
    kinds = c["kinds"].astype(str)
    curv = dict(np.load(GEOM, allow_pickle=True))["curv"]
    resp = json.load(open(RESP))["k"]
    k_ctrl = np.array([resp[kd] for kd in kinds])
    old = {r["tag"]: r for r in json.load(open(os.path.join(VAL_DIR, "summary.json")))["rows"]}
    B, S, sig = STREAM_CFG["B"], STREAM_CFG["S"], STREAM_CFG["sigma"]

    fig, axes = plt.subplots(1, 3, figsize=(21, 6.2), dpi=130)
    # (a) gradient noise per update: a-priori vs measured, 18 frozen-time configurations x 3 kinds
    ax = axes[0]
    rows = [json.loads(l) for l in open("runs/streaming/gradient_information.jsonl") if l.strip()]
    pts = {}
    for r in rows:
        key = (r["e_rms"], r["B"], r["S"])
        g, e = np.array(r["g"]), np.array(r["e"])
        pts.setdefault(key, []).append(((g + c["k"] * e) ** 2, noise_var(c, r["B"], r["S"], r["sigma"], e ** 2)))
    cols = {"2q": "#2a78d6", "1q": "#eb6834", "qubit": "#2f9e6e"}
    for kd in KINDS:
        m = kinds == kd
        xs, ys = [], []
        for key, v in pts.items():
            ys.append(np.sqrt(np.mean([a[m].mean() for a, _ in v])))
            xs.append(np.sqrt(np.mean([b[m].mean() for _, b in v])))
        ax.loglog(xs, ys, "o", color=cols[kd], ms=7, mec="white", label=f"{kd}")
    lim = [5e-4, 3e-2]
    ax.plot(lim, lim, color=INK, lw=0.8)
    ax.set_xlabel("Predicted gradient noise $s$ per update (DEM, no sampling)")
    ax.set_ylabel("Measured gradient noise (frozen-time runs)")
    ax.set_title("(a) Gradient noise: B = 20..320, S = 500..8000, $e_{rms}$ = 0, 0.3", fontsize=10)
    ax.legend(fontsize=9)
    ax.grid(True, ls="--", alpha=0.35, which="both")

    # (b) step responses
    ax = axes[1]
    step_cols = {"adam0.003": "#9cc3f0", "adam0.01": "#2a78d6", "adam0.03": "#0d366b", "sgd0.003": "#eb6834",
                 "sgd0.01": "#a33a12"}
    for tag in [t for t in VAL_JOBS if t.startswith("step") and not t.endswith("s2")]:
        opt, lr, *_ = VAL_JOBS[tag]
        mu, p, _ = load_trace_dir(VAL_DIR, tag)
        e = mu - p
        resp_m = (e * e[0]).sum(axis=1) / (e[0] ** 2).sum()
        e2_0 = e[0] ** 2
        # deterministic a-priori response with the gain at the initial mis-set (Adam's v includes the signal)
        L = law(c, opt, lr, B, S, sig, e2_0 * 0.5, k_ctrl)
        det = replay_arr(np.zeros_like(e), e[0], dict(L, q=np.zeros_like(L["g"])), np.random.default_rng(0))
        resp_p = (det * e[0]).sum(axis=1) / (e[0] ** 2).sum()
        key = f"{opt}{lr:g}"
        ax.plot(resp_m, color=step_cols[key], lw=1.6, label=key)
        ax.plot(resp_p, color=step_cols[key], lw=1.1, ls="--")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_ylim(-0.1, 1.1)
    ax.set_xlabel("Update $n$")
    ax.set_ylabel("Step response $\\langle e_n e_0\\rangle / \\langle e_0^2\\rangle$")
    ax.set_title("(b) Step tests, all parameters (solid measured, dashed a-priori)", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(True, ls="--", alpha=0.35)

    # (c) r on the 50M runs
    ax = axes[2]
    res = []
    for tag in [t for t in VAL_JOBS if not t.startswith("step")]:
        opt, lr, *_ = VAL_JOBS[tag]
        mu, p, _ = load_trace_dir(VAL_DIR, tag)
        burn = len(p) // 5
        r_meas, r_hold = trace_r(mu, p, mu[0], curv, burn)
        r_pred, _ = predict_run(c, opt, lr, p, mu[0], curv, burn, k_ctrl)
        r_old = old[tag]["formula, momentum"] if opt == "adam" else old[tag]["formula, first order"]
        res.append(dict(tag=tag, opt=opt, measured=float(r_meas), apriori=r_pred, measured_consts=r_old,
                        hold=float(r_hold)))
        print(f"{tag:>22}: measured {r_meas:+.3f}  a-priori {r_pred:+.3f}  (step-test constants {r_old:+.3f})")
    for opt, col in (("adam", "#2a78d6"), ("sgd", "#eb6834")):
        rr = [r for r in res if r["opt"] == opt]
        ax.plot([r["measured"] for r in rr], [r["apriori"] for r in rr], "o", color=col, ms=8, mec="white",
                label=f"{opt}: a-priori (device model only)")
        ax.plot([r["measured"] for r in rr], [r["measured_consts"] for r in rr], "s", color=col, ms=7, mfc="none",
                label=f"{opt}: constants from step tests")
    ax.plot([-0.2, 1], [-0.2, 1], color=INK, lw=0.8)
    ax.set_xlabel("Measured $r$ (50M-cycle runs)")
    ax.set_ylabel("Predicted $r$")
    ax.set_title("(c) Steering advantage from the a-priori filter", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(True, ls="--", alpha=0.35)
    for opt in ("adam", "sgd"):
        err = np.array([r["apriori"] - r["measured"] for r in res if r["opt"] == opt])
        err_o = np.array([r["measured_consts"] - r["measured"] for r in res if r["opt"] == opt])
        print(f"{opt}: a-priori mean |err| {np.abs(err).mean():.3f} (bias {err.mean():+.3f}); "
              f"step-test constants {np.abs(err_o).mean():.3f} (bias {err_o.mean():+.3f})")
    fig.suptitle("The steering filter predicted from the device model alone (detector error model + controller "
                 "settings, no runs)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_VALIDATE, dpi=130)
    plt.close()
    json.dump(res, open(os.path.join(ID_DIR, "a_priori_validate.json"), "w"), indent=1)
    print(f"Saved '{FIG_VALIDATE}'")


INK = "#1f1f1e"

# ---------------------------------------------------------------------- knob validation runs (one knob at a time)
KNOB_DIR = "runs/streaming/drift_filter/knobs"
BASE = dict(B=20, S=500, lr=0.01, sigma=0.1, latency=10_000)
KNOB_VALUES = dict(B=(10, 40, 80), S=(250, 1000, 2000), lr=(0.003, 0.03, 0.1), sigma=(0.05, 0.2, 0.3),
                   latency=(0, 50_000, 200_000))
KNOB_DRIFT = ("ar1", 1e8)
KNOB_CYCLES = 5e7


def knob_jobs():
    jobs = {"base": dict(BASE)}
    for k, vals in KNOB_VALUES.items():
        for v in vals:
            jobs[f"{k}{v:g}"] = dict(BASE, **{k: v})
    return jobs


def _knob_job(item):
    from streaming_schedule_sweep import run_loop
    tag, kn = item
    fam, v = KNOB_DRIFT
    cfg = dict(STREAM_CFG, **kn, drift=fam, period=v, seed=1, optimizer="adam", response=None,
               min_cycles=KNOB_CYCLES, trace=True)
    r = run_loop(cfg)
    tr = r.pop("trace")
    np.savez_compressed(os.path.join(KNOB_DIR, f"{tag}.npz"), kinds=r.pop("kinds"), **tr)
    r.pop("per_update", None)
    json.dump(r, open(os.path.join(KNOB_DIR, f"{tag}.json"), "w"), indent=1)
    print(f"{tag}: r_mean {r['r_mean']:+.3f} r_insitu {r['r_insitu']:+.3f} ({r['seconds']:.0f}s)", flush=True)


F = np.logspace(-11, -3, 900)  # 1 / cycle


def avg_exp(f, dt):
    x = 2j * np.pi * f * dt
    return np.where(np.abs(x) < 1e-12, 1.0, (np.exp(x) - 1) / np.where(x == 0, 1, x))


def steady_filter(L, B, S, latency, f=F):
    """Steady-state per-parameter response to p = exp(i 2 pi f t): mu_n = H(z) a(f) exp(i 2 pi f n T), with
    a the average over the batch [0, BS) and mu_n held over [nT, (n+1)T). Returns (H_eff = H a, E) where
    E(f) = <|mu(t) - p(t)|^2> over the update period, so K(f) = 1 - E / 2."""
    T = B * S + latency
    zi = np.exp(-2j * np.pi * f * T)[:, None]
    g, beta = L["g"][None, :], L["beta"]
    H = (1 - beta) * g * zi / ((1 - zi) * (1 - beta * zi) + (1 - beta) * g * zi)
    a, b = avg_exp(f, B * S)[:, None], avg_exp(f, T)[:, None]
    Ha = H * a
    E = np.abs(Ha) ** 2 - 2 * np.real(Ha * np.conj(b)) + 1
    return Ha, E


def noise_steady(L):
    """Steady-state variance of the noise-only recursion (momentum beta), per parameter (discrete Lyapunov)."""
    from scipy.linalg import solve_discrete_lyapunov
    beta = L["beta"]
    out = np.empty_like(L["g"])
    for i, (g, q) in enumerate(zip(L["g"], L["q"])):
        if beta:
            A = np.array([[1 - (1 - beta) * g, -beta], [(1 - beta) * g, beta]])
            bw = np.array([-(1 - beta), (1 - beta)])
            Q = np.outer(bw, bw) * q * (1 + beta) / (1 - beta)
            out[i] = solve_discrete_lyapunov(A, Q)[0, 0]
        else:
            out[i] = q / (2 * g - g * g)
    return out


def drift_spec(fam, v, f=F):
    from steer_kernel import spectra
    s = spectra(fam, v, f)
    return s / np.trapz(s, f)


def design(c, kn, spec, opt="adam", iters=4, k_ctrl=None):
    """Self-consistent steady-state prediction for knob settings kn under the normalised drift spectrum spec
    (A = 1): per-parameter law, H_eff, lag error, noise error, and curvature-weighted r."""
    e2 = None
    for _ in range(iters):
        L = law(c, opt, kn["lr"], kn["B"], kn["S"], kn["sigma"], e2, k_ctrl)
        Ha, E = steady_filter(L, kn["B"], kn["S"], kn["latency"])
        lag = 0.5 * np.trapz(spec[:, None] * E, F, axis=0)  # drift variance A^2/2 = 0.5
        N = noise_steady(L)
        e2 = lag + N
    w = c["curv"] / c["curv"].sum()
    H2 = (np.abs(Ha) ** 2) @ w
    cross = np.flatnonzero(H2 < 0.5)
    f3 = F[cross[0]] if len(cross) else np.nan
    r = 1 - w @ e2  # A = 1
    T = kn["B"] * kn["S"] + kn["latency"]
    Svv = float(w @ (2 * L["q"] * (1 + L["beta"]) / (1 - L["beta"]) / L["g"] ** 2 * T))  # flat noise floor
    below = np.flatnonzero(0.5 * spec < Svv)  # drift S_pp = 0.5 spec (A = 1) drops under the floor
    # nan when the floor is above the drift at every frequency (steering only adds noise) or there is no drift
    f_cross = F[below[0]] if len(below) and below[0] > 0 and np.any(spec > 0) else np.nan
    return dict(L=L, H2=H2, f3=f3, f_cross=f_cross, Svv=Svv, lag=float(w @ lag), noise=float(w @ N), r=float(r),
                r_insitu=float(r - kn["sigma"] ** 2), g=float(w @ L["g"]), T=kn["B"] * kn["S"] + kn["latency"])


def finite_run(c, L, kn, spec, cycles=KNOB_CYCLES, f=None):
    """r of a finite run that starts at the t = 0 calibration (mu_0 = p(0)), scored after 20% burn-in, with the
    per-parameter law L: the unit-sinusoid recursion averaged over each scored update period, integrated
    against the spectrum, plus the transient noise variance (covariance recursion from zero)."""
    f = F[::3] if f is None else f
    sp = np.interp(f, F, spec)
    sp = sp / np.trapz(sp, f)
    B, S, lat = kn["B"], kn["S"], kn["latency"]
    T = B * S + lat
    n_up = int(np.ceil(cycles / T))
    burn = n_up // 5
    g, beta = L["g"][None, :], L["beta"]
    mu = np.ones((len(f), len(L["g"])), dtype=complex)
    m = np.zeros_like(mu)
    err = np.zeros(mu.shape)
    a, b = avg_exp(f, B * S)[:, None], avg_exp(f, T)[:, None]
    A2 = np.array([[1 - (1 - beta) * L["g"], -beta * np.ones_like(L["g"])], [(1 - beta) * L["g"], beta * np.ones_like(L["g"])]])
    P = np.zeros((2, 2, len(L["g"])))
    qw = L["q"] * (1 + beta) / (1 - beta)
    bw = np.array([-(1 - beta), (1 - beta)])
    noise = np.zeros(len(L["g"]))
    for n in range(n_up):
        ph = np.exp(2j * np.pi * f * n * T)[:, None]
        if n >= burn:
            err += np.abs(mu) ** 2 - 2 * np.real(mu * np.conj(ph * b)) + 1
            noise += P[0, 0]
        e = mu - ph * a
        m = beta * m + (1 - beta) * g * e
        mu = mu - m / (1 - beta ** (n + 1))
        P = np.einsum("ijp,jkp,lkp->ilp", A2, P, A2) + np.outer(bw, bw)[:, :, None] * qw[None, None, :]
    E = err / (n_up - burn)
    lag = 0.5 * np.trapz(sp[:, None] * E, f, axis=0)
    N = noise / (n_up - burn)
    w = c["curv"] / c["curv"].sum()
    return float(1 - w @ (lag + N))


KNOB_RANGES = dict(B=np.unique(np.round(np.logspace(np.log10(2), np.log10(512), 24)).astype(int) // 2 * 2),
                   S=np.unique(np.round(np.logspace(np.log10(40), np.log10(10240), 24)).astype(int)),
                   lr=np.logspace(-3.3, -0.7, 22), sigma=np.logspace(np.log10(0.02), np.log10(0.6), 22),
                   latency=np.concatenate([[0], np.logspace(3, 6.3, 21)]))
# filters drawn in row 1 (model only; defaults to the base + measured knob values)
SHOW_VALUES = dict(B=(2, 8, 32, 128, 512), S=(40, 160, 640, 2560, 10240))
KNOB_LABEL = dict(B="Candidates per update $B$", S="Cycles per candidate $S$", lr="Adam learning rate",
                  sigma="Probe size $\\sigma$ (tolerance units)", latency="Update latency $L$ (cycles)")
FIG_KNOBS = "figures/streaming/a_priori_knobs.png"
FIG_KNOB_FILTERS = "figures/streaming/a_priori_knob_filters.png"
BLUES = ["#c9dcf5", "#a3c6f0", "#7aaae6", "#4f8fdd", "#2a6fc0", "#123f7a"]


def draw_filter_panel(ax, c, kname, j, spec, freqs_in_legend=True):
    """Row 1 of the knobs figure: |H|^2 for the base and the shown values of one knob, with f_x markers."""
    show = sorted({BASE[kname], *SHOW_VALUES.get(kname, KNOB_VALUES[kname])})
    for col, x in zip(BLUES[-len(show):], show):
        kn = dict(BASE, **{kname: x})
        d = design(c, kn, spec)
        lab = f"{kname} = {x:g}" + ("  (base)" if x == BASE[kname] else "")
        if freqs_in_legend:
            lab += (f",  $f_c$ = {d['f3']:.1e},  "
                    + (f"$f_\\times$ = {d['f_cross']:.1e}" if np.isfinite(d["f_cross"]) else "floor > drift everywhere"))
        ax.loglog(F, d["H2"], color=col, lw=2.2 if x == BASE[kname] else 1.6, label=lab)
        if np.isfinite(d["f_cross"]):
            ax.axvline(d["f_cross"], color=col, lw=1.3, ls=(0, (3, 2)))
    ax.plot([], [], color="#6b6a63", lw=1.3, ls=(0, (3, 2)),
            label="$f_\\times$: drift $S_{pp}$ = noise floor $S_{vv}$ (filter only adds noise above)")
    ax.set_ylim(1e-4, 2)
    ax.set_xlim(1e-11, 2e-6)  # above ~1/T the sampled filter has aliasing images (not shown)
    ax.set_xlabel("Drift frequency $f$ (1 / cycle)")
    ax.set_ylabel("Filter $|H(f)|^2$" if j == 0 else "")
    ax.set_title(f"({'abcde'[j]}) Filter vs {kname}" if not freqs_in_legend else f"({'abcde'[j]}1) Filter vs {kname}",
                 fontsize=10)
    ax.legend(fontsize=7.5, loc="lower left")
    ax.grid(True, ls="--", alpha=0.35, which="both")


def cmd_knob_filters(args):
    """Row 1 of the knobs figure on its own, legends without the f_c / f_x values."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = constants()
    c["curv"] = dict(np.load(GEOM, allow_pickle=True))["curv"]
    spec = drift_spec(*KNOB_DRIFT)
    knobs = list(KNOB_RANGES)
    fig, axes = plt.subplots(1, len(knobs), figsize=(5.0 * len(knobs), 5.2), dpi=120)
    for j, kname in enumerate(knobs):
        draw_filter_panel(axes[j], c, kname, j, spec, freqs_in_legend=False)
    fig.suptitle("How the steering filter changes with the controller settings (Adam, a-priori from the device model; "
                 "base B=20, S=500, lr=0.01, $\\sigma$=0.1, L=10k)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_KNOB_FILTERS, dpi=120)
    plt.close()
    print(f"Saved '{FIG_KNOB_FILTERS}'")


def cmd_knobs(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = constants()
    c["curv"] = dict(np.load(GEOM, allow_pickle=True))["curv"]
    fam, v = KNOB_DRIFT
    specs = {"AR(1), $P$ = 1e8": drift_spec(fam, v), "$1/f^{1.5}$": drift_spec("powerlaw", 1.5)}
    curv = c["curv"]

    # measured knob runs and their replay prediction on the same drift realization
    meas = {}
    for tag, kn in knob_jobs().items():
        fn = os.path.join(KNOB_DIR, f"{tag}.npz")
        if not os.path.exists(fn):
            continue
        mu, p, _ = load_trace_dir(KNOB_DIR, tag)
        burn = len(p) // 5
        r_m = trace_r(mu, p, mu[0], curv, burn)[0]
        r_p, _ = predict_run(c, "adam", kn["lr"], p, mu[0], curv, burn, None, kn["B"], kn["S"], kn["sigma"])
        meas[tag] = (kn, float(r_m), r_p)
        print(f"{tag:>12}: measured {r_m:+.3f}  a-priori replay {r_p:+.3f}")

    knobs = list(KNOB_RANGES)
    fig, axes = plt.subplots(3, len(knobs), figsize=(5.0 * len(knobs), 14), dpi=120)
    summary = {}
    for j, kname in enumerate(knobs):
        rows = []
        for x in KNOB_RANGES[kname]:
            kn = dict(BASE, **{kname: float(x) if kname in ("lr", "sigma") else int(x)})
            d = {name: design(c, kn, s) for name, s in specs.items()}
            ar = "AR(1), $P$ = 1e8"
            d[ar]["r_finite"] = finite_run(c, d[ar]["L"], kn, specs[ar])
            rows.append((x, d))
        summary[kname] = [(float(x), {n: {k: d[n][k] for k in ("f3", "lag", "noise", "r", "r_insitu", "g", "r_finite") if k in d[n]}
                                      for n in d}) for x, d in rows]
        # (1) filter |H|^2 for the base and the tested values
        draw_filter_panel(axes[0, j], c, kname, j, specs["AR(1), $P$ = 1e8"])
        # (2) lag and noise error (AR(1) drift)
        ax = axes[1, j]
        xs = [x for x, _ in rows]
        name = "AR(1), $P$ = 1e8"
        ax.plot(xs, [d[name]["lag"] for _, d in rows], color="#2a78d6", lw=2, label="lag error $\\int S|1-H|^2$")
        ax.plot(xs, [d[name]["noise"] for _, d in rows], color="#eb6834", lw=2, label="noise error $N$ (agent jitter)")
        ax.plot(xs, [d[name]["lag"] + d[name]["noise"] for _, d in rows], color=INK, lw=1.2, ls="--",
                label="total $\\langle e^2\\rangle$")
        if kname == "sigma":
            ax.plot(xs, [x ** 2 for x in xs], color="#6b6a63", lw=1.2, ls=":", label="probe cost $\\sigma^2$")
        ax.set_xscale("log" if kname != "latency" else "symlog", **({"linthresh": 1e3} if kname == "latency" else {}))
        ax.set_yscale("log")
        if kname == "latency":
            ax.set_xlim(0, 2.5e6)
        ax.set_xlabel(KNOB_LABEL[kname])
        ax.set_ylabel("Mean-square tracking error (tolerance$^2$)" if j == 0 else "")
        ax.set_title(f"({'abcde'[j]}2) Lag vs noise, AR(1) $P$ = 1e8 drift, A = 1", fontsize=10)
        ax.legend(fontsize=7.5)
        ax.grid(True, ls="--", alpha=0.35, which="both")
        # (3) r
        ax = axes[2, j]
        for name, col in zip(specs, ("#2a78d6", "#2f9e6e")):
            ax.plot(xs, [d[name]["r"] for _, d in rows], color=col, lw=2, label=f"{name}: $r$ (steady state)")
        ax.plot(xs, [d["AR(1), $P$ = 1e8"]["r_finite"] for _, d in rows], color="#2a78d6", lw=1.4, ls="--",
                label="AR(1): 50M-cycle run from calibration")
        if kname == "sigma":
            ax.plot(xs, [d["AR(1), $P$ = 1e8"]["r_insitu"] for _, d in rows], color="#2a78d6", lw=1.2, ls=":",
                    label="AR(1): steady state minus probe cost $\\sigma^2$")
        pts = [(kn[kname], rm, rp) for tag, (kn, rm, rp) in meas.items()
               if all(kn[k] == BASE[k] for k in BASE if k != kname)]
        if pts:
            ax.plot([p_[0] for p_ in pts], [p_[1] for p_ in pts], "o", color="#2a78d6", ms=8, mec="white",
                    label="measured, 50M-cycle run")
            ax.plot([p_[0] for p_ in pts], [p_[2] for p_ in pts], "s", color=INK, ms=7, mfc="none",
                    label="a-priori, same 50M run")
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_xscale("log" if kname != "latency" else "symlog", **({"linthresh": 1e3} if kname == "latency" else {}))
        if kname == "latency":
            ax.set_xlim(0, 2.5e6)
        if kname == "lr":
            ax.set_ylim(-1.0, 0.85)
        ax.set_xlabel(KNOB_LABEL[kname])
        ax.set_ylabel("Steering advantage $r$" if j == 0 else "")
        ax.set_title(f"({'abcde'[j]}3) Steering advantage vs {kname}", fontsize=10)
        ax.legend(fontsize=7.5)
        ax.grid(True, ls="--", alpha=0.35, which="both")
    fig.suptitle("How the steering filter changes with the controller settings (Adam, a-priori from the device model; "
                 "base B=20, S=500, lr=0.01, $\\sigma$=0.1, L=10k)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_KNOBS, dpi=120)
    plt.close()
    json.dump(dict(summary=summary, measured={t: [kn, rm, rp] for t, (kn, rm, rp) in meas.items()}),
              open(os.path.join(ID_DIR, "a_priori_knobs.json"), "w"), indent=1, default=float)
    print(f"Saved '{FIG_KNOBS}'")


JITTER_DIR = "runs/streaming/drift_filter/jitter"
# tag -> (optimizer, knob overrides); no drift (sinusoid with P = 1e15: constant), started at the optimum
JITTER_JOBS = {"adam_base": ("adam", {}), "adam_sigma0.3": ("adam", dict(sigma=0.3)),
               "adam_lr0.03": ("adam", dict(lr=0.03)), "adam_B80": ("adam", dict(B=80)),
               "sgd0.003": ("sgd", dict(lr=0.003))}


def _jitter_job(tag):
    from streaming_schedule_sweep import run_loop
    opt, kn = JITTER_JOBS[tag]
    response = json.load(open(RESP))["k"] if opt == "sgd" else None
    cfg = dict(STREAM_CFG, **dict(BASE, **kn), drift="sin", period=1e15, seed=1, optimizer=opt, response=response,
               min_cycles=KNOB_CYCLES, trace=True)
    r = run_loop(cfg)
    tr = r.pop("trace")
    np.savez_compressed(os.path.join(JITTER_DIR, f"{tag}.npz"), kinds=r.pop("kinds"), **tr)
    r.pop("per_update", None)
    json.dump(r, open(os.path.join(JITTER_DIR, f"{tag}.json"), "w"), indent=1)
    print(f"{tag}: tracking rms {r['tracking_rms']:.3f} ({r['seconds']:.0f}s)", flush=True)


def cmd_jitter_run(args):
    from multiprocessing import Pool
    os.makedirs(JITTER_DIR, exist_ok=True)
    todo = [t for t in JITTER_JOBS if not os.path.exists(os.path.join(JITTER_DIR, f"{t}.npz"))]
    print(f"{len(todo)} jitter runs", flush=True)
    with Pool(max(1, len(todo))) as pool:
        pool.map(_jitter_job, todo, chunksize=1)


def cmd_knob_run(args):
    from multiprocessing import Pool
    os.makedirs(KNOB_DIR, exist_ok=True)
    todo = [(t, kn) for t, kn in knob_jobs().items() if not os.path.exists(os.path.join(KNOB_DIR, f"{t}.npz"))]
    print(f"{len(todo)} knob runs on {args.workers} workers", flush=True)
    with Pool(args.workers) as pool:
        pool.map(_knob_job, todo, chunksize=1)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("constants", "validate", "knob-run", "knobs", "knob-filters", "jitter-run"))
    p.add_argument("--force", action="store_true")
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    {"constants": cmd_constants, "validate": cmd_validate, "knob-run": cmd_knob_run,
     "knobs": lambda a: cmd_knobs(a), "knob-filters": cmd_knob_filters, "jitter-run": cmd_jitter_run}[a.cmd](a)
