"""
Wu et al. drift magnitudes, which parameters are worth steering, and selective vs full steering
==============================================================================================
Wu et al. (arXiv:2610.11477, Table 1, Eq. 3) report for each calibrated parameter a one-hour
drift Delta (Delta^2 = (1 h / T_total) * sum of squared calibration-to-calibration changes, i.e.
a random-walk diffusion rate) and a per-calibration uncertainty sigma. This script

  magnitudes  converts their table into this repo's tolerance units (equalized sensitivity at
              noise scale 8e-4: a unit mis-set of any parameter adds one error budget, 8e-4, of
              physical error). Each row splits into a real drift rate D (noise-corrected,
              tol^2 / h) and a calibration-noise floor sigma_cal (tol), under two scalings:
                abs  the paper's error-per-offset (kappa) applied to our device (upper bracket)
                rel  excess as a fraction of the device's base error kept the same (lower bracket)

  predict     per-parameter a-priori steering cost on the d=5 surface code with two parameters
              per gate (2q: CZ g, CZ dynamic phase; 1q: DRAG, pi amplitude) and one per qubit
              (f01). Each steered parameter gets the Kalman gain for its own prior: initial
              variance P0 = sigma_cal^2 + D t_cal (calibration t_cal old), random-walk increment
              D T_u per update, and offset-measurement noise R_i from the detector error model
              (analytics/a_priori_filter.py constants). Expected cost of steering = mean tracking
              variance + probe cost (sigma^2 x batch duty cycle); of holding = P0 + D T / 2.
              A parameter is selected when steering is predicted to cost less than holding.

  run         closed-loop streaming runs with matched drift (same device, drift and initial
              offsets in every arm):
                all       every 2q, 1q and qubit parameter probed and steered (Kalman gains)
                selected  only the parameters `predict` selects (same gains)
                uniform   every parameter steered with one gain schedule (CZ g's), as a loop
                          tuned for the dominant parameter would
              Holding the calibration is scored exactly from the same drift. Metric: excess
              physical error in error budgets, exact from the quadratic model, including probes.

  plot        figures from predict + run.

    python -m hardware_drift.selective_steering magnitudes
    python -m hardware_drift.selective_steering predict
    python -m hardware_drift.selective_steering run [--pilot]
    python -m hardware_drift.selective_steering plot
"""

import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np

SCALE = 8e-4  # base error = error budget of a scale-1 (2q) source
CYCLE_S = 1e-6
HOUR = 3600.0 / CYCLE_S  # cycles per hour
CPE = 1_000_000.0  # env epoch, in cycles

OUT_DIR = "runs/hardware_drift/selective"
FIG_DIR = "figures/hardware_drift"
CONST = "runs/streaming/drift_filter/a_priori_constants.npz"

# ---------------------------------------------------------------------- Wu et al., Table 1 + App. D

# delta: one-hour-equivalent drift (Eq. 3); sigma: per-point calibration uncertainty; tau: deviation that
# spends the paper's error budget (App. D; DRAG and coupler bias from tau = delta / sqrt(R)); steps / hours:
# calibration-to-calibration changes in the record (hourly over 44 h, or 9 iterations over 48 h).
PAPER = {
    "cz_g":         dict(delta=0.20050,  sigma=0.07772,  unit="MHz", tau=0.77,    budget=1e-2, R=0.0678,  steps=8,  hours=48),
    "f01":          dict(delta=0.03140,  sigma=0.007222, unit="MHz", tau=0.16,    budget=1e-3, R=0.0385,  steps=43, hours=44),
    "cz_phase":     dict(delta=0.04354,  sigma=0.03833,  unit="rad", tau=0.26,    budget=1e-2, R=0.0280,  steps=43, hours=44),
    "drag":         dict(delta=0.03506,  sigma=0.01075,  unit="",    tau=None,    budget=1e-3, R=0.00492, steps=8,  hours=48),
    "pi_amp":       dict(delta=5.279e-5, sigma=3.8e-5,   unit="",    tau=3.1e-3,  budget=1e-3, R=0.00029, steps=8,  hours=48),
    "cz_detuning":  dict(delta=0.12376,  sigma=0.25384,  unit="MHz", tau=2.26,    budget=1e-2, R=0.003,   steps=8,  hours=48),
    "coupler_bias": dict(delta=1.097e-4, sigma=1.681e-3, unit="",    tau=None,    budget=1e-2, R=0.00002, steps=8,  hours=48),
}
# Base error rates of the two devices, for the "rel" scaling: Wu's CZ error 0.54-0.91 % (Fig. 2d), 1q
# below 0.4 % (taken as 1e-3); ours SI1000 at SCALE (2q = SCALE, 1q = SCALE / 10).
PAPER_BASE = {1e-2: 6e-3, 1e-3: 1e-3}
REPO_BASE = {1e-2: SCALE, 1e-3: SCALE / 10}

# Where each simulated parameter slot gets its numbers: (kind, slot within the owner) -> paper row
SLOTS = {("2q", 0): "cz_g", ("2q", 1): "cz_phase", ("1q", 0): "drag", ("1q", 1): "pi_amp", ("qubit", 0): "f01"}
CLASS_ORDER = ["cz_g", "cz_phase", "f01", "drag", "pi_amp"]
CLASS_KIND = {"cz_g": "2q", "cz_phase": "2q", "drag": "1q", "pi_amp": "1q", "f01": "qubit"}


def magnitudes(scaling="abs"):
    """Per paper row: raw and noise-corrected drift and calibration noise, in repo tolerance units."""
    rows = {}
    for name, p in PAPER.items():
        tau = p["tau"] if p["tau"] else p["delta"] / np.sqrt(p["R"])
        to_repo = np.sqrt(p["budget"] / SCALE)  # one paper tolerance (spends budget) in repo units (spend SCALE)
        if scaling == "rel":  # same excess / base on both devices instead of the same absolute excess
            to_repo *= np.sqrt(REPO_BASE[p["budget"]] / PAPER_BASE[p["budget"]])
        noise2 = 2 * p["sigma"] ** 2 * p["steps"] / p["hours"]  # calibration noise in Delta^2
        real2 = p["delta"] ** 2 - noise2
        rows[name] = dict(
            tau=tau, R_check=(p["delta"] / tau) ** 2, D_check=p["delta"] / p["sigma"],
            delta_repo=p["delta"] / tau * to_repo,  # tol per sqrt(h), raw
            real_fraction=max(real2, 0.0) / p["delta"] ** 2,
            drift_repo=np.sqrt(max(real2, 0.0)) / tau * to_repo,  # tol per sqrt(h), measurement noise removed
            drift_upper=p["delta"] / tau * to_repo,  # if all of Delta were drift
            sigma_cal_repo=p["sigma"] / tau * to_repo,  # tol
        )
    return rows


def cmd_magnitudes(args):
    os.makedirs(OUT_DIR, exist_ok=True)
    out = {}
    for scaling in ("abs", "rel"):
        rows = magnitudes(scaling)
        out[scaling] = rows
        print(f"\n[{scaling}] repo tolerance units (equalized, scale {SCALE:g}); random walk: rms change over t is "
              f"drift * sqrt(t / 1 h)")
        print(f"{'param':>13} {'R(check)':>9} {'D=Δ/σ':>7} {'Δ raw /√h':>10} {'real %':>7} {'drift /√h':>10} "
              f"{'σ_cal':>7} {'100 s':>7} {'30 min':>7}")
        for n, r in rows.items():
            print(f"{n:>13} {r['R_check']:9.4%} {r['D_check']:7.2f} {r['delta_repo']:10.3f} {100 * r['real_fraction']:6.0f}% "
                  f"{r['drift_repo']:10.3f} {r['sigma_cal_repo']:7.3f} {r['drift_repo'] * np.sqrt(100 / 3600):7.3f} "
                  f"{r['drift_repo'] * np.sqrt(0.5):7.3f}")
    # The sweeps' drift for comparison: A sin(2 pi t / P) or AR(1) with tau = P / 2 pi and std A / sqrt 2
    for P in (1e7, 1e8, 1e9):
        D_ar1 = 2 * 0.5 / (P / (2 * np.pi))  # 2 var / tau per cycle, A = 1
        out.setdefault("sweep_ar1_A1", {})[f"{P:.0e}"] = float(np.sqrt(D_ar1 * HOUR))
        print(f"sweep AR(1), A=1, P={P:.0e} cycles: short-time diffusion {np.sqrt(D_ar1 * HOUR):6.1f} tol/sqrt(h), "
              f"stationary rms {1 / np.sqrt(2):.2f}")
    json.dump(out, open(os.path.join(OUT_DIR, "magnitudes.json"), "w"), indent=1)


# ---------------------------------------------------------------------- device + scenario

DEFAULT = dict(B=20, S=500, latency=10_000, sigma=0.1, discard=1, cycles=1e8, t_cal_h=0.5, spread=0.5,
               scaling="abs", device_seed=1)


def device(params_per_gate=2):
    """The d=5 surface code at SCALE with equalized sensitivities (device seed fixed so the a-priori constants apply)."""
    from run_experiment import build_env
    a = argparse.Namespace(code="surface", distance=5, rounds=5, base_error=SCALE, error_budget=SCALE,
                           drift="sinusoidal", drift_frequency=1e-3, drift_amplitude=0.0, initial_offset=0.0,
                           qubit_initial_offset=0.0, seed=DEFAULT["device_seed"], params_per_gate=params_per_gate)
    env = build_env(a, max_epochs=2)
    env.equalize_sensitivities()
    return env


def stream_for(env, seed):
    from code_envs.streaming_env import StreamingQECEnv
    return StreamingQECEnv(env, cycles_per_epoch=CPE, drift_update_cycles=1000, decode=False, rebase_cycles=2048,
                           seed=seed + 7919)


_RESP = {}


def response_constants(env, stream):
    """Per-parameter response k_i and per-cycle masked-rate variance V1_i, mapped from the a-priori constants of the
    one-parameter-per-gate device (same sources; equalized curvature, so both parameters of a gate share them)."""
    if "k" in _RESP:
        return _RESP["k"], _RESP["V1"]
    from run_streaming_experiment import param_kinds
    c = dict(np.load(CONST, allow_pickle=True))
    env1 = device(params_per_gate=1)
    s1 = stream_for(env1, 0)
    kinds1 = param_kinds(env1)
    tracked1 = np.isin(kinds1, ["2q", "1q", "qubit"]) & s1.active_params
    k1, V1 = np.zeros(env1.num_params), np.zeros(env1.num_params)
    k1[tracked1], V1[tracked1] = c["k"], c["V1"]
    ppg = env.blocks[0].params_per_owner
    k, V = np.zeros(env.num_params), np.zeros(env.num_params)
    ng1 = env1.num_gate_params
    for g in range(ng1):
        k[g * ppg:(g + 1) * ppg], V[g * ppg:(g + 1) * ppg] = k1[g], V1[g]
    k[env.num_gate_params:], V[env.num_gate_params:] = k1[ng1:], V1[ng1:]
    _RESP["k"], _RESP["V1"] = k, V
    return k, V


def scenario(env, seed, cfg):
    """Per-parameter drift class, rate D (tol^2 / cycle) and calibration noise; drift trajectory and initial offsets."""
    from run_streaming_experiment import param_kinds
    kinds = param_kinds(env)
    ppg = env.blocks[0].params_per_owner
    slot = np.zeros(env.num_params, dtype=int)
    slot[env.gate_param_slice] = np.arange(env.num_gate_params) % ppg
    cls = np.array([SLOTS.get((k, s), "") for k, s in zip(kinds, slot)], dtype=object)
    mag = magnitudes(cfg["scaling"])
    rng = np.random.default_rng([seed, 11])
    # Per-parameter spread of the drift rate (log-normal amplitude, E[m^2] = 1), calibration noise as measured
    m = np.exp(cfg["spread"] * rng.standard_normal(env.num_params) - cfg["spread"] ** 2)
    D_h = np.array([mag[c]["drift_repo"] ** 2 if c else 0.0 for c in cls]) * m ** 2  # tol^2 per hour
    s_cal = np.array([mag[c]["sigma_cal_repo"] if c else 0.0 for c in cls])
    P0 = s_cal ** 2 + D_h * cfg["t_cal_h"]
    offsets = np.sqrt(P0) * rng.standard_normal(env.num_params)
    return dict(cls=cls, kinds=kinds, D=D_h / HOUR, D_h=D_h, s_cal=s_cal, P0=P0, offsets=offsets)


def install_drift(env, sc, seed, cycles, dt=1e5):
    """p_opt(t) = offset + sqrt(D) W(t), W a unit random walk sampled every dt cycles, linearly interpolated."""
    rng = np.random.default_rng([seed, 12])
    n = int(np.ceil(cycles / dt)) + 2
    steps = rng.standard_normal((n - 1, env.num_params)) * np.sqrt(sc["D"] * dt)
    walk = np.vstack([np.zeros(env.num_params), np.cumsum(steps, axis=0)]) + sc["offsets"]
    walk = walk.astype(np.float32)
    dt_ep = dt / CPE

    def p_opt(t):
        u = min(max(float(t), 0.0) / dt_ep, n - 1.0)
        i = min(int(u), n - 2)
        f = u - i
        return (1.0 - f) * walk[i] + f * walk[i + 1]
    ng = env.num_gate_params
    env._drift_opts = [lambda t: p_opt(t)[:ng], lambda t: p_opt(t)[ng:]]
    env.initial_offsets = np.zeros(env.num_params, dtype=np.float32)
    return walk


# ---------------------------------------------------------------------- a-priori prediction (linear surrogate)

def offset_noise(V1, k, cfg):
    """R_i: variance of one update's offset measurement -g_i / k_i (shot noise; cross-talk is < 0.1 % of it here)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(k > 0, V1 / ((cfg["S"] - cfg["discard"]) * cfg["B"] * cfg["sigma"] ** 2) / k ** 2, np.inf)


def kalman_schedule(P0, R, Q, n):
    """Kalman gains g[n, i] for a random walk (increment Q per update) seen through noise R, prior P0; and the
    prior variance P[n, i] in force while update n's mean is applied."""
    P = np.array(P0, dtype=float)
    gains, prior = np.empty((n, len(P))), np.empty((n, len(P)))
    for j in range(n):
        prior[j] = P
        g = P / (P + R)
        gains[j] = g
        P = P * (1 - g) + Q
    return gains, prior


def variance_under(gains, P0, R, Q):
    """E[e^2] in force at each update for an arbitrary gain schedule (linear model): V' = (1-g)^2 V + g^2 R + Q."""
    V = np.array(P0, dtype=float)
    out = np.empty_like(gains)
    for j in range(len(gains)):
        out[j] = V
        g = gains[j]
        V = (1 - g) ** 2 * V + g ** 2 * R + Q
    return out


def predict(env, stream, sc, cfg, cycles=None):
    """Per-parameter predicted cost (budgets) of holding, of Kalman steering, and the selection mask."""
    cycles = cycles or cfg["cycles"]
    k, V1 = response_constants(env, stream)
    T_u = cfg["B"] * cfg["S"] + cfg["latency"]
    duty = cfg["B"] * cfg["S"] / T_u
    n = int(np.ceil(cycles / T_u))
    R = offset_noise(V1, k, cfg)
    cand = (sc["cls"] != "") & stream.active_params & np.isfinite(R)
    Q = sc["D"] * T_u
    Rc = np.where(cand, R, 1.0)
    g, prior = kalman_schedule(sc["P0"], Rc, Q, n)
    steer = prior.mean(axis=0) + Q / 2 + cfg["sigma"] ** 2 * duty  # + drift within an update period
    hold = sc["P0"] + sc["D"] * cycles / 2
    sel = cand & (steer < hold)
    return dict(R=R, cand=cand, steer=np.where(cand, steer, hold), hold=hold, selected=sel, gains=g, n=n, T_u=T_u,
                duty=duty, Q=Q)


def reference_gain_schedule(sc, pred):
    """One gain schedule for every parameter: the Kalman schedule of the median CZ g parameter."""
    i = np.flatnonzero(pred["cand"] & (sc["cls"] == "cz_g"))
    P0, R, Q = np.median(sc["P0"][i]), np.median(pred["R"][i]), np.median(pred["Q"][i])
    return kalman_schedule([P0], [R], [Q], pred["n"])[0][:, 0]


def arm_costs(sc, pred, mask, gains):
    """Predicted mean excess (budgets) for an arm: steered parameters under `gains`, the rest held."""
    var = variance_under(gains, sc["P0"], np.where(np.isfinite(pred["R"]), pred["R"], 1.0), pred["Q"])
    steer = var.mean(axis=0) + pred["Q"] / 2  # tracking only; the caller adds the probe cost
    return np.where(mask, steer, pred["hold"])


def cmd_predict(args):
    cfg = cfg_from(args)
    env = device()
    stream = stream_for(env, 0)
    os.makedirs(OUT_DIR, exist_ok=True)
    out = {}
    for scaling in ("abs", "rel"):
        for t_cal in (0.0, 0.5):
            for cycles in (1e7, 1e8, 1e9, 3.6e9):
                c = dict(cfg, scaling=scaling, t_cal_h=t_cal, cycles=cycles)
                sc = scenario(env, 1, c)
                pr = predict(env, stream, sc, c)
                probe = c["sigma"] ** 2 * pr["duty"]
                ref = np.tile(reference_gain_schedule(sc, pr)[:, None], (1, env.num_params))
                arms = {"hold": pr["hold"][pr["cand"]].sum(),
                        "all": (pr["steer"][pr["cand"]]).sum(),
                        "selected": np.where(pr["selected"], pr["steer"], pr["hold"])[pr["cand"]].sum(),
                        "uniform": (arm_costs(sc, pr, pr["cand"], ref)[pr["cand"]] + probe).sum(),
                        "uniform_sel": (arm_costs(sc, pr, pr["selected"], ref)
                                        + probe * pr["selected"])[pr["cand"]].sum()}
                key = f"{scaling}_tcal{t_cal:g}h_T{cycles:.0e}"
                per = {}
                for cl in CLASS_ORDER:
                    mcl = pr["cand"] & (sc["cls"] == cl)
                    per[cl] = dict(n=int(mcl.sum()), selected=int((pr["selected"] & mcl).sum()),
                                   hold=float(pr["hold"][mcl].sum()), steer=float(pr["steer"][mcl].sum()),
                                   R_median=float(np.median(pr["R"][mcl])), P0_mean=float(sc["P0"][mcl].mean()),
                                   D_h_mean=float(sc["D_h"][mcl].mean()))
                out[key] = dict(arms={a: float(v) for a, v in arms.items()}, per_class=per, T_u=pr["T_u"],
                                updates=pr["n"])
                print(f"\n{key}: updates {pr['n']}, predicted total excess (budgets): "
                      + "  ".join(f"{a} {v:7.2f}" for a, v in arms.items()))
                for cl, d in per.items():
                    print(f"   {cl:>9}: n={d['n']:3d} selected {d['selected']:3d}  hold {d['hold']:7.3f}  steer {d['steer']:7.3f}"
                          f"  (R~{d['R_median']:.0f}, P0~{d['P0_mean']:.4f}, D~{d['D_h_mean']:.4f}/h)")
    json.dump(out, open(os.path.join(OUT_DIR, "predict.json"), "w"), indent=1)


# ---------------------------------------------------------------------- closed loop

def run_arm(cfg):
    from run_experiment import make_agent
    t0 = time.time()
    seed, arm = cfg["seed"], cfg["arm"]
    env = device()
    stream = stream_for(env, seed)
    sc = scenario(env, seed, cfg)
    install_drift(env, sc, seed, cfg["cycles"] + 4 * (cfg["B"] * cfg["S"] + cfg["latency"]))
    pr = predict(env, stream, sc, cfg)
    k, _ = response_constants(env, stream)
    if arm == "all":
        mask, gains = pr["cand"], pr["gains"]
    elif arm == "selected":
        mask, gains = pr["selected"], pr["gains"]
    elif arm in ("uniform", "uniform_sel"):
        mask = pr["cand"] if arm == "uniform" else pr["selected"]
        gains = np.tile(reference_gain_schedule(sc, pr)[:, None], (1, env.num_params))
    else:
        raise ValueError(arm)
    B, S, L, sigma = cfg["B"], cfg["S"], cfg["latency"], cfg["sigma"]
    agent = make_agent(stream, seed=seed, steer_mask=mask, sigma_init=sigma, sigma_min=sigma, sigma_max=sigma,
                       lr_mu=0.0, lr_sigma=0.0)
    agent.use_adam, agent.grad_clip = False, 0.0
    kk = np.where(k > 0, k, 1.0)
    rng = np.random.default_rng([seed, 13])
    hw_mu = np.zeros(env.num_params, dtype=np.float32)  # the (stale) calibration
    stream.reset(hw_mu)
    drifting = sc["cls"] != ""
    n_upd = pr["n"]
    every = max(1, n_upd // 400)
    e2_sum, e2_hold_sum = np.zeros(env.num_params), np.zeros(env.num_params)
    trace = {"cycle": [], "e2": [], "e2_hold": []}
    edr = 0.0
    for n in range(n_upd):
        agent.mu = hw_mu.copy()
        agent.lr_mu = (gains[n] / kk * mask).astype(np.float32)
        c0 = stream.cycle
        z = agent.sample_directions(B, antithetic=True)
        cands = hw_mu + sigma * z
        obs = np.empty((B, stream.num_detectors), dtype=np.float32)
        for b in range(B):
            blk = stream.run_cycles(cands[b], S)
            obs[b] = blk.detection_events[cfg["discard"]:].mean(axis=(0, 1))
            edr += float(blk.detection_events.mean())
        agent.update(cands, obs)
        stream.run_cycles(hw_mu, L)
        ts = rng.uniform(c0, stream.cycle, size=4)
        ps = np.array([env.get_drift_opt(stream.time_of(c)) for c in ts])
        e2 = ((hw_mu[None] - ps) ** 2).mean(axis=0)
        e2h = (ps ** 2).mean(axis=0)
        e2_sum += e2
        e2_hold_sum += e2h
        if n % every == 0:
            trace["cycle"].append((c0 + stream.cycle) / 2)
            cl_e2 = {cl: float(e2[sc["cls"] == cl].mean()) for cl in CLASS_ORDER}
            cl_h = {cl: float(e2h[sc["cls"] == cl].mean()) for cl in CLASS_ORDER}
            trace["e2"].append(cl_e2)
            trace["e2_hold"].append(cl_h)
        hw_mu = agent.mu.astype(np.float32).copy()
    e2m, e2hm = e2_sum / n_upd, e2_hold_sum / n_upd
    duty = pr["duty"]
    probe = sigma ** 2 * duty * mask
    # Excess physical error in budgets (each parameter: one budget per unit e^2 after equalization)
    unit = env.curvature.sum(axis=0) / env.error_budget
    excess = unit * (e2m + probe)
    excess_hold = unit * e2hm
    eps_avg = env.param_base_errors + env.curvature @ (e2m + probe)
    eps_hold = env.param_base_errors + env.curvature @ e2hm
    per = {cl: dict(n=int((sc["cls"] == cl).sum()), steered=int((mask & (sc["cls"] == cl)).sum()),
                    excess=float(excess[sc["cls"] == cl].sum()), hold=float(excess_hold[sc["cls"] == cl].sum()),
                    tracking=float(excess[sc["cls"] == cl].sum() - probe[sc["cls"] == cl].sum()),
                    probe=float(probe[sc["cls"] == cl].sum()),
                    pred_steer=float(np.where(mask, pr["steer"], pr["hold"])[sc["cls"] == cl].sum()))
           for cl in CLASS_ORDER}
    res = dict(cfg, n_updates=n_upd, n_steered=int(mask.sum()), excess=float(excess[drifting].sum()),
               excess_hold=float(excess_hold[drifting].sum()), probe=float(probe.sum()),
               per_class=per, edr=edr / (n_upd * B), trace=trace,
               eps_avg=eps_avg.tolist(), eps_hold=eps_hold.tolist(), seconds=time.time() - t0)
    print(f"[{time.strftime('%H:%M:%S')}] {cfg['tag']}: excess {res['excess']:.3f} (hold {res['excess_hold']:.3f}, "
          f"probe {res['probe']:.3f}) steered {res['n_steered']} in {res['seconds']:.0f}s", flush=True)
    return res


def cfg_from(args):
    cfg = dict(DEFAULT)
    for k in DEFAULT:
        v = getattr(args, k, None)
        if v is not None:
            cfg[k] = v
    return cfg


def cmd_run(args):
    base = cfg_from(args)
    out = os.path.join(OUT_DIR, args.out)
    os.makedirs(OUT_DIR, exist_ok=True)
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)["tag"] for l in open(out) if l.strip()}
    jobs = []
    for scaling in args.scalings:
        for seed in args.seeds:
            for arm in args.arms:
                tag = f"{scaling}_tcal{base['t_cal_h']:g}_T{base['cycles']:.0e}_s{seed}_{arm}"
                if tag not in done:
                    jobs.append(dict(base, scaling=scaling, seed=seed, arm=arm, tag=tag))
    print(f"{len(jobs)} runs of {base['cycles']:.0e} cycles", flush=True)
    with Pool(min(args.procs, max(1, len(jobs))), maxtasksperchild=1) as pool, open(out, "a") as f:
        for r in pool.imap_unordered(run_arm, jobs):
            f.write(json.dumps(r) + "\n")
            f.flush()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=("magnitudes", "predict", "run", "plot"))
    for k, v in DEFAULT.items():
        p.add_argument(f"--{k.replace('_', '-')}", dest=k, type=type(v), default=None)
    p.add_argument("--scalings", nargs="+", default=["abs"])
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    p.add_argument("--arms", nargs="+", default=["all", "selected", "uniform"])
    p.add_argument("--procs", type=int, default=7)
    p.add_argument("--out", default="runs.jsonl")
    args = p.parse_args()
    {"magnitudes": cmd_magnitudes, "predict": cmd_predict, "run": cmd_run,
     "plot": lambda a: __import__("hardware_drift.plot_selective", fromlist=["main"]).main()}[args.mode](args)


if __name__ == "__main__":
    main()
