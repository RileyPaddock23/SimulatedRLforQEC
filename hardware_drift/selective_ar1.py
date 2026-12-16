"""
Selective steering v2: AR(1) drift, model-free SGD and Adam, batch shape and probe width chosen for least excess
================================================================================================================
Same device as selective_steering.py (d=5 surface code at scale 8e-4, two parameters per gate, one per qubit,
equalized sensitivities) and the same scoring as adam_arma.py, with these changes:

  drift    AR(1) (Ornstein-Uhlenbeck) per parameter, x(t + dt) = phi x(t) + s sqrt(1 - phi^2) n, phi = exp(-dt/tau),
           tau = TAU_H (default 6 h), 8 % chip-wide common mode (separate gate and qubit shared processes, same tau).
           The stationary variance s^2 matches Wu et al.'s noise-corrected Delta at the cadence it was measured:
           Wu's estimator Delta^2 = (1 h / T) sum (x_{j+1} - x_j)^2 over recalibrations L apart has expectation
           S(L) * 1 h / L, S(L) = 2 s^2 (1 - exp(-L / tau)), so s^2 = D_h L / (2 (1 - exp(-L / tau))) with
           D_h the class rate (rel scaling) times the per-parameter log-normal spread, L = 1 h for f01 and
           CZ phase, 6 h for CZ g, DRAG and pi amp. Sampled every DT_CYCLES = 1e4 cycles (<= any update
           period), linearly interpolated.
  start    the trajectory is stationary at -t_cal (30 min), the calibration is its value then plus sigma_cal
           noise, and the AR(1) is propagated exactly to t = 0. Offsets are relative to that calibration.
  agents   sgd   plain gradient steps, one learning rate for every parameter (no clipping)
           adam  the repo's Adam, lr 0.01
           each steering every candidate ("all") or a selected set ("sel"). No Kalman controller.
  choices  latency L = 1e4 cycles (10 ms) fixed. SGD: lr, B, S and sigma from a grid search of the exact
           linear-model prediction (constant gain g_i = lr k_i). Adam: B, S and sigma from a short closed-loop
           sweep. SGD's "sel" set: parameters whose predicted SGD cost beats holding at its own settings.
           Adam's "sel" set: parameters an optimal (Kalman) filter could steer for less than holding; if an
           optimal filter cannot, neither can Adam. The Kalman math is only used offline for this mask.

    python -m hardware_drift.selective_ar1 predict          SGD grid search, oracle selection   (seconds)
    python -m hardware_drift.selective_ar1 sweep            Adam (B, S, sigma) sweep, 20 s runs  (hours)
    python -m hardware_drift.selective_ar1 run              main arms, 100 s, 3 seeds           (hours)
    python -m hardware_drift.selective_ar1 summary
"""

import argparse
import itertools
import json
import os
import time
from multiprocessing import Pool

import numpy as np

from hardware_drift.selective_steering import (CLASS_ORDER, CPE, DEFAULT, HOUR, PAPER, device, kalman_schedule,
                                               response_constants, scenario, stream_for)

OUT_DIR = "runs/hardware_drift/selective_ar1"
DT_CYCLES = 10_000
CFG = dict(DEFAULT, scaling="rel", latency=10_000, tau_h=6.0, common_fraction=0.08)

# Grids. B even (antithetic pairs); S includes the one discarded cycle per block.
GRID_B = [2, 4, 6, 10, 16, 20, 30, 40, 60, 80, 100, 150, 200]
GRID_S = [50, 100, 150, 200, 300, 500, 700, 1000, 1500, 2000, 3000, 5000, 7000, 10000, 20000]
GRID_SIGMA = np.round(np.logspace(np.log10(0.02), np.log10(0.5), 15), 4)
GRID_LR = np.logspace(-2, 2.5, 46)


# ---------------------------------------------------------------------- AR(1) scenario

def ar1_scenario(env, seed, cfg):
    """scenario() plus the AR(1) constants: stationary variance var, short-lag diffusion D (tol^2 / cycle) and the
    offset variance P0 at the start of the run."""
    sc = scenario(env, seed, cfg)  # cls, D_h (class rate x spread^2, tol^2 / h), s_cal; its offsets are not used
    tau = cfg["tau_h"]
    L_h = np.array([PAPER[c]["hours"] / PAPER[c]["steps"] if c else 1.0 for c in sc["cls"]])
    var = sc["D_h"] * L_h / (2 * (1 - np.exp(-L_h / tau)))
    sc = dict(sc, L_h=L_h, var=var, tau_h=tau, D=2 * var / (tau * HOUR),
              P0=sc["s_cal"] ** 2 + 2 * var * (1 - np.exp(-cfg["t_cal_h"] / tau)))
    return sc


def hold_cost(sc, cfg):
    """Exact mean of (p_opt - calibration)^2 over the run: s_cal^2 + 2 var (1 - mean exp(-(t_cal + t) / tau))."""
    tau_c = sc["tau_h"] * HOUR
    T = cfg["cycles"]
    m = np.exp(-cfg["t_cal_h"] * HOUR / tau_c) * tau_c * (1 - np.exp(-T / tau_c)) / T
    return sc["s_cal"] ** 2 + 2 * sc["var"] * (1 - m)


def install_ar1(env, sc, seed, cfg):
    rng = np.random.default_rng([seed, 31])
    P, ng, c = env.num_params, env.num_gate_params, cfg["common_fraction"]
    tau_c = sc["tau_h"] * HOUR
    n = int(np.ceil(cfg["cycles"] / DT_CYCLES)) + 2
    phi, phi_cal = np.exp(-DT_CYCLES / tau_c), np.exp(-cfg["t_cal_h"] * HOUR / tau_c)
    # unit-variance processes: rows 0..P-1 local, P the shared gate process, P+1 the shared qubit process
    z = rng.standard_normal(P + 2)  # stationary at -t_cal
    shared_idx = np.where(np.arange(P) < ng, P, P + 1)
    amp = np.sqrt(sc["var"])

    def mix(z):
        return amp * (np.sqrt(c) * z[shared_idx] + np.sqrt(1 - c) * z[:P])

    cal = mix(z) + sc["s_cal"] * rng.standard_normal(P)
    z = phi_cal * z + np.sqrt(1 - phi_cal ** 2) * rng.standard_normal(P + 2)  # exact jump to t = 0
    x = np.empty((n, P), dtype=np.float32)
    kick = np.sqrt(1 - phi ** 2)
    for i in range(n):
        x[i] = mix(z) - cal
        z = phi * z + kick * rng.standard_normal(P + 2)
    dt_ep = DT_CYCLES / CPE

    def p_opt(t):
        u = min(max(float(t), 0.0) / dt_ep, n - 1.0)
        i = min(int(u), n - 2)
        f = u - i
        return (1.0 - f) * x[i] + f * x[i + 1]
    env._drift_opts = [lambda t: p_opt(t)[:ng], lambda t: p_opt(t)[ng:]]
    env.initial_offsets = np.zeros(P, dtype=np.float32)
    return x


# ---------------------------------------------------------------------- a-priori prediction

def timing(B, S, cfg):
    N = B * S
    T_u = N + cfg["latency"]
    return T_u, N / T_u, int(np.ceil(cfg["cycles"] / T_u))


def meas_noise(V1, k, B, S, sigma, cfg):
    """R_i: variance of one update's offset measurement (shot noise)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(k > 0, V1 / ((S - cfg["discard"]) * B * np.asarray(sigma) ** 2) / k ** 2, np.inf)


def sgd_cost(sc, k, V1, lr, B, S, sigma, cfg):
    """Mean excess per parameter (budgets) when steered by SGD with constant gain g = lr k: the exact mean over the
    run of V_{j+1} = (1 - g)^2 V_j + g^2 R + Q from V_0 = P0, plus drift within an update and the probe cost."""
    T_u, duty, n = timing(B, S, cfg)
    R = meas_noise(V1, k, B, S, sigma, cfg)
    Q = sc["D"] * T_u
    g = lr * k
    a = (1 - g) ** 2
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        Vinf = (g ** 2 * R + Q) / (1 - a)
        mean = Vinf + (sc["P0"] - Vinf) * (1 - a ** n) / (n * (1 - a))
    mean = np.where((g > 0) & (g < 1) & np.isfinite(R), mean, np.inf)
    return mean + Q / 2 + np.asarray(sigma) ** 2 * duty


def oracle_cost(sc, k, V1, B, S, sigma, cfg):
    """Mean excess per parameter if steered by the optimal (Kalman) filter: the best any controller could do."""
    T_u, duty, n = timing(B, S, cfg)
    R = meas_noise(V1, k, B, S, sigma, cfg)
    Rc = np.where(np.isfinite(R), R, 1.0)
    Q = sc["D"] * T_u
    _, prior = kalman_schedule(sc["P0"], Rc, Q, n)
    return np.where(np.isfinite(R), prior.mean(axis=0) + Q / 2 + np.asarray(sigma) ** 2 * duty, np.inf)


def setup(seed, cfg):
    env = device()
    stream = stream_for(env, seed)
    sc = ar1_scenario(env, seed, cfg)
    k, V1 = response_constants(env, stream)
    cand = (sc["cls"] != "") & stream.active_params & (k > 0)
    return env, stream, sc, k, V1, cand


def sgd_grid(sc, k, V1, cand, cfg):
    """Best (lr, B, S, sigma) for SGD, steering all candidates and steering only where it beats holding."""
    hold = hold_cost(sc, cfg)
    i = np.flatnonzero(cand)
    lr = GRID_LR[:, None]
    best = {m: (np.inf, None) for m in ("all", "sel")}
    for B, S, s in itertools.product(GRID_B, GRID_S, GRID_SIGMA):
        c = sgd_cost({"D": sc["D"][i], "P0": sc["P0"][i]}, k[i], V1[i], lr, B, S, s, cfg)  # (lr, params)
        tot = {"all": c.sum(axis=1), "sel": np.minimum(c, hold[i]).sum(axis=1)}
        for m in best:
            j = int(np.argmin(tot[m]))
            if tot[m][j] < best[m][0]:
                best[m] = (float(tot[m][j]), dict(lr=float(GRID_LR[j]), B=B, S=S, sigma=float(s)))
    out = {}
    for m, (tot, p) in best.items():
        c = sgd_cost(sc, k, V1, p["lr"], p["B"], p["S"], p["sigma"], cfg)
        mask = cand & ((c < hold) if m == "sel" else True)
        out[m] = dict(p, pred_total=tot, pred_hold=float(hold[cand].sum()), n_steered=int(mask.sum()),
                      per_class={cl: dict(n=int((cand & (sc["cls"] == cl)).sum()),
                                          steered=int((mask & (sc["cls"] == cl)).sum()),
                                          steer=float(np.where(mask, c, hold)[cand & (sc["cls"] == cl)].sum()),
                                          hold=float(hold[cand & (sc["cls"] == cl)].sum()),
                                          gain=float(np.median(p["lr"] * k[cand & (sc["cls"] == cl)])))
                                 for cl in CLASS_ORDER})
    return out


def sigma_vec(cfg, cls):
    """Probe width per parameter: cfg["sigma_cls"][class] where given (per-class arms), else cfg["sigma"]."""
    per = cfg.get("sigma_cls") or {}
    return np.array([per.get(c, cfg["sigma"]) for c in cls], dtype=np.float32)


def masks_for(arm, sc, k, V1, cand, cfg, sigma=None):
    """The steering mask of an arm at its settings in cfg."""
    if arm["mask"] == "all":
        return cand
    sigma = cfg["sigma"] if sigma is None else sigma
    hold = hold_cost(sc, cfg)
    if arm["agent"] == "sgd":
        c = sgd_cost(sc, k, V1, arm["lr"], cfg["B"], cfg["S"], sigma, cfg)
    else:
        c = oracle_cost(sc, k, V1, cfg["B"], cfg["S"], sigma, cfg)
    return cand & (c < hold)


def sgd_grid_per_class(sc, k, V1, cand, cfg):
    """Best (lr, B, S) for SGD on the selected set with a probe width chosen per class."""
    hold = hold_cost(sc, cfg)
    i = np.flatnonzero(cand)
    cl = sc["cls"][i]
    classes = [c for c in CLASS_ORDER if (cl == c).any()]
    sub = {"D": sc["D"][i], "P0": sc["P0"][i]}
    best = (np.inf, None)
    for B, S in itertools.product(GRID_B, GRID_S):
        C = np.stack([np.minimum(sgd_cost(sub, k[i], V1[i], GRID_LR[:, None], B, S, s, cfg), hold[i])
                      for s in GRID_SIGMA])  # (sigma, lr, params)
        per = np.stack([C[:, :, cl == c].sum(axis=2) for c in classes], axis=-1)  # (sigma, lr, class)
        tot = per.min(axis=0).sum(axis=1)
        j = int(np.argmin(tot))
        if tot[j] < best[0]:
            js = per[:, j, :].argmin(axis=0)
            best = (float(tot[j]), dict(lr=float(GRID_LR[j]), B=B, S=S, sigma=float(GRID_SIGMA[js[0]]),
                                        sigma_cls={c: float(GRID_SIGMA[js[n]]) for n, c in enumerate(classes)}))
    return dict(best[1], pred_total=best[0])


def oracle_sigma_per_class(sc, k, V1, cand, B, S, cfg):
    """Probe width per class minimizing the optimal-filter cost on the selected set (used for Adam)."""
    hold = hold_cost(sc, cfg)
    C = np.stack([np.minimum(oracle_cost(sc, k, V1, B, S, s, cfg), hold) for s in GRID_SIGMA])
    out = {}
    for c in CLASS_ORDER:
        m = cand & (sc["cls"] == c)
        if m.any():
            out[c] = float(GRID_SIGMA[int(np.argmin(C[:, m].sum(axis=1)))])
    return out


# ---------------------------------------------------------------------- closed loop

def run_arm(cfg):
    from run_experiment import make_agent
    t0 = time.time()
    seed = cfg["seed"]
    env, stream, sc, k, V1, cand = setup(seed, cfg)
    install_ar1(env, sc, seed, cfg)
    B, S, L = cfg["B"], cfg["S"], cfg["latency"]
    sigma = sigma_vec(cfg, sc["cls"])
    mask = masks_for(cfg, sc, k, V1, cand, cfg, sigma)
    agent = make_agent(stream, seed=seed, steer_mask=mask, sigma_init=cfg["sigma"], sigma_min=0.0, sigma_max=10.0,
                       lr_mu=cfg["lr"], lr_sigma=0.0)
    agent.sigma = sigma.copy()
    if cfg["agent"] == "sgd":
        agent.use_adam, agent.grad_clip = False, 0.0
    unit = env.curvature.sum(axis=0) / env.error_budget  # budgets per unit e^2 (1 after equalization)
    cls = sc["cls"]
    drifting = cls != ""
    _, _, n_upd = timing(B, S, cfg)
    half = n_upd // 2
    every = max(1, n_upd // 400)

    hw_mu = np.zeros(env.num_params, dtype=np.float32)
    stream.reset(hw_mu)
    acc = {key: {p: np.zeros(env.num_params) for p in ("mean", "insitu", "hold")} for key in ("all", "late")}
    cyc = {"all": 0, "late": 0}
    edr = {key: {"probe": [0.0, 0], "mean": [0.0, 0]} for key in ("all", "late")}
    trace = {k_: [] for k_ in ("cycle", "mean", "insitu", "hold", "mean_cls", "insitu_cls", "hold_cls")}

    def new_bin():
        return {p: np.zeros(env.num_params) for p in ("mean", "insitu", "hold")} | {"c": 0, "c0": stream.cycle}

    bin_acc = new_bin()
    for n in range(n_upd):
        keys = ("all", "late") if n >= half else ("all",)
        agent.mu = hw_mu.copy()
        z = agent.sample_directions(B, antithetic=True)
        cands = hw_mu + sigma * z
        obs = np.empty((B, stream.num_detectors), dtype=np.float32)
        for b in range(B):
            c_start = stream.cycle
            blk = stream.run_cycles(cands[b], S)
            obs[b] = blk.detection_events[cfg["discard"]:].mean(axis=(0, 1))
            p = env.get_drift_opt(stream.time_of(c_start + S / 2))
            e = {"insitu": (cands[b] - p) ** 2, "mean": (hw_mu - p) ** 2, "hold": p.astype(np.float64) ** 2}
            ev = float(blk.detection_events.sum()), blk.detection_events.size
            for key in keys:
                for p_ in e:
                    acc[key][p_] += S * e[p_]
                edr[key]["probe"][0] += ev[0]
                edr[key]["probe"][1] += ev[1]
            for p_ in e:
                bin_acc[p_] += S * e[p_]
        agent.update(cands, obs)
        c_start = stream.cycle
        blk = stream.run_cycles(hw_mu, L)  # latency: the hardware runs the mean
        p = env.get_drift_opt(stream.time_of(c_start + L / 2))
        e = {"insitu": (hw_mu - p) ** 2, "mean": (hw_mu - p) ** 2, "hold": p.astype(np.float64) ** 2}
        ev = float(blk.detection_events.sum()), blk.detection_events.size
        for key in keys:
            for p_ in e:
                acc[key][p_] += L * e[p_]
            edr[key]["mean"][0] += ev[0]
            edr[key]["mean"][1] += ev[1]
            cyc[key] += B * S + L
        for p_ in e:
            bin_acc[p_] += L * e[p_]
        bin_acc["c"] += B * S + L
        if (n + 1) % every == 0:
            trace["cycle"].append((bin_acc["c0"] + stream.cycle) / 2)
            for p_ in ("mean", "insitu", "hold"):
                e2 = bin_acc[p_] / bin_acc["c"]
                trace[p_].append(float((unit * e2)[drifting].sum()))
                trace[f"{p_}_cls"].append({cl: float((unit * e2)[cls == cl].sum()) for cl in CLASS_ORDER})
            bin_acc = new_bin()
        hw_mu = agent.mu.astype(np.float32).copy()

    out = {}
    for key in ("all", "late"):
        e2 = {p_: acc[key][p_] / cyc[key] for p_ in ("mean", "insitu", "hold")}
        out[key] = dict(
            excess={p_: float((unit * e2[p_])[drifting].sum()) for p_ in e2},
            per_class={cl: {p_: float((unit * e2[p_])[cls == cl].sum()) for p_ in e2} for cl in CLASS_ORDER},
            edr_probe=edr[key]["probe"][0] / max(1, edr[key]["probe"][1]),
            edr_mean=edr[key]["mean"][0] / max(1, edr[key]["mean"][1]),
            eps={p_: (env.param_base_errors + env.curvature @ e2[p_]).tolist() for p_ in e2},
        )
    res = dict(cfg, n_updates=n_upd, n_steered=int(mask.sum()),
               steered_by_class={cl: int((mask & (cls == cl)).sum()) for cl in CLASS_ORDER},
               pred_hold=float(hold_cost(sc, cfg)[cand].sum()), scores=out, trace=trace, seconds=time.time() - t0)
    s = out["all"]
    print(f"[{time.strftime('%H:%M:%S')}] {cfg['tag']}: hold {s['excess']['hold']:.2f}  mean {s['excess']['mean']:.2f}"
          f"  in situ {s['excess']['insitu']:.2f}  ({n_upd} updates, {mask.sum()} steered, {res['seconds']:.0f}s)",
          flush=True)
    return res


def run_jobs(jobs, path, procs):
    done = {json.loads(l)["tag"] for l in open(path) if l.strip()} if os.path.exists(path) else set()
    jobs = [j for j in jobs if j["tag"] not in done]
    print(f"{len(jobs)} runs -> {path}", flush=True)
    if not jobs:
        return
    with Pool(min(procs, len(jobs)), maxtasksperchild=1) as pool, open(path, "a") as f:
        for r in pool.imap_unordered(run_arm, jobs):
            f.write(json.dumps(r) + "\n")
            f.flush()


# ---------------------------------------------------------------------- commands

def cmd_predict(args):
    cfg = dict(CFG, tau_h=args.tau_h)
    _, _, sc, k, V1, cand = setup(1, cfg)
    t0 = time.time()
    res = {"sgd": sgd_grid(sc, k, V1, cand, cfg)}
    hold = hold_cost(sc, cfg)
    print(f"SGD grid search ({time.time() - t0:.0f}s), tau = {cfg['tau_h']} h, hold total {hold[cand].sum():.3f}")
    for m, r in res["sgd"].items():
        print(f"  {m}: lr {r['lr']:.3g}  B {r['B']}  S {r['S']}  sigma {r['sigma']:.3g}  -> predicted {r['pred_total']:.3f}"
              f"  ({r['n_steered']} steered)")
        for cl, c in r["per_class"].items():
            print(f"      {cl:>9} {c['steered']:3d}/{c['n']:3d}  steer/hold {c['steer']:.3f} / {c['hold']:.3f}"
                  f"  gain {c['gain']:.2e}")
    # Oracle: best any filter could do, on the same grid (for reference and the Adam mask)
    best = (np.inf, None)
    for B, S, s in itertools.product(GRID_B[::2], GRID_S[::2], GRID_SIGMA[::2]):  # coarser: the filter is a loop
        c = oracle_cost(sc, k, V1, B, S, s, cfg)
        t = np.minimum(c, hold)[cand].sum()
        if t < best[0]:
            best = (float(t), dict(B=B, S=S, sigma=float(s)))
    res["oracle_sel"] = dict(best[1], pred_total=best[0])
    print(f"  optimal-filter reference (sel): {best[1]} -> {best[0]:.3f}")
    os.makedirs(OUT_DIR, exist_ok=True)
    json.dump(res, open(os.path.join(OUT_DIR, f"predict_tau{cfg['tau_h']:g}.json"), "w"), indent=1)


ADAM_SWEEPS = [dict(B=[10, 20, 40], S=[200, 500, 1500], sigma=[0.05, 0.1, 0.2]),
               dict(B=[40, 80], S=[1500, 3000, 6000], sigma=[0.1, 0.15, 0.2])]  # extends past B S = 6e4


def cmd_sweep(args):
    jobs = []
    grid = sorted({t for g in ADAM_SWEEPS for t in itertools.product(g["B"], g["S"], g["sigma"])})
    for B, S, s in grid:
        jobs.append(dict(CFG, cycles=args.cycles, agent="adam", mask="sel", lr=0.01, B=B, S=S, sigma=s, seed=1,
                         tag=f"adam_sel_B{B}_S{S}_s{s:g}_T{args.cycles:.0e}"))
    run_jobs(jobs, os.path.join(OUT_DIR, "adam_sweep.jsonl"), args.procs)


def best_adam():
    rs = [json.loads(l) for l in open(os.path.join(OUT_DIR, "adam_sweep.jsonl")) if l.strip()]
    r = min(rs, key=lambda r: r["scores"]["all"]["excess"]["insitu"])
    return dict(B=r["B"], S=r["S"], sigma=r["sigma"])


def cmd_run(args):
    pred = json.load(open(os.path.join(OUT_DIR, "predict_tau6.json")))
    adam = best_adam()
    jobs = []
    for seed in args.seeds:
        for mask in ("all", "sel"):
            p = pred["sgd"][mask]
            jobs.append(dict(CFG, cycles=args.cycles, agent="sgd", mask=mask, lr=p["lr"], B=p["B"], S=p["S"],
                             sigma=p["sigma"], seed=seed, tag=f"sgd_{mask}_s{seed}"))
            jobs.append(dict(CFG, cycles=args.cycles, agent="adam", mask=mask, lr=0.01, seed=seed, **adam,
                             tag=f"adam_{mask}_s{seed}"))
    run_jobs(jobs, os.path.join(OUT_DIR, "runs.jsonl"), args.procs)


ADAM_FIRST = dict(B=40, S=1500, sigma=0.1)  # the first sweep's choice, used by the "adam_{mask}_s{seed}" runs


def cmd_extra(args):
    """tau = 1 h and per-class sigma arms (selected masks), and the Adam arms again if the extended sweep moved
    Adam's best (B, S, sigma)."""
    jobs = []
    adam = best_adam()
    # tau = 1 h: SGD settings re-optimized for it, Adam at its tau = 6 h sweep optimum
    path1 = os.path.join(OUT_DIR, "predict_tau1.json")
    if not os.path.exists(path1):
        cmd_predict(argparse.Namespace(tau_h=1.0))
    p1 = json.load(open(path1))["sgd"]["sel"]
    # per-class sigma
    cfg6 = dict(CFG)
    _, _, sc, k, V1, cand = setup(1, cfg6)
    pcs_path = os.path.join(OUT_DIR, "per_class_sigma.json")
    if os.path.exists(pcs_path):
        pcs = json.load(open(pcs_path))
    else:
        pcs = {"sgd": sgd_grid_per_class(sc, k, V1, cand, cfg6),
               "adam": dict(adam, sigma_cls=oracle_sigma_per_class(sc, k, V1, cand, adam["B"], adam["S"], cfg6))}
        json.dump(pcs, open(pcs_path, "w"), indent=1)
    print("per-class sigma:", json.dumps(pcs), flush=True)
    for seed in args.seeds:
        jobs.append(dict(CFG, cycles=args.cycles, tau_h=1.0, agent="sgd", mask="sel", lr=p1["lr"], B=p1["B"],
                         S=p1["S"], sigma=p1["sigma"], seed=seed, tag=f"sgd_sel_tau1_s{seed}"))
        jobs.append(dict(CFG, cycles=args.cycles, tau_h=1.0, agent="adam", mask="sel", lr=0.01, seed=seed, **adam,
                         tag=f"adam_sel_tau1_s{seed}"))
        # No SGD per-class arm: the per-class grid search picks the same sigma for CZ g and CZ phase (the only
        # steered classes) as the single-sigma optimum, so it would repeat sgd_sel exactly.
        q = pcs["adam"]
        jobs.append(dict(CFG, cycles=args.cycles, agent="adam", mask="sel", lr=0.01, B=q["B"], S=q["S"],
                         sigma=q["sigma"], sigma_cls=q["sigma_cls"], seed=seed, tag=f"adam_sel_pcs_s{seed}"))
        if adam != ADAM_FIRST:
            for mask in ("sel", "all"):
                jobs.append(dict(CFG, cycles=args.cycles, agent="adam", mask=mask, lr=0.01, seed=seed, **adam,
                                 tag=f"adam2_{mask}_s{seed}"))
    run_jobs(jobs, os.path.join(OUT_DIR, "runs.jsonl"), args.procs)


def crosstalk_job(job):
    """Frozen offsets e (no drift, mu held at 0): the spread of the agent's gradient estimates over many batches,
    against the shot-noise prediction V1 / ((S - 1) B sigma^2) used by every a-priori cost in this module, and the
    analytic cross-talk + own-signal terms (2/B) sum_{l != i} K_il^2 e_l^2 + (4/B) k_i^2 e_i^2."""
    from run_experiment import make_agent
    cfg = dict(CFG, **{k_: job[k_] for k_ in ("B", "S", "sigma", "agent", "mask", "lr")})
    env, stream, sc, k, V1, cand = setup(1, cfg)
    rng = np.random.default_rng([job["rep_seed"], 41])
    e = (job["scale"] * np.sqrt(sc["P0"]) * rng.standard_normal(env.num_params)).astype(np.float32)
    ng = env.num_gate_params
    env._drift_opts = [lambda t: e[:ng], lambda t: e[ng:]]
    env.initial_offsets = np.zeros(env.num_params, dtype=np.float32)
    B, S, sigma = cfg["B"], cfg["S"], cfg["sigma"]
    mask = masks_for(cfg, sc, k, V1, cand, cfg)
    agent = make_agent(stream, seed=job["rep_seed"], steer_mask=mask, sigma_init=sigma, sigma_min=sigma,
                       sigma_max=sigma, lr_mu=0.0, lr_sigma=0.0)
    agent.use_adam, agent.grad_clip = False, 0.0
    mu = np.zeros(env.num_params, dtype=np.float32)
    stream.reset(mu)
    G = np.empty((job["reps"], env.num_params))
    for r in range(job["reps"]):
        agent.mu = mu.copy()
        z = agent.sample_directions(B, antithetic=True)
        cands = mu + sigma * z
        obs = np.empty((B, stream.num_detectors), dtype=np.float32)
        for b in range(B):
            obs[b] = stream.run_cycles(cands[b], S).detection_events[cfg["discard"]:].mean(axis=(0, 1))
        agent.update(cands, obs)
        G[r] = agent.last_grad_mu
    var, mean = G.var(axis=0, ddof=1), G.mean(axis=0)
    shot = V1 / ((S - cfg["discard"]) * B * sigma ** 2)
    # analytic cross-talk from the a-priori K (one parameter per gate), mapped to this device: both parameters of a
    # gate share the gate's row, so a gate's two parameters leak into each other with K = k
    Kf = _full_K(env, stream)
    e2 = (e.astype(float) ** 2) * mask
    cross = (2 / B) * ((Kf ** 2) @ e2 - np.diag(Kf) ** 2 * e2)
    own = (4 / B) * k ** 2 * e.astype(float) ** 2
    out = {}
    for c in CLASS_ORDER:
        m = mask & (sc["cls"] == c)
        if not m.any():
            continue
        out[c] = dict(n=int(m.sum()), var_over_shot=float(np.mean(var[m] / shot[m])),
                      var_over_shot_se=float(np.std(var[m] / shot[m]) / np.sqrt(m.sum())),
                      pred_cross_over_shot=float(np.mean(cross[m] / shot[m])),
                      pred_own_over_shot=float(np.mean(own[m] / shot[m])),
                      slope=float((mean[m] * e[m]).sum() / (k[m] * e[m] ** 2).sum()) if job["scale"] > 0 else None)
    res = dict(job, per_class=out)
    print(f"[{time.strftime('%H:%M:%S')}] crosstalk {job['tag']}: " +
          "  ".join(f"{c} {v['var_over_shot']:.3f}±{v['var_over_shot_se']:.3f} (x {v['pred_cross_over_shot']:.1e})"
                    for c, v in out.items()), flush=True)
    return res


def _full_K(env, stream):
    from run_streaming_experiment import param_kinds
    from hardware_drift.selective_steering import CONST
    c = dict(np.load(CONST, allow_pickle=True))
    env1 = device(params_per_gate=1)
    s1 = stream_for(env1, 0)
    tracked1 = np.isin(param_kinds(env1), ["2q", "1q", "qubit"]) & s1.active_params
    pos = -np.ones(env1.num_params, dtype=int)
    pos[tracked1] = np.arange(tracked1.sum())
    ppg, ng, ng1 = env.blocks[0].params_per_owner, env.num_gate_params, env1.num_gate_params
    m = np.array([i // ppg if i < ng else ng1 + (i - ng) for i in range(env.num_params)])
    p = pos[m]
    ok = p >= 0
    Kf = np.zeros((env.num_params, env.num_params))
    Kf[np.ix_(ok, ok)] = c["K"][np.ix_(p[ok], p[ok])]
    return Kf


CROSSTALK = {"sgd_sel": dict(agent="sgd", mask="sel", lr=0.794, B=30, S=700, sigma=0.126),
             "sgd_all": dict(agent="sgd", mask="all", lr=1.0, B=10, S=5000, sigma=0.1),
             "adam_sel": dict(agent="adam", mask="sel", lr=0.01, B=40, S=1500, sigma=0.1)}


def cmd_crosstalk(args):
    path = os.path.join(OUT_DIR, "crosstalk.jsonl")
    done = {json.loads(l)["tag"] for l in open(path) if l.strip()} if os.path.exists(path) else set()
    jobs = [dict(v, scale=sc, reps=200, rep_seed=5, tag=f"{name}_e{sc:g}") for name, v in CROSSTALK.items()
            for sc in (0.0, 0.5, 1.0)]
    jobs = [j for j in jobs if j["tag"] not in done]
    print(f"{len(jobs)} cross-talk jobs", flush=True)
    with Pool(min(args.procs, max(1, len(jobs))), maxtasksperchild=1) as pool, open(path, "a") as f:
        for r in pool.imap_unordered(crosstalk_job, jobs):
            f.write(json.dumps(r) + "\n")
            f.flush()


def cmd_summary(args):
    for name in ("adam_sweep", "runs"):
        path = os.path.join(OUT_DIR, f"{name}.jsonl")
        if not os.path.exists(path):
            continue
        print(f"\n{name}")
        rs = sorted((json.loads(l) for l in open(path) if l.strip()), key=lambda r: r["tag"])
        for r in rs:
            s, late = r["scores"]["all"]["excess"], r["scores"]["late"]["excess"]
            rr = lambda x: (x["hold"] - x["insitu"]) / x["hold"]
            print(f"  {r['tag']:>34}: hold {s['hold']:7.2f}  mean {s['mean']:6.2f}  in situ {s['insitu']:6.2f}"
                  f"  r {rr(s):.2f} (late {rr(late):.2f})  steered {r['n_steered']}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=("predict", "sweep", "run", "extra", "crosstalk", "summary"))
    p.add_argument("--tau_h", type=float, default=6.0)
    p.add_argument("--cycles", type=float, default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--procs", type=int, default=7)
    args = p.parse_args()
    if args.cycles is None:
        args.cycles = 2e7 if args.mode == "sweep" else CFG["cycles"]
    {"predict": cmd_predict, "sweep": cmd_sweep, "run": cmd_run, "extra": cmd_extra, "crosstalk": cmd_crosstalk,
     "summary": cmd_summary}[args.mode](args)


if __name__ == "__main__":
    main()
