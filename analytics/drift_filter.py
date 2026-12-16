"""
Drift spectra as the agent sees them, and the RL controller as a linear filter
==============================================================================
Companion to drift_spectra.py (same streaming protocol: d=5 surface code, gate + qubit
parameters, B=20 x S=500, latency 10k cycles, sigma 0.1, equalized sensitivity).

  spectra   Step 1. The drift's spectrum estimated from realizations over one run's window
            (periodogram, Hann window, mean removed, averaged over 200 parameters x 4 seeds),
            next to the theoretical spectrum, for the epoch model (30 epochs, sampled every
            epoch) and the streaming model (1M cycles, sampled every 1000 cycles). Also the
            fraction of the drift's variance that actually moves inside the window,
            E[var over the window] / sigma^2, and (streaming) the cost of holding the t = 0
            calibration relative to the r reference, E[(p(t) - p(0))^2] / 2 sigma^2.

  identify  Step 2a. Long streaming runs (default 50M cycles = 2500 updates) under broadband
            1/f drift (alpha = 1 over 1e-9 .. 5e-4 / cycle) with the applied mean mu_n and the
            optimum p_n recorded every update, for several controllers.

  fit       Step 2b. Per controller: the update law E[dmu | e] (is it linear?), a first-order
            fit  mu_{n+1} = mu_n - g (mu_n - p_n) + w_n  per parameter kind (gain g, noise
            variance q), the measured transfer function H(f) = S_mu,p / S_p and coherence next
            to the fitted model's, and the tracking-error spectrum split into lag and noise.
            Then the fitted linear surrogate of the sweep controller (Adam lr 0.01, A = 1) is run
            on the 1M-cycle protocol for every drift in drift_spectra.py and its predicted r is
            compared with the measured one.

    python analytics/drift_filter.py identify      # ~25 min
    python analytics/drift_filter.py spectra
    python analytics/drift_filter.py fit
"""

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import scipy.signal as si

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from drift_spectra import ALPHAS, CYCLES, EPOCH, SEEDS, STREAM_CFG, STREAM_OUT, STREAM_PERIODS, psd_ar1, psd_arma  # noqa: E402

CPE = 1_000_000.0
ID_DIR = "runs/streaming/drift_filter"
GEOM = "runs/streaming/drift_filter/geometry.npz"
FIG_SPECTRA = "figures/streaming/drift_spectra_in_run.png"
FIG_FILTER = "figures/streaming/rl_filter.png"
KINDS = ("2q", "1q", "qubit")
T_U = STREAM_CFG["B"] * STREAM_CFG["S"] + STREAM_CFG["latency"]
N_BATCH = STREAM_CFG["B"] * STREAM_CFG["S"]

# Identification controllers: tag -> (optimizer, lr, amplitude)
CONTROLLERS = {
    "adam0.01_A1": ("adam", 0.01, 1.0),
    "adam0.01_A0.5": ("adam", 0.01, 0.5),
    "adam0.01_A2": ("adam", 0.01, 2.0),
    "sgd0.003_A1": ("sgd", 0.003, 1.0),
    "sgd0.01_A1": ("sgd", 0.01, 1.0),
}
SWEEP_CONTROLLER = "adam0.01_A1"
GRAY, INK = "#6b6a63", "#1f1f1e"
CTRL_COLOR = {"adam0.01_A1": "#2a78d6", "adam0.01_A0.5": "#6da7ec", "adam0.01_A2": "#0d366b",
              "sgd0.003_A1": "#eb6834", "sgd0.01_A1": "#a8431b"}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _ramp(n):
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blues", ["#9cc3f2", "#2a78d6", "#0d366b"])
    return [cmap(x) for x in np.linspace(0, 1, n)]


# ---------------------------------------------------------------------- drift models outside the env

def stream_model(fam, value, amplitude=1.0, max_cycles=CYCLES):
    """The streaming drift of drift_spectra.py for one sweep value (period in cycles, or alpha)."""
    from code_envs.noise_envs import Ar1Drift, PowerLawDrift, SinusoidalDrift
    from streaming_schedule_sweep import PL_BAND, PL_DT
    if fam == "sin":
        return SinusoidalDrift(CPE / value, amplitude, random_phase=True)
    if fam == "ar1":
        tau, sd = value / (2 * np.pi * CPE), amplitude / np.sqrt(2)
        return Ar1Drift((tau, tau), (sd, sd), max_epochs=int(np.ceil(max_cycles / CPE)) + 1)
    return PowerLawDrift(value, amplitude / np.sqrt(2), PL_BAND[0] * CPE, PL_BAND[1] * CPE, PL_DT / CPE,
                         max_cycles / CPE)


def epoch_model(fam, value):
    from code_envs.noise_envs import Ar1Drift, ArmaDrift, SinusoidalDrift
    sig = EPOCH["sigma"]
    if fam == "sin":  # steerability.py uses phase 0 for every parameter; random phase here for an ensemble
        return SinusoidalDrift(value, EPOCH["A"], random_phase=True)
    if fam == "ar1":
        return Ar1Drift((value, value), (sig, sig), max_epochs=EPOCH["run"] + 1)
    return ArmaDrift(alpha=value, white_fraction=0.0, sigma=sig, common_fraction=0.0, max_epochs=EPOCH["run"] + 1)


def sample(model, times, n_params=200, seed=0):
    """p_opt at the given times (model units), shape (n_params, len(times))."""
    p = model.build(n_params, 1, np.random.default_rng([seed, 11]))
    return np.stack([p(t) for t in times], axis=1).astype(float)


# ---------------------------------------------------------------------- step 1: in-run spectra

def in_run(fam, value, model_kind):
    """(f, mean periodogram, moving-variance fraction, hold-cost fraction) over one run's window."""
    if model_kind == "epoch":
        times, fs, var = np.arange(EPOCH["run"], dtype=float), 1.0, EPOCH["sigma"] ** 2
        mk = lambda: epoch_model(fam, value)
    else:
        n = CYCLES // 1000
        times, fs, var = np.arange(n) * 1000.0 / CPE, 1e-3, 0.5
        mk = lambda: stream_model(fam, value)
    P, mv, hold = [], [], []
    for seed in SEEDS:
        x = sample(mk(), times, seed=seed)
        f, pxx = si.periodogram(x, fs=fs, window="hann", detrend="constant", axis=-1)
        P.append(pxx.mean(axis=0))
        mv.append(x.var(axis=1).mean() / var)
        if model_kind == "streaming":
            start = int(STREAM_CFG["burn"] * T_U / 1000)  # the scored window
            hold.append(((x[:, start:] - x[:, :1]) ** 2).mean() / (2 * var))
    return f[1:], np.mean(P, axis=0)[1:], float(np.mean(mv)), (float(np.mean(hold)) if hold else None)


def theory(fam, value, f, model_kind):
    if model_kind == "epoch":
        sig = EPOCH["sigma"]
        if fam == "ar1":
            return psd_ar1(f, value, sig)
        return psd_arma(f, value, sig, 1.0)
    from code_envs.noise_envs import PowerLawDrift
    from streaming_schedule_sweep import PL_BAND, PL_DT
    if fam == "ar1":
        return psd_ar1(f, value / (2 * np.pi), np.sqrt(0.5))
    return PowerLawDrift(value, np.sqrt(0.5), *PL_BAND, dt=PL_DT, max_epochs=1).psd(f)


def plot_spectra():
    from steerability import FREQS
    plt = _plt()
    fams = {"epoch": {"sin": FREQS, "ar1": [1 / (2 * np.pi * f) for f in FREQS], "arma": ALPHAS},
            "streaming": {"sin": STREAM_PERIODS, "ar1": STREAM_PERIODS, "arma": ALPHAS}}
    fig, axes = plt.subplots(3, 4, figsize=(22, 13), dpi=130, gridspec_kw={"width_ratios": [1.2, 0.8, 1.2, 0.8]})
    for col, mk in ((0, "epoch"), (2, "streaming")):
        T = EPOCH["run"] if mk == "epoch" else CYCLES
        unit = "cycles / epoch" if mk == "epoch" else "1 / cycle"
        for row, fam in enumerate(("sin", "ar1", "arma")):
            vals = fams[mk][fam]
            # dark = slow drift in every panel (values ascend fast -> slow, except the epoch sinusoid's frequencies)
            ramp = _ramp(len(vals))
            cols = dict(zip(vals, ramp[::-1] if (mk == "epoch" and fam == "sin") else ramp))
            top = 0.0
            ax, axv = axes[row, col], axes[row, col + 1]
            xs, mvs, holds = [], [], []
            for v in vals:
                f, pxx, mv, hold = in_run(fam, v, mk)
                c = cols[v]
                ax.plot(f, pxx, color=c, lw=1.6, marker="o" if mk == "epoch" else None, ms=3)
                top = max(top, float(pxx.max()))
                if fam != "sin":
                    ff = np.logspace(np.log10(f[0]) - 1.5, np.log10(f[-1]), 400)
                    ax.plot(ff, theory(fam, v, ff, mk), color=c, lw=1.0, ls="--", alpha=0.8)
                else:
                    fv = v if mk == "epoch" else 1 / v
                    ax.axvline(fv, color=c, lw=0.8, ls=":", alpha=0.8)
                x = v if fam == "arma" else (v if mk == "epoch" and fam == "sin" else
                                             1 / (2 * np.pi * v) if mk == "epoch" else 1 / v)
                xs.append(x)
                mvs.append(mv)
                holds.append(hold)
                axv.plot(x, mv, "o", color=c, ms=7, mec="white", mew=1.2, zorder=3)
                if hold is not None:
                    axv.plot(x, hold, "o", mfc="white", mec=c, mew=1.4, ms=6, zorder=3)
            idx = np.argsort(xs)
            axv.plot(np.array(xs)[idx], np.array(mvs)[idx], color=GRAY, lw=1.1, zorder=1)
            if holds[0] is not None:
                axv.plot(np.array(xs)[idx], np.array(holds)[idx], color=GRAY, lw=1.1, ls="--", zorder=1)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.axvline(1 / T, color=GRAY, ls=":", lw=1.1)
            ax.set_xlabel(f"Frequency $f$ ({unit})")
            ax.set_ylabel("PSD (tolerance$^2$ / frequency unit)")
            ax.grid(True, ls="--", alpha=0.35)
            lo = min(ax.get_xlim()[0], 1 / T / 3)
            ax.set_xlim(lo, f[-1] * 1.05)
            ax.set_ylim(top * 1e-9, top * 5)  # slow sinusoids leave numerically-zero bins far below
            axv.set_ylim(-0.03, 1.08)
            axv.axhline(1, color=GRAY, ls=":", lw=1)
            axv.grid(True, ls="--", alpha=0.35)
            if fam != "arma":
                axv.set_xscale("log")
            axv.set_xlabel({"sin": f"Drift frequency ({unit})", "ar1": f"Corner $f_c$ ({unit})",
                            "arma": "Spectral exponent $\\alpha$"}[fam])
            axv.set_ylabel("Fraction")
            name = {"sin": "Sinusoid", "ar1": "AR(1)", "arma": "$1/f^\\alpha$"}[fam]
            ax.set_title(f"{mk.capitalize()}: {name}, in-run estimate (solid) vs theory (dashed)", fontsize=10)
        axes[0, col].plot([], [], color=GRAY, ls=":", label=f"1 / run length")
        axes[0, col].legend(fontsize=8, loc="lower left")
        axes[0, col + 1].plot([], [], "o-", color=GRAY, label="variance moving inside the run / $\\sigma^2$")
        if mk == "streaming":
            axes[0, col + 1].plot([], [], "o--", color=GRAY, mfc="white",
                                  label="cost of holding $p(0)$ / r reference $2\\sigma^2$")
        axes[0, col + 1].legend(fontsize=8, loc="center left")
    fig.suptitle("Drift spectra as the agent sees them: one run's window (epoch: 30 epochs at 1 / epoch; "
                 "streaming: 1M cycles at 1 / 1000 cycles), 200 parameters x 4 seeds", fontsize=12, fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(FIG_SPECTRA), exist_ok=True)
    plt.savefig(FIG_SPECTRA, dpi=130)
    plt.close()
    print(f"Saved '{FIG_SPECTRA}'")


# ---------------------------------------------------------------------- step 2a: identification runs

def _identify(job):
    from streaming_schedule_sweep import run_loop
    tag, cycles = job
    opt, lr, A = CONTROLLERS[tag]
    response = None
    if opt == "sgd":
        with open("runs/streaming/schedule_sweep_response.json") as f:
            response = json.load(f)["k"]
    cfg = dict(STREAM_CFG, drift="powerlaw", alpha=1.0, period=1e6, seed=1, optimizer=opt, lr=lr, amplitude=A,
               response=response, min_cycles=float(cycles), trace=True)
    t0 = time.time()
    r = run_loop(cfg)
    tr = r.pop("trace")
    np.savez_compressed(os.path.join(ID_DIR, f"{tag}.npz"), kinds=r.pop("kinds"), **tr)
    r.pop("per_update", None)
    with open(os.path.join(ID_DIR, f"{tag}.json"), "w") as f:
        json.dump(r, f, indent=1)
    print(f"[{time.strftime('%H:%M:%S')}] {tag}: {r['updates_run']} updates, r_mean {r['r_mean']:+.3f}, "
          f"{time.time() - t0:.0f}s", flush=True)


def save_geometry():
    """Curvature weights and kinds of the tracked parameters (the same for every seed's geometry)."""
    from run_streaming_experiment import param_kinds, steer_mask
    from streaming_schedule_sweep import STEER, make_env, make_stream
    env = make_env(1, 1e6, 1.0, STREAM_CFG["scale"], "sin", STREAM_CFG["sensitivity"])
    stream = make_stream(env, 1, 1e6)
    tracked = steer_mask(env, STEER) & stream.active_params
    np.savez(GEOM, curv=env.curvature[:, tracked].sum(axis=0), kinds=param_kinds(env)[tracked])


def identify(args):
    os.makedirs(ID_DIR, exist_ok=True)
    jobs = [(t, args.cycles) for t in CONTROLLERS if args.force or not os.path.exists(os.path.join(ID_DIR, f"{t}.npz"))]
    print(f"{len(jobs)} identification runs of {args.cycles:.3g} cycles", flush=True)
    with Pool(len(jobs) + 1) as pool:
        geo = pool.apply_async(save_geometry)
        pool.map(_identify, jobs, chunksize=1)
        geo.get()


# ---------------------------------------------------------------------- step 2b: fit and predict

def load_trace(tag, burn=50):
    d = np.load(os.path.join(ID_DIR, f"{tag}.npz"), allow_pickle=True)
    return d["mu"][burn:].astype(float), d["p_opt"][burn:].astype(float), d["kinds"].astype(str)


def fit_update_law(mu, p, kinds):
    """Per kind: gain g and noise variance q of  mu_{n+1} - mu_n = -g (mu_n - p_n) + w_n."""
    dmu, e = np.diff(mu, axis=0), (mu - p)[:-1]
    out = {}
    for k in KINDS:
        m = kinds == k
        de, ee = dmu[:, m].ravel(), e[:, m].ravel()
        g = -float(de @ ee / (ee @ ee))
        out[k] = dict(g=g, q=float(np.var(de + g * ee)), e_rms=float(np.sqrt(np.mean(ee ** 2))))
    return out


def binned_law(mu, p, kinds, k="2q", nb=15):
    dmu, e = np.diff(mu, axis=0)[:, kinds == k].ravel(), (mu - p)[:-1][:, kinds == k].ravel()
    edges = np.quantile(e, np.linspace(0.005, 0.995, nb + 1))
    idx = np.digitize(e, edges) - 1
    ok = [(i, (idx == i)) for i in range(nb) if np.sum(idx == i) > 50]
    return np.array([e[s].mean() for _, s in ok]), np.array([dmu[s].mean() for _, s in ok])


def spectra_of(mu, p, nperseg=256):
    fs = 1.0 / T_U
    f, Spp = si.welch(p, fs=fs, nperseg=nperseg, axis=0)
    _, Smm = si.welch(mu, fs=fs, nperseg=nperseg, axis=0)
    _, Spm = si.csd(p, mu, fs=fs, nperseg=nperseg, axis=0)
    _, See = si.welch(mu - p, fs=fs, nperseg=nperseg, axis=0)
    Spp, Smm, Spm, See = (x.mean(axis=1) for x in (Spp, Smm, Spm, See))
    return f[1:], (Spm / Spp)[1:], (np.abs(Spm) ** 2 / (Spp * Smm))[1:], Spp[1:], See[1:]


def model_H(f, g):
    z1 = np.exp(-2j * np.pi * f * T_U)
    return g * z1 / (1 - (1 - g) * z1)


def model_noise_psd(f, g, q):
    z1 = np.exp(-2j * np.pi * f * T_U)
    return 2 * q * T_U * np.abs(z1 / (1 - (1 - g) * z1)) ** 2


def surrogate_r(fam, value, law, geom, seeds=SEEDS, time_samples=16):
    """r_mean of the linear surrogate on the 1M-cycle protocol, scored exactly as run_loop does."""
    curv, kinds = geom["curv"], geom["kinds"]
    g = np.array([law[k]["g"] for k in kinds])
    sq = np.sqrt([law[k]["q"] for k in kinds])
    n_up = int(np.ceil(STREAM_CFG["min_cycles"] / T_U))
    burn = max(STREAM_CFG["burn"], n_up // 5)
    rs = []
    for seed in seeds:
        rng = np.random.default_rng([seed, 5])
        p = stream_model(fam, value).build(len(kinds), 1, np.random.default_rng([seed, 11]))
        P = lambda c: p(c / CPE).astype(float)
        mu = P(0.0)
        ex = []
        for n in range(n_up):
            c0 = n * T_U
            ts = rng.uniform(c0, c0 + T_U, size=time_samples)
            e2 = np.mean([(mu - P(c)) ** 2 for c in ts], axis=0)
            if n >= burn:
                ex.append(curv @ e2)
            mu = mu - g * (mu - P(c0 + N_BATCH / 2)) + sq * rng.standard_normal(len(kinds))
        rs.append(1 - np.mean(ex) / (curv.sum() * STREAM_CFG["amplitude"] ** 2))
    return float(np.mean(rs))


def _pred(job):
    fam, v, law, geom = job
    return fam, v, surrogate_r(fam, v, law, geom)


def fit(args):
    plt = _plt()
    geom = dict(np.load(GEOM, allow_pickle=True))
    geom["kinds"] = geom["kinds"].astype(str)
    laws, specs = {}, {}
    print(f"{'controller':>14} " + "  ".join(f"{k:>5}: g, sqrt(q), e_rms" for k in KINDS))
    for tag in CONTROLLERS:
        mu, p, kinds = load_trace(tag)
        laws[tag] = fit_update_law(mu, p, kinds)
        specs[tag] = spectra_of(mu, p) + (binned_law(mu, p, kinds),)
        print(f"{tag:>14} " + "  ".join(f"{laws[tag][k]['g']:.4f} {np.sqrt(laws[tag][k]['q']):.4f} {laws[tag][k]['e_rms']:.3f}"
                                     for k in KINDS))
    with open(os.path.join(ID_DIR, "fits.json"), "w") as f:
        json.dump(laws, f, indent=1)

    # predictions for the sweep controller
    with open(STREAM_OUT) as fh:
        rows = [json.loads(l) for l in fh]
    jobs = [(fam, v, laws[SWEEP_CONTROLLER], geom) for fam, vals in (("sin", STREAM_PERIODS), ("ar1", STREAM_PERIODS),
                                                                       ("powerlaw", ALPHAS)) for v in vals]
    hold_law = {k: dict(g=0.0, q=0.0) for k in KINDS}  # never steer: mu stays at the t = 0 calibration
    with Pool(min(18, len(jobs))) as pool:
        pred = pool.map(_pred, jobs)
        held = pool.map(_pred, [(fam, v, hold_law, geom) for fam, v, _, _ in jobs])

    fig = plt.figure(figsize=(21, 11.5), dpi=130)
    gs = fig.add_gridspec(2, 4)
    # (a) update law
    ax = fig.add_subplot(gs[0, 0])
    for tag, s in specs.items():
        eb, db = s[-1]
        g2 = laws[tag]["2q"]["g"]
        ax.plot(eb, db, "o", color=CTRL_COLOR[tag], ms=5, label=tag)
        ax.plot(eb, -g2 * eb, color=CTRL_COLOR[tag], lw=1, alpha=0.7)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xlabel("Mis-set $e_n = \\mu_n - p_n$ (2q parameters, tolerance)")
    ax.set_ylabel("Mean step $E[\\mu_{n+1} - \\mu_n \\mid e_n]$")
    ax.set_title("(a) Update law: points measured, lines $-g\\,e$ fit", fontsize=10)
    ax.legend(fontsize=7.5)
    ax.grid(True, ls="--", alpha=0.35)
    # (b) |H|^2 (power gain, same units as a_priori_knobs), (c) coherence, (d) lag-error weight
    axb, axc, axd = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[0, 3])
    for tag, (f, H, coh, Spp, See, _) in specs.items():
        c = CTRL_COLOR[tag]
        gbar = float(np.average([laws[tag][k]["g"] for k in KINDS],
                                weights=[np.sum(geom["kinds"] == k) for k in KINDS]))
        axb.plot(f, np.abs(H) ** 2, color=c, lw=1.6, label=tag)
        axb.plot(f, np.abs(model_H(f, gbar)) ** 2, color=c, lw=1, ls="--")
        axc.plot(f, coh, color=c, lw=1.6)
        axd.plot(f, np.abs(1 - H) ** 2, color=c, lw=1.6)
        axd.plot(f, np.abs(1 - model_H(f, gbar)) ** 2, color=c, lw=1, ls="--")
    for ax, t, yl in ((axb, "(b) Power gain $|H(f)|^2$, $H = S_{\\mu p} / S_{pp}$ (dashed: fitted first-order model)", "$|H|^2$"),
                      (axc, "(c) Coherence $|S_{\\mu p}|^2 / S_{\\mu\\mu} S_{pp}$", "Coherence"),
                      (axd, "(d) Lag-error weight $|1 - H(f)|^2$ (dashed: model)", "$|1-H|^2$")):
        ax.set_xscale("log")
        ax.set_xlabel("Frequency $f$ (1 / cycle)")
        ax.set_ylabel(yl)
        ax.set_title(t, fontsize=10)
        ax.grid(True, ls="--", alpha=0.35, which="both")
    axb.set_yscale("log")
    axd.set_yscale("log")
    axb.legend(fontsize=7.5)
    # (e) error spectrum decomposition for two controllers
    ax = fig.add_subplot(gs[1, 0])
    for tag in (SWEEP_CONTROLLER, "sgd0.003_A1"):
        f, H, coh, Spp, See, _ = specs[tag]
        c = CTRL_COLOR[tag]
        gbar = float(np.average([laws[tag][k]["g"] for k in KINDS], weights=[np.sum(geom["kinds"] == k) for k in KINDS]))
        qbar = float(np.average([laws[tag][k]["q"] for k in KINDS], weights=[np.sum(geom["kinds"] == k) for k in KINDS]))
        ax.plot(f, See, color=c, lw=1.8, label=f"{tag}: measured $S_e$")
        ax.plot(f, np.abs(1 - model_H(f, gbar)) ** 2 * Spp, color=c, lw=1, ls="--", label="lag  $|1-H|^2 S_p$")
        ax.plot(f, model_noise_psd(f, gbar, qbar), color=c, lw=1, ls=":", label="noise (fitted $q$)")
    ax.plot(f, specs[SWEEP_CONTROLLER][3], color=GRAY, lw=1.2, label="drift $S_p$ (A = 1)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Frequency $f$ (1 / cycle)")
    ax.set_ylabel("PSD (tolerance$^2$ cycles)")
    ax.set_title("(e) Tracking-error spectrum = lag + noise", fontsize=10)
    ax.legend(fontsize=7)
    ax.grid(True, ls="--", alpha=0.35, which="both")
    # (f-h) predicted vs measured r
    for j, (fam, name, xl) in enumerate((("sin", "Sinusoid", "Drift frequency $1/P$ (1 / cycle)"),
                                         ("ar1", "AR(1)", "Corner frequency $1/P$ (1 / cycle)"),
                                         ("powerlaw", "$1/f^\\alpha$", "Spectral exponent $\\alpha$"))):
        ax = fig.add_subplot(gs[1, j + 1])
        key = "alpha" if fam == "powerlaw" else "period"
        vals = sorted({r[key] for r in rows if r["drift"] == fam})
        meas = [np.mean([r["r_mean"] for r in rows if r["drift"] == fam and r[key] == v]) for v in vals]
        pr = dict(((v, r) for fm, v, r in pred if fm == fam))
        ho = dict(((v, r) for fm, v, r in held if fm == fam))
        x = (lambda v: v) if fam == "powerlaw" else (lambda v: 1 / v)
        ax.plot([x(v) for v in vals], meas, "o-", color="#2a78d6", ms=7, mec="white", lw=1.6, label="measured (RL, Adam lr 0.01)")
        ax.plot([x(v) for v in vals], [pr[v] for v in vals], "s--", color=INK, ms=5, mfc="white", lw=1.2,
                label="linear surrogate (fit from (a))")
        ax.plot([x(v) for v in vals], [ho[v] for v in vals], ":", color=GRAY, lw=2, label="hold $p(0)$, never steer")
        ax.axhline(0, color=INK, lw=0.8)
        ax.axhline(1, color=GRAY, ls=":", lw=1)
        if fam != "powerlaw":
            ax.set_xscale("log")
        ax.set_xlabel(xl)
        ax.set_ylabel("Steering advantage $r$ (applied mean)")
        ax.set_title(f"({'fgh'[j]}) {name}: 1M-cycle runs, prediction vs measurement", fontsize=10)
        ax.grid(True, ls="--", alpha=0.35)
        ax.set_ylim(min(-0.3, min(meas) - 0.1, min(pr.values()) - 0.1), 1.1)
        if j == 0:
            ax.legend(fontsize=8, loc="lower left")
    n_up = len(load_trace(SWEEP_CONTROLLER, burn=0)[0])
    fig.suptitle(f"The RL controller as a linear filter: {n_up} updates ({n_up * T_U / 1e6:.0f}M cycles) under 1/f drift "
                 f"(1e-9 .. 5e-4 / cycle), B={STREAM_CFG['B']} x S={STREAM_CFG['S']}, latency "
                 f"{STREAM_CFG['latency'] // 1000}k, $\\sigma$ = {STREAM_CFG['sigma']}", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_FILTER, dpi=130)
    plt.close()
    print(f"Saved '{FIG_FILTER}'")
    for (fm, v, r), (_, _, h) in zip(pred, held):
        m = np.mean([x["r_mean"] for x in rows if x["drift"] == fm and x["alpha" if fm == "powerlaw" else "period"] == v])
        print(f"  {fm:8s} {v:9.3g}: measured {m:+.3f}  surrogate {r:+.3f}  hold {h:+.3f}")


# ---------------------------------------------------------------------- validation: step tests + long drift runs

VAL_DIR = "runs/streaming/drift_filter/validate"
STEP_UPDATES = 1000
# tag -> (optimizer, lr, drift, value, seed, offset, cycles)
VAL_JOBS = {
    **{f"step_adam{lr:g}_s{s}": ("adam", lr, "sin", 1e15, s, 1.0, STEP_UPDATES * T_U)
       for lr, s in ((0.01, 1), (0.01, 2), (0.03, 1), (0.003, 1))},
    **{f"step_sgd{lr:g}_s1": ("sgd", lr, "sin", 1e15, 1, 1.0, STEP_UPDATES * T_U) for lr in (0.003, 0.01)},
    **{f"adam0.01_{fam}{v:g}": ("adam", 0.01, fam, v, 1, 0.0, 5e7)
       for fam, vals in (("sin", (3e8, 1e8, 3e7)), ("ar1", (1e9, 1e8, 1e7)), ("powerlaw", (0.5, 1.5, 2.0)))
       for v in vals},
    **{f"sgd0.003_{fam}{v:g}": ("sgd", 0.003, fam, v, 1, 0.0, 5e7)
       for fam, v in (("sin", 1e8), ("ar1", 1e8), ("powerlaw", 1.5))},
}


def _validate_job(tag):
    from streaming_schedule_sweep import run_loop
    opt, lr, fam, v, seed, off, cycles = VAL_JOBS[tag]
    response = None
    if opt == "sgd":
        with open("runs/streaming/schedule_sweep_response.json") as f:
            response = json.load(f)["k"]
    cfg = dict(STREAM_CFG, drift=fam, period=v if fam != "powerlaw" else 1e6, alpha=v if fam == "powerlaw" else 1.0,
               seed=seed, optimizer=opt, lr=lr, response=response, min_cycles=float(cycles), mu0_offset=off,
               trace=True)
    t0 = time.time()
    r = run_loop(cfg)
    tr = r.pop("trace")
    np.savez_compressed(os.path.join(VAL_DIR, f"{tag}.npz"), kinds=r.pop("kinds"), **tr)
    r.pop("per_update", None)
    with open(os.path.join(VAL_DIR, f"{tag}.json"), "w") as f:
        json.dump(r, f, indent=1)
    print(f"[{time.strftime('%H:%M:%S')}] {tag}: r_mean {r['r_mean']:+.3f}, {time.time() - t0:.0f}s", flush=True)


def validate_run(args):
    os.makedirs(VAL_DIR, exist_ok=True)
    jobs = [t for t in VAL_JOBS if args.force or not os.path.exists(os.path.join(VAL_DIR, f"{t}.npz"))]
    print(f"{len(jobs)} validation runs on {args.workers} workers", flush=True)
    with Pool(args.workers) as pool:
        pool.map(_validate_job, jobs, chunksize=1)


FIG_VALIDATE = "figures/streaming/rl_filter_validate.png"
BETA1 = 0.9


def optimizer_constants():
    """Per kind: k (mean gradient per unit mis-set, frozen-time measurement) and s (gradient noise rms),
    the latter from the SGD step test (no drift): step noise = (lr / k_json) * s."""
    with open("runs/streaming/schedule_sweep_response.json") as f:
        k_json = json.load(f)["k"]
    mu, p, kinds = load_trace_dir(VAL_DIR, "step_sgd0.003_s1", burn=0)
    lr = 0.003
    out = {}
    for k in KINDS:
        m = kinds == k
        d, e = np.diff(mu[:, m], axis=0), (mu - p)[:-1, m]
        g = -float(np.sum(d * e) / np.sum(e * e))
        s = float(np.std(d + g * e)) * k_json[k] / lr
        out[k] = dict(k_json=k_json[k], k=g / lr * k_json[k], s=s)
    return out


def load_trace_dir(d, tag, burn=0):
    z = np.load(os.path.join(d, f"{tag}.npz"), allow_pickle=True)
    return z["mu"][burn:].astype(float), z["p_opt"][burn:].astype(float), z["kinds"].astype(str)


def formula_law(opt, lr, consts):
    """The reference formula. SGD (step lr/k_json * grad): g = lr k / k_json, sqrt(q) = lr s / k_json.
    Adam in the noise-dominated regime (k e << s): g = lr k / s, step noise = lr * EMA_beta1(white),
    i.e. sqrt(q) = lr sqrt((1 - beta1) / (1 + beta1)) and correlated over ~1 / (1 - beta1) updates."""
    out = {}
    for k, c in consts.items():
        if opt == "sgd":
            out[k] = dict(g=lr * c["k"] / c["k_json"], q=(lr * c["s"] / c["k_json"]) ** 2, beta=0.0)
        else:
            out[k] = dict(g=lr * c["k"] / c["s"], q=lr ** 2 * (1 - BETA1) / (1 + BETA1), beta=BETA1)
    return out


def replay(p, mu0, kinds, law, momentum, rng):
    """Run a linear surrogate on a recorded drift trace p (updates x params). momentum: Adam-style EMA of
    (mis-set + noise) before the step, else first order with white step noise."""
    g = np.array([law[k]["g"] for k in kinds])
    sq = np.sqrt([law[k]["q"] for k in kinds])
    mu = mu0.copy()
    out = np.empty_like(p)
    m = np.zeros_like(mu0)
    for n in range(len(p)):
        out[n] = mu
        e = mu - p[n]
        if momentum:
            # m tracks EMA of (g e + noise with the Adam step-noise level before smoothing); bias-corrected
            xi = rng.standard_normal(len(mu)) * sq / np.sqrt((1 - BETA1) / (1 + BETA1))
            m = BETA1 * m + (1 - BETA1) * (g * e + xi)
            mu = mu - m / (1 - BETA1 ** (n + 1))
        else:
            mu = mu - g * e + sq * rng.standard_normal(len(mu))
    return out


def trace_r(mu, p, mu0, curv, burn, A=1.0):
    e2 = ((mu - p) ** 2)[burn:].mean(axis=0)
    e2h = ((mu0 - p) ** 2)[burn:].mean(axis=0)
    return 1 - curv @ e2 / (curv.sum() * A ** 2), 1 - curv @ e2h / (curv.sum() * A ** 2)


def validate(args):
    plt = _plt()
    geom = dict(np.load(GEOM, allow_pickle=True))
    curv = geom["curv"]
    consts = optimizer_constants()
    with open(os.path.join(ID_DIR, "fits.json")) as fh:
        ols = json.load(fh)
    print("constants per kind:", {k: {a: f"{b:.4g}" for a, b in c.items()} for k, c in consts.items()})
    for opt, lr in (("adam", 0.003), ("adam", 0.01), ("adam", 0.03), ("sgd", 0.003), ("sgd", 0.01)):
        fl = formula_law(opt, lr, consts)
        print(f"  formula {opt}{lr:g}: " + "  ".join(f"{k}: g {fl[k]['g']:.2e} sqrt(q) {np.sqrt(fl[k]['q']):.4f}"
                                                for k in KINDS))

    fig = plt.figure(figsize=(21, 11), dpi=130)
    gs = fig.add_gridspec(2, 3)
    # step responses
    step_tags = [t for t in VAL_JOBS if t.startswith("step")]
    step_fit = {}
    for j, kd in enumerate(KINDS):
        ax = fig.add_subplot(gs[0, j])
        for tag in step_tags:
            opt, lr, *_ = VAL_JOBS[tag]
            mu, p, kinds = load_trace_dir(VAL_DIR, tag)
            m = kinds == kd
            e = (mu - p)[:, m]
            resp = (e * e[0]).sum(axis=1) / (e[0] ** 2).sum()
            n = np.arange(len(resp))
            c = {"adam0.003": "#9cc3f0", "adam0.01": "#2a78d6", "adam0.03": "#0d366b", "sgd0.003": "#eb6834",
                 "sgd0.01": "#a33a12"}[f"{opt}{lr:g}"]
            ax.plot(n, resp, color=c, lw=1.6, label=tag.replace("step_", ""))
            fl = formula_law(opt, lr, consts)
            law = {kd: fl[kd]}
            det = replay(np.zeros((len(n), 1)), np.ones(1), np.array([kd]), {kd: dict(fl[kd], q=0.0)},
                         opt == "adam", np.random.default_rng(0))[:, 0]
            ax.plot(n, det, color=c, lw=1, ls="--")
            # fitted gain: least squares of log response over the first half
            sel = (n > 20) & (resp > 0.05)
            gfit = 1 - np.exp(-np.polyfit(n[sel], -np.log(np.clip(resp[sel], 1e-6, None)), 1)[0]) if sel.sum() > 5 else np.nan
            step_fit.setdefault(tag, {})[kd] = dict(g_step=float(gfit), g_formula=law[kd]["g"],
                                                    g_ols=ols.get(f"{opt}{lr:g}_A1", {}).get(kd, {}).get("g"))
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_xlabel("Update $n$")
        ax.set_ylabel("Step response $\\langle e_n e_0 \\rangle / \\langle e_0^2 \\rangle$")
        ax.set_title(f"({'abc'[j]}) Step response, {kd} parameters, no drift (solid measured, dashed formula)",
                     fontsize=10)
        ax.set_ylim(-0.1, 1.1)
        ax.grid(True, ls="--", alpha=0.35)
        if j == 0:
            ax.legend(fontsize=8)
    print("gain: step-test fit vs formula vs OLS (panel a of rl_filter)")
    for tag, d in step_fit.items():
        print(f"  {tag:>18} " + "  ".join(f"{k}: {v['g_step']:.2e} / {v['g_formula']:.2e} / "
                                          f"{(v['g_ols'] if v['g_ols'] is not None else float('nan')):.2e}"
                                          for k, v in d.items()))
    # long drift runs: same realization, models replayed on the recorded p
    drift_tags = [t for t in VAL_JOBS if not t.startswith("step")] + ["adam0.01_powerlaw1"]
    rows = []
    for tag in drift_tags:
        if tag == "adam0.01_powerlaw1":
            mu, p, kinds = load_trace_dir(ID_DIR, "adam0.01_A1")
            opt, lr = "adam", 0.01
        else:
            opt, lr, *_ = VAL_JOBS[tag]
            mu, p, kinds = load_trace_dir(VAL_DIR, tag)
        burn = len(p) // 5
        mu0 = mu[0]
        r_meas, r_hold = trace_r(mu, p, mu0, curv, burn)
        fl = formula_law(opt, lr, consts)
        ol = {k: dict(g=ols[f"{opt}{lr:g}_A1"][k]["g"], q=ols[f"{opt}{lr:g}_A1"][k]["q"]) for k in KINDS}
        preds = {}
        for name, law, mom in (("formula, momentum", fl, opt == "adam"), ("formula, first order", fl, False),
                               ("OLS fit, first order", ol, False)):
            preds[name] = float(np.mean([trace_r(replay(p, mu0, kinds, law, mom, np.random.default_rng(s)), p, mu0,
                                                 curv, burn)[0] for s in range(4)]))
        rows.append(dict(tag=tag, measured=float(r_meas), hold=float(r_hold), **preds))
        print(f"  {tag:>22}: measured {r_meas:+.3f}  hold {r_hold:+.3f}  " +
              "  ".join(f"{k} {v:+.3f}" for k, v in preds.items()))
    with open(os.path.join(VAL_DIR, "summary.json"), "w") as fh:
        json.dump(dict(constants=consts, step_fit=step_fit, rows=rows), fh, indent=1)

    ax = fig.add_subplot(gs[1, :2])
    x = np.arange(len(rows))
    styles = (("measured", "o", "#2a78d6", 8), ("formula, momentum", "s", INK, 6),
              ("formula, first order", "^", "#2f9e6e", 6), ("OLS fit, first order", "v", "#eb6834", 6),
              ("hold", "x", GRAY, 7))
    for i, (key, mk, c, ms) in enumerate(styles):
        ax.plot(x + (i - 2) * 0.09, [r[key] for r in rows], mk, color=c, ms=ms, ls="none",
                mfc=c if key == "measured" else "white", label="hold $p(0)$" if key == "hold" else key)
    ax.set_xticks(x)
    ax.set_xticklabels([r["tag"].replace("_", "\n") for r in rows], fontsize=8)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_ylabel("Steering advantage $r$ (50M cycles, burn 20%)")
    ax.set_title("(d) 50M-cycle runs: measured r vs the linear models replayed on the same drift realization",
                 fontsize=10)
    ax.legend(fontsize=8, ncol=5, loc="lower left")
    ax.grid(True, ls="--", alpha=0.35)
    ax = fig.add_subplot(gs[1, 2])
    for key, mk, c, ms in styles[1:]:
        ax.plot([r["measured"] for r in rows], [r[key] for r in rows], mk, color=c, ms=ms, mfc="white",
                label="hold $p(0)$" if key == "hold" else key)
    lo = min(min(r[k] for k in ("measured", "hold") for r in rows), -0.2)
    ax.plot([lo, 1], [lo, 1], color=INK, lw=0.8)
    ax.set_xlabel("Measured r")
    ax.set_ylabel("Predicted r")
    ax.set_title("(e) Parity", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(True, ls="--", alpha=0.35)
    fig.suptitle("Does the linear filter model predict the agent? Step tests (no drift) and 50M-cycle runs "
                 "across sinusoid, AR(1) and $1/f^\\alpha$ drift", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_VALIDATE, dpi=130)
    plt.close()
    print(f"Saved '{FIG_VALIDATE}'")


FIG_TRANSFER = "figures/streaming/rl_filter_transfer.png"
TRANSFER_TAGS = ("adam0.01_A1", "sgd0.003_A1", "sgd0.01_A1")


def drift_psd_sampled(f, amplitude=1.0, n_alias=40):
    """Theoretical one-sided PSD (1/cycle) of the identification drift (1/f, alpha = 1 over PL_BAND),
    as seen when sampled once per update (power above Nyquist folded back)."""
    from code_envs.noise_envs import PowerLawDrift
    from streaming_schedule_sweep import PL_BAND
    m = PowerLawDrift(1.0, amplitude / np.sqrt(2), PL_BAND[0], PL_BAND[1], 1.0, 1.0)
    fs = 1.0 / T_U
    return sum(m.psd(np.abs(f + k * fs)) for k in range(-n_alias, n_alias + 1))


def transfer(args):
    """Drift spectrum S_pp and steered-value spectrum S_mumu on one axis, and the filter between them."""
    plt = _plt()
    geom = dict(np.load(GEOM, allow_pickle=True))
    kinds_g = geom["kinds"].astype(str)
    with open(os.path.join(ID_DIR, "fits.json")) as fh:
        laws = json.load(fh)
    nper = args.nperseg
    fs = 1.0 / T_U
    fm = np.logspace(-10.5, np.log10(fs / 2), 400)          # model frequencies, far below the run's resolution
    Sp_th = drift_psd_sampled(fm)
    fig, axes = plt.subplots(2, len(TRANSFER_TAGS), figsize=(6.4 * len(TRANSFER_TAGS), 10.5), dpi=130, sharex=True)
    for j, tag in enumerate(TRANSFER_TAGS):
        mu, p, kinds = load_trace(tag)
        c = CTRL_COLOR[tag]
        f, Spp = si.welch(p, fs=fs, nperseg=nper, axis=0)
        _, Smm = si.welch(mu, fs=fs, nperseg=nper, axis=0)
        _, Spm = si.csd(p, mu, fs=fs, nperseg=nper, axis=0)
        f, Spp, Smm, Spm = f[1:], Spp.mean(1)[1:], Smm.mean(1)[1:], Spm.mean(1)[1:]
        H = Spm / Spp
        coh = np.abs(Spm) ** 2 / (Spp * Smm)
        # model, averaged over parameters with each kind's own (g, q)
        w = {k: np.mean(kinds_g == k) for k in KINDS}
        H2_m = sum(w[k] * np.abs(model_H(fm, laws[tag][k]["g"])) ** 2 for k in KINDS)
        N_m = sum(w[k] * model_noise_psd(fm, laws[tag][k]["g"], laws[tag][k]["q"]) for k in KINDS)
        gbar = sum(w[k] * laws[tag][k]["g"] for k in KINDS)
        f_bw = gbar / (2 * np.pi * T_U)
        f_res = fs / nper

        ax = axes[0, j]
        ax.axvspan(fm[0], f_res, color=GRAY, alpha=0.08, lw=0)
        ax.plot(fm, Sp_th, color=GRAY, lw=1, ls="--", label="drift $S_{pp}$, theory")
        ax.plot(f, Spp, color=GRAY, lw=2.2, label="drift $S_{pp}$, measured")
        ax.plot(fm, H2_m * Sp_th + N_m, color=c, lw=1, ls="--", label="steered $S_{\\mu\\mu}$, model")
        ax.plot(f, Smm, color=c, lw=2.2, label="steered $S_{\\mu\\mu}$, measured")
        ax.plot(f, coh * Smm, color=c, lw=1.2, ls=(0, (4, 2)), alpha=0.9,
                label="  part driven by drift  $|H|^2 S_{pp}$")
        ax.plot(f, (1 - coh) * Smm, color=c, lw=1.2, ls=":", label="  agent's own noise  $(1-\\gamma^2) S_{\\mu\\mu}$")
        ax.plot(fm, N_m, color=c, lw=0.8, ls=":", alpha=0.5, label="  noise, model")
        ax.set_yscale("log")
        ax.set_ylabel("PSD (tolerance$^2$ cycles)")
        ax.set_title(f"{tag}: spectra of the drift $p$ and the steered mean $\\mu$", fontsize=10)
        ax.legend(fontsize=7.5, loc="lower left")
        ax.set_ylim(1e-3 * Spp.min(), 30 * Sp_th.max())

        ax = axes[1, j]
        ax.axvspan(fm[0], f_res, color=GRAY, alpha=0.08, lw=0)
        ax.plot(f, Smm / Spp, color=GRAY, lw=1.2, ls=":", label="power ratio $S_{\\mu\\mu} / S_{pp}$  ($= |H|^2 / \\gamma^2$)")
        ax.plot(f, np.abs(H) ** 2, color=c, lw=2.2, label="$|H|^2 = |S_{\\mu p}|^2 / S_{pp}^2$, measured")
        ax.plot(fm, H2_m, color=c, lw=1, ls="--", label="$|H|^2$, first-order model from (a)")
        ax.plot(fm, sum(w[k] * np.abs(1 - model_H(fm, laws[tag][k]["g"])) ** 2 for k in KINDS), color=INK, lw=0.9,
                ls="-.", label="$|1-H|^2$, model (drift left in the error)")
        ax.axvline(f_bw, color=c, lw=0.9, alpha=0.6)
        ax.text(f_bw * 1.15, 3e-6, f"bandwidth\n$g / 2\\pi T_u$ = {f_bw:.1e}", color=c, fontsize=8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(1e-11, 5)
        ax.set_xlabel("Frequency $f$ (1 / cycle)")
        ax.set_ylabel("Power gain")
        ax.set_title(f"{tag}: filter from drift to steered mean", fontsize=10)
        ax.legend(fontsize=7.5, loc="lower left")
        for a in axes[:, j]:
            a.grid(True, ls="--", alpha=0.35, which="both")
            a.text(f_res / 1.3, a.get_ylim()[1] / 3, "below 1 / segment:\nmodel only", ha="right", va="top",
                   fontsize=7.5, color=GRAY)
    fig.suptitle(f"Drift in, steered mean out: {len(mu)} updates per run, Welch segments of {nper} updates; "
                 f"model curves extended to the unresolved low frequencies (shaded)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_TRANSFER, dpi=130)
    plt.close()
    print(f"Saved '{FIG_TRANSFER}'")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=["spectra", "identify", "fit", "transfer", "validate-run", "validate"])
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--nperseg", type=int, default=512)
    p.add_argument("--cycles", type=float, default=5e7)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    {"spectra": lambda: plot_spectra(), "identify": lambda: identify(args), "fit": lambda: fit(args), "transfer": lambda: transfer(args),
     "validate-run": lambda: validate_run(args), "validate": lambda: validate(args)}[args.action]()
