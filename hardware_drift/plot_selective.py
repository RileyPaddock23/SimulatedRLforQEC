"""
Figures for hardware_drift/selective_steering.py
================================================
  figures/hardware_drift/wu_magnitudes.png       Wu et al. magnitudes in repo units, and which parameters pay to steer
  figures/hardware_drift/selective_steering.png  closed-loop runs: steer everything vs only the selected parameters

    python -m hardware_drift.selective_steering plot
"""

import json
import os

import numpy as np

from hardware_drift.selective_steering import (CLASS_KIND, CLASS_ORDER, DEFAULT, FIG_DIR, HOUR, OUT_DIR, PAPER,
                                               REPO_BASE, SCALE, device, magnitudes, offset_noise, predict, response_constants,
                                               scenario, stream_for)

INK, INK2, GRID = "black", "0.35", "0.8"
HOLD, ALL, SEL, UNI = "tab:gray", "tab:blue", "tab:orange", "tab:green"
KIND_COLOR = {"2q": "tab:blue", "qubit": "tab:orange", "1q": "tab:green"}
CLASS_MARK = {"cz_g": "o", "cz_phase": "s", "f01": "D", "drag": "^", "pi_amp": "v"}
LABEL = {"cz_g": "CZ coupling g", "cz_phase": "CZ dynamic phase", "f01": "qubit frequency f01", "drag": "DRAG",
         "pi_amp": "π-pulse amplitude", "cz_detuning": "CZ detuning", "coupler_bias": "coupler idle bias"}


SHORT = {"cz_g": "CZ g", "cz_phase": "CZ phase", "f01": "f01", "drag": "DRAG", "pi_amp": "π amp"}


def _style(plt):
    plt.style.use("default")
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5})


def _grid(ax, which="major", axis="both"):
    ax.grid(True, which=which, axis=axis, alpha=0.3)
    ax.set_axisbelow(True)


def mean_costs(sc, R, Q, P0, cycles, T_u, ref=None):
    """Mean tracking variance over a run without storing the schedule: Kalman per parameter, or a shared schedule
    (the Kalman schedule of `ref` = (P0, R, Q)) applied to every parameter."""
    n = int(np.ceil(cycles / T_u))
    P, V = P0.astype(float).copy(), P0.astype(float).copy()
    pr = np.array(ref[0], dtype=float) if ref is not None else None
    acc_k, acc_u = np.zeros_like(P), np.zeros_like(P)
    for _ in range(n):
        acc_k += P
        acc_u += V
        g = P / (P + R)
        P = P * (1 - g) + Q
        if ref is not None:
            gu = pr / (pr + ref[1])
            pr = pr * (1 - gu) + ref[2]
            V = (1 - gu) ** 2 * V + gu ** 2 * R + Q
    return acc_k / n + Q / 2, acc_u / n + Q / 2


_CURVES = {}


def arm_curve(env, stream, scaling, t_cal, Ts):
    key = (scaling, t_cal, tuple(Ts))
    if key not in _CURVES:
        _CURVES[key] = _arm_curve(env, stream, scaling, t_cal, Ts)
    return _CURVES[key]


def _arm_curve(env, stream, scaling, t_cal, Ts):
    cfg = dict(DEFAULT, scaling=scaling, t_cal_h=t_cal)
    sc = scenario(env, 1, cfg)
    k, V1 = response_constants(env, stream)
    R = offset_noise(V1, k, cfg)
    cand = (sc["cls"] != "") & stream.active_params & np.isfinite(R)
    Rc = np.where(cand, R, 1.0)
    T_u = cfg["B"] * cfg["S"] + cfg["latency"]
    duty = cfg["B"] * cfg["S"] / T_u
    probe = cfg["sigma"] ** 2 * duty
    Q = sc["D"] * T_u
    i = np.flatnonzero(cand & (sc["cls"] == "cz_g"))
    ref = (np.median(sc["P0"][i]), np.median(Rc[i]), np.median(Q[i]))
    out = {a: [] for a in ("hold", "all", "selected", "uniform")}
    for T in Ts:
        steer_k, steer_u = mean_costs(sc, Rc, Q, sc["P0"], T, T_u, ref)
        steer_k, steer_u = steer_k + probe, steer_u + probe
        hold = sc["P0"] + sc["D"] * T / 2
        sel = steer_k < hold
        out["hold"].append(hold[cand].sum())
        out["all"].append(steer_k[cand].sum())
        out["selected"].append(np.where(sel, steer_k, hold)[cand].sum())
        out["uniform"].append(steer_u[cand].sum())
    return {a: np.array(v) for a, v in out.items()}


def fig_magnitudes(plt):
    env = device()
    stream = stream_for(env, 0)
    fig = plt.figure(figsize=(16.5, 10.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], hspace=0.38, wspace=0.3)

    # (a) Wu's 1 h drift, and the probe width in repo units that costs the same relative error increase
    ax = fig.add_subplot(gs[0, :2])
    rel = magnitudes("rel")
    names = ["cz_g", "f01", "drag", "pi_amp"]  # cz_phase, cz_detuning, coupler_bias: no drift beyond calibration noise
    y = np.arange(len(names))[::-1]
    for yi, n in zip(y, names):
        r, p = rel[n], PAPER[n]
        x = r["drift_repo"]  # rms 1 h offset in repo units, scaled so excess / base matches Wu's device
        wu = x / r["drift_upper"] * p["delta"]  # the same offset in Wu's units (noise-corrected Delta)
        col = KIND_COLOR[CLASS_KIND[n]]
        ax.hlines(yi, 1e-3, x, color=col, lw=6, alpha=0.35)
        sc_ = r["sigma_cal_repo"]  # static calibration noise, same units
        ax.errorbar(x, yi, xerr=[[min(sc_, 0.9 * x)], [sc_]], fmt="none", ecolor=col, elinewidth=1.3,
                    capsize=4, capthick=1.3, zorder=3)
        ax.plot(x, yi, CLASS_MARK[n], color=col, ms=10, mec="white", mew=0.8, zorder=4)
        unit = f" {p['unit']}" if p["unit"] else ""
        rise = x ** 2 * SCALE / REPO_BASE[p["budget"]]  # = Wu's (Δ/τ)² budget / base, by construction of rel
        ax.text((x + sc_) * 1.15, yi, f"Wu: {wu:.3g}{unit} in 1 h  →  σ = {x:.3g}   (Δε/ε = {rise:.2g})",
                va="center", fontsize=8.5, color=INK)
    ax.axvline(DEFAULT["sigma"], color=INK2, ls=":", lw=1)
    ax.text(DEFAULT["sigma"] / 1.08, 0.02, f"current probe σ = {DEFAULT['sigma']:g}", fontsize=8, color=INK2,
            ha="right", va="bottom", transform=ax.get_xaxis_transform())
    ax.errorbar([], [], xerr=[], fmt="none", ecolor=INK2, elinewidth=1.3, capsize=4,
                label="± calibration noise σ_cal (Wu, static)")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_xscale("log")
    ax.set_xlim(1e-3, 20)
    ax.set_ylim(y.min() - 0.6, y.max() + 0.6)
    ax.set_yticks(y, [LABEL[n] for n in names])
    ax.set_xlabel("probe width / offset, repo tolerance units (excess error = σ² × 8e-4)")
    ax.set_title("(a) Wu et al. drift over 1 h, as the repo probe width giving the same relative error increase")
    _grid(ax, axis="x")

    # (b) predicted cost of steering vs holding, per parameter
    ax = fig.add_subplot(gs[0, 2])
    cfg = dict(DEFAULT, scaling="rel")
    sc = scenario(env, 1, cfg)
    pr = predict(env, stream, sc, cfg)
    # each parameter at its own best probe width: min over sigma of the predicted Kalman steering cost
    sig_grid = np.logspace(-2.5, 0, 41)
    steer_s = np.array([predict(env, stream, sc, dict(cfg, sigma=s))["steer"] for s in sig_grid])
    steer = steer_s.min(axis=0)
    s_opt = sig_grid[steer_s.argmin(axis=0)]
    selected = pr["cand"] & (steer < pr["hold"])
    for cl in CLASS_ORDER:
        m = pr["cand"] & (sc["cls"] == cl)
        sel = m & selected
        col = KIND_COLOR[CLASS_KIND[cl]]
        ss = f", σ* {np.median(s_opt[sel]):.2g}" if sel.any() else ""
        ax.plot(pr["hold"][sel], steer[sel], CLASS_MARK[cl], color=col, ms=6, mec="white", mew=0.6,
                label=f"{LABEL[cl]} ({sel.sum()}/{m.sum()} selected{ss})")
        ax.plot(pr["hold"][m & ~sel], steer[m & ~sel], CLASS_MARK[cl], color="white", ms=6, mec=col, mew=1.1)
    lim = [1e-4, 3]
    ax.plot(lim, lim, color=INK, lw=0.9)
    ax.fill_between(lim, lim, [3, 3], color=HOLD, alpha=0.08, lw=0)
    ax.text(2e-4, 0.4, "steering costs more\nthan it removes:\nleave alone", fontsize=8, color=INK2)
    ax.text(0.25, 0.02, "steer", fontsize=8, color=INK2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*lim)
    ax.set_ylim(1e-4, 3)
    ax.set_xlabel("predicted cost of holding the calibration (budgets)")
    ax.set_ylabel("predicted cost of steering at its best σ (budgets)")
    ax.set_title("(b) Per parameter, min over σ, 100 s run, calibration 30 min old (rel)")
    _grid(ax)
    ax.legend(fontsize=7.2, loc="lower right", title="filled = selected", title_fontsize=7.5)

    # (c) total excess vs run length
    Ts = np.logspace(6.5, np.log10(3.6e9), 14)
    ax = fig.add_subplot(gs[1, :2])
    for t_cal, ls in ((0.5, "-"), (0.0, "--")):
        c = arm_curve(env, stream, "rel", t_cal, Ts)
        for a, col in (("hold", HOLD), ("all", ALL), ("selected", SEL), ("uniform", UNI)):
            ax.plot(Ts / 1e6, c[a], ls=ls, color=col, lw=2 if ls == "-" else 1.3, label=(a if ls == "-" else None))
    ax.plot([], [], color=INK2, ls="-", lw=2, label="calibration 30 min old")
    ax.plot([], [], color=INK2, ls="--", lw=1.3, label="fresh calibration")
    ax.axvline(100, color=INK2, ls=":", lw=1)
    ax.text(105, 0.97, " simulated", va="top", fontsize=8, color=INK2, transform=ax.get_xaxis_transform())
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("run length (s, 1 µs cycles)")
    ax.set_ylabel("total excess error (budgets, all drifting parameters)")
    ax.set_title("(c) Predicted total excess")
    _grid(ax)
    ax.legend(fontsize=7.5, ncol=2, loc="lower left")

    # (d) relative saving of selective vs all
    ax = fig.add_subplot(gs[1, 2])
    for t_cal, ls in ((0.5, "-"), (0.0, "--")):
        c = arm_curve(env, stream, "rel", t_cal, Ts)
        ax.plot(Ts / 1e6, 100 * (1 - c["selected"] / c["all"]), ls=ls, color=SEL, lw=2 if ls == "-" else 1.3,
                label=f"{'30 min old' if t_cal else 'fresh'} calibration")
    ax.axvline(100, color=INK2, ls=":", lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("run length (s)")
    ax.set_ylabel("excess removed by not steering small parameters (% of 'all')")
    ax.set_title("(d) Saving from selective steering")
    _grid(ax)
    ax.legend(fontsize=8)

    fig.suptitle("Realistic drift (Wu et al., arXiv:2610.11477) on the d=5 surface code: which parameters are worth "
                 "steering   [rel scaling; B=20 × S=500, latency 1e4, σ=0.1, per-parameter Kalman gains]", fontsize=12)
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, "wu_magnitudes.png")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved '{path}'")


def load_runs(path=os.path.join(OUT_DIR, "runs.jsonl")):
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in open(path) if l.strip()]


def fig_runs(plt):
    runs = load_runs()
    if not runs:
        print("no runs yet")
        return
    arms = [a for a in ("all", "selected", "uniform", "uniform_sel") if any(r["arm"] == a for r in runs)]
    col = {"all": ALL, "selected": SEL, "uniform": UNI, "uniform_sel": "tab:purple"}
    scalings = [s for s in ("abs", "rel") if any(r["scaling"] == s for r in runs)]
    fig = plt.figure(figsize=(17, 10))
    gs = fig.add_gridspec(2, 3, hspace=0.38, wspace=0.3)

    summary = {}
    # (a) totals per arm, per scaling
    for j, s in enumerate(scalings):
        ax = fig.add_subplot(gs[0, j])
        rs = [r for r in runs if r["scaling"] == s]
        hold = np.mean([r["excess_hold"] for r in rs])
        xs, labels = [], []
        ax.bar(0, hold, 0.6, color=HOLD)
        ax.text(0, hold, f"{hold:.2f}", ha="center", va="bottom", fontsize=8.5, color=INK)
        labels.append("hold\ncalibration")
        for i, a in enumerate(arms, start=1):
            v = np.array([r["excess"] for r in rs if r["arm"] == a])
            if not len(v):
                continue
            pred = np.mean([sum(c["pred_steer"] for c in r["per_class"].values()) for r in rs if r["arm"] == a])
            ax.bar(i, v.mean(), 0.6, color=col[a])
            ax.plot([i] * len(v), v, "o", color=INK, ms=3.5, zorder=3)
            if a in ("all", "selected"):
                ax.plot([i - 0.3, i + 0.3], [pred, pred], color=INK, lw=1.2, ls="--")
            ax.text(i, v.max(), f"{v.mean():.2f}", ha="center", va="bottom", fontsize=8.5, color=INK)
            labels.append({"all": "steer all\n(Kalman)", "selected": "steer selected\n(Kalman)",
                           "uniform": "steer all\n(one gain)", "uniform_sel": "steer selected\n(one gain)"}[a])
            summary.setdefault(s, {})[a] = dict(mean=float(v.mean()), runs=v.tolist(), pred=float(pred))
        summary.setdefault(s, {})["hold"] = float(hold)
        ax.set_xticks(range(len(labels)), labels, fontsize=8)
        ax.set_ylabel("mean excess error over the run (budgets)")
        ax.set_title(f"({'ab'[j]}) {s} scaling: total excess\n(bars = seed mean, dots = seeds, dashed = a-priori)")
        _grid(ax, axis="y")

    # (c) per-class breakdown, all vs selected, tracking vs probe (first scaling with both arms)
    ax = fig.add_subplot(gs[0, 2])
    width = 0.38
    xpos = np.arange(len(CLASS_ORDER))
    s = "rel" if "rel" in scalings else scalings[0]
    rs = [r for r in runs if r["scaling"] == s]
    for k, a in enumerate(("all", "selected")):
        ra = [r for r in rs if r["arm"] == a]
        if not ra:
            continue
        tr = np.array([[r["per_class"][c]["tracking"] for c in CLASS_ORDER] for r in ra]).mean(axis=0)
        pb = np.array([[r["per_class"][c]["probe"] for c in CLASS_ORDER] for r in ra]).mean(axis=0)
        x = xpos + (k - 0.5) * width
        ax.bar(x, tr, width * 0.92, color=col[a], label=f"{a}: tracking error")
        ax.bar(x, pb, width * 0.92, bottom=tr, color=col[a], alpha=0.4, label=f"{a}: probe cost")
    hc = np.array([[r["per_class"][c]["hold"] for c in CLASS_ORDER] for r in rs]).mean(axis=0)
    ax.plot(xpos, hc, "_", color=INK, ms=22, mew=1.6, label="hold calibration")
    ax.set_yscale("log")
    ax.set_xticks(xpos, [SHORT[c] for c in CLASS_ORDER], fontsize=8.5)
    ax.set_ylabel("excess error, summed over the class (budgets)")
    ax.set_title(f"(c) {s} scaling: where the excess comes from")
    _grid(ax, axis="y")
    ax.legend(fontsize=7.5)

    # (d, e) traces: per-class e^2 over time for one seed, all vs selected
    for j, s in enumerate(scalings):
        ax = fig.add_subplot(gs[1, j])
        rs = [r for r in runs if r["scaling"] == s and r["seed"] == min(x["seed"] for x in runs)]
        for r in rs:
            if r["arm"] not in ("all", "selected"):
                continue
            t = np.array(r["trace"]["cycle"]) / 1e6
            tot = np.array([sum(d[c] * r["per_class"][c]["n"] for c in CLASS_ORDER) for d in r["trace"]["e2"]])
            ax.plot(t, tot, color=col[r["arm"]], lw=1.4, label=f"{r['arm']}: tracking (all classes)")
            if r["arm"] == "all":
                h = np.array([sum(d[c] * r["per_class"][c]["n"] for c in CLASS_ORDER) for d in r["trace"]["e2_hold"]])
                ax.plot(t, h, color=HOLD, lw=1.4, label="hold calibration")
        ax.set_yscale("log")
        ax.set_xlabel("time (s)")
        ax.set_ylabel("summed e² (budgets; probes excluded)")
        ax.set_title(f"({'de'[j]}) {s} scaling, seed {min(x['seed'] for x in runs)}: tracking over the run")
        _grid(ax)
        ax.legend(fontsize=7.5)

    # (f) f01 detail: steering it with one gain
    ax = fig.add_subplot(gs[1, 2])
    rs = [r for r in runs if r["scaling"] == "abs" and r["seed"] == 1]
    order = [a for a in ("selected", "all", "uniform_sel", "uniform") if any(r["arm"] == a for r in rs)]
    for i, a in enumerate(order):
        r = next(r for r in rs if r["arm"] == a)
        vals = [r["per_class"][c]["excess"] for c in ("f01", "drag", "pi_amp")]
        ax.bar(np.arange(3) + (i - (len(order) - 1) / 2) * 0.2, vals, 0.18, color=col[a], label=a)
    hc = [np.mean([r["per_class"][c]["hold"] for r in rs]) for c in ("f01", "drag", "pi_amp")]
    ax.plot(np.arange(3), hc, "_", color=INK, ms=26, mew=1.6, label="hold calibration")
    ax.set_yscale("log")
    ax.set_xticks(range(3), [LABEL[c] for c in ("f01", "drag", "pi_amp")], fontsize=8.5)
    ax.set_ylabel("excess incl. probes (budgets)")
    ax.set_title("(f) abs, seed 1: the small parameters under each arm")
    _grid(ax, axis="y")
    ax.legend(fontsize=7.5)

    cfg = runs[0]
    fig.suptitle(f"Closed-loop streaming runs with matched Wu-et-al. drift: steer everything vs only the parameters "
                 f"worth steering  [d=5, {cfg['cycles']:.0e} cycles = {cfg['cycles'] * 1e-6:.0f} s, calibration "
                 f"{cfg['t_cal_h'] * 60:.0f} min old, B={cfg['B']}×S={cfg['S']}, σ={cfg['sigma']}]",
                 fontsize=12)
    path = os.path.join(FIG_DIR, "selective_steering.png")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    json.dump(summary, open(os.path.join(OUT_DIR, "summary.json"), "w"), indent=1)
    print(f"Saved '{path}'")
    print(json.dumps(summary, indent=1))


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    fig_magnitudes(plt)
    fig_runs(plt)


if __name__ == "__main__":
    main()
