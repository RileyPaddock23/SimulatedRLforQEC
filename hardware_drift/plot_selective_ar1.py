"""
Figure for hardware_drift/selective_ar1.py
==========================================
  figures/hardware_drift/selective_ar1.png

    python -m hardware_drift.plot_selective_ar1
"""

import json
import os

import numpy as np

from hardware_drift.plot_selective import INK2, _grid, _style
from hardware_drift.selective_ar1 import CFG, OUT_DIR, hold_cost, oracle_cost, setup, sgd_cost

FIG_DIR = "figures/hardware_drift"
# tau = 6 h arms. adam_* = first Adam choice (40x1500), adam2_* = sweep optimum (80x1500),
# adam_sel_pcs = adam2 with a separate sigma per class.
ARMS = ["sgd_sel", "sgd_all", "adam_sel", "adam_all", "adam2_sel", "adam2_all", "adam_sel_pcs"]
MAIN = ["sgd_sel", "sgd_all", "adam2_sel", "adam2_all", "adam_sel_pcs"]   # panels a, c
TAU1 = ["sgd_sel_tau1", "adam_sel_tau1"]
HOLD_C = "tab:gray"
# colour, line style, hatch, filled marker
STYLE = {
    "sgd_sel": ("tab:blue", "-", None, True), "sgd_all": ("tab:blue", "--", "//", False),
    "adam_sel": ("#f7c08a", "-", None, True), "adam_all": ("#f7c08a", "--", "//", False),
    "adam2_sel": ("tab:orange", "-", None, True), "adam2_all": ("tab:orange", "--", "//", False),
    "adam_sel_pcs": ("tab:red", "-.", None, True),
    "sgd_sel_tau1": ("tab:blue", "-", None, True), "adam_sel_tau1": ("tab:orange", "-", None, True),
}
CLASSES = ["cz_g", "cz_phase", "f01", "drag", "pi_amp"]
SHORT = {"cz_g": "CZ g", "cz_phase": "CZ phase", "f01": "f01", "drag": "DRAG", "pi_amp": "π amp"}


def _load(name):
    return [json.loads(l) for l in open(os.path.join(OUT_DIR, f"{name}.jsonl")) if l.strip()]


def _name(arm, r, short=False):
    sep = "\n" if short else ", "
    agent = "SGD" if arm.startswith("sgd") else "Adam"
    mask = "all" if "_all" in arm else "selected"
    shape = f"{r['B']}×{r['S']}"
    extra = " σ/class" if arm.endswith("pcs") else ""
    if agent == "SGD":
        return f"SGD{sep}{mask}"
    if short and extra:
        return f"Adam {shape}{sep}σ/class, sel."
    return f"Adam {shape}{extra}{sep}{mask}"


def _ratio(r):
    e = r["scores"]["all"]["excess"]
    return e["insitu"] / e["hold"]


def _predicted_ratios(seeds, tau_h):
    """Predicted in situ / hold per seed for the SGD arms (exact linear model) and the optimal-filter bound."""
    cfg = dict(CFG, tau_h=tau_h)
    pred = json.load(open(os.path.join(OUT_DIR, f"predict_tau{tau_h:g}.json")))
    out = {"sel": [], "all": [], "oracle": []}
    for seed in seeds:
        _, _, sc, k, V1, cand = setup(seed, cfg)
        hold = hold_cost(sc, cfg)
        for m in ("sel", "all"):
            p = pred["sgd"][m]
            c = sgd_cost(sc, k, V1, p["lr"], p["B"], p["S"], p["sigma"], cfg)
            c = np.minimum(c, hold) if m == "sel" else c
            out[m].append(c[cand].sum() / hold[cand].sum())
        o = pred["oracle_sel"]
        c = np.minimum(oracle_cost(sc, k, V1, o["B"], o["S"], o["sigma"], cfg), hold)
        out["oracle"].append(c[cand].sum() / hold[cand].sum())
    return out


def _ratio_panel(ax, arms, by, pr, labels):
    for i, a in enumerate(arms):
        col, _, _, filled = STYLE[a]
        meas = [_ratio(r) for r in by[a]]
        ax.plot(np.full(len(meas), i) + np.linspace(-0.12, 0.12, len(meas)), meas, "o", color=col, ms=7,
                mfc=col if filled else "white", mew=1.5)
        ax.text(i, max(meas) + 0.04, f"{np.mean(meas):.2f}", ha="center", fontsize=8)
        if a.startswith("sgd"):
            ax.hlines(np.mean(pr["all" if "_all" in a else "sel"]), i - 0.3, i + 0.3, color="black", lw=1.8)
    ax.axhline(np.mean(pr["oracle"]), color=INK2, ls=":", lw=1.2)
    ax.text(len(arms) - 0.55, np.mean(pr["oracle"]) - 0.06, "optimal-filter bound (sel.)", fontsize=7.5,
            color=INK2, ha="right")
    ax.axhline(1, color=HOLD_C, lw=1.2)
    ax.text(-0.4, 1.015, "hold", fontsize=8, color=INK2, ha="left")
    ax.hlines([], 0, 0, color="black", lw=1.8, label="SGD a-priori prediction")
    ax.plot([], [], "o", color=INK2, ms=6, label="measured, per seed (seed mean above)")
    ax.set_xticks(range(len(arms)), labels, fontsize=7.5)
    ax.set_xlim(-0.5, len(arms) - 0.5)
    ax.set_ylim(0, 1.2)
    ax.set_ylabel("in situ excess / hold excess (100 s)")
    _grid(ax, axis="y")
    ax.legend(fontsize=7.5, loc="lower left")


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    rs = _load("runs")
    by = {a: sorted([r for r in rs if r["tag"].startswith(a + "_s")], key=lambda r: r["seed"]) for a in ARMS + TAU1}
    seeds = [r["seed"] for r in by["sgd_sel"]]
    p = {a: by[a][0] for a in ARMS + TAU1}
    fig = plt.figure(figsize=(23, 11))
    gs = fig.add_gridspec(2, 4, hspace=0.38, wspace=0.27)

    # (a) excess over the run, mean of seeds
    ax = fig.add_subplot(gs[0, :2])
    r0 = by["sgd_sel"]
    t = np.array(r0[0]["trace"]["cycle"]) * 1e-6
    ax.plot(t, np.mean([r["trace"]["hold"] for r in r0], axis=0), color=HOLD_C, lw=2, label="hold calibration")
    for a in MAIN:
        col, ls, _, _ = STYLE[a]
        t = np.array(by[a][0]["trace"]["cycle"]) * 1e-6
        y = np.mean([r["trace"]["insitu"] for r in by[a]], axis=0)
        ax.plot(t, y, color=col, ls=ls, lw=2 if ls != "--" else 1.4, label=f"{_name(a, p[a])} (in situ)")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, None)
    ax.set_xlabel("time in run (s)")
    ax.set_ylabel("excess error, all drifting parameters (budgets)")
    ax.set_title(f"(a) τ = 6 h: excess over the run, mean of {len(seeds)} seeds "
                 "(in situ: probes during batches, μ during latency)")
    _grid(ax)
    ax.legend(fontsize=8.5, ncol=2, loc="upper right")

    # (b) full-run totals: tracking (μ) + probe tax, seeds as dots
    ax = fig.add_subplot(gs[0, 2:])
    holds = [r["scores"]["all"]["excess"]["hold"] for r in r0]
    ax.bar(0, np.mean(holds), width=0.6, color=HOLD_C, alpha=0.8)
    ax.plot(np.zeros(len(holds)), holds, "o", color="black", ms=4, mfc="white")
    ax.text(0, max(holds) + 0.3, f"{np.mean(holds):.2f}", ha="center", fontsize=8.5)
    for i, a in enumerate(ARMS, 1):
        col, _, hatch, _ = STYLE[a]
        mean = np.mean([r["scores"]["all"]["excess"]["mean"] for r in by[a]])
        ins = [r["scores"]["all"]["excess"]["insitu"] for r in by[a]]
        ax.bar(i, mean, width=0.6, color=col, alpha=0.85, hatch=hatch, edgecolor="white", lw=0)
        ax.bar(i, np.mean(ins) - mean, bottom=mean, width=0.6, color=col, alpha=0.35, hatch=hatch,
               edgecolor="white", lw=0)
        ax.plot(np.full(len(ins), i), ins, "o", color="black", ms=4, mfc="white")
        ax.text(i, max(ins) + 0.3, f"{np.mean(ins):.2f}", ha="center", fontsize=8.5)
    ax.axvspan(2.5, 4.5, color="0.93", zorder=0)
    ax.text(3.5, max(holds) * 1.08, "first Adam choice", ha="center", fontsize=8, color=INK2)
    ax.set_xticks(np.arange(len(ARMS) + 1), ["hold"] + [_name(a, p[a], short=True) for a in ARMS], fontsize=8)
    ax.set_ylim(0, max(holds) * 1.15)
    ax.set_ylabel("excess error, 100 s mean (budgets)")
    ax.set_title("(b) τ = 6 h, full run: tracking error (dark) + probe tax (light)")
    ax.plot([], [], "o", color="black", mfc="white", ms=4, label="in situ per seed (hold: per seed)")
    ax.legend(fontsize=8, loc="upper right")
    _grid(ax, axis="y")

    # (c) per class, second half
    ax = fig.add_subplot(gs[1, 0])
    keys = ["hold"] + MAIN
    w = 0.8 / len(keys)
    for j, key in enumerate(keys):
        src = r0 if key == "hold" else by[key]
        pol = "hold" if key == "hold" else "insitu"
        col, _, hatch, _ = (HOLD_C, "-", None, True) if key == "hold" else STYLE[key]
        v = [max(np.mean([r["scores"]["late"]["per_class"][cl][pol] for r in src]), 1e-4) for cl in CLASSES]
        ax.bar(np.arange(len(CLASSES)) + (j - (len(keys) - 1) / 2) * w, v, width=w * 0.92, color=col, alpha=0.85,
               hatch=hatch, edgecolor="white", lw=0, label="hold" if key == "hold" else _name(key, p[key]))
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 60)
    ax.set_xticks(np.arange(len(CLASSES)), [f"{SHORT[c]}\n{p['sgd_sel']['steered_by_class'][c]} | "
                                            f"{p['adam2_sel']['steered_by_class'][c]}" for c in CLASSES],
                  fontsize=8.5)
    ax.set_ylabel("excess, second half, in situ (budgets)")
    ax.set_title("(c) τ = 6 h per class, 50–100 s\n(steered: SGD sel. | Adam sel.)")
    _grid(ax, axis="y")
    ax.legend(fontsize=6.5, loc="upper right", ncol=2)

    # (d) Adam sweep
    ax = fig.add_subplot(gs[1, 1])
    sw = _load("adam_sweep")
    sigmas = sorted({r["sigma"] for r in sw})
    cols = plt.get_cmap("Oranges")(np.linspace(0.45, 0.95, len(sigmas)))
    mk = {10: "o", 20: "s", 40: "D", 80: "^"}
    for s, c in zip(sigmas, cols):
        sub = [r for r in sw if r["sigma"] == s]
        N = np.array([r["B"] * r["S"] for r in sub])
        y = np.array([r["scores"]["all"]["excess"]["insitu"] for r in sub])
        # lower envelope over B at each N, so the line follows the best batch shape
        Nu = np.unique(N)
        ax.plot(Nu, [y[N == n].min() for n in Nu], color=c, lw=1, alpha=0.6)
        for r, n_, y_ in zip(sub, N, y):
            ax.plot(n_, y_, mk[r["B"]], color=c, ms=7, mec="white", mew=0.6)
        ax.plot([], [], color=c, lw=2, label=f"σ = {s:g}")
    for b, m in mk.items():
        if any(r["B"] == b for r in sw):
            ax.plot([], [], m, color=INK2, ms=6, label=f"B = {b}")
    h = sw[0]["scores"]["all"]["excess"]["hold"]
    ax.axhline(h, color=HOLD_C, lw=1.5, ls=":")
    ax.text(2.2e3, h * 1.04, "hold", color=INK2, fontsize=8)
    best = min(sw, key=lambda r: r["scores"]["all"]["excess"]["insitu"])
    first = [r for r in sw if (r["B"], r["S"], r["sigma"]) == (40, 1500, 0.1)][0]
    for r, txt, off in [(best, "chosen", (-120, 12)), (first, "first choice", (-75, 25))]:
        ax.annotate(txt, (r["B"] * r["S"], r["scores"]["all"]["excess"]["insitu"]), xytext=off,
                    textcoords="offset points", fontsize=8, arrowprops=dict(arrowstyle="->", color=INK2))
    ax.set_xscale("log")
    ax.set_yscale("log")
    from matplotlib.ticker import NullFormatter
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks([2e3, 1e4, 6e4, 1.2e5, 4.8e5], ["2e3", "1e4", "6e4", "1.2e5", "4.8e5"])
    ax.set_yticks([6, 8, 10, 15, 20], ["6", "8", "10", "15", "20"])
    ax.set_xlabel("batch length N = B·S (cycles); latency fixed at 1e4")
    ax.set_ylabel("excess, 50 s run, in situ (budgets)")
    ax.set_title("(d) Adam lr 0.01 sweep (selected mask, seed 1)\nσ > 0.1: oracle mask steers fewer CZ parameters")
    _grid(ax)
    ax.legend(fontsize=7, ncol=2, loc="upper right")

    # (e) predicted vs measured, as a fraction of hold, tau = 6 h
    ax = fig.add_subplot(gs[1, 2])
    short = {"sgd_sel": "SGD\nsel.", "sgd_all": "SGD\nall", "adam_sel": "A40\nsel.", "adam_all": "A40\nall",
             "adam2_sel": "A80\nsel.", "adam2_all": "A80\nall", "adam_sel_pcs": "A80 σ/cl.\nsel."}
    _ratio_panel(ax, ARMS, by, _predicted_ratios(seeds, 6.0), [short[a] for a in ARMS])
    ax.set_title("(e) τ = 6 h: measured vs predicted\n(A40 / A80 = Adam 40×1500 / 80×1500)")

    # (f) tau = 1 h
    ax = fig.add_subplot(gs[1, 3])
    holds1 = [r["scores"]["all"]["excess"]["hold"] for r in by["sgd_sel_tau1"]]
    labels = [f"SGD sel.\nlr {p['sgd_sel_tau1']['lr']:.2g}, {p['sgd_sel_tau1']['B']}×{p['sgd_sel_tau1']['S']}, "
              f"σ {p['sgd_sel_tau1']['sigma']:.2g}\nsteers {p['sgd_sel_tau1']['n_steered']}",
              f"Adam sel.\n{p['adam_sel_tau1']['B']}×{p['adam_sel_tau1']['S']}, σ {p['adam_sel_tau1']['sigma']:.2g}"
              f"\nsteers {p['adam_sel_tau1']['n_steered']}"]
    _ratio_panel(ax, TAU1, by, _predicted_ratios(seeds, 1.0), labels)
    ax.set_title(f"(f) τ = 1 h (hold {np.mean(holds1):.1f} budgets, vs {np.mean(holds):.1f} at 6 h)\n"
                 "SGD re-optimised for τ = 1 h; Adam kept at τ = 6 h settings")

    a2 = p["adam2_sel"]
    fig.suptitle("Selective steering with AR(1) drift (matched to Wu et al. at their cadence, rel scaling), "
                 "d=5, latency 10 ms.   τ = 6 h: "
                 f"SGD sel: lr {p['sgd_sel']['lr']:.2g}, {p['sgd_sel']['B']}×{p['sgd_sel']['S']}, σ {p['sgd_sel']['sigma']:.3g}; "
                 f"SGD all: lr {p['sgd_all']['lr']:.2g}, {p['sgd_all']['B']}×{p['sgd_all']['S']}, σ {p['sgd_all']['sigma']:.3g}; "
                 f"Adam: lr 0.01, σ {a2['sigma']:.3g} (σ/class: CZ g {p['adam_sel_pcs']['sigma_cls']['cz_g']:.3g}, "
                 f"CZ phase {p['adam_sel_pcs']['sigma_cls']['cz_phase']:.3g})",
                 fontsize=11.5)
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, "selective_ar1.png")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved '{path}'")


if __name__ == "__main__":
    main()
