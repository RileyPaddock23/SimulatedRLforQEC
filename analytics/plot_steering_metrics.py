"""
Cost-based steering advantage and the drift-information number xi
=================================================================
From `streaming_schedule_sweep.py moving` runs with per-cycle window statistics (e_apply_var;
older runs via analytics/backfill_window_var.py). One update's estimate e_hat = -g / k_T is
scored at every cycle of the window where it is in force:

    cost = <(e_hat - e(t))^2>_t + sigma^2       (excess error budgets, incl. probing)

Figure 1 (advantage): r = 1 - cost / reference vs N = B S, for one kind, against
  - a random calibration (device calibrated at a random time, never touched): reference A^2
  - the best fixed setting (the drift center):                                reference A^2 / 2

Figure 2 (xi): for N << P the per-cycle error is E^2 ~ a / N + (kappa A N / P)^2, with a the
frozen-time noise constant (gradient_information.py fits, delta^2 = a / N) and
kappa = pi sqrt(2 + 1/6) for a sinusoid with random phases (lag over N plus spread within the
window). With xi = a kappa / (P A^2):
  (a) E_min / A = 1.375 xi^(1/3) at N_0 2^(-1/3), N_0 = (a P^2 / (kappa A)^2)^(1/3) (measured
      minimum taken over N <= P / 4, the tracking regime);
  (b) all curves collapse onto E / (A xi^(1/3)) = sqrt(N_0 / N + (N / N_0)^2) (shown for N <= P / 4).
The cross-talk term b e_rms^2 / B is left out of the model.

    python analytics/plot_steering_metrics.py
    python analytics/plot_steering_metrics.py advantage runs/streaming/tracking_vs_N_ar1.jsonl [kind] [B]
"""

import json
import os
from collections import defaultdict

import numpy as np

KINDS = ("2q", "1q", "qubit")
RESPONSE = "runs/streaming/schedule_sweep_response.json"
SOURCES = [("runs/streaming/tracking_vs_N_P5e7.jsonl", 2000),
           ("runs/streaming/gradient_information_drift_wide_windowvar.jsonl", 2000)]
KAPPA = np.pi * np.sqrt(2 + 1 / 6)
INK, MUTED = "#1f1f1e", "#6b6a63"
KIND_COLOR = {"2q": "#2a78d6", "1q": "#eb6834", "qubit": "#c2448a"}
PERIOD_MARKER = ["o", "s", "^", "D"]
C_RANDOM, C_CENTER = "#2a78d6", "#eb6834"


def load(path, B):
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    rows = [r for r in rows if r["B"] == B]
    if any("e_apply_var" not in r for r in rows):
        raise SystemExit(f"{path}: runs lack e_apply_var (backfill with analytics/backfill_window_var.py)")
    return rows


def curves(rows, k):
    """(P, kind) -> sorted [(N, mean e^2 over params and reps)]"""
    acc = defaultdict(list)
    for r in rows:
        kinds = np.asarray(r["kinds"])
        for kd in KINDS:
            m = kinds == kd
            e_hat = -np.asarray(r["g"])[m] / k[kd]
            acc[(r["period"], kd, r["N"])].append(
                (e_hat - np.asarray(r["e_apply"])[m]) ** 2 + np.asarray(r["e_apply_var"])[m])
    out = defaultdict(list)
    for (P, kd, N), v in acc.items():
        out[(P, kd)].append((N, float(np.mean(np.concatenate(v)))))
    return {key: sorted(v) for key, v in out.items()}


def paper_style(plt):
    plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "cm",
                         "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in",
                         "xtick.top": True, "ytick.right": True, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "pdf.fonttype": 42, "savefig.dpi": 300})


def save(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path)
    fig.savefig(path[:-4] + ".png")
    print(f"Plot saved to '{path}' (+ .png preview)")


def plot_advantage(plt, cv, P, kind, A, sigma, out, ylim=(-1.5, 0.6)):
    pts = cv[(P, kind)]
    N = np.array([n for n, _ in pts], float)
    cost = np.array([c for _, c in pts]) + sigma ** 2
    ylim = (ylim[0], min(1.0, max(ylim[1], float(np.max(1 - cost / A ** 2)) + 0.1)))  # fit the best r
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    ax.axhline(0, color=MUTED, lw=0.8, zorder=1)
    for ref, col, ls, mk, label in ((A ** 2, C_RANDOM, "-", "o", "vs. random calibration ($A^2$)"),
                                    (A ** 2 / 2, C_CENTER, "--", "s", r"vs. fixed at drift center ($A^2/2$)")):
        r = 1 - cost / ref
        ax.plot(N, np.clip(r, ylim[0], None), ls, color=col, lw=1.2, zorder=3)
        on = r >= ylim[0]
        ax.plot(N[on], r[on], mk, color=col, ms=3.5, zorder=4, label=label)
        ax.plot(N[~on], np.full((~on).sum(), ylim[0]), "v", color=col, ms=4, mfc="none", mew=0.8, zorder=4,
                clip_on=False)
        i = int(np.argmax(r))
        print(f"  {label}: best r = {r[i]:+.3f} at N = {N[i]:.2e}; r at largest N = {r[-1]:+.3f}")
    ax.set_xscale("log")
    ax.set_ylim(*ylim)
    ax.set_xlabel(r"Cycles per update $N = BS$")
    ax.set_ylabel(r"Steering advantage $r$")
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout(pad=0.3)
    save(fig, out)
    plt.close(fig)


def plot_xi(plt, cv, fits, A, out):
    Ps = sorted({P for P, _ in cv}, reverse=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.7))
    xs, us = [], []
    print(f"  {'P':>8} {'kind':>6} {'xi':>9} {'E_min/A meas':>13} {'theory':>7} {'N_min meas':>11} {'N* theory':>10}")
    for P in Ps:
        mk = PERIOD_MARKER[Ps.index(P)]
        for kd in KINDS:
            a = fits[kd][0]
            xi = a * KAPPA / (P * A ** 2)
            N0 = (a * P ** 2 / (KAPPA * A) ** 2) ** (1 / 3)
            pts = cv[(P, kd)]
            N = np.array([n for n, _ in pts], float)
            E = np.sqrt([c for _, c in pts])
            small = N <= P / 4  # tracking regime; beyond it the window spans whole periods (re-centering)
            i = int(np.flatnonzero(small)[np.argmin(E[small])])
            xs.append(xi)
            # hollow when the measured minimum sits at the edge of the grid (not bracketed: overestimates E_min)
            bracketed = 0 < i < np.flatnonzero(small)[-1]
            ax1.plot(xi, E[i] / A, mk, color=KIND_COLOR[kd], ms=5, mfc=KIND_COLOR[kd] if bracketed else "none",
                     mec=KIND_COLOR[kd], mew=1.0)
            ax2.plot(N[small] / N0, E[small] / (A * xi ** (1 / 3)), mk, color=KIND_COLOR[kd], ms=3.5, alpha=0.9)
            us += list(N[small] / N0)
            print(f"  {P:8.0e} {kd:>6} {xi:9.3e} {E[i] / A:13.3f} {1.375 * xi ** (1 / 3):7.3f} {N[i]:11.2e} "
                  f"{N0 * 2 ** (-1 / 3):10.2e}")
    xf = np.geomspace(min(xs) / 3, max(xs) * 3, 100)
    ax1.plot(xf, 1.375 * xf ** (1 / 3), "-", color=MUTED, lw=1, zorder=0, label=r"$1.375\,\xi^{1/3}$")
    ax1.axhline(1, color=MUTED, lw=0.8, ls=":", zorder=0)
    ax1.text(xf[-1], 0.97, "random calibration ", va="top", ha="right", fontsize=7, color=MUTED)
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel(r"$\xi = a\kappa / (P A^2)$")
    ax1.set_ylabel(r"Best tracking error $E_{\min}/A$")
    ax1.set_title("(a)", loc="left", fontsize=8)
    from matplotlib.ticker import FormatStrFormatter, LogLocator, NullFormatter
    for ax in (ax1, ax2):
        ax.yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
        ax.yaxis.set_minor_formatter(NullFormatter())
    u = np.geomspace(min(us) / 1.5, max(us) * 1.5, 200)
    ax2.plot(u, np.sqrt(1 / u + u ** 2), "-", color=MUTED, lw=1, zorder=0, label=r"$\sqrt{N_0/N + (N/N_0)^2}$")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel(r"$N / N_0$")
    ax2.set_ylabel(r"$E / (A\,\xi^{1/3})$")
    ax2.set_title("(b)", loc="left", fontsize=8)
    from matplotlib.lines import Line2D
    kind_h = [Line2D([], [], ls="", marker="o", color=KIND_COLOR[kd], ms=4, label=kd) for kd in KINDS]
    per_h = [Line2D([], [], ls="", marker=PERIOD_MARKER[Ps.index(P)], color=MUTED, ms=4, label=f"$P$ = {P:.0e}")
             for P in Ps]
    hollow = Line2D([], [], ls="", marker="o", color=MUTED, mfc="none", ms=4, label="min. not bracketed")
    ax1.legend(handles=kind_h + per_h + [hollow] + ax1.get_legend_handles_labels()[0][:1], loc="upper left", ncol=2, columnspacing=1.0,
               frameon=False)
    ax2.legend(loc="upper center", frameon=False)
    fig.tight_layout(pad=0.3, w_pad=1.5)
    save(fig, out)
    plt.close(fig)


def main():
    with open(RESPONSE) as f:
        resp = json.load(f)
    k, fits = resp["k"], resp["fits"]
    rows = [r for path, B in SOURCES for r in load(path, B)]
    A, sigma = rows[0]["amplitude"], rows[0]["sigma"]
    if any(r["amplitude"] != A or r["sigma"] != sigma for r in rows):
        raise SystemExit("mixed amplitude / sigma across sources")
    cv = curves(rows, k)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    paper_style(plt)
    print("Figure 1: steering advantage, qubit, P = 5e7")
    plot_advantage(plt, cv, 5e7, "qubit", A, sigma, "figures/streaming/steering_advantage_qubit_P5e7.pdf")
    print("Figure 2: xi")
    plot_xi(plt, cv, fits, A, "figures/streaming/xi_collapse.pdf")


def main_advantage(path, kind="qubit", B=2000, out_prefix=None):
    """Figure 1 for every period in one sweep file (e.g. AR(1) drift), one PDF per period."""
    with open(RESPONSE) as f:
        k = json.load(f)["k"]
    rows = load(path, int(B))
    A, sigma = rows[0]["amplitude"], rows[0]["sigma"]
    drift = rows[0].get("drift", "sin")
    cv = curves(rows, k)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    paper_style(plt)
    prefix = out_prefix or f"figures/streaming/steering_advantage_{kind}_{drift}"
    for P in sorted({r["period"] for r in rows}):
        print(f"Steering advantage, {kind}, drift {drift}, P = {P:.0e}")
        plot_advantage(plt, cv, P, kind, A, sigma, f"{prefix}_P{P:.0e}.pdf".replace("+", ""))


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "advantage":
        main_advantage(*sys.argv[2:])  # advantage PATH [kind] [B] [out_prefix]
    else:
        main()
