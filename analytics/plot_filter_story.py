"""
From trajectories to spectra to a filter: one run (Adam lr 0.01, A = 1, 50M cycles, 1/f^1.5 drift).

  (a) trajectory of the optimum p(t) and the agent's applied mean mu(t) for one parameter
  (b) their power spectra S_pp and S_mumu (Welch, averaged over all tracked parameters), with S_mumu
      split into the part driven by the drift, |H|^2 S_pp, and the agent's own noise, (1 - gamma^2) S_mumu
  (c) the filter: |H|^2 = |S_mup|^2 / S_pp^2 (from the cross-spectrum) next to the naive power ratio
      S_mumu / S_pp; the two differ by the coherence, ratio = |H|^2 / gamma^2

    python analytics/plot_filter_story.py
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.signal as si

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from drift_filter import ID_DIR, T_U  # noqa: E402

RUN = "runs/streaming/drift_filter/validate/adam0.01_powerlaw1.5.npz"
OUT = "figures/streaming/rl_filter_story.png"
NPERSEG = 512
BURN = 50
P_COLOR, MU_COLOR, GRAY, INK = "#6b6a63", "#2a78d6", "#a8a69e", "#1f1f1e"
WINDOW = (20e6, 30e6)  # cycles shown in (a)


def main():
    d = np.load(RUN, allow_pickle=True)
    cyc, mu, p, kinds = d["cycle"][BURN:], d["mu"][BURN:].astype(float), d["p_opt"][BURN:].astype(float), d["kinds"].astype(str)
    fs = 1.0 / T_U
    f, Spp = si.welch(p, fs=fs, nperseg=NPERSEG, axis=0)
    _, Smm = si.welch(mu, fs=fs, nperseg=NPERSEG, axis=0)
    _, Spm = si.csd(p, mu, fs=fs, nperseg=NPERSEG, axis=0)
    f, Spp, Smm, Spm = f[1:], Spp.mean(1)[1:], Smm.mean(1)[1:], Spm.mean(1)[1:]
    H2 = np.abs(Spm / Spp) ** 2

    fig, axes = plt.subplots(1, 3, figsize=(20, 6.2), dpi=130)
    # (a) trajectories: the 2q parameter with the most drift motion
    i = np.flatnonzero(kinds == "2q")[np.argmax(p[:, kinds == "2q"].var(axis=0))]
    ax = axes[0]
    w = 50  # 50 updates = 1M cycles
    p_avg = np.convolve(p[:, i], np.ones(w) / w, mode="same")
    sel = (cyc >= WINDOW[0]) & (cyc <= WINDOW[1])
    t_start = cyc - T_U / 2  # mu_n is applied from the start of update n to the start of update n + 1
    ax.plot(cyc[sel] / 1e6, p[sel, i], color=P_COLOR, lw=0.9, label="optimum $p(t)$ (drift), once per update")
    ax.plot(cyc[sel] / 1e6, p_avg[sel], color=INK, lw=1.3, ls="--", label="optimum, 1M-cycle moving average")
    ax.step(t_start[sel] / 1e6, mu[sel, i], where="post", color=MU_COLOR, lw=1.8, label="applied mean $\\mu(t)$ (agent)")
    ax.set_xlim(WINDOW[0] / 1e6, WINDOW[1] / 1e6)
    ax.set_xlabel("Time (M cycles)")
    ax.set_ylabel("Parameter value relative to calibration (tolerance units)")
    ax.set_title("(a) Trajectories: one 2q parameter, 20M to 30M cycles", fontsize=10)
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(True, ls="--", alpha=0.35)

    # (b) power spectra
    ax = axes[1]
    ax.plot(f, Spp, color=P_COLOR, lw=2.2, label="drift $S_{pp}$")
    ax.plot(f, Smm, color=MU_COLOR, lw=2.2, label="agent $S_{\\mu\\mu}$")
    ax.plot(f, np.abs(Spm) ** 2 / Spp, color=MU_COLOR, lw=1.2, ls=(0, (4, 2)), label="$|S_{\\mu p}|^2 / S_{pp}$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Frequency $f$ (1 / cycle)")
    ax.set_ylabel("PSD (tolerance$^2$ cycles)")
    ax.set_title(f"(b) Power spectra (Welch, {NPERSEG}-update segments, {p.shape[1]} parameters averaged)",
                 fontsize=10)
    ax.legend(fontsize=9, loc="lower left")
    ax.grid(True, ls="--", alpha=0.35, which="both")

    # (c) filter
    ax = axes[2]
    ax.plot(f, Smm / Spp, color=GRAY, lw=1.6, ls=":", label="power ratio $S_{\\mu\\mu} / S_{pp}$")
    ax.plot(f, H2, color=MU_COLOR, lw=2.2, label="filter $|H|^2 = |S_{\\mu p}|^2 / S_{pp}^2$ (cross-spectrum)")
    ax.axhline(1, color=INK, lw=0.8, ls="--")
    ax.text(f[-1], 1.4, "perfect tracking ($|H|^2 = 1$)", ha="right", fontsize=8, color=INK)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Frequency $f$ (1 / cycle)")
    ax.set_ylabel("Power gain, drift $\\to$ agent")
    ax.set_title("(c) Correlation of Drifting and Steered Power", fontsize=10)
    ax.legend(fontsize=9, loc="lower left")
    ax.grid(True, ls="--", alpha=0.35, which="both")

    fig.suptitle("Adam lr 0.01 under $1/f^{1.5}$ drift (A = 1), one 50M-cycle run: trajectories $\\to$ spectra $\\to$ filter",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT, dpi=130)
    plt.close()
    print(f"Saved '{OUT}'  (parameter {i})")


if __name__ == "__main__":
    main()
