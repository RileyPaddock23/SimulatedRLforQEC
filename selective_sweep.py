"""
Selective steering under Wu-matched drift: one closed-loop streaming run per call
==================================================================================
Builds the device (equalized sensitivities, two parameters per gate, one per qubit), gives
it the Wu et al. drift profile, predicts each
parameter's cost of holding vs steering from the detector error model
(analytics/a_priori.py), then runs the streaming controller (wait schedule, decoder off)
on either every candidate parameter ("all") or only those predicted to pay ("selected").

The controller is the PEPG gradient agent with plain SGD steps and a fixed probe width.
Each parameter's step uses the a-priori gain schedule: lr_i(n) = g_i(n) / k_i.

Measured excess is exact under the quadratic error model (run_streaming_trial's "excess"),
on the same drift realization as the "hold calibration" score. The output JSON has both the
measured and the predicted excess, per Wu class and in total.

    python selective_sweep.py --arm selected --seed 1 --cycles 1e8
    python selective_sweep.py --arm all --distance 7 --latency 2q=10000,qubit=5000,1q=1000 --out runs/sel/d7_all_s1.json

Every seed (drift, offsets, agent, shot noise) comes from --seed; --device-seed fixes the
device (base rates, sensitivities). One job writes one file, so array jobs don't share output.
"""

import argparse
import json
import os
import time

import numpy as np

from analytics.a_priori import predict, response_constants
from code_envs.noise_envs_wu import CLASS_ORDER, install_wu, wu_profile
from code_envs.streaming_env import StreamingQECEnv
from run_experiment import build_env, make_agent
from run_streaming_experiment import kind_latency, run_streaming_trial

CPE = 1_000_000.0  # cycles per env epoch (1 s at 1 us per cycle)
DRIFT_UPDATE = 1000  # cycles between error-rate refreshes from the drift
REBASE = 2048  # cycles between fresh simulators (speed only)


def parse_latency(text: str, env):
    """"10000" (every parameter) or "2q=10000,qubit=5000,1q=1000" (per kind; unlisted kinds get default=, else 0)."""
    if "=" not in text:
        return int(float(text))
    table = {k: int(float(v)) for k, v in (item.split("=") for item in text.split(","))}
    return kind_latency(env, table, default=table.pop("default", 0))


def build_device(args):
    a = argparse.Namespace(code=args.code, distance=args.distance, rounds=args.rounds, base_error=args.scale,
                           error_budget=args.scale, drift="sinusoidal", drift_frequency=1e-3, drift_amplitude=0.0,
                           initial_offset=0.0, qubit_initial_offset=0.0, seed=args.device_seed,
                           params_per_gate=args.params_per_gate)
    env = build_env(a, max_epochs=2)
    env.equalize_sensitivities()
    return env


def per_class(cls, values, mask=None):
    sel = np.ones(len(cls), bool) if mask is None else mask
    return {c: float(np.asarray(values)[(cls == c) & sel].sum()) for c in CLASS_ORDER}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", choices=("all", "selected"), required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--code", default="surface")
    p.add_argument("--distance", type=int, default=5)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--scale", type=float, default=8e-4, help="base 2q error = error budget")
    p.add_argument("--params-per-gate", type=int, default=2)
    p.add_argument("--device-seed", type=int, default=1)
    p.add_argument("--cycles", type=float, default=1e8)
    p.add_argument("--B", type=int, default=20, help="candidates per update")
    p.add_argument("--S", type=int, default=500, help="cycles per candidate")
    p.add_argument("--sigma", type=float, default=0.1, help="probe width (fixed)")
    p.add_argument("--latency", default="10000", help="cycles; one value or per kind, e.g. 2q=10000,qubit=5000")
    p.add_argument("--t-cal-h", type=float, default=0.5, help="calibration age at the start (hours)")
    p.add_argument("--spread", type=float, default=0.5, help="log-normal spread of the drift rates")
    p.add_argument("--out", default=None, help="output JSON (default runs/selective/<tag>.json)")
    args = p.parse_args()

    t0 = time.time()
    tag = (f"{args.code}_d{args.distance}_r{args.rounds}_scale{args.scale:g}_tcal{args.t_cal_h:g}_T{args.cycles:.0e}"
           f"_L{args.latency.replace(',', '+')}_s{args.seed}_{args.arm}")
    out = args.out or os.path.join("runs", "selective", f"{tag}.json")

    env = build_device(args)
    stream = StreamingQECEnv(env, cycles_per_epoch=CPE, drift_update_cycles=DRIFT_UPDATE, decode=False,
                             rebase_cycles=REBASE, seed=0)
    latency = parse_latency(args.latency, env)
    profile = wu_profile(env, t_cal_h=args.t_cal_h, spread=args.spread, seed=args.seed, cycles_per_epoch=CPE)
    horizon = args.cycles + 4 * (args.B * args.S + int(np.max(latency)))
    install_wu(env, profile, seed=args.seed, max_epochs=horizon / CPE)

    consts = response_constants(env, stream)
    unit = env.curvature.sum(axis=0) / env.error_budget
    pr = predict(profile, consts, stream.active_params, unit, args.B, args.S, args.sigma, latency, args.cycles, CPE)
    mask = pr["cand"] if args.arm == "all" else pr["selected"]
    print(f"{tag}: {env.num_params} params, {int(pr['cand'].sum())} candidates, {int(mask.sum())} steered; "
          f"{pr['n']} updates of {pr['T_u']:.0f} cycles", flush=True)

    agent = make_agent(stream, seed=args.seed, steer_mask=mask, sigma_init=args.sigma, sigma_min=args.sigma,
                       sigma_max=args.sigma, lr_mu=0.0, lr_sigma=0.0)
    agent.use_adam, agent.grad_clip = False, 0.0
    k_safe = np.where(consts["k"] > 0, consts["k"], 1.0)
    gains = pr["gains"]

    def set_gains(agent, n):
        agent.lr_mu = (gains[min(n, len(gains) - 1)] / k_safe * mask).astype(np.float32)

    res = run_streaming_trial(env, agent, total_cycles=int(args.cycles), cycles_per_candidate=args.S,
                              batch_size=args.B, latency=latency, eval_interval=int(args.cycles // 20),
                              cycles_per_epoch=CPE, schedule="wait", drift_update_cycles=DRIFT_UPDATE,
                              baselines=False, seed=args.seed + 7919, verbose=False, decode=False,
                              rebase_cycles=REBASE, on_update=set_gains)

    cls = profile["cls"]
    ex = {k: np.asarray(v) for k, v in res["excess"].items()}
    pred_arm = np.where(mask, pr["steer"], pr["hold"])
    # Per-class tracking rms over time, from the loaded mean (about 200 points)
    traj = res["trajectory"]
    mu_hw, p_opt = np.asarray(traj["mu_hw"]), np.asarray(traj["p_opt"])
    every = max(1, len(mu_hw) // 200)
    trace = {"cycle": traj["cycle"][::every],
             **{c: np.sqrt(((mu_hw - p_opt)[::every][:, cls == c] ** 2).mean(axis=1)).tolist() for c in CLASS_ORDER}}

    result = dict(
        tag=tag, config=vars(args), latency=np.asarray(latency).tolist() if np.ndim(latency) else latency,
        n_params=env.num_params, n_candidates=int(pr["cand"].sum()), n_steered=int(mask.sum()),
        steered_per_class={c: int((mask & (cls == c)).sum()) for c in CLASS_ORDER},
        candidates_per_class={c: int((pr["cand"] & (cls == c)).sum()) for c in CLASS_ORDER},
        updates_predicted=pr["n"], updates_run=res["summary"]["num_updates"], T_u=pr["T_u"],
        measured=dict(total={k: float(v.sum()) for k, v in ex.items()},
                      per_class={k: per_class(cls, v) for k, v in ex.items()}),
        predicted=dict(total=dict(arm=float(pred_arm[pr["cand"]].sum()), hold=float(pr["hold"][pr["cand"]].sum())),
                       per_class=dict(arm=per_class(cls, pred_arm, pr["cand"]), hold=per_class(cls, pr["hold"], pr["cand"]))),
        R_median_per_class={c: float(np.median(pr["R"][pr["cand"] & (cls == c)])) if (pr["cand"] & (cls == c)).any()
                            else None for c in CLASS_ORDER},
        tracking_trace=trace, seconds=time.time() - t0,
    )
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        json.dump(result, f, indent=1)
    m, pt = result["measured"]["total"], result["predicted"]["total"]
    print(f"{tag}: excess {m['run']:.3f} budgets (tracking {m['tracking']:.3f}, probe {m['probe']:.3f}), "
          f"hold {m['hold']:.3f}; predicted {pt['arm']:.3f} / hold {pt['hold']:.3f}; {result['seconds']:.0f}s -> {out}",
          flush=True)


if __name__ == "__main__":
    main()
