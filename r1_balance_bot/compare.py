"""
Compare several controllers on the SAME seeds: a metrics table plus overlay plots.

    python compare.py --models pid runs/stand_A/final_model.zip runs/stand_B/final_model.zip
    python compare.py --models pid runs/move_*/final_model.zip --scenario drive
    python compare.py --models pid runs/x/final_model.zip --push-force 8     # harder than training

Each model is evaluated with its own run's config (observation layout must match it),
but every one of them gets the same robot randomisation, pushes and episode settings,
taken from --config (default configs/stand.yaml) plus the overrides below.

Output (default eval_out/compare_<scenario>/):
    compare.png     pitch, speed, yaw rate, torque, wheel speed and floor path, all controllers overlaid (seed 1000)
    summary.csv     the metrics table
"""
from __future__ import annotations

import argparse
import copy
import csv
from pathlib import Path

import numpy as np
import yaml

from balance_bot import DEFAULT_CONFIG, BalanceBotEnv, deep_update
from evaluate import find_run_config, make_controller, metrics, run_episode

HERE = Path(__file__).parent


def label_of(model: str) -> str:
    return model if model in ("pid", "zero") else Path(model).parent.name


def env_config_for(model: str, base: dict) -> dict:
    """The model's own obs settings (so its network fits), with the shared test conditions."""
    cfg = copy.deepcopy(base)
    if model not in ("pid", "zero"):
        rc = find_run_config(Path(model))
        if rc:
            own = yaml.safe_load(rc.read_text()).get("env", {})
            cfg["obs"] = deep_update(copy.deepcopy(DEFAULT_CONFIG["obs"]), own.get("obs", {}))
    return cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True, help="model .zip paths, 'pid' or 'zero'")
    ap.add_argument("--scenario", default="stand", choices=["stand", "drive", "cmd"])
    ap.add_argument("--vx", type=float, default=0.0)
    ap.add_argument("--wz", type=float, default=0.0)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seconds", type=float)
    ap.add_argument("--config", type=Path, default=HERE / "configs" / "stand.yaml",
                    help="test conditions (randomisation, pushes)")
    ap.add_argument("--push-force", type=float, help="override max push force [N]")
    ap.add_argument("--push-interval", type=float, nargs=2, help="override push interval [s s]")
    ap.add_argument("--nominal", action="store_true", help="no randomisation, no pushes")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    base = deep_update(copy.deepcopy(DEFAULT_CONFIG), (yaml.safe_load(args.config.read_text()) or {}).get("env", {}))
    base["episode_seconds"] = args.seconds or (14.0 if args.scenario == "drive" else base["episode_seconds"])
    if args.push_force is not None: base["push"]["force"] = args.push_force
    if args.push_interval: base["push"]["interval_seconds"] = list(args.push_interval)
    if args.nominal:
        base["randomize"]["enabled"] = False
        base["push"]["enabled"] = False

    out = args.out or HERE / "eval_out" / f"compare_{args.scenario}"
    out.mkdir(parents=True, exist_ok=True)

    results, traces = [], {}
    for model in args.models:
        cfg = env_config_for(model, base)
        ms = []
        for ep in range(args.episodes):
            env = BalanceBotEnv(cfg)
            ctrl = make_controller(model, env)
            rows, fell = run_episode(env, ctrl, args, seed=1000 + ep)
            env.close()
            ms.append(metrics(rows, fell))
            if ep == 0:
                traces[label_of(model)] = rows
        summary = {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}
        results.append({"controller": label_of(model), **summary})
        print(f"  evaluated {label_of(model)}")

    # ---- table
    cols = [("survived", "survival", "{:.0%}"), ("mean_abs_pitch_deg", "mean|pitch|°", "{:.2f}"),
            ("max_abs_pitch_deg", "max|pitch|°", "{:.1f}"), ("vx_rmse", "vx RMSE", "{:.3f}"),
            ("wz_rmse", "wz RMSE", "{:.3f}"), ("drift_m", "drift m", "{:.2f}"),
            ("mean_abs_torque", "|torque| N·m", "{:.3f}")]
    w = max(len(r["controller"]) for r in results) + 2
    p = base["push"]
    cond = "nominal" if args.nominal else f"randomised, pushes ≤{p['force']:g} N every {p['interval_seconds']} s"
    print(f"\nScenario: {args.scenario} | {args.episodes} seeds | {cond}\n")
    print("controller".ljust(w) + "".join(h.rjust(14) for _, h, _ in cols))
    for r in results:
        print(r["controller"].ljust(w) + "".join(f.format(r[k]).rjust(14) for k, _, f in cols))
    with open(out / "summary.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(results[0].keys())); wr.writeheader(); wr.writerows(results)

    # ---- overlay plot (seed 1000)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(16, 8))
    for i, (name, rows) in enumerate(traces.items()):
        a = lambda k: np.array([x[k] for x in rows])
        t, c = a("t"), f"C{i}"
        ax[0, 0].plot(t, np.degrees(a("pitch")), c, label=name, lw=1.2)
        ax[0, 1].plot(t, a("vx"), c, label=name, lw=1.2)
        ax[0, 2].plot(t, a("wz"), c, label=name, lw=1.2)
        ax[1, 0].plot(t, 0.5 * (a("torque_l") + a("torque_r")), c, label=name, lw=0.9, alpha=0.85)
        ax[1, 1].plot(t, 0.5 * (a("wheel_vel_l") + a("wheel_vel_r")), c, label=name, lw=1.2)
        ax[1, 2].plot(a("x") - a("x")[0], a("y") - a("y")[0], c, label=name, lw=1.2)
    first = next(iter(traces.values()))
    ax[0, 1].plot([x["t"] for x in first], [x["cmd_vx"] for x in first], "k--", lw=1, label="command")
    ax[0, 2].plot([x["t"] for x in first], [x["cmd_wz"] for x in first], "k--", lw=1, label="command")
    titles = ["Pitch [deg]", "Forward speed vx [m/s]", "Yaw rate wz [rad/s]",
              "Mean wheel torque [N·m]", "Mean wheel speed [rad/s]", "Path on floor, from start [m]"]
    for x, ttl in zip(ax.flat, titles):
        x.set_title(ttl); x.grid(alpha=0.3); x.legend(fontsize=8)
    for x in list(ax.flat)[:5]:
        x.set_xlabel("time [s]")
    ax[1, 2].axis("equal")
    fig.suptitle(f"Scenario: {args.scenario} | seed 1000 | {cond}")
    fig.tight_layout(); fig.savefig(out / "compare.png", dpi=110); plt.close(fig)
    print(f"\nSaved {out / 'compare.png'} and summary.csv")


if __name__ == "__main__":
    main()
