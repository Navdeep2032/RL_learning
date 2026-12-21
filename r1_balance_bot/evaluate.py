"""
Evaluate a controller on the balance bot: print metrics, save a CSV log and plots,
and optionally watch it in the MuJoCo viewer.

Controllers (--model):
    runs/<run>/final_model.zip   a trained PPO policy
    pid                          the classical cascaded PID baseline (balance_bot/pid.py)
    zero                         no torque at all (watch it fall: the unstable baseline)

Scenarios (--scenario):
    stand    command (0, 0) for 10 s
    drive    scripted sequence: stand -> forward -> forward+turn -> spin -> reverse -> stand
    cmd      fixed command from --vx / --wz
    teleop   drive it yourself in the viewer (implies --render):
             ↑/↓ = speed ±0.1 m/s, ←/→ = turn ±0.25 rad/s, space = stop

Examples:
    python evaluate.py --model pid --scenario drive --render
    python evaluate.py --model runs/stand_*/final_model.zip --episodes 20
    python evaluate.py --model runs/move_*/final_model.zip --scenario teleop
"""
from __future__ import annotations

import argparse
import copy
import csv
import time
from pathlib import Path

import numpy as np
import yaml

from balance_bot import DEFAULT_CONFIG, BalanceBotEnv, PIDController, deep_update

HERE = Path(__file__).parent

# (start_time_s, vx, wz)
DRIVE_SCHEDULE = [
    (0.0, 0.0, 0.0),
    (2.0, 0.4, 0.0),
    (5.0, 0.4, 1.0),
    (8.0, 0.0, -1.0),
    (10.0, -0.3, 0.0),
    (12.0, 0.0, 0.0),
]


def command_at(t: float, scenario: str, args) -> tuple[float, float]:
    if scenario == "stand":
        return 0.0, 0.0
    if scenario == "cmd":
        return args.vx, args.wz
    if scenario == "drive":
        vx, wz = 0.0, 0.0
        for t0, v, w in DRIVE_SCHEDULE:
            if t >= t0:
                vx, wz = v, w
        return vx, wz
    raise ValueError(scenario)


class ZeroController:
    def reset(self): pass
    def predict(self, obs, deterministic=True): return np.zeros(2, dtype=np.float32), None


class SB3Controller:
    def __init__(self, path: Path):
        from stable_baselines3 import PPO
        self.model = PPO.load(path, device="cpu")
    def reset(self): pass
    def predict(self, obs, deterministic=True): return self.model.predict(obs, deterministic=deterministic)


def find_run_config(model_path: Path) -> Path | None:
    for parent in [model_path.parent, model_path.parent.parent]:
        if (parent / "config.yaml").exists():
            return parent / "config.yaml"
    return None


def load_env_config(args) -> dict:
    path = args.config
    if path is None and args.model not in ("pid", "zero"):
        path = find_run_config(Path(args.model))
    if path is None:
        path = HERE / "configs" / "stand.yaml"
    raw = yaml.safe_load(Path(path).read_text()) or {}
    print(f"Env config: {path}")
    return deep_update(copy.deepcopy(DEFAULT_CONFIG), raw.get("env", {}))


def make_controller(name: str, env):
    if name == "pid":
        return PIDController(env)
    if name == "zero":
        return ZeroController()
    return SB3Controller(Path(name))


def run_episode(env, ctrl, args, seed, render=False, teleop=None):
    obs, _ = env.reset(seed=seed)
    ctrl.reset()
    rows, fell = [], False
    for step in range(env.max_steps):
        t = step * env.dt
        cmd = teleop["cmd"] if teleop else command_at(t, args.scenario, args)
        env.set_command(*cmd)
        obs = env._get_obs()                      # refresh obs so it contains the new command
        action, _ = ctrl.predict(obs, deterministic=True)
        tick = time.time()
        obs, _, term, trunc, info = env.step(action)
        s = env.state()
        rows.append({
            "t": t, "cmd_vx": cmd[0], "cmd_wz": cmd[1],
            "pitch": s["pitch"], "pitch_rate": s["pitch_rate"], "vx": s["vx"], "wz": s["wz"],
            "x": s["x"], "y": s["y"],
            "action_l": float(action[0]), "action_r": float(action[1]),
            "torque_l": float(s["torque"][0]), "torque_r": float(s["torque"][1]),
            "wheel_vel_l": float(s["wheel_vel"][0]), "wheel_vel_r": float(s["wheel_vel"][1]),
            **{f"obs_{n}": float(v) for n, v in zip(env.obs_names, obs)},
        })
        if render:
            if not env.viewer_running():
                break
            time.sleep(max(0.0, env.dt - (time.time() - tick)))
        if term:
            fell = True
            break
        if trunc:
            break
    return rows, fell


def metrics(rows, fell, settle_s=1.0):
    r = [x for x in rows if x["t"] >= settle_s] or rows
    a = lambda k: np.array([x[k] for x in r])
    return {
        "survived": not fell,
        "duration_s": rows[-1]["t"] + rows[1]["t"] if len(rows) > 1 else 0.0,
        "mean_abs_pitch_deg": float(np.degrees(np.mean(np.abs(a("pitch"))))),
        "max_abs_pitch_deg": float(np.degrees(np.max(np.abs(a("pitch"))))),
        "vx_rmse": float(np.sqrt(np.mean((a("vx") - a("cmd_vx")) ** 2))),
        "wz_rmse": float(np.sqrt(np.mean((a("wz") - a("cmd_wz")) ** 2))),
        "drift_m": float(np.hypot(rows[-1]["x"] - rows[0]["x"], rows[-1]["y"] - rows[0]["y"])),
        "mean_abs_torque": float(np.mean(np.abs(np.r_[a("torque_l"), a("torque_r")]))),
    }


def plot(rows, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    a = lambda k: np.array([x[k] for x in rows])
    t = a("t")
    fig, ax = plt.subplots(2, 3, figsize=(15, 7.5))
    ax[0, 0].plot(t, np.degrees(a("pitch"))); ax[0, 0].set_title("Pitch [deg]  (+ = leaning forward)")
    ax[0, 1].plot(t, a("vx"), label="vx"); ax[0, 1].plot(t, a("cmd_vx"), "--", label="command")
    ax[0, 1].set_title("Forward speed [m/s]"); ax[0, 1].legend()
    ax[0, 2].plot(t, a("wz"), label="wz"); ax[0, 2].plot(t, a("cmd_wz"), "--", label="command")
    ax[0, 2].set_title("Yaw rate [rad/s]"); ax[0, 2].legend()
    ax[1, 0].plot(t, a("torque_l"), label="left"); ax[1, 0].plot(t, a("torque_r"), label="right")
    ax[1, 0].set_title("Wheel torque [N·m]"); ax[1, 0].legend()
    ax[1, 1].plot(t, a("wheel_vel_l"), label="left"); ax[1, 1].plot(t, a("wheel_vel_r"), label="right")
    ax[1, 1].set_title("Wheel speed [rad/s]"); ax[1, 1].legend()
    ax[1, 2].plot(a("x"), a("y")); ax[1, 2].plot(a("x")[0], a("y")[0], "go", label="start")
    ax[1, 2].set_title("Path on the floor [m]"); ax[1, 2].axis("equal"); ax[1, 2].legend()
    for x in ax.flat:
        x.grid(alpha=0.3)
    for x in ax[:, :2].flat:
        x.set_xlabel("time [s]")
    ax[0, 2].set_xlabel("time [s]")
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="path to a .zip, or 'pid', or 'zero'")
    ap.add_argument("--scenario", default="stand", choices=["stand", "drive", "cmd", "teleop"])
    ap.add_argument("--vx", type=float, default=0.0)
    ap.add_argument("--wz", type=float, default=0.0)
    ap.add_argument("--episodes", type=int, default=10, help="episodes for the metrics (different seeds)")
    ap.add_argument("--seconds", type=float, help="episode length (default: 10 s, drive: 14 s)")
    ap.add_argument("--nominal", action="store_true", help="no domain randomisation, no pushes")
    ap.add_argument("--no-push", action="store_true")
    ap.add_argument("--render", action="store_true", help="watch the first episode in the MuJoCo viewer")
    ap.add_argument("--config", type=Path, help="env config YAML (default: the model's run config)")
    ap.add_argument("--out", type=Path, help="output folder (default: eval_out/<model>_<scenario>)")
    args = ap.parse_args()

    cfg = load_env_config(args)
    cfg["episode_seconds"] = args.seconds or (14.0 if args.scenario == "drive" else cfg["episode_seconds"])
    if args.nominal:
        cfg["randomize"]["enabled"] = False
        cfg["push"]["enabled"] = False
    if args.no_push:
        cfg["push"]["enabled"] = False

    name = args.model if args.model in ("pid", "zero") else Path(args.model).parent.name
    out = args.out or HERE / "eval_out" / f"{name}_{args.scenario}"
    out.mkdir(parents=True, exist_ok=True)

    # -------- teleop: one interactive episode, long timeout
    if args.scenario == "teleop":
        cfg["episode_seconds"] = args.seconds or 600.0
        env = BalanceBotEnv(cfg, render_mode="human")
        ctrl = make_controller(args.model, env)
        tele = {"cmd": [0.0, 0.0]}
        def on_key(key):
            if key == 265: tele["cmd"][0] = round(min(tele["cmd"][0] + 0.1, 1.0), 2)    # up
            elif key == 264: tele["cmd"][0] = round(max(tele["cmd"][0] - 0.1, -1.0), 2)  # down
            elif key == 263: tele["cmd"][1] = round(min(tele["cmd"][1] + 0.25, 2.0), 2)  # left
            elif key == 262: tele["cmd"][1] = round(max(tele["cmd"][1] - 0.25, -2.0), 2) # right
            elif key == 32: tele["cmd"] = [0.0, 0.0]                                       # space
            print(f"command: vx={tele['cmd'][0]:+.2f} m/s  wz={tele['cmd'][1]:+.2f} rad/s")
        import mujoco.viewer
        env._viewer = mujoco.viewer.launch_passive(env.model, env.data, key_callback=on_key)
        env._viewer.cam.type = 1; env._viewer.cam.trackbodyid = env.chassis_id; env._viewer.cam.distance = 1.5
        print("Teleop: ↑/↓ speed, ←/→ turn, space stop. Close the window to quit.")
        rows, fell = run_episode(env, ctrl, args, seed=0, render=True, teleop=tele)
        env.close()
        print("Fell over." if fell else "Done.")
        return

    # -------- metrics over several seeds (first one optionally rendered)
    all_m = []
    for ep in range(args.episodes):
        render = args.render and ep == 0
        env = BalanceBotEnv(cfg, render_mode="human" if render else None)
        ctrl = make_controller(args.model, env)
        rows, fell = run_episode(env, ctrl, args, seed=1000 + ep, render=render)
        env.close()
        all_m.append(metrics(rows, fell))
        if ep == 0:
            with open(out / "episode0.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader(); w.writerows(rows)
            plot(rows, f"{name} | scenario: {args.scenario} | seed 1000", out / "episode0.png")

    keys = list(all_m[0].keys())
    summary = {k: float(np.mean([m[k] for m in all_m])) for k in keys}
    print(f"\n{name} | scenario={args.scenario} | {args.episodes} episodes"
          f"{' | nominal' if args.nominal else ''}")
    print(f"  survival rate        {summary['survived']:.0%}")
    print(f"  mean |pitch|         {summary['mean_abs_pitch_deg']:.2f} deg   (max {summary['max_abs_pitch_deg']:.1f})")
    print(f"  vx tracking RMSE     {summary['vx_rmse']:.3f} m/s")
    print(f"  wz tracking RMSE     {summary['wz_rmse']:.3f} rad/s")
    print(f"  drift from start     {summary['drift_m']:.2f} m")
    print(f"  mean |torque|        {summary['mean_abs_torque']:.3f} N·m")
    (out / "summary.yaml").write_text(yaml.safe_dump({"model": args.model, "scenario": args.scenario,
                                                      "episodes": args.episodes, **summary}, sort_keys=False))
    print(f"\nSaved {out / 'episode0.png'}, episode0.csv, summary.yaml")


if __name__ == "__main__":
    main()
