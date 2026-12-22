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
    teleop   drive it yourself in the viewer (implies --render, see Teleop below):
             W/S = faster/slower (±0.1 m/s)   A/D = turn left/right (±0.25 rad/s)
             X or space = stop                P = push the robot (random direction)
             N/M = weaker/stronger push       R = reset the robot
             (arrow keys also drive). Random pushes are off unless --auto-push.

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

import mujoco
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


class Teleop:
    """Drive the robot from the keyboard while watching it in the MuJoCo viewer.

    The viewer already uses W, S, A, D, P, ... as shortcuts for display options
    (wireframe, shadows, ...). We undo those every frame, so the keys only drive.
    Keys arrive from the viewer's thread; the main loop reads them each control step.
    """
    KEYS = {87: "W", 83: "S", 65: "A", 68: "D", 88: "X", 32: "X", 80: "P", 78: "N", 77: "M", 82: "R",
            265: "W", 264: "S", 263: "A", 262: "D"}          # GLFW key codes; arrows = WSAD
    VX_STEP, WZ_STEP, VX_MAX, WZ_MAX = 0.1, 0.25, 1.0, 2.0
    ARROW_SECONDS = 0.6                                       # how long a push arrow stays visible

    def __init__(self, env, ctrl, args):
        self.env, self.ctrl = env, ctrl
        self.cmd = [0.0, 0.0]
        self.push_force = 6.0                                 # N; training used up to 4 N
        self.want_push = self.want_reset = False
        self.message, self.arrow, self.arrow_until = "", None, 0.0
        c = env.cfg["commands"]
        self.train_vx, self.train_wz = max(map(abs, c["vx_range"])), max(map(abs, c["wz_range"]))

    # called by the viewer thread on every key press
    def on_key(self, keycode: int):
        k = self.KEYS.get(keycode)
        if k == "W":   self.cmd[0] = round(min(self.cmd[0] + self.VX_STEP, self.VX_MAX), 2)
        elif k == "S": self.cmd[0] = round(max(self.cmd[0] - self.VX_STEP, -self.VX_MAX), 2)
        elif k == "A": self.cmd[1] = round(min(self.cmd[1] + self.WZ_STEP, self.WZ_MAX), 2)
        elif k == "D": self.cmd[1] = round(max(self.cmd[1] - self.WZ_STEP, -self.WZ_MAX), 2)
        elif k == "X": self.cmd = [0.0, 0.0]
        elif k == "N": self.push_force = max(1.0, self.push_force - 1.0)
        elif k == "M": self.push_force = min(20.0, self.push_force + 1.0)
        elif k == "P": self.want_push = True
        elif k == "R": self.want_reset = True
        if k in ("W", "S", "A", "D", "X"):
            print(f"command: vx={self.cmd[0]:+.2f} m/s  wz={self.cmd[1]:+.2f} rad/s")

    def _push(self, t):
        env = self.env
        ang = env.np_random.uniform(-np.pi, np.pi)            # direction the force points (world frame)
        f = self.push_force * np.array([np.cos(ang), np.sin(ang)])
        env.push(*f)
        rel = (ang - env.state()["yaw"] + np.pi) % (2 * np.pi) - np.pi   # relative to the robot's heading
        side = ["from behind", "from the right", "from the front", "from the left"][int(((rel + np.pi / 4) % (2 * np.pi)) // (np.pi / 2))]
        self.message = f"pushed {self.push_force:.0f} N {side}"
        print(self.message)
        self.arrow, self.arrow_until = f / self.push_force, t + self.ARROW_SECONDS

    def _hud(self, viewer, t, fell_at):
        tag = lambda v, lim: "  (beyond training range!)" if abs(v) > lim + 1e-9 else ""
        s = self.env.state()
        left = "\n".join(["command vx", "command wz", "actual vx", "pitch", "push force", "", "W/S  A/D", "X / space", "P   N/M", "R"])
        right = "\n".join([f"{self.cmd[0]:+.2f} m/s{tag(self.cmd[0], self.train_vx)}",
                            f"{self.cmd[1]:+.2f} rad/s{tag(self.cmd[1], self.train_wz)}",
                            f"{s['vx']:+.2f} m/s", f"{np.degrees(s['pitch']):+.1f} deg", f"{self.push_force:.0f} N", "",
                            "speed  turn", "stop", "push  weaker/stronger", "reset"])
        texts = [(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT, left, right)]
        status = "FELL OVER - resetting..." if fell_at is not None else (self.message if t < self.arrow_until + 1.0 else "")
        if status:
            texts.append((mujoco.mjtFont.mjFONT_BIG, mujoco.mjtGridPos.mjGRID_TOP, status, ""))
        viewer.set_texts(texts)

    def _draw_arrow(self, viewer, t):
        scn = viewer.user_scn
        scn.ngeom = 0
        if self.arrow is None or t > self.arrow_until:
            return
        p = self.env.data.xipos[self.env.chassis_id]          # chassis centre of mass
        d = np.array([*self.arrow, 0.0])
        g = scn.geoms[0]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.eye(3).ravel(),
                            np.array([1.0, 0.25, 0.1, 1.0], dtype=np.float32))
        length = 0.08 + 0.03 * self.push_force
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.015, p - d * (length + 0.06), p - d * 0.06)
        scn.ngeom = 1

    def run(self):
        import mujoco.viewer
        env, ctrl = self.env, self.ctrl
        viewer = env._viewer = mujoco.viewer.launch_passive(env.model, env.data, key_callback=self.on_key)
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid, viewer.cam.distance, viewer.cam.elevation = env.chassis_id, 1.6, -20
        vis_flags, rnd_flags = viewer.opt.flags.copy(), viewer.user_scn.flags.copy()
        print("Teleop: W/S speed, A/D turn, X/space stop, P push, N/M push strength, R reset. Close the window to quit.")

        env.reset(seed=0); ctrl.reset()
        step, fell_at = 0, None
        while viewer.is_running():
            tick, t = time.time(), step * env.dt
            if self.want_reset or (fell_at is not None and t - fell_at > 1.5):
                env.reset(); ctrl.reset()
                self.want_reset, fell_at, self.message, self.arrow = False, None, "", None
                step, t = 0, 0.0
            if self.want_push:
                self.want_push = False
                self._push(t)
            env.set_command(*self.cmd)
            obs = env._get_obs()                              # refresh obs so it contains the new command
            if fell_at is None:
                action, _ = ctrl.predict(obs, deterministic=True)
            else:
                action = np.zeros(2)                          # lying on the floor: motors off until reset
            with viewer.lock():
                viewer.opt.flags[:] = vis_flags               # undo display shortcuts (W = wireframe, ...)
                viewer.user_scn.flags[:] = rnd_flags
                self._draw_arrow(viewer, t)
            self._hud(viewer, t, fell_at)                     # NOT inside lock(): set_texts takes the lock itself
            _, _, term, _, _ = env.step(action)               # also syncs the viewer
            if term and fell_at is None:
                fell_at = t
                print("Fell over. Resetting in 1.5 s (or press R).")
            step += 1
            time.sleep(max(0.0, env.dt - (time.time() - tick)))
        env.close()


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
    ap.add_argument("--auto-push", action="store_true", help="teleop: keep the random pushes too")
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

    # -------- teleop: drive it yourself until the window is closed
    if args.scenario == "teleop":
        if not args.auto_push:
            cfg["push"]["enabled"] = False        # P is your push; --auto-push keeps the random ones
        cfg["episode_seconds"] = args.seconds or 1e6
        env = BalanceBotEnv(cfg, render_mode="human")
        Teleop(env, make_controller(args.model, env), args).run()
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
