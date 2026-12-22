"""
BalanceBotEnv: a two-wheeled self-balancing robot in MuJoCo, as a Gymnasium env.

    observation  ->  [policy]  ->  action = normalised wheel torques (left, right) in [-1, 1]

Read r1_balance_bot/README.md first; it explains every number in here.

Everything tunable lives in the config dict (defaults below, overridden by the
YAML files in configs/). The env never needs code changes for normal experiments.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

ASSET_PATH = Path(__file__).parent / "assets" / "balance_bot.xml"

# ---------------------------------------------------------------------------
# Default configuration. YAML files only need to list what they change.
# ---------------------------------------------------------------------------
DEFAULT_CONFIG: dict = {
    "episode_seconds": 10.0,
    "control_hz": 100,                 # policy rate; physics runs at 500 Hz

    # Motor model: torque-speed line, like a real DC motor.
    #   available torque = max_torque * (1 - |w| / no_load_speed)  when driving
    #   full max_torque is always available for braking.
    "motor": {"max_torque": 0.3, "no_load_speed": 50.0},   # N·m, rad/s

    "obs": {
        "wheel_encoders": True,        # include wheel speeds (needed to track / hold velocity)
        "last_action": True,           # include previous action
        "speed_integral": False,       # add ∫(vx_cmd - vx) dt as an input: lets a memoryless policy act like the I in PID
        "integral_limit": 0.6,         # anti-windup clamp, same as the PID (m/s · s)
        "noise": {                     # Gaussian noise std, applied to the RAW signals
            "gravity": 0.01,           # unit vector components
            "gyro": 0.02,              # rad/s
            "wheel_vel": 0.1,          # rad/s
        },
        "scale": {"gyro": 0.25, "wheel_vel": 0.05, "wz_cmd": 0.5},
    },

    "commands": {                      # (vx [m/s], wz [rad/s]) given to the policy
        "vx_range": [0.0, 0.0],
        "wz_range": [0.0, 0.0],
        "zero_prob": 1.0,              # chance that a sampled command is exactly (0, 0)
        "resample_seconds": [3.0, 5.0],
    },

    "init": {"pitch": 0.15, "pitch_rate": 0.3},   # uniform ± ranges at reset

    "push": {                          # random shoves on the chassis
        "enabled": True,
        "interval_seconds": [2.0, 4.0],
        "force": 4.0,                  # N, max magnitude (sampled uniformly up to this)
        "duration": 0.1,               # s
    },

    "randomize": {                     # domain randomisation per episode
        "enabled": True,
        "mass_scale": [0.85, 1.15],    # chassis mass multiplier
        "com_shift": 0.01,             # ± m, chassis COM shift along x (a real bot is never perfect)
        "friction": [0.6, 1.2],        # wheel friction
        "motor_strength": [0.9, 1.1],  # max_torque multiplier
    },

    "termination": {"max_pitch": 0.6},  # rad (~34°): beyond this it's a fall

    "reward": {                        # per-step weights (see README "Reward")
        "alive": 0.5,
        "upright": 0.5,                # exp(-(pitch / upright_sigma)^2)
        "upright_sigma": 0.2,
        "track_vx": 1.0,               # exp(-((vx - vx_cmd) / vx_sigma)^2)
        "vx_sigma": 0.4,                # was 0.15: too narrow -> no learning signal, robot drove away
        "track_wz": 0.5,               # exp(-((wz - wz_cmd) / wz_sigma)^2)
        "wz_sigma": 0.3,
        "vx_error": 1.0,               # - (vx - vx_cmd)^2 : always pushes back, however far off
        "pitch_rate": 0.02,            # - pitch_rate^2
        "torque": 0.02,                # - sum(action^2)
        "action_rate": 0.1,            # - sum((action - prev_action)^2)
        "fall": 20.0,                  # - once, when the robot falls
        "speed_integral": 0.0,         # - speed_err_int^2 : "hold your position" (needs obs.speed_integral)
    },
}


def deep_update(base: dict, new: dict) -> dict:
    """Recursively merge `new` into `base` (in place) and return it."""
    for k, v in (new or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = v
    return base


class BalanceBotEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(self, config: dict | None = None, render_mode: str | None = None):
        super().__init__()
        self.cfg = deep_update(copy.deepcopy(DEFAULT_CONFIG), config or {})
        self.render_mode = render_mode

        self.model = mujoco.MjModel.from_xml_path(str(ASSET_PATH))
        self.data = mujoco.MjData(self.model)
        m = self.model

        # Timing
        self.sim_dt = m.opt.timestep
        self.decimation = max(1, round(1.0 / (self.cfg["control_hz"] * self.sim_dt)))
        self.dt = self.sim_dt * self.decimation
        self.max_steps = int(round(self.cfg["episode_seconds"] / self.dt))

        # Handles
        self.chassis_id = m.body("chassis").id
        self.wheel_geoms = [m.geom("wheel_left_geom").id, m.geom("wheel_right_geom").id]
        self.wheel_radius = float(m.geom_size[self.wheel_geoms[0], 0])
        self.wheel_dofs = [m.joint("wheel_left").dofadr[0], m.joint("wheel_right").dofadr[0]]
        self.chassis_geom = m.geom("chassis_geom").id

        # Nominal values for domain randomisation
        self._nominal_mass = float(m.body_mass[self.chassis_id])
        self._nominal_ipos = m.body_ipos[self.chassis_id].copy()
        self._nominal_friction = m.geom_friction[self.wheel_geoms, 0].copy()

        # Spaces
        self.obs_names = self._build_obs_names()
        self.observation_space = spaces.Box(-np.inf, np.inf, (len(self.obs_names),), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)

        # Runtime state
        self.command = np.zeros(2)
        self._command_override: np.ndarray | None = None
        self.prev_action = np.zeros(2)
        self.speed_integral = 0.0
        self.step_count = 0
        self._viewer = None
        self._renderer = None

    # ------------------------------------------------------------------ API
    def set_command(self, vx: float | None, wz: float | None = None):
        """Fix the command (for evaluation / teleop). set_command(None) resumes random sampling."""
        if vx is None:
            self._command_override = None
        else:
            self._command_override = np.array([vx, wz or 0.0], dtype=float)
            self.command = self._command_override.copy()

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        m, d, c, rng = self.model, self.data, self.cfg, self.np_random
        mujoco.mj_resetData(m, d)

        # Domain randomisation
        r = c["randomize"]
        if r["enabled"]:
            m.body_mass[self.chassis_id] = self._nominal_mass * rng.uniform(*r["mass_scale"])
            m.body_ipos[self.chassis_id] = self._nominal_ipos + [rng.uniform(-r["com_shift"], r["com_shift"]), 0, 0]
            m.geom_friction[self.wheel_geoms, 0] = self._nominal_friction * rng.uniform(*r["friction"])
            self.motor_scale = rng.uniform(*r["motor_strength"])
        else:
            m.body_mass[self.chassis_id] = self._nominal_mass
            m.body_ipos[self.chassis_id] = self._nominal_ipos
            m.geom_friction[self.wheel_geoms, 0] = self._nominal_friction
            self.motor_scale = 1.0

        # Initial pose: random yaw (the policy should not care), random small pitch
        yaw = rng.uniform(-math.pi, math.pi)
        pitch = rng.uniform(-c["init"]["pitch"], c["init"]["pitch"])
        q_yaw = np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
        q_pitch = np.array([math.cos(pitch / 2), 0, math.sin(pitch / 2), 0])
        quat = np.zeros(4)
        mujoco.mju_mulQuat(quat, q_yaw, q_pitch)
        d.qpos[0:3] = [0.0, 0.0, self.wheel_radius]
        d.qpos[3:7] = quat
        d.qvel[4] = rng.uniform(-c["init"]["pitch_rate"], c["init"]["pitch_rate"])  # body-frame pitch rate
        mujoco.mj_forward(m, d)

        # Commands and pushes
        self.step_count = 0
        self.prev_action = np.zeros(2)
        self.speed_integral = 0.0
        self._next_resample = 0
        self._sample_command()
        self._push_force = np.zeros(3)
        self._push_steps_left = 0
        self._next_push = self._sample_push_time()
        self._episode_terms: dict[str, float] = {}

        return self._get_obs(), {}

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        d = self.data

        for _ in range(self.decimation):
            self._apply_push()
            d.ctrl[:] = self._motor_torque(a)
            mujoco.mj_step(self.model, d)

        self.step_count += 1
        s = self.state()
        reward, terms = self._reward(s, a)
        terminated = abs(s["pitch"]) > self.cfg["termination"]["max_pitch"]
        if terminated:
            terms["fall"] = -self.cfg["reward"]["fall"]
            reward += terms["fall"]
        truncated = self.step_count >= self.max_steps

        for k, v in terms.items():
            self._episode_terms[k] = self._episode_terms.get(k, 0.0) + v
        self.prev_action = a
        if self.cfg["obs"]["speed_integral"]:
            self._update_speed_integral()
        if self.step_count >= self._next_resample:
            self._sample_command()

        info = {"terms": terms, **{k: s[k] for k in ("pitch", "vx", "wz")}}
        if terminated or truncated:
            info["episode_terms"] = {k: v / self.step_count for k, v in self._episode_terms.items()}
        if self.render_mode == "human":
            self.render()
        return self._get_obs(), float(reward), bool(terminated), bool(truncated), info

    # -------------------------------------------------------- robot state
    def state(self) -> dict:
        """Ground-truth robot state (used for rewards, logging and plots, NOT given to the policy)."""
        d = self.data
        R = d.xmat[self.chassis_id].reshape(3, 3)          # body -> world rotation
        g_body = -R[2, :]                                   # gravity direction seen by the IMU
        pitch = math.atan2(g_body[0], -g_body[2])
        roll = math.atan2(-g_body[1], -g_body[2])
        yaw = math.atan2(R[1, 0], R[0, 0])
        v_world = d.qvel[0:3]                               # free joint: linear vel in world frame
        w_world = R @ d.qvel[3:6]                           # free joint: angular vel in body frame
        vx = v_world[0] * math.cos(yaw) + v_world[1] * math.sin(yaw)   # forward speed
        return {
            "pitch": pitch, "roll": roll, "yaw": yaw,
            "pitch_rate": float(d.qvel[4]), "vx": float(vx), "wz": float(w_world[2]),
            "x": float(d.qpos[0]), "y": float(d.qpos[1]),
            "g_body": g_body.copy(),
            "gyro": d.sensor("imu_gyro").data.copy(),
            "accel": d.sensor("imu_accel").data.copy(),
            "wheel_vel": np.array([d.sensor("enc_left").data[0], d.sensor("enc_right").data[0]]),
            "torque": d.ctrl.copy(),
        }

    # -------------------------------------------------------- observation
    def _build_obs_names(self) -> list[str]:
        names = ["grav_x", "grav_y", "grav_z", "gyro_x", "gyro_y", "gyro_z"]
        if self.cfg["obs"]["wheel_encoders"]:
            names += ["wheel_vel_l", "wheel_vel_r"]
        names += ["cmd_vx", "cmd_wz"]
        if self.cfg["obs"]["last_action"]:
            names += ["last_action_l", "last_action_r"]
        if self.cfg["obs"]["speed_integral"]:
            names += ["speed_err_int"]
        return names

    def _update_speed_integral(self):
        """Integrate the speed error from the robot's OWN sensors, exactly like the PID does.
        Speed estimate: wheel radius × (mean encoder speed + pitch rate); the encoders measure
        the wheel relative to the tilting chassis, so the pitch rate is added back."""
        d = self.data
        wheel = 0.5 * (d.sensor("enc_left").data[0] + d.sensor("enc_right").data[0])
        vx_est = self.wheel_radius * (wheel + d.sensor("imu_gyro").data[1])
        lim = self.cfg["obs"]["integral_limit"]
        self.speed_integral = float(np.clip(self.speed_integral + (self.command[0] - vx_est) * self.dt, -lim, lim))

    def _get_obs(self) -> np.ndarray:
        o, d, rng = self.cfg["obs"], self.data, self.np_random
        n, sc = o["noise"], o["scale"]
        R = d.xmat[self.chassis_id].reshape(3, 3)
        grav = -R[2, :] + rng.normal(0, n["gravity"], 3)
        gyro = d.sensor("imu_gyro").data + rng.normal(0, n["gyro"], 3)
        parts = [grav, gyro * sc["gyro"]]
        if o["wheel_encoders"]:
            wv = np.array([d.sensor("enc_left").data[0], d.sensor("enc_right").data[0]])
            parts.append((wv + rng.normal(0, n["wheel_vel"], 2)) * sc["wheel_vel"])
        parts.append([self.command[0], self.command[1] * sc["wz_cmd"]])
        if o["last_action"]:
            parts.append(self.prev_action)
        if o["speed_integral"]:
            parts.append([self.speed_integral])
        return np.concatenate(parts).astype(np.float32)

    # ------------------------------------------------------------- reward
    def _reward(self, s: dict, a: np.ndarray) -> tuple[float, dict]:
        w = self.cfg["reward"]
        terms = {
            "alive": w["alive"],
            "upright": w["upright"] * math.exp(-(s["pitch"] / w["upright_sigma"]) ** 2),
            "track_vx": w["track_vx"] * math.exp(-((s["vx"] - self.command[0]) / w["vx_sigma"]) ** 2),
            "track_wz": w["track_wz"] * math.exp(-((s["wz"] - self.command[1]) / w["wz_sigma"]) ** 2),
            "vx_error": -w["vx_error"] * (s["vx"] - self.command[0]) ** 2,
            "pitch_rate": -w["pitch_rate"] * s["pitch_rate"] ** 2,
            "torque": -w["torque"] * float(np.sum(a ** 2)),
            "action_rate": -w["action_rate"] * float(np.sum((a - self.prev_action) ** 2)),
        }
        if w["speed_integral"]:
            terms["speed_integral"] = -w["speed_integral"] * self.speed_integral ** 2
        return float(sum(terms.values())), terms

    # -------------------------------------------------------------- motor
    def _motor_torque(self, a: np.ndarray) -> np.ndarray:
        mc = self.cfg["motor"]
        tau_max = mc["max_torque"] * self.motor_scale
        tau = a * tau_max
        w = self.data.qvel[self.wheel_dofs]
        driving = np.sign(tau) == np.sign(w)                      # torque in direction of motion
        limit = np.where(driving, tau_max * np.clip(1 - np.abs(w) / mc["no_load_speed"], 0, 1), tau_max)
        return np.clip(tau, -limit, limit)

    # ----------------------------------------------- commands and pushes
    def _sample_command(self):
        c, rng = self.cfg["commands"], self.np_random
        if self._command_override is not None:
            self.command = self._command_override.copy()
        elif rng.random() < c["zero_prob"]:
            self.command = np.zeros(2)
        else:
            self.command = np.array([rng.uniform(*c["vx_range"]), rng.uniform(*c["wz_range"])])
        self._next_resample = self.step_count + int(rng.uniform(*c["resample_seconds"]) / self.dt)

    def _sample_push_time(self) -> int:
        p = self.cfg["push"]
        return self.step_count + int(self.np_random.uniform(*p["interval_seconds"]) / self.dt)

    def push(self, fx: float, fy: float, duration: float | None = None):
        """Shove the chassis with a horizontal force (N, world frame), e.g. from a keyboard key.
        Works whether or not random pushes are enabled."""
        self._push_force = np.array([fx, fy, 0.0])
        self._push_steps_left = max(1, int((duration or self.cfg["push"]["duration"]) / self.sim_dt))

    @property
    def push_active(self) -> bool:
        return self._push_steps_left > 0

    def _apply_push(self):
        p, d = self.cfg["push"], self.data
        if p["enabled"] and self._push_steps_left == 0 and self.step_count >= self._next_push:
            ang = self.np_random.uniform(-math.pi, math.pi)
            mag = self.np_random.uniform(0, p["force"])
            self._push_force = np.array([mag * math.cos(ang), mag * math.sin(ang), 0.0])
            self._push_steps_left = max(1, int(p["duration"] / self.sim_dt))
            self._next_push = self._sample_push_time()
        if self._push_steps_left > 0:
            d.xfrc_applied[self.chassis_id, 0:3] = self._push_force
            self._push_steps_left -= 1
        else:
            d.xfrc_applied[self.chassis_id, 0:3] = 0.0

    # ------------------------------------------------------------- render
    def render(self):
        if self.render_mode == "human":
            if self._viewer is None:
                import mujoco.viewer
                self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
                self._viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                self._viewer.cam.trackbodyid = self.chassis_id
                self._viewer.cam.distance = 1.2
                self._viewer.cam.elevation = -15
            self._viewer.sync()
            return None
        if self.render_mode == "rgb_array":
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.model, 480, 640)
            self._renderer.update_scene(self.data)
            return self._renderer.render()
        return None

    def viewer_running(self) -> bool:
        return self._viewer is None or self._viewer.is_running()

    def close(self):
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
