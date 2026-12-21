"""
Classical cascaded PID controller for the balance bot.

It reads ONLY the observation vector the RL policy gets (IMU + encoders + command),
so the comparison with the learned policy is fair. See docs/THEORY.md for the derivation.

    outer loop (PI, velocity):   pitch_ref = Kp_v * (vx_cmd - vx) + Ki_v * ∫(vx_cmd - vx) dt
    inner loop (PD, balance):    u         = Kp * (pitch - pitch_ref) + Kd * pitch_rate
    yaw loop   (P + feedforward): diff     = Kp_w * (wz_cmd - wz) + Kff_w * wz_cmd
    wheels:                      left = u - diff,   right = u + diff

All outputs are in normalised action units ([-1, 1] = ± max motor torque).
"""
from __future__ import annotations

import math

import numpy as np

DEFAULT_GAINS = {
    "Kp": 6.0,       # balance: action per rad of pitch error
    "Kd": 0.5,       # balance: action per rad/s of pitch rate
    "Kp_v": 0.25,    # velocity: rad of lean per m/s of speed error
    "Ki_v": 0.15,    # velocity: rad of lean per (m/s · s) of accumulated error
    "i_limit": 0.6,  # anti-windup clamp on the integral (m/s · s)
    "Kp_w": 0.15,    # yaw: differential action per rad/s of yaw-rate error
    "Kff_w": 0.10,   # yaw: feedforward differential action per rad/s of command
}


class PIDController:
    """SB3-style interface: action, _ = pid.predict(obs)."""

    def __init__(self, env, gains: dict | None = None):
        self.g = {**DEFAULT_GAINS, **(gains or {})}
        self.idx = {n: i for i, n in enumerate(env.obs_names)}
        if "wheel_vel_l" not in self.idx:
            raise ValueError("PID needs wheel encoders in the observation (obs.wheel_encoders: true)")
        sc = env.cfg["obs"]["scale"]
        self.s_gyro, self.s_wv, self.s_wz = sc["gyro"], sc["wheel_vel"], sc["wz_cmd"]
        self.r = env.wheel_radius
        self.dt = env.dt
        self.reset()

    def reset(self):
        self.integral = 0.0

    def predict(self, obs, deterministic: bool = True):
        o, i, g = np.asarray(obs, dtype=float), self.idx, self.g
        pitch = math.atan2(o[i["grav_x"]], -o[i["grav_z"]])
        pitch_rate = o[i["gyro_y"]] / self.s_gyro
        wz = o[i["gyro_z"]] / self.s_gyro
        wheel = 0.5 * (o[i["wheel_vel_l"]] + o[i["wheel_vel_r"]]) / self.s_wv
        vx = self.r * (wheel + pitch_rate)        # encoder speed is relative to the tilting chassis
        vx_cmd, wz_cmd = o[i["cmd_vx"]], o[i["cmd_wz"]] / self.s_wz

        e_v = vx_cmd - vx
        self.integral = float(np.clip(self.integral + e_v * self.dt, -g["i_limit"], g["i_limit"]))
        pitch_ref = g["Kp_v"] * e_v + g["Ki_v"] * self.integral

        u = g["Kp"] * (pitch - pitch_ref) + g["Kd"] * pitch_rate
        diff = g["Kp_w"] * (wz_cmd - wz) + g["Kff_w"] * wz_cmd
        action = np.clip([u - diff, u + diff], -1.0, 1.0).astype(np.float32)
        return action, None
