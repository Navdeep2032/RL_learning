"""Two-wheeled self-balancing robot: MuJoCo model, Gymnasium env, and a classical PID baseline."""
from gymnasium.envs.registration import register

from .env import DEFAULT_CONFIG, BalanceBotEnv, deep_update
from .pid import PIDController

register(id="BalanceBot-v0", entry_point="balance_bot.env:BalanceBotEnv")

__all__ = ["BalanceBotEnv", "DEFAULT_CONFIG", "deep_update", "PIDController"]
