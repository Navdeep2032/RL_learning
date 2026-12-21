"""
Check that your environment can run every workspace in this repo.

    conda activate rl
    python scripts/check_setup.py

Every line should say OK. Anything else comes with a hint; see SETUP.md → Troubleshooting.
"""
import importlib
import os
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ok_all = True


def report(name, ok, detail="", hint=""):
    global ok_all
    ok_all &= ok
    print(f"  [{'OK  ' if ok else 'FAIL'}] {name:<22} {detail}")
    if not ok and hint:
        print(f"         -> {hint}")


print(f"Python {sys.version.split()[0]} on {platform.system()} ({platform.machine()})")
report("python >= 3.10", sys.version_info >= (3, 10), hint="create the env with python=3.12")
if os.environ.get("CONDA_DEFAULT_ENV") not in (None, "rl"):
    print(f"  [note] active conda env is '{os.environ.get('CONDA_DEFAULT_ENV')}', not 'rl'")

print("\nPackages")
for mod, pip_name in [("numpy", "numpy"), ("matplotlib", "matplotlib"), ("yaml", "pyyaml"),
                      ("pandas", "pandas"), ("tqdm", "tqdm"), ("rich", "rich"),
                      ("gymnasium", "gymnasium"), ("mujoco", "mujoco"), ("torch", "torch"),
                      ("stable_baselines3", "stable-baselines3"), ("tensorboard", "tensorboard")]:
    try:
        m = importlib.import_module(mod)
        report(mod, True, getattr(m, "__version__", ""))
    except Exception as e:  # noqa: BLE001
        report(mod, False, type(e).__name__, f"pip install {pip_name}")

print("\nHardware")
try:
    import torch
    cuda = torch.cuda.is_available()
    detail = torch.cuda.get_device_name(0) if cuda else "CPU only (fine for every workspace so far)"
    report("torch device", True, detail)
except Exception:  # noqa: BLE001
    pass

print("\nSmoke tests")
try:
    import gymnasium as gym
    env = gym.make("FrozenLake-v1", is_slippery=False)
    env.reset(seed=0); env.step(0)
    report("gymnasium FrozenLake", True)
except Exception as e:  # noqa: BLE001
    report("gymnasium FrozenLake", False, repr(e), "pip install 'gymnasium>=1.0'")

try:
    sys.path.insert(0, str(ROOT / "r1_balance_bot"))
    from balance_bot import BalanceBotEnv, PIDController
    env = BalanceBotEnv()
    pid = PIDController(env)
    obs, _ = env.reset(seed=0)
    fell = False
    for _ in range(300):                       # 3 s of PID balancing
        obs, _, fell, _, _ = env.step(pid.predict(obs)[0])
        if fell:
            break
    report("balance bot + PID", not fell, "balanced 3 s" if not fell else "fell over",
           "MuJoCo physics looks wrong; check the mujoco version")
except Exception as e:  # noqa: BLE001
    report("balance bot + PID", False, repr(e), "pip install mujoco gymnasium")

try:
    from stable_baselines3 import PPO
    model = PPO("MlpPolicy", BalanceBotEnv(), n_steps=64, batch_size=64, device="cpu", verbose=0)
    model.learn(128)
    report("stable-baselines3 PPO", True, "a few training steps ran")
except Exception as e:  # noqa: BLE001
    report("stable-baselines3 PPO", False, repr(e), "pip install stable-baselines3")

display = os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY") or platform.system() != "Linux"
report("display (for viewer)", bool(display), "available" if display else "none: training works, viewer won't",
       "only needed for --render; see SETUP.md → Troubleshooting")

print("\nAll good: you're ready." if ok_all else "\nSome checks failed: see the hints above and SETUP.md.")
sys.exit(0 if ok_all else 1)
