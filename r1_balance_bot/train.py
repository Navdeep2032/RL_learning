"""
Train a PPO policy for the balance bot.

    python train.py --config configs/stand.yaml                 # stage 1: stand still
    python train.py --config configs/move.yaml \
                    --init-from runs/stand_<time>/final_model.zip   # stage 2: drive + turn

Each run writes to runs/<name>_<time>/:
    config.yaml       the exact merged config used (for reproducibility)
    checkpoints/      model_<steps>_steps.zip every `checkpoint_every` steps
    tb/               TensorBoard logs  ->  tensorboard --logdir runs
    final_model.zip   the last policy
"""
from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from balance_bot import BalanceBotEnv, DEFAULT_CONFIG, deep_update

HERE = Path(__file__).parent

DEFAULT_PPO = {
    "n_envs": 16,
    "total_timesteps": 3_000_000,
    "n_steps": 512,            # steps per env per update  -> 16 * 512 = 8192 samples per update
    "batch_size": 2048,
    "n_epochs": 5,
    "learning_rate": 3.0e-4,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "ent_coef": 0.0,
    "vf_coef": 0.5,
    "max_grad_norm": 0.5,
    "net_arch": [64, 64],      # actor (policy) hidden layers; [] = linear policy
    "vf_net_arch": None,       # critic hidden layers; None = same as net_arch
    "activation": "tanh",
    "log_std_init": -1.0,      # initial action noise std = e^-1 ≈ 0.37 (in normalised torque)
    "device": "cpu",           # small MLPs are faster on CPU than on GPU
    "torch_threads": 1,        # CPU threads for PyTorch. More is NOT faster for a 64x64 MLP, and
                               # the default (one per core) makes parallel runs fight over the CPU
    "checkpoint_every": 250_000,
    "start_method": "auto",    # env worker processes: auto = fork on Linux (low memory), forkserver elsewhere
    "seed": 0,
}


class RewardTermsLogger(BaseCallback):
    """Logs the mean value of every reward term (per step) to TensorBoard under terms/."""

    def __init__(self):
        super().__init__()
        self._buf: dict[str, list[float]] = {}

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            for k, v in info.get("episode_terms", {}).items():
                self._buf.setdefault(k, []).append(v)
        return True

    def _on_rollout_end(self) -> None:
        for k, vals in self._buf.items():
            self.logger.record(f"terms/{k}", float(np.mean(vals)))
        self._buf.clear()


def load_config(path: Path) -> dict:
    raw = yaml.safe_load(path.read_text()) or {}
    return {
        "name": raw.get("name", path.stem),
        "init_from": raw.get("init_from"),
        "env": deep_update(copy.deepcopy(DEFAULT_CONFIG), raw.get("env", {})),
        "ppo": {**DEFAULT_PPO, **raw.get("ppo", {})},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=HERE / "configs" / "stand.yaml")
    ap.add_argument("--init-from", type=Path, help="start from this model's weights (e.g. the stand model)")
    ap.add_argument("--timesteps", type=int, help="override ppo.total_timesteps")
    ap.add_argument("--n-envs", type=int, help="override ppo.n_envs")
    ap.add_argument("--seed", type=int, help="override ppo.seed")
    ap.add_argument("--name", help="run name (default: config name)")
    ap.add_argument("--threads", type=int, help="override ppo.torch_threads")
    args = ap.parse_args()

    cfg = load_config(args.config)
    p = cfg["ppo"]
    if args.timesteps: p["total_timesteps"] = args.timesteps
    if args.n_envs: p["n_envs"] = args.n_envs
    if args.seed is not None: p["seed"] = args.seed
    if args.init_from: cfg["init_from"] = str(args.init_from)
    if args.threads: p["torch_threads"] = args.threads

    import torch
    torch.set_num_threads(p["torch_threads"])

    run_dir = HERE / "runs" / f"{args.name or cfg['name']}_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    vec_cls = SubprocVecEnv if p["n_envs"] > 1 else DummyVecEnv
    # On Linux, "fork" workers share the parent's memory (~20 MB each instead of ~300 MB with
    # the default "forkserver", which re-imports PyTorch in every worker). macOS/Windows can't fork safely.
    sm = p["start_method"]
    if sm == "auto":
        sm = "fork" if sys.platform.startswith("linux") else None
    vec_kwargs = {"start_method": sm} if vec_cls is SubprocVecEnv and sm else None
    venv = make_vec_env(BalanceBotEnv, n_envs=p["n_envs"], seed=p["seed"],
                        env_kwargs={"config": cfg["env"]}, vec_env_cls=vec_cls, vec_env_kwargs=vec_kwargs)

    import torch.nn as nn  # noqa: E402
    act = {"tanh": nn.Tanh, "relu": nn.ReLU, "elu": nn.ELU}[p["activation"]]
    model = PPO(
        "MlpPolicy", venv,
        n_steps=p["n_steps"], batch_size=p["batch_size"], n_epochs=p["n_epochs"],
        learning_rate=p["learning_rate"], gamma=p["gamma"], gae_lambda=p["gae_lambda"],
        clip_range=p["clip_range"], ent_coef=p["ent_coef"], vf_coef=p["vf_coef"],
        max_grad_norm=p["max_grad_norm"], seed=p["seed"], device=p["device"],
        policy_kwargs={"net_arch": {"pi": p["net_arch"],
                                    "vf": p["net_arch"] if p["vf_net_arch"] is None else p["vf_net_arch"]},
                       "activation_fn": act, "log_std_init": p["log_std_init"]},
        tensorboard_log=str(run_dir / "tb"), verbose=1,
    )
    if cfg["init_from"]:
        print(f"Initialising weights from {cfg['init_from']}")
        model.set_parameters(cfg["init_from"], exact_match=True, device=p["device"])

    callbacks = CallbackList([
        CheckpointCallback(save_freq=max(1, p["checkpoint_every"] // p["n_envs"]),
                           save_path=str(run_dir / "checkpoints"), name_prefix="model"),
        RewardTermsLogger(),
    ])
    print(f"\nRun dir: {run_dir}\nWatch training:  tensorboard --logdir {HERE / 'runs'}\n")
    t0 = time.time()
    try:
        model.learn(total_timesteps=p["total_timesteps"], callback=callbacks, progress_bar=True)
    except KeyboardInterrupt:
        print("\nInterrupted: saving what we have.")
    model.save(run_dir / "final_model.zip")
    venv.close()
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min. Saved {run_dir / 'final_model.zip'}")
    print(f"Evaluate:  python evaluate.py --model {run_dir / 'final_model.zip'} --render")


if __name__ == "__main__":
    main()
