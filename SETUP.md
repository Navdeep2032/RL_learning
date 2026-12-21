# Setup guide

How to get this repo running on your machine: about 15 minutes on a decent internet connection. Works on **Linux** (tested on Ubuntu 22.04), **macOS** and **Windows** (native or WSL2).

1. [Install Miniconda](#1-install-miniconda)
2. [Get the repo](#2-get-the-repo)
3. [Create the environment](#3-create-the-rl-environment) (option A: one command; option B: step by step)
4. [Check it works](#4-check-it-works)
5. [Daily use](#5-daily-use)
6. [Adding or updating dependencies](#6-adding-or-updating-dependencies)
7. [Creating another environment](#7-creating-another-environment)
8. [Troubleshooting](#8-troubleshooting)

---

## 1. Install Miniconda
Conda manages separate Python environments, so this project's packages don't clash with anything else on your machine. Skip this if `conda --version` already works.

**Linux / WSL2**
```bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh        # accept the licence, say "yes" to conda init
# close and reopen the terminal
conda --version
```
**macOS**: download the installer for your chip (Apple Silicon = arm64) from <https://docs.anaconda.com/miniconda/>, or run `brew install --cask miniconda`. Then reopen the terminal.

**Windows**: download and run the installer from <https://docs.anaconda.com/miniconda/>, then use the **Anaconda Prompt** from the Start menu for all the commands below.

## 2. Get the repo
```bash
git clone <repo-url> RL_learning
cd RL_learning
```
(If you got a zip file instead, unzip it and `cd` into the folder.)

## 3. Create the `rl` environment
Everything in this repo runs in one conda environment called **`rl`**, with Python 3.12.

### Option A: one command (recommended)
```bash
conda env create -f environment.yml
conda activate rl
```
This installs Python, PyTorch and everything in `requirements.txt`.
- On **Linux** the PyTorch download is the CUDA build, about 3 GB. It also works without a GPU.
- On **macOS and Windows** it's the smaller CPU build.

Want something smaller on Linux? Use option B.

### Option B: step by step (choose your PyTorch)
```bash
conda create -n rl python=3.12 -y
conda activate rl
```
Install **one** PyTorch build:

| Your machine | Command | Download |
|---|---|---|
| No NVIDIA GPU, or you just want it small | `pip install torch --index-url https://download.pytorch.org/whl/cpu` | ~200 MB |
| NVIDIA GPU (Linux / Windows) | `pip install torch` | ~3 GB |
| NVIDIA GPU, specific CUDA version | Use the selector at <https://pytorch.org/get-started/locally/> | ~3 GB |
| macOS (Intel or Apple Silicon) | `pip install torch` | ~100 MB |

Then everything else:
```bash
pip install -r requirements.txt
```

> **Do I need a GPU?** No. Every workspace so far uses small networks that train *faster on the CPU*. A GPU only matters later, for big parallel simulators.

## 4. Check it works
```bash
conda activate rl
python scripts/check_setup.py
```
You should see `[OK  ]` on every line, ending with "All good". It tests every package, runs FrozenLake, balances the robot with PID for 3 seconds, and runs a few PPO training steps.

Then try something visible:
```bash
cd r1_balance_bot
python evaluate.py --model pid --scenario drive --render     # a robot balancing and driving
```

## 5. Daily use
```bash
conda activate rl          # every time you open a new terminal
cd RL_learning/<workspace>
# ... work ...
conda deactivate           # optional, when you're done
```
**VS Code:** `Ctrl+Shift+P` → "Python: Select Interpreter" → pick the one ending in `envs/rl`.

Getting other people's changes:
```bash
git pull
pip install -r requirements.txt     # only needed if requirements.txt changed (harmless otherwise)
```

## 6. Adding or updating dependencies
When your code needs a new package:
1. `pip install <package>` inside the `rl` env.
2. Add it to **`requirements.txt`** with a minimum version and a comment saying which workspace needs it, e.g. `scipy>=1.11   # LQR in r1_balance_bot`.
3. Commit `requirements.txt` with your code, and mention it in the commit message so others know to run `pip install -r requirements.txt`.

Other useful commands:
```bash
pip list                          # what's installed
pip install -U <package>          # upgrade one package
pip freeze > my-exact-versions.txt   # snapshot of exact versions (for bug reports)
conda env update -f environment.yml  # bring the env in line with environment.yml
```
Keep `requirements.txt` loose (minimum versions, `>=`), so it works on everyone's OS. Don't commit a `pip freeze` output as `requirements.txt`.

## 7. Creating another environment
Sometimes one workspace needs something that clashes with `rl` (a different PyTorch, JAX, Isaac Lab, ROS 2…). Give it its own environment rather than breaking `rl`.

**A fresh env for one workspace:**
```bash
conda create -n rl-<workspace> python=3.12 -y
conda activate rl-<workspace>
pip install torch                           # or the CPU build, see the table above
pip install -r requirements.txt             # shared deps
pip install -r <workspace>/requirements.txt # that workspace's extra deps (create this file)
```
Then say so at the top of that workspace's README ("This workspace uses the `rl-<workspace>` env").

**A copy of `rl` to experiment in** (try an upgrade without risk):
```bash
conda create -n rl-test --clone rl        # local copy, no download
conda activate rl-test
# ...try things...
conda env remove -n rl-test               # throw it away
```
> **Slow internet?** `--clone` copies an environment you already have, without downloading anything. If you already have *any* env with PyTorch (say `myenv`), run `conda create -n rl --clone myenv` and then `pip install -r requirements.txt` to fetch only the small packages.

**Listing and removing:**
```bash
conda env list
conda env remove -n <name>
```

## 8. Troubleshooting
| Problem | Fix |
|---|---|
| `conda: command not found` | Reopen the terminal after installing, or run `~/miniconda3/bin/conda init` and reopen |
| `ModuleNotFoundError` | You're probably not in the env: run `conda activate rl`. Then `pip install -r requirements.txt` |
| pip is extremely slow or hangs | Add `--progress-bar on -v` to see what it's doing. Retry later or on another network. For PyTorch, use the CPU build (it's much smaller). See the "Slow internet?" tip above |
| Viewer: `GLFW` / `failed to create window` on Linux | Under **Wayland**, try `export MUJOCO_GL=glfw` or log in with an X11 session. Over **SSH**, there's no display, so train without `--render` and look at the saved plots |
| Viewer on **macOS** | Use `mjpython` instead of `python`: `mjpython evaluate.py --model pid --render` |
| Viewer on **WSL2** | Needs WSLg (Windows 11). On Windows 10 you have no viewer, but training and plots work |
| Headless rendering to images | `export MUJOCO_GL=egl` (NVIDIA) or `osmesa` (CPU) |
| Windows: training crashes with `freeze_support` / spawn errors | Always run the scripts as `python train.py`, never by importing them. If it persists, use `--n-envs 1` |
| `torch.cuda.is_available()` is False with an NVIDIA GPU | Run `nvidia-smi`. If that fails, install the NVIDIA driver; if it works, reinstall torch with a matching CUDA build from pytorch.org. (The CPU is fine for this repo anyway) |
| `--watch` in p1_qlearning complains about pygame | `pip install pygame` (optional dependency) |
