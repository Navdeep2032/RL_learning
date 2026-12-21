# Adding a new workspace

A **workspace** is one self-contained project folder: one robot or one algorithm, with its own README, code, configs and outputs.

## Naming
| Prefix | Track | Examples |
|---|---|---|
| `pN_` | RL fundamentals (algorithms, small environments) | `p1_qlearning`, `p2_dqn`, `p3_ppo` |
| `rN_` | Robotics with RL (a robot in a simulator) | `r1_balance_bot`, `r2_quadruped` |

Use lowercase with underscores, and number them in the order they should be done.

## Folder layout
Copy this layout (from `r1_balance_bot`). Small workspaces can drop what they don't need.
```
rN_name/
├── README.md            ← required (template below)
├── requirements.txt     ← only if it needs packages beyond the root requirements.txt
├── configs/             ← YAML files for experiments (no magic numbers buried in code)
├── <package>/           ← importable code (env, models, controllers)
│   ├── __init__.py
│   └── assets/          ← robot models (MJCF/URDF), meshes
├── docs/                ← longer explanations, theory, derivations
├── train.py             ← entry point: training
├── evaluate.py          ← entry point: metrics, plots, viewer
├── runs/                ← outputs (git-ignored)
└── eval_out/            ← outputs (git-ignored)
```

## README template
```markdown
# rN_name: one-line description

What it is, what you learn from it, and which stage of the plan it belongs to.

## Quick start
(the exact commands to run it, from `conda activate rl` onwards)

## How it works
(observation, action, reward, termination, for RL; or the algorithm, for pN_)

## Training / evaluating
(commands, flags, what to watch, what "good" looks like)

## Experiments to try

## Files

## Troubleshooting
```

## Checklist before sharing
- [ ] The README quick start works **from a fresh terminal** (`conda activate rl` → commands).
- [ ] New packages are added to the root `requirements.txt`, or to a workspace `requirements.txt` if they're heavy or clash (then also say which env to use; see SETUP.md §7).
- [ ] No absolute paths (`/home/<you>/...`): use `Path(__file__).parent`.
- [ ] Outputs go to `runs/` / `eval_out/` (git-ignored), not next to the code.
- [ ] Settings live in `configs/*.yaml`, and each run saves the exact config it used.
- [ ] The workspace is added to the table in the root `README.md`.
- [ ] If it's quick, add a smoke test to `scripts/check_setup.py`.
