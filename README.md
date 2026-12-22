# RL_learning

Learning reinforcement learning (RL) from zero, from a table-based agent crossing a frozen lake to a robot that teaches itself to balance, one self-contained workspace at a time.

**Who it's for:** anyone with basic Python who wants to learn RL, especially for robotics. No prior RL, neural-network or control-theory knowledge is needed: each workspace explains what it uses, and unfamiliar words are in the [glossary](docs/GLOSSARY.md).

## Start here
1. **Set up your computer** with the [setup guide](SETUP.md) (about 15 minutes). Finish with `python scripts/check_setup.py`: every line should say OK.
2. **Get the core idea of RL (about 1.5 h):** watch David Silver's RL Lecture 1 on YouTube. [RESOURCES.md](RESOURCES.md) lists the best courses and books.
3. **Build your first agent: [`p1_qlearning`](p1_qlearning/)** (one weekend). You write the 10 lines at the heart of Q-learning yourself, and tests tell you when they're right.
4. **Train a robot: [`r1_balance_bot`](r1_balance_bot/)** (about a week). A two-wheeled robot learns to balance, then to drive. You design its rewards, compare it with a classical PID controller, and see what RL gets right and wrong.
5. **Keep going:** the fast track in [RESOURCES.md](RESOURCES.md) (project by project) or [LEARNING_PLAN.md](LEARNING_PLAN.md) (topic by topic, about 15 weeks).

## Workspaces

| Workspace | Track | What you build | What you learn | Status |
|---|---|---|---|---|
| [`p1_qlearning`](p1_qlearning/) | RL fundamentals | Tabular Q-learning on FrozenLake, CliffWalking, Taxi. You write the core 10 lines | States, actions, rewards, value functions, TD learning, exploration, on- vs off-policy | Ready |
| [`r1_balance_bot`](r1_balance_bot/) | Robotics + RL | A two-wheeled self-balancing robot in MuJoCo, trained with PPO: stand still → drive and turn (drive it yourself with the keyboard) → a 28-number linear policy that turns out to be PID-like | Setting up a robot RL problem (observations, rewards, randomisation), training, evaluating, comparing with classical control | Stages 1–3 ready |

`pN_` = RL fundamentals, `rN_` = robotics with RL. To add your own, see [docs/NEW_WORKSPACE.md](docs/NEW_WORKSPACE.md).

## Quick start (if you've done setup)
```bash
conda activate rl
python scripts/check_setup.py           # everything should say OK

# RL fundamentals: fill in the TODOs in p1_qlearning/qlearning.py, then
cd p1_qlearning && python check.py

# Robotics: watch the classical PID baseline, then train an RL policy (~6 min)
cd r1_balance_bot
python evaluate.py --model pid --scenario drive --render
python train.py --config configs/stand.yaml
```

## Repo layout
```
RL_learning/
├── README.md              ← you are here
├── SETUP.md               ← install, environments, dependencies, troubleshooting
├── environment.yml        ← conda env definition (name: rl)
├── requirements.txt       ← shared Python dependencies
├── RESOURCES.md           ← courses, books and the fast-track project order
├── LEARNING_PLAN.md       ← the longer, topic-by-topic study plan
├── docs/
│   ├── GLOSSARY.md        ← every RL / robotics term used here, in plain words
│   └── NEW_WORKSPACE.md   ← how to add a workspace (naming, layout, README template, checklist)
├── scripts/
│   └── check_setup.py     ← verifies your environment
├── p1_qlearning/          ← workspace: tabular Q-learning
├── r1_balance_bot/        ← workspace: self-balancing robot
└── personal/              ← your own notes and plan copies (git-ignored, never shared)
```

## Conventions
- **One environment (`rl`) for everything**, unless a workspace's README says otherwise.
- **Every workspace has a README** with a quick start that works from a fresh terminal.
- **Settings live in config files**, and each training run saves the exact config it used, next to its results.
- **Outputs** (`runs/`, `eval_out/`, models, plots) are git-ignored, so share trained models deliberately, not by accident.
- **Write the core yourself.** Where a workspace has TODOs, fill them in before looking anything up: that's the point.
- **Keep your notes in `personal/`** (git-ignored), or in a `notes.md` inside a workspace if you want to share them.
