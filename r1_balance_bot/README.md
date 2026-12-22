# r1_balance_bot: RL for a two-wheeled self-balancing robot

The first robotics workspace. A two-wheeled robot (an inverted pendulum on wheels) learns, with PPO, to:

1. **Stage 1: stand still.** The command is `(vx, wz) = (0, 0)`. It has to keep balance through random pushes.
2. **Stage 2: drive and turn.** It follows a forward-speed command `vx` and a turn-rate command `wz`.
3. **Stage 3: shrink it.** Train a tiny model you can read like an equation, and check whether it ended up looking like a **PID controller**. Result: a **28-number linear policy** stands, drives and turns, with every PID term (P, D, I, speed feedback, turning) learned with the right sign. See §4.3–4.5 and [`docs/THEORY.md`](docs/THEORY.md).

A hand-tuned **PID controller** is included as the baseline to beat, and as the reference for stage 3.

---

## Contents
0. [Before you start: key ideas in plain words](#0-before-you-start-key-ideas-in-plain-words)
1. [Quick start](#1-quick-start)
2. [The robot](#2-the-robot)
3. [How the RL problem is set up](#3-how-the-rl-problem-is-set-up) (observation, action, motor, reward, termination, randomisation)
4. [Training](#4-training)
5. [Evaluating and watching](#5-evaluating-and-watching)
6. [The PID baseline](#6-the-pid-baseline)
7. [Experiments to try](#7-experiments-to-try)
8. [Files](#8-files)
9. [Troubleshooting](#9-troubleshooting)

---

## 0. Before you start: key ideas in plain words
**You need:**
- the `rl` environment ([SETUP.md](../SETUP.md));
- ideally [`p1_qlearning`](../p1_qlearning/) done first, so states, actions, rewards, episodes and exploration are familiar.

You **don't** need to know PPO, neural networks or control theory yet: this section gives you enough. Unfamiliar word? See the [glossary](../docs/GLOSSARY.md).

**What's different from p1?** In FrozenLake there were 16 states and 4 actions, so a table worked. Here the robot's state is *continuous* (a tilt of 0.0312 rad, a speed of 0.147 m/s…) and so are the actions (any torque between −0.3 and +0.3 N·m). A table can't hold that. Instead:
- **The policy is a neural network** (an MLP with two hidden layers of 64 neurons). It takes the 12 sensor numbers in and gives 2 torques out. Training adjusts its weights, just as Q-learning adjusted the table.
- **It explores by adding noise** to its outputs (the role ε played in p1). The noise shrinks as it gets better (`train/std` in TensorBoard).
- **PPO is the training algorithm.** You don't write it here (that's a later project), but in short, it repeats:
  1. Run the current policy on 16 copies of the robot for 512 steps each, giving about 8,000 steps of experience.
  2. A second network, the **critic**, learns to predict "how much reward usually follows from here", much like Q-values in p1.
  3. Compare what actually happened with what the critic expected. Actions that did *better* than expected become more likely, and worse ones less likely.
  4. Only take a **small, clipped step** each time, so one unlucky batch can't wreck the policy. That's the "proximal" in PPO.
- **The reward is designed by you,** and it's the most important part. The policy will do *exactly* what the reward pays for, not what you meant. §4.1 shows a real example: the first reward taught the robot to drive away instead of standing still.
- **Training in simulation:** MuJoCo computes the physics 500 times per second. Training for 3 million steps is about 8 hours of simulated robot time, and it takes about 6 minutes of real time.

**Suggested path:**
1. Watch it fall (`--model zero`), then balance with PID.
2. Train stage 1 and watch the TensorBoard curves.
3. Evaluate it and compare it with PID (`compare.py`).
4. Read §3 while it trains, to understand what the policy sees and is paid for.
5. Do a couple of the experiments in §7.
6. Train stage 2 and drive it with the arrow keys.
7. Read [`docs/THEORY.md`](docs/THEORY.md) when you want the physics and the "is it secretly a PID?" question.

---

## 1. Quick start
Set up the `rl` environment first: see [`../SETUP.md`](../SETUP.md). All commands are run from inside `r1_balance_bot/`.

```bash
conda activate rl
cd r1_balance_bot

# 0. Look at the problem: no control (it falls), then the PID baseline (it balances)
python evaluate.py --model zero --render --episodes 1
python evaluate.py --model pid  --scenario drive --render

# 1. Stage 1: learn to stand still (~6 min on a laptop CPU)
python train.py --config configs/stand.yaml
tensorboard --logdir runs          # in a second terminal, open http://localhost:6006

# 2. Check it
python evaluate.py --model runs/stand_<time>/final_model.zip --render

# 3. Stage 2: learn to drive and turn, starting from the stand-still policy
python train.py --config configs/move.yaml --init-from runs/stand_<time>/final_model.zip

# 4. Drive it yourself: W/S speed, A/D turn, P push, R reset
python evaluate.py --model runs/move_<time>/final_model.zip --scenario teleop
```
- **`<time>`** is the timestamp in the run folder's name. `train.py` prints the full path when it finishes, or use `ls runs/` (Tab-completion works too).
- **Trained models aren't in the repo** (`runs/` is git-ignored), so everyone trains their own. It only takes a few minutes.

---

## 2. The robot

```
        side view                         top view
                                       left wheel (+y)
          ┌───┐  ← orange marker = front      ║
          │   │                          ┌────╫────┐
          │ ● │  ← IMU                   │ chassis │ ──► +x (forward)
          │   │  COM 0.13 m above axle   └────╫────┘
          └─┬─┘                               ║
        ( ──●── )  ← two wheels, same axle   right wheel (−y)
       ─────────── floor
```

| Part | Value |
|---|---|
| Chassis | box, 1.0 kg, centre of mass **0.13 m above the axle** |
| Wheels | 2 × 0.1 kg, radius **0.05 m**, 0.18 m apart |
| Motors | one per wheel, **independent** (not mechanically linked), max **0.3 N·m**, no-load speed **50 rad/s** (≈ 2.5 m/s) |
| Sensors | **IMU** (gyroscope + orientation/gravity estimate, plus an accelerometer in the model), **wheel encoders** |
| Simulator | MuJoCo, physics at 500 Hz, **policy at 100 Hz** |

**Sign conventions** (used everywhere: env, PID, plots):
- `+x` forward, `+y` left, `+z` up, all in the chassis frame.
- **pitch > 0** means the top leans **forward**.
- **wheel speed > 0** means the wheel rolls the robot **forward**.
- **wz > 0** means turning **left** (counter-clockwise from above).

The model is in [`balance_bot/assets/balance_bot.xml`](balance_bot/assets/balance_bot.xml), and every number in it is commented. Without control it falls over in about 0.4 s. Try `python evaluate.py --model zero --render`.

---

## 3. How the RL problem is set up

Every 10 ms (100 Hz):
```
sensors ─► observation (12 numbers) ─► policy (MLP 64×64) ─► action (2 numbers) ─► motor model ─► wheel torques ─► MuJoCo (5 physics steps)
                                                                                                                 │
                                                                     reward + "did it fall?" ◄──────────────────┘
```

### 3.1 Observation: what the policy sees
| # | Name | Meaning | Source | Scaling |
|---|---|---|---|---|
| 0–2 | `grav_x, grav_y, grav_z` | Gravity direction in the robot frame. Upright gives `(0, 0, −1)`; **`grav_x ≈ sin(pitch)`** | IMU orientation estimate | unit vector |
| 3–5 | `gyro_x, gyro_y, gyro_z` | Angular velocity. **`gyro_y` = pitch rate**, `gyro_z` = yaw rate | IMU gyroscope | × 0.25 |
| 6–7 | `wheel_vel_l, wheel_vel_r` | Wheel speeds relative to the chassis | Wheel encoders | × 0.05 |
| 8–9 | `cmd_vx, cmd_wz` | The command: forward speed [m/s], turn rate [rad/s] | Command | wz × 0.5 |
| 10–11 | `last_action_l, last_action_r` | What the policy output last step | Policy | — |
| (12) | `speed_err_int` | **Optional** (`obs.speed_integral: true`): `∫(cmd_vx − vx) dt`, clamped to ±0.6, computed from the robot's own sensors exactly like the PID's integral. Gives a memoryless policy an "I term" (§4.4) | Encoders + gyro | — |

- **Noise** is added to the IMU and encoder signals (`obs.noise` in the config), because real sensors are noisy.
- **Scaling** keeps every input roughly in [−1, 1], which neural networks train better on.
- **The yaw angle is not observed**, so the policy works the same in any heading. Each episode starts with a random heading to make sure of it.

> **Why wheel encoders, not just the IMU?** An IMU tells you tilt and rotation rates, but **not your speed over the ground**. With only the IMU, the robot can balance but slowly rolls away, and it can't track `vx`. Real balancing robots always have wheel encoders. To see this for yourself, set `obs.wheel_encoders: false` in a config and train again (Experiment 3 below).

### 3.2 Action: what the policy outputs
Two numbers in **[−1, 1]**: the normalised torque for the left and right wheel. `+1` means full forward torque (0.3 N·m).
- Driving straight means both wheels get the same torque.
- Turning means the torques differ (right > left turns left).

### 3.3 Motor model
Like a real DC motor, the available torque drops as the wheel spins faster:
```
available torque = max_torque × (1 − |wheel speed| / no_load_speed)     when pushing in the direction of motion
                 = max_torque                                            when braking
```
This means the robot can't just "outrun" a fall at high speed.

### 3.4 Reward: what the policy is asked to do
Per step (100 per second). The weights are in `reward:` in the config.

| Term | Formula | Weight | Why |
|---|---|---|---|
| `alive` | +1 | 0.5 | Staying up is good |
| `upright` | `exp(−(pitch/0.2)²)` | 0.5 | Prefer standing straight |
| `track_vx` | `exp(−((vx − cmd_vx)/0.4)²)` | 1.0 | Match the commanded speed (0 at stage 1 means don't roll away) |
| `vx_error` | `−(vx − cmd_vx)²` | 1.0 | A pull back towards the command that works however far off it is (see §4.1 for why it's needed) |
| `track_wz` | `exp(−((wz − cmd_wz)/0.3)²)` | 0.5 | Match the commanded turn rate |
| `pitch_rate` | `−pitch_rate²` | 0.02 | Don't wobble |
| `torque` | `−Σ action²` | 0.02 | Don't waste energy |
| `action_rate` | `−Σ (action − last action)²` | 0.1 | Smooth commands (no motor buzzing) |
| `fall` | −1, once | 20 | Falling is very bad |
| `speed_integral` | `−speed_err_int²` | 0 (off) | **Optional** "hold your position". Needs `obs.speed_integral` (§4.4) |

The `exp(−(error/σ)²)` form gives a reward of 1 when the error is 0, falling smoothly towards 0. σ sets "how close counts as good". Each term's per-step average is logged to TensorBoard under `terms/`, so you can see *which* part of the reward the policy is improving.

### 3.5 Termination
An episode ends early if **|pitch| > 0.6 rad (≈ 34°)**, counted as a fall. Otherwise it runs 10 s (1000 steps).

### 3.6 Randomisation: so it works on robots that aren't exactly this one
At every reset:
- chassis mass × [0.85, 1.15];
- centre of mass shifted ±1 cm;
- wheel friction × [0.6, 1.2];
- motor strength × [0.9, 1.1];
- starting tilt ±0.15 rad and random heading.

During the episode, **random pushes** of up to 4 N for 0.1 s arrive every 2–4 s.

This is **domain randomisation**, the main tool for making a simulated policy transfer to a real robot (sim-to-real).

### 3.7 Commands
- **Stage 1** (`configs/stand.yaml`): always (0, 0).
- **Stage 2** (`configs/move.yaml`): a new random command every 3–5 s, with `vx ∈ [−0.6, 0.6]` m/s and `wz ∈ [−1.5, 1.5]` rad/s. 20% of commands are (0, 0), so the robot doesn't forget how to stand still.

---

## 4. Training
`train.py` uses **PPO from Stable-Baselines3**. You'll write your own PPO later in the RL track. Here the focus is the robot problem: observations, rewards and evaluation.

```bash
python train.py --config configs/stand.yaml                    # stage 1
python train.py --config configs/move.yaml --init-from runs/stand_<time>/final_model.zip   # stage 2
```
Useful flags: `--timesteps 1000000`, `--n-envs 8`, `--seed 1`, `--name my_experiment`.

Training ran at about 9,000 steps/s on a 32-thread laptop CPU with 16 parallel envs, so the 3M-step stage 1 took about 6 min. Expect longer on smaller machines (with 4–8 cores, use `--n-envs 8`; it might take 15–30 min). Two runs at once are fine (PyTorch is limited to 1 thread per run, `ppo.torch_threads`; without that limit, two parallel runs dropped to about 1,500 steps/s each).

Each run creates `runs/<name>_<time>/` containing `config.yaml` (the exact settings used), `checkpoints/`, `tb/` (TensorBoard logs) and `final_model.zip`. Stopping with `Ctrl+C` still saves the model.

**What to watch in TensorBoard** (`tensorboard --logdir runs`):
| Plot | What "good" looks like |
|---|---|
| `rollout/ep_len_mean` | Rises to **1000** (a full 10 s episode means it never falls). The first thing to learn |
| `rollout/ep_rew_mean` | Rises, then flattens out |
| `terms/track_vx`, `terms/upright` | Rise towards their weights (1.0 and 0.5) |
| `terms/fall` | Goes to 0 |
| `train/approx_kl` | Stays small (about 0.005–0.03). Large spikes mean the updates are too aggressive |
| `train/std` | Shrinks slowly: the policy becomes more certain |

### 4.1 What happened in the first training runs (a lesson in reward design)
All runs: stage 1, 3M steps, evaluated on the same 20 seeds with randomisation and pushes (`compare.py`).

| Run | Reward change | Survival | Drift in 10 s | vx RMSE | Survival with 8 N pushes |
|---|---|---|---|---|---|
| PID baseline | — | 100% | 0.21 m | 0.063 m/s | 100% (max pitch 11.2°) |
| first run | `vx_sigma: 0.15` (the original setting) | 100% | **9.68 m** | 1.133 m/s | 80% |
| fix A | `vx_sigma: 0.4` | 100% | 6.78 m | 0.773 m/s | 100% |
| **fix B (now the default)** | `vx_sigma: 0.4` + `vx_error: 1.0` | 100% | **1.63 m** | 0.182 m/s | **100% (max pitch 7.4°)** |

- **The first run learned to balance, but not to stand still: it drove away at about 1 m/s.** With σ = 0.15 m/s, `exp(−(1.0/0.15)²) ≈ 0`, so the speed reward gave **no gradient** once it was moving. The policy settled for `alive + upright` (1.47 per step) and never found the extra 1.0 per step for standing still. **Lesson: a reward that's flat where the agent actually is teaches nothing.**
- **A wider σ alone (fix A) wasn't enough.** **Adding a quadratic penalty (fix B)**, which always pulls back however far off it is, fixed it.
- **Fix B vs PID:** it survives the 8 N pushes (twice the training strength) with a *smaller* lean than PID (7.4° vs 11.2°), using about half the torque, with smoother commands. But it **holds position worse**. Each randomised robot settles at its own constant speed (spread ±0.2 m/s across seeds, compared with ±0.001 for PID). That's the missing **integral term** predicted in [`docs/THEORY.md`](docs/THEORY.md): the memoryless MLP can't integrate the speed error to find the exact lean angle that an off-centre COM needs.
- **Possible next fixes:** a narrower σ after balance is learned (reward curriculum), or give the policy memory (an integrated speed error in the observation, or an LSTM policy).

### 4.2 Network-size sweep: how small can the policy be?
Same reward and settings as fix B; only `ppo.net_arch` changes. Each was evaluated on the same 20 seeds with `compare.py`.

| Policy (`net_arch`) | Actor size | Survival (4 N pushes) | Max \|pitch\| | Drift | Survival (8 N pushes) | Max \|pitch\| (8 N) |
|---|---|---|---|---|---|---|
| PID baseline | 7 gains | 100% | 4.3° | 0.21 m | 100% | 11.2° |
| `[64, 64]` (fix B) | 5,122 | 100% | 3.3° | 1.63 m | 100% | 7.4° |
| `[16, 16]` | 514 | 100% | 2.7° | 3.06 m | 100% | 4.9° |
| `[8]` | 122 | **0%** (falls in ~1.3 s) | — | — | 0% | — |
| `[]` (linear) | 26 | **0%** (falls in ~1.3 s) | — | — | 0% | — |

- **16×16 is enough**, and it's 10× smaller than 64×64. It has the smallest lean under pushes, but it drifts the most.
- **The 8-neuron and linear policies failed because of training, not because they were too small.** A *linear* model fitted to PID-without-I (`torque = W·obs + b`, 26 numbers) balances on 100% of seeds (R² = 0.999), so a 26-number solution exists. The failed policies pushed the right way, but with about 10× too little torque.
- **The cause was the critic.** `net_arch` shrinks the critic along with the actor, and a tiny critic can't predict "about to fall", so its feedback is poor. Keeping the critic at 64×64 (`ppo.vf_net_arch: [64, 64]`) fixes it:

| Actor | Critic | Survival (4 N) | Max \|pitch\| | Drift | Survival (8 N) | Mean \|torque\| |
|---|---|---|---|---|---|---|
| `[8]` | `[8]` | 0% | — | — | 0% | — |
| `[8]` | `[64, 64]` | **100%** | 3.8° | 1.72 m | **100%** | 0.006 N·m |
| `[]` linear | `[]` linear | 0% | — | — | 0% | — |
| **`[]` linear (26 numbers)** | `[64, 64]` | **100%** | 4.0° | **1.56 m** | **100%** | **0.004 N·m** |

  **Lesson:** in actor–critic RL, the critic only matters during training (it's thrown away afterwards), but it still needs enough capacity. A small *deployed* policy can still use a big critic to learn.
- **The 26-number RL policy, read as an equation** (forward/balance part, averaged over both wheels):

| Input | RL linear policy | PID without I (fitted) |
|---|---|---|
| tilt (`grav_x` ≈ pitch, per rad) | +0.70 | +6.00 |
| tilt rate (`gyro_y`, ×0.25 scaling) | +0.57 | +2.30 |
| wheel speeds (each) | +0.08 | +0.75 |
| **last action (each)** | **+0.26** | 0.00 |
| roll, yaw rate, commands, bias | ≈ 0 | ≈ 0 |

  - **Same structure as PID.** It's P on tilt, D on tilt rate and speed feedback, all positive, and it ignores the inputs PID ignores. Nobody told it which signals matter.
  - **Its own trick: a smoothing filter.** It reuses about 52% of its previous command each step, because the `action_rate` penalty pays for smooth commands.
  - **Gentler gains.** Allowing for that filter, its effective gains are about 1.5 per rad of tilt and 0.30 per rad/s of tilt rate, against PID's 6.0 and 0.58. That's about 4× softer on tilt, with relatively more damping (Kd/Kp 0.20 vs 0.10). The `torque` penalty pays for a soft controller, so it uses the least torque of all.
- **The drift is the missing I term.** PID *without* its I term drifts 1.28 m, close to every RL policy's 1.5–1.7 m. Full PID drifts only 0.21 m.

### 4.3 Stage 2: driving and turning
`configs/move.yaml`, 5M steps, starting from the fix B stand model (`--init-from`), took about 10 min. Evaluated on 20 seeds:

| Test | PID | RL move model (64×64) |
|---|---|---|
| Drive course: survival | 100% | 100% |
| Drive course: vx RMSE | 0.139 | 0.141 |
| Drive course: wz RMSE | 0.080 | **0.036** (about 2× better turning) |
| Drive course: max \|pitch\| | 8.9° | 15.3° |
| Standing still: drift | 0.21 m | 0.47 m (the stand-only model drifted 1.63 m) |

- **It drives differently from PID.** It leans hard and fast into each command change, reaches the new speed sooner and settles cleanly. PID overshoots and creeps, for example sitting at 0.55 m/s when 0.4 was commanded. Both briefly roll *backward* before driving forward. That's the non-minimum-phase behaviour from THEORY.md, and RL found it by itself.
- **Practising many speeds made it better at standing still.** It drifts 0.47 m, against 1.63 m for the model trained only to stand. Driving practice taught it to actually track speed, including zero.
- **Its weak spot is hard pushes while driving.** With 8 N pushes every 1.5–2.5 s on the drive course, it survived 75%, against 100% for PID.
- **Drive it yourself** with `--scenario teleop` (§5).

### 4.4 Giving the policy an I term
The drift in §4.1–4.2 is the missing integral: PID *without* its I term drifts 1.28 m. A memoryless policy can't integrate, so we gave it the integral as an input (`obs.speed_integral`, §3.1). This used a linear actor with a 64×64 critic, standing still, on 20 seeds. A linear fit to full PID gives the target: an I weight of **−0.90**, which is `Kp × Ki_v` = 6.0 × 0.15.

| Linear policy | I weight | I / P ratio | Drift |
|---|---|---|---|
| no integral input (§4.2) | — | — | 1.56 m |
| + integral input | −0.015 | −0.02 | 1.32 m |
| + integral input, `gamma: 0.995` (longer horizon) | −0.018 | −0.03 | 1.63 m |
| **+ integral input + `reward.speed_integral: 2.0`** | **−0.076** | **−0.10** | **0.36 m** |
| PID | −0.90 | −0.15 | 0.21 m |

- **Giving it the input wasn't enough.** The policy could see the integral but had no reason to use it: the reward only cared about *speed* error, and a small steady speed error costs almost nothing.
- **A longer horizon didn't help.** It wasn't a credit-assignment problem.
- **Rewarding position-holding did.** With a penalty on the integral (`−speed_err_int²`), it learned a real I gain, with almost PID's I/P ratio, and drift fell about 4×. **Lesson: an agent only uses information the reward makes worth using.**
- Config: [`configs/stand_linear_integral.yaml`](configs/stand_linear_integral.yaml).

### 4.5 One 28-number equation that stands, drives and turns
[`configs/move_linear_integral.yaml`](configs/move_linear_integral.yaml): driving commands, the integral input and the position reward, a linear actor (13 inputs × 2 outputs + 2 biases = **28 numbers**) and a 64×64 critic, 5M steps (about 9 min). Two runs: one with a **head start** (`--init-from` the §4.4 stand policy) and one **from scratch**. Evaluated on 20 seeds:

| Test | PID | 64×64 move model (5,122 numbers) | **Linear, head start (28)** | Linear, scratch (28) |
|---|---|---|---|---|
| Drive: survival | 100% | 100% | 100% | 100% |
| Drive: vx RMSE | 0.139 | 0.141 | **0.129** | 0.165 |
| Drive: wz RMSE | 0.080 | **0.036** | 0.068 | 0.092 |
| Stand: drift | 0.21 m | 0.47 m | **0.08 m** | 0.30 m |
| Drive, 8 N pushes: survival | **100%** | 75% | 85% | **100%** |
| Mean \|torque\| (drive) | 0.025 | 0.021 | 0.017 | **0.015** N·m |

**The equation, next to PID's.** These are PID's gains as a linear fit under the same driving commands (R² = 0.99). *Forward* is the average of the two wheels; *turn* is (right − left) / 2.

| Part | Input | PID | RL (head start) |
|---|---|---|---|
| forward | tilt (`grav_x`) | +5.83 | +1.07 |
| forward | tilt rate (`gyro_y`) | +2.23 | +0.65 |
| forward | wheel speeds (each) | +0.72 | +0.21 |
| forward | `cmd_vx`: roll back first to tip forward | −1.45 | −0.31 |
| forward | `speed_err_int`: the I term | −0.87 | −0.46 |
| forward | last action (each) | 0.00 | +0.29 |
| turn | yaw rate (`gyro_z`) | −0.54 | −0.44 |
| turn | `cmd_wz` | +0.44 | +0.42 |
| — | roll, roll rate, `grav_z`, bias | ≈ 0 | ≈ 0 |

- **Every PID term appears with the same sign,** including the counter-intuitive negative `cmd_vx` (roll back to tip forward) and the I term. The turning gains are almost identical to PID's. Nobody told it PID's structure.
- **What RL changed:**
  - it adds a smoothing filter (reusing its last action, because of the `action_rate` penalty);
  - it's about 2.3× gentler on tilt (the `torque` penalty);
  - its I term is relatively about 3× stronger, which is why it **holds position better than PID** (0.08 m vs 0.21 m).
- **Head start vs scratch:**
  - the head start (a curriculum) gave better tracking and less drift;
  - the scratch run settled on gentler gains and survived hard pushes better.

  Different runs find different trade-offs, so compare across seeds before concluding.

To print the gains of any linear policy:
```python
from stable_baselines3 import PPO
from balance_bot import BalanceBotEnv
net = PPO.load("runs/<run>/final_model.zip", device="cpu").policy.action_net   # Linear(13 -> 2)
names = BalanceBotEnv({"obs": {"speed_integral": True}}).obs_names
W = net.weight.detach().numpy()
for n, l, r in zip(names, W[0], W[1]):
    print(f"{n:<15} forward {(l + r) / 2:+.3f}   turn {(r - l) / 2:+.3f}")
```

PPO settings are under `ppo:` in the config. The defaults (`train.py`, `DEFAULT_PPO`) are:
- 16 parallel environments, 512 steps each per update;
- a 64×64 tanh MLP for the actor (`net_arch`) and the same for the critic (`vf_net_arch: null` means same as the actor);
- running on the CPU (faster than a GPU for networks this small);
- environment workers started with `fork` on Linux (`start_method: auto`). This uses about 25 MB per worker, instead of about 300 MB with `forkserver`, at the same speed.

---

## 5. Evaluating and watching
```bash
python evaluate.py --model <model.zip | pid | zero> [--scenario stand|drive|cmd|teleop] [--render]
```
| Flag | Meaning |
|---|---|
| `--scenario stand` | Command (0, 0) for 10 s (the default) |
| `--scenario drive` | Scripted: stand → 0.4 m/s → forward + turn → spin on the spot → reverse → stand (14 s) |
| `--scenario cmd --vx 0.3 --wz 0.5` | A fixed command |
| `--scenario teleop` | You drive, with the click **inside the viewer window** first: **W/S** speed ±0.1 m/s, **A/D** turn ±0.25 rad/s, **X**/space stop, **P** push (random direction, red arrow), **N/M** weaker/stronger push, **R** reset. An on-screen panel shows the command, actual speed and pitch, and warns when you go beyond the training range. Random pushes are off unless you add `--auto-push` |
| `--render` | Watch the first episode in the MuJoCo viewer (real-time) |
| `--episodes 20` | Average the metrics over 20 random seeds |
| `--nominal` / `--no-push` | Turn off randomisation and pushes / just pushes |

The output goes to `eval_out/<model>_<scenario>/`:
- `summary.yaml`: survival rate, mean and max |pitch|, vx/wz tracking error, drift, mean torque.
- `episode0.png`: pitch, speed vs command, turn rate vs command, torques, wheel speeds, path on the floor.
- `episode0.csv`: every signal at every step, **including the exact observation and action**. Stage 3 uses this to fit a small model.

### 5.1 Comparing controllers side by side
```bash
python compare.py --models pid runs/<run_1>/final_model.zip runs/<run_2>/final_model.zip           # same 20 seeds
python compare.py --models pid runs/<run_1>/final_model.zip --push-force 8 --push-interval 1.5 2.5  # harder than training
```
This prints a metrics table and saves `eval_out/compare_<scenario>/compare.png`, with all controllers overlaid on the same seed. Always compare on the same seeds: one lucky episode proves nothing.

---

## 6. The PID baseline
[`balance_bot/pid.py`](balance_bot/pid.py) is a classic **cascaded controller** that uses the *same observation* as the policy:
```
outer loop (PI on speed):    pitch_ref = Kp_v·(vx_cmd − vx) + Ki_v·∫(vx_cmd − vx)
inner loop (PD on balance):  u         = Kp·(pitch − pitch_ref) + Kd·pitch_rate
yaw loop:                    diff      = Kp_w·(wz_cmd − wz) + Kff_w·wz_cmd
wheels:                      left = u − diff,   right = u + diff
```
In words:
- the **speed loop** decides how much to lean ("too slow, so lean forward a bit");
- the **balance loop** drives the wheels to reach that lean ("leaning more than I want, so drive forward under it");
- the **yaw loop** makes one wheel faster than the other to turn.

P acts like a spring, D like a damper, and I removes slow, steady errors (see the [glossary](../docs/GLOSSARY.md)).

Measured results (20 seeds, randomisation and pushes on, `compare.py --models pid`):

| Scenario | Survived | Mean / max \|pitch\| | vx RMSE | wz RMSE | Drift |
|---|---|---|---|---|---|
| stand | 100% | 2.05° / 4.3° | 0.063 m/s | 0.007 rad/s | 0.21 m |
| drive | 100% | 2.61° / 8.6° | 0.137 m/s | 0.079 rad/s | — |

Your RL policy should match or beat this. Why PID works here, and why RL might rediscover it, is explained in [`docs/THEORY.md`](docs/THEORY.md).

---

## 7. Experiments to try
Write a few lines about each in a `notes.md`: what you expected, then what happened.

**How to run an experiment without changing the defaults:**
1. Copy a config: `cp configs/stand.yaml configs/stand_no_push.yaml`.
2. Change the name and the setting, e.g. `name: stand_no_push` and, under `env:`, `push: {enabled: false}`.
3. Train it: `python train.py --config configs/stand_no_push.yaml`.
4. Compare it with the default: `python compare.py --models pid runs/stand_<time>/final_model.zip runs/stand_no_push_<time>/final_model.zip`.

Any setting in `DEFAULT_CONFIG` in `balance_bot/env.py` (and `DEFAULT_PPO` in `train.py`) can be overridden this way.
1. **Reward ablation:** set `action_rate: 0`. Watch the torque plot: the policy starts "buzzing".
2. **No pushes in training** (`push.enabled: false`), then evaluate *with* pushes. How robust is it now?
3. **IMU only** (`obs.wheel_encoders: false`): can it stand still? Look at the `drift` metric and the path plot.
4. **No randomisation** (`randomize.enabled: false`), then evaluate on randomised robots. This is a small sim-to-real gap.
5. **Weaker motor** (`motor.max_torque: 0.15`): how big a push can it survive now? Compare with PID.
6. **Smaller network:** `ppo.net_arch: [8]`, then `ppo.net_arch: []`. The second is a *linear* policy: just 26 numbers, `torque = W·obs + b`. Try each with and without `ppo.vf_net_arch: [64, 64]` (a big critic), and see §4.2 for what we found. This is the bridge to stage 3.
7. **Control rate:** `control_hz: 25` vs `100`. The robot falls within about 0.1 s, so how slow can control get before it fails?
8. **Seeds:** train stage 1 three times, with `--seed 0`, `--seed 1` and `--seed 2`. How different are the results? (RL is noisy, so always compare across seeds.)
9. **Memory instead of a hand-made integral:** train with `RecurrentPPO` (an LSTM policy, in `sb3-contrib`) and no `speed_err_int`. Does it learn to stop drifting by itself?
10. **Find the limits by hand:** in `--scenario teleop`, raise the push strength with **M** until the linear policy and the 64×64 policy fall. Which survives more? Does the table in §4.5 agree?

---

## 8. Files
```
r1_balance_bot/
├── README.md               ← you are here
├── docs/THEORY.md          ← inverted-pendulum physics, PID, why RL ≈ PID, the stage 3 plan
├── configs/
│   ├── stand.yaml          ← stage 1 settings
│   ├── move.yaml           ← stage 2 settings
│   ├── stand_linear_integral.yaml  ← stage 3: linear policy + I term, standing (§4.4)
│   └── move_linear_integral.yaml   ← stage 3: one linear policy for stand + drive + turn (§4.5)
├── balance_bot/            ← the Python package (import balance_bot)
│   ├── assets/balance_bot.xml   ← MuJoCo robot model
│   ├── env.py              ← BalanceBotEnv (Gymnasium): obs, action, reward, motor, randomisation; DEFAULT_CONFIG
│   └── pid.py              ← classical PID baseline
├── train.py                ← PPO training (Stable-Baselines3)
├── evaluate.py             ← metrics, plots, CSV logs, viewer, teleop
├── compare.py              ← several controllers, same seeds: table + overlay plots
├── runs/                   ← training outputs (git-ignored)
└── eval_out/               ← evaluation outputs (git-ignored)
```
To change **the robot**, edit the XML. To change **the task** (rewards, noise, commands, randomisation), edit a YAML config. To change **how it's measured**, edit `evaluate.py`.

---

## 9. Troubleshooting
| Problem | Fix |
|---|---|
| `ep_len_mean` stays low | Check the reward terms in TensorBoard; try a smaller `init.pitch`, no pushes, or more timesteps |
| Viewer doesn't open (Linux, Wayland or SSH) | See SETUP.md → Troubleshooting. Training doesn't need the viewer |
| macOS: viewer error | Run with `mjpython evaluate.py ...` instead of `python` |
| `exact_match` error with `--init-from` | The new config changed the observation size or network shape: they must match the old model |
| Training is slow | **Laptop on battery?** Plug in: power-saving mode cut speed from about 9,000 to about 3,800 steps/s on the test laptop. Otherwise, lower `--n-envs` if your CPU has few cores, close the viewer, use `device: cpu` |
| Training crashes at startup with `BrokenPipeError` | A worker ran out of memory. On Linux, workers use `fork` (~25 MB each). On macOS/Windows they need ~300 MB each, so use `--n-envs 4` or run one training at a time |
