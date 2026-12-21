# RL for Robotics: Learning Plan (from scratch)

Assumes about 10–12 hours a week, for roughly **15 weeks** in total. Starts RL from zero; assumes a basic maths and robotics background (see §0).

---

## 0. Who this plan is for

The longer, topic-by-topic route through RL for robotics. If you'd rather learn by building, follow the **fast track** in [RESOURCES.md](RESOURCES.md) and come back here to fill gaps.

It assumes:

| Area | Assumed level | If you're not there yet |
|---|---|---|
| Python | Basic (functions, classes, NumPy arrays) | Phase 0 covers what you need |
| PyTorch | Basic, or none | Phase 0 |
| Linear algebra, calculus | A first university course | Revise as you go: 3Blue1Brown's *Essence of Linear Algebra* and *Essence of Calculus* |
| Probability | Some | Phase 0 fills it in; RL is built on it |
| Robotics (frames, rotations) | Some | Phase 4; *Modern Robotics* chapters 2–3 |
| RL | None | Phases 1–3 start from zero |

**Skip any phase whose checkpoint project you can already do.**

### Self-check (do it after Phase 3 and again after Phase 5)
- [ ] Write the Bellman expectation equation for V^π and the optimality equation for Q*.
- [ ] Explain why PPO clips the ratio instead of using a plain policy-gradient step.
- [ ] What happens to bias and variance as GAE λ goes from 0 to 1?
- [ ] Why is PPO on-policy, and why can't you reuse a replay buffer?
- [ ] Derive the REINFORCE gradient (the log-derivative trick).
- [ ] In a Lagrangian CMDP, what does the multiplier do when a constraint is violated?
- [ ] Why does a student trained only on teacher actions (behaviour cloning) drift, and how does DAgger fix it?
- [ ] Explain why copper loss is proportional to torque² (I²R, with τ = k_t·I).
- [ ] Tune a PD controller for a 1-DoF joint in MuJoCo and explain what each gain does.

Each phase ends with a checkpoint project. If you can do the project, you have the phase.

---

## Phase 0: Probability + PyTorch (week 1)
**Probability** (the language of RL):
- Random variables, expectation, variance, conditional probability, Bayes' rule.
- Gaussian distributions, sampling, log-likelihood, maximum likelihood.
- Entropy and **KL divergence**.
- Monte Carlo estimation: estimating an expectation by averaging samples, and why variance matters.
- Quick revision: gradient descent, Adam, and **Lagrange multipliers** (for constrained RL later).
- **Resources:** *Mathematics for Machine Learning* (Deisenroth, free PDF), chapter 6 (probability) and chapter 7 (optimisation). Alternatively, the probability lectures from Harvard Stat 110 (Joe Blitzstein, YouTube), 1–10.

**PyTorch:**
- Tensors, autograd and `.backward()`, `nn.Module`, optimisers, the training loop, `torch.distributions.Normal` (used for policies).
- NumPy broadcasting, and plotting learning curves with Matplotlib or TensorBoard.
- **Resources:** the official PyTorch "Learn the Basics" tutorial; Andrej Karpathy's *micrograd* video (makes backprop click).

**Checkpoint:**
1. Train an MLP on MNIST in PyTorch.
2. Estimate π by Monte Carlo and plot how the error shrinks with sample count.
3. Derive the KL divergence between two 1-D Gaussians, then check it against `torch.distributions.kl_divergence`. PPO logs exactly this as `approx_kl`.

## Phase 1: RL foundations, no neural networks (week 2–4)
Read **Sutton & Barto (2nd ed., free)**, chapters 1–6, alongside **David Silver's lectures 1–5**.
- What RL is: agent, environment, reward, and how it differs from supervised learning.
- Multi-armed bandits: exploration vs exploitation, ε-greedy, UCB (S&B chapter 2).
- MDPs: states, actions, transitions, rewards, discount γ, episodic vs continuing tasks.
- Policies, returns, V^π, Q^π, advantage A^π.
- Bellman expectation and optimality equations.
- Dynamic programming: policy evaluation, policy iteration, value iteration.
- Monte Carlo methods.
- TD(0) and n-step TD; TD(λ) and eligibility traces (the root of GAE).
- Model-free control: SARSA, Q-learning, on-policy vs off-policy.
- **Checkpoint project** (plain NumPy, in Gymnasium):
  1. ε-greedy vs UCB on a 10-armed bandit.
  2. Value iteration on FrozenLake.
  3. SARSA and Q-learning on CliffWalking. Plot both and explain why SARSA takes the safe path.

## Phase 2: Function approximation, the bridge to deep RL (week 5)
- Why tables don't scale; linear value functions; tile coding (S&B chapters 9–10).
- The "deadly triad": function approximation + bootstrapping + off-policy.
- POMDPs: when the robot can't see everything (why a robot with no camera needs memory or tricks like teacher–student training).
- Reward design and reward shaping (Ng et al. 1999, *Policy Invariance under Reward Transformations*).
- **Checkpoint:** semi-gradient SARSA with tile coding on MountainCar.

## Phase 3: Deep RL algorithms, from scratch (week 6–9)
Use **OpenAI Spinning Up** (theory pages) and **CS285 (Levine) lectures 4–9**, with **CleanRL** single-file code as reference.
- **DQN:** replay buffer, target network, Double DQN. Know them; you won't use them for robots.
- **Policy gradients:** REINFORCE, baselines, variance reduction.
- **Actor–critic:** A2C, the advantage function, **GAE(γ, λ)**.
- **TRPO** (trust regions, KL constraint), then **PPO**: clipped surrogate, value clipping, entropy bonus, minibatch epochs, adaptive LR from KL. This is the algorithm behind most legged-robot results (e.g. the `rsl_rl` library).
- Gaussian policies for continuous actions: learned log-std, action scaling.
- **Off-policy continuous control:** DDPG → TD3 → **SAC** (maximum entropy).
- Practical deep RL: seeds, learning curves, observation and reward normalisation, and the "37 implementation details of PPO" blog post.
- **Checkpoint project:**
  1. DQN on CartPole, from scratch.
  2. REINFORCE, then A2C, on CartPole.
  3. **PPO from scratch** (under ~400 lines) on MuJoCo Hopper/HalfCheetah. Match CleanRL's curve across 3 seeds.
  4. Open the PPO in Stable-Baselines3 or `rsl_rl` (`rsl_rl/algorithms/ppo.py`) and annotate every line against your own version.
  5. SAC on HalfCheetah (it's fine to compare against Stable-Baselines3 here).

## Phase 4: Robotics for RL (week 8–10, overlaps Phase 3, shortened)
The parts of robotics that robot RL relies on. If rotations and coordinate frames are new to you, read *Modern Robotics* chapters 2–3 first. References: **Lynch & Park, *Modern Robotics***, chapter 8 (dynamics); **Tedrake, *Underactuated Robotics***.
- Dynamics: M(q)q̈ + C(q,q̇)q̇ + g(q) = τ; contacts and friction cones.
- **How RL policies drive robots:** the policy outputs joint position targets → a PD controller → torque. Understand Kp/Kd, action scale and control decimation.
- **Actuators:** BLDC motors, k_t, back-EMF, torque–speed curves, I²R loss, gearing, pack current.
- Classical baselines: LQR, and an intro to MPC.
- Legged locomotion basics: gaits, support polygon, and wheel-legged hybrids.
- **MuJoCo in depth:** the MJCF format, contact parameters (solref/solimp), timestep, and the Python bindings. Read `r1_balance_bot/balance_bot/assets/balance_bot.xml` as a small example.
- **Checkpoint project:** load a robot from MuJoCo Menagerie (e.g. the Go1), write a PD controller to hold a standing pose, then wrap it as a Gymnasium environment with your own reward. That environment becomes the starting point for Phase 5.

## Phase 5: RL for legged robots (week 10–13)
Read each paper, then **re-implement the idea on a small scale yourself** (a MuJoCo quadruped such as the Unitree Go1 from MuJoCo Menagerie, or MuJoCo Playground).
- **Massively parallel RL:** Rudin et al. 2022, *Learning to Walk in Minutes* (legged_gym), covering terrain curricula and the reward-term set.
- **Reward design for locomotion:** velocity tracking, regularisers, and why exponentials beat L2 terms.
- **Reference tracking:** Peng et al., *DeepMimic*. (Tracking a moving reference is a common locomotion reward.)
- **Constrained RL:** (uses the Lagrange multipliers from Phase 0) Altman's CMDP; Achiam et al., *CPO*; Stooke et al. 2020, *PID Lagrangian*. Then Lee et al., *Evaluation of Constrained RL for Legged Robots*.
  - Exercise: implement a Lagrangian penalty for one constraint (e.g. max torque) in your PPO, and plot the multiplier during training.
- **Teacher–student / privileged learning:** Lee et al. 2020, *Learning Quadrupedal Locomotion over Challenging Terrain*; Kumar et al. 2021, *RMA*; Ross et al., *DAgger*. Then multi-teacher distillation (Rusu et al., *Policy Distillation*).
- **Residual RL:** Johannink et al. 2019, Silver et al. 2018.
- **Actuator networks and sim-to-real:** Hwangbo et al. 2019, *Learning Agile and Dynamic Motor Skills* (ANYmal actuator net).
- **Domain randomisation:** Tobin et al. 2017; OpenAI 2019 (Rubik's cube).
- **Energy-efficient locomotion:** Fu et al. 2021, *Minimizing Energy Consumption Leads to Natural Gaits*.
- **Wheel-legged robots:** Bjelonic et al. (ANYmal on wheels); Lee et al. 2024, *Learning Robust Autonomous Navigation and Locomotion for Wheeled-Legged Robots*.
- **Checkpoint project:** train a Go1 velocity-tracking policy using **your own PPO from Phase 3** instead of a library, with a terrain curriculum and a privileged teacher → blind student distilled with DAgger. Write it up as a 4-page report with seeds and error bars.

## Phase 6: Sim-to-real and deployment (week 13–14)
- Sim-to-sim checks (MuJoCo ↔ Isaac Lab / Genesis) as a proxy for sim-to-real.
- System identification: friction, motor constants, latency, PD gains.
- Observation noise, action delay, latency randomisation, and history encoders.
- Exporting policies (TorchScript/ONNX), control loop frequency, and running on embedded hardware.
- **ROS 2 basics:** nodes, topics, launch files, `ros2_control`.
- Safety: torque limits, watchdogs, and soft starts.
- **Checkpoint project:** export your Phase 5 policy to ONNX and run it in a separate MuJoCo process inside a 50 Hz ROS 2 node, with added latency and noise. Measure how much performance drops.

## Phase 7: Frontier topics (week 15+, pick 2)
- **Model-based RL:** Dreamer v3, TD-MPC2. Good fit for sample-efficient real-world learning.
- **Imitation learning:** behaviour cloning, GAIL, AMP (Adversarial Motion Priors, used for natural gaits), Diffusion Policy.
- **Perceptive locomotion:** heightmap and depth encoders (Miki et al. 2022, *Science Robotics*; Agarwal et al., *Legged Locomotion in Challenging Terrains using Egocentric Vision*).
- **Manipulation and loco-manipulation**, and the big-picture Vision-Language-Action models (RT-2, OpenVLA, π0).
- **GPU simulators:** Isaac Lab, MuJoCo Playground / MJX / Warp, Genesis.
- **Offline RL:** CQL, IQL.

---

## Weekly routine (about 10–12 h)
- **4 h** theory: lectures and reading.
- **5 h** coding: implement it yourself first, and use AI assistants or friends only for review and debugging, not for the first draft.
- **1 h** reading one paper (abstract → figures → method → experiments).
- **1 h** writing notes in `notes/` in your own words. Keep a one-page cheat sheet per topic.

## Folder layout for your own work
```
RL_learning/
  personal/               ← your own copy of this plan (git-ignored), notes, ticks
  notes/                  ← your own notes, one file per topic
  p0_basics/              ← MNIST, Monte Carlo, KL
  p1_tabular/             ← bandits, FrozenLake, CliffWalking
  p2_approx/              ← MountainCar tile coding
  p3_deeprl/              ← dqn.py, ppo.py (from scratch)
  p4_robotics/            ← PD control, MuJoCo env
  p5_legged/              ← own-PPO quadruped, teacher-student
  p6_deploy/              ← ONNX + ROS 2
  papers/                 ← PDFs and one-paragraph summaries
```

## Progress tracker
Copy this file to `personal/` and tick the boxes there, so the shared plan stays clean.

- [ ] Phase 0: MNIST MLP; Monte Carlo π; KL check
- [ ] Phase 1: bandits; value iteration; SARSA vs Q-learning on CliffWalking
- [ ] Phase 2: tile-coded SARSA on MountainCar
- [ ] Phase 3: DQN; REINFORCE/A2C; PPO from scratch matches CleanRL; rsl_rl annotated; SAC
- [ ] Self-check, first pass
- [ ] Phase 4: Go1 PD standing + own Gymnasium environment
- [ ] Phase 5: own-PPO quadruped + teacher–student, with report
- [ ] Self-check, second pass
- [ ] Phase 6: ONNX + ROS 2 with latency test
- [ ] Phase 7: two frontier topics
