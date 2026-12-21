# Glossary

Plain-language definitions of the words used in this repo, roughly in the order you'll meet them. Where an example helps, it uses FrozenLake (p1) or the balance bot (r1).

## Core RL
| Term | Meaning |
|---|---|
| **Reinforcement learning (RL)** | Learning what to do by trial and error, guided only by a reward signal. Nobody shows the agent the right answer |
| **Agent** | The learner and decision-maker: the Q-table in p1, the neural network in r1 |
| **Environment** | Everything the agent interacts with: the frozen lake, or the simulated robot plus physics |
| **State `s`** | A complete description of the situation. In FrozenLake, which square you're on (0–15) |
| **Observation** | What the agent actually *sees*, which may be less than the full state. The balance bot observes IMU readings, not its position |
| **Action `a`** | What the agent does: move left, or apply 0.2 N·m to the left wheel |
| **Reward `r`** | A number after each step saying how good that step was. The *only* feedback the agent gets |
| **Episode** | One attempt from start to end (reaching the goal, falling over, or a time limit) |
| **Step / timestep** | One action–reward cycle. The balance bot does 100 per second |
| **Return** | The total (discounted) reward from now until the end of the episode. What the agent actually tries to maximise |
| **Discount γ (gamma)** | How much future rewards count: a reward *k* steps away is worth γᵏ. γ = 0.99 is far-sighted; γ = 0.5 only cares about the next few steps |
| **Policy π** | The agent's rule for choosing actions: "in this state, do this". In p1 it's argmax over the Q-table; in r1 it's a neural network |
| **Value V(s)** | The expected return starting from state *s* if you follow the policy. "How good is it to be here?" |
| **Action value Q(s, a)** | The expected return if you take action *a* in state *s*, then follow the policy. "How good is it to do this here?" |
| **Advantage A(s, a)** | Q(s, a) − V(s): how much better this action is than the policy's usual choice. PPO uses it |
| **MDP (Markov decision process)** | The maths framework: states, actions, transition probabilities, rewards, discount. "Markov" means the future depends only on the current state, not the history |
| **Bellman equation** | "The value of here = the reward now + γ × the value of where you land". Nearly every RL algorithm is built on it |
| **Bootstrapping** | Updating a guess using another guess, e.g. updating Q(s, a) using Q(s′, ·). It's what makes TD learning work |
| **TD (temporal-difference) learning** | Learning values step by step from the TD error, instead of waiting for the episode to end |
| **TD target / TD error** | Target = `r + γ·max Q(s′)`. Error = target − current guess, i.e. how surprised the agent was |
| **Q-learning** | Learn Q with TD updates using the *best* next action (`max Q(s′)`). Off-policy |
| **SARSA** | Like Q-learning, but uses the action you *actually* take next. On-policy |
| **Learning rate α (alpha)** | How big each update step is |
| **Exploration vs exploitation** | Trying new things to learn more, vs using what you already know works. You need both |
| **ε-greedy** | Explore with probability ε (a random action), otherwise exploit (the best-known action) |
| **On-policy / off-policy** | On-policy methods learn only from data produced by the current policy (SARSA, PPO). Off-policy methods can learn from any data, e.g. old experience (Q-learning, DQN, SAC) |
| **Tabular** | Values stored in a table, one entry per state. Only works for small, discrete problems |

## Deep RL
| Term | Meaning |
|---|---|
| **Function approximation** | Replacing the table with a function, usually a neural network, so similar states share what they've learned |
| **Neural network / MLP** | A function with many adjustable numbers (weights). An MLP (multi-layer perceptron) is layers of "weighted sum → non-linearity". "64×64" means two hidden layers of 64 neurons each |
| **DQN** | Deep Q-Network: Q-learning with a neural network instead of a table |
| **Policy gradient** | Adjust the policy network directly to make high-reward actions more likely |
| **Actor–critic** | Two networks: the **actor** (the policy) picks actions, and the **critic** (a value function) judges them. The critic's judgement tells the actor which way to improve |
| **PPO (Proximal Policy Optimisation)** | The most-used actor–critic algorithm for robots. Collect a batch of experience, improve the policy, but only by a small, *clipped* step so one bad batch can't wreck it |
| **GAE (λ)** | Generalised Advantage Estimation: PPO's way of estimating advantages. λ trades bias against noise |
| **Rollout** | A batch of experience collected with the current policy before an update (16 envs × 512 steps in r1) |
| **Parallel / vectorised envs** | Running many copies of the environment at once, to collect experience faster |
| **Entropy / action std** | How random the policy's actions are. It starts high (exploring) and shrinks as the policy becomes confident. Shown as `train/std` |
| **Checkpoint** | A saved copy of the network during training |
| **Hyperparameters** | Settings you choose rather than learn: learning rate, γ, network size, batch size… |
| **Seed** | The number that fixes the random number generator. RL results vary a lot between seeds, so always try several |
| **Learning curve** | A plot of reward (or episode length) over training. The first thing to look at |

## Robot RL
| Term | Meaning |
|---|---|
| **Simulator** | Software that computes physics (gravity, contacts, motors). We use **MuJoCo** |
| **MJCF** | MuJoCo's XML file format describing a robot: bodies, joints, motors, sensors |
| **Gymnasium** | The standard Python interface for RL environments: `reset()` and `step(action) → obs, reward, terminated, truncated, info` |
| **Stable-Baselines3 (SB3)** | A library of reliable RL algorithms (including PPO). r1 uses it so you can focus on the robot |
| **TensorBoard** | A web page showing training curves live: `tensorboard --logdir runs`, then open <http://localhost:6006> |
| **Reward shaping** | Designing reward terms that guide the agent towards the behaviour you want. The hardest part of robot RL |
| **Tracking reward** | Rewards for matching a command, e.g. `exp(−(error/σ)²)`: 1 at a perfect match, falling smoothly as the error grows |
| **Termination** | Ending an episode early because something bad happened, e.g. the robot fell over |
| **Domain randomisation** | Changing the robot's mass, friction, etc. every episode, so the policy works on robots that aren't exactly the simulated one |
| **Sim-to-real** | Getting a policy trained in simulation to work on a real robot |
| **Curriculum** | Learning an easy task first, then a harder one (stand still → drive) |
| **Warm start / `--init-from`** | Starting training from an existing network instead of from random weights |
| **Baseline** | A simple, known method to compare against. r1 uses a PID controller |

## Robotics and control
| Term | Meaning |
|---|---|
| **IMU** | Inertial Measurement Unit: a sensor with a gyroscope (rotation rates) and an accelerometer (acceleration, including gravity). It tells the robot which way it's tilting |
| **Encoder** | A sensor that measures how far or how fast a wheel or joint turns |
| **Torque (N·m)** | A rotational force: what a motor applies to a wheel |
| **Pitch / roll / yaw** | Tilting forward–back / tilting side to side / turning left–right |
| **vx, wz** | Forward speed (m/s) and turn rate (rad/s): the commands in r1 |
| **Inverted pendulum** | A mass balanced *above* its pivot, like a broom on your hand. Unstable: left alone, it falls |
| **PID controller** | A classic controller: output = **P**·error + **I**·(accumulated error) + **D**·(rate of change of the error). P acts like a spring, D like a damper, and I removes slow, steady errors |
| **Cascaded control** | Loops inside loops. In r1, a speed loop picks a lean angle, and a balance loop achieves it |
| **LQR** | Linear-Quadratic Regulator: the mathematically optimal feedback controller for a linear system with a quadratic cost. Its form is a PID-like weighted sum |
| **Non-minimum phase** | A system that first moves the "wrong" way: to drive forward, a balancing robot first rolls backward so it can lean forward |
| **Control rate (Hz)** | How many times per second the controller acts (100 Hz in r1) |

## Units
- **m/s:** metres per second (speed).
- **rad:** radians (angle; 1 rad ≈ 57.3°).
- **rad/s:** turn rate.
- **N:** newtons (force; about the weight of 100 g).
- **N·m:** torque.
- **Hz:** times per second.
- **RMSE:** root-mean-square error, a typical size of the error.
