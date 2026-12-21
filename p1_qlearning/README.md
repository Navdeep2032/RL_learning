# p1_qlearning: your first RL agent (tabular Q-learning)

Teach an agent to cross a frozen lake, then to walk a cliff edge and to drive a taxi, using nothing but trial, error and a table of numbers.

| | |
|---|---|
| **Time** | One weekend (about 1.5 h watching/reading, 1 h coding, the rest experimenting) |
| **Code you write** | About 10 lines, in 3 functions marked `TODO` |
| **You need** | Basic Python and NumPy, and the `rl` environment ([SETUP.md](../SETUP.md)). No neural networks, no robotics |
| **You'll understand afterwards** | What it means for an agent to "learn a value function": the idea under every RL algorithm, up to the PPO that trains robots |

Unfamiliar word? See the [glossary](../docs/GLOSSARY.md).

---

## 1. Before you code (about 1.5 h)
1. Watch **David Silver, Lecture 1** (introduction) and the first half of **Lecture 2** (MDPs). YouTube: "RL Course by David Silver".
2. Read **Sutton & Barto, sections 6.1–6.5** (TD learning, SARSA, Q-learning), about 15 pages. The book is free at <http://incompleteideas.net/book/the-book-2nd.html>.

Don't worry if not everything clicks. Coding it makes it click.

## 2. The problem
**FrozenLake** is a 4×4 grid:
```
 S  F  F  F        S = start
 F  H  F  H        F = frozen (safe)
 F  F  F  H        H = hole (episode ends, reward 0)
 H  F  F  G        G = goal (episode ends, reward 1)
```
- Squares are numbered 0–15, row by row (the goal is 15). Actions: 0 = ←, 1 = ↓, 2 = →, 3 = ↑.
- The agent **doesn't know the map**. All it ever gets is "you're on square 6, reward 0, now you're on square 7, the game is over". It has to discover a route by trial and error.
- That's RL: **learning from reward alone**, with nobody telling it the right move.

## 3. The idea
### The Q-table
The agent keeps a table `Q` with 16 rows (states) × 4 columns (actions), all starting at 0. `Q[s, a]` means: **"if I'm on square `s` and take action `a`, then play well afterwards, how much total reward do I expect?"**

If the table were perfect, playing would be easy: on every square, pick the action with the biggest number (`argmax Q[s]`). So **learning = filling in this table.**

### The update rule
After every step (state `s`, action `a`, reward `r`, next state `s'`), update one cell:
```
Q[s,a] ← Q[s,a] + α · ( r + γ·max Q[s'] − Q[s,a] )
                       └── TD target ──┘
                       └──────── TD error ───────┘
```
- **TD target:** what you just got, plus your current guess for where you landed.
- **TD error:** how surprised you were.
- **α (alpha), the learning rate, e.g. 0.1:** move only 10% of the way towards the target each time.
- **γ (gamma), the discount, e.g. 0.99:** a reward one step later is worth 0.99 of one now, which makes shorter routes better.
- **If the episode just ended** (hole or goal), there's no future: the target is just `r`.

### Worked example: knowledge flows backward from the goal
**The first time** the agent is on square 14 and goes → into the goal (r = 1, episode over):
```
Q[14, →] = 0 + 0.1 · (1 − 0) = 0.1
```
**Later**, on square 10 (just above 14), it goes ↓ to 14 and gets r = 0, but:
```
target   = 0 + 0.99 · max Q[14] = 0.99 · 0.1 = 0.099
Q[10, ↓] = 0 + 0.1 · 0.099      = 0.0099
```
Square 10 learned that "down is good" **without touching the goal**, because square 14 told it. Over many episodes, value spreads backward from 15 to 14, 10, 9 and so on, all the way to the start, and the arrows form a path. This is **bootstrapping** or **temporal-difference (TD) learning**, the most important idea in RL.

### Exploration (ε-greedy)
At the start, every Q is 0. If the agent always picks the best-looking action, it picks the same one forever and never finds the goal. So:
- with probability **ε**, take a **random** action (explore);
- otherwise, take the **best** one (exploit).

ε starts at 1.0 (completely random) and shrinks to 0.05 as the agent learns.

## 4. The code
Everything is in [`qlearning.py`](qlearning.py). You fill in three functions:

| TODO | Function | What it does |
|---|---|---|
| 1 | `choose_action` | ε-greedy: random with probability ε, otherwise `argmax Q[state]` |
| 2 | `q_update` | The update rule above, and return the TD error |
| 3 | `epsilon_at` | ε decreases in a straight line from 1.0 to 0.05 over the first half of training, then stays at 0.05 |

Each docstring explains exactly what's expected, with hints.

Already written for you (read it, because you'll write loops like this forever):
- `train()`: the RL loop (reset → choose action → step → update → repeat).
- `evaluate()`: plays with ε = 0 to measure the learned policy.
- `print_policy()`: shows the policy as arrows on the grid.
- `plot()`: the learning curves.

[`check.py`](check.py) tests your three functions with known numbers, then checks that the agent actually learns.

## 5. Do it
From the repo root:
```bash
conda activate rl
cd p1_qlearning
python check.py         # before you start: fails with "NotImplementedError: TODO 1". That's expected
# ... fill in TODO 1, run check.py; TODO 2, run again; TODO 3, run again ...
python check.py         # goal: "All checks passed"
python qlearning.py     # train on FrozenLake: prints the score and the arrow policy, saves curve_FrozenLake.png
```
Optional: `pip install pygame`, then `python qlearning.py --watch` to watch it play.

**Expected results** (with a correct solution and the default seed):

| Command | Mean return of the learned policy |
|---|---|
| `python qlearning.py` | **1.00** (always reaches the goal) |
| `python qlearning.py --slippery --episodes 20000` | about **0.66** |
| `python qlearning.py --env CliffWalking-v1 --alpha 0.5` | **−13** (the shortest possible path) |
| `python qlearning.py --env Taxi-v4 --episodes 5000 --alpha 0.5` | about **8** |

### Stuck? Hints, from small to big
- **TODO 1:** `if rng.random() < epsilon:` → explore. Otherwise use `np.argmax(Q[state])`. Return a plain `int`.
- **TODO 2:** compute `target` first, with an `if terminated:` for the no-future case. Then `td = target - Q[s, a]`, then update `Q[s, a]`, then `return td`.
- **TODO 3:** work out how far through the decay you are, `frac = episode / (decay_frac * n_episodes)`, cap it at 1, then go `frac` of the way from `eps_start` to `eps_end`.
- **`check.py` says only Q[s, a] should change:** you're probably updating the whole row or the wrong cell.
- **The unit checks pass but the learning check fails (FrozenLake scores about 0):** check the ε decay. With no exploration it never finds the goal. Also make sure `q_update` uses no future term when `terminated` is true.

## 6. Experiments (this is where the learning happens)
Write a few lines in `notes.md` about each one: **what you expected, then what happened, then why.**

1. **Slippery ice:** `python qlearning.py --slippery --episodes 20000`. You only move where you intend one third of the time. The score drops to about 0.66, and the arrows look odd. Why does it sometimes point *away* from the goal? (Hint: it's steering away from holes.)
2. **Gamma:** on slippery ice, try `--gamma 0.5`, `0.9` and `0.99`. We measured about 0.15, 0.53 and 0.66. Why does a short-sighted agent do so badly when the only reward is far away?
3. **Alpha:** try `--alpha 0.01`, `0.1` and `0.9`. Compare the speed and the noise in the learning curves.
4. **No exploration:** temporarily make `epsilon_at` return 0. What happens, and why?
5. **CliffWalking:** `python qlearning.py --env CliffWalking-v1 --alpha 0.5`. Falling off the cliff costs −100. Q-learning walks right along the edge. Read Sutton & Barto Example 6.6 for why.
6. **Taxi:** `python qlearning.py --env Taxi-v4 --episodes 5000 --alpha 0.5`. 500 states, and the same 10 lines still solve it.
7. **Stretch, SARSA:** copy `q_update` to `sarsa_update`, using `Q[s', a']` (the action you'll *actually* take next) instead of `max Q[s']`. Compare on CliffWalking: SARSA learns a safer route, further from the edge. This **on-policy vs off-policy** difference is why PPO counts as on-policy and SAC as off-policy.

## 7. You're done when you can answer these
- What's the difference between a **reward**, a **return** and a **value**?
- Why is Q-learning called **off-policy**?
- Why does the agent need **exploration**?
- **Why can't this work directly for a robot?** Hint: a robot's state is continuous (angles, speeds), so how many rows would the table need? That's the motivation for replacing the table with a neural network (DQN, Project 2 in [RESOURCES.md](../RESOURCES.md)). Or jump to [`r1_balance_bot`](../r1_balance_bot/) to see an RL robot right away.

## Files
| File | What |
|---|---|
| `qlearning.py` | Your code (3 TODOs) plus the training loop, evaluation and plots |
| `check.py` | Tests for your TODOs and an end-to-end learning check |
| `curve_*.png`, `Q_*.npy` | Outputs: learning curves and the learned Q-tables (git-ignored) |
