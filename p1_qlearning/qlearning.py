"""
Project 1: Tabular Q-learning
=============================
Teach an agent to cross a frozen lake (and later a cliff, and drive a taxi)
using nothing but trial, error, and a table of numbers.

You fill in the 3 TODOs below (~10 lines total). Everything else is done.

Run:
    conda activate rl
    python qlearning.py                          # FrozenLake 4x4, not slippery
    python qlearning.py --slippery               # random ice: much harder
    python qlearning.py --env CliffWalking-v1
    python qlearning.py --env Taxi-v4 --episodes 5000
    python qlearning.py --watch                  # watch the trained agent play

Check your work:
    python check.py
"""

import argparse

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------------------------
# TODO 1: epsilon-greedy action selection
# ---------------------------------------------------------------------------
def choose_action(Q, state, epsilon, n_actions, rng):
    """
    With probability `epsilon`, explore: return a random action (0..n_actions-1).
    Otherwise, exploit: return the action with the highest Q-value in this state.

    Q is a 2-D array of shape (n_states, n_actions), so Q[state] is a row of
    n_actions numbers: "how good is each action from here".

    Hints: rng.random() gives a float in [0, 1); rng.integers(n) gives 0..n-1;
           np.argmax(row) gives the index of the largest entry.

    (Small detail: at the start Q is all zeros, so argmax always picks action 0.
     That's OK here, but if you want to be fancy, break ties randomly.)
    """
    raise NotImplementedError("TODO 1: epsilon-greedy")


# ---------------------------------------------------------------------------
# TODO 2: the Q-learning update (the heart of the whole project)
# ---------------------------------------------------------------------------
def q_update(Q, s, a, r, s_next, terminated, alpha, gamma):
    """
    Nudge Q[s, a] toward the "TD target":

        target = r + gamma * max_a' Q[s_next, a']     (if the episode continues)
        target = r                                     (if s_next is terminal)

        Q[s, a] <- Q[s, a] + alpha * (target - Q[s, a])

    `target - Q[s, a]` is called the TD error: how surprised we were.
    Modify Q in place; return the TD error (useful for debugging).

    Why "if terminated, no future term"? Falling in a hole / reaching the goal
    ends the game: there is no future reward to bootstrap from.
    """
    raise NotImplementedError("TODO 2: Q-learning update")


# ---------------------------------------------------------------------------
# TODO 3: exploration schedule
# ---------------------------------------------------------------------------
def epsilon_at(episode, n_episodes, eps_start=1.0, eps_end=0.05, decay_frac=0.5):
    """
    Explore a lot at the beginning, a little at the end.
    Linearly decay epsilon from eps_start to eps_end over the first
    `decay_frac * n_episodes` episodes, then hold it at eps_end.

    Example with n_episodes=1000, decay_frac=0.5:
        episode 0   -> 1.0
        episode 250 -> ~0.525
        episode 500+ -> 0.05
    """
    raise NotImplementedError("TODO 3: epsilon schedule")


# ===========================================================================
# Everything below is provided. Read it, you'll write loops like this forever.
# ===========================================================================
def make_env(name, slippery=False, render_mode=None):
    if name.startswith("FrozenLake"):
        return gym.make(name, is_slippery=slippery, render_mode=render_mode)
    return gym.make(name, render_mode=render_mode)


def train(env, n_episodes, alpha, gamma, seed=0, max_steps=200):
    rng = np.random.default_rng(seed)
    n_s, n_a = env.observation_space.n, env.action_space.n
    Q = np.zeros((n_s, n_a))
    returns, lengths = [], []

    for ep in range(n_episodes):
        s, _ = env.reset(seed=seed + ep)
        eps = epsilon_at(ep, n_episodes)
        total, steps = 0.0, 0
        for steps in range(1, max_steps + 1):
            a = choose_action(Q, s, eps, n_a, rng)
            s_next, r, terminated, truncated, _ = env.step(a)
            q_update(Q, s, a, r, s_next, terminated, alpha, gamma)
            total += r
            s = s_next
            if terminated or truncated:
                break
        returns.append(total)
        lengths.append(steps)
    return Q, np.array(returns), np.array(lengths)


def evaluate(env, Q, n_episodes=100, seed=10_000, max_steps=200):
    """Run the greedy policy (epsilon = 0). Returns mean return."""
    totals = []
    for ep in range(n_episodes):
        s, _ = env.reset(seed=seed + ep)
        total = 0.0
        for _ in range(max_steps):
            s, r, terminated, truncated, _ = env.step(int(np.argmax(Q[s])))
            total += r
            if terminated or truncated:
                break
        totals.append(total)
    return float(np.mean(totals))


def print_policy(Q, env_name):
    if not env_name.startswith("FrozenLake"):
        return
    arrows = np.array(["←", "↓", "→", "↑"])
    side = int(np.sqrt(Q.shape[0]))
    grid = arrows[np.argmax(Q, axis=1)].reshape(side, side)
    print("\nGreedy policy (S=start, H=hole, G=goal positions are in the lake map):")
    for row in grid:
        print("  " + " ".join(row))


def plot(returns, lengths, title, path):
    w = max(1, len(returns) // 50)
    smooth = lambda x: np.convolve(x, np.ones(w) / w, mode="valid")
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(smooth(returns)); ax[0].set_title("Return per episode (smoothed)")
    ax[1].plot(smooth(lengths)); ax[1].set_title("Episode length (smoothed)")
    for a in ax:
        a.set_xlabel("episode"); a.grid(alpha=0.3)
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=110)
    print(f"Saved learning curve -> {path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="FrozenLake-v1")
    p.add_argument("--slippery", action="store_true")
    p.add_argument("--episodes", type=int, default=2000)
    p.add_argument("--alpha", type=float, default=0.1, help="learning rate")
    p.add_argument("--gamma", type=float, default=0.99, help="discount factor")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--watch", action="store_true")
    args = p.parse_args()

    env = make_env(args.env, args.slippery)
    Q, returns, lengths = train(env, args.episodes, args.alpha, args.gamma, args.seed)
    score = evaluate(env, Q)
    print(f"{args.env}{' (slippery)' if args.slippery else ''}: "
          f"greedy policy mean return over 100 episodes = {score:.3f}")
    print_policy(Q, args.env)
    tag = args.env.split("-")[0] + ("_slip" if args.slippery else "")
    plot(returns, lengths, f"Q-learning on {tag}", f"curve_{tag}.png")
    np.save(f"Q_{tag}.npy", Q)

    if args.watch:
        wenv = make_env(args.env, args.slippery, render_mode="human")
        evaluate(wenv, Q, n_episodes=3)
        wenv.close()


if __name__ == "__main__":
    main()
