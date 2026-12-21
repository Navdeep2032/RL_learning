"""Checks your three TODOs, then checks that the agent actually learns.
Run:  python check.py
"""
import numpy as np

import qlearning as ql


def ok(msg):
    print(f"  [PASS] {msg}")


def fail(msg):
    print(f"  [FAIL] {msg}")
    raise SystemExit(1)


def check_choose_action():
    print("TODO 1: choose_action")
    rng = np.random.default_rng(0)
    Q = np.zeros((3, 4)); Q[1] = [0.1, 0.9, 0.3, 0.2]
    picks = [ql.choose_action(Q, 1, 0.0, 4, rng) for _ in range(200)]
    if set(picks) != {1}:
        fail(f"with epsilon=0 should always pick argmax=1, got {sorted(set(picks))}")
    ok("epsilon=0 always picks the best action")
    picks = [ql.choose_action(Q, 1, 1.0, 4, rng) for _ in range(2000)]
    counts = np.bincount(picks, minlength=4) / 2000
    if not np.all(np.abs(counts - 0.25) < 0.05):
        fail(f"with epsilon=1 actions should be ~uniform, got {counts.round(2)}")
    ok("epsilon=1 picks uniformly at random")
    picks = np.array([ql.choose_action(Q, 1, 0.2, 4, rng) for _ in range(5000)])
    frac = np.mean(picks == 1)  # expected 0.8 + 0.2/4 = 0.85
    if abs(frac - 0.85) > 0.03:
        fail(f"with epsilon=0.2 best action should be picked ~85% of the time, got {frac:.2f}")
    ok("epsilon=0.2 picks the best action ~85% of the time (0.8 + 0.2/4)")


def check_q_update():
    print("TODO 2: q_update")
    Q = np.zeros((3, 2)); Q[2] = [1.0, 3.0]
    td = ql.q_update(Q, 0, 1, 1.0, 2, False, alpha=0.5, gamma=0.9)
    # target = 1 + 0.9*3 = 3.7 ; Q[0,1] = 0 + 0.5*3.7 = 1.85
    if not np.isclose(Q[0, 1], 1.85):
        fail(f"non-terminal: expected Q[0,1]=1.85, got {Q[0, 1]}")
    if td is None or not np.isclose(td, 3.7):
        fail(f"should return the TD error 3.7, got {td}")
    ok("non-terminal update and TD error correct")
    Q = np.zeros((3, 2)); Q[2] = [1.0, 3.0]
    ql.q_update(Q, 0, 1, 1.0, 2, True, alpha=0.5, gamma=0.9)
    if not np.isclose(Q[0, 1], 0.5):
        fail(f"terminal: no future term, expected Q[0,1]=0.5, got {Q[0, 1]}")
    ok("terminal update ignores the future")
    if np.count_nonzero(Q) != 3:
        fail("only Q[s, a] should change")
    ok("only Q[s, a] is modified")


def check_epsilon():
    print("TODO 3: epsilon_at")
    cases = [(0, 1.0), (250, 0.525), (500, 0.05), (999, 0.05)]
    for ep, want in cases:
        got = ql.epsilon_at(ep, 1000)
        if not np.isclose(got, want, atol=0.01):
            fail(f"epsilon_at({ep}, 1000) should be ~{want}, got {got}")
    ok("linear decay then hold")


def check_learning():
    print("End-to-end: does it learn?")
    env = ql.make_env("FrozenLake-v1", slippery=False)
    Q, _, _ = ql.train(env, 2000, 0.1, 0.99, seed=0)
    s = ql.evaluate(env, Q)
    if s < 0.99:
        fail(f"FrozenLake (not slippery) should reach 1.0, got {s:.2f}")
    ok(f"FrozenLake not slippery: {s:.2f}")
    env = ql.make_env("CliffWalking-v1")
    Q, _, _ = ql.train(env, 1000, 0.5, 0.99, seed=0)
    s = ql.evaluate(env, Q)
    if s < -15:
        fail(f"CliffWalking optimal return is -13, got {s:.1f}")
    ok(f"CliffWalking: {s:.0f} (optimal is -13)")


if __name__ == "__main__":
    check_choose_action(); check_q_update(); check_epsilon(); check_learning()
    print("\nAll checks passed. Now do the experiments in README.md.")
