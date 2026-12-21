# Basic RL: resources and fast track

The fast track is project-first: learn just enough theory for each project, build it, then move on. It's about 5–6 weeks from zero to PPO on a simulated robot. Words you don't know are explained in the [glossary](docs/GLOSSARY.md).

## The core resources (use these, ignore the rest for now)

| Resource | What it's for | Link |
|---|---|---|
| **David Silver's RL course** (UCL/DeepMind, 10 lectures, ~1.5 h each) | The clearest intro to the ideas. **Start here** | YouTube: "RL Course by David Silver" |
| **Sutton & Barto, *Reinforcement Learning: An Introduction* (2nd ed.)** | The textbook: look things up, don't read cover to cover | <http://incompleteideas.net/book/the-book-2nd.html> (free) |
| **Hugging Face Deep RL Course** | Hands-on notebooks, gentle pace. Good if a lecture doesn't click | <https://huggingface.co/learn/deep-rl-course> |
| **OpenAI Spinning Up** | Best bridge from basics to deep RL (policy gradients, PPO, SAC) | <https://spinningup.openai.com> |
| **CleanRL** | Single-file, readable implementations of DQN/PPO/SAC to compare against | <https://github.com/vwxyzjn/cleanrl> |
| **"The 37 Implementation Details of PPO"** (ICLR blog track) | Why your PPO doesn't work when the paper's does | Search the title |
| **Berkeley CS285 (Sergey Levine)** | Deeper, robotics-flavoured. Use from Project 3 onward | YouTube: "CS285" |
| **Brian Douglas: Control System Lectures** | Intuition for PID, feedback and LQR (for the robotics track) | YouTube: "Brian Douglas control" |

## Fast track

| # | Project | In this repo | Theory to cover first | Time |
|---|---|---|---|---|
| **1** | **Tabular Q-learning**: FrozenLake, CliffWalking, Taxi. You write the core 10 lines | ✅ [`p1_qlearning/`](p1_qlearning/) | Silver L1–2; Sutton & Barto 6.1–6.5 | Weekend |
| **R1** | **A self-balancing robot trained with PPO** (a ready-made PPO, so you can do it right after Project 1): rewards, observations, randomisation, comparing with PID | ✅ [`r1_balance_bot/`](r1_balance_bot/) | Its README §0 "Key ideas"; Brian Douglas's PID videos (optional) | 1 week |
| 2 | **DQN on CartPole**: replace the Q-table with a neural network | planned | Silver L6; Spinning Up "Key Concepts"; HF course unit 3 | 4–5 days |
| 3 | **REINFORCE → Actor-Critic on CartPole**: learn the policy directly | planned | Silver L7; Spinning Up "Intro to Policy Optimization" | 4–5 days |
| 4 | **PPO from scratch on MuJoCo Hopper/HalfCheetah**: continuous actions, GAE. Then use *your* PPO on the balance bot | planned | Spinning Up PPO page; the 37-details blog; CS285 L5–6 | 1–1.5 weeks |
| 5 | **PPO on a quadruped** (Go1 from MuJoCo Menagerie): velocity-tracking reward, PD control, parallel envs | planned | The legged_gym paper (Rudin et al. 2022, *Learning to Walk in Minutes*) | 1.5–2 weeks |

After Project 5, the remaining topics in [`LEARNING_PLAN.md`](LEARNING_PLAN.md) (constrained RL, teacher–student training, sim-to-real) become add-ons to a working base.

## How to learn well (with or without an AI assistant)
- **Write the code yourself first.** Then ask for a **review**, or "why is this not learning?".
- **Ask for explanations at your level**, e.g. "explain X like I know linear algebra but not RL".
- **When stuck for more than 30 minutes, ask for a hint, not the answer.**
- **Keep a `notes.md` per project:** what you expected, what happened, why. You'll learn more from the surprises than from the successes.
