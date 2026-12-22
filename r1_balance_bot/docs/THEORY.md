# Theory: balancing, PID, and why RL might rediscover PID

> **When to read this:** after you've trained stage 1 and seen it balance. It's optional for running the workspace, but it's where the "why" lives.
> **Maths level:** high-school physics (forces, F = ma) and a little linear algebra. The formulas are explained in words. Unfamiliar terms are in the [glossary](../../docs/GLOSSARY.md).

## 1. The physics: an inverted pendulum on a cart
Picture a stick of height `h` (the centre of mass, 0.13 m here) balanced on a cart (the wheels). Near upright, with `θ` the pitch and `x` the wheel position, the linearised dynamics are:

```
θ̈ ≈ (g / h) · θ  −  (1 / h) · ẍ
```

- The first term is **gravity**: any tilt makes the tilt grow. This makes the system **unstable**. Solve `θ̈ = (g/h)·θ` and you get `θ ~ e^{t·√(g/h)}`. Here `√(9.81 / 0.13) ≈ 8.7 /s`, so a small tilt grows about 2.4× every 0.1 s. That's why the robot falls in about 0.4 s with no control (`evaluate.py --model zero`).
- The second term is **the control**: accelerating the wheels *under* the centre of mass pushes the tilt back. The wheel torque `τ` gives a ground force of about `τ / r` (r = 0.05 m), and that sets `ẍ`.

Conclusions:
- **You must react within a fraction of 0.1 s.** That's why the policy runs at 100 Hz (Experiment 7 in the README tests this).
- **To balance, drive towards the lean.** Leaning forward (θ > 0) needs forward wheel torque.
- **To go forward, first go backward.** To accelerate forward, the robot must lean forward, and the only way to start leaning forward is to roll the wheels *back* briefly. In the PID drive plot, the speed dips negative at t = 2 s, just as the forward command starts. Control theory calls this a **non-minimum-phase** system. An RL policy has to discover the same trick.

## 2. Why a PID controller works
### Inner loop: balance (PD)
```
u = Kp · θ + Kd · θ̇
```
- **Kp** acts like a spring pulling the robot upright. It must be strong enough to beat gravity's `g/h`.
- **Kd** acts like a damper, so it doesn't overshoot and oscillate.
- No I term is needed here: once upright, nothing pushes it steadily one way.

### Outer loop: speed (PI) through a pitch reference
The robot can't push itself forward directly, but **leaning is acceleration**. So the outer loop picks a lean angle:
```
θ_ref = Kp_v · (vx_cmd − vx) + Ki_v · ∫(vx_cmd − vx) dt
u     = Kp · (θ − θ_ref) + Kd · θ̇
```
- The **I term** here matters. A slightly off-centre centre of mass (we randomise ±1 cm) needs a small, constant lean to stand still, and only an integrator finds it exactly.

### Yaw loop
Turning doesn't interact much with balance. You add opposite torques to the two wheels: `left = u − diff`, `right = u + diff`.

### Writing it as one equation
Expand everything, and the whole controller (for the forward part) is a **weighted sum of the measurements**:
```
u = Kp·θ + Kd·θ̇ + (Kp·Kp_v)·vx − (Kp·Kp_v)·vx_cmd − (Kp·Ki_v)·∫e_v
```
This is **linear state feedback**: `u = K · state`. The obs vector contains `θ` (as `grav_x ≈ sin θ`), `θ̇` (`gyro_y`), `vx` (from the wheel encoders and `θ̇`) and `vx_cmd`. So a *linear* policy over the observation can express all of PID except the integral.

## 3. Why RL might end up "being" a PID
For a **linear** system with a **quadratic** cost, the optimal controller is exactly linear state feedback, `u = −K·x`. This is **LQR** (the linear-quadratic regulator), and its gains look like the PD-plus-velocity gains above.

Our setup is close to that near upright:
- the dynamics are almost linear for small θ;
- the reward terms `exp(−(err/σ)²) ≈ 1 − (err/σ)²` are almost quadratic for small errors.

So **near upright, the best policy should be approximately linear and look like PD + velocity feedback.** Further from upright, with motor saturation, big pushes and falling, the MLP can do non-linear things a PID can't. Stage 3 is about measuring how much of the learned behaviour is "just a PID".

**What the MLP cannot do: the integral.** A feed-forward MLP only sees the current observation (and the last action). It has no memory, so it can't compute `∫e dt`. Expect the learned policy to have no I-like behaviour. It will compensate for an off-centre centre of mass imperfectly, and drift a little more than PID when standing still. Ways to give it an "I term":
- add the integrated speed error (or the distance travelled since start) as an observation;
- use a recurrent policy (`RecurrentPPO` with an LSTM, in `sb3-contrib`);
- stack several past observations.

**What happened when we tried the first option** (README §4.4–4.5): giving the policy the integral as an input was *not* enough, because it barely used it. Adding a reward for holding position (`−speed_err_int²`) made it learn a real I gain. The final 28-number linear policy has every PID term with PID's signs, and holds position better than PID.

## 4. Stage 3 plan: a tiny model you can read
Three approaches, from easiest to most interesting:

**(a) Local gains via the Jacobian (about 20 lines).** At the upright state with a zero command, compute `∂action / ∂obs` of the trained MLP with `torch.autograd`. Each entry is a "gain": the entry for `grav_x` ≈ Kp, and the entry for `gyro_y` divided by 0.25 (the gyro scaling) ≈ Kd. Compare these with `pid.py` and with LQR.

**(b) Fit a linear model to the policy's behaviour (behaviour cloning).** Run `evaluate.py` on the trained policy. `episode0.csv` contains every observation and action. Fit `action ≈ W·obs + b` by least squares (`numpy.linalg.lstsq`). Then check:
- How much of the policy's behaviour does the linear fit explain (R²)?
- Does the linear model balance the robot by itself?
- Do the numbers in `W` look like `Kp, Kd, Kp·Kp_v`?

For better data, use **DAgger**: run the *small* model, record what the *big* policy would have done in those states, refit, and repeat.

**(c) Train a tiny policy directly.** `ppo.net_arch: []` with `ppo.vf_net_arch: [64, 64]` makes PPO train a *linear* policy (12 inputs → 2 outputs, 26 numbers in total) with a full-size critic. Without the big critic it fails to learn: see README §4.2, which also reads the trained policy's gains. `[4]` gives a tiny one-hidden-layer network. Compare performance and gains with PID and with the 64×64 MLP.

**Then compute LQR yourself.** Linearise the MuJoCo model with `mujoco.mjd_transitionFD` to get `A` and `B`. Choose a cost `Q, R` that matches the reward weights, and solve the Riccati equation (`scipy.linalg.solve_discrete_are`). Now you have three sets of gains, PID (hand-tuned), LQR (optimal under the linear model) and RL (learned), for the same robot.

## 5. Further reading
- Åström & Murray, *Feedback Systems* (free online): chapters on PID and state feedback.
- Russ Tedrake, *Underactuated Robotics* (free online): the cart-pole and LQR chapters.
- Brian Douglas's *Control System Lectures* (YouTube): intuition for PID, LQR and non-minimum phase.
- Ross, Gordon & Bagnell 2011, *A Reduction of Imitation Learning to No-Regret Online Learning* (DAgger).
