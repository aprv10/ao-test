# Proximal Policy Optimization (PPO) in Reinforcement Learning

## Overview

PPO is a policy gradient method for reinforcement learning introduced by OpenAI (Schulman et al., 2017). It strikes a balance between sample efficiency, implementation simplicity, and training stability by preventing policy updates from being too large.

## Key Idea

Standard policy gradient methods can be unstable because a single bad update can collapse the policy. PPO constrains the update using a **clipped surrogate objective**, ensuring the new policy doesn't deviate too far from the old one.

## Objective Function

The PPO objective is:

```
L^{CLIP}(\theta) = E_t[ min( r_t(\theta) A_t, clip(r_t(\theta), 1-ε, 1+ε) A_t ) ]
```

Where:
- `r_t(θ) = π_θ(a_t|s_t) / π_θ_old(a_t|s_t)` — probability ratio of new vs old policy
- `A_t` — advantage estimate at time t
- `ε` — clipping hyperparameter (typically 0.1 or 0.2)

The clipping removes the incentive to move `r_t` outside the interval `[1-ε, 1+ε]`, preventing destructively large updates.

## Algorithm Variants

1. **PPO-Clip** (most common): Uses the clipped surrogate objective above.
2. **PPO-Penalty**: Uses adaptive KL penalty instead of clipping — `L = E_t[ r_t(θ) A_t - β * KL[π_θ_old | π_θ] ]`

## Pseudo-code

```
for iteration = 1 to N do:
    for actor = 1 to M do:
        Run policy π_θ_old in environment for T timesteps
        Compute advantages A_1...A_T
    end for
    Optimize L^{CLIP} with minibatch SGD (K epochs)
    θ_old ← θ
end for
```

## Advantages

- **Stable & reliable** — clipping prevents catastrophic policy collapse
- **Sample efficient** — reuses data for multiple epochs of optimization
- **Simple to implement** — no complex constraints or second-order gradients
- **Widely applicable** — works for both discrete and continuous action spaces

## Hyperparameters

| Parameter | Typical Value | Effect |
|-----------|--------------|--------|
| Clipping ε | 0.1 – 0.2 | Larger = more aggressive updates |
| GAE λ | 0.95 – 0.99 | Bias-variance tradeoff in advantage estimation |
| Discount γ | 0.99 – 0.999 | How much to favor future rewards |
| PPO epochs | 3 – 15 | How many passes over collected data |
| Learning rate | 3e-4 – 1e-3 | Step size for optimizer |
| Batch size | 64 – 4096 | Number of samples per update |
| Entropy bonus | 0.0 – 0.01 | Encourages exploration |

## References

- Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). "Proximal Policy Optimization Algorithms." arXiv:1707.06347.
- Schulman, J., Moritz, P., Levine, S., Jordan, M., & Abbeel, P. (2015). "High-Dimensional Continuous Control Using Generalized Advantage Estimation." arXiv:1506.02438.