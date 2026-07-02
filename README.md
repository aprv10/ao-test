# Markov Decision Process (MDP)

## Overview

A Markov Decision Process (MDP) is a mathematical framework for modeling sequential decision-making under uncertainty. It provides the formal foundation for reinforcement learning. An MDP is defined by a tuple `(S, A, P, R, γ)`.

## Components

| Symbol | Name | Description |
|--------|------|-------------|
| `S` | State space | Set of all possible states the environment can be in |
| `A` | Action space | Set of all actions the agent can take |
| `P(s' \| s, a)` | Transition probability | Probability of landing in state `s'` after taking action `a` in state `s` |
| `R(s, a, s')` | Reward function | Immediate reward received after transitioning from `s` to `s'` via action `a` |
| `γ ∈ [0, 1]` | Discount factor | Trade-off between immediate and future rewards |

## The Markov Property

> The future is independent of the past given the present.

Formally: `P(s_{t+1} | s_t, a_t, s_{t-1}, a_{t-1}, ..., s_0, a_0) = P(s_{t+1} | s_t, a_t)`

The current state contains all relevant information from history. This is the defining assumption that makes the problem tractable.

## Policy and Value Functions

- **Policy** `π(a|s)`: A mapping from states to a probability distribution over actions.
- **State-value function** `V^π(s) = E[ Σ_{k=0}^∞ γ^k R_{t+k+1} | S_t = s, π ]`: Expected discounted return starting from state `s` following policy `π`.
- **Action-value function** `Q^π(s, a) = E[ Σ_{k=0}^∞ γ^k R_{t+k+1} | S_t = s, A_t = a, π ]`: Expected discounted return starting from state `s`, taking action `a`, then following policy `π`.

## Bellman Equations

The value functions satisfy recursive relationships called Bellman equations:

```
V^π(s) = Σ_a π(a|s) Σ_{s'} P(s'|s,a) [ R(s,a,s') + γ V^π(s') ]
Q^π(s,a) = Σ_{s'} P(s'|s,a) [ R(s,a,s') + γ Σ_{a'} π(a'|s') Q^π(s',a') ]
```

## Optimality

- **Optimal state-value function**: `V^*(s) = max_π V^π(s)`
- **Optimal action-value function**: `Q^*(s,a) = max_π Q^π(s,a)`
- **Optimal policy**: There always exists a deterministic optimal policy `π^*` that satisfies:
  ```
  π^*(s) = argmax_a Q^*(s,a)
  ```

### Bellman Optimality Equation

```
V^*(s) = max_a Σ_{s'} P(s'|s,a) [ R(s,a,s') + γ V^*(s') ]
Q^*(s,a) = Σ_{s'} P(s'|s,a) [ R(s,a,s') + γ max_{a'} Q^*(s',a') ]
```

## MDP Variations

| Type | Description |
|------|-------------|
| **Finite MDP** | Finite state and action spaces (tabular methods) |
| **Continuous MDP** | Continuous state and/or action spaces (function approximation) |
| **Partially Observable MDP (POMDP)** | Agent receives observations instead of true states — tuple `(S, A, O, P, R, Z, γ)` where `Z(o \| s, a)` is the observation function |
| **Episodic MDP** | Has terminal states; episodes end when a terminal state is reached |
| **Continuing MDP** | No terminal states; agent interacts indefinitely |

## Relationship to Reinforcement Learning

```
MDP (the environment model)  
  → If P and R are known → Dynamic Programming (policy iteration, value iteration)  
  → If P and R are unknown → Reinforcement Learning (model-free: Q-learning, SARSA, etc.)
```

## References

- Bellman, R. (1957). "A Markovian Decision Process." *Journal of Mathematics and Mechanics*, 6(5), 679-684.
- Sutton, R. S. & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
- Puterman, M. L. (1994). *Markov Decision Processes: Discrete Stochastic Dynamic Programming*. Wiley.
