# Quantum-Classical Optimization Algorithms

This document summarizes the four optimization approaches implemented and benchmarked in `python/qcontrol_opt/controllers/` for the 10D coupled 2-joint robotic arm.

## 1. GRAPE / Direct Trajectory Shooting (`grape_direct.py`)
- Parameterizes open-loop piecewise-constant control sequences $\mathbf{u}_k \in [-u_{\max}, u_{\max}]^4$ via $\mathbf{u}_k = u_{\max}\tanh(\mathbf{w}_k)$.
- Optimizes $\mathcal{J}(\mathbf{u})$ directly via Backpropagation Through Time (BPTT) across the RK4 integrator using Adam with cosine annealing.
- **Strength:** Strong open-loop optimum when the exact trajectory and payload schedule are known in advance (`J = 0.4156` on known pickup).
- **Limitation:** Zero robustness to unmodeled payload changes or initial-state perturbations without re-solving.

## 2. Pure SciML Neural-ODE Controller (`sciml_controller.py`)
- Closed-loop policy $\pi_\theta(e_q, e_{\dot{q}}, q, \dot{q}, x_{1:2}, y_{1:2}, z_{1:2}, \hat{m}_p) \to \mathbf{u}(t)$ with SiLU MLP + linear error-feedback skip connection.
- Embedded inside the differentiable RK4 coupled ODE solver and trained end-to-end over randomized initial states and payload schedules $m_p \in [0, 0.7]\text{ kg}$.
- **Strength:** Fast convergence (`~47–52 s`) and strong unloaded cost (`J = 0.6282`).

## 3. Model-Free PQC-RL PPO (`pqc_rl_ppo.py`)
- Hybrid actor-critic embedding a 4-qubit, 2-layer data-reuploading `PQCLayer` (encoding 4 compressed state features into quantum angles, reading out 8 $\langle Z_k\rangle, \langle Z_k Z_{k+1}\rangle$ features) plus a classical MLP critic $V_\phi(s)$.
- Trained with Clipped PPO + GAE without differentiating through the physics.
- **Finding:** Converges quickly per episode (`~24–27 s`), but suffers from higher gradient variance and weaker trajectory tracking (`RMSE = 0.268–0.412 rad`) compared to SciML methods.

## 4. SciML + PQC Hybrid (`sciml_pqc_hybrid.py`)
- Combines the `PQCLayer` variational ansatz with a SciML residual skip + fusion head inside the differentiable coupled RK4 solver:
  - **Stage 1 (SciML BPTT):** Propagates exact coupled Lindblad–Lagrangian gradients into both the PQC variational angles $(\theta, \phi, \alpha_{\text{enc}})$ and classical fusion weights.
  - **Stage 2 (Gated PPO Refinement):** Fine-tunes with PPO under noisy payload estimates $\hat{m}_p = m_p + \epsilon$ with a deterministic validation gate preserving Stage-1 performance if PPO does not improve evaluation cost.
- **Finding:** Best closed-loop tracking on payload pickup (`J = 0.7197`, `RMSE = 0.2355 rad`), best unloaded settling (`FinalErr = 0.0568 rad`), and best full-carry generalization (`RMSE = 0.1771 rad`, `FinalErr = 0.0249 rad`).
