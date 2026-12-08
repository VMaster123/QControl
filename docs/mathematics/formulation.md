# Mathematical formulation (Milestone 0–1)

This document records the equations and the assumptions that are **fixed** for the initial implementation. It does not claim experimental results, novelty, or stability theorems.

## Units

- \(\hbar = 1\) (natural units).
- Shared simulation time \(t\) is in seconds.
- Quantum controls and rates \(\Omega_x,\Omega_y,\Delta_0,\kappa,\gamma_k\) are angular frequencies (rad/s).
- Classical pendulum parameters use SI units (kg, m, s, N·m).
- Coupling \(\kappa\) therefore has units of frequency: a classical angle modulates a quantum energy (frequency) scale.

Default numerical values for later dynamics must be chosen so that classical and quantum timescales are comparable by design, not by accident. Those values belong in configuration, not inside the ODE implementation.

## Classical pendulum

State:

\[
x(t)=\begin{bmatrix}\theta(t)\\\omega(t)\end{bmatrix}.
\]

\(\theta=0\) is the **downward** equilibrium. Upright stabilization is a later experiment, not the default.

The intended dynamics (Milestone 3) are

\[
\dot\theta=\omega,
\]

\[
\dot\omega=-\frac{mgl}{J}\sin\theta-\frac{b}{J}\omega+\frac{1}{J}u_c+\frac{1}{J}d(t).
\]

Parameters \(m,g,l,J,b\) are configurable. **Inertia \(J\) is independent of \(m\) and \(l\).** A point-mass simple pendulum would set \(J=ml^2\); the code does not enforce that identity.

This milestone implements the state type and parameter validation only. No ODE is integrated yet.

## Quantum two-level system

State: \(\rho\in\mathbb{C}^{2\times2}\). Computational basis:

\[
|0\rangle=\begin{bmatrix}1\\0\end{bmatrix},\qquad
|1\rangle=\begin{bmatrix}0\\1\end{bmatrix}.
\]

Physical constraints (checked, not silently repaired):

\[
\rho=\rho^\dagger,\qquad \operatorname{Tr}(\rho)=1,\qquad \rho\succeq 0.
\]

Numerical tolerances (proposed, documented):

| Quantity | Tolerance |
|---|---|
| \(\|\rho-\rho^\dagger\|_F\) | \(10^{-12}\) |
| \(\lvert\operatorname{Tr}(\rho)-1\rvert\) | \(10^{-12}\) |
| minimum eigenvalue of \((\rho+\rho^\dagger)/2\) | \(\ge -10^{-12}\) |

Optional projection onto the physical set is **not** implemented.

Pauli matrices and \(\sigma_-=|0\rangle\langle1|\) follow the project specification. With this \(\sigma_-\), amplitude damping (later) dumps population onto computational \(|0\rangle\).

## Hamiltonian and coupling (implemented in Milestone 2)

\[
H(\theta,u_q)=\frac{1}{2}\Bigl[\Omega_x(t)\sigma_x+\Omega_y(t)\sigma_y+\Delta(\theta)\sigma_z\Bigr],
\qquad
\Delta(\theta)=\Delta_0+\kappa\sin\theta,
\]

with \(\hbar=1\). This is **classical-to-quantum** coupling through the Hamiltonian. It is not a bidirectional closed loop.

## Open-system convention (implemented in Milestone 2)

Lindblad / GKLS form:

\[
\dot\rho=-i[H,\rho]+\sum_k\gamma_k\Bigl(L_k\rho L_k^\dagger-\tfrac12\{L_k^\dagger L_k,\rho\}\Bigr).
\]

- Amplitude damping: \(L_1=\sigma_- = \begin{bmatrix} 0 & 1 \\ 0 & 0 \end{bmatrix}\) with rate \(\gamma_1 \ge 0\). Relaxes population from \(|1\rangle\) to ground state \(|0\rangle\).
- Pure dephasing: \(L_\phi=\sigma_z\) with rate \(\gamma_\phi \ge 0\). For a qubit this implies off-diagonal decay \(e^{-2\gamma_\phi t}\).
- Liouville superoperator \(\mathcal{L}\in\mathbb{C}^{4\times 4}\) in column-major vectorization:
  \[
  \mathcal{L} = -i (I \otimes H - H^T \otimes I) + \sum_k \gamma_k \left( L_k^* \otimes L_k - \tfrac{1}{2}(I \otimes L_k^\dagger L_k + (L_k^\dagger L_k)^T \otimes I) \right).
  \]
  Exact propagator for constant intervals: \(\rho(t+\Delta t) = \operatorname{unvec}(\exp(\mathcal{L} \Delta t)\operatorname{vec}(\rho(t)))\).

Cross-validation with QuTiP 5.3.1 (`python/analysis/validate_with_qutip.py`) confirms exact agreement with these analytical decay rates to \(< 10^{-6}\).

## Measurement (implemented in Milestone 2)

- **Model A (first):** \(y=\operatorname{Tr}(M\rho) + \nu(t)\) with configurable Hermitian \(M\) (default \(M=\sigma_z\)). Optional additive \(\nu(t)\) is observation noise, not a stochastic master equation.
- **Model B (later):** continuous measurement / SME. Additive Gaussian noise on an expectation is **not** treated as equivalent to Model B.

## Fidelity and State Metrics (implemented in Milestone 2)

- **Pure target fidelity:** \(F(\rho, \rho^\star) = \operatorname{Tr}(\rho\rho^\star)\). Target must be rank-1 projector (\(|\operatorname{Tr}(\rho^{\star 2}) - 1| \le 10^{-4}\)); non-pure targets are rejected.
- **General Uhlmann fidelity (qubits):**
  \[
  F(\rho, \sigma) = (\operatorname{Tr}\sqrt{\rho^{1/2}\sigma\rho^{1/2}})^2 = \operatorname{Tr}(\rho\sigma) + 2\sqrt{\det(\rho)\det(\sigma)}.
  \]
  Symmetric, invariant under unitary rotations, and bounded in \([0, 1]\). Smoothly matches \(\operatorname{Tr}(\rho\rho^\star)\) when either state is pure.
- **Trace distance:** \(D(\rho, \sigma) = \frac{1}{2}\operatorname{Tr}|\rho - \sigma|\in[0, 1]\).

## Pending (not assumed)

- Classical pendulum ODE integration (Milestone 3).
- Coupled simulation and bidirectional feedback (Milestone 4).
- Exact CVaR estimator definition (empirical upper-tail mean).
- Coupled adjoint inner product; the candidate is \(\langle A,B\rangle=\operatorname{Re}\operatorname{Tr}(A^\dagger B)\).
- Any quantum Lyapunov theorem.

## Coupling direction (claim discipline)

| Stage | What exists | What must not be claimed |
|---|---|---|
| Milestone 2 | Hamiltonian \(\Delta(\theta)\) | Bidirectional closed-loop coupling |
| Milestones 3–4 (1-DOF & 2-Joint) | Bidirectional coupling \(\tau_j = \eta_j \operatorname{Tr}(\sigma_z \rho_j)\) and \(\Delta_j(q_j) = \Delta_{0,j} + \kappa_j \sin q_j\), plus 2-link arm with payload \(m_p(t)\) | Hardware/experimental validation or global Lyapunov certificates |
| Stability module | Numerical tracking RMSE and energy metrics | Global stability certificates |

## Bidirectional Coupled 1-DOF & 2-Joint Extensions (Milestones 3–4)

- **1-DOF Coupled Plant (`CoupledSystem1D`):** Implements the 5D state \([x, y, z, q, v]^T\) with \(\tau_{\text{quantum}} = \eta \operatorname{Tr}(\sigma_z\rho) = \eta z\) driving \(J\ddot{q} + b\dot{q} + mgl\sin q = \tau_{\text{quantum}}\).
- **2-Joint Planar Robotic Arm (`TwoLinkArmDynamics` & `CoupledTwoLinkSystem`):** Models two open-system qubits \(\rho_1, \rho_2\) driving a 2-link planar revolute manipulator with end-effector payload mass \(m_p(t) \ge 0\):
  \[
  M(q; m_p)\ddot{q} + C(q, \dot{q}; m_p)\dot{q} + B\dot{q} + g(q; m_p) = \begin{bmatrix}\eta_1 \operatorname{Tr}(\sigma_z\rho_1)\\ \eta_2 \operatorname{Tr}(\sigma_z\rho_2)\end{bmatrix},
  \]
  where \(M(q; m_p)\) is symmetric positive-definite and \(\dot{M} - 2C\) is skew-symmetric for all \(m_p \ge 0\). Default parameters (`I1 = 0.15`, `I2 = 0.08`, `eta1 = 14.0`, `eta2 = 6.0`) satisfy the timescale-matching principle between quantum Rabi actuation and mechanical link dynamics.
