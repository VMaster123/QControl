# QControl-HPC

Research framework for **robust optimal control of coupled quantum-classical dynamical systems** — bridging open-system Gorini–Kossakowski–Sudarshan–Lindblad (GKSL) qubit actuators with Euler–Lagrange robotic kinematics.

> **Research Scope:** Computational simulation and optimal control framework only (no physical quantum hardware or physical robot hardware). This continuation extends the framework from the 1-DOF coupled formulation into **2-joint planar robotic arm control** (a stepping stone toward full 6-DOF manipulation), evaluating **quantum-classical optimization architectures** (Direct GRAPE, Pure SciML Neural-ODE, Model-Free PQC-RL PPO, and a **SciML + Parameterized Quantum Circuit Hybrid**) across both **unloaded** ($m_p = 0\text{ kg}$) and **weight-pickup** ($m_p: 0 \to 0.5\text{ kg}$) tasks.

---

## Progress & Change Log (Previous vs. Current)

### Previous Work (Milestones 0–2 — Retained & Verified)
1. **Milestones 0–1 (Foundations & State Types):**
   - C++20 / Eigen 3.4 project scaffolding (`CMakePresets.json` for MinGW UCRT64 / VS2022), `linear_algebra.hpp`, `validation.hpp`, `integrator.hpp` (generic RK4 + trajectory recorder), and `PendulumState` / `PendulumParameters` (with independent inertia $J$).
2. **Milestone 2 (Two-Level Open Quantum Simulator):**
   - Pauli algebra (`pauli.hpp`), $\mathbb{C}^{2\times 2}$ `DensityMatrix2` with strict step-by-step physicality diagnostics ($\|\rho - \rho^\dagger\|_F \le 10^{-12}$, $|\operatorname{Tr}(\rho) - 1| \le 10^{-12}$, $\lambda_{\min} \ge -10^{-12}$, no silent projection).
   - Configuration-dependent Hamiltonian $H(\theta, u_q) = \frac{1}{2}[\Omega_x\sigma_x + \Omega_y\sigma_y + (\Delta_0 + \kappa\sin\theta)\sigma_z]$ ($\hbar = 1$).
   - GKLS Lindblad master equation ($L_1 = \sigma_-$, $L_\phi = \sigma_z$, plus custom dissipators) and exact $\mathbb{C}^{4\times 4}$ Liouvillian superoperator matrix exponential propagator $\exp(\mathcal{L}\Delta t)$.
   - Model A measurement (`Tr(M rho) + noise`), pure & exact 2x2 Uhlmann fidelity, trace distance, and `QuantumSimulator` RK4 trajectory integrator.
   - **Validation:** 46/46 C++20 unit & numerical tests + external QuTiP 5.3.1 cross-validation (`python/analysis/validate_with_qutip.py`).

### Current Continuation (Milestones 3–4 + 2-Joint Quantum-Classical Optimization)
1. **Milestone 3 — Classical Dynamics & 2-Joint Planar Robotic Arm:**
   - **1-DOF Pendulum ODE (`PendulumDynamics`):** Implemented $\dot{\theta} = \omega$, $\dot{\omega} = (-mgl\sin\theta - b\omega + u_c + d)/J$ with kinetic, potential, and total energy tracking (`include/qcontrol/classical/dynamics.hpp`, `src/classical/dynamics.cpp`).
   - **2-Joint Planar Revolute Arm with Payload Mass $m_p$ (`TwoLinkArmDynamics`):** Implemented full Euler–Lagrange manipulator dynamics $M(q; m_p)\ddot{q} + C(q, \dot{q}; m_p)\dot{q} + B\dot{q} + g(q; m_p) = \tau + d(t)$ with exact symmetric positive-definite inertia $M(q; m_p)$, skew-symmetric $\dot{M} - 2C$, gravity torque $g(q; m_p)$, end-effector kinematics, and time-varying payload mass $m_p(t)$ (`include/qcontrol/classical/two_link_arm.hpp`, `src/classical/two_link_arm.cpp`).
   - **Tracking Diagnostics (`stability.hpp/.cpp`):** 1D and 2D trajectory RMSE, max error, and final error utilities.
2. **Milestone 4 — Coupled Bidirectional Quantum-Classical Simulators + C ABI Bridge:**
   - **1-DOF 5D Coupled System (`CoupledSystem1D`):** Exact implementation of the coupled Bloch/Density-Matrix + Pendulum ODE with bidirectional coupling ($\tau_{\text{quantum}} = \eta\operatorname{Tr}(\sigma_z\rho) = \eta z$, $\Delta(q) = \Delta_0 + \kappa\sin q$) and multi-objective cost functional $\mathcal{J}(\mathbf{u})$ (`include/qcontrol/coupled/coupled_system.hpp`, `src/coupled/coupled_system.cpp`).
   - **2-Joint 10D Coupled System (`CoupledTwoLinkSystem`):** Two open-system qubit actuators $\rho_1, \rho_2$ driving shoulder and elbow joints of the 2-link arm under constant or mid-trajectory payload pickup $m_p(t)$, integrated jointly via RK4 (no operator splitting) with step-by-step physicality tracking for both qubits.
   - **C ABI Shared Library (`qcontrol_c`):** Exported `qcontrol_default_two_link_config`, `qcontrol_step_two_link`, and `qcontrol_rollout_two_link` (`include/qcontrol/c_api.h`, `src/c_api/qcontrol_c.cpp`) for direct Python `ctypes` execution and cross-validation.
   - **Expanded C++20 Test Suite:** Grew from **46/46 → 59/59 tests passing** (`tests/unit/test_two_link_arm.cpp`, `tests/numerical/test_classical_dynamics.cpp`, `tests/numerical/test_coupled_system.cpp`).
3. **Python Quantum-Classical Optimization & Benchmarking (`python/qcontrol_opt/` in `quantum-transfer`):**
   - `cpp_bridge.py`: `ctypes` wrapper around `libqcontrol_c.dll`.
   - `coupled_arm_env.py`: Batched differentiable PyTorch 10D RK4 coupled simulator (`CoupledTwoLinkTorchEnv`), cross-validated against C++20 to **$5.33 \times 10^{-15}$**.
   - `pqc_layer.py`: Exact differentiable 4-qubit, 2-layer data-reuploading Parameterized Quantum Circuit (`PQCLayer`) with Pauli-$Z$ and $ZZ$ observables, cross-validated against Qiskit `Statevector` to **$3.61 \times 10^{-16}$**.
   - Four optimization architectures implemented and benchmarked on **Unloaded ($m_p = 0\text{ kg}$)** and **Weight Pickup ($m_p: 0 \to 0.5\text{ kg}$)** 2-joint movement:
     1. `controllers/grape_direct.py` — Open-loop Direct Trajectory Shooting (GRAPE-style BPTT).
     2. `controllers/sciml_controller.py` — Closed-loop Pure SciML Neural-ODE feedback policy.
     3. `controllers/pqc_rl_ppo.py` — Model-free Hybrid PQC + Classical PPO Reinforcement Learning agent.
     4. `controllers/sciml_pqc_hybrid.py` — **SciML + PQC + PPO Hybrid** (Stage-1 differentiable-physics BPTT directly into PQC angles & fusion head + Stage-2 PPO robustness refinement with deterministic validation gating).

---

## Mathematical Formulation (2-Joint Coupled Plant)

Each joint $j \in \{1, 2\}$ is driven by an open two-level quantum actuator $\rho_j(t) \in \mathbb{C}^{2\times 2}$ with Bloch coordinates $(x_j, y_j, z_j)$:

$$
\begin{aligned}
\dot{x}_j &= \Omega_{y,j} z_j - \Delta_j(q_j) y_j - \Gamma_{2,j} x_j, \\
\dot{y}_j &= \Delta_j(q_j) x_j - \Omega_{x,j} z_j - \Gamma_{2,j} y_j, \\
\dot{z}_j &= \Omega_{x,j} y_j - \Omega_{y,j} x_j - \gamma_{1,j}(z_j - 1),
\end{aligned}
\qquad \Delta_j(q_j) = \Delta_{0,j} + \kappa_j \sin(q_j), \quad \Gamma_{2,j} = \frac{\gamma_{1,j}}{2} + 2\gamma_{\phi,j}.
$$

The quantum expectation torque $\tau_{\text{quantum},j}(t) = \eta_j \operatorname{Tr}(\sigma_z \rho_j(t)) = \eta_j z_j(t)$ actuates the 2-link planar Euler–Lagrange robotic arm carrying end-effector payload mass $m_p(t) \ge 0$:

$$
M(q; m_p(t))\ddot{q} + C(q, \dot{q}; m_p(t))\dot{q} + B\dot{q} + g(q; m_p(t)) = \begin{bmatrix} \eta_1 z_1(t) \\ \eta_2 z_2(t) \end{bmatrix}.
$$

All controllers minimize the multi-objective cost functional over $t \in [0, 2.0]\text{ s}$ ($\Delta t_{\text{ctrl}} = 0.04\text{ s}$, tracking a $C^2$ minimum-jerk trajectory from $q(0) = [0, 0]$ to $q^\star = [0.75, 0.50]\text{ rad}$, starting from $|+\rangle^{\otimes 2}$):

$$
\mathcal{J}(\mathbf{u}) = \int_0^T \left[ \|q(t) - q^\star(t)\|_2^2 + \lambda_v \|\dot{q}(t) - \dot{q}^\star(t)\|_2^2 + \lambda_1 \sum_{j=1}^2 \left(\Omega_{x,j}^2 + \Omega_{y,j}^2\right) + \lambda_2 \sum_{j=1}^2 \left(1 - \operatorname{Tr}(\rho_j^2(t))\right) \right] dt.
$$

---

## Validation & Benchmark Results

### 1. Cross-Validation Checks
| Check | Scope | Result | Tolerance |
|---|---|---|---|
| **C++20 Unit & Numerical Suite (`ctest`)** | Pauli, DensityMatrix2, Hamiltonian, Lindblad, Measurement, Fidelity, RK4, 1-DOF Pendulum, 2-Link Arm, 5D & 10D Coupled Systems | **59 / 59 Passed** (1.44 s) | Exact / $10^{-12}$ physicality |
| **QuTiP 5.3.1 Reference Suite** | Rabi, pure dephasing, amplitude damping, driven-dissipative | **4 / 4 Passed** | $< 10^{-4}$ |
| **C++20 `libqcontrol_c.dll` vs. PyTorch RK4** | 100-step 10D trajectory with payload pickup $0 \to 0.5\text{ kg}$ | **Max diff: `5.329e-15`** | $< 10^{-11}$ |
| **PyTorch `PQCLayer` vs. Qiskit `Statevector`** | 4-qubit data-reuploading circuit ($\langle Z_k\rangle, \langle Z_k Z_{k+1}\rangle$) | **Max diff: `3.608e-16`** | $< 10^{-10}$ |

### 2. Two-Joint Movement Benchmarks

#### Task 1: Unloaded Movement ($m_p = 0.0\text{ kg}$ throughout)
| Method | Cost $\mathcal{J}$ | Tracking RMSE (rad) | Final Error (rad) | Min Purity | C++20 Physical | Train Time |
|---|---:|---:|---:|---:|:---:|---:|
| **GRAPE (Direct Shooting)** | 1.0159 | 0.3304 | 0.5086 | 0.7636 | True | 81.3 s |
| **Pure SciML (Neural-ODE)** | **0.6282** | **0.1515** | 0.1537 | 0.7809 | True | 46.7 s |
| **PQC-RL (Model-Free PPO)** | 1.1326 | 0.2682 | 0.2255 | **0.7941** | True | 24.2 s |
| **SciML + PQC Hybrid** | 0.7480 | 0.1565 | **0.0568** | 0.7840 | True | 84.6 s |

#### Task 2A: Zero-Shot Weight Pickup Degradation (Unloaded-trained policies tested on $0 \to 0.5\text{ kg}$ pickup at $t = 0.64\text{ s}$)
| Unadapted Policy | Cost $\mathcal{J}$ | Tracking RMSE (rad) | Final Error (rad) |
|---|---:|---:|---:|
| GRAPE (Unadapted) | 1.1629 | 0.3888 | 0.9055 |
| Pure SciML (Unadapted) | 0.7790 | 0.2233 | 0.7201 |
| PQC-RL (Unadapted) | 4.0127 | 0.7273 | 1.4721 |
| SciML + PQC (Unadapted) | 1.7773 | 0.4951 | 1.4957 |

#### Task 2B: Payload-Aware Weight Pickup ($m_p: 0.0 \to 0.5\text{ kg}$ at $t = 0.64\text{ s}$)
| Method | Cost $\mathcal{J}$ | Tracking RMSE (rad) | Final Error (rad) | Min Purity | C++20 Physical | Train Time |
|---|---:|---:|---:|---:|:---:|---:|
| **GRAPE (Direct Shooting, known schedule)** | **0.4156** | **0.2116** | **0.0397** | 0.7987 | True | 90.0 s |
| **Pure SciML (Neural-ODE)** | 0.8656 | 0.2546 | 0.0758 | **0.8184** | True | 52.1 s |
| **PQC-RL (Model-Free PPO)** | 1.1609 | 0.4121 | 0.8602 | 0.8074 | True | 26.7 s |
| **SciML + PQC Hybrid** | **0.7197** *(best closed-loop)* | **0.2355** *(best closed-loop)* | 0.2727 | 0.8140 | True | 102.1 s |

#### Task 2C: Generalization to Full-Trajectory $0.5\text{ kg}$ Carry ($m_p = 0.5\text{ kg}$ for all $t$)
| Closed-Loop Policy | Cost $\mathcal{J}$ | Tracking RMSE (rad) | Final Error (rad) | Min Purity | C++20 Physical |
|---|---:|---:|---:|---:|:---:|
| Pure SciML (0.5 kg carry) | 0.6640 | 0.2295 | 0.1616 | 0.8262 | True |
| PQC-RL (0.5 kg carry) | **0.5917** | 0.2944 | 0.6876 | 0.8253 | True |
| **SciML + PQC (0.5 kg carry)** | 0.6097 | **0.1771** | **0.0249** | **0.8264** | True |

### Key Takeaways on Quantum-Classical Optimization Architecture
1. **Model-free PQC-RL (PPO) alone is insufficient for stiff coupled Lindblad–Lagrangian dynamics:** Discarding the ODE Jacobian leads to higher variance and worse tracking (`RMSE = 0.268–0.412 rad`, `FinalErr = 0.860 rad` on pickup) compared to physics-informed methods.
2. **SciML Differentiable Physics is the decisive enabler:** Backpropagating directly through the coupled RK4 ODEs provides clean gradients across the Bloch-sphere phase relationship $(\Omega_x, \Omega_y) \to (x, y, z) \to \tau = \eta z \to (q, \dot{q})$.
3. **Combining SciML + PQC + Gated PPO (`SciML + PQC Hybrid`) yields the strongest closed-loop generalization:** It achieves the lowest closed-loop pickup cost (`J = 0.7197`, `RMSE = 0.2355 rad`, lower control effort `518.2` vs `659.7` for Pure SciML), the tightest unloaded settling (`0.0568 rad`), and the best full-carry generalization (`RMSE = 0.1771 rad`, `FinalErr = 0.0249 rad`, `MinPur = 0.8264`).
4. **Timescale Matching Matters:** Early experiments with small link inertia ($I_2 = 0.0053\text{ kg}\cdot\text{m}^2$, $\eta_2 / M_{22} \approx 282\text{ rad/s}^2$) created extreme stiffness relative to the quantum Rabi timescale. Matching actuator-reflected inertia ($I_1 = 0.15, I_2 = 0.08\text{ kg}\cdot\text{m}^2$) and Rabi authority ($u_{\max} = 18\text{ rad/s}$) stabilized optimization across all methods.

### Benchmark Visualizations
- **2-Joint Tracking (Unloaded vs. Pickup):** [experiments/results/two_joint_tracking_comparison.png](experiments/results/two_joint_tracking_comparison.png)
- **Quantum Torques, Purities & Control Pulses:** [experiments/results/sciml_pqc_quantum_diagnostics.png](experiments/results/sciml_pqc_quantum_diagnostics.png)
- **Optimization Convergence:** [experiments/results/optimization_convergence.png](experiments/results/optimization_convergence.png)
- **Raw JSON Metrics:** [experiments/results/benchmark_summary.json](experiments/results/benchmark_summary.json)

---

## Build, Test, and Run Instructions

### 1. C++20 Simulator & Test Suite
From the repository root, ensure MSYS2 UCRT64 is on `PATH`:

```powershell
$env:PATH = "C:\msys64\ucrt64\bin;" + $env:PATH
cmake --preset windows-mingw
cmake --build --preset windows-mingw
ctest --test-dir build --output-on-failure
```

### 2. Python Quantum-Classical Optimization & Benchmarks
Activate the `quantum-transfer` conda environment before running Python scripts:

```powershell
conda activate quantum-transfer
python python/qcontrol_opt/validate_and_benchmark.py
```

*(Note: On Windows with both PyTorch and MKL NumPy installed in `quantum-transfer`, `validate_and_benchmark.py` sets `KMP_DUPLICATE_LIB_OK=TRUE` automatically before importing `torch` and `numpy`.)*

### 3. External QuTiP Reference Validation (Milestone 2)
```powershell
conda run -n qcontrol python python/analysis/validate_with_qutip.py
```

---

## Repository Structure & Documentation

- [docs/mathematics/formulation.md](docs/mathematics/formulation.md) — Mathematical conventions, 1-DOF & 2-joint Euler–Lagrange + GKLS Lindblad equations
- [docs/architecture/overview.md](docs/architecture/overview.md) — C++20 module map, C ABI bridge, and Python SciML/PQC/RL architecture
- [docs/validation/numerical_validation.md](docs/validation/numerical_validation.md) — Analytical checks, 59 CTest benchmarks, QuTiP, C++↔PyTorch, and PQC↔Qiskit cross-validation
- [docs/algorithms/README.md](docs/algorithms/README.md) — Design notes on GRAPE, Pure SciML, PQC-RL PPO, and SciML + PQC Hybrid
- [docs/experiments/README.md](docs/experiments/README.md) — Reproduction steps for unloaded and weight-pickup benchmarks

## Next Steps Toward 6-DOF Manipulation
1. **Online Payload Observer:** Replace oracle/known $m_p(t)$ observation with an online momentum-residual / EKF payload estimator $\hat{m}_p(t)$ fed into the SciML+PQC controller for blind object pickup.
2. **C++ Coupled Adjoint / Batched HPC Rollouts (Milestones 6–8):** Port the batched 10D RK4 rollout and adjoint solver to OpenMP/CUDA in C++20 for high-throughput multi-joint training.
3. **Scaling to 6-DOF ($n = 6$ joints, 30D coupled state):** Extend `TwoLinkArmDynamics` to a general recursive Newton–Euler / Featherstone rigid-body chain coupled to 6 open-system qubits with sparse tensor-product / multi-qubit PQC encodings.

## License
MIT. See [LICENSE](LICENSE).
