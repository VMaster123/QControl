# Architecture

Public C++20 headers live under `include/qcontrol/` with module prefixes (`qcontrol/quantum/...`, `qcontrol/classical/...`, `qcontrol/coupled/...`), plus a flat C ABI header `include/qcontrol/c_api.h` for cross-language integration.

## Module Map

| Directory / Module | Status | Role |
|---|---|---|
| `quantum/` | **Complete (Milestone 2)** | Pauli algebra, `DensityMatrix2`, Hamiltonian $H(\theta, u_q)$, GKLS Lindblad dissipators, Liouvillian $\exp(\mathcal{L}\Delta t)$, Model A measurement, pure & Uhlmann fidelity, trace distance, `QuantumSimulator` |
| `numerical/` | **Complete (Milestone 2)** | Eigen type aliases, `PhysicalityTolerances`, generic RK4 integrator, trajectory recording |
| `classical/` | **Complete (Milestone 3)** | 1-DOF `PendulumDynamics` (ODE + energy), 2-joint `TwoLinkArmDynamics` (Euler–Lagrange with payload mass $m_p$), `stability.hpp` tracking metrics |
| `coupled/` | **Complete (Milestone 4)** | `CoupledSystem1D` (5D Bloch/DensityMatrix + Pendulum) and `CoupledTwoLinkSystem` (10D 2-qubit + 2-link arm with time-varying payload $m_p(t)$ and Eq. (24) cost functional) |
| `c_api/` | **Complete** | `qcontrol_c` shared library (`libqcontrol_c.dll`) exposing 10D step and trajectory rollouts to Python via `ctypes` |
| `python/qcontrol_opt/` | **Complete** | Differentiable PyTorch 10D simulator (`coupled_arm_env.py`), Qiskit-verified `PQCLayer` (`pqc_layer.py`), `cpp_bridge.py`, and 4 controllers (`grape_direct.py`, `sciml_controller.py`, `pqc_rl_ppo.py`, `sciml_pqc_hybrid.py`) |
| `optimization/`, `runtime/`, `io/` | Reserved C++ headers | Native C++20 GRAPE/adjoint, OpenMP/MPI/CUDA HPC batching, and JSON/checkpointing (Milestones 5–9) |

## Execution Backends

- **C++20 Core (`libqcontrol.a`, `libqcontrol_c.dll`):** Serial C++20 + Eigen 3.4 compiled via MinGW UCRT64 (`g++ 16.1`).
- **Python Optimization Suite (`quantum-transfer` conda env):** PyTorch 2.13 (`torch.set_num_threads(1)` for minimal small-tensor dispatch overhead), Qiskit 2.5.1, NumPy, SciPy, Matplotlib.
- **QuTiP Validation (`qcontrol` conda env):** QuTiP 5.3.1 for independent quantum master equation verification.

## Test Structure

- `tests/unit/`: Fast unit tests (`test_pauli`, `test_density_matrix`, `test_pendulum_state`, `test_two_link_arm`, `test_hamiltonian`, `test_lindblad`, `test_measurement`, `test_fidelity`).
- `tests/numerical/`: Numerical validation (`test_integrator`, `test_quantum_dynamics`, `test_classical_dynamics`, `test_coupled_system`).
- `python/analysis/validate_with_qutip.py`: QuTiP 5.3 cross-validation.
- `python/qcontrol_opt/validate_and_benchmark.py`: C++↔PyTorch RK4 equivalence, PQC↔Qiskit equivalence, and 2-joint unloaded vs. weight-pickup benchmarks.
