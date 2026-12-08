# Validation Overview

Validation in **QControl-HPC** spans three layers:
1. **C++20 Unit & Numerical Tests (`ctest --test-dir build`):** 59/59 passing (Pauli, density matrix, Hamiltonian, Lindblad, measurement, fidelity, RK4 convergence, 1-DOF pendulum, 2-link arm with payload, 1-DOF & 2-joint coupled systems).
2. **QuTiP 5.3.1 Reference Suite (`python/analysis/validate_with_qutip.py`):** 4/4 quantum dynamics benchmarks passing in `qcontrol`.
3. **Cross-Language & PQC Verification (`python/qcontrol_opt/validate_and_benchmark.py`):** C++20 ↔ PyTorch 10D RK4 equivalence (`5.329e-15`) and PyTorch `PQCLayer` ↔ Qiskit `Statevector` equivalence (`3.608e-16`) in `quantum-transfer`.

See [numerical_validation.md](numerical_validation.md) for full details and tolerances.
