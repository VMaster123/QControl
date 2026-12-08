# Experiment Reproduction Guide

## 1. C++20 Build & 59-Test Validation Suite
```powershell
$env:PATH = "C:\msys64\ucrt64\bin;" + $env:PATH
cmake --preset windows-mingw
cmake --build --preset windows-mingw
ctest --test-dir build --output-on-failure
```

## 2. Python Cross-Validation & 2-Joint Unloaded vs. Pickup Benchmarks
Run inside the `quantum-transfer` conda environment:
```powershell
conda activate quantum-transfer
python python/qcontrol_opt/validate_and_benchmark.py
```

Outputs written to `experiments/results/`:
- `benchmark_summary.json` — numerical metrics for cross-validation, Task 1 (unloaded), Task 2A (zero-shot unadapted pickup), Task 2B (payload-aware pickup), and Task 2C (full $0.5\text{ kg}$ carry generalization).
- `two_joint_tracking_comparison.png` — shoulder ($q_1$) and elbow ($q_2$) tracking curves for all 4 methods.
- `sciml_pqc_quantum_diagnostics.png` — coupled quantum torques ($\eta_j z_j$), qubit purities ($\operatorname{Tr}(\rho_j^2)$), and control pulses ($\Omega_{x,j}, \Omega_{y,j}$).
- `optimization_convergence.png` — training convergence across all 4 methods.

## 3. QuTiP 5.3.1 Reference Validation (Milestone 2)
```powershell
conda run -n qcontrol python python/analysis/validate_with_qutip.py
```
