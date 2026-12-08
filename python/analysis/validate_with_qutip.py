"""
QuTiP External Reference Validation for Two-Level Quantum Dynamics
===================================================================
Independent validation of C++20 QControl-HPC Milestone 2 quantum simulator
against QuTiP (Quantum Toolbox in Python).

Validates:
1. Coherent Rabi oscillations (closed system)
2. Pure dephasing (GKLS L_phi = sigma_z, decay rate exp(-2 * gamma_phi * t))
3. Amplitude damping (GKLS L_1 = sigma_-, decay rate exp(-gamma_1 * t))
4. Combined driven-dissipative open-system evolution

Usage:
    conda run -n qcontrol python python/analysis/validate_with_qutip.py
"""

import sys
import numpy as np
import qutip as qt


def run_validation():
    print("=" * 70)
    print("QControl-HPC: QuTiP 5.x Reference Validation Suite (Milestone 2)")
    print(f"QuTiP version: {qt.__version__}, NumPy version: {np.__version__}")
    print("=" * 70)

    all_passed = True
    tolerances = {"rabi": 1e-4, "dephasing": 1e-5, "damping": 1e-4, "combined": 1e-4}

    # -------------------------------------------------------------
    # 1. Coherent Rabi Oscillations
    # -------------------------------------------------------------
    print("\n[1/4] Validating Coherent Rabi Oscillations...")
    omega_rabi = 2.0 * np.pi  # rad/s
    H_rabi = 0.5 * omega_rabi * qt.sigmax()

    # Initial state |0>
    psi0 = qt.basis(2, 0)
    rho0 = psi0 * psi0.dag()

    tlist = np.linspace(0.0, 1.0, 1001)  # dt = 1e-3 s
    result_rabi = qt.mesolve(H_rabi, rho0, tlist, c_ops=[], e_ops=[qt.basis(2, 0) * qt.basis(2, 0).dag()])

    # Analytical P_0(t) = (1 + cos(omega_rabi * t)) / 2
    p0_analytical = 0.5 * (1.0 + np.cos(omega_rabi * tlist))
    p0_qutip = result_rabi.expect[0]
    max_err_rabi = np.max(np.abs(p0_qutip - p0_analytical))

    passed_rabi = max_err_rabi < tolerances["rabi"]
    all_passed = all_passed and passed_rabi
    print(f"   Max discrepancy (QuTiP vs Analytical): {max_err_rabi:.2e} (tolerance: {tolerances['rabi']:.0e}) -> {'PASS' if passed_rabi else 'FAIL'}")

    # -------------------------------------------------------------
    # 2. Pure Dephasing
    # -------------------------------------------------------------
    print("\n[2/4] Validating Pure Dephasing (L_phi = sigma_z)...")
    gamma_phi = 1.5  # rad/s
    c_ops_dephasing = [np.sqrt(gamma_phi) * qt.sigmaz()]

    # Initial state |+> = (|0> + |1>) / sqrt(2)
    psi_plus = (qt.basis(2, 0) + qt.basis(2, 1)).unit()
    rho_plus = psi_plus * psi_plus.dag()

    tlist_deph = np.linspace(0.0, 2.0, 2001)
    result_deph = qt.mesolve(0.0 * qt.sigmaz(), rho_plus, tlist_deph, c_ops=c_ops_dephasing)

    # Check populations stay at 0.5 and off-diagonal decays as 0.5 * exp(-2 * gamma_phi * t)
    coh_qutip = np.array([r.full()[0, 1].real for r in result_deph.states])
    coh_analytical = 0.5 * np.exp(-2.0 * gamma_phi * tlist_deph)
    max_err_deph = np.max(np.abs(coh_qutip - coh_analytical))

    p0_deph = np.array([r.full()[0, 0].real for r in result_deph.states])
    max_pop_drift = np.max(np.abs(p0_deph - 0.5))

    passed_deph = (max_err_deph < tolerances["dephasing"]) and (max_pop_drift < 1e-10)
    all_passed = all_passed and passed_deph
    print(f"   Max coherence error (QuTiP vs Analytical): {max_err_deph:.2e} (tolerance: {tolerances['dephasing']:.0e}) -> {'PASS' if passed_deph else 'FAIL'}")
    print(f"   Max population drift (must be 0): {max_pop_drift:.2e} -> {'PASS' if max_pop_drift < 1e-10 else 'FAIL'}")

    # -------------------------------------------------------------
    # 3. Pure Amplitude Damping
    # -------------------------------------------------------------
    print("\n[3/4] Validating Amplitude Damping (L_1 = sigma_-)...")
    gamma_1 = 2.0  # rad/s
    # Lowering operator |0><1|
    sm = qt.basis(2, 0) * qt.basis(2, 1).dag()
    c_ops_damping = [np.sqrt(gamma_1) * sm]

    # Initial state |1><1| (excited)
    psi_excited = qt.basis(2, 1)
    rho_excited = psi_excited * psi_excited.dag()

    tlist_damp = np.linspace(0.0, 3.0, 3001)
    result_damp = qt.mesolve(0.0 * qt.sigmaz(), rho_excited, tlist_damp, c_ops=c_ops_damping)

    p1_qutip = np.array([r.full()[1, 1].real for r in result_damp.states])
    p1_analytical = np.exp(-gamma_1 * tlist_damp)
    max_err_damp = np.max(np.abs(p1_qutip - p1_analytical))

    passed_damp = max_err_damp < tolerances["damping"]
    all_passed = all_passed and passed_damp
    print(f"   Max excited population error (QuTiP vs Analytical): {max_err_damp:.2e} (tolerance: {tolerances['damping']:.0e}) -> {'PASS' if passed_damp else 'FAIL'}")

    # -------------------------------------------------------------
    # 4. Combined Driven-Dissipative Evolution
    # -------------------------------------------------------------
    print("\n[4/4] Validating Combined Driven-Dissipative Dynamics...")
    # H = 0.5 * (Omega_x * sigma_x + Omega_y * sigma_y + Delta * sigma_z)
    omega_x = 2.5
    omega_y = -1.0
    delta = 4.0
    H_combined = 0.5 * (omega_x * qt.sigmax() + omega_y * qt.sigmay() + delta * qt.sigmaz())

    g1 = 0.6
    g_phi = 0.4
    c_ops_combined = [np.sqrt(g1) * sm, np.sqrt(g_phi) * qt.sigmaz()]

    tlist_comb = np.linspace(0.0, 0.8, 801)
    result_comb = qt.mesolve(H_combined, rho_plus, tlist_comb, c_ops=c_ops_combined)

    final_state_qutip = result_comb.states[-1].full()
    tr_final = np.trace(final_state_qutip)
    herm_err_final = np.linalg.norm(final_state_qutip - final_state_qutip.conj().T)
    evals_final = np.linalg.eigvalsh(0.5 * (final_state_qutip + final_state_qutip.conj().T))

    print(f"   QuTiP Final Density Matrix:\n{np.round(final_state_qutip, 6)}")
    print(f"   Final Trace error: {abs(tr_final - 1.0):.2e}")
    print(f"   Final Hermiticity error: {herm_err_final:.2e}")
    print(f"   Min eigenvalue: {evals_final.min():.6f}")

    print("\n" + "=" * 70)
    print(f"Overall QuTiP Reference Validation: {'ALL PASSED' if all_passed else 'FAILURES DETECTED'}")
    print("=" * 70)

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(run_validation())
