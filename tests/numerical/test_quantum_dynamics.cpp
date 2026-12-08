#include <gtest/gtest.h>

#include <cmath>
#include <numbers>

#include "qcontrol/quantum/density_matrix.hpp"
#include "qcontrol/quantum/fidelity.hpp"
#include "qcontrol/quantum/hamiltonian.hpp"
#include "qcontrol/quantum/lindblad.hpp"
#include "qcontrol/quantum/propagator.hpp"

namespace qcontrol::quantum {

TEST(QuantumDynamics, ClosedSystemRabiOscillationsAnalyticalMatch) {
  // Driven resonant TLS: H = 0.5 * Omega_x * sigma_x (Delta = 0)
  // Rabi frequency Omega_x = 2 * pi rad/s.
  // Initial state |0><0| = [[1, 0], [0, 0]].
  // Analytical population of |0>: P_0(t) = cos^2(Omega_x * t / 2) = (1 + cos(Omega_x * t)) / 2.
  // At t = 0.5 s: a pi-pulse inverts population completely into |1><1|.
  const Real omega_rabi = 2.0 * std::numbers::pi;
  const QuantumControl u_q{.omega_x = omega_rabi, .omega_y = 0.0};
  const HamiltonianParameters h_params{.delta_0 = 0.0, .kappa = 0.0};
  const DecoherenceRates loss_free{};

  QuantumSimulator sim(h_params, loss_free);

  const DensityMatrix2 rho0 = DensityMatrix2::ground();
  const Real t_final = 1.0;
  const Real dt = 1e-3;

  const QuantumTrajectory traj = sim.evolve_trajectory(rho0, 0.0, t_final, dt, u_q);

  // 1. Verify every step along the trajectory remained physical
  EXPECT_TRUE(traj.diagnostics.all_steps_physical);
  EXPECT_LT(traj.diagnostics.max_hermiticity_error, 1e-12);
  EXPECT_LT(traj.diagnostics.max_trace_error, 1e-12);
  EXPECT_GE(traj.diagnostics.min_eigenvalue, -1e-12);

  // 2. Compare against analytical Rabi formula across steps
  for (const auto& step : traj.steps) {
    const Real t = step.time;
    const Real expected_p0 = 0.5 * (1.0 + std::cos(omega_rabi * t));
    const Real actual_p0 = step.state.matrix()(0, 0).real();
    EXPECT_NEAR(actual_p0, expected_p0, 1e-4);
  }

  // 3. At half-period t = 0.5 s (index 500), fidelity with excited state |1><1| should be ~ 1.0
  const auto& step_mid = traj.steps[500];
  EXPECT_NEAR(step_mid.time, 0.5, 1e-12);
  EXPECT_NEAR(step_mid.state.matrix()(1, 1).real(), 1.0, 1e-4);
  EXPECT_NEAR(pure_state_fidelity(step_mid.state, DensityMatrix2::excited()), 1.0, 1e-4);

  // 4. At full period t = 1.0 s, state returns to |0><0|
  EXPECT_NEAR(pure_state_fidelity(traj.final_state(), DensityMatrix2::ground()), 1.0, 1e-4);
}

TEST(QuantumDynamics, PureDephasingAnalyticalExponentialDecay) {
  // Pure dephasing with L_phi = sigma_z and rate gamma_phi.
  // Locked formula: off-diagonal coherence decays as exp(-2 * gamma_phi * t).
  // Populations (diagonal elements) must remain strictly constant.
  const Real gamma_phi = 1.5;
  const DecoherenceRates rates{.gamma_1 = 0.0, .gamma_dephasing = gamma_phi};
  const HamiltonianParameters h_zero{.delta_0 = 0.0, .kappa = 0.0};

  QuantumSimulator sim(h_zero, rates);

  // Initial state |+><+|
  const DensityMatrix2 rho0 = DensityMatrix2::plus();
  const Real t_final = 2.0;
  const Real dt = 1e-3;

  const QuantumTrajectory traj = sim.evolve_trajectory(rho0, 0.0, t_final, dt);

  EXPECT_TRUE(traj.diagnostics.all_steps_physical);

  for (const auto& step : traj.steps) {
    const Real t = step.time;
    // Populations remain 0.5
    EXPECT_NEAR(step.state.matrix()(0, 0).real(), 0.5, 1e-10);
    EXPECT_NEAR(step.state.matrix()(1, 1).real(), 0.5, 1e-10);

    // Coherences decay as 0.5 * exp(-2 * gamma_phi * t)
    const Real expected_coh = 0.5 * std::exp(-2.0 * gamma_phi * t);
    const Real actual_coh = step.state.matrix()(0, 1).real();
    EXPECT_NEAR(actual_coh, expected_coh, 1e-5);
  }

  // At long times, state approaches maximally mixed state I/2
  const DensityMatrix2 final_rho = traj.final_state();
  EXPECT_NEAR(final_rho.purity(), 0.5, 1e-3);
  EXPECT_NEAR(state_fidelity(final_rho, DensityMatrix2::maximally_mixed()), 1.0, 1e-3);
}

TEST(QuantumDynamics, AmplitudeDampingAnalyticalDecayToGround) {
  // Pure amplitude damping with L_1 = sigma_- and rate gamma_1.
  // Initial state |1><1| (excited state).
  // Population of |1> decays as exp(-gamma_1 * t).
  // Population of |0> increases as 1 - exp(-gamma_1 * t).
  // Total trace must remain 1.
  const Real gamma_1 = 2.0;
  const DecoherenceRates rates{.gamma_1 = gamma_1, .gamma_dephasing = 0.0};
  const HamiltonianParameters h_zero{.delta_0 = 0.0, .kappa = 0.0};

  QuantumSimulator sim(h_zero, rates);

  const DensityMatrix2 rho0 = DensityMatrix2::excited();
  const Real t_final = 3.0;
  const Real dt = 1e-3;

  const QuantumTrajectory traj = sim.evolve_trajectory(rho0, 0.0, t_final, dt);

  EXPECT_TRUE(traj.diagnostics.all_steps_physical);
  EXPECT_LT(traj.diagnostics.max_trace_error, 1e-12);

  for (const auto& step : traj.steps) {
    const Real t = step.time;
    const Real expected_p1 = std::exp(-gamma_1 * t);
    const Real expected_p0 = 1.0 - expected_p1;

    EXPECT_NEAR(step.state.matrix()(1, 1).real(), expected_p1, 1e-4);
    EXPECT_NEAR(step.state.matrix()(0, 0).real(), expected_p0, 1e-4);
  }

  // As t -> infty, fidelity with ground state approaches 1.0
  EXPECT_GT(pure_state_fidelity(traj.final_state(), DensityMatrix2::ground()), 0.997);
}

TEST(QuantumDynamics, MatrixExponentialAgreesWithRK4Integration) {
  // Under constant H and decoherence, the exact propagator is exp(L * t).
  // We compare RK4 integration with matrix exponential propagation.
  const HamiltonianParameters h_params{.delta_0 = 4.0, .kappa = 0.0};
  const DecoherenceRates rates{.gamma_1 = 0.6, .gamma_dephasing = 0.4};
  const QuantumControl u_q{.omega_x = 2.5, .omega_y = -1.0};

  QuantumSimulator sim(h_params, rates);

  const DensityMatrix2 rho0 = DensityMatrix2::plus();
  const Real t_total = 0.8;

  // 1. RK4 integration with fine step size
  const Real dt_rk4 = 1e-4;
  const DensityMatrix2 rho_rk4 = sim.evolve(rho0, 0.0, t_total, dt_rk4, u_q);

  // 2. Direct single-step matrix exponential propagation
  const DensityMatrix2 rho_exact = sim.step_superoperator(rho0, u_q, 0.0, t_total);

  // Both methods should agree to high precision (error dominated by dt^4)
  const Real diff_norm = (rho_rk4.matrix() - rho_exact.matrix()).norm();
  EXPECT_LT(diff_norm, 1e-8);
  EXPECT_NEAR(state_fidelity(rho_rk4, rho_exact), 1.0, 1e-8);
}

TEST(QuantumDynamics, TimeDependentPulseEvolutionPreservesPhysicality) {
  // Drive system with a smooth Gaussian pulse: Omega_x(t) = A * exp(-(t - t0)^2 / (2 * sigma^2))
  const HamiltonianParameters h_params{.delta_0 = 1.0, .kappa = 0.0};
  const DecoherenceRates rates{.gamma_1 = 0.2, .gamma_dephasing = 0.1};

  QuantumSimulator sim(h_params, rates);

  auto gaussian_pulse = [](Real t) -> QuantumControl {
    const Real amplitude = 6.0;
    const Real t_center = 0.5;
    const Real width = 0.15;
    const Real pulse = amplitude * std::exp(-std::pow((t - t_center) / width, 2));
    return QuantumControl{.omega_x = pulse, .omega_y = 0.0};
  };

  auto static_angle = [](Real) { return 0.0; };

  const DensityMatrix2 rho0 = DensityMatrix2::ground();
  const QuantumTrajectory traj = sim.evolve_trajectory(
      rho0, 0.0, 1.0, 1e-3, gaussian_pulse, static_angle);

  EXPECT_TRUE(traj.diagnostics.all_steps_physical);
  EXPECT_LT(traj.diagnostics.max_hermiticity_error, 1e-12);
  EXPECT_LT(traj.diagnostics.max_trace_error, 1e-12);
  EXPECT_GE(traj.diagnostics.min_eigenvalue, -1e-12);
}

TEST(QuantumDynamics, ClassicalPendulumCouplingModulatesDynamics) {
  // Compare trajectory with kappa = 0 (decoupled) vs kappa = 5.0 (coupled)
  const HamiltonianParameters h_decoupled{.delta_0 = 2.0, .kappa = 0.0};
  const HamiltonianParameters h_coupled{.delta_0 = 2.0, .kappa = 5.0};
  const DecoherenceRates rates{.gamma_1 = 0.1, .gamma_dephasing = 0.05};
  const QuantumControl u_q{.omega_x = 1.0, .omega_y = 0.0};

  QuantumSimulator sim_decoupled(h_decoupled, rates);
  QuantumSimulator sim_coupled(h_coupled, rates);

  const DensityMatrix2 rho0 = DensityMatrix2::ground();
  const Real theta_fixed = 0.5 * std::numbers::pi;  // sin(theta) = 1.0, max coupling shift

  const DensityMatrix2 state_decoupled = sim_decoupled.evolve(rho0, 0.0, 0.5, 1e-3, u_q, theta_fixed);
  const DensityMatrix2 state_coupled = sim_coupled.evolve(rho0, 0.0, 0.5, 1e-3, u_q, theta_fixed);

  // States must differ significantly because detuning changed from 2.0 to 7.0
  const Real dist = trace_distance(state_decoupled, state_coupled);
  EXPECT_GT(dist, 0.05);

  // But if theta = 0, sin(theta) = 0, so coupling has no effect!
  const DensityMatrix2 state_coupled_zero_theta = sim_coupled.evolve(rho0, 0.0, 0.5, 1e-3, u_q, 0.0);
  const Real dist_zero = trace_distance(state_decoupled, state_coupled_zero_theta);
  EXPECT_LT(dist_zero, 1e-10);
}

TEST(QuantumDynamics, ExplicitProjectionRepairsInvalidMatrix) {
  // Create an intentionally non-physical matrix:
  // 1. Non-Hermitian
  // 2. Trace != 1
  // 3. Negative eigenvalue
  Matrix2cd bad_mat;
  bad_mat << Complex{1.5, 0.2}, Complex{0.8, -0.4},
             Complex{0.2, 0.6}, Complex{-0.3, -0.1};

  DensityMatrix2 bad_dm(bad_mat);
  EXPECT_FALSE(bad_dm.physicality().is_physical());

  // Explicitly call project_to_physical
  const DensityMatrix2 repaired = project_to_physical(bad_dm);

  // Repaired state MUST now be physical
  const PhysicalityReport rep = repaired.physicality();
  EXPECT_TRUE(rep.is_physical());
  EXPECT_LT(rep.hermiticity_error, 1e-14);
  EXPECT_LT(rep.trace_error, 1e-14);
  EXPECT_GE(rep.min_eigenvalue, 0.0);
}

}  // namespace qcontrol::quantum
