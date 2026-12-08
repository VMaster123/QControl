#pragma once

#include <functional>
#include <vector>

#include "qcontrol/numerical/integrator.hpp"
#include "qcontrol/numerical/validation.hpp"
#include "qcontrol/quantum/density_matrix.hpp"
#include "qcontrol/quantum/hamiltonian.hpp"
#include "qcontrol/quantum/lindblad.hpp"

namespace qcontrol::quantum {

using numerical::PhysicalityTolerances;
using numerical::Real;

/// Record of state, time, and physicality diagnostics at an integration step.
struct QuantumTrajectoryStep {
  Real time = 0.0;
  DensityMatrix2 state;
  PhysicalityReport physicality;
};

/// Summary diagnostic of a complete quantum trajectory.
struct QuantumTrajectoryDiagnostics {
  Real max_hermiticity_error = 0.0;
  Real max_trace_error = 0.0;
  Real min_eigenvalue = 0.0;
  bool all_steps_physical = true;
  size_t step_count = 0;
  size_t violations_count = 0;
};

/// Complete record of simulated quantum trajectory.
struct QuantumTrajectory {
  std::vector<QuantumTrajectoryStep> steps;
  QuantumTrajectoryDiagnostics diagnostics;

  [[nodiscard]] const DensityMatrix2& final_state() const {
    return steps.back().state;
  }
};

/// Time-dependent control callback: u_q(t) = [Omega_x(t), Omega_y(t)]^T.
using TimeDependentControl = std::function<QuantumControl(Real t)>;

/// Time-dependent angle callback: theta(t).
using TimeDependentAngle = std::function<Real(Real t)>;

/// Research-grade quantum simulator for a two-level system under open (GKLS) or closed dynamics.
/// Features:
/// - RK4 numerical ODE integration with step-by-step physicality validation
/// - Exact superoperator matrix exponential propagation for piecewise-constant controls
/// - Physicality tracking: never silently repairs density matrices during ordinary integration
/// - Support for static or time-varying control pulses and pendulum coupling angles
class QuantumSimulator {
 public:
  QuantumSimulator(
      HamiltonianParameters hamiltonian_params = {},
      DecoherenceRates decoherence_rates = {},
      PhysicalityTolerances tolerances = {});

  [[nodiscard]] const HamiltonianParameters& hamiltonian_parameters() const noexcept {
    return hamiltonian_params_;
  }
  void set_hamiltonian_parameters(HamiltonianParameters params) {
    hamiltonian_params_ = params;
  }

  [[nodiscard]] const DecoherenceRates& decoherence_rates() const noexcept {
    return decoherence_rates_;
  }
  void set_decoherence_rates(DecoherenceRates rates) {
    rates.validate();
    decoherence_rates_ = rates;
  }

  [[nodiscard]] const PhysicalityTolerances& tolerances() const noexcept {
    return tolerances_;
  }
  void set_tolerances(PhysicalityTolerances tol) noexcept {
    tolerances_ = tol;
  }

  /// Evaluates Lindblad RHS d(rho)/dt at time t with given control and angle.
  [[nodiscard]] Matrix2cd compute_rhs(
      const Matrix2cd& rho,
      const QuantumControl& u_q,
      Real theta) const noexcept;

  /// Simulates evolution with static control and fixed pendulum angle theta.
  /// Returns the final state.
  [[nodiscard]] DensityMatrix2 evolve(
      const DensityMatrix2& rho0,
      Real t0,
      Real t1,
      Real dt,
      const QuantumControl& u_q = {},
      Real theta = 0.0) const;

  /// Simulates evolution with static control and records the full trajectory with diagnostics.
  [[nodiscard]] QuantumTrajectory evolve_trajectory(
      const DensityMatrix2& rho0,
      Real t0,
      Real t1,
      Real dt,
      const QuantumControl& u_q = {},
      Real theta = 0.0) const;

  /// Simulates evolution with time-dependent quantum controls and/or pendulum trajectory.
  [[nodiscard]] QuantumTrajectory evolve_trajectory(
      const DensityMatrix2& rho0,
      Real t0,
      Real t1,
      Real dt,
      const TimeDependentControl& u_q_func,
      const TimeDependentAngle& theta_func) const;

  /// Single-interval exact propagation using matrix exponential of Liouvillian superoperator:
  ///   rho(t + dt) = unvec( exp(L * dt) * vec(rho(t)) )
  /// Applicable when control and detuning are constant over the interval [t, t + dt].
  [[nodiscard]] DensityMatrix2 step_superoperator(
      const DensityMatrix2& rho,
      const QuantumControl& u_q,
      Real theta,
      Real dt) const;

 private:
  HamiltonianParameters hamiltonian_params_;
  DecoherenceRates decoherence_rates_;
  PhysicalityTolerances tolerances_;
};

/// Explicit, opt-in numerical repair/projection of a density matrix onto the physical set.
/// Steps:
/// 1. Symmetrize: rho_herm = 0.5 * (rho + rho^dagger).
/// 2. Diagonalize: find eigenvalues and eigenvectors of rho_herm.
/// 3. Clamp eigenvalues to >= 0 and renormalize sum to 1.
/// 4. Reconstruct: rho_proj = V * diag(evals) * V^dagger.
/// This function is NEVER invoked automatically during integration.
[[nodiscard]] DensityMatrix2 project_to_physical(const DensityMatrix2& rho);

}  // namespace qcontrol::quantum
