#include "qcontrol/quantum/propagator.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <Eigen/Eigenvalues>

namespace qcontrol::quantum {

QuantumSimulator::QuantumSimulator(
    HamiltonianParameters hamiltonian_params,
    DecoherenceRates decoherence_rates,
    PhysicalityTolerances tolerances)
    : hamiltonian_params_(std::move(hamiltonian_params)),
      decoherence_rates_(std::move(decoherence_rates)),
      tolerances_(tolerances) {
  hamiltonian_params_.validate();
  decoherence_rates_.validate();
}

Matrix2cd QuantumSimulator::compute_rhs(
    const Matrix2cd& rho,
    const QuantumControl& u_q,
    Real theta) const noexcept {
  const Matrix2cd H = compute_hamiltonian(hamiltonian_params_, theta, u_q);
  return lindblad_rhs(H, rho, decoherence_rates_);
}

DensityMatrix2 QuantumSimulator::evolve(
    const DensityMatrix2& rho0,
    Real t0,
    Real t1,
    Real dt,
    const QuantumControl& u_q,
    Real theta) const {
  const QuantumTrajectory traj = evolve_trajectory(rho0, t0, t1, dt, u_q, theta);
  return traj.final_state();
}

QuantumTrajectory QuantumSimulator::evolve_trajectory(
    const DensityMatrix2& rho0,
    Real t0,
    Real t1,
    Real dt,
    const QuantumControl& u_q,
    Real theta) const {
  auto u_q_func = [&u_q](Real) { return u_q; };
  auto theta_func = [theta](Real) { return theta; };
  return evolve_trajectory(rho0, t0, t1, dt, u_q_func, theta_func);
}

QuantumTrajectory QuantumSimulator::evolve_trajectory(
    const DensityMatrix2& rho0,
    Real t0,
    Real t1,
    Real dt,
    const TimeDependentControl& u_q_func,
    const TimeDependentAngle& theta_func) const {
  if (dt <= 0.0) {
    throw std::invalid_argument("Simulation step size dt must be strictly positive");
  }

  QuantumTrajectory traj;
  QuantumTrajectoryDiagnostics& diag = traj.diagnostics;
  diag.min_eigenvalue = 1.0;

  auto record_step = [&](Real t, const Matrix2cd& mat) {
    DensityMatrix2 dm{mat};
    const PhysicalityReport rep = dm.physicality(tolerances_);

    diag.max_hermiticity_error = std::max(diag.max_hermiticity_error, rep.hermiticity_error);
    diag.max_trace_error = std::max(diag.max_trace_error, rep.trace_error);
    diag.min_eigenvalue = std::min(diag.min_eigenvalue, rep.min_eigenvalue);

    if (!rep.is_physical()) {
      diag.all_steps_physical = false;
      diag.violations_count++;
    }
    diag.step_count++;

    traj.steps.push_back(QuantumTrajectoryStep{t, std::move(dm), rep});
  };

  record_step(t0, rho0.matrix());

  if (t1 <= t0) {
    return traj;
  }

  Matrix2cd current_y = rho0.matrix();
  Real current_t = t0;

  auto rhs = [&](Real t, const Matrix2cd& y) -> Matrix2cd {
    const QuantumControl u = u_q_func ? u_q_func(t) : QuantumControl{};
    const Real th = theta_func ? theta_func(t) : 0.0;
    return compute_rhs(y, u, th);
  };

  while (current_t < t1) {
    const Real h = std::min(dt, t1 - current_t);
    current_y = numerical::rk4_step(rhs, current_t, current_y, h);
    current_t += h;
    record_step(current_t, current_y);
  }

  return traj;
}

DensityMatrix2 QuantumSimulator::step_superoperator(
    const DensityMatrix2& rho,
    const QuantumControl& u_q,
    Real theta,
    Real dt) const {
  const Matrix2cd H = compute_hamiltonian(hamiltonian_params_, theta, u_q);
  const Matrix4cd L = liouvillian_superoperator(H, decoherence_rates_);
  return DensityMatrix2{propagate_superoperator(rho.matrix(), L, dt)};
}

DensityMatrix2 project_to_physical(const DensityMatrix2& rho) {
  // 1. Enforce exact Hermiticity
  const Matrix2cd herm = 0.5 * (rho.matrix() + rho.matrix().adjoint());

  // 2. Eigen-decomposition
  const Eigen::SelfAdjointEigenSolver<Matrix2cd> solver(herm);
  const auto& eigvals = solver.eigenvalues();
  const auto& eigvecs = solver.eigenvectors();

  // 3. Clamp eigenvalues to >= 0
  Real l0 = std::max(Real{0.0}, eigvals(0));
  Real l1 = std::max(Real{0.0}, eigvals(1));
  const Real sum = l0 + l1;

  if (sum <= 0.0) {
    // If all eigenvalues were <= 0, fall back to maximally mixed
    l0 = 0.5;
    l1 = 0.5;
  } else {
    // Normalize sum to 1
    l0 /= sum;
    l1 /= sum;
  }

  // 4. Reconstruct: V * diag(evals) * V^dagger
  Eigen::Vector2d clamped_evals;
  clamped_evals << l0, l1;
  const Matrix2cd proj = eigvecs * clamped_evals.cast<Complex>().asDiagonal() * eigvecs.adjoint();
  return DensityMatrix2{proj};
}

}  // namespace qcontrol::quantum
