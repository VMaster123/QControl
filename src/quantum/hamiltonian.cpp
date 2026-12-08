#include "qcontrol/quantum/hamiltonian.hpp"

#include <cmath>
#include <stdexcept>

namespace qcontrol::quantum {

bool HamiltonianParameters::is_valid() const noexcept {
  return std::isfinite(delta_0) && std::isfinite(kappa);
}

void HamiltonianParameters::validate() const {
  if (!std::isfinite(delta_0)) {
    throw std::invalid_argument("Nominal detuning delta_0 must be finite");
  }
  if (!std::isfinite(kappa)) {
    throw std::invalid_argument("Coupling coefficient kappa must be finite");
  }
}

Real compute_detuning(const HamiltonianParameters& params, Real theta) noexcept {
  return params.delta_0 + params.kappa * std::sin(theta);
}

Matrix2cd compute_hamiltonian(
    const HamiltonianParameters& params,
    Real theta,
    const QuantumControl& u_q) noexcept {
  const Real delta = compute_detuning(params, theta);
  return compute_hamiltonian(delta, u_q);
}

Matrix2cd compute_hamiltonian(
    Real delta,
    const QuantumControl& u_q) noexcept {
  // H = (hbar/2) * [Omega_x * sigma_x + Omega_y * sigma_y + Delta * sigma_z]
  // With hbar = 1:
  // H = 0.5 * [[Delta, Omega_x - i*Omega_y],
  //            [Omega_x + i*Omega_y, -Delta]]
  Matrix2cd h;
  const Complex off_diag{u_q.omega_x, u_q.omega_y};  // H_21 = 0.5*(Omega_x + i*Omega_y)
  const Complex off_diag_conj{u_q.omega_x, -u_q.omega_y};
  h << Complex{0.5 * delta, 0.0}, 0.5 * off_diag_conj,
       0.5 * off_diag, Complex{-0.5 * delta, 0.0};
  return h;
}

}  // namespace qcontrol::quantum
