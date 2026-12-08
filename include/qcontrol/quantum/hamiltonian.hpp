#pragma once

#include <stdexcept>

#include "qcontrol/numerical/linear_algebra.hpp"
#include "qcontrol/quantum/pauli.hpp"

namespace qcontrol::quantum {

using numerical::Matrix2cd;
using numerical::Real;

/// Configuration for the two-level Hamiltonian:
///   H(theta, u_q) = (hbar / 2) * [ Omega_x(t) * sigma_x + Omega_y(t) * sigma_y + Delta(theta) * sigma_z ]
/// with hbar = 1.
/// Detuning:
///   Delta(theta) = delta_0 + kappa * sin(theta)
struct HamiltonianParameters {
  Real delta_0 = 0.0;  // Nominal detuning Delta_0 (rad/s)
  Real kappa = 0.0;    // Quantum-classical coupling strength (rad/s)

  [[nodiscard]] bool is_valid() const noexcept;
  void validate() const;
};

/// Two-quadrature quantum control input u_q(t) = [Omega_x(t), Omega_y(t)]^T.
struct QuantumControl {
  Real omega_x = 0.0;  // First control quadrature (rad/s)
  Real omega_y = 0.0;  // Second control quadrature (rad/s)

  [[nodiscard]] numerical::Vector2d vector() const {
    numerical::Vector2d u;
    u << omega_x, omega_y;
    return u;
  }

  static QuantumControl from_vector(const numerical::Vector2d& u) {
    return QuantumControl{u(0), u(1)};
  }
};

/// Computes the effective detuning Delta(theta) = delta_0 + kappa * sin(theta).
[[nodiscard]] Real compute_detuning(const HamiltonianParameters& params, Real theta) noexcept;

/// Computes the Hamiltonian matrix H(theta, u_q) in rad/s (hbar = 1).
[[nodiscard]] Matrix2cd compute_hamiltonian(
    const HamiltonianParameters& params,
    Real theta,
    const QuantumControl& u_q) noexcept;

/// Overload when detuning Delta is directly specified (e.g., decoupled quantum dynamics).
[[nodiscard]] Matrix2cd compute_hamiltonian(
    Real delta,
    const QuantumControl& u_q) noexcept;

}  // namespace qcontrol::quantum
