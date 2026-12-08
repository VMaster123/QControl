#pragma once

#include <vector>

#include "qcontrol/numerical/linear_algebra.hpp"
#include "qcontrol/quantum/pauli.hpp"

namespace qcontrol::quantum {

using numerical::Complex;
using numerical::Matrix2cd;
using numerical::Real;

/// 4-dimensional complex types for Liouville-space representations.
using Vector4cd = Eigen::Vector<Complex, 4>;
using Matrix4cd = Eigen::Matrix<Complex, 4, 4>;

/// Decoherence rates for standard two-level open quantum systems:
/// - gamma_1: Amplitude damping rate (rad/s), using L_1 = sigma_- = [[0, 1], [0, 0]].
///   Decays population from |1> to ground state |0>.
/// - gamma_dephasing: Pure dephasing rate (rad/s), using L_phi = sigma_z = [[1, 0], [0, -1]].
///   Causes off-diagonal coherences to decay as exp(-2 * gamma_dephasing * t).
struct DecoherenceRates {
  Real gamma_1 = 0.0;          // Amplitude damping rate >= 0 (rad/s)
  Real gamma_dephasing = 0.0;  // Pure dephasing rate >= 0 (rad/s)

  [[nodiscard]] bool is_valid() const noexcept;
  void validate() const;

  [[nodiscard]] bool is_lossless() const noexcept {
    return gamma_1 == 0.0 && gamma_dephasing == 0.0;
  }
};

/// Arbitrary custom Lindblad dissipator with jump operator L and rate gamma.
struct Dissipator {
  Real rate = 0.0;
  Matrix2cd operator_matrix = Matrix2cd::Zero();
};

/// Computes the coherent commutator contribution: -i [H, rho] = -i (H rho - rho H).
[[nodiscard]] Matrix2cd commutator_rhs(const Matrix2cd& H, const Matrix2cd& rho) noexcept;

/// Computes the Lindblad dissipator superoperator action:
///   D[L](rho) = L * rho * L^dagger - 0.5 * {L^dagger * L, rho}
/// with anticommutator {A, B} = A * B + B * A.
[[nodiscard]] Matrix2cd dissipator_action(const Matrix2cd& L, const Matrix2cd& rho) noexcept;

/// Computes the complete Lindblad RHS d(rho)/dt for standard amplitude damping and dephasing:
///   d(rho)/dt = -i [H, rho] + gamma_1 * D[sigma_-](rho) + gamma_dephasing * D[sigma_z](rho)
[[nodiscard]] Matrix2cd lindblad_rhs(
    const Matrix2cd& H,
    const Matrix2cd& rho,
    const DecoherenceRates& rates) noexcept;

/// Evaluates Lindblad RHS with custom dissipators.
[[nodiscard]] Matrix2cd lindblad_rhs(
    const Matrix2cd& H,
    const Matrix2cd& rho,
    const std::vector<Dissipator>& dissipators) noexcept;

/// Column-major vectorization of 2x2 matrix into 4x1 vector.
[[nodiscard]] Vector4cd vectorize(const Matrix2cd& rho) noexcept;

/// Inverse of vectorize: maps 4x1 vector back into 2x2 matrix.
[[nodiscard]] Matrix2cd unvectorize(const Vector4cd& vec) noexcept;

/// Computes the 4x4 Liouvillian superoperator matrix L in column-major basis such that:
///   vec(d(rho)/dt) = L * vec(rho)
[[nodiscard]] Matrix4cd liouvillian_superoperator(
    const Matrix2cd& H,
    const DecoherenceRates& rates) noexcept;

/// Computes the 4x4 Liouvillian superoperator with custom dissipators.
[[nodiscard]] Matrix4cd liouvillian_superoperator(
    const Matrix2cd& H,
    const std::vector<Dissipator>& dissipators) noexcept;

/// Computes propagation via matrix exponential: rho(t+dt) = unvec(exp(L * dt) * vec(rho(t)))
/// for piecewise-constant generator L.
[[nodiscard]] Matrix2cd propagate_superoperator(
    const Matrix2cd& rho,
    const Matrix4cd& L,
    Real dt);

}  // namespace qcontrol::quantum
