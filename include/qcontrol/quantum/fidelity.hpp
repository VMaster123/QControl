#pragma once

#include "qcontrol/numerical/linear_algebra.hpp"
#include "qcontrol/quantum/density_matrix.hpp"

namespace qcontrol::quantum {

using numerical::Real;

/// Evaluates pure-target state fidelity:
///   F(rho, rho*) = Tr(rho * rho*)
/// Precondition: pure_target should represent a rank-1 projector (purity close to 1).
/// Throws std::invalid_argument if pure_target purity is below the specified purity tolerance.
[[nodiscard]] Real pure_state_fidelity(
    const DensityMatrix2& rho,
    const DensityMatrix2& pure_target,
    Real purity_tol = 1e-4);

/// Evaluates general quantum state fidelity between two arbitrary 2x2 density matrices
/// using the exact Uhlmann fidelity formula for qubits:
///   F(rho, sigma) = (Tr sqrt(sqrt(rho) * sigma * sqrt(rho)))^2
///                 = Tr(rho * sigma) + 2 * sqrt(det(rho) * det(sigma))
/// Properties:
/// - Symmetric: F(rho, sigma) == F(sigma, rho)
/// - Range: [0, 1] for physical density matrices
/// - If either state is pure, smoothly reduces to Tr(rho * sigma)
[[nodiscard]] Real state_fidelity(
    const DensityMatrix2& rho,
    const DensityMatrix2& sigma) noexcept;

/// Evaluates trace distance D(rho, sigma) = 0.5 * Tr|rho - sigma| = 0.5 * ||rho - sigma||_1.
/// Range: [0, 1].
/// D = 0 if and only if rho == sigma.
/// D = 1 for orthogonal states.
[[nodiscard]] Real trace_distance(
    const DensityMatrix2& rho,
    const DensityMatrix2& sigma) noexcept;

/// Evaluates state purity Tr(rho^2).
[[nodiscard]] inline Real state_purity(const DensityMatrix2& rho) noexcept {
  return rho.purity();
}

}  // namespace qcontrol::quantum
