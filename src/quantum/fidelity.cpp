#include "qcontrol/quantum/fidelity.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <Eigen/Eigenvalues>

namespace qcontrol::quantum {

Real pure_state_fidelity(
    const DensityMatrix2& rho,
    const DensityMatrix2& pure_target,
    Real purity_tol) {
  const Real target_purity = pure_target.purity();
  if (std::abs(target_purity - 1.0) > purity_tol) {
    throw std::invalid_argument(
        "pure_state_fidelity called with non-pure target state (purity = " +
        std::to_string(target_purity) + ", expected ~ 1.0). Use state_fidelity() instead.");
  }

  const Complex tr = (rho.matrix() * pure_target.matrix()).trace();
  return std::clamp(tr.real(), Real{0.0}, Real{1.0});
}

Real state_fidelity(
    const DensityMatrix2& rho,
    const DensityMatrix2& sigma) noexcept {
  // Uhlmann fidelity for qubits:
  // F(rho, sigma) = Tr(rho * sigma) + 2 * sqrt(det(rho) * det(sigma))
  const Real tr_prod = (rho.matrix() * sigma.matrix()).trace().real();
  const Real det_rho = std::max(Real{0.0}, rho.matrix().determinant().real());
  const Real det_sigma = std::max(Real{0.0}, sigma.matrix().determinant().real());

  const Real f = tr_prod + 2.0 * std::sqrt(det_rho * det_sigma);
  return std::clamp(f, Real{0.0}, Real{1.0});
}

Real trace_distance(
    const DensityMatrix2& rho,
    const DensityMatrix2& sigma) noexcept {
  // D(rho, sigma) = 0.5 * Tr|rho - sigma|
  // For the Hermitian difference Delta = 0.5 * ((rho - sigma) + (rho - sigma)^dagger):
  const Matrix2cd diff = rho.matrix() - sigma.matrix();
  const Matrix2cd herm_diff = 0.5 * (diff + diff.adjoint());

  // Compute eigenvalues of herm_diff
  const Eigen::SelfAdjointEigenSolver<Matrix2cd> solver(herm_diff);
  const auto& evals = solver.eigenvalues();

  const Real sum_abs = std::abs(evals(0)) + std::abs(evals(1));
  return std::clamp(0.5 * sum_abs, Real{0.0}, Real{1.0});
}

}  // namespace qcontrol::quantum
