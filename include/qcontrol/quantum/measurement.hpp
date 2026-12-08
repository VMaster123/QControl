#pragma once

#include "qcontrol/numerical/linear_algebra.hpp"
#include "qcontrol/quantum/density_matrix.hpp"
#include "qcontrol/quantum/pauli.hpp"

namespace qcontrol::quantum {

using numerical::Matrix2cd;
using numerical::Real;

/// Model A measurement: expectation value y(t) = Tr(M * rho(t)) + nu(t).
/// Default measurement operator is M = sigma_z.
/// Operator M must be Hermitian (checked upon configuration).
class MeasurementModelA {
 public:
  /// Default constructor with M = sigma_z.
  MeasurementModelA();

  /// Explicit constructor with arbitrary Hermitian 2x2 observable M.
  /// Validates Hermiticity of M; throws std::invalid_argument if non-Hermitian.
  explicit MeasurementModelA(Matrix2cd m, Real hermiticity_tol = 1e-10);

  [[nodiscard]] const Matrix2cd& operator_matrix() const noexcept { return m_; }

  /// Computes the deterministic expectation value Tr(M * rho).
  [[nodiscard]] Real expectation_value(const Matrix2cd& rho) const;

  /// Convenience overload for DensityMatrix2.
  [[nodiscard]] Real expectation_value(const DensityMatrix2& state) const;

  /// Returns y(t) = Tr(M * rho) + noise.
  [[nodiscard]] Real measure(const DensityMatrix2& state, Real noise = 0.0) const;

 private:
  Matrix2cd m_;
};

}  // namespace qcontrol::quantum
