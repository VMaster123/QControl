#pragma once

#include <algorithm>
#include <cmath>
#include <string>

#include "qcontrol/numerical/linear_algebra.hpp"
#include "qcontrol/numerical/validation.hpp"

namespace qcontrol::quantum {

using numerical::Complex;
using numerical::Matrix2cd;
using numerical::PhysicalityTolerances;
using numerical::Real;

/// Physicality diagnostics. Ordinary construction and (later) integration
/// do not project an invalid matrix back onto the physical set.
struct PhysicalityReport {
  Real hermiticity_error = 0;
  Real trace_error = 0;
  Real min_eigenvalue = 0;
  bool hermiticity_ok = false;
  bool trace_ok = false;
  bool positivity_ok = false;

  [[nodiscard]] bool is_physical() const noexcept {
    return hermiticity_ok && trace_ok && positivity_ok;
  }
};

/// Two-level density matrix rho in C^{2x2}.
/// Stored as a dense Eigen matrix. No silent renormalization or Hermitianization.
class DensityMatrix2 {
 public:
  DensityMatrix2() : rho_(Matrix2cd::Zero()) {}

  explicit DensityMatrix2(Matrix2cd rho) : rho_(std::move(rho)) {}

  /// Computational ground |0><0|.
  static DensityMatrix2 ground() {
    Matrix2cd rho = Matrix2cd::Zero();
    rho(0, 0) = {1, 0};
    return DensityMatrix2{rho};
  }

  /// Computational excited |1><1|.
  static DensityMatrix2 excited() {
    Matrix2cd rho = Matrix2cd::Zero();
    rho(1, 1) = {1, 0};
    return DensityMatrix2{rho};
  }

  /// |+><+| with |+> = (|0> + |1>)/sqrt(2).
  static DensityMatrix2 plus() {
    Matrix2cd rho;
    rho << Complex{0.5, 0}, Complex{0.5, 0},
           Complex{0.5, 0}, Complex{0.5, 0};
    return DensityMatrix2{rho};
  }

  /// Completely mixed state I/2.
  static DensityMatrix2 maximally_mixed() {
    return DensityMatrix2{0.5 * Matrix2cd::Identity()};
  }

  [[nodiscard]] const Matrix2cd& matrix() const noexcept { return rho_; }
  [[nodiscard]] Matrix2cd& matrix() noexcept { return rho_; }

  [[nodiscard]] Complex trace() const { return rho_.trace(); }

  [[nodiscard]] Matrix2cd hermitian_part() const {
    return Real{0.5} * (rho_ + rho_.adjoint());
  }

  /// Tr(rho^2). For a physical state this lies in [0.5, 1] for a qubit.
  [[nodiscard]] Real purity() const {
    const Matrix2cd rho2 = rho_ * rho_;
    return rho2.trace().real();
  }

  [[nodiscard]] Real hermiticity_error() const {
    return (rho_ - rho_.adjoint()).norm();
  }

  [[nodiscard]] Real trace_error() const {
    return std::abs(trace() - Complex{1, 0});
  }

  /// Closed-form minimum eigenvalue of the 2x2 Hermitian part.
  /// For H = [[a, c], [c*, b]] with a,b real: lambda = (a+b - sqrt((a-b)^2 + 4|c|^2))/2.
  [[nodiscard]] Real min_hermitian_eigenvalue() const {
    const Matrix2cd herm = hermitian_part();
    const Real a = herm(0, 0).real();
    const Real b = herm(1, 1).real();
    const Complex c = herm(0, 1);
    const Real disc = (a - b) * (a - b) + Real{4} * std::norm(c);
    const Real spread = std::sqrt(std::max(disc, Real{0}));
    return Real{0.5} * (a + b - spread);
  }

  [[nodiscard]] PhysicalityReport physicality(
      const PhysicalityTolerances& tol = {}) const {
    PhysicalityReport report;
    report.hermiticity_error = hermiticity_error();
    report.trace_error = trace_error();
    report.min_eigenvalue = min_hermitian_eigenvalue();
    report.hermiticity_ok = report.hermiticity_error <= tol.hermiticity;
    report.trace_ok = report.trace_error <= tol.trace;
    report.positivity_ok = report.min_eigenvalue >= tol.min_eigenvalue;
    return report;
  }

  [[nodiscard]] std::string physicality_summary(
      const PhysicalityTolerances& tol = {}) const {
    const PhysicalityReport r = physicality(tol);
    return "hermiticity_error=" + std::to_string(r.hermiticity_error) +
           " trace_error=" + std::to_string(r.trace_error) +
           " min_eigenvalue=" + std::to_string(r.min_eigenvalue) +
           " physical=" + std::string(r.is_physical() ? "true" : "false");
  }

 private:
  Matrix2cd rho_;
};

}  // namespace qcontrol::quantum
