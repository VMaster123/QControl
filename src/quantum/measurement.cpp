#include "qcontrol/quantum/measurement.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace qcontrol::quantum {

MeasurementModelA::MeasurementModelA() : m_(sigma_z()) {}

MeasurementModelA::MeasurementModelA(Matrix2cd m, Real hermiticity_tol)
    : m_(std::move(m)) {
  const Real err = (m_ - m_.adjoint()).norm();
  if (err > hermiticity_tol) {
    throw std::invalid_argument(
        "Measurement operator M must be Hermitian; hermiticity error = " +
        std::to_string(err));
  }
}

Real MeasurementModelA::expectation_value(const Matrix2cd& rho) const {
  // Tr(M * rho). For Hermitian M and physical rho, the trace is real.
  const Complex tr = (m_ * rho).trace();
  return tr.real();
}

Real MeasurementModelA::expectation_value(const DensityMatrix2& state) const {
  return expectation_value(state.matrix());
}

Real MeasurementModelA::measure(const DensityMatrix2& state, Real noise) const {
  return expectation_value(state) + noise;
}

}  // namespace qcontrol::quantum
