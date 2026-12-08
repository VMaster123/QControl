#include "qcontrol/classical/pendulum.hpp"

#include <cmath>
#include <stdexcept>

namespace qcontrol::classical {
namespace {

bool is_positive_finite(Real x) noexcept {
  return std::isfinite(x) && x > 0;
}

bool is_nonnegative_finite(Real x) noexcept {
  return std::isfinite(x) && x >= 0;
}

}  // namespace

bool PendulumParameters::is_valid() const noexcept {
  return is_positive_finite(mass) && is_positive_finite(gravity) &&
         is_positive_finite(length) && is_positive_finite(inertia) &&
         is_nonnegative_finite(damping);
}

void PendulumParameters::validate() const {
  if (!is_positive_finite(mass)) {
    throw std::invalid_argument("Pendulum mass must be finite and strictly positive");
  }
  if (!is_positive_finite(gravity)) {
    throw std::invalid_argument("Gravity must be finite and strictly positive");
  }
  if (!is_positive_finite(length)) {
    throw std::invalid_argument("Pendulum length must be finite and strictly positive");
  }
  if (!is_positive_finite(inertia)) {
    throw std::invalid_argument("Inertia J must be finite and strictly positive");
  }
  if (!is_nonnegative_finite(damping)) {
    throw std::invalid_argument("Damping b must be finite and nonnegative");
  }
}

}  // namespace qcontrol::classical
