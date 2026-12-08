#pragma once

#include "qcontrol/numerical/linear_algebra.hpp"

namespace qcontrol::classical {

using numerical::Real;
using numerical::Vector2d;

/// Classical pendulum state x = [theta, omega]^T.
/// theta: angular displacement (rad), zero at the downward equilibrium.
/// omega: angular velocity (rad/s).
struct PendulumState {
  Real theta = 0;
  Real omega = 0;

  [[nodiscard]] Vector2d vector() const {
    Vector2d x;
    x << theta, omega;
    return x;
  }

  static PendulumState from_vector(const Vector2d& x) {
    return PendulumState{x(0), x(1)};
  }

  [[nodiscard]] static PendulumState downward_equilibrium() {
    return PendulumState{0, 0};
  }
};

}  // namespace qcontrol::classical
