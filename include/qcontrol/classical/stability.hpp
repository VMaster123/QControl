#pragma once

#include <vector>

#include "qcontrol/numerical/linear_algebra.hpp"

namespace qcontrol::classical {

using numerical::Real;
using numerical::Vector2d;

/// Tracking performance metrics for classical trajectories.
/// Computes numerical tracking accuracy and error decay diagnostics (not global stability certificates).
struct TrackingMetrics {
  Real rmse = 0.0;
  Real max_abs_error = 0.0;
  Real final_abs_error = 0.0;
};

[[nodiscard]] TrackingMetrics compute_tracking_metrics_1d(
    const std::vector<Real>& actual,
    const std::vector<Real>& reference);

[[nodiscard]] TrackingMetrics compute_tracking_metrics_2d(
    const std::vector<Vector2d>& actual,
    const std::vector<Vector2d>& reference);

}  // namespace qcontrol::classical
