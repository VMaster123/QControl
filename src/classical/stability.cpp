#include "qcontrol/classical/stability.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace qcontrol::classical {

TrackingMetrics compute_tracking_metrics_1d(
    const std::vector<Real>& actual,
    const std::vector<Real>& reference) {
  if (actual.size() != reference.size() || actual.empty()) {
    throw std::invalid_argument("Trajectory vectors must be non-empty and have equal length");
  }

  Real sum_sq = 0.0;
  Real max_err = 0.0;
  for (size_t i = 0; i < actual.size(); ++i) {
    const Real err = std::abs(actual[i] - reference[i]);
    sum_sq += err * err;
    max_err = std::max(max_err, err);
  }

  return TrackingMetrics{
      .rmse = std::sqrt(sum_sq / static_cast<Real>(actual.size())),
      .max_abs_error = max_err,
      .final_abs_error = std::abs(actual.back() - reference.back()),
  };
}

TrackingMetrics compute_tracking_metrics_2d(
    const std::vector<Vector2d>& actual,
    const std::vector<Vector2d>& reference) {
  if (actual.size() != reference.size() || actual.empty()) {
    throw std::invalid_argument("Trajectory vectors must be non-empty and have equal length");
  }

  Real sum_sq = 0.0;
  Real max_err = 0.0;
  for (size_t i = 0; i < actual.size(); ++i) {
    const Real err = (actual[i] - reference[i]).norm();
    sum_sq += err * err;
    max_err = std::max(max_err, err);
  }

  return TrackingMetrics{
      .rmse = std::sqrt(sum_sq / static_cast<Real>(actual.size())),
      .max_abs_error = max_err,
      .final_abs_error = (actual.back() - reference.back()).norm(),
  };
}

}  // namespace qcontrol::classical
