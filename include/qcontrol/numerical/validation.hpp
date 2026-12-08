#pragma once

#include "qcontrol/numerical/linear_algebra.hpp"

namespace qcontrol::numerical {

/// Documented numerical tolerances for density-matrix physicality checks.
/// These are integration/roundoff thresholds, not physical claims.
struct PhysicalityTolerances {
  Real hermiticity = 1e-12;
  Real trace = 1e-12;
  /// Small negative eigenvalues are treated as roundoff, not as a repair.
  Real min_eigenvalue = -1e-12;
};

}  // namespace qcontrol::numerical
