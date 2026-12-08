#include <gtest/gtest.h>

#include <cmath>

#include "qcontrol/numerical/integrator.hpp"

namespace qcontrol::numerical {

TEST(Integrator, RK4FourthOrderConvergence) {
  // Test ODE: dy/dt = -2 * y with y(0) = 1.0
  // Analytical solution: y(t) = exp(-2 * t)
  auto rhs = [](Real, Real y) { return -2.0 * y; };

  const Real t0 = 0.0;
  const Real t1 = 1.0;
  const Real y0 = 1.0;
  const Real exact_y1 = std::exp(-2.0 * t1);

  // Compute error with step size dt1
  const Real dt1 = 0.1;
  const Real y1_dt1 = rk4_integrate<Real>(rhs, t0, t1, y0, dt1);
  const Real err1 = std::abs(y1_dt1 - exact_y1);

  // Compute error with step size dt2 = dt1 / 2
  const Real dt2 = 0.05;
  const Real y1_dt2 = rk4_integrate<Real>(rhs, t0, t1, y0, dt2);
  const Real err2 = std::abs(y1_dt2 - exact_y1);

  // For a 4th-order method, halving the step size should reduce error by ~ 2^4 = 16
  const Real convergence_ratio = err1 / err2;
  EXPECT_GT(convergence_ratio, 14.0);
  EXPECT_LT(convergence_ratio, 18.0);
}

TEST(Integrator, TrajectoryRecorderRecordsAllPoints) {
  auto rhs = [](Real, Real y) { return y; };

  const Real t0 = 0.0;
  const Real t1 = 0.5;
  const Real dt = 0.1;
  const auto traj = rk4_integrate_trajectory<Real>(rhs, t0, t1, 1.0, dt);

  // Should have 6 points: t = 0.0, 0.1, 0.2, 0.3, 0.4, 0.5
  EXPECT_EQ(traj.size(), 6U);
  EXPECT_DOUBLE_EQ(traj.front().time, 0.0);
  EXPECT_NEAR(traj.back().time, 0.5, 1e-14);
}

TEST(Integrator, RejectsNonPositiveStepSize) {
  auto rhs = [](Real, Real y) { return y; };
  EXPECT_THROW(rk4_integrate<Real>(rhs, 0.0, 1.0, 1.0, 0.0), std::invalid_argument);
  EXPECT_THROW(rk4_integrate<Real>(rhs, 0.0, 1.0, 1.0, -0.1), std::invalid_argument);
}

}  // namespace qcontrol::numerical
