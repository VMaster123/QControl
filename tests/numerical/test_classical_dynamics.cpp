#include <cmath>
#include <numbers>

#include <gtest/gtest.h>

#include "qcontrol/classical/dynamics.hpp"
#include "qcontrol/classical/stability.hpp"
#include "qcontrol/classical/two_link_arm.hpp"

namespace qcontrol::classical {

TEST(ClassicalDynamics, UndampedPendulumConservesTotalEnergy) {
  PendulumParameters p;
  p.damping = 0.0;
  PendulumDynamics dyn(p);

  const PendulumState x0{0.8, -0.5};
  const Real e0 = dyn.total_energy(x0);
  const PendulumTrajectory traj = dyn.simulate_trajectory(x0, 0.0, 5.0, 1e-3);

  Real max_drift = 0.0;
  for (const auto& step : traj.steps) {
    max_drift = std::max(max_drift, std::abs(step.total_energy - e0));
  }
  EXPECT_LT(max_drift, 1e-7);
}

TEST(ClassicalDynamics, DampedPendulumEnergyDecaysMonotonically) {
  PendulumParameters p;
  p.damping = 0.4;
  PendulumDynamics dyn(p);

  const PendulumState x0{1.1, 0.0};
  const PendulumTrajectory traj = dyn.simulate_trajectory(x0, 0.0, 6.0, 1e-3);

  for (size_t i = 1; i < traj.steps.size(); ++i) {
    EXPECT_LE(traj.steps[i].total_energy, traj.steps[i - 1].total_energy + 1e-12);
  }
  EXPECT_LT(traj.steps.back().total_energy, 0.2 * traj.steps.front().total_energy);
}

TEST(ClassicalDynamics, TwoLinkArmConservesEnergyWithoutDampingUnloadedAndLoaded) {
  TwoLinkArmParameters p;
  p.damping1 = 0.0;
  p.damping2 = 0.0;
  TwoLinkArmDynamics arm(p);

  const TwoLinkArmState x0{0.7, -0.6, 0.4, -0.3};
  for (Real mp : {0.0, 0.5}) {
    const Real e0 = arm.total_energy(x0, mp);
    auto payload_fn = [mp](Real) { return mp; };
    const auto traj = arm.simulate_trajectory(x0, 0.0, 3.0, 5e-4, nullptr, payload_fn);

    Real max_drift = 0.0;
    for (const auto& step : traj.steps) {
      max_drift = std::max(max_drift, std::abs(step.total_energy - e0));
    }
    EXPECT_LT(max_drift, 1e-7);
  }
}

TEST(ClassicalDynamics, TwoLinkArmPayloadDampingDecaysEnergy) {
  TwoLinkArmParameters p;
  p.damping1 = 0.3;
  p.damping2 = 0.2;
  TwoLinkArmDynamics arm(p);

  const TwoLinkArmState x0{0.9, 0.5, 0.2, -0.4};
  auto payload_fn = [](Real) { return 0.5; };
  const auto traj = arm.simulate_trajectory(x0, 0.0, 8.0, 1e-3, nullptr, payload_fn);

  for (size_t i = 1; i < traj.steps.size(); ++i) {
    EXPECT_LE(traj.steps[i].total_energy, traj.steps[i - 1].total_energy + 1e-12);
  }
  EXPECT_LT(traj.steps.back().total_energy, 0.25 * traj.steps.front().total_energy);
}

TEST(ClassicalDynamics, TrackingMetricsComputation) {
  const std::vector<Real> actual = {0.0, 0.1, 0.2};
  const std::vector<Real> ref = {0.0, 0.0, 0.0};
  const TrackingMetrics m = compute_tracking_metrics_1d(actual, ref);
  EXPECT_NEAR(m.max_abs_error, 0.2, 1e-12);
  EXPECT_NEAR(m.final_abs_error, 0.2, 1e-12);
  EXPECT_NEAR(m.rmse, std::sqrt((0.01 + 0.04) / 3.0), 1e-12);
}

}  // namespace qcontrol::classical
