#include <stdexcept>

#include <gtest/gtest.h>

#include "qcontrol/classical/pendulum.hpp"
#include "qcontrol/classical/state.hpp"

using qcontrol::classical::PendulumParameters;
using qcontrol::classical::PendulumState;

TEST(PendulumState, DefaultIsDownwardEquilibrium) {
  const PendulumState x;
  EXPECT_DOUBLE_EQ(x.theta, 0.0);
  EXPECT_DOUBLE_EQ(x.omega, 0.0);
  const auto eq = PendulumState::downward_equilibrium();
  EXPECT_DOUBLE_EQ(eq.theta, 0.0);
  EXPECT_DOUBLE_EQ(eq.omega, 0.0);
}

TEST(PendulumState, VectorRoundTrip) {
  const PendulumState x{0.3, -1.2};
  const auto v = x.vector();
  ASSERT_EQ(v.size(), 2);
  EXPECT_DOUBLE_EQ(v(0), 0.3);
  EXPECT_DOUBLE_EQ(v(1), -1.2);
  const PendulumState y = PendulumState::from_vector(v);
  EXPECT_DOUBLE_EQ(y.theta, x.theta);
  EXPECT_DOUBLE_EQ(y.omega, x.omega);
}

TEST(PendulumParameters, DefaultsAreValidAndNotForcedToMlSquared) {
  const PendulumParameters p;
  EXPECT_TRUE(p.is_valid());
  p.validate();
  EXPECT_DOUBLE_EQ(p.mass, 1.0);
  EXPECT_DOUBLE_EQ(p.gravity, 9.81);
  EXPECT_DOUBLE_EQ(p.length, 1.0);
  EXPECT_DOUBLE_EQ(p.inertia, 1.0);
  EXPECT_DOUBLE_EQ(p.damping, 0.1);
  // Independent inertia: default J is not rewritten as m l^2 inside the type.
  EXPECT_DOUBLE_EQ(p.inertia, 1.0);
  EXPECT_DOUBLE_EQ(p.mass * p.length * p.length, 1.0);
}

TEST(PendulumParameters, IndependentInertiaIsAllowed) {
  PendulumParameters p;
  p.mass = 2.0;
  p.length = 0.5;
  p.inertia = 0.3;  // not equal to m l^2 = 0.5
  EXPECT_TRUE(p.is_valid());
  EXPECT_NE(p.inertia, p.mass * p.length * p.length);
}

TEST(PendulumParameters, RejectsNonPhysicalValues) {
  PendulumParameters p;
  p.mass = 0.0;
  EXPECT_FALSE(p.is_valid());
  EXPECT_THROW(p.validate(), std::invalid_argument);

  p = PendulumParameters{};
  p.inertia = -1.0;
  EXPECT_FALSE(p.is_valid());
  EXPECT_THROW(p.validate(), std::invalid_argument);

  p = PendulumParameters{};
  p.damping = -1e-9;
  EXPECT_FALSE(p.is_valid());
  EXPECT_THROW(p.validate(), std::invalid_argument);

  p = PendulumParameters{};
  p.length = -0.2;
  EXPECT_FALSE(p.is_valid());
}
