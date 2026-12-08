#include <cmath>
#include <stdexcept>

#include <gtest/gtest.h>

#include "qcontrol/classical/two_link_arm.hpp"

namespace qcontrol::classical {

TEST(TwoLinkArm, ParametersValidation) {
  TwoLinkArmParameters p;
  EXPECT_TRUE(p.is_valid());
  p.validate();

  p.mass1 = 0.0;
  EXPECT_FALSE(p.is_valid());
  EXPECT_THROW(p.validate(), std::invalid_argument);

  p = TwoLinkArmParameters{};
  p.com2 = p.length2 + 0.1;
  EXPECT_FALSE(p.is_valid());
  EXPECT_THROW(p.validate(), std::invalid_argument);

  p = TwoLinkArmParameters{};
  p.damping1 = -0.01;
  EXPECT_FALSE(p.is_valid());
}

TEST(TwoLinkArm, InertiaMatrixIsSymmetricPositiveDefiniteWithAndWithoutPayload) {
  TwoLinkArmDynamics arm;
  const std::vector<double> angles = {0.0, 0.5, -1.2, 2.1, 3.14159};
  const std::vector<double> payloads = {0.0, 0.25, 1.0, 2.5};

  for (double q2 : angles) {
    for (double mp : payloads) {
      Vector2d q;
      q << 0.4, q2;
      const Matrix2d M = arm.inertia_matrix(q, mp);
      EXPECT_NEAR(M(0, 1), M(1, 0), 1e-14);
      EXPECT_GT(M(0, 0), 0.0);
      EXPECT_GT(M(1, 1), 0.0);
      const double det = M(0, 0) * M(1, 1) - M(0, 1) * M(1, 0);
      EXPECT_GT(det, 0.0);
    }
  }
}

TEST(TwoLinkArm, PayloadIncreasesGravityTorqueAndInertia) {
  TwoLinkArmDynamics arm;
  Vector2d q;
  q << 1.0, 0.3;

  const Matrix2d M_unloaded = arm.inertia_matrix(q, 0.0);
  const Matrix2d M_loaded = arm.inertia_matrix(q, 0.5);
  EXPECT_GT(M_loaded(0, 0), M_unloaded(0, 0));
  EXPECT_GT(M_loaded(1, 1), M_unloaded(1, 1));

  const Vector2d g_unloaded = arm.gravity_vector(q, 0.0);
  const Vector2d g_loaded = arm.gravity_vector(q, 0.5);
  EXPECT_GT(g_loaded(0), g_unloaded(0));
  EXPECT_GT(g_loaded(1), g_unloaded(1));
}

TEST(TwoLinkArm, SkewSymmetryOfMDotMinus2C) {
  TwoLinkArmParameters params;
  TwoLinkArmDynamics arm(params);

  Vector2d q, dq;
  q << 0.7, -0.9;
  dq << 1.2, -0.8;
  const double mp = 0.6;

  // Numerical time derivative of M(q) along dq
  const double eps = 1e-7;
  const Matrix2d M_plus = arm.inertia_matrix(q + eps * dq, mp);
  const Matrix2d M_minus = arm.inertia_matrix(q - eps * dq, mp);
  const Matrix2d M_dot = (M_plus - M_minus) / (2.0 * eps);

  const Matrix2d C = arm.coriolis_matrix(q, dq, mp);
  const Matrix2d skew = M_dot - 2.0 * C;
  // Skew-symmetric means S + S^T == 0
  EXPECT_LT((skew + skew.transpose()).norm(), 1e-7);
}

TEST(TwoLinkArm, RejectsNegativePayloadMass) {
  TwoLinkArmDynamics arm;
  const TwoLinkArmState st;
  EXPECT_THROW((void)arm.rhs(st, Vector2d::Zero(), -0.1), std::invalid_argument);
}

}  // namespace qcontrol::classical
