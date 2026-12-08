#include <gtest/gtest.h>

#include "qcontrol/quantum/pauli.hpp"

using qcontrol::quantum::identity2;
using qcontrol::quantum::sigma_minus;
using qcontrol::quantum::sigma_x;
using qcontrol::quantum::sigma_y;
using qcontrol::quantum::sigma_z;
using qcontrol::numerical::Complex;
using qcontrol::numerical::Matrix2cd;

namespace {

constexpr double kTol = 1e-14;

void expect_near(const Matrix2cd& a, const Matrix2cd& b) {
  EXPECT_TRUE(a.isApprox(b, kTol)) << "A =\n" << a << "\nB =\n" << b;
}

}  // namespace

TEST(Pauli, HermitianAndPauliAlgebra) {
  const Matrix2cd sx = sigma_x();
  const Matrix2cd sy = sigma_y();
  const Matrix2cd sz = sigma_z();
  const Matrix2cd I = identity2();

  expect_near(sx, sx.adjoint());
  expect_near(sy, sy.adjoint());
  expect_near(sz, sz.adjoint());

  expect_near(sx * sx, I);
  expect_near(sy * sy, I);
  expect_near(sz * sz, I);

  expect_near(sx * sy, Complex{0, 1} * sz);
  expect_near(sy * sz, Complex{0, 1} * sx);
  expect_near(sz * sx, Complex{0, 1} * sy);
}

TEST(Pauli, SigmaMinusMatchesSpecification) {
  Matrix2cd expected;
  expected << Complex{0, 0}, Complex{1, 0},
              Complex{0, 0}, Complex{0, 0};
  expect_near(sigma_minus(), expected);

  Eigen::Vector2cd e0;
  e0 << Complex{1, 0}, Complex{0, 0};
  Eigen::Vector2cd e1;
  e1 << Complex{0, 0}, Complex{1, 0};
  EXPECT_TRUE((sigma_minus() * e1).isApprox(e0, kTol));
  EXPECT_TRUE((sigma_minus() * e0).isApprox(Eigen::Vector2cd::Zero(), kTol));
}

TEST(Pauli, TracelessExceptIdentity) {
  EXPECT_NEAR(sigma_x().trace().real(), 0.0, kTol);
  EXPECT_NEAR(sigma_y().trace().real(), 0.0, kTol);
  EXPECT_NEAR(sigma_z().trace().real(), 0.0, kTol);
  EXPECT_NEAR(identity2().trace().real(), 2.0, kTol);
}
