#include <gtest/gtest.h>

#include "qcontrol/quantum/density_matrix.hpp"
#include "qcontrol/quantum/pauli.hpp"

using qcontrol::quantum::DensityMatrix2;
using qcontrol::quantum::sigma_x;
using qcontrol::numerical::Complex;
using qcontrol::numerical::Matrix2cd;

namespace {
constexpr double kTol = 1e-12;
}

TEST(DensityMatrix, GroundStateIsPhysicalProjector) {
  const DensityMatrix2 rho = DensityMatrix2::ground();
  EXPECT_NEAR(rho.trace().real(), 1.0, kTol);
  EXPECT_NEAR(rho.trace().imag(), 0.0, kTol);
  EXPECT_NEAR(rho.hermiticity_error(), 0.0, kTol);
  EXPECT_NEAR(rho.purity(), 1.0, kTol);
  EXPECT_NEAR(rho.min_hermitian_eigenvalue(), 0.0, kTol);
  EXPECT_TRUE(rho.physicality().is_physical());
  EXPECT_NEAR(rho.matrix()(0, 0).real(), 1.0, kTol);
  EXPECT_NEAR(rho.matrix()(1, 1).real(), 0.0, kTol);
}

TEST(DensityMatrix, ExcitedStateIsPhysicalProjector) {
  const DensityMatrix2 rho = DensityMatrix2::excited();
  EXPECT_TRUE(rho.physicality().is_physical());
  EXPECT_NEAR(rho.purity(), 1.0, kTol);
  EXPECT_NEAR(rho.matrix()(1, 1).real(), 1.0, kTol);
}

TEST(DensityMatrix, PlusStateHasCorrectCoherences) {
  const DensityMatrix2 rho = DensityMatrix2::plus();
  EXPECT_TRUE(rho.physicality().is_physical());
  EXPECT_NEAR(rho.purity(), 1.0, kTol);
  EXPECT_NEAR(rho.matrix()(0, 1).real(), 0.5, kTol);
  EXPECT_NEAR(rho.matrix()(1, 0).real(), 0.5, kTol);
}

TEST(DensityMatrix, MaximallyMixedPurity) {
  const DensityMatrix2 rho = DensityMatrix2::maximally_mixed();
  EXPECT_TRUE(rho.physicality().is_physical());
  EXPECT_NEAR(rho.purity(), 0.5, kTol);
  EXPECT_NEAR(rho.min_hermitian_eigenvalue(), 0.5, kTol);
}

TEST(DensityMatrix, NonHermitianIsReportedNotRepaired) {
  Matrix2cd bad;
  bad << Complex{1, 0}, Complex{0, 1},
         Complex{0, 0}, Complex{0, 0};
  const DensityMatrix2 rho{bad};
  const auto report = rho.physicality();
  EXPECT_GT(report.hermiticity_error, 1e-12);
  EXPECT_FALSE(report.hermiticity_ok);
  EXPECT_FALSE(report.is_physical());
  // Original matrix is left unchanged (no silent projection).
  EXPECT_EQ(rho.matrix()(0, 1), Complex(0, 1));
  EXPECT_EQ(rho.matrix()(1, 0), Complex(0, 0));
}

TEST(DensityMatrix, TraceErrorDetected) {
  Matrix2cd scaled = DensityMatrix2::ground().matrix() * 2.0;
  const DensityMatrix2 rho{scaled};
  const auto report = rho.physicality();
  EXPECT_NEAR(report.trace_error, 1.0, kTol);
  EXPECT_FALSE(report.trace_ok);
  EXPECT_FALSE(report.is_physical());
}

TEST(DensityMatrix, NegativeEigenvalueDetected) {
  Matrix2cd invalid;
  invalid << Complex{1.5, 0}, Complex{0, 0},
             Complex{0, 0}, Complex{-0.5, 0};
  const DensityMatrix2 rho{invalid};
  const auto report = rho.physicality();
  EXPECT_NEAR(report.min_eigenvalue, -0.5, 1e-12);
  EXPECT_FALSE(report.positivity_ok);
  EXPECT_FALSE(report.is_physical());
}

TEST(DensityMatrix, BlochStateFromPauliIsPhysical) {
  // rho = (I + n·sigma)/2 with |n|=1 along x.
  const Matrix2cd rho_mat =
      0.5 * (qcontrol::quantum::identity2() + sigma_x());
  const DensityMatrix2 rho{rho_mat};
  EXPECT_TRUE(rho.physicality().is_physical());
  EXPECT_NEAR(rho.purity(), 1.0, kTol);
}
