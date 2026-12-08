#include <gtest/gtest.h>

#include "qcontrol/quantum/density_matrix.hpp"
#include "qcontrol/quantum/measurement.hpp"
#include "qcontrol/quantum/pauli.hpp"

namespace qcontrol::quantum {

TEST(Measurement, DefaultIsSigmaZ) {
  MeasurementModelA model;
  EXPECT_LT((model.operator_matrix() - sigma_z()).norm(), 1e-15);

  // <sigma_z> on ground state |0><0| is +1.0
  EXPECT_DOUBLE_EQ(model.expectation_value(DensityMatrix2::ground()), 1.0);

  // <sigma_z> on excited state |1><1| is -1.0
  EXPECT_DOUBLE_EQ(model.expectation_value(DensityMatrix2::excited()), -1.0);

  // <sigma_z> on |+><+| is 0.0
  EXPECT_NEAR(model.expectation_value(DensityMatrix2::plus()), 0.0, 1e-15);

  // <sigma_z> on maximally mixed state is 0.0
  EXPECT_NEAR(model.expectation_value(DensityMatrix2::maximally_mixed()), 0.0, 1e-15);
}

TEST(Measurement, MeasurementNoiseIsAdditive) {
  MeasurementModelA model;
  const DensityMatrix2 ground = DensityMatrix2::ground();

  EXPECT_DOUBLE_EQ(model.measure(ground, 0.0), 1.0);
  EXPECT_DOUBLE_EQ(model.measure(ground, 0.25), 1.25);
  EXPECT_DOUBLE_EQ(model.measure(ground, -0.5), 0.5);
}

TEST(Measurement, CustomHermitianObservable) {
  // Test with M = sigma_x
  MeasurementModelA model_x(sigma_x());
  EXPECT_LT((model_x.operator_matrix() - sigma_x()).norm(), 1e-15);

  // <sigma_x> on |+><+| is +1.0
  EXPECT_NEAR(model_x.expectation_value(DensityMatrix2::plus()), 1.0, 1e-15);

  // <sigma_x> on ground state is 0.0
  EXPECT_NEAR(model_x.expectation_value(DensityMatrix2::ground()), 0.0, 1e-15);
}

TEST(Measurement, RejectsNonHermitianObservable) {
  Matrix2cd non_herm;
  non_herm << Complex{1.0, 0.0}, Complex{2.0, 0.0},
              Complex{0.0, 0.0}, Complex{1.0, 0.0};  // not Hermitian
  EXPECT_THROW((void)MeasurementModelA{non_herm}, std::invalid_argument);
}

}  // namespace qcontrol::quantum
