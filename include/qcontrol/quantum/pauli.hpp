#pragma once

#include "qcontrol/numerical/linear_algebra.hpp"

namespace qcontrol::quantum {

using numerical::Complex;
using numerical::Matrix2cd;

/// Pauli and lowering operators in the computational basis
/// |0> = (1, 0)^T, |1> = (0, 1)^T.
///
/// Amplitude-damping operator uses the project specification:
///   sigma_minus = |0><1| = [[0, 1], [0, 0]],
/// which maps |1> onto |0>. Computational |0> is therefore the ground
/// state of that dissipator.
inline Matrix2cd sigma_x() {
  Matrix2cd m;
  m << Complex{0, 0}, Complex{1, 0},
       Complex{1, 0}, Complex{0, 0};
  return m;
}

inline Matrix2cd sigma_y() {
  Matrix2cd m;
  m << Complex{0, 0}, Complex{0, -1},
       Complex{0, 1}, Complex{0, 0};
  return m;
}

inline Matrix2cd sigma_z() {
  Matrix2cd m;
  m << Complex{1, 0}, Complex{0, 0},
       Complex{0, 0}, Complex{-1, 0};
  return m;
}

inline Matrix2cd sigma_minus() {
  Matrix2cd m;
  m << Complex{0, 0}, Complex{1, 0},
       Complex{0, 0}, Complex{0, 0};
  return m;
}

inline Matrix2cd identity2() {
  return Matrix2cd::Identity();
}

}  // namespace qcontrol::quantum
