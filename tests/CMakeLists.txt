add_executable(qcontrol_unit_tests
  unit/test_pauli.cpp
  unit/test_density_matrix.cpp
  unit/test_pendulum_state.cpp
  unit/test_two_link_arm.cpp
  unit/test_hamiltonian.cpp
  unit/test_lindblad.cpp
  unit/test_measurement.cpp
  unit/test_fidelity.cpp
)

target_link_libraries(qcontrol_unit_tests
  PRIVATE
    qcontrol::qcontrol
    GTest::gtest_main
)

if(MSVC)
  target_compile_options(qcontrol_unit_tests PRIVATE /W4)
else()
  target_compile_options(qcontrol_unit_tests PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(qcontrol_numerical_tests
  numerical/test_integrator.cpp
  numerical/test_quantum_dynamics.cpp
  numerical/test_classical_dynamics.cpp
  numerical/test_coupled_system.cpp
)

target_link_libraries(qcontrol_numerical_tests
  PRIVATE
    qcontrol::qcontrol
    GTest::gtest_main
)

if(MSVC)
  target_compile_options(qcontrol_numerical_tests PRIVATE /W4)
else()
  target_compile_options(qcontrol_numerical_tests PRIVATE -Wall -Wextra -Wpedantic)
endif()

include(GoogleTest)
gtest_discover_tests(qcontrol_unit_tests DISCOVERY_MODE PRE_TEST)
gtest_discover_tests(qcontrol_numerical_tests DISCOVERY_MODE PRE_TEST)
