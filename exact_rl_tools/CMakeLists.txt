add_library(exact_rl_tools snn_coding.cxx rl_environment.cxx rl_evaluator.cxx rl_local_search.cxx)
target_link_libraries(exact_rl_tools examm_nn exact_common RLtools::RLtools)
target_compile_options(exact_rl_tools PRIVATE -Wno-unused-local-typedef -Wno-unused-variable)

add_executable(test_rl_tools_environments test_rl_tools_environments.cxx)
target_link_libraries(test_rl_tools_environments exact_rl_tools examm_nn exact_common exact_weights pthread)

add_executable(rl_tools_pendulum_sac_baseline rl_tools_pendulum_sac_baseline.cxx)
target_link_libraries(rl_tools_pendulum_sac_baseline RLtools::RLtools pthread)
target_compile_options(rl_tools_pendulum_sac_baseline PRIVATE -Wno-unused-local-typedef -Wno-unused-variable)

add_executable(test_snn_coding test_snn_coding.cxx)
target_link_libraries(test_snn_coding exact_rl_tools examm_nn exact_common exact_weights pthread)

add_executable(probe_loyola_connected probe_loyola_connected.cxx)
target_link_libraries(probe_loyola_connected exact_rl_tools examm_nn exact_common exact_weights pthread)

add_executable(evaluate_cartpole_small evaluate_cartpole_small.cxx)
target_link_libraries(evaluate_cartpole_small exact_rl_tools examm_nn exact_common exact_weights pthread)

add_executable(evaluate_cartpole_coding evaluate_cartpole_coding.cxx)
target_link_libraries(evaluate_cartpole_coding exact_rl_tools examm_nn exact_common exact_weights pthread)

# Validation must retain IEEE finite-value checks despite historical global fast-math flags.
set_source_files_properties(snn_coding.cxx rl_evaluator.cxx test_snn_coding.cxx PROPERTIES COMPILE_OPTIONS "-fno-fast-math")
target_compile_options(test_snn_coding PRIVATE -fno-fast-math)
