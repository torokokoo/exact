---
schema_version: 1
title: "Paper SNN-RL tie-breaking fix"
trigger: "milestone"
timestamp: "2026-07-07T14:49:20-04:00"
timezone: "-04"
branch: "main"
head: "9cf6c8f627f6d4a6b1efff3a73fad3535c061d97"
dirty: true
tags: []
git_status:
  - " M docs/executables.md"
  - " M docs/rl_tools_snn.md"
  - " M docs/use_snn_implementations.md"
  - " M exact_rl_tools/rl_environment.cxx"
  - " M exact_rl_tools/rl_environment.hxx"
  - " M exact_rl_tools/rl_evaluator.cxx"
  - " M exact_rl_tools/rl_evaluator.hxx"
  - " M exact_rl_tools/test_rl_tools_environments.cxx"
  - " M multithreaded/snn_rl_mt.cxx"
  - " M rnn/CMakeLists.txt"
  - " M rnn/generate_nn.cxx"
  - " M rnn/generate_nn.hxx"
  - " M rnn/rnn.cxx"
  - " M rnn/rnn.hxx"
  - " M rnn/rnn_genome.cxx"
  - " M rnn/rnn_genome.hxx"
  - " M rnn/rnn_node_interface.cxx"
  - " M rnn/rnn_node_interface.hxx"
  - " M rnn_tests/CMakeLists.txt"
  - " M scripts/base_run/snn_rl_cartpole_mt.sh"
  - " M scripts/base_run/snn_rl_mt_spsa.sh"
  - "?? docs/session_logs/2026/2026-07-07/"
  - "?? rnn/izhikevich_node.cxx"
  - "?? rnn/izhikevich_node.hxx"
  - "?? rnn/lif_paper_node.cxx"
  - "?? rnn/lif_paper_node.hxx"
  - "?? rnn_tests/test_izhikevich_node.cxx"
  - "?? rnn_tests/test_lif_paper_node.cxx"
  - "?? scripts/base_run/snn_rl_cartpole_izhikevich_small.sh"
  - "?? scripts/base_run/snn_rl_cartpole_lif_paper_small.sh"
diff_stat:
  - " docs/executables.md                           |   2 +-"
  - " docs/rl_tools_snn.md                          |  92 ++++++++++-"
  - " docs/use_snn_implementations.md               |  98 ++++++++++-"
  - " exact_rl_tools/rl_environment.cxx             |  11 +-"
  - " exact_rl_tools/rl_environment.hxx             |   1 +"
  - " exact_rl_tools/rl_evaluator.cxx               | 221 ++++++++++++++++++++++---"
  - " exact_rl_tools/rl_evaluator.hxx               |  32 +++-"
  - " exact_rl_tools/test_rl_tools_environments.cxx | 228 ++++++++++++++++++++++++++"
  - " multithreaded/snn_rl_mt.cxx                   | 124 +++++++++++---"
  - " rnn/CMakeLists.txt                            |   2 +-"
  - " rnn/generate_nn.cxx                           |   4 +"
  - " rnn/generate_nn.hxx                           |   4 +"
  - " rnn/rnn.cxx                                   |  36 +++-"
  - " rnn/rnn.hxx                                   |   2 +"
  - " rnn/rnn_genome.cxx                            |  77 +++++++--"
  - " rnn/rnn_genome.hxx                            |   3 +"
  - " rnn/rnn_node_interface.cxx                    |   5 +-"
  - " rnn/rnn_node_interface.hxx                    |   2 +"
  - " rnn_tests/CMakeLists.txt                      |   5 +"
  - " scripts/base_run/snn_rl_cartpole_mt.sh        |   1 +"
  - " scripts/base_run/snn_rl_mt_spsa.sh            |   1 +"
  - " 21 files changed, 868 insertions(+), 83 deletions(-)"
recent_commits:
  - "9cf6c8f (HEAD -> main, origin/main, origin/HEAD) Add session logs for RL statistics and neuron trace work"
  - "c8a8e95 Add LIF neuron trace export for SNN RL runs"
  - "d3d82fe Add RL reward statistics to evaluation logs"
  - "bec5503 Add thesis session logging workflow"
  - "41af552 Document EXACT and SNN training paths"
---

# Paper SNN-RL tie-breaking fix

## Goal
Depurar por que paper_spike_count seguia empatando y probar la recomendacion de pesos/direct input-output

## What Changed
- Se agregaron bound/scale configurables para pesos paper, conexiones directas input-output opcionales, inputs paper como input_gp identity currents, y mu/sigma compatible con edge_weight_bound; se actualizaron tests y documentacion.

## Decisions
- El cuello no era solo el bound de pesos: los inputs paper estaban como neuronas spiking y perdian la corriente analogica del small encoding. Se decidio usar input_gp para entradas paper y mantener neuronas spiking en hidden/output.

## Code State
- Branch: `main`
- HEAD: `9cf6c8f627f6d4a6b1efff3a73fad3535c061d97`
- Dirty worktree: `yes`

### Changed Files
```text
M docs/executables.md
 M docs/rl_tools_snn.md
 M docs/use_snn_implementations.md
 M exact_rl_tools/rl_environment.cxx
 M exact_rl_tools/rl_environment.hxx
 M exact_rl_tools/rl_evaluator.cxx
 M exact_rl_tools/rl_evaluator.hxx
 M exact_rl_tools/test_rl_tools_environments.cxx
 M multithreaded/snn_rl_mt.cxx
 M rnn/CMakeLists.txt
 M rnn/generate_nn.cxx
 M rnn/generate_nn.hxx
 M rnn/rnn.cxx
 M rnn/rnn.hxx
 M rnn/rnn_genome.cxx
 M rnn/rnn_genome.hxx
 M rnn/rnn_node_interface.cxx
 M rnn/rnn_node_interface.hxx
 M rnn_tests/CMakeLists.txt
 M scripts/base_run/snn_rl_cartpole_mt.sh
 M scripts/base_run/snn_rl_mt_spsa.sh
?? docs/session_logs/2026/2026-07-07/
?? rnn/izhikevich_node.cxx
?? rnn/izhikevich_node.hxx
?? rnn/lif_paper_node.cxx
?? rnn/lif_paper_node.hxx
?? rnn_tests/test_izhikevich_node.cxx
?? rnn_tests/test_lif_paper_node.cxx
?? scripts/base_run/snn_rl_cartpole_izhikevich_small.sh
?? scripts/base_run/snn_rl_cartpole_lif_paper_small.sh
```

### Diff Summary
```text
docs/executables.md                           |   2 +-
 docs/rl_tools_snn.md                          |  92 ++++++++++-
 docs/use_snn_implementations.md               |  98 ++++++++++-
 exact_rl_tools/rl_environment.cxx             |  11 +-
 exact_rl_tools/rl_environment.hxx             |   1 +
 exact_rl_tools/rl_evaluator.cxx               | 221 ++++++++++++++++++++++---
 exact_rl_tools/rl_evaluator.hxx               |  32 +++-
 exact_rl_tools/test_rl_tools_environments.cxx | 228 ++++++++++++++++++++++++++
 multithreaded/snn_rl_mt.cxx                   | 124 +++++++++++---
 rnn/CMakeLists.txt                            |   2 +-
 rnn/generate_nn.cxx                           |   4 +
 rnn/generate_nn.hxx                           |   4 +
 rnn/rnn.cxx                                   |  36 +++-
 rnn/rnn.hxx                                   |   2 +
 rnn/rnn_genome.cxx                            |  77 +++++++--
 rnn/rnn_genome.hxx                            |   3 +
 rnn/rnn_node_interface.cxx                    |   5 +-
 rnn/rnn_node_interface.hxx                    |   2 +
 rnn_tests/CMakeLists.txt                      |   5 +
 scripts/base_run/snn_rl_cartpole_mt.sh        |   1 +
 scripts/base_run/snn_rl_mt_spsa.sh            |   1 +
 21 files changed, 868 insertions(+), 83 deletions(-)
```

### Recent Commits
```text
9cf6c8f (HEAD -> main, origin/main, origin/HEAD) Add session logs for RL statistics and neuron trace work
c8a8e95 Add LIF neuron trace export for SNN RL runs
d3d82fe Add RL reward statistics to evaluation logs
bec5503 Add thesis session logging workflow
41af552 Document EXACT and SNN training paths
```

## Verification
- cmake --build build_rl --target snn_rl_mt test_rl_tools_environments -j 4; ./build_rl/exact_rl_tools/test_rl_tools_environments; runs CartPole paper_small_signed direct_scaled inputgp: LIF best 35.3333, Izhikevich best 271.333.

## Open Threads
_Not recorded._

## Next Steps
- Comparar Izhikevich paper_small_signed direct_scaled contra SPSA directo en runs mas largos y revisar si conviene convertir estos flags experimentales en script base.

