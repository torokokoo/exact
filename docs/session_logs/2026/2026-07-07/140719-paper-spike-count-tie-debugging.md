---
schema_version: 1
title: "Paper spike-count tie debugging"
trigger: "milestone"
timestamp: "2026-07-07T14:07:19-04:00"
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
  - " docs/rl_tools_snn.md                          |  59 +++++++--"
  - " docs/use_snn_implementations.md               |  64 ++++++++-"
  - " exact_rl_tools/rl_environment.cxx             |  11 +-"
  - " exact_rl_tools/rl_environment.hxx             |   1 +"
  - " exact_rl_tools/rl_evaluator.cxx               | 179 +++++++++++++++++++++++---"
  - " exact_rl_tools/rl_evaluator.hxx               |  26 +++-"
  - " exact_rl_tools/test_rl_tools_environments.cxx | 170 ++++++++++++++++++++++++"
  - " multithreaded/snn_rl_mt.cxx                   | 100 ++++++++++----"
  - " rnn/CMakeLists.txt                            |   2 +-"
  - " rnn/generate_nn.cxx                           |   4 +"
  - " rnn/generate_nn.hxx                           |   4 +"
  - " rnn/rnn.cxx                                   |  36 +++++-"
  - " rnn/rnn.hxx                                   |   2 +"
  - " rnn/rnn_genome.cxx                            |  28 +++-"
  - " rnn/rnn_node_interface.cxx                    |   5 +-"
  - " rnn/rnn_node_interface.hxx                    |   2 +"
  - " rnn_tests/CMakeLists.txt                      |   5 +"
  - " scripts/base_run/snn_rl_cartpole_mt.sh        |   1 +"
  - " scripts/base_run/snn_rl_mt_spsa.sh            |   1 +"
  - " 20 files changed, 631 insertions(+), 71 deletions(-)"
recent_commits:
  - "9cf6c8f (HEAD -> main, origin/main, origin/HEAD) Add session logs for RL statistics and neuron trace work"
  - "c8a8e95 Add LIF neuron trace export for SNN RL runs"
  - "d3d82fe Add RL reward statistics to evaluation logs"
  - "bec5503 Add thesis session logging workflow"
  - "41af552 Document EXACT and SNN training paths"
---

# Paper spike-count tie debugging

## Goal
Start debugging why paper-compatible SNN-RL weights do not break output spike-count ties.

## What Changed
- Added a suprabound direct input-to-output probe in test_rl_tools_environments to verify paper_spike_count can break ties when strong enough signals reach output neurons.

## Decisions
- The decoder is not the primary bug: with direct edges at +100/-100, lif_paper produced action_0 > action_1 and izhikevich also broke the tie. With the normal effective max weight around 10, lif_paper remained tied at 1 vs 1, indicating scale/topology constraints dominate current runs.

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
 docs/rl_tools_snn.md                          |  59 +++++++--
 docs/use_snn_implementations.md               |  64 ++++++++-
 exact_rl_tools/rl_environment.cxx             |  11 +-
 exact_rl_tools/rl_environment.hxx             |   1 +
 exact_rl_tools/rl_evaluator.cxx               | 179 +++++++++++++++++++++++---
 exact_rl_tools/rl_evaluator.hxx               |  26 +++-
 exact_rl_tools/test_rl_tools_environments.cxx | 170 ++++++++++++++++++++++++
 multithreaded/snn_rl_mt.cxx                   | 100 ++++++++++----
 rnn/CMakeLists.txt                            |   2 +-
 rnn/generate_nn.cxx                           |   4 +
 rnn/generate_nn.hxx                           |   4 +
 rnn/rnn.cxx                                   |  36 +++++-
 rnn/rnn.hxx                                   |   2 +
 rnn/rnn_genome.cxx                            |  28 +++-
 rnn/rnn_node_interface.cxx                    |   5 +-
 rnn/rnn_node_interface.hxx                    |   2 +
 rnn_tests/CMakeLists.txt                      |   5 +
 scripts/base_run/snn_rl_cartpole_mt.sh        |   1 +
 scripts/base_run/snn_rl_mt_spsa.sh            |   1 +
 20 files changed, 631 insertions(+), 71 deletions(-)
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
- cmake --build build_rl --target test_rl_tools_environments -j 4 && ./build_rl/exact_rl_tools/test_rl_tools_environments passed. Diagnostic runs before cleanup showed bounded direct LIF paper +10/-10 stayed 1 vs 1; suprabound +100/-100 produced LIF 11 vs 1 and Izhikevich 50 vs 25.

## Open Threads
_Not recorded._

## Next Steps
- Implement a controlled paper debug mode or experiment for direct input-to-output edges and/or paper-specific larger edge weight initialization before running longer comparisons.

