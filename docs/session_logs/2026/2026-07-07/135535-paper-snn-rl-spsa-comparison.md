---
schema_version: 1
title: "Paper SNN-RL SPSA comparison"
trigger: "milestone"
timestamp: "2026-07-07T13:55:35-04:00"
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
  - " exact_rl_tools/test_rl_tools_environments.cxx |  87 +++++++++++++"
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
  - " 20 files changed, 548 insertions(+), 71 deletions(-)"
recent_commits:
  - "9cf6c8f (HEAD -> main, origin/main, origin/HEAD) Add session logs for RL statistics and neuron trace work"
  - "c8a8e95 Add LIF neuron trace export for SNN RL runs"
  - "d3d82fe Add RL reward statistics to evaluation logs"
  - "bec5503 Add thesis session logging workflow"
  - "41af552 Document EXACT and SNN training paths"
---

# Paper SNN-RL SPSA comparison

## Goal
Add SPSA-enabled training runs for the new paper-compatible lif_paper and izhikevich routes and compare them against previous SPSA baselines.

## What Changed
- Executed cartpole_lif_paper_small_spsa and cartpole_izhikevich_small_spsa with paper_small_signed, paper_spike_count, rl_t_sim=50, rl_episodes=3, max_genomes=100, local_search=spsa, 3 SPSA iterations.

## Decisions
- Keep the no-SPSA and SPSA paper-compatible runs as separate comparison points. The flat rewards indicate the current paper-compatible policies are dominated by output spike-count ties, so scaling alone is unlikely to match previous direct-LIF SPSA results without debugging/action-signal changes.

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
 exact_rl_tools/test_rl_tools_environments.cxx |  87 +++++++++++++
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
 20 files changed, 548 insertions(+), 71 deletions(-)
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
- No-SPSA lif_paper best avg_reward 21.6667 over 75 rows; no-SPSA izhikevich best 21.6667 over 76 rows; SPSA lif_paper best 21.6667 over 78 rows with 0 local_search_improved rows; SPSA izhikevich best 21.6667 over 78 rows with 0 improved rows. Prior short direct-LIF SPSA run best 119 over 97 rows; prior longer SPSA refs reach 500.

## Open Threads
_Not recorded._

## Next Steps
- Debug paper_spike_count ties by inspecting output spike counts, input/output paper neuron dynamics, edge-weight effect on output neurons, and whether the initial paper topology should connect input neurons directly/differently before longer 31-seed experiments.

