---
schema_version: 1
title: "Izhikevich small-signed reaches CartPole 500"
trigger: "milestone"
timestamp: "2026-07-07T15:11:03-04:00"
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

# Izhikevich small-signed reaches CartPole 500

## Goal
Ejecutar un entrenamiento nuevo con Izhikevich y paper_small_signed y compararlo graficamente contra el baseline LIF+SPSA de 500

## What Changed
- Se corrio cartpole_izhikevich_small_signed_tuned con paper_small_signed, paper_spike_count, input-output directo, edge bound 100, escala 20, 6 hidden nodes, 8 islas, SPSA 5 iteraciones y 5 episodios; se genero grafico comparativo best-so-far.

## Decisions
- El run se detuvo manualmente despues de multiples soluciones con reward 500 porque la curva ya estaba saturada y habia suficiente evidencia comparativa.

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
- Izhikevich small_signed: 891 evaluaciones registradas, best 500, primer 500 en evaluacion 444. Baseline LIF+SPSA: 740 evaluaciones, best 500, primer 500 en evaluacion 243. Grafico: test_output/comparisons/izhikevich_small_signed_vs_lif_spsa.png

## Open Threads
_Not recorded._

## Next Steps
- Repetir con 3-5 seeds para estimar robustez y comparar tiempo/evaluaciones hasta primer reward 500.

