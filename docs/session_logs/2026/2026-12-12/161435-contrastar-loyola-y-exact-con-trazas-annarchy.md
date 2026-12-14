---
schema_version: 1
title: "Contrastar Loyola y EXACT con trazas ANNarchy"
trigger: "milestone"
timestamp: "2026-12-12T16:14:35-03:00"
timezone: "-03"
branch: "main"
head: "36b83332d4925b7ef14931819ed86ddaed60a819"
dirty: true
tags: []
git_status:
  - " M AGENTS.md"
  - " M docs/rl_tools_snn.md"
  - " M docs/use_snn_implementations.md"
  - " M exact_rl_tools/CMakeLists.txt"
  - " M exact_rl_tools/rl_environment.cxx"
  - " M exact_rl_tools/rl_environment.hxx"
  - " M exact_rl_tools/rl_evaluator.cxx"
  - " M exact_rl_tools/rl_evaluator.hxx"
  - " M exact_rl_tools/test_rl_tools_environments.cxx"
  - " M examm/examm.cxx"
  - " M examm/examm.hxx"
  - " M examm/island_speciation_strategy.cxx"
  - " M multithreaded/snn_rl_mt.cxx"
  - " M rnn/izhikevich_node.cxx"
  - " M rnn/izhikevich_node.hxx"
  - " M rnn/lif_node.cxx"
  - " M rnn/lif_node.hxx"
  - " M rnn/lif_paper_node.cxx"
  - " M rnn/lif_paper_node.hxx"
  - " M rnn/rnn.cxx"
  - " M rnn/rnn.hxx"
  - " M rnn/rnn_genome.cxx"
  - " M rnn/rnn_genome.hxx"
  - "?? .graphifyignore"
  - "?? docs/cartpole_snn_comparison.md"
  - "?? docs/session_logs/2026/2026-12-03/155838-snn-encoding-and-decoding-catalog-integrated.md"
  - "?? docs/session_logs/2026/2026-12-12/"
  - "?? docs/snn_coding.md"
  - "?? docs/validation/"
  - "?? exact_rl_tools/snn_coding.cxx"
  - "?? exact_rl_tools/snn_coding.hxx"
  - "?? exact_rl_tools/test_cartpole_gymnasium.py"
  - "?? exact_rl_tools/test_snn_coding.cxx"
  - "?? exact_rl_tools/test_snn_rl_reproducibility.py"
  - "?? graphify-out/"
  - "?? scripts/base_run/snn_rl_coding.sh"
  - "?? scripts/validation/"
  - "?? var/"
diff_stat:
  - " AGENTS.md                                     |   4 +"
  - " docs/rl_tools_snn.md                          |  11 +-"
  - " docs/use_snn_implementations.md               |  10 +-"
  - " exact_rl_tools/CMakeLists.txt                 |   9 +-"
  - " exact_rl_tools/rl_environment.cxx             |  19 ++-"
  - " exact_rl_tools/rl_environment.hxx             |   2 +"
  - " exact_rl_tools/rl_evaluator.cxx               | 167 ++++++++++++++------------"
  - " exact_rl_tools/rl_evaluator.hxx               |   8 +-"
  - " exact_rl_tools/test_rl_tools_environments.cxx |  23 +++-"
  - " examm/examm.cxx                               |  21 +++-"
  - " examm/examm.hxx                               |   4 +-"
  - " examm/island_speciation_strategy.cxx          |   1 +"
  - " multithreaded/snn_rl_mt.cxx                   | 112 ++++++++++++++---"
  - " rnn/izhikevich_node.cxx                       |   3 +"
  - " rnn/izhikevich_node.hxx                       |   4 +"
  - " rnn/lif_node.cxx                              |   8 +-"
  - " rnn/lif_node.hxx                              |   1 +"
  - " rnn/lif_paper_node.cxx                        |   3 +"
  - " rnn/lif_paper_node.hxx                        |   4 +"
  - " rnn/rnn.cxx                                   |  20 +++"
  - " rnn/rnn.hxx                                   |   1 +"
  - " rnn/rnn_genome.cxx                            |   6 +-"
  - " rnn/rnn_genome.hxx                            |   1 +"
  - " 23 files changed, 326 insertions(+), 116 deletions(-)"
recent_commits:
  - "36b8333 (HEAD -> main, origin/main, origin/HEAD) Add Loyola comparison and session logs"
  - "b772791 Add session log for paper SNN RL merge"
  - "3d8fda8 Remove obsolete Python SNN prototype"
  - "3c86f51 Add paper-compatible SNN RL paths"
  - "9cf6c8f Add session logs for RL statistics and neuron trace work"
---

# Contrastar Loyola y EXACT con trazas ANNarchy

## Goal
Recuperar referencia Loyola y contrastar parámetros y señales de codificación CartPole

## What Changed
- Añadidos informe comparativo, capturas JSON y script para repetir pruebas contra commit b6b1b6d; advertencias en documentación

## Decisions
- Tratar configuraciones actuales como adaptaciones y no asumir que el main recuperado generó las tablas del artículo; fuente y artículo presentan diferencias

## Code State
- Branch: `main`
- HEAD: `36b83332d4925b7ef14931819ed86ddaed60a819`
- Dirty worktree: `yes`

### Changed Files
```text
M AGENTS.md
 M docs/rl_tools_snn.md
 M docs/use_snn_implementations.md
 M exact_rl_tools/CMakeLists.txt
 M exact_rl_tools/rl_environment.cxx
 M exact_rl_tools/rl_environment.hxx
 M exact_rl_tools/rl_evaluator.cxx
 M exact_rl_tools/rl_evaluator.hxx
 M exact_rl_tools/test_rl_tools_environments.cxx
 M examm/examm.cxx
 M examm/examm.hxx
 M examm/island_speciation_strategy.cxx
 M multithreaded/snn_rl_mt.cxx
 M rnn/izhikevich_node.cxx
 M rnn/izhikevich_node.hxx
 M rnn/lif_node.cxx
 M rnn/lif_node.hxx
 M rnn/lif_paper_node.cxx
 M rnn/lif_paper_node.hxx
 M rnn/rnn.cxx
 M rnn/rnn.hxx
 M rnn/rnn_genome.cxx
 M rnn/rnn_genome.hxx
?? .graphifyignore
?? docs/cartpole_snn_comparison.md
?? docs/session_logs/2026/2026-12-03/155838-snn-encoding-and-decoding-catalog-integrated.md
?? docs/session_logs/2026/2026-12-12/
?? docs/snn_coding.md
?? docs/validation/
?? exact_rl_tools/snn_coding.cxx
?? exact_rl_tools/snn_coding.hxx
?? exact_rl_tools/test_cartpole_gymnasium.py
?? exact_rl_tools/test_snn_coding.cxx
?? exact_rl_tools/test_snn_rl_reproducibility.py
?? graphify-out/
?? scripts/base_run/snn_rl_coding.sh
?? scripts/validation/
?? var/
```

### Diff Summary
```text
AGENTS.md                                     |   4 +
 docs/rl_tools_snn.md                          |  11 +-
 docs/use_snn_implementations.md               |  10 +-
 exact_rl_tools/CMakeLists.txt                 |   9 +-
 exact_rl_tools/rl_environment.cxx             |  19 ++-
 exact_rl_tools/rl_environment.hxx             |   2 +
 exact_rl_tools/rl_evaluator.cxx               | 167 ++++++++++++++------------
 exact_rl_tools/rl_evaluator.hxx               |   8 +-
 exact_rl_tools/test_rl_tools_environments.cxx |  23 +++-
 examm/examm.cxx                               |  21 +++-
 examm/examm.hxx                               |   4 +-
 examm/island_speciation_strategy.cxx          |   1 +
 multithreaded/snn_rl_mt.cxx                   | 112 ++++++++++++++---
 rnn/izhikevich_node.cxx                       |   3 +
 rnn/izhikevich_node.hxx                       |   4 +
 rnn/lif_node.cxx                              |   8 +-
 rnn/lif_node.hxx                              |   1 +
 rnn/lif_paper_node.cxx                        |   3 +
 rnn/lif_paper_node.hxx                        |   4 +
 rnn/rnn.cxx                                   |  20 +++
 rnn/rnn.hxx                                   |   1 +
 rnn/rnn_genome.cxx                            |   6 +-
 rnn/rnn_genome.hxx                            |   1 +
 23 files changed, 326 insertions(+), 116 deletions(-)
```

### Recent Commits
```text
36b8333 (HEAD -> main, origin/main, origin/HEAD) Add Loyola comparison and session logs
b772791 Add session log for paper SNN RL merge
3d8fda8 Remove obsolete Python SNN prototype
3c86f51 Add paper-compatible SNN RL paths
9cf6c8f Add session logs for RL statistics and neuron trace work
```

## Verification
- ANNarchy 4.7.3: corrientes y trazas neuronales aisladas, comparación de intervalos; test_snn_coding y reproducibilidad aprobados; git diff --check

## Open Threads
_Not recorded._

## Next Steps
- Identificar revisión experimental y comparar red conectada y decodificación; diseñar ruta de entradas spiking y decidir protocolo para intervalos
