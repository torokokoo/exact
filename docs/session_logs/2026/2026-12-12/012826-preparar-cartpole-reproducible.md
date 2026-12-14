---
schema_version: 1
title: "Preparar CartPole reproducible"
trigger: "milestone"
timestamp: "2026-12-12T01:28:26-03:00"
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
  - "?? exact_rl_tools/snn_coding.cxx"
  - "?? exact_rl_tools/snn_coding.hxx"
  - "?? exact_rl_tools/test_cartpole_gymnasium.py"
  - "?? exact_rl_tools/test_snn_coding.cxx"
  - "?? exact_rl_tools/test_snn_rl_reproducibility.py"
  - "?? graphify-out/"
  - "?? scripts/base_run/snn_rl_coding.sh"
diff_stat:
  - " AGENTS.md                                     |   4 +"
  - " docs/rl_tools_snn.md                          |   7 +-"
  - " docs/use_snn_implementations.md               |   6 +-"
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
  - " 23 files changed, 320 insertions(+), 114 deletions(-)"
recent_commits:
  - "36b8333 (HEAD -> main, origin/main, origin/HEAD) Add Loyola comparison and session logs"
  - "b772791 Add session log for paper SNN RL merge"
  - "3d8fda8 Remove obsolete Python SNN prototype"
  - "3c86f51 Add paper-compatible SNN RL paths"
  - "9cf6c8f Add session logs for RL statistics and neuron trace work"
---

# Preparar CartPole reproducible

## Goal
Validar CartPole y coding y controlar presupuesto y semillas del piloto SNN

## What Changed
- Control de candidatos al despacho en snn_rl_mt; semilla evolutiva explícita para generación, mutación e inicialización; pruebas de Gymnasium y reproducibilidad; registro experimental actualizado

## Decisions
- Mantener ejecuciones reproducibles con un trabajador; múltiples trabajadores cumplen presupuesto pero no garantizan orden; codificación grande requiere parámetros y paridad ANNarchy aún no verificados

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
?? exact_rl_tools/snn_coding.cxx
?? exact_rl_tools/snn_coding.hxx
?? exact_rl_tools/test_cartpole_gymnasium.py
?? exact_rl_tools/test_snn_coding.cxx
?? exact_rl_tools/test_snn_rl_reproducibility.py
?? graphify-out/
?? scripts/base_run/snn_rl_coding.sh
```

### Diff Summary
```text
AGENTS.md                                     |   4 +
 docs/rl_tools_snn.md                          |   7 +-
 docs/use_snn_implementations.md               |   6 +-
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
 23 files changed, 320 insertions(+), 114 deletions(-)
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
- build_rl: snn_rl_mt, examm_mt, test_snn_coding, test_rl_tools_environments; Gymnasium 1.1.1: 1009 transiciones; prueba de 1 y 4 hilos y repetición de LIF e Izhikevich; git diff --check

## Open Threads
_Not recorded._

## Next Steps
- Recuperar referencia ANNarchy, contrastar parámetros y trazas de encodings y realizar el piloto con configuración congelada
