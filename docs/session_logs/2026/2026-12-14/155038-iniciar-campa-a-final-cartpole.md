---
schema_version: 1
title: "Iniciar campaña final CartPole"
trigger: "milestone"
timestamp: "2026-12-14T15:50:38-03:00"
timezone: "-03"
branch: "main"
head: "36b83332d4925b7ef14931819ed86ddaed60a819"
dirty: true
tags: []
git_status:
  - " M AGENTS.md"
  - " M docs/executables.md"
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
  - " M scripts/base_run/snn_rl_cartpole_izhikevich_small.sh"
  - " M scripts/base_run/snn_rl_cartpole_lif_paper_small.sh"
  - "?? .graphifyignore"
  - "?? docs/cartpole_snn_comparison.md"
  - "?? docs/session_logs/2026/2026-12-03/155838-snn-encoding-and-decoding-catalog-integrated.md"
  - "?? docs/session_logs/2026/2026-12-12/"
  - "?? docs/session_logs/2026/2026-12-13/"
  - "?? docs/session_logs/2026/2026-12-14/"
  - "?? docs/snn_coding.md"
  - "?? docs/validation/"
  - "?? exact_rl_tools/evaluate_cartpole_coding.cxx"
  - "?? exact_rl_tools/evaluate_cartpole_small.cxx"
  - "?? exact_rl_tools/probe_loyola_connected.cxx"
  - "?? exact_rl_tools/snn_coding.cxx"
  - "?? exact_rl_tools/snn_coding.hxx"
  - "?? exact_rl_tools/test_cartpole_gymnasium.py"
  - "?? exact_rl_tools/test_snn_coding.cxx"
  - "?? exact_rl_tools/test_snn_rl_reproducibility.py"
  - "?? graphify-out/"
  - "?? scripts/base_run/cartpole_adaptations_pilot.py"
  - "?? scripts/base_run/cartpole_bounded_search.py"
  - "?? scripts/base_run/cartpole_final_campaign.py"
  - "?? scripts/base_run/cartpole_initialization_search.py"
  - "?? scripts/base_run/cartpole_small_scale_topology_pilot.py"
  - "?? scripts/base_run/evaluate_cartpole_small_pilot.py"
  - "?? scripts/base_run/snn_rl_coding.sh"
  - "?? scripts/base_run/summarize_cartpole_final.py"
  - "?? scripts/validation/"
  - "?? var/"
diff_stat:
  - " AGENTS.md                                          |   4 +"
  - " docs/executables.md                                |   2 +-"
  - " docs/rl_tools_snn.md                               |  17 ++-"
  - " docs/use_snn_implementations.md                    |  18 ++-"
  - " exact_rl_tools/CMakeLists.txt                      |  18 ++-"
  - " exact_rl_tools/rl_environment.cxx                  |  19 ++-"
  - " exact_rl_tools/rl_environment.hxx                  |   2 +"
  - " exact_rl_tools/rl_evaluator.cxx                    | 167 ++++++++++++---------"
  - " exact_rl_tools/rl_evaluator.hxx                    |   8 +-"
  - " exact_rl_tools/test_rl_tools_environments.cxx      |  23 ++-"
  - " examm/examm.cxx                                    |  21 ++-"
  - " examm/examm.hxx                                    |   4 +-"
  - " examm/island_speciation_strategy.cxx               |   1 +"
  - " multithreaded/snn_rl_mt.cxx                        | 112 +++++++++++---"
  - " rnn/izhikevich_node.cxx                            |   3 +"
  - " rnn/izhikevich_node.hxx                            |   6 +"
  - " rnn/lif_node.cxx                                   |   8 +-"
  - " rnn/lif_node.hxx                                   |   1 +"
  - " rnn/lif_paper_node.cxx                             |   3 +"
  - " rnn/lif_paper_node.hxx                             |   4 +"
  - " rnn/rnn.cxx                                        |  20 +++"
  - " rnn/rnn.hxx                                        |   1 +"
  - " rnn/rnn_genome.cxx                                 |   6 +-"
  - " rnn/rnn_genome.hxx                                 |   1 +"
  - " .../base_run/snn_rl_cartpole_izhikevich_small.sh   |   2 +-"
  - " .../base_run/snn_rl_cartpole_lif_paper_small.sh    |   2 +-"
  - " 26 files changed, 347 insertions(+), 126 deletions(-)"
recent_commits:
  - "36b8333 (HEAD -> main, origin/main, origin/HEAD) Add Loyola comparison and session logs"
  - "b772791 Add session log for paper SNN RL merge"
  - "3d8fda8 Remove obsolete Python SNN prototype"
  - "3c86f51 Add paper-compatible SNN RL paths"
  - "9cf6c8f Add session logs for RL statistics and neuron trace work"
---

# Iniciar campaña final CartPole

## Goal
Ejecutar 31 corridas finales por condición con evaluación de semillas reservadas

## What Changed
- Agregado evaluador de coding general, comprobados 24 campeones históricos, lanzada campaña de 248 corridas con manifiesto y evaluación separada

## Decisions
- Usar 2500 candidatos y 100 episodios; cuatro corridas en paralelo con un hilo por evolución; no presentar parciales como finales

## Code State
- Branch: `main`
- HEAD: `36b83332d4925b7ef14931819ed86ddaed60a819`
- Dirty worktree: `yes`

### Changed Files
```text
M AGENTS.md
 M docs/executables.md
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
 M scripts/base_run/snn_rl_cartpole_izhikevich_small.sh
 M scripts/base_run/snn_rl_cartpole_lif_paper_small.sh
?? .graphifyignore
?? docs/cartpole_snn_comparison.md
?? docs/session_logs/2026/2026-12-03/155838-snn-encoding-and-decoding-catalog-integrated.md
?? docs/session_logs/2026/2026-12-12/
?? docs/session_logs/2026/2026-12-13/
?? docs/session_logs/2026/2026-12-14/
?? docs/snn_coding.md
?? docs/validation/
?? exact_rl_tools/evaluate_cartpole_coding.cxx
?? exact_rl_tools/evaluate_cartpole_small.cxx
?? exact_rl_tools/probe_loyola_connected.cxx
?? exact_rl_tools/snn_coding.cxx
?? exact_rl_tools/snn_coding.hxx
?? exact_rl_tools/test_cartpole_gymnasium.py
?? exact_rl_tools/test_snn_coding.cxx
?? exact_rl_tools/test_snn_rl_reproducibility.py
?? graphify-out/
?? scripts/base_run/cartpole_adaptations_pilot.py
?? scripts/base_run/cartpole_bounded_search.py
?? scripts/base_run/cartpole_final_campaign.py
?? scripts/base_run/cartpole_initialization_search.py
?? scripts/base_run/cartpole_small_scale_topology_pilot.py
?? scripts/base_run/evaluate_cartpole_small_pilot.py
?? scripts/base_run/snn_rl_coding.sh
?? scripts/base_run/summarize_cartpole_final.py
?? scripts/validation/
?? var/
```

### Diff Summary
```text
AGENTS.md                                          |   4 +
 docs/executables.md                                |   2 +-
 docs/rl_tools_snn.md                               |  17 ++-
 docs/use_snn_implementations.md                    |  18 ++-
 exact_rl_tools/CMakeLists.txt                      |  18 ++-
 exact_rl_tools/rl_environment.cxx                  |  19 ++-
 exact_rl_tools/rl_environment.hxx                  |   2 +
 exact_rl_tools/rl_evaluator.cxx                    | 167 ++++++++++++---------
 exact_rl_tools/rl_evaluator.hxx                    |   8 +-
 exact_rl_tools/test_rl_tools_environments.cxx      |  23 ++-
 examm/examm.cxx                                    |  21 ++-
 examm/examm.hxx                                    |   4 +-
 examm/island_speciation_strategy.cxx               |   1 +
 multithreaded/snn_rl_mt.cxx                        | 112 +++++++++++---
 rnn/izhikevich_node.cxx                            |   3 +
 rnn/izhikevich_node.hxx                            |   6 +
 rnn/lif_node.cxx                                   |   8 +-
 rnn/lif_node.hxx                                   |   1 +
 rnn/lif_paper_node.cxx                             |   3 +
 rnn/lif_paper_node.hxx                             |   4 +
 rnn/rnn.cxx                                        |  20 +++
 rnn/rnn.hxx                                        |   1 +
 rnn/rnn_genome.cxx                                 |   6 +-
 rnn/rnn_genome.hxx                                 |   1 +
 .../base_run/snn_rl_cartpole_izhikevich_small.sh   |   2 +-
 .../base_run/snn_rl_cartpole_lif_paper_small.sh    |   2 +-
 26 files changed, 347 insertions(+), 126 deletions(-)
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
- Reevaluación de 24 campeones de ocho condiciones coincide con entrenamiento; pruebas cortas de 100 episodios; compilación, py_compile y git diff --check

## Open Threads
_Not recorded._

## Next Steps
- Esperar 248 resultados, verificar replays y resumir distribuciones; tiempo preliminar 43 horas CPU en serie, posiblemente mayor
