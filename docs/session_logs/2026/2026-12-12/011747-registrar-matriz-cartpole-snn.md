---
schema_version: 1
title: "Registrar matriz CartPole SNN"
trigger: "milestone"
timestamp: "2026-12-12T01:17:47-03:00"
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
  - "?? .graphifyignore"
  - "?? docs/cartpole_snn_comparison.md"
  - "?? docs/session_logs/2026/2026-12-03/155838-snn-encoding-and-decoding-catalog-integrated.md"
  - "?? docs/snn_coding.md"
  - "?? exact_rl_tools/snn_coding.cxx"
  - "?? exact_rl_tools/snn_coding.hxx"
  - "?? exact_rl_tools/test_snn_coding.cxx"
  - "?? graphify-out/"
  - "?? scripts/base_run/snn_rl_coding.sh"
diff_stat:
  - " AGENTS.md                         |   4 +"
  - " docs/rl_tools_snn.md              |   6 +-"
  - " docs/use_snn_implementations.md   |   6 +-"
  - " exact_rl_tools/CMakeLists.txt     |   9 +-"
  - " exact_rl_tools/rl_environment.cxx |  19 ++++-"
  - " exact_rl_tools/rl_environment.hxx |   2 +"
  - " exact_rl_tools/rl_evaluator.cxx   | 167 +++++++++++++++++++++-----------------"
  - " exact_rl_tools/rl_evaluator.hxx   |   8 +-"
  - " multithreaded/snn_rl_mt.cxx       |  85 +++++++++++++++----"
  - " rnn/izhikevich_node.cxx           |   3 +"
  - " rnn/izhikevich_node.hxx           |   4 +"
  - " rnn/lif_node.cxx                  |   8 +-"
  - " rnn/lif_node.hxx                  |   1 +"
  - " rnn/lif_paper_node.cxx            |   3 +"
  - " rnn/lif_paper_node.hxx            |   4 +"
  - " rnn/rnn.cxx                       |  20 +++++"
  - " rnn/rnn.hxx                       |   1 +"
  - " rnn/rnn_genome.cxx                |   6 +-"
  - " 18 files changed, 249 insertions(+), 107 deletions(-)"
recent_commits:
  - "36b8333 (HEAD -> main, origin/main, origin/HEAD) Add Loyola comparison and session logs"
  - "b772791 Add session log for paper SNN RL merge"
  - "3d8fda8 Remove obsolete Python SNN prototype"
  - "3c86f51 Add paper-compatible SNN RL paths"
  - "9cf6c8f Add session logs for RL statistics and neuron trace work"
---

# Registrar matriz CartPole SNN

## Goal
Documentar configuraciones de comparación y forma de registrar resultados

## What Changed
- Añadida matriz Loyola y Schuman y referencia en AGENTS.md

## Decisions
- Separar pilotos, ajuste y campaña final; validar límite de evaluaciones y semillas antes de comparaciones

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
?? .graphifyignore
?? docs/cartpole_snn_comparison.md
?? docs/session_logs/2026/2026-12-03/155838-snn-encoding-and-decoding-catalog-integrated.md
?? docs/snn_coding.md
?? exact_rl_tools/snn_coding.cxx
?? exact_rl_tools/snn_coding.hxx
?? exact_rl_tools/test_snn_coding.cxx
?? graphify-out/
?? scripts/base_run/snn_rl_coding.sh
```

### Diff Summary
```text
AGENTS.md                         |   4 +
 docs/rl_tools_snn.md              |   6 +-
 docs/use_snn_implementations.md   |   6 +-
 exact_rl_tools/CMakeLists.txt     |   9 +-
 exact_rl_tools/rl_environment.cxx |  19 ++++-
 exact_rl_tools/rl_environment.hxx |   2 +
 exact_rl_tools/rl_evaluator.cxx   | 167 +++++++++++++++++++++-----------------
 exact_rl_tools/rl_evaluator.hxx   |   8 +-
 multithreaded/snn_rl_mt.cxx       |  85 +++++++++++++++----
 rnn/izhikevich_node.cxx           |   3 +
 rnn/izhikevich_node.hxx           |   4 +
 rnn/lif_node.cxx                  |   8 +-
 rnn/lif_node.hxx                  |   1 +
 rnn/lif_paper_node.cxx            |   3 +
 rnn/lif_paper_node.hxx            |   4 +
 rnn/rnn.cxx                       |  20 +++++
 rnn/rnn.hxx                       |   1 +
 rnn/rnn_genome.cxx                |   6 +-
 18 files changed, 249 insertions(+), 107 deletions(-)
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
- git diff --check; revisión de conteo, semillas y parámetros en código

## Open Threads
_Not recorded._

## Next Steps
- Validar entorno y codificación; corregir control de presupuesto y semillas antes de piloto y Optuna
