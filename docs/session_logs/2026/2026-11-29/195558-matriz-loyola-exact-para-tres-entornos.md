---
schema_version: 1
title: "Matriz Loyola–EXACT para tres entornos"
trigger: "milestone"
timestamp: "2026-11-29T19:55:58-03:00"
timezone: "-03"
branch: "main"
head: "b772791a267966f9ac21ba2b90f2ff2ed6332b68"
dirty: true
tags: []
git_status:
  - "?? .graphifyignore"
  - "?? docs/comparacion_loyola_exact.md"
  - "?? graphify-out/"
diff_stat: []
recent_commits:
  - "b772791 (HEAD -> main, origin/main, origin/HEAD) Add session log for paper SNN RL merge"
  - "3d8fda8 Remove obsolete Python SNN prototype"
  - "3c86f51 Add paper-compatible SNN RL paths"
  - "9cf6c8f Add session logs for RL statistics and neuron trace work"
  - "c8a8e95 Add LIF neuron trace export for SNN RL runs"
---

# Matriz Loyola–EXACT para tres entornos

## Goal
Definir la comparación de RL con igual peso por entorno

## What Changed
- Documentada la matriz en docs/comparacion_loyola_exact.md

## Decisions
- Proponer codificación pequeña y ambos modelos en cada entorno

## Code State
- Branch: `main`
- HEAD: `b772791a267966f9ac21ba2b90f2ff2ed6332b68`
- Dirty worktree: `yes`

### Changed Files
```text
?? .graphifyignore
?? docs/comparacion_loyola_exact.md
?? graphify-out/
```

### Diff Summary
```text
(none)
```

### Recent Commits
```text
b772791 (HEAD -> main, origin/main, origin/HEAD) Add session log for paper SNN RL merge
3d8fda8 Remove obsolete Python SNN prototype
3c86f51 Add paper-compatible SNN RL paths
9cf6c8f Add session logs for RL statistics and neuron trace work
c8a8e95 Add LIF neuron trace export for SNN RL runs
```

## Verification
- Contrastados métodos y resultados publicados con el selector C++ de entornos y la documentación RL

## Open Threads
_Not recorded._

## Next Steps
- Validar CartPole e integrar Acrobot y Mountain Car con trayectorias de referencia
