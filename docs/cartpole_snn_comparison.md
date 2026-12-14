# Comparación SNN en CartPole: Loyola-Jara y Schuman

Registro de referencia para comparar EXAMM con los resultados de Loyola-Jara et al. y estudiar un encoding adicional inspirado en Schuman. Todos los encodings, decodings y modelos aquí son adaptaciones en EXACT; sus nombres identifican la fuente de inspiración y no garantizan equivalencia ni reproducción de los experimentos originales.

## Matriz experimental

En todas las condiciones se propone decodificar por conteo de spikes (`loyola_spike_count`) durante 50 ms por acción. Las seis primeras son adaptaciones inspiradas en las combinaciones de control de la [tabla 2 de Loyola-Jara et al.](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2026.1697163/full). La media y desviación estándar (DE) mostradas pertenecen al artículo, no a EXACT.

| ID | Encoding en EXACT | Neurona | Canales de entrada por variable | Salidas por acción | Loyola: retorno medio ± DE | Estado EXACT |
|---|---|---|---:|---:|---:|---|
| L-S-IZH | `loyola_signed_current` | `izhikevich` | 2 | 1 | 499,93 ± 0,35 | Pendiente |
| L-S-LIF | `loyola_signed_current` | `lif_paper` | 2 | 1 | 120,45 ± 34,76 | Pendiente |
| L-1-IZH | `loyola_large_single_spike` | `izhikevich` | 20 | 10 | 343,76 ± 106,22 | Pendiente |
| L-1-LIF | `loyola_large_single_spike` | `lif_paper` | 20 | 10 | 24,69 ± 0,66 | Pendiente |
| L-M-IZH | `loyola_large_multi_spike` | `izhikevich` | 20 | 10 | 375,95 ± 103,08 | Pendiente |
| L-M-LIF | `loyola_large_multi_spike` | `lif_paper` | 20 | 10 | 289,13 ± 105,54 | Pendiente |
| S-B-IZH | `schuman_binning_spike_train` | `izhikevich` | K, por definir | 1, propuesto | Sin referencia directa equivalente | Pendiente |
| S-B-LIF | `schuman_binning_spike_train` | `lif_paper` | K, por definir | 1, propuesto | Sin referencia directa equivalente | Pendiente |

Para las condiciones grandes de múltiples spikes, el artículo indica corriente 20 para Izhikevich y 75 para LIF. Los centros gaussianos, anchos de intervalo y demás detalles deben contrastarse con el código de referencia. En Schuman se propone fijar previamente K, el máximo de spikes y los límites de normalización; es una adaptación de binning y longitud de tren de spikes, no una reproducción de todas las variantes de [Schuman et al.](https://www.osti.gov/servlets/purl/1607189). Ver [catálogo y limitaciones de implementación](snn_coding.md).

La [comparación con el código recuperado de Loyola](validation/cartpole_loyola.md) detectó diferencias importantes en la señal de entrada pequeña, los intervalos grandes, el número de salidas y el horizonte del código de referencia. Identificar la revisión y validar una red conectada permitirá precisar esas diferencias; las condiciones actuales son adaptaciones.

La [auditoría de revisiones y configuraciones](validation/cartpole_loyola_revision_audit.md) encontró candidatos parciales, pero ninguna revisión confirmada para las seis condiciones publicadas.

Los encodings `loyola_interval_single_spike` y `loyola_temporal_latency`, y el decoder `loyola_first_spike`, se describen en el artículo para clasificación; no integran esta matriz principal de CartPole.

## Protocolo de referencia y pendientes

- El artículo evalúa cada candidato con 100 episodios, usa 50 ms por decisión y reporta 31 corridas independientes tras ajustar hiperparámetros; en la campaña final usa población 50 y 50 generaciones. El límite de CartPole es 500 pasos.
- Objetivo nominal para EXACT: 2.500 evaluaciones por corrida y población total 50; verificar el conteo real. Las islas de EXAMM no equivalen a generaciones de NEAT.
- Validar frente a Gymnasium y ANNarchy la física, las trayectorias, los modelos neuronales, los encodings, los desempates y los reinicios. Fijar versiones y commit de referencia.
- CartPole fue contrastado con Gymnasium 1.1.1 usando estados y acciones comunes: cada transición se comparó tras restaurar el estado EXACT en Gymnasium, para evitar divergencia acumulativa por redondeo. Se verificaron recompensa, término y límite de 500 pasos. Los generadores de reinicio usan algoritmos distintos; una misma semilla no produce el mismo estado inicial. La observación de Gymnasium se devuelve como `float32` y EXACT usa `double`.
- En `snn_rl_mt`, `--max_genomes` limita los candidatos despachados; cada evaluación completada produce una fila de `rl_fitness_log.csv`. Con límite de tiempo también activo, la corrida puede terminar antes. Las evaluaciones adicionales de búsqueda local se cuentan aparte.
- `--rl_evolution_seed` controla la evolución y la inicialización del genoma; por defecto toma `--rl_seed`, que controla los episodios y el coding. Se guardan ambas en `snn_coding_config.txt`. Se comprobó la repetición con un hilo, configuración inicial por defecto y sin búsqueda local; con varios hilos el orden de llegada puede variar. Otras configuraciones, bibliotecas y plataformas requieren validación propia.
- Las condiciones de Schuman y sus parámetros se fijarán antes de la campaña. Ejecutar sin búsqueda local en la comparación principal; conservar configuración, trazas y artefactos.
- Definir y congelar por adelantado el presupuesto de ajuste, la selección del campeón y las semillas de ajuste y evaluación. Documentar toda diferencia con el protocolo publicado.

## Registro de pruebas y resultados

Agregar una fila por prueba o conjunto de corridas. Mantener separados pilotos, ajuste y resultados finales; enlazar los artefactos y registrar cambios de protocolo. No sustituir los resultados anteriores.

| Fecha | ID | Etapa | Semillas y corridas | Evaluaciones / episodios | Retorno y dispersión | Artefactos | Observaciones |
|---|---|---|---|---|---|---|---|
| 2026-12-12 | Todas | Validación de componentes | Casos deterministas; no es entrenamiento | 1.009 transiciones de CartPole; pruebas cortas de presupuesto | No aplica | `exact_rl_tools/test_cartpole_gymnasium.py`, `exact_rl_tools/test_snn_coding.cxx`, `exact_rl_tools/test_snn_rl_reproducibility.py` | Gymnasium 1.1.1: coincidencia de un paso desde cada estado común, incluyendo 2 truncamientos a 500. Se validaron las propiedades implementadas de los encodings; aún falta paridad con ANNarchy y parámetros publicados de intervalos grandes. Presupuestos 20 y 2 con 1 y 4 hilos; repetición y cambio de semilla con 1 hilo. |
| 2026-12-12 | Loyola | Validación de referencia | ANNarchy 4.7.3, commit `b6b1b6d` | 50 pasos × 4 corrientes × 2 modelos; 3 casos de intervalos | No aplica | [Informe y trazas](validation/cartpole_loyola.md) | Corrientes pequeñas y dinámica neuronal aislada coinciden; la señal de salida de las entradas y la pertenencia de intervalos difieren. La revisión usada en el artículo no está identificada. |
| 2026-12-13 | Loyola | Auditoría histórica | 13 ramas remotas recuperadas; blobs Git alcanzables | 594 blobs de configuración y 29 bases SQLite históricas | Sin entrenamiento nuevo | [Informe y manifiesto](validation/cartpole_loyola_revision_audit.md) | `3e13cae` es candidata parcial por mecánica Small-IZH; `32bdb96` conserva los 11 hiperparámetros publicados con protocolo distinto. Ninguna confirmada. |
| 2026-12-13 | L-S-IZH | Red conectada sintética | ANNarchy 4.7.3; referencia `3e13cae` | 3 observaciones × 50 pasos; dos salidas | Sin entrenamiento | [Informe y trazas](validation/cartpole_loyola_connected.md) | La ruta pasante difiere de las entradas spiking; el control spiking coincide en entradas y conteos de estos ejemplos, pero difiere temporalmente en conductancias y spikes de salida. |
| 2026-12-13 | Todas | Piloto exploratorio | 3 semillas × 8 condiciones | 20 candidatos × 3 episodios por corrida; máximo 500 pasos | L-S-IZH: media de mejores 44,78; otras condiciones 20,00 | [Informe](validation/cartpole_pilot_20261213.md), `test_output/cartpole_adaptations_pilot_20261213_193223/` | 24 corridas completas. Siete condiciones mostraron empate en todos los pasos de las trazas de campeones; no es comparación estadística ni evaluación independiente. |
| 2026-12-13 | L-S-IZH / L-S-LIF | Ajuste exploratorio escala y topología | 3 semillas × 2 modelos × 2 escalas × 2 topologías | 20 candidatos × 3 episodios; 100 episodios adicionales por campeón | Media adicional: IZH 33,67–92,88; LIF 22,80–65,79 | [Informe](validation/cartpole_scale_topology_20261213.md), `test_output/cartpole_scale_topology_20261213_194102/` | 24 corridas; los 24 campeones reprodujeron su fitness de entrenamiento. La conexión directa a escala 1 redujo empates y mostró indicios favorables; muestra pequeña, evaluación diagnóstica. |
| 2026-12-14 | Todas | Búsqueda acotada | 4 configuraciones × 3 semillas × 8 condiciones | 20 candidatos × 3 episodios por corrida; 240 candidatos por condición | Media de campeones de entrenamiento: pequeñas 52,89 y 94,44; restantes 21,11 | [Informe](validation/cartpole_bounded_search_20261214.md), `test_output/cartpole_bounded_search_20261214_000858/` | 96 corridas completas; las seis variantes grande/Schuman empataron en sus 4 puntos y trazas observadas. Semillas finales 900000–900099 sin usar. |
| 2026-12-14 | Grandes / Schuman | Ajuste de inicialización | 3 métodos × 3 semillas × 6 condiciones | 20 candidatos × 3 episodios; 180 candidatos por condición | Media de campeones en entrenamiento 21,11 en cada combinación | [Informe](validation/cartpole_initialization_search_20261214.md), `test_output/cartpole_initialization_search_20261214_002545/` | 54 corridas completas; 58/58 pasos empatados por condición y método en las trazas. Ningún método demostró ventaja; semillas finales sin usar. |
| 2026-12-14 | Todas | Campaña final en curso | 31 corridas por condición; semillas de entrenamiento `50000 + 100*i` | 2.500 candidatos × 100 episodios por corrida; 100 episodios reservados por campeón | Pendiente | `test_output/cartpole_final_campaign_20261214_151507/`; `scripts/base_run/cartpole_final_campaign.py` | Las seis condiciones grandes/Schuman se mantienen como controles; resultados parciales no son conclusiones finales. La configuración de coding de cada corrida se conserva para reevaluar el campeón. |

Para cada campaña final, registrar también intervalo de confianza, tasa de éxito, costo, tamaño de red, commit y configuración completa. Diferenciar el retorno usado para seleccionar el campeón del obtenido en episodios reservados.
