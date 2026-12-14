# Búsqueda acotada de adaptaciones CartPole — 2026-12-14

## Protocolo

Se ejecutó una cuadrícula exploratoria, no Optuna, para las ocho condiciones de la [matriz](../cartpole_snn_comparison.md). Cada condición recibió exactamente cuatro configuraciones: `--rl_seed_hidden_nodes` en `{4, 8}` y `--num_mutations` en `{1, 2}`. Cada configuración se entrenó con tres semillas de RL y evolución (`4001`, `4011`, `4021`), 20 candidatos y tres episodios por candidato; máximo 500 pasos por episodio y 50 pasos SNN por acción. Se usó un hilo, dos islas de tamaño dos y ninguna búsqueda local. Las semillas de episodios 900000–900099 quedan reservadas para una evaluación final futura y no se usaron aquí. También deben definirse semillas evolutivas nuevas para las corridas finales.

En total: 4 configuraciones × 3 corridas × 20 candidatos = **240 candidatos por condición**, 96 corridas y 1.920 candidatos. Las semillas emparejan la configuración inicial de las corrientes y el entorno entre variantes, pero las trayectorias evolutivas no quedan emparejadas exactamente al cambiar la topología. El trabajo exploratorio anterior tuvo mayor profundidad para el encoding pequeño; la igualdad de presupuesto se refiere a esta búsqueda, no a todo el proceso de investigación.

Se conservaron las configuraciones de coding del piloto anterior: en las variantes grandes, 10 salidas por acción, media 0,5, desviación 0,2 y semiancho 0,1 por variable en coordenadas normalizadas; en Schuman, cinco bins y hasta cinco spikes; límites `[-2.4,-10,-0.20944,-10]` y `[2.4,10,0.20944,10]`. Son elecciones exploratorias de EXACT, no una reproducción de Loyola ni valores confirmados del artículo.

Para el encoding pequeño se fijó conexión directa, escala 1 y límite de pesos 100, con base en el ensayo anterior. Los otros encodings mantienen su topología y opciones disponibles; la diferencia de conexiones y de tratamiento de pesos afecta la comparación. Los modelos, encodings y decodings son adaptaciones.

La selección automática en cada condición usa el mayor promedio de los tres mejores retornos de entrenamiento (uno por corrida). Si hay empate exacto, selecciona el primer punto de la cuadrícula. Se usa solo para decidir qué inspeccionar: es una métrica ruidosa y optimista, calculada sobre los mismos episodios de entrenamiento; no es una evaluación independiente.

## Resultado

| Condición | Ocultas seleccionadas | Mutaciones | Media de campeones en entrenamiento | Empates en trazas de campeones |
|---|---:|---:|---:|---:|
| L-S-IZH | 4 | 2 | 52,89 | 21/184 |
| L-S-LIF | 4 | 1 | 94,44 | 12/129 |
| L-1-IZH | 4 | 1 | 21,11 | 58/58 |
| L-1-LIF | 4 | 1 | 21,11 | 58/58 |
| L-M-IZH | 4 | 1 | 21,11 | 58/58 |
| L-M-LIF | 4 | 1 | 21,11 | 58/58 |
| S-B-IZH | 4 | 1 | 21,11 | 58/58 |
| S-B-LIF | 4 | 1 | 21,11 | 58/58 |

Para las seis últimas condiciones **los cuatro puntos de la cuadrícula empataron** en la métrica de selección; `(4,1)` es el primer punto, no una configuración demostrada superior. En todas sus trazas de campeones hubo empate de conteos en cada paso observado. Cada traza cubre solo un episodio por corrida; no mide la tasa de empate sobre todos los episodios de entrenamiento ni sobre una evaluación final.

Las dos variantes pequeñas mostraron señales asimétricas en parte de sus trazas. Sus promedios de entrenamiento no deben interpretarse como una comparación concluyente entre modelos ni contra los resultados de Loyola. Las seis condiciones restantes funcionaron técnicamente, pero esta cuadrícula no consiguió diferenciar sus salidas en las trazas observadas; es un hallazgo del presupuesto y configuraciones ensayados, no prueba de que sean incapaces de aprender.

## Artefactos y próximo paso

Los argumentos por corrida, configuraciones efectivas, trazas, genomas, hash del ejecutable, diff rastreado y selección están en `test_output/cartpole_bounded_search_20261214_000858/`. El lanzador es `scripts/base_run/cartpole_bounded_search.py` y no sobrescribe directorios existentes. Las 96 corridas finalizaron y cada una registró 20 evaluaciones.

Antes de una campaña final, conviene aplicar un ajuste acotado y comparable a la señal de entrada/salida o a la inicialización de las seis condiciones empatadas, o conservarlas como controles documentando su limitación. No conviene concluir que el primer punto de la cuadrícula sea óptimo. Una campaña final debe congelar parámetros, usar semillas evolutivas nuevas y evaluar campeones en los episodios reservados u otro conjunto independiente, con presupuesto equivalente y las diferencias con Loyola explícitas.
