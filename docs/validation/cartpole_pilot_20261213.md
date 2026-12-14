# Piloto exploratorio de adaptaciones CartPole — 2026-12-13

## Protocolo

Se ejecutaron las ocho condiciones de la [matriz](../cartpole_snn_comparison.md), con tres corridas independientes por condición. Cada corrida usó una semilla (1337, 1338 o 1339) para RL y evolución, un hilo, dos islas de dos genomas, 20 candidatos evaluados, tres episodios por candidato, hasta 500 pasos por episodio y 50 pasos de simulación SNN por acción. No se usó búsqueda local ni optimización de hiperparámetros. Todas las rutas son adaptaciones, no reproducciones del artículo.

Para los encodings grandes se usaron 10 salidas por acción y, en coordenadas normalizadas, media 0,5, desviación 0,2 y semiancho 0,1 por variable. Para Schuman se usaron cinco bins y hasta cinco spikes. Los límites de normalización fueron `[-2.4,-10,-0.20944,-10]` y `[2.4,10,0.20944,10]`. Son elecciones exploratorias de EXACT, no parámetros verificados del artículo. Los encodings pequeños usan una salida por acción; todos usan conteo de spikes.

El manifiesto, argumentos completos, hash del ejecutable, estado de Git, diff de archivos rastreados, configuración efectiva, logs, genomas y trazas están en `test_output/cartpole_adaptations_pilot_20261213_193223/`. El script de lanzamiento es `scripts/base_run/cartpole_adaptations_pilot.py`; crea un directorio nuevo y no sobrescribe corridas.

## Resultado

Cada valor es el mejor retorno medio **observado durante entrenamiento** entre 20 candidatos, con tres episodios por candidato. La media de la última columna es descriptiva de tres semillas, no una medición independiente ni una comparación estadística con Loyola.

| Condición | Semilla 1337 | 1338 | 1339 | Media de los tres mejores | Empates en trazas de campeones |
|---|---:|---:|---:|---:|---:|
| L-S-IZH | 40,33 | 29,67 | 64,33 | 44,78 | 81/122 pasos |
| L-S-LIF | 21,67 | 18,67 | 19,67 | 20,00 | 65/65 |
| L-1-IZH | 21,67 | 18,67 | 19,67 | 20,00 | 65/65 |
| L-1-LIF | 21,67 | 18,67 | 19,67 | 20,00 | 65/65 |
| L-M-IZH | 21,67 | 18,67 | 19,67 | 20,00 | 65/65 |
| L-M-LIF | 21,67 | 18,67 | 19,67 | 20,00 | 65/65 |
| S-B-IZH | 21,67 | 18,67 | 19,67 | 20,00 | 65/65 |
| S-B-LIF | 21,67 | 18,67 | 19,67 | 20,00 | 65/65 |

Completaron las 24 corridas y cada una registró exactamente 20 candidatos. Las trazas de campeón son un episodio por corrida, no todos los episodios del entrenamiento: los empates se contaron comparando `raw_action_0` y `raw_action_1` en esos 24 episodios. En las siete condiciones con 65/65 empates, las acciones de esas trazas provienen del desempate aleatorio. Las salidas Izhikevich de los encodings grande y Schuman estuvieron silenciosas en esas trazas; LIF generó conteos simétricos. L-S-IZH tuvo salidas asimétricas en parte de sus trazas, pero también presentó numerosos empates.

La duración conjunta medida de las tres corridas por condición fue de aproximadamente 0,13 s para L-S-IZH, 0,13 s para L-S-LIF, 0,86–1,04 s para las cuatro condiciones grandes y 0,20–0,22 s para Schuman. Estas mediciones solo describen este piloto, hardware y longitud de episodios; no deben extrapolarse linealmente a agentes que sobrevivan más tiempo ni a la campaña completa.

## Interpretación y próximo paso

El piloto confirma que las ocho configuraciones se ejecutan y evidencia que los empates dominan las trazas de siete condiciones con este presupuesto y parámetros. No permite concluir que esas opciones no puedan aprender ni comparar sus desempeños con el artículo. Antes de una búsqueda Optuna costosa conviene hacer un ajuste exploratorio pequeño del escalado de pesos/topología y comprobar si disminuyen los empates, con el mismo presupuesto y semillas para todas las condiciones. Después se puede congelar un espacio de búsqueda y reservar semillas para evaluación.
