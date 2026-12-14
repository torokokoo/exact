# Ajuste breve de inicialización para CartPole

## Propósito y diseño

Se investigó si cambiar la inicialización de pesos ayuda a las seis condiciones grande y Schuman que quedaron empatadas en la [búsqueda acotada](cartpole_bounded_search_20261214.md). Son adaptaciones de EXACT; la prueba no reproduce la implementación de Loyola.

Cada condición se ejecutó con `--weight_initialize xavier`, `random` y `kaiming`. Para cada método se usaron las mismas tres semillas de RL y evolución (`4001`, `4011`, `4021`), 20 candidatos, tres episodios por candidato, horizonte 500, 50 pasos SNN por acción, cuatro neuronas ocultas iniciales y una mutación. Se mantuvieron dos islas de tamaño dos, un hilo, herencia y componentes mutados `lamarckian`, sin búsqueda local. Las configuraciones de entradas y salidas son las mismas de la búsqueda anterior. Las semillas finales de episodios `900000–900099` permanecen reservadas y no se usaron.

Cada condición recibió 3 métodos × 3 corridas × 20 candidatos = **180 candidatos**. En total se ejecutaron 54 corridas y 1.080 candidatos. Xavier es el control con el que se puede contrastar la búsqueda anterior; las otras dos son alternativas. Las semillas comunes no garantizan trayectorias evolutivas idénticas. El presupuesto igual aplica a este ajuste, no elimina las diferencias de exploración previas entre condiciones.

## Resultados

Para las seis condiciones y cada uno de los tres métodos, la media de los mejores retornos de entrenamiento por semilla fue **21,11**, y en las trazas de los tres campeones hubo **58 empates en 58 pasos**. Cada traza corresponde a un episodio por corrida; no se midió la tasa de empates de todos los episodios ni se hicieron evaluaciones finales.

| Condición | Xavier: empates | Aleatoria: empates | Kaiming: empates | Observación sobre las salidas en las trazas |
|---|---:|---:|---:|---|
| L-1-IZH | 58/58 | 58/58 | 58/58 | Ambos conteos fueron cero en los 58 pasos. |
| L-1-LIF | 58/58 | 58/58 | 58/58 | Conteos iguales, no silenciosos. |
| L-M-IZH | 58/58 | 58/58 | 58/58 | Ambos conteos fueron cero en los 58 pasos. |
| L-M-LIF | 58/58 | 58/58 | 58/58 | Conteos iguales, no silenciosos. |
| S-B-IZH | 58/58 | 58/58 | 58/58 | Ambos conteos fueron cero en los 58 pasos. |
| S-B-LIF | 58/58 | 58/58 | 58/58 | Conteos iguales, no silenciosos. |

Se comprobaron pesos distintos en los campeones de muestra de las tres inicializaciones; el resultado idéntico no se debe simplemente a que se haya ejecutado el mismo valor de inicialización en todos los comandos. Los 54 procesos finalizaron y cada uno registró 20 candidatos.

Este resultado negativo solo corresponde a estas configuraciones, semillas y presupuesto. No demuestra que los encodings sean incapaces de aprender. Tampoco permite distinguir los métodos por retorno o empates, de modo que no se selecciona un ganador por desempate arbitrario.

## Artefactos y continuación

El manifiesto, argumentos, logs, genomas, trazas y resumen están en `test_output/cartpole_initialization_search_20261214_002545/`; el lanzador es `scripts/base_run/cartpole_initialization_search.py`. El análisis detallado del mecanismo que produce la simetría puede hacerse por separado si aporta a la tesis. Como alternativa práctica, las condiciones pueden mantenerse como controles con su limitación documentada y proceder a una evaluación final de las configuraciones congeladas, usando semillas evolutivas nuevas y episodios finales reservados.
