# Comparación de EXAMM y NEAT en tres entornos de control

**Pregunta de tesis propuesta.** Con el mismo modelo neuronal, codificación y presupuesto de evaluación, ¿qué retorno alcanzan las redes evolucionadas por EXAMM en CartPole, Acrobot y Mountain Car frente a las redes NEAT de Loyola-Jara et al.? Cada entorno aporta un resultado principal y recibe el mismo número de corridas por configuración.

## Matriz por entorno

Referencias para la codificación pequeña. Los valores con ± son media y desviación estándar publicadas. En los tres entornos, mayor retorno es mejor. [Artículo, tablas 2 y 5 y sección 3.3](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2026.1697163/full)

| Entorno y objetivo | NEAT · LIF | NEAT · Izhikevich | Estado de EXACT y condición para comparar |
|---|---:|---:|---|
| CartPole · mantener la pértiga en equilibrio | 120,45 ± 34,76 | 499,93 ± 0,35 | Implementado con física propia. Hay corridas exploratorias que alcanzan 500. Validar trayectorias y retorno contra Gymnasium desde estados iniciales comunes. |
| Acrobot · elevar el extremo del brazo hasta la altura objetivo | −101,32 ± 12,21 | −120,24 ± 41,10 | Falta en el ejecutable de RL. Integrar el entorno y verificar observaciones angulares, correspondencia entre salidas y torques, recompensa y término al alcanzar el objetivo. |
| Mountain Car · alcanzar la cima acumulando impulso | −200 en la búsqueda de hiperparámetros | −102,25 ± 3,57 | Falta en el ejecutable de RL. Integrar la versión discreta y verificar las fuerzas aplicadas, los límites de posición y velocidad y el retorno al alcanzar la meta o agotar el horizonte. |

Para Mountain Car, la publicación presenta la distribución de 31 corridas para Izhikevich pequeño. El −200 de LIF describe la búsqueda de hiperparámetros y debe conservar esa etiqueta al graficar. [Sección 3.3 y figura 5](https://pmc.ncbi.nlm.nih.gov/articles/PMC12920585/)

## Matriz metodológica común

| Dimensión | Loyola-Jara et al. | EXACT y decisión experimental propuesta |
|---|---|---|
| Evolución | NEAT con especiación y simulación en ANNarchy | EXAMM con islas. Identificar esta diferencia como la variable de interés. Usar evolución sin SPSA en la comparación principal. |
| Neuronas y codificación | LIF e Izhikevich. Codificación pequeña con dos canales por variable según signo. También estudian codificación grande con uno o múltiples spikes. | Empezar con las seis combinaciones de tres entornos y dos neuronas usando la codificación pequeña. Comparar trazas de entrada, potencial y spikes para una observación fija. Cubrir las variantes grandes requeriría implementar sus codificadores y decodificadores en los tres entornos. |
| Elección de acción | Conteo de spikes durante 50 ms. La descripción general ejemplifica dos salidas. | EXACT usa 50 pasos y entradas de corriente. Verificar la duración efectiva, el reinicio del estado, la asignación de salidas a acciones y la regla de desempate contra el código de los autores para cada tarea. |
| Medida de desempeño | Retorno medio de 100 episodios por candidato | Los scripts cortos de CartPole usan tres. Configurar 100 en la comparación con el artículo. Registrar por separado el retorno del campeón en episodios reservados para medir generalización. |
| Presupuesto y ajuste | 100 configuraciones de hiperparámetros mediante Optuna. Tras el ajuste, 31 corridas con población de 50 durante 50 generaciones. | Fijar el presupuesto de ajuste de EXAMM y documentar diferencias. Usar 2.500 candidatos como referencia nominal por corrida, verificar evaluaciones efectivas y registrar episodios y pasos. |
| Análisis | Distribución del desempeño entre corridas independientes | Reportar por entorno y modelo la media, desviación estándar e intervalo de confianza entre corridas. Cada corrida aporta un campeón. Mostrar los tres entornos con igual espacio y sus propias escalas de retorno. |

Fuentes para contrastar el protocolo con la implementación: [métodos del artículo](https://pmc.ncbi.nlm.nih.gov/articles/PMC12920585/), [código de los autores](https://github.com/bastianloyola/ANNarchy-NEAT), [documentación local de RL](rl_tools_snn.md), [selector de entornos](../exact_rl_tools/rl_environment.cxx) y [evaluador de políticas](../exact_rl_tools/rl_evaluator.cxx).

## Hitos para cerrar la comparación

1. Fijar versión de Gymnasium y revisión del código de referencia. Para cada entorno guardar una trayectoria corta con estado inicial, acciones, observaciones, retornos y motivo de término. Validar las tres implementaciones contra esas referencias.
2. Ejecutar un piloto de tres semillas por cada una de las seis combinaciones. Verificar signo del fitness, empates, reproducibilidad y costo por candidato. Guardar configuración, semillas, genoma y retorno por episodio. Usar el piloto para estimar recursos.
3. Congelar presupuesto, semillas y métricas. Con 31 corridas por combinación, la campaña pequeña comprende 186 corridas de EXAMM. Comparar sus distribuciones con los resúmenes publicados y etiquetar toda diferencia de protocolo. Para una comparación directa bajo un evaluador común, volver a evaluar también las políticas de referencia, si están disponibles.
