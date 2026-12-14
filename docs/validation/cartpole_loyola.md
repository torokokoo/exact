# Validación del código de Loyola frente a EXACT

## Fuente y alcance

Se recuperó [ANNarchy-NEAT, commit `b6b1b6d6296272d6cd8181f38b35efa5536f2835`](https://github.com/bastianloyola/ANNarchy-NEAT/tree/b6b1b6d6296272d6cd8181f38b35efa5536f2835), HEAD de `main` al consultar el repositorio el 12 de diciembre de 2026. El archivo estudiado es [`NEAT/annarchy.py`](https://github.com/bastianloyola/ANNarchy-NEAT/blob/b6b1b6d6296272d6cd8181f38b35efa5536f2835/NEAT/annarchy.py). No se ha demostrado que este commit sea el utilizado para producir las tablas del artículo. Existen otras ramas con cambios posteriores: no mezclar sus resultados sin identificarlas.

Se compararon las asignaciones de corriente ejecutando las funciones originales con un entorno y monitor controlados, y se simularon las definiciones originales de neurona con ANNarchy 4.7.3. **No** se compararon redes completas con sinapsis y pesos comunes ni políticas entrenadas. Las pruebas no demuestran equivalencia con el artículo ni con cualquier otra revisión del repositorio.

Una prueba posterior comparó una red sintética conectada con otra revisión candidata, `3e13cae`: véase [el informe de red conectada](cartpole_loyola_connected.md). Esa prueba tampoco utiliza políticas entrenadas ni demuestra la revisión definitiva del artículo.

## Diferencias observadas

| Aspecto | Código de Loyola en el commit indicado | EXACT actual | Consecuencia |
|---|---|---|---|
| Pequeño: corriente | `cartpole` asigna dos corrientes por variable según signo; muestrea cuatro pesos en el rango recibido. | `loyola_signed_current` calcula los mismos valores con pesos dados. | La asignación de corrientes coincide en la prueba; los generadores de números aleatorios y el momento del muestreo no se han equiparado. |
| Pequeño: entrada a la red | Los canales son neuronas spiking de la población ANNarchy con corriente externa `I`. | Son nodos pasantes: emiten el valor de corriente durante toda la ventana. | Aunque la corriente inicial coincida, la señal que llega a las sinapsis no coincide. Por ejemplo, con LIF e `I=55`, Loyola emite spikes en pasos 0 y 31; EXACT entrega 55 en cada paso del canal pasante. |
| Grande: intervalos | `cartpole2`/`cartpole3` calculan percentiles de 1.000 muestras normales con 21 puntos por variable, pero sobrescriben `interval_limits` en el bucle y luego usan para las cuatro variables los últimos límites calculados; usan `[inferior, superior)` y el primer intervalo que coincide. | Normaliza y limita las observaciones, usa 20 centros y semianchos por variable, intervalos cerrados y permite varias activaciones. | No es la misma construcción ni la misma regla de frontera. Los centros gaussianos de ejemplo de EXACT no reproducen este código. |
| Grande: corriente y salida | `cartpole2`: `I=20`, primera spike; `cartpole3`: `I=75`, conteo. Ambas funciones dividen los índices de salida en los primeros 20 y el resto; la configuración de ejemplo tiene 40 salidas. | Valores predeterminados 20 para Izhikevich y 75 para LIF; conteo configurable y 10 salidas por acción en la matriz propuesta. | La correspondencia entre nombre de función, modelo, decoder y población no reproduce necesariamente el artículo, que describe 10 salidas por acción. |
| Grande: un spike | Estas funciones asignan corriente sostenida; no se identificó en ellas una implementación equivalente a `loyola_large_single_spike`. | Pulso unitario inicial por intervalo activo. | Sin referencia ejecutable confirmada en este commit para esa condición. |
| Modelo efectivo | `snn()` construye la población con `LIF` explícitamente, aunque también define `IZHIKEVICH`. | Permite elegir ambos. | La prueba aislada de Izhikevich usa la definición original, pero no demuestra que esta ruta `snn()` la utilice. |
| Episodios pequeños | `cartpole` fija `max_steps=200`; al finalizar llama `env.reset()` sin asignar la nueva observación devuelta. | Límite configurable, 500 por defecto, y utiliza la observación del reinicio. | Este código no reproduce literalmente el horizonte 500 publicado y el primer estado utilizado después del reinicio puede quedar desfasado. |
| Desempate | Las funciones analizadas usan una acción aleatoria si hay empate. | Selección aleatoria entre acciones empatadas. | En CartPole hay dos acciones; para otros tamaños y semillas debe comprobarse el comportamiento y el generador. |

El artículo describe configuraciones que difieren de esta revisión, en particular su ventana, población de salida y resultados con Izhikevich. Esa discrepancia debe investigarse con los autores o con una revisión verificable del experimento; no se debe alterar silenciosamente el protocolo publicado para que coincida con este `main`.

## Trazas ejecutadas

- Se evaluó la observación `[-0.5, 0.25, 0, 2]` con pesos fijos `[110, 120, 130, 140]`. La asignación de corriente de ambas implementaciones fue `[55, 0, 0, 30, 0, 0, 0, 280]`.
- Con neuronas aisladas, `dt=1 ms`, 50 pasos y corrientes constantes 0, 20, 55 y 75, los pasos de spike fueron iguales en los dos modelos. La diferencia máxima absoluta de potencial fue 0 para LIF y aproximadamente `2,03e-12` para Izhikevich; la diferencia máxima de la variable de recuperación fue inferior a `1,5e-14`.
- Para estudiar la regla de intervalos se sustituyó la muestra aleatoria por 1.000 puntos fijos entre -3 y 3, y se suministraron a EXACT los mismos límites efectivos tras transformación afín. En el ejemplo interior, cada implementación activó canales diferentes en una frontera; en el ejemplo de frontera explícita difirieron cuatro canales. Los valores de ambas implementaciones fueron cero en las dos observaciones fuera de los límites muestreados. La muestra es sintética, no una ejecución publicada.
- Esta prueba de intervalos invoca el codificador de EXACT directamente y omite la validación de argumentos: algunos límites extremos coinciden y generan intervalos de ancho cero que la CLI rechazaría. La prueba aísla la pertenencia a intervalos; no demuestra que se pueda configurar una campaña equivalente.

Se conservan entradas, potenciales, recuperación, spikes y diferencias de canales en [cartpole_loyola_neuron_traces.json](cartpole_loyola_neuron_traces.json). La comparación se puede repetir con:

```sh
git clone https://github.com/bastianloyola/ANNarchy-NEAT.git /tmp/exact-loyola-reference
git -C /tmp/exact-loyola-reference checkout b6b1b6d6296272d6cd8181f38b35efa5536f2835
cmake --build build_rl --target test_snn_coding
# Activar un entorno con ANNarchy 4.7.3, numpy, scipy, matplotlib y gymnasium;
# su directorio bin debe estar en PATH para python-config y cython.
python scripts/validation/compare_loyola_traces.py \
  --loyola /tmp/exact-loyola-reference \
  --exact-probe build_rl/exact_rl_tools/test_snn_coding \
  --output /tmp/cartpole_loyola_neuron_traces.json
```

Antes de la campaña comparable hay que identificar el código y la configuración efectivamente usados en el artículo; después implementar o seleccionar una ruta de entrada spiking equivalente y contrastar trazas de una red conectada, incluyendo conductancias, tiempos de entrega de spikes, reinicios y decisiones. Mantener las condiciones actuales como adaptaciones claramente rotuladas mientras esa validación esté pendiente.

## Cómo identificar la revisión y la configuración

La búsqueda posterior por ramas, configuraciones históricas y bases de Optuna se documenta en [la auditoría de revisiones](cartpole_loyola_revision_audit.md). Encontró una coincidencia exacta de los valores Small-IZH en una configuración posterior con protocolo distinto, pero ninguna revisión confirmada para las seis condiciones.

El objetivo es conocer la referencia experimental y documentar diferencias. Las implementaciones actuales de EXACT se mantienen descritas como adaptaciones, incluso cuando una prueba parcial coincida.

1. **Crear una ficha por condición publicada.** Extraer de las tablas 2 y 3 y de métodos los resultados, hiperparámetros, población, generaciones, episodios, modelos, codificación y reglas de salida. Distinguir los valores publicados de los no especificados; las cifras redondeadas de la tabla 3 no permiten reconstruir por sí solas una configuración exacta.
2. **Inventariar evidencias del repositorio completo.** Registrar hashes y fechas de ramas y etiquetas; buscar en su historia código, notebooks, archivos `config.cfg`, resultados, estudios de Optuna, versiones y genomas. La rama `main` recuperada apunta a `b6b1b6d`; `origin/Branch-bastian` apunta a `3c0b657`, de enero de 2026, y es una candidata para inspeccionar, sin evidencia todavía de que produjera las tablas.
3. **Confrontar huellas experimentales.** Para cada candidato, comparar configuración y resultados con cada fila del artículo: hiperparámetros dentro del redondeo publicado, modelo efectivo, entradas y salidas, ventanas, horizonte, número de episodios y corridas. Por ejemplo, `Resultados-Pruebas/A-LIF/trial-1/config.cfg` tiene `keep=0.503`, `threshold=3.057`; `A-IZ/trial-1` tiene `keep=0.462`, `threshold=2.434`. Esos pares no coinciden con Small-LIF (`0.463`, `3.790`) ni Small-IZH (`0.577`, `3.241`) de la tabla 3. Son pistas de experimentos, no evidencia de la configuración publicada. Los nombres de carpetas tampoco prueban qué modelo ejecutó cada corrida.
4. **Pedir confirmación a los autores si persisten huecos.** Solicitar commit o archivo archivado por condición, configuraciones completas, versiones de ANNarchy/Gymnasium y dependencias, semillas, pesos de entrada e intervalos, datos de las 31 corridas y reglas efectivas de reinicio, desempate y evaluación. Consultar también la discrepancia entre las 10 salidas por acción del artículo y las 20 de las funciones revisadas. No se ha contactado a los autores.
5. **Fijar y verificar la evidencia.** Guardar un manifiesto con URL, hash, fecha, archivos, procedencia y condición, y clasificar cada dato como publicado, observado en código, confirmado por autores o supuesto. Reejecutar pruebas de corrientes, spikes y red conectada con parámetros fijos. Una coincidencia de configuración o de resultados es un indicio; no identifica por sí sola el código que generó la publicación.

Si no se puede identificar la revisión, congelar explícitamente una referencia verificable y las decisiones experimentales de EXACT, y reportar las diferencias frente al artículo al presentar los resultados.
