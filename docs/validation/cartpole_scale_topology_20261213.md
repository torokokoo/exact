# Ajuste exploratorio de escala y topología en CartPole

## Objetivo y alcance

Estudiar si ajustes pequeños reducen empates de salida y producen señales útiles para una comparación posterior con Loyola y otros entornos. Las rutas son adaptaciones de EXACT; esta prueba no reproduce el algoritmo ni la configuración completa del artículo. Se utilizó exclusivamente `loyola_signed_current`, porque los controles `--rl_paper_edge_weight_scale` y `--rl_paper_direct_input_output` solo se aplican a esa ruta. No se extrapolan los resultados a los encodings grandes o Schuman.

## Diseño

Diseño factorial de modelo (Izhikevich o LIF), escala (1 o 20) y conexiones directas entrada-salida (ausentes o presentes): ocho variantes, tres semillas de entrenamiento (1337–1339), 24 corridas. Cada corrida usó un hilo, 20 candidatos, tres episodios por candidato, máximo 500 pasos, ventana de 50 pasos, conteo de spikes, cuatro neuronas ocultas iniciales, dos islas de tamaño dos, dos mutaciones y sin búsqueda local. Se fijó el límite de pesos en 100 en **todas** las variantes de este ensayo; el piloto anterior usó el valor predeterminado 10, por lo que la comparación controlada es la interna de esta tabla.

La escala 20 corresponde al parámetro existente de EXACT: su aplicación depende de una heurística sobre los pesos del genoma y el límite, por lo que no se debe interpretar como que absolutamente todos los pesos se multiplican por 20 en toda etapa. La conexión directa se agrega a la topología inicial manteniendo las neuronas ocultas; la evolución posterior puede modificar la red. Semillas comunes permiten contrastes exploratorios, no emparejan exactamente trayectorias evolutivas cuando la topología cambia.

Después de seleccionar el campeón de cada corrida por su retorno de entrenamiento, se restauraron sus pesos serializados y los cuatro pesos de entrada guardados. Primero se reprodujo su evaluación con las tres semillas de entrenamiento; los 24 valores coincidieron con el log dentro del redondeo. Después cada campeón se evaluó en **100 episodios adicionales comunes**, con semillas 200000–200099. Este conjunto se utilizó para el diagnóstico y selección exploratoria: reservar otras semillas para la evaluación final de tesis.

## Resultados

Las medias se calculan entre tres campeones, no entre 300 observaciones independientes. Los empates provienen de un episodio trazado por campeón durante la corrida de entrenamiento; no corresponden a la tasa en los 100 episodios adicionales.

| Modelo | Escala | Directa | Media mejores en entrenamiento | Media en 100 episodios nuevos | Resultados nuevos por campeón | Empates en trazas |
|---|---:|---|---:|---:|---|---:|
| Izhikevich | 1 | No | 44,78 | 33,67 | 26,75; 19,00; 55,27 | 81/122 |
| Izhikevich | 1 | Sí | 94,89 | 83,98 | 87,30; 120,79; 43,85 | 12/170 |
| Izhikevich | 20 | No | 33,11 | 36,42 | 75,32; 21,22; 12,72 | 31/93 |
| Izhikevich | 20 | Sí | 110,67 | 92,88 | 22,71; 209,24; 46,68 | 56/177 |
| LIF | 1 | No | 20,00 | 22,80 | 22,80; 22,80; 22,80 | 65/65 |
| LIF | 1 | Sí | 94,89 | 64,46 | 23,27; 116,42; 53,68 | 88/156 |
| LIF | 20 | No | 38,22 | 26,90 | 30,88; 20,48; 29,34 | 101/145 |
| LIF | 20 | Sí | 93,22 | 65,79 | 16,52; 138,99; 41,86 | 67/158 |

La conexión directa a escala 1 es el ajuste más sencillo con indicios favorables: mejoró las medias de esta muestra en ambos modelos y redujo los empates, especialmente en Izhikevich. La escala 20 con conexión directa también obtuvo buenas medias, pero tuvo mayor variación; con solo tres corridas no permite afirmar superioridad. La igualdad de los tres resultados LIF sin conexión directa concuerda con empates completos en sus trazas, pero las tasas de empate del conjunto adicional no se midieron.

No son pruebas de significación ni resultados comparables directamente con las 31 corridas de Loyola: cambian el algoritmo, la implementación, el presupuesto, la selección y el número de corridas. Tampoco permiten concluir si un método merece descartarse para los otros entornos.

## Artefactos y continuación

Las 24 corridas, argumentos, semillas, hash del ejecutable, diff rastreado, logs, genomas, trazas y `holdout.json` están en `test_output/cartpole_scale_topology_20261213_194102/`. Los lanzadores son `scripts/base_run/cartpole_small_scale_topology_pilot.py` y `scripts/base_run/evaluate_cartpole_small_pilot.py`; el evaluador `evaluate_cartpole_small` requiere compilarse con CMake.

Para avanzar sin complicar la tesis, usar esta evidencia para plantear una búsqueda pequeña y documentada para el encoding pequeño, con conexión directa como opción candidata y escala 1 como punto de partida. Los encodings grandes y Schuman requieren un ajuste equivalente o reconocer la limitación de sus controles actuales antes de compararlos. Mantener el presupuesto de ajuste y evaluación explícito e igual entre condiciones comparadas; separar las semillas de exploración y las de evaluación final.
