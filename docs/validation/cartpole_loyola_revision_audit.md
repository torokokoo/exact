# Auditoría de revisiones y resultados de Loyola para CartPole

Fecha: 2026-12-13. Fuente: repositorio [ANNarchy-NEAT](https://github.com/bastianloyola/ANNarchy-NEAT), copia recuperada el 2026-12-12, con todas las ramas remotas descargadas en esa fecha. [Artículo, tablas 2 y 3](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2026.1697163/full): recibido el 2025-09-01, revisado el 2026-01-05 y publicado el 2026-02-06. La fecha de un commit permite ordenar evidencias, pero no demuestra que el código se haya usado para el artículo.

## Conclusión

**No se puede identificar con confianza un único commit que haya generado las seis condiciones publicadas.** La mejor candidata pública examinada para investigar la mecánica de **CartPole pequeño con Izhikevich** es [`3e13cae`](https://github.com/bastianloyola/ANNarchy-NEAT/blob/3e13caed21df9fe2b6976d9caa450d4d5b32c2b8/NEAT/annarchy.py), del 2024-12-12: usa Izhikevich, 100 episodios, horizonte explícito de 500 pasos y conteo de spikes durante 50 ms. Es una candidata por comportamiento, **no hay prueba de que produjera la tabla** ni de que cubra las demás condiciones.

La huella de hiperparámetros más fuerte aparece en [`32bdb96`](https://github.com/bastianloyola/ANNarchy-NEAT/blob/32bdb961be755d8c0acd871b690a439fd131d9f6/NEAT/config/config.cfg), del 2025-05-01: sus once valores coinciden con Small-IZH de la tabla 3 según la precisión publicada. Sin embargo, configura 5 genomas y 5 evoluciones, pesos de entrada `0,150`, y la ruta `cartpole` de ese commit usa un entorno no estacionario y 200 episodios. Es evidencia de que esos valores estaban disponibles y se reutilizaron, no de que ese código o esa corrida produjeran el resultado publicado con 50 genomas, 50 generaciones y 100 episodios.

Ambos commits están en la misma línea de descendencia, pero no son equivalentes. Las configuraciones de EXACT siguen siendo adaptaciones.

## Alcance de la búsqueda

Se inspeccionaron las 13 ramas remotas distintas recuperadas, sus historiales y todas las etiquetas locales disponibles (no había etiquetas). El inventario automatizado recorrió objetos Git alcanzables, incluidos archivos históricos eliminados de las puntas: **594 blobs con extensión `.cfg` o `.ini`**, de los cuales 574 tenían los once campos necesarios para contrastar la tabla 3, y **29 blobs con extensión `.db`, `.sqlite` o `.sqlite3`**. Se comparó cada configuración con las seis filas usando una tolerancia correspondiente al redondeo de cada valor impreso. La asociación de los nombres de los cuatro parámetros de mutación con las columnas sin nombre legible de la tabla es una inferencia, no una confirmación de los autores.

La búsqueda encontró cinco blobs de configuración coincidentes con Small-IZH y ninguno con las otras cinco filas; tampoco encontró coincidencias completas de esos once campos en los parámetros de los estudios SQLite inspeccionados. Los cinco blobs derivan de las configuraciones de CartPole no estacionario o Acrobot de 2025–2026; no constituyen cinco experimentos originales independientes. Esto **no excluye** datos en archivos sin esas extensiones, código con parámetros embebidos, ramas no publicadas, repositorios externos o datos no guardados en Git.

El inventario y sus límites se pueden revisar en [cartpole_loyola_history_audit.json](cartpole_loyola_history_audit.json). Para repetirlo sobre una copia completa:

```sh
python3 scripts/validation/audit_loyola_history.py \
  /ruta/a/ANNarchy-NEAT /tmp/cartpole_loyola_history_audit.json
```

## Candidatos e indicios

| Revisión | Evidencia a favor | Limitaciones observadas |
|---|---|---|
| [`3e13cae`](https://github.com/bastianloyola/ANNarchy-NEAT/blob/3e13caed21df9fe2b6976d9caa450d4d5b32c2b8/NEAT/annarchy.py), 2024-12-12 | Mecánica pequeña Izhikevich: 100 episodios, 500 pasos, 50 ms y conteo de dos salidas. | La población está fijada a Izhikevich; la configuración presente es de Acrobot y no coincide con la tabla 3 de CartPole. Las variantes grandes y los reinicios presentan diferencias respecto del artículo. |
| [`714ad10`](https://github.com/bastianloyola/ANNarchy-NEAT/blob/714ad101b099c2985e407bc4e2054a126e95225d/NEAT/annarchy.py), 2024-11-04 | 100 episodios y límite de 500 pasos en `cartpole`. | La población está fijada a LIF; no se identificó la configuración publicada ni se demuestra la cobertura de las seis condiciones. |
| [`b6b1b6d`](https://github.com/bastianloyola/ANNarchy-NEAT/blob/b6b1b6d6296272d6cd8181f38b35efa5536f2835/NEAT/annarchy.py), 2025-04-07 | Era HEAD de `main` al recuperar el repositorio; contiene resultados y estudios de clasificación. | `cartpole` limita a 200 pasos y `snn` fija LIF. El commit añade bases de **clasificación**; no identifica las corridas de CartPole del artículo. |
| [`32bdb96`](https://github.com/bastianloyola/ANNarchy-NEAT/blob/32bdb961be755d8c0acd871b690a439fd131d9f6/NEAT/config/config.cfg), 2025-05-01 | Primera aparición localizada del vector completo Small-IZH en `NEAT/config/config.cfg`; 8 entradas y 2 salidas. | Solo 5 genomas y 5 evoluciones; `inputWeights=0,150`; su función `cartpole` usa entorno no estacionario y 200 episodios. No es la configuración final descrita en el artículo. |
| [`652fbd7`](https://github.com/bastianloyola/ANNarchy-NEAT/tree/652fbd7c95d31ff39893249dd130dc86c91ad524), 2025-06-23 | Rama `new_NEAT`; conserva resultados de prueba y un estudio Optuna. | El estudio `example-study` contiene 15 trials completos y valores negativos de fitness; su configuración de muestra es Acrobot con 5 genomas y 5 evoluciones. No identifica la campaña CartPole publicada. |
| [`3c0b657`](https://github.com/bastianloyola/ANNarchy-NEAT/tree/3c0b6572e6c99a42dfd6fd5faf71a09a45c96497), 2026-01-02 | Rama `Branch-bastian`, anterior a la fecha de revisión del artículo; contiene el vector Small-IZH. | La configuración encontrada es `acrobot_ns`, con 2 genomas y una evolución. La base `cartpole-rstdp.db` contiene un trial fallido y ningún parámetro de trial; no permite reconstruir Optuna ni atribuir el artículo a este commit. |

En `origin/new_NEAT` también aparece una configuración de Acrobot con valores que coinciden con la fila Small-IZH de la tabla 4 del artículo, usada junto a parámetros de R-STDP en `NEAT/optuna_script.py`. Esto respalda la interpretación de que los valores del estudio original pudieron reutilizarse en experimentos posteriores; no identifica el código original.

## Resultados históricos que no deben confundirse con la tabla

En `origin/main`, `Resultados-Pruebas/A-LIF` y `A-IZ` tienen **11** archivos `trial-*/results.txt` cada uno, introducidos en [`2a23e73`](https://github.com/bastianloyola/ANNarchy-NEAT/tree/2a23e732da912e780e1f6c262ad7b81531c61993) el 2024-10-13. Leyendo el único `Genome fitness` de cada archivo se obtienen, descriptivamente:

| Carpeta | n | Media | DE muestral | Tabla 2 publicada, media ± DE |
|---|---:|---:|---:|---:|
| A-LIF | 11 | 116,93 | 36,72 | 120,45 ± 34,76 |
| A-IZ | 11 | 499,17 | 2,59 | 499,93 ± 0,35 |

Las configuraciones de muestra `trial-1` tampoco coinciden con Small-LIF o Small-IZH de la tabla 3. La cercanía de algunas medias no prueba correspondencia; los nombres de carpeta no prueban el modelo ejecutado y el artículo describe 31 corridas independientes, no 11. Los valores archivados no sustituyen a los datos originales de las 31 corridas.

## Siguiente verificación

La información decisiva es el commit o archivo usado para cada condición, los archivos de configuración y estudios Optuna originales, la versión del simulador, los 31 resultados por condición y la correspondencia entre funciones y modelos. Pedirla a los autores permitiría confirmar o descartar las candidatas. Mientras no exista confirmación, usar `3e13cae` solo como referencia **parcial** para diseñar comparaciones del mecanismo pequeño Izhikevich, conservar `b6b1b6d` como referencia de las trazas ya medidas, y no etiquetar ninguna como versión definitiva del artículo.
