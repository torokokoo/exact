# Red conectada: CartPole pequeño con Izhikevich

## Protocolo

Se comparó una red de prueba contra las definiciones de [`3e13cae`](https://github.com/bastianloyola/ANNarchy-NEAT/blob/3e13caed21df9fe2b6976d9caa450d4d5b32c2b8/NEAT/annarchy.py), candidata parcial para CartPole pequeño, sin asumir que sea el código que generó la tabla publicada. Se usó ANNarchy 4.7.3, `dt=1 ms`, 50 pasos y una población de diez neuronas: ocho entradas codificadas por signo y dos salidas Izhikevich, con una conexión de cada entrada a cada salida, sin recurrencia. Los 16 pesos son positivos y se comprobaron después de construir ambas redes:

| Salida | Pesos ordenados por canal de entrada |
|---|---|
| Acción 0 | `1, 0.5, 1, 0.5, 8, 2, 1, 4` |
| Acción 1 | `0.5, 1, 0.5, 1, 3, 5, 1, 8` |

Los pesos de codificación por variable fueron `[110, 120, 130, 140]`. Las tres observaciones se evaluaron de forma independiente, reiniciando el estado neuronal antes de cada ventana; no son una trayectoria consecutiva del entorno ni un entrenamiento. Para obtener las corrientes de referencia se ejecutó la función `cartpole` de esa revisión con la observación y los pesos fijados, interceptando justo antes de `simulate`. En ANNarchy se usó la definición original de neurona y `Projection(..., target='exc').connect_from_sparse(...)`, con el retardo predeterminado de la biblioteca.

Se contrastaron dos redes construidas en EXACT con la misma topología y pesos:

1. **Adaptación actual:** entradas pasantes `INPUT_NODE_GP`, como en `loyola_signed_current`, y salidas Izhikevich; se utiliza `decode_rl_action`.
2. **Control experimental:** entradas y salidas Izhikevich, con la misma función de evaluación. Este control sirve para aislar el efecto de la señal de entrada; no representa la ruta de encoding pequeño disponible en el ejecutable de entrenamiento.

La topología sin neuronas ocultas se construyó directamente como fixture de prueba; el ejecutable de entrenamiento actual requiere al menos una neurona oculta inicial. Por tanto, esta prueba caracteriza los componentes y no reproduce una corrida del CLI ni un genoma entrenado de Loyola.

## Resultados

Los pares son conteos de spikes de las salidas `(acción 0, acción 1)` durante la ventana.

| Observación `(x, x_dot, theta, theta_dot)` | ANNarchy `3e13cae` | EXACT, pasantes | EXACT, control spiking |
|---|---:|---:|---:|
| `(0, 0, 0, 0)` | `(0, 0)` | `(0, 0)` | `(0, 0)` |
| `(-0.02, 0.03, -0.15, 0.2)` | `(2, 2)` | `(50, 50)` | `(2, 2)` |
| `(0.01, -0.03, 0.08, -0.12)` | `(0, 1)` | `(49, 49)` | `(0, 1)` |

En la última observación la referencia elige la acción 1 por conteo, mientras que la adaptación pasante produce un empate; con la semilla 7 usada por la prueba, EXACT desempató con la acción 0. En los casos empatados no se afirma paridad de acciones porque los generadores aleatorios de los dos sistemas son distintos.

En el control con entradas spiking, los spikes de los ocho canales de entrada coincidieron exactamente con ANNarchy en las tres observaciones. La conductancia excitatoria en las salidas coincidió cuando se comparó `g_exc` de ANNarchy en el paso `t` con la del control de EXACT en `t-1` para `t=1..49`: diferencia máxima 0 en estos casos. En la observación `(-0.02, 0.03, -0.15, 0.2)`, por ejemplo, la primera conductancia no nula aparece en el paso 3 en ANNarchy y en el 2 en EXACT.

Las salidas del control, sin embargo, no coinciden paso a paso: en esa misma observación ambas salidas disparan en pasos `[7, 12]` en ANNarchy y `[6, 11]` en EXACT. Para `(0.01, -0.03, 0.08, -0.12)`, la segunda salida dispara en el paso 13 de ANNarchy y en el 11 del control. En el instante original, la diferencia máxima de potencial de salida del control alcanza aproximadamente 100,22 unidades en el tercer caso; valores cercanos a umbral y reinicios amplifican la diferencia.

La diferencia de un paso en la conductancia es consistente con el retardo sináptico predeterminado de ANNarchy y la propagación feedforward en el mismo paso en EXACT. La comparación de la segunda observación también muestra que desplazar conductancias por sí solo no demuestra equivalencia de potenciales o spikes: hay que estudiar orden de actualización, integración y reinicio de la neurona conectada. Estos resultados no cubren pesos negativos, conexiones recurrentes, ventanas consecutivas, episodios completos ni otros genomas.

## Artefactos y repetición

Las corrientes, señales de los diez nodos, potenciales, recuperación, conductancias, spikes y conteos de las tres variantes están en [cartpole_loyola_connected_traces.json](cartpole_loyola_connected_traces.json). El script verifica el hash de referencia al extraer el archivo mediante `git show`, los pesos instalados en ANNarchy y EXACT, que la referencia propague señal y que los spikes de entrada del control coincidan. La comparación registra diferencias; no exige una igualdad que las implementaciones aún no cumplen.

```sh
cmake -S . -B build_rl -DEXACT_ENABLE_ASAN=OFF
cmake --build build_rl --target probe_loyola_connected
# Activar un entorno con ANNarchy 4.7.3, numpy, scipy, matplotlib y gymnasium.
python scripts/validation/compare_loyola_connected.py \
  --loyola /ruta/a/ANNarchy-NEAT \
  --exact-probe build_rl/exact_rl_tools/probe_loyola_connected \
  --output /tmp/cartpole_loyola_connected_traces.json
```

El siguiente contraste debe incluir pesos negativos, retardos, actualización de conductancias y spikes cercanos al final de la ventana. Cualquier ruta nueva con entradas spiking debe conservarse identificada como adaptación y validarse antes de emplearse en la campaña.
