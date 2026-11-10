# Entrenar Project-Logos en la GPU: diseño y mediciones

Fecha: 10 de noviembre de 2026. Máquina: RTX 3070 (8 GB, 46 SM, L2 de 4 MB, driver WDDM 610.88), Ryzen 7 5800X, Windows 11, CUDA 13.2 (nvcc V13.2.78; el driver informa CUDA 13.3).

Este documento solo investiga y diseña. No cambia el modelo ni `src/`. Los prototipos medidos están en [`docs/gpu-bench/`](gpu-bench/) y se compilan aparte con `nvcc`; no forman parte del build de Rust.

**Convención:** **[medido]** quiere decir que lo ejecuté en esta máquina y anoto el resultado. **[estimado]** es un cálculo o una extrapolación. Si un número no lleva marca, sale del código (tamaños de datos).

---

## 0. Resumen y recomendación

| | bytes/s | fuente |
|---|---:|---|
| CPU, un flujo (`logos medir`, máquina libre, 3 ejecuciones) | 7 341–7 850 (127–136 µs/byte) | **[medido]**; coincide con los 137 µs de `AGENTS.md` |
| GPU, un solo flujo (prototipo v2, B = 1) | 4 640 (215 µs/byte) | **[medido]**: peor que la CPU |
| GPU, B = 1 024 flujos (prototipo sintético v2) | 167 000 | **[medido]** |
| GPU, B = 4 096 flujos (prototipo sintético v2) | 170 800 | **[medido]**: se satura a partir de B ≈ 1 024 |
| GPU, implementación real (fórmulas exactas, gating, mezclador…) | 120 000–150 000 | **[estimado]**: un 10–30 % por debajo del prototipo |
| GPU, techo con cadenas en fp16 y kernels fusionados | ~250 000–300 000 | **[estimado]** por ancho de banda (§3.5) |
| CPU, 8 núcleos con flujos en paralelo (lo que hace la sesión principal) | ~40 000–58 000 | **[estimado]**: ≤ 8 × 7 300; está pendiente de medir allí |

**Conclusiones**

1. **Un solo flujo en la GPU no compensa** **[medido]**. Un paso tarda 215 µs en la GPU y 127–136 µs en la CPU. La causa es que cada byte depende del anterior: hacen falta unos 12 kernels por byte, y cada lanzamiento cuesta ~7 µs encadenado o ~11 µs con sincronización en WDDM. Además, el sub-mapa logístico de 256 pasos en f64 es secuencial y en una GeForce tarda ~72 µs por sí solo.
2. **Con muchos flujos en paralelo sí compensa.** El prototipo llega a ~170 K B/s **[medido]**: unas 23 veces la CPU de un hilo y unas 3–4 veces lo que se espera de la CPU con 8 núcleos **[estimado]**. El límite es el ancho de banda de la memoria, porque cada byte de cada flujo mueve ~1,5 MB de estado.
3. **Implementación recomendada:** `cudarc` 0.19 directo, con kernels CUDA C propios compilados con NVRTC y cuBLAS para las dos multiplicaciones de matrices. Compila y funciona con CUDA 13.2 **[medido]**. El `candle-core` 0.8 actual no compila con `--features cuda` en esta máquina **[medido]** (§4.1), y aunque se actualice, el modelo necesita kernels propios porque casi nada del ciclo es álgebra de tensores estándar.
4. **Orden recomendado:** primero, que la sesión principal termine y mida la versión CPU con varios flujos, con la misma separación entre estado del flujo y modelo compartido (§3.1) y las mismas reglas de fusión. Así el efecto del entrenamiento por lotes sobre el BPB queda medido antes de añadir la GPU. La GPU solo vale la pena si se quiere entrenar con ≥ 1 GB de texto. A ~150 K B/s, 1 GB se entrena en ~2 h **[estimado]**; a ~50 K B/s (CPU con 8 núcleos) harían falta ~6 h, y a 7,3 K B/s, ~38 h.

---

## 1. Inventario de un paso de entrenamiento (`LogosTrainer::step_mirror_cycle`)

Constantes: `D = HDC_DIM = 8192`, `V = 256`, `PROJ_DIM = 1024`, 64 nodos, 10 cadenas, 11 componentes. Un hipervector ocupa 32 KB en f32.

### 1.1 Estado: qué es del flujo y qué se aprende

| Dato | Tamaño | Lo escribe en cada byte… | ¿Del flujo o compartido? (propuesta) |
|---|---:|---|---|
| `byte_basis` | 256 × 8192 = 8 MB | nadie (fija) | compartido, solo lectura |
| `write_projection` | 256 × 1024 = 1 MB | plasticidad (2 filas de 1024) | compartido, aprendido |
| `concept_nodes` + `concept_norms` | 64 × 8192 = 2 MB | `read_byte` (nodo ganador) | compartido, aprendido |
| `concept_tension` | 64 floats | `read_byte` | compartido |
| 7 horizontes (`byte_transition_field` … `quadragesima_sketch`) | 256 + 8 192 + 2 × 32 768 + 3 × 65 536 filas × 256 = 103 M floats ≈ 411 MB con el puente | plasticidad (≤ 1 celda + 1 anti-celda por tabla) | compartido, aprendido |
| `semantic_bridge_sketch` | 2 × 65 536 × 256 (dentro de los 411 MB) | plasticidad (2 filas por palabra de la pregunta) | compartido, aprendido |
| `word_df`, `conversational_samples_seen` | 65 536 floats | al cerrar cada pregunta | compartido (sumas exactas de 1,0) |
| `mix_sets` | 64 × 11 | `update_mixer` | compartido |
| `active_context`, `ngram_trace` | 2 × 32 KB | `read_byte` | **del flujo** |
| `global_inertial_field` | 32 KB | 9 absorciones de cadenas, el residuo de `read_byte` y el byte emitido descartado | **del flujo** (ver la *No-Drop Law* en §3.4) |
| `context_mean` | 32 KB | `read_byte` | del flujo |
| `empirical_byte_dist` | 1 KB | `read_byte` (decae 0,9995 por byte) | del flujo (para conservar la semántica por byte) |
| 10 cadenas: `state_hv` + `byte_wave` + escalares f64 | 10 × (32 KB + 1 KB) | `stretch_and_fold` | **del flujo** |
| historias de 12 y 48 bytes, segmento P/R, palabras de la pregunta (≤ 16), profundidad de `{}()[]` | < 1 KB | `read_byte` | del flujo |
| turbulencia y acoplamiento | 2 escalares | `modulate_vital_forces` | del flujo |

### 1.2 Operaciones por byte, en orden

`B` = flujos en el lote. Los tamaños son por flujo y por byte. «Lect./escr.» es tráfico de memoria aproximado en f32.

| # | Operación (función) | Trabajo | Lect. / escr. | Depende de |
|---|---|---|---|---|
| 1 | 7 cubetas hash + filas del puente (`component_scores`) | escalar: FNV/SplitMix sobre 2–48 bytes de historia; IDF de ≤ 16 palabras | `word_df` ≤ 16 lecturas | **solo de los bytes de entrada**: se puede precalcular en CPU |
| 2 | Entrada de la proyección por fases (`phase[r][k] = 0,7·ctx + 0,3·inercial`) | 8 192 FMA | 64 KB / 32 KB | estado del paso anterior |
| 3 | Lectura HDC: 256 productos escalares de 1 024 | 262 K FMA | 1 MB (proyección) + 32 KB | 2 |
| 4 | 7 filas de horizontes + 2·W filas del puente, gating jerárquico, sintaxis y habituación | ~256 × 20 operaciones | ~7 KB + 2·W KB (lecturas aleatorias) | 1 |
| 5 | `mix_components` | 11 × 256 FMA | 11 KB | 3, 4 |
| 6 | Por cadena (×10): parte escalar f64 (logístico + panadero + Kuramoto) | ~30 operaciones f64 | — | turbulencia del paso anterior |
| 7 | Por cadena (×10): estirar y plegar en D = 8192 con índice plegado | 8 192 × ~12 operaciones | 32 KB estado + 32 KB ctx + 32 KB inercial / 32 KB | 6; dependencia dentro del bucle: la cola lee la cabeza ya actualizada |
| 8 | Por cadena (×10): onda de 256 canales | **sub-mapa logístico secuencial de 256 pasos en f64** + 256 × ~10 operaciones | 256 + 512 lecturas sueltas del estado | 5, 7 |
| 9 | Interferencia de las 10 ondas, voto, entropía, cadena dominante (`collapse_from_potentials`) | 256 × 10 × 3 | 10 KB | 8 |
| 10 | **No-Drop:** 9 × `absorb_discarded_state` en orden | 9 × 8 192 `bundle_weighted` (con el aplastamiento no lineal) | 288 KB + 32 KB / 32 KB | 9 (hace falta la dominante) |
| 11 | `probe_hypothetical_read` con el byte emitido | 3 × 8 192 | 2 bases + ngram + ctx + inercial (160 KB) / 32 KB | 9, 10 |
| 12 | `update_mixer` | softmax 256 + 11 × 256 | 11 KB | 5 y el byte real |
| 13 | `read_byte`: `ngram_trace`, `active_context`, `context_mean`, centrado | 5 × 8 192 | ~190 KB / ~130 KB | 10 |
| 14 | `read_byte`: similitud con los 64 nodos y ganador con «conciencia» | 64 × 8 192 FMA = 524 K | 2 MB (nodos) + 32 KB | 13 |
| 15 | `read_byte`: actualizar el nodo ganador, su norma, `post_sim` y el residuo al campo inercial | 4 × 8 192 | 96 KB / 64 KB | 14 |
| 16 | Coseno espejo entre contexto e hipotético, fuerzas vitales | 3 × 8 192 + escalar | 64 KB | 11, 15 |
| 17 | `apply_local_plasticity_full`: 2 filas de la proyección (1 024), `absorb_discarded_byte` (8 192), ≤ 14 celdas de horizontes, ≤ 4·W celdas del puente | ~11 K operaciones | ~110 KB / ~45 KB | 16 |
| 18 | `modulate_vital_forces`, medias móviles | escalar | — | 16 |

**Tráfico total por byte y flujo** **[estimado]**: ~1,3–1,6 MB, si se cuentan el estado del flujo y las lecturas de la proyección y los nodos (que en la GPU se quedan en la L2). En operaciones: ~1,9 M FMA, de las que ~0,8 M son las dos multiplicaciones (proyección y nodos) y ~1 M son las cadenas.

**Dependencias secuenciales.** Cada byte necesita el estado completo que deja el anterior. El campo inercial se escribe en 10, 15 y 17 y se lee en 2, 7, 11 y 13 del byte siguiente. Las cadenas dependen de la turbulencia, que depende de la fricción, que depende del byte emitido, que sale de las potencias. No se puede solapar un byte con el siguiente dentro del mismo flujo. Dentro de un byte, la cadena crítica es 2 → 3 → 5 → 7/8 → 9 → 10 → 13 → 14 → 15 → 17. Lo único que no depende del estado del modelo es el paso 1, es decir, todos los índices de las tablas y del puente. Esa es la clave para quitárselo a la GPU.

### 1.3 Coste en CPU por fase (`logos medir`)

Referencia anotada en `AGENTS.md`, medida en la sesión principal con la máquina libre: **137 µs/byte**. De ellos, ~36 µs son las cadenas, ~40 µs la lectura con los 64 nodos y ~21 µs la proyección.

Medido hoy en este worktree (`target/release/logos.exe medir`, 5 000 bytes tras 2 000 de calentamiento, semilla 1) **[medido]**. Las tres primeras columnas son con la máquina libre (carga de CPU del 4 % antes de empezar). Las dos últimas son de un primer intento con la CPU al 100 % por otro `logos.exe` (seguramente la sesión principal), que muestra cuánto ensucia la medición tener otro proceso compitiendo:

| fase | libre 1 | libre 2 | libre 3 | ocupada 1 | ocupada 2 |
|---|---:|---:|---:|---:|---:|
| lectura (`read_byte`, con los 64 nodos) | 42,1 | 42,5 | 42,2 | 100,0 | 65,5 |
| enjambre de 10 cadenas | 77,3 | 85,7 | 77,3 | 136,2 | 115,2 |
| └ de ello, la proyección | 20,7 | 20,4 | 21,1 | 22,9 | 20,8 |
| re-lectura hipotética | 4,9 | 4,9 | 4,9 | 11,2 | 8,0 |
| plasticidad | 3,0 | 3,0 | 3,0 | 6,1 | 4,5 |
| **total (µs/byte)** | **127,3** | **136,2** | **127,4** | 253,6 | 193,3 |
| bytes/s | 7 850 | 7 341 | 7 845 | 3 941 | 5 170 |

El enjambre (77 µs, de ellos ~21 de la proyección y ~56 de las 10 cadenas, el colapso y las 9 absorciones) y la lectura con los nodos (42 µs) son el 94 % del paso.

---

## 2. Por qué un solo flujo no rinde en la GPU

**Latencias medidas en esta máquina** con [`logos_gpu_bench.cu`](gpu-bench/logos_gpu_bench.cu) y el crate de prueba de `cudarc` **[medido]**, driver WDDM, 5 000 repeticiones. Las medí dos veces: con la CPU libre y con la CPU al 100 % por otro proceso.

| operación | CPU libre: mediana | p90 | CPU ocupada: mediana | p90 |
|---|---:|---:|---:|---:|
| kernel vacío + `cudaDeviceSynchronize` (CUDA C) | 11,2 µs | 23,5 µs | 11,4 µs | 19,3 µs |
| kernel vacío + sincronizar desde Rust (`cudarc` 0.19) | 10,5 µs | 11,0 µs | 15,3 µs | 26,6 µs |
| kernels encadenados sin sincronizar (CUDA C) | 7,1 µs/kernel | | 13,1 µs/kernel | |
| kernels encadenados sin sincronizar (`cudarc` 0.19) | 6,75 µs/kernel | | 12,7 µs/kernel | |
| copiar 4 bytes GPU → CPU (síncrono) | 8,4 µs | 24,3 µs | 12,6 µs | 22,3 µs |
| 6 kernels sueltos + sincronizar | 43,9 µs | 52,4 µs | 54,3 µs | 107,3 µs |
| **CUDA Graph** de 6 kernels + sincronizar | **9,9 µs** | 17,2 µs | 15,3 µs | 32,3 µs |

Con WDDM, cada lanzamiento cuesta ~7 µs aunque no se sincronice, y una ida y vuelta completa ~11 µs. Un paso del modelo necesita unos 12 kernels, así que solo en lanzamientos ya se van ~85 µs. Un CUDA Graph lo baja a ~10 µs por paso, pero el problema de fondo sigue ahí.

**Paso real con B = 1** (prototipo v2, 12 kernels por paso, CPU libre) **[medido]**: **215 µs/byte** (4 640 B/s), frente a 127–136 µs en la CPU. Por kernel: sub-mapa 72 µs, lectura 47 µs, proyección (cuBLAS) 33 µs, ganador 26 µs… El sub-mapa logístico es un bucle de 256 iteraciones dependientes en f64 dentro de un solo hilo. Una GeForce GA104 hace f64 a 1/64 de la velocidad de f32, y un hilo de GPU a ~1,7 GHz no puede ocultar esa latencia. En la CPU ese mismo bucle cuesta poco.

Aunque se fusionara todo en un solo kernel persistente, un flujo solo ocupa un bloque de los 46 SM: el 98 % de la GPU quedaría parado y el paso seguiría siendo una cadena de reducciones y barreras. **Conclusión:** la GPU solo sirve si se procesan muchos flujos a la vez.

---

## 3. Diseño por lotes: B flujos independientes y tablas compartidas

### 3.1 Partición del estado

Hay que separar `HdcMemory` en dos piezas. Es la misma separación que necesita la versión CPU con varios hilos, así que conviene hacerla una sola vez:

- **`ModeloCompartido`** (una copia en la GPU, ~423 MB): `byte_basis` (fija), `write_projection`, `concept_nodes` y sus normas, `concept_tension`, los 7 horizontes, el puente, `word_df`, `conversational_samples_seen`, `mix_sets` y los contadores globales (`absorbed_ghost_states`, `total_steps_trained`).
- **`EstadoFlujo`** (B copias, ~535 KB cada una en el prototipo): `active_context`, `ngram_trace`, `global_inertial_field`, `context_mean`, `centered` (temporal), la entrada de la proyección por fases (temporal), 10 cadenas (estado 32 KB + driver/fase f64 + onda de 256), `empirical_byte_dist`, historias, segmento P/R, palabras de la pregunta, profundidades, turbulencia y acoplamiento.

**La CPU precalcula lo que solo depende del texto.** Para cada flujo y cada paso calcula los 7 índices de fila, si estamos dentro de la respuesta, las palabras de la pregunta en curso (hash de 64 bits) y los eventos «se cerró una pregunta» (para `word_df`). Lo sube por bloques de T = 256 pasos: ~40 B por byte y flujo, unos 7 MB/s a 170 K B/s **[estimado]**, despreciable para PCIe. En la GPU solo queda la consulta del IDF, porque `word_df` es aprendido. Así la máquina de estados de `update_conversational_topic_state` (normalización de acentos, stopwords, `P: ` / ` R: `) se queda en la CPU, idéntica a la actual. Hay que leer la entrada con un byte de adelanto, cosa que ya ocurre porque en el entrenamiento el texto se conoce de antemano.

### 3.2 Kernels de un paso (los que tiene el prototipo v2)

| kernel | malla | qué hace | ¿regla del proyecto? |
|---|---|---|---|
| `proj` (cuBLAS `SgemmStridedBatched`, 8 fases) | — | `hdc[s][b] = Σₖ phase[s][b&7][k] · proj[b][k]`: 8 GEMM de B × 1024 × 32 | lectura de la proyección aprendida |
| `k_scores` | B × 256 | filas de los horizontes y del puente, gating, sintaxis, habituación, mezcla y softmax del mezclador | |
| `k_submap` | B·10 hilos | parte escalar f64 de cada cadena + sub-mapa de 256 pasos (un hilo por cadena) | sin `rand`: caos determinista |
| `k_chains` | B·10 × 512 | estirar y plegar en D = 8192 (cabeza con valores viejos, barrera, cola con la cabeza nueva) + onda de 256 | |
| `k_collapse` | B × 256 | interferencia, argmax, cadena dominante | |
| `k_read_a` | B × 512 | **No-Drop:** 9 cadenas al campo inercial del flujo, en orden; ngram, contexto, media, centrado; coseno espejo con la re-lectura hipotética (sin guardar el vector hipotético) | No-Drop |
| `sims` (cuBLAS `Sgemm`) | — | B × 8192 × 64: similitud con los 64 nodos | |
| `k_winner` | B hilos | ganador con «conciencia» (tensión del paso anterior) | |
| `k_group` + `k_nodes` | 64 × 32 bloques | lista de flujos por nodo **en orden de flujo**; `bundle_weighted` de cada nodo con los centrados de sus flujos, uno detrás de otro; normas por trozos | determinista y sin atómicos |
| `k_read_b` | B × 512 | residuo al campo inercial con el nodo ya actualizado; byte emitido descartado al campo inercial (No-Drop); entrada de la proyección del paso siguiente | No-Drop |
| `k_plastic` | B × 128 | 2 filas de la proyección (`atomicAdd`); celdas de horizontes y puente con `atomicCAS`, que aplica exactamente `(x·decay + lr·c).clamp(lo, hi)`; turbulencia | plasticidad local, sin retropropagación |

Para la versión real faltan cosas que son pequeñas en tiempo: las fórmulas exactas de cada coeficiente, el gating jerárquico completo, el gradiente de `update_mixer` (11 × 256 sumas), `post_sim`, la decadencia de `empirical_byte_dist` y `modulate_vital_forces`.

### 3.3 Colisiones entre flujos en lo compartido

| Dato compartido | Problema | Propuesta |
|---|---|---|
| Celdas de horizontes y puente | dos flujos escriben la misma celda en el mismo paso | `atomicCAS` con la fórmula exacta, que equivale a aplicarlas en *algún* orden. Para que `--semilla` sea reproducible: ordenar las ≤ ~(14 + 4·W)·B actualizaciones del paso por (celda, flujo) con CUB y aplicarlas en ese orden (≈ 20 K claves con B = 1 024; **[estimado]** < 0,1 ms frente a ~6 ms del paso) |
| Filas de la proyección | hasta B flujos tocan la misma fila de 1024 si comparten byte objetivo (muy frecuente: espacios, vocales) | prototipo: `atomicAdd` (no determinista en el orden de suma). Determinista: agrupar flujos por byte objetivo y emitido, igual que con los nodos (trabajo B × 1024) |
| Nodos conceptuales | ~B/64 flujos ganan el mismo nodo en cada paso; `bundle_weighted` no es lineal y no se puede sumar en desorden | **prototipo v2**: reducción por nodo en orden de flujo, que reproduce la actualización secuencial «flujo 0, flujo 1, …». Todos los flujos eligen ganador contra la foto de los nodos del paso anterior (un paso de retraso) |
| `concept_tension` (frecuencia de victoria) | decae 0,999 por byte; ahora hay B victorias por paso | aplicar las B victorias en orden de flujo (`t ← 0,999·t + 0,001·[gana]` B veces, que para cada nodo tiene forma cerrada) |
| `mix_sets` (mezclador) | B gradientes calculados con los mismos pesos | promediar los B gradientes normalizados y **medir** la tasa: sumarlos daría pasos B veces mayores con pesos viejos. Es la decisión de entrenamiento por lotes con más riesgo para el BPB |
| `word_df`, contadores | sumas | `atomicAdd` de 1,0 (exacto hasta 2²⁴) o enteros |

Que las tablas se lean «con un paso de retraso» (lo que escribieron los otros flujos en el paso anterior) es lo mismo que pasa en la versión CPU con varios hilos. Allí el retraso es mayor, porque se fusionan deltas cada cierto número de bytes.

### 3.4 Reglas del proyecto en la versión por lotes

- **Sin atención, sin tokenizador, sin `rand`, sin plantillas:** no cambia nada. Las semillas de las cadenas de cada flujo salen de `--semilla` y del índice del flujo, de forma determinista.
- **Plasticidad local / sin retropropagación:** las mismas reglas locales. El mezclador sigue siendo una regresión logística de una capa (aprobada); solo cambia la forma de juntar los gradientes de B flujos.
- **No-Drop Law:** cada flujo absorbe en su campo inercial las 9 cadenas no dominantes, el residuo del nodo y el byte emitido descartado, igual que ahora, y el contador `absorbed_ghost_states` suma esas absorciones. **Ojo al guardar:** el checkpoint `LOGOS_V4` tiene *un* `global_inertial_field`. Guardar el del flujo 0 y tirar los demás violaría la ley. Hay que absorber los B campos en el que se guarda (`absorb_discarded_state` uno tras otro, en orden de flujo) y contarlos como estados absorbidos. Lo mismo vale para `active_context` y `ngram_trace`: se guarda el flujo 0 y los demás se absorben.
- **Nada hardcodeado:** la CPU precalcula los mismos hashes y la misma lista de palabras de función que hoy; no se añade nada.

### 3.5 Memoria y rendimiento

**Memoria** **[medido]** en el prototipo v2: 534,6 KB por flujo y 411,3 MB de tablas (+ 8 MB de base, 2 MB de nodos y 1 MB de proyección). La GPU tiene 8 GB y el escritorio ocupa ~0,84 GB. Caben unos **12 000 flujos** **[estimado]**. Probé hasta **B = 8 192 (4,4 GB de estado) y entra** **[medido]**. Pero el rendimiento ya no sube a partir de B ≈ 1 024, así que **B = 1 024–2 048** (0,55–1,1 GB) basta y deja margen.

**Rendimiento** **[medido]** del paso sintético con los tamaños reales ([`logos_gpu_bench_v2.cu`](gpu-bench/logos_gpu_bench_v2.cu)). Las tablas están rellenas con valores aleatorios y los índices salen de hashes del (flujo, paso). Mismo volumen de datos y mismas dependencias que el modelo, pero no sus números exactos. Con la CPU libre:

| B | µs/paso | µs por byte-flujo | bytes/s totales |
|---:|---:|---:|---:|
| 1 | 215,5 | 215,5 | 4 640 |
| 8 | 325,3 | 40,7 | 24 590 |
| 32 | 568,4 | 17,8 | 56 298 |
| 128 | 1 093,6 | 8,54 | 117 049 |
| 256 | 1 751,1 | 6,84 | 146 194 |
| 512 | 3 133,6 | 6,12 | 163 392 |
| 1 024 | 6 146,0 | 6,00 | 166 614 |
| 2 048 | 12 018,7 | 5,87 | 170 401 |
| 4 096 | 24 020,8 | 5,86 | **170 519** |
| 8 192 | 49 638,4 | 6,06 | 165 034 |

Lo ejecuté tres veces (una con la CPU ocupada, una con TF32 en las GEMM y una con la CPU libre). Con B ≥ 512 las tres coinciden dentro del ±2 %. TF32 reduce la proyección de 0,7 a 0,4 ms con B = 4 096, pero no cambia el total (168 K B/s), porque el cuello de botella está en otro sitio.

Reparto con B = 4 096 (µs por paso, medido con eventos CUDA) **[medido]**:

| proj | scores | submap | chains | collapse | read_a | sims | winner | group | nodes | read_b | plastic |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 681 | 178 | 1 107 | **11 146** | 119 | **7 016** | 484 | 57 | 190 | 395 | 2 281 | 408 |

- `k_chains` (46 %) y `k_read_a` (29 %) mandan, y los dos están **limitados por ancho de banda de DRAM**. Las cadenas leen y escriben 10 × 32 KB por flujo y `read_a` vuelve a leer esas 10 cadenas para la absorción No-Drop. Con B = 4 096 eso son ~5,4 GB por paso en `chains` → 12 ms a los 448 GB/s teóricos **[estimado]**, que coincide con los 11,1 ms medidos.
- Las dos GEMM (proyección y nodos) pesan poco: 1,2 ms en total.
- El sub-mapa f64 secuencial es el 4,6 % con B = 4 096 y el 8 % con B = 8 192.

**Versión ingenua (v1), para comparar** **[medido]**: 47 K B/s con B = 4 096. Calculaba `cos` en f64 en los 512 hilos de cada bloque, dejaba el sub-mapa de 256 pasos bloqueando todo el bloque y hacía la similitud con los nodos con reducciones de bloque y atómicos. Pasar a v2 multiplicó por 3,6. Muestra lo que pesan esos detalles en una GeForce.

**Margen que queda** **[estimado]**:
1. Guardar los estados de las cadenas en fp16/bf16 reduce a la mitad el tráfico de `chains` y `read_a`: ~+40 %. Cambia la precisión de un sistema caótico, así que hay que medir el BPB.
2. Fusionar la absorción No-Drop con el kernel de cadenas no es posible tal cual, porque la dominante se conoce después de ver las 10 ondas. Sí se puede hacer que `k_chains` guarde, además del estado nuevo, su contribución al campo inercial, y luego restar la de la dominante. Pero `bundle_weighted` aplasta en cada absorción y el orden importa, así que eso cambiaría la semántica. Prefiero no hacerlo.
3. Un CUDA Graph por paso solo importa con B pequeño.

Techo aproximado con (1): **~250–300 K B/s** **[estimado]**.

---

## 4. Opciones de implementación

### 4.1 `candle-core` 0.8 (la dependencia actual)

Ejecuté `cargo build --release --features cuda` (con `vcvars64.bat` cargado y `CARGO_TARGET_DIR` aparte) **[medido]**:

```
error: failed to run custom build command for `cudarc v0.13.9`
  thread 'main' panicked at ...\cudarc-0.13.9\build.rs:92:14:
  Unsupported cuda toolkit version: `13.2`. Please raise a github issue.
EXIT=101
```

`candle-core` 0.8.4 depende de `cudarc` 0.13.9, cuyo `build.rs` solo acepta CUDA 11.4–12.8 (lee `nvcc --version`). Con CUDA 13.2, la feature `cuda` del `Cargo.toml` actual **no compila**.

**¿Y actualizando candle?** Probé `candle-core` 0.11.1, la última, que ya usa `cudarc` 0.19.10, en un crate aislado con `features = ["cuda"]` **[medido]**:

- Tal cual: falla al compilar `candle-kernels` con `nvcc`. La CCCL de CUDA 13.2 exige el preprocesador estándar de MSVC: `fatal error C1189: #error: MSVC/cl.exe with traditional preprocessor is used ... /Zc:preprocessor` (en `reduce.cu`).
- Con el apaño `NVCC_APPEND_FLAGS=-Xcompiler /Zc:preprocessor` pasa ese punto, pero falla en otro kernel: `cub/device/device_scan.cuh(184): error: name followed by "::" must be a class or namespace name` en `src/moe/moe_wmma.cu`. Es una incompatibilidad de la API de CUB de CUDA 13.

Así que hoy **ninguna versión de candle compila con CUDA en esta máquina**. Las alternativas serían instalar CUDA 12.8 en paralelo o esperar a una versión de candle que soporte CUDA 13.

Aunque compilara, candle no encaja con este modelo. Cada operación de tensor es un lanzamiento de kernel y una reserva de memoria, y casi nada del ciclo es álgebra estándar: el plegado con índice desplazado y dependencia cabeza/cola, el sub-mapa secuencial en f64, la absorción No-Drop en orden con aplastamiento, los hashes, el `atomicCAS` con *clamp* y la reducción ordenada por nodo. Habría que escribirlos como `CustomOp` en CUDA de todos modos, y candle solo aportaría las dos GEMM.

### 4.2 `cudarc` directo con kernels propios — **recomendado**

Probé un crate aislado con `cudarc` 0.19.10 (`default-features = false`, features `std`, `driver`, `nvrtc`, `cuda-version-from-build-system`, `fallback-dynamic-loading`). Compila en 11 s, compila un kernel con NVRTC en tiempo de ejecución, lo lanza 5 000 veces y el resultado es correcto (`x[0] = 5000`) con CUDA 13.2 **[medido]**. Latencias desde Rust con la CPU libre: 10,5 µs lanzar + sincronizar y 6,75 µs por kernel encadenado, lo mismo que desde CUDA C (§2).

- Los kernels se escriben en CUDA C, como los del prototipo, que se pueden reutilizar casi tal cual. Se compilan con NVRTC al arrancar, así que **no hace falta `cl.exe` ni `nvcc` para `cargo build`**, solo el toolkit (o su DLL de NVRTC) en tiempo de ejecución. Alternativa: PTX precompilado con `nvcc` en `build.rs`.
- cuBLAS sale del propio `cudarc` (`cudarc::cublas`) para las dos GEMM.
- Se puede poner detrás de una feature `gpu` y un subcomando, por ejemplo `logos entrenar --gpu --flujos 1024`. El build por defecto no cambia y `evaluar`, `chat`, etc. siguen en CPU leyendo el mismo checkpoint `LOGOS_V4`.
- Conviene arreglar o quitar la feature `cuda = ["candle-core/cuda"]`, que hoy está rota con este toolkit. `candle` solo se usa en `compute_tensor_concept_energy` (diagnóstico), así que puede quedarse solo en CPU.

### 4.3 Otras

| opción | a favor | en contra |
|---|---|---|
| C++/CUDA compilado con `nvcc` + FFI (`cc` crate) | el prototipo ya está en CUDA C | en Windows necesita `cl.exe` + `nvcc` en cada `cargo build` (tuve que cargar `vcvars64.bat` a mano) |
| CubeCL (kernels en Rust, varios backends) | todo en Rust | más joven; no lo probé; habría que comprobar el soporte de f64 y atómicos CAS |
| wgpu / WGSL | multiplataforma | **WGSL no tiene f64** y las cadenas lo usan; atómicos de float limitados |
| rust-cuda (`rustc_codegen_nvvm`) | kernels en Rust | poco maduro, sobre todo en Windows |

---

## 5. Riesgos y cómo verificar que la calidad no cambia

### 5.1 Riesgos

1. **El entrenamiento por lotes cambia la dinámica** (no es un fallo de la GPU): un paso de retraso en las tablas y los nodos, los B gradientes del mezclador, la tensión con B victorias y el campo inercial por flujo. Puede subir o bajar el BPB. Por eso conviene medirlo antes en la versión CPU con varios flujos.
2. **No determinismo:** los atómicos (`atomicAdd`, `atomicCAS` con colisiones) dependen del orden de llegada, y en un sistema caótico una diferencia de 1 ulp cambia toda la trayectoria. `--semilla` dejaría de reproducir. Solución: aplicar lo compartido ordenado por (celda, flujo) (§3.3). Es barato, pero hay que hacerlo desde el principio.
3. **No hay igualdad bit a bit con la CPU:** las reducciones en GPU suman en otro orden. La comparación de calidad tiene que ser estadística (BPB) y la de corrección, por kernel (§5.2).
4. **f64 en GeForce** (1/64): hoy pesa un 4,6–8 %. Si en el futuro se añade más f64, puede crecer mucho.
5. **WDDM:** la GPU se comparte con el escritorio (0,84 GB ocupados; percentiles de latencia altos). Un kernel que tarde más de ~2 s dispara el TDR de Windows. Los kernels de aquí duran milisegundos, pero hay que evitar meter un bucle de muchos pasos dentro de un solo kernel.
6. **Dos implementaciones del mismo modelo:** cada cambio del modelo (y `AGENTS.md` pide medirlos a menudo) habría que hacerlo en CPU y en GPU. Las pruebas por kernel lo mitigan, pero es el mayor coste de mantenimiento.
7. **Datos:** B = 1 024 flujos necesitan 1 024 lectores de muestras. Hay que respetar el peso de cada dataset, la reserva 1 de cada 50 (`HOLDOUT_EVERY`) y `progreso.json` igual que ahora.

### 5.2 Plan de verificación

1. **Golden tests por kernel (corrección).** Un test detrás de la feature `gpu` hace esto: la CPU ejecuta un paso desde un estado conocido (semilla 1, después de N bytes de calentamiento) y guarda las salidas de cada fase (potencias, estados de las 10 cadenas, ondas, byte emitido, campo inercial tras la absorción, contexto, similitudes, ganador, filas de la proyección y celdas de las tablas tocadas). La GPU, con B = 1 y el mismo estado de entrada, ejecuta el mismo paso, y se comparan fase a fase con tolerancia relativa ~1e-5 (f32) y exacta para los enteros y el byte emitido. Solo un paso: en pasos largos el caos amplifica las diferencias de redondeo y la comparación deja de tener sentido.
2. **Contadores No-Drop:** después de N pasos con B flujos, `absorbed_ghost_states` tiene que crecer exactamente lo que se espera (9 + 1 + [emitido ≠ real] por byte y flujo, + B al guardar).
3. **Calidad (BPB).** El cerebro de referencia (`E:\Project-Logos\checkpoints\referencia_2mb.bin`, solo lectura; según su `progreso.json`, 763/763/380×5 muestras por dataset) da **2,328 BPB en total / 2,528 en respuestas**. El procedimiento:
   - Medir antes el **ruido**: entrenar el mismo presupuesto de 2 MB en CPU con `--semilla 1, 2, 3` y evaluar cada uno con `logos evaluar --semilla 1 --muestras 30 --cerebro <archivo>`. Así se sabe qué diferencia es real.
   - Entrenar en GPU con el mismo presupuesto y las mismas muestras para B ∈ {1, 64, 256, 1 024}, y evaluar en CPU con el mismo comando.
   - Criterio: el BPB total y el de respuestas quedan dentro de ±2σ del ruido medido, y la tabla de ablación de `evaluar` tiene el mismo signo para cada componente. Si B = 1 024 empeora más que eso, bajar B o revisar la agregación del mezclador antes de seguir.
   - Comparar también con la versión CPU con varios flujos de la sesión principal **al mismo B**: deberían dar BPB equivalentes. Si no, el problema está en el port a GPU y no en el entrenamiento por lotes.
4. **Cada optimización** (fp16 en las cadenas, fusiones) se acepta solo si repite el punto 3 sin empeorar, como pide `AGENTS.md`.

### 5.3 Plan de trabajo propuesto (si se decide seguir)

1. CPU: separar `ModeloCompartido` / `EstadoFlujo` y precalcular los índices (§3.1). Coordinar con la sesión principal, que lo necesita para los hilos.
2. Medir en CPU el efecto del entrenamiento por lotes en el BPB (§5.2.3).
3. GPU: portar los kernels del prototipo v2 con las fórmulas exactas, sobre `cudarc` 0.19 + NVRTC + cuBLAS, detrás de la feature `gpu`. Golden tests por kernel.
4. Bucle de entrenamiento: bloques de T = 256 pasos; guardar en `LOGOS_V4` absorbiendo los campos de cada flujo (No-Drop); reanudar con `progreso.json`.
5. Verificar el BPB con B ∈ {1, 64, 256, 1 024}. Después, optimizaciones medidas una a una.

---

## Apéndice: reproducir las mediciones

Desde una consola con `vcvars64.bat` cargado (`C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat`):

```bat
nvcc -O3 -arch=sm_86 -o logos_gpu_bench.exe docs\gpu-bench\logos_gpu_bench.cu
nvcc -O3 -arch=sm_86 -o logos_gpu_bench_v2.exe docs\gpu-bench\logos_gpu_bench_v2.cu -lcublas
logos_gpu_bench.exe       & rem latencias + paso ingenuo v1
logos_gpu_bench_v2.exe    & rem paso v2 (LOGOS_TF32=1 activa TF32 en las GEMM)
```

Prueba de `cudarc` 0.19 con CUDA 13.2 (no necesita `vcvars64.bat`): `cd docs\gpu-bench\cudarc_probe && cargo run --release`. Es un crate independiente con su propio `[workspace]`, así que no afecta al build de `project-logos`.

CPU: `cargo build --release` y después `target\release\logos.exe medir`. Conviene medir con la máquina libre: otro proceso usando la CPU duplica los tiempos (§1.3).

La salida completa de cada ejecución está en [`docs/gpu-bench/resultados.txt`](gpu-bench/resultados.txt).
