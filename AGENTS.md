# AGENTS.md — Guía de Contexto y Arquitectura para Agentes de IA

Este documento contiene todo el contexto arquitectónico, las reglas inquebrantables, las decisiones matemáticas y el diagnóstico honesto del estado actual de **Project-Logos** para cualquier agente o desarrollador que continúe el trabajo en este repositorio.

---

## 1. Reglas Inquebrantables del Proyecto (System Spec)

Cualquier modificación futura a **Project-Logos** **DEBE** respetar estrictamente estas reglas:

1. **NO es un LLM / Prohibido usar Atención $O(N^2)$:**
   - No introduzcas capas Transformer, *Self-Attention*, ni llamadas a APIs externas de LLMs.
2. **Prohibido usar Tokenizadores Pre-entrenados:**
   - El sistema opera exclusivamente a nivel de bytes crudos (`u8` en `0..=255`).
3. **Prohibido hacer Trampa con Plantillas o Clasificadores Fijos (`No Hardcoded Switchboards`):**
   - **Importante:** En una iteración previa se intentó mapear el prompt del usuario a un `match` de 8 plantillas fijas (`resolve_chaotic_intent` / `ASSISTANT_SKILLS`). El usuario detectó esto inmediatamente al pedir *"Haz un juego de Tic Tac Toe"* y recibir *Conway's Game of Life*.
   - **Regla de Oro:** Toda salida en `--chat` y `--ask` debe emerger **byte a byte** desde las tablas asociativas y proyecciones HDC aprendidas ([`HdcMemory::project_state_open_ended`](src/hdc_memory.rs)), jamás desde un `match` o selector de strings pre-escritos.
4. **Prohibición de Poda (*No-Drop Law*):**
   - Ningún estado caótico no ganador ni byte candidato descartado se elimina silenciosamente. Siempre debe absorberse mediante [`HdcMemory::absorb_discarded_state`](src/hdc_memory.rs) o [`HdcMemory::absorb_discarded_byte`](src/hdc_memory.rs) en `global_inertial_field` ($D = 8192$), incrementando `absorbed_ghost_states`.
5. **Motor de 10 Cadenas Caóticas Deterministas (`K = 10`, Cero `rand`):**
   - [`ChaosEngine`](src/chaos_engine.rs) ejecuta 10 trayectorias independientes usando mapas deterministas acoplados (Lorenz + Logístico + Tent) alimentados por la entropía del propio flujo de bytes. No se permite usar la crate `rand`. Se calculan en secuencia: medido con `logos medir`, repartirlas con Rayon por byte costaba más de lo que ganaba (112 µs y 95 µs frente a 78 µs).
6. **Cero Backpropagation:**
   - Todo ajuste de pesos es local: [`HdcMemory::apply_local_plasticity_full`](src/hdc_memory.rs) (tablas y proyección) y [`HdcMemory::update_mixer`](src/hdc_memory.rs) (mezcla de componentes, regresión logística de una capa sobre el byte real, sin propagar gradientes a otras capas ni en el tiempo; aprobado por el usuario como compatible con esta regla). Las tres fuerzas de Dinámica Vital modulan la plasticidad:
     - Castigo por Disonancia ($\mathcal{L}_{\text{fric}}$)
     - Recompensa por Curiosidad Epistémica ($R_{\text{cur}}$)
     - Recompensa por Sincronización de Fase ($R_{\text{sync}}$)

---

## 2. Mapa de la Memoria (`src/hdc_memory.rs`)

El checkpoint `checkpoints/logos_brain.bin` (formato `LOGOS_V4`, ~415 MB; los `LOGOS_V3` se convierten al cargar) guarda:

1. **Espacio hiperdimensional ($D = 8192$):** `byte_basis` (256 × 8192, SplitMix/logístico determinista), `global_inertial_field` (*No-Drop Law*), `active_context`, `ngram_trace`, `concept_nodes` (64 × 8192), `context_mean` y `write_projection` (256 × 1024: la lectura del byte `b` solo usa las dimensiones `(b & 7) + 8k`, así que solo se guardan esas).
2. **Horizontes de contexto** (tablas hash → 256 bytes): `byte_transition_field` (1 B), `trigram_sketch` (2 B), `pentagram_sketch` (4 B), `octagram_sketch` (7 B), `dodeca_sketch` (12 B), `vigesimal_sketch` (24 B) y `quadragesima_sketch` (48 B).
3. **Puente conversacional por palabra** (`semantic_bridge_sketch`, 2 bancos Count-Min de 65 536 × 256): fila = hash(palabra de la pregunta, últimos `BRIDGE_CONTEXT_BYTES` = 3 bytes de la respuesta). Al generar, cada palabra vota ponderada por su IDF aprendido (`word_df`, `conversational_samples_seen`). Las palabras sin frecuencia aprendida no votan. Si la pregunta solo tiene palabras gramaticales, se usa el hash de sus bytes crudos (nunca una constante compartida).
4. **Componentes y mezcla:** `component_scores` calcula 11 puntuaciones por byte (`COMPONENT_NAMES`: hdc, 1B…48B, puente, sintaxis, habituación). `mix_sets` las combina; `MixerMode::Unica` (por defecto) aprende un vector, `Concepto` uno por nodo, `Fija` usa `DEFAULT_MIX` (los pesos originales).
5. **Nodos conceptuales:** compiten sobre el contexto **centrado** (`active_context - context_mean`) con penalización por frecuencia de victoria (`CONCEPT_CONSCIENCE` = 3, DeSieno 1988). Sin eso, el nodo 0 ganaba el 100 % de las veces (medido) y los otros 63 nunca aprendían.
6. Se eliminaron `macro_sketch`, `program_cursor` y el puente antiguo indexado por (hash exacto de frase, posición en la respuesta): eran tablas de reproducción posicional, es decir, plantillas encubiertas.

**Protocolo de bytes:** conversación `P: <pregunta> R: <respuesta>` + `END_OF_SAMPLE` (0x03), texto libre `<texto>` + 0x03. El segmento de respuesta va de ` R: ` a 0x03, y el puente solo aprende dentro de él. La generación termina cuando el modelo emite 0x03.

---

## 3. Datos y comandos

- Los datasets están en `datasets.json` (repo, archivo, formato, grupo, peso). [`src/datasets.rs`](src/datasets.rs) los descarga con `hf-hub` y los lee en streaming. Los errores de descarga se informan, no se tragan, y **no hay corpus de respaldo embebido**: sin datos, `entrenar` falla con un mensaje.
- 1 de cada 50 muestras de cada dataset (`HOLDOUT_EVERY`) se reserva para `logos evaluar` y nunca se entrena.
- `checkpoints/progreso.json` guarda cuántas muestras se consumieron de cada dataset para reanudar.
- CLI en español: `descargar`, `entrenar`, `evaluar`, `medir`, `chat`, `preguntar`, `continuar`, `estado`, `ayuda` (ver `src/main.rs`).
- `checkpoints/referencia_2mb.bin`: cerebro de 2 MB (semilla 1, mezcla única) para comparar cambios con `logos evaluar --semilla 1 --muestras 30 --cerebro checkpoints/referencia_2mb.bin`.

---

## 4. Historia: por qué se rehízo (noviembre de 2026)

- El chat respondía bien solo a 31 pares escritos a mano (`conversation_corpus.rs`), entrenados 6 pasadas con más peso que los datos reales. `--write-snake` reproducía `snake_corpus.rs` por posición de byte. Ambos se borraron.
- `"que"` devolvía el programa de ordenar porque en `"Ordena una lista de numeros"` **todas** las palabras estaban en la lista de stopwords (ajustada a esos pares). Su hash era la semilla vacía, igual que el de `"que"`.
- `ensure_conversational_layer_trained` borraba el puente (`fill(0.0)`) cada vez y usaba solo 230 ejemplos de Hugging Face.

## 5. Resultados medidos y hoja de ruta

Medido con `evaluar --semilla 1` sobre cerebros de 2 MB (BPB total / en respuestas): pesos fijos 2.791 / 2.995; **mezcla única 2.328 / 2.528**; mezcla por concepto 2.396 / 2.592. Con 400 KB el puente no aportaba (−0.01); con 2 MB sí (+0.09 en respuestas). Velocidad: 925 → 137 µs/byte.

1. Medir siempre con `logos evaluar` (BPB y ablación) antes y después de cada cambio; conservar solo lo que mejore.
2. La mezcla por concepto podría ganar con mucho más entrenamiento (más ejemplos por vector); volver a medirla a 50–100 MB.
3. Probar `BRIDGE_CONTEXT_BYTES` (2–4) midiendo con datos reservados.
4. Las tablas hash colisionan con cientos de MB de datos: valorar más cubetas dentro del presupuesto de RAM.
5. Lo que más pesa ahora (137 µs): las 10 cadenas (~36 µs), la lectura con los 64 nodos (~40 µs) y la proyección (~21 µs).
6. Entrenamiento con varios lectores (`train_parallel`, `merge_learning`): las tablas de conteo suman deltas, la mezcla (aprendida por gradiente) y los prototipos promedian. Sumar la mezcla diverge (8.65 BPB, medido). Con 8 lectores y rondas de 16 KB: 2.327 BPB a 2 MB, igual que secuencial, a ~32 800 B/s.
7. GPU: diseño en curso en otra rama (`docs/gpu-kernels.md`); un solo flujo no rinde en GPU por la dependencia byte a byte.

## 6. Prohibido reintroducir

- Corpus de pares pregunta→respuesta escritos a mano, programas completos embebidos o cualquier tabla indexada por posición absoluta dentro de una respuesta.
- Listas de stopwords con palabras de contenido elegidas para que ciertas preguntas funcionen.
