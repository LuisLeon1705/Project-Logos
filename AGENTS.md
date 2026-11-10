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
   - [`ChaosEngine`](src/chaos_engine.rs) ejecuta 10 trayectorias paralelas (`Rayon`) usando mapas deterministas acoplados (Lorenz + Logístico + Tent) alimentados por la entropía del propio flujo de bytes. No se permite usar la crate `rand`.
6. **Cero Backpropagation:**
   - Todo ajuste de pesos ocurre en [`HdcMemory::apply_local_plasticity_full`](src/hdc_memory.rs) impulsado por las tres fuerzas de Dinámica Vital:
     - Castigo por Disonancia ($\mathcal{L}_{\text{fric}}$)
     - Recompensa por Curiosidad Epistémica ($R_{\text{cur}}$)
     - Recompensa por Sincronización de Fase ($R_{\text{sync}}$)

---

## 2. Mapa de la Memoria (`src/hdc_memory.rs`)

El checkpoint `checkpoints/logos_brain.bin` (formato `LOGOS_V3`, ~400 MB) guarda:

1. **Espacio hiperdimensional ($D = 8192$):** `byte_basis` (256 × 8192, SplitMix/logístico determinista), `global_inertial_field` (*No-Drop Law*), `active_context`, `ngram_trace`, `concept_nodes` (64 × 8192) y `write_projection` (256 × 8192).
2. **Horizontes de contexto** (tablas hash → 256 bytes): `byte_transition_field` (1 B), `trigram_sketch` (2 B), `pentagram_sketch` (4 B), `octagram_sketch` (7 B), `dodeca_sketch` (12 B), `vigesimal_sketch` (24 B) y `quadragesima_sketch` (48 B).
3. **Puente conversacional por palabra** (`semantic_bridge_sketch`, 2 bancos Count-Min de 65 536 × 256): fila = hash(palabra de la pregunta, últimos `BRIDGE_CONTEXT_BYTES` = 3 bytes de la respuesta). Al generar, cada palabra vota ponderada por su IDF aprendido (`word_df`, `conversational_samples_seen`). Las palabras sin frecuencia aprendida no votan. Si la pregunta solo tiene palabras gramaticales, se usa el hash de sus bytes crudos (nunca una constante compartida).
4. Se eliminaron `macro_sketch`, `program_cursor` y el puente antiguo indexado por (hash exacto de frase, posición en la respuesta): eran tablas de reproducción posicional, es decir, plantillas encubiertas.

**Protocolo de bytes:** conversación `P: <pregunta> R: <respuesta>` + `END_OF_SAMPLE` (0x03), texto libre `<texto>` + 0x03. El segmento de respuesta va de ` R: ` a 0x03, y el puente solo aprende dentro de él. La generación termina cuando el modelo emite 0x03.

---

## 3. Datos y comandos

- Los datasets están en `datasets.json` (repo, archivo, formato, grupo, peso). [`src/datasets.rs`](src/datasets.rs) los descarga con `hf-hub` y los lee en streaming. Los errores de descarga se informan, no se tragan, y **no hay corpus de respaldo embebido**: sin datos, `entrenar` falla con un mensaje.
- 1 de cada 50 muestras de cada dataset (`HOLDOUT_EVERY`) se reserva para `logos evaluar` y nunca se entrena.
- `checkpoints/progreso.json` guarda cuántas muestras se consumieron de cada dataset para reanudar.
- CLI en español: `descargar`, `entrenar`, `evaluar`, `chat`, `preguntar`, `continuar`, `estado`, `ayuda` (ver `src/main.rs`).

---

## 4. Historia: por qué se rehízo (noviembre de 2026)

- El chat respondía bien solo a 31 pares escritos a mano (`conversation_corpus.rs`), entrenados 6 pasadas con más peso que los datos reales. `--write-snake` reproducía `snake_corpus.rs` por posición de byte. Ambos se borraron.
- `"que"` devolvía el programa de ordenar porque en `"Ordena una lista de numeros"` **todas** las palabras estaban en la lista de stopwords (ajustada a esos pares). Su hash era la semilla vacía, igual que el de `"que"`.
- `ensure_conversational_layer_trained` borraba el puente (`fill(0.0)`) cada vez y usaba solo 230 ejemplos de Hugging Face.

## 5. Hoja de ruta sugerida

1. Medir con `logos evaluar` antes y después de cada cambio: *modelo* contra *constante*, y en respuestas *con puente* contra *sin puente*.
2. Probar otros valores de `BRIDGE_CONTEXT_BYTES` (2–4) y del peso del puente (1.60 en `project_state_open_ended`), siempre midiendo con datos reservados.
3. Las tablas hash colisionan mucho con cientos de MB de datos. Valorar aumentar cubetas dentro del presupuesto de RAM.

## 6. Prohibido reintroducir

- Corpus de pares pregunta→respuesta escritos a mano, programas completos embebidos o cualquier tabla indexada por posición absoluta dentro de una respuesta.
- Listas de stopwords con palabras de contenido elegidas para que ciertas preguntas funcionen.
