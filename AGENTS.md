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

## 2. Mapa Detallado de la Memoria (`src/hdc_memory.rs`)

El archivo de checkpoint `checkpoints/logos_brain.bin` (~489 MB, formato mágico `LV5_8192`) persiste las siguientes estructuras:

1. **Espacio Hiperdimensional Continuo ($D = 8192$):**
   - `byte_basis: Vec<HyperVector>` ($256 \times 8192$): Base ortogonal determinista generada con SplitMix64.
   - `global_inertial_field: HyperVector` ($8192$): Memoria inercial perpetua (*No-Drop Law*).
   - `active_context: HyperVector` ($8192$) y `ngram_trace: HyperVector` ($8192$): Estado excitado actual del grafo.
   - `concept_nodes: Vec<HyperVector>` ($64 \times 8192$): Nodos conceptuales plásticos evaluados en GPU/CPU vía `candle_core::Tensor::matmul`.
   - `write_projection: Vec<f32>` ($256 \times 8192$): Matriz de proyección de estado HDC a los 256 canales `u8`.

2. **Jerarquía de Horizontes Contextuales Multiescala (con Compuerta Consensual en 64 bits `f64`):**
   - `byte_transition_field` (**1 byte / 8 bits**): $256 \times 256$.
   - `trigram_sketch` (**2 bytes / 16 bits**): $4,096 \times 256$.
   - `pentagram_sketch` (**4 bytes / 32 bits**): $32,768 \times 256$.
   - `octagram_sketch` (**7 bytes / 56 bits**): $65,536 \times 256$.
   - `dodeca_sketch` (**12 bytes / 96 bits**): $65,536 \times 256$.
   - `vigesimal_sketch` (**24 bytes / 192 bits**): $65,536 \times 256$.
   - `quadragesima_sketch` (**48 bytes / 384 bits**): $65,536 \times 256$.
   - `macro_sketch` (**Fase estructural por concepto**): $65,536 \times 256$ (usado por `--write-snake`).
   - `semantic_bridge_sketch` (**Puente Asociativo Conversacional Count-Min de 64 bits**): $131,072 \times 256$.

---

## 3. Diagnóstico Técnico del Comportamiento Actual (Por qué ocurre lo que el usuario observó)

Durante las pruebas interactivas con `--chat`, el usuario observó dos fenómenos clave que todo agente debe entender antes de tocar el código:

### Fenómeno A: ¿Le dimos la respuesta de *Tic Tac Toe*?
- **Sí, como par de entrenamiento en el corpus conversacional.** En [`src/conversation_corpus.rs`](src/conversation_corpus.rs) (`CONVERSATIONAL_FOUNDATION_PAIRS`) incluimos 31 pares `P: ... R: ...\n` (incluyendo `"P: Haz un juego de Tic Tac Toe R: ..."`), los cuales fueron entrenados mediante `step_mirror_cycle` junto con 150 diálogos descargados de Hugging Face (`bertin-project/alpaca-spanish` y `FreedomIntelligence/alpaca-gpt4-spanish`).
- El modelo **no tiene un `if prompt == "Tic Tac Toe"`**, pero sí memorizó asociativamente la secuencia byte a byte de ese entrenamiento dentro de `semantic_bridge_sketch` bajo el hash de 64 bits `0x21EE017B15647C55` (correspondiente a las palabras `juego` + `tic` + `tac` + `toe`).

### Fenómeno B: ¿Por qué falló `"hola, puedes hacerme una calculadora de suma?"` y por qué `"que"` imprimió un programa de ordenar vectores?
1. **Sensibilidad del Hash Exacto de Frase (`topic_signature`):**
   - En [`HdcMemory::flush_topic_word`](src/hdc_memory.rs#L385-L405), cada palabra que no está en `is_conversational_stopword` modifica `self.topic_signature` mediante:
     ```rust
     self.topic_signature = self.topic_signature.rotate_left(13) ^ h.wrapping_mul(0x9E37_79B9_7F4A_7C15);
     ```
   - Esto significa que `topic_signature` es un **hash exacto del conjunto ordenado de palabras del prompt**.
   - Cuando el usuario escribió `"hola, puedes hacerme una calculadora de suma?"`, las palabras `hola`, `hacerme`, `calculadora`, `suma` produjeron el hash `0x834A39DAE25A51BF`.
   - Como ese hash exacto jamás apareció durante el entrenamiento, `semantic_bridge_sketch` devolvió `0.0` en ambos bancos *Count-Min*, y el modelo intentó generar apoyándose únicamente en transiciones locales de N-gramas (`Construy b fn example() { fn counto gua entro de la partida: Jugador '{}' !"`).
2. **Colisión de la Semilla Vacía al ingresar solo una *stopword* (`"que"`):**
   - En [`is_conversational_stopword`](src/hdc_memory.rs#L1168-L1196), `"que"` es filtrada como *stopword*.
   - Por lo tanto, al escribir solo `"que"`, `flush_topic_word` no actualizó `topic_signature`, dejándolo en su valor inicial de reinicio (`0x9E3779B97F4A7C15`).
   - Durante el entrenamiento de `alpaca-spanish`, el último par cuyo prompt corto solo contenía palabras filtradas también dejó `topic_signature = 0x9E3779B97F4A7C15` (o colisionó con el ejemplo de `nums.sort()` / `sum`), provocando que `"que"` disparara ese bloque de código.

---

## 4. Hoja de Ruta para el Próximo Agente (Cómo lograr Generalización Composicional)

Para que **Project-Logos** responda a preguntas formuladas de maneras nuevas (por ejemplo, `"hola, puedes hacerme una calculadora de suma?"`) sin requerir que la frase exacta haya sido vista antes:

1. **Reemplazar el XOR Global de Frase (`topic_signature`) por Superposición de Palabras Clave Individuales (*Bag-of-Words Count-Min Query*):**
   - En lugar de consultar `semantic_bridge_sketch` con un único `topic_signature` que mezcla todas las palabras del prompt (donde una sola palabra extra como `"hola"` o `"hacerme"` cambia todo el hash), guarda una lista de los hashes de 64 bits de cada palabra significativa del prompt: `prompt_words: [u64; 8]`.
   - En `apply_local_plasticity_full` y en `project_state_open_ended`, suma los potenciales asociativos sobre cada palabra individual $w_k \in \text{prompt\_words}$ ponderada por su rareza (IDF empírico). Así, `"hola, puedes hacerme un juego de tic tac toe"` compartirá los mismos atractores de `"tic"`, `"tac"`, `"toe"` aunque tenga palabras de saludo adicionales.
2. **Fallback cuando `prompt_words` queda vacío (Prompts de solo *stopwords* como `"que"`):**
   - Si al terminar `P: ... R: ` ninguna palabra superó el filtro de *stopwords*, usar el hash de los bytes crudos del prompt (`trimmed.bytes()`) en lugar de dejar la constante fija `0x9E3779B97F4A7C15`.
3. **Ampliar `is_conversational_stopword` con verbos conversacionales de cortesía:**
   - Añadir `"hola"`, `"puedes"`, `"podrias"`, `"hacerme"`, `"dime"`, `"por"`, `"favor"`, `"quiero"`, `"necesito"` a `is_conversational_stopword` para que las palabras de cortesía no desvíen el núcleo semántico del pedido.
4. **Escalado del Entrenamiento en Hugging Face:**
   - Aumentar el límite de muestras en [`Trainer::ensure_conversational_layer_trained`](src/trainer.rs) (actualmente 150 de `alpaca-spanish` + 80 de `alpaca-gpt4-spanish`) para cubrir miles de conceptos conversacionales y de programación.

---

## 5. Archivos que NO deben usarse ni re-activarse
- `src/assistant_corpus.rs`: Archivo legado de una etapa anterior; actualmente **no está importado** en `main.rs` ni en `trainer.rs`. No re-introducir ningún clasificador de plantillas fijas.
