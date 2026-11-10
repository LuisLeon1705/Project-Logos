# Project-Logos: Non-LLM Chaotic Language & Code Acquisition Core

**Project-Logos** es una arquitectura experimental escrita desde cero en **Rust (Edición 2024)** para investigar la adquisición de lenguaje y síntesis de código a nivel de bytes puros (`u8`) **reemplazando por completo el paradigma Transformer/LLM**.

El sistema opera bajo cuatro restricciones fundacionales estrictas:
1. **Cero Atención $O(N^2)$:** Prohibido el uso de matrices de *Self-Attention* o *Cross-Attention*.
2. **Cero Tokenizadores Pre-entrenados:** Sin BPE, WordPiece ni SentencePiece. Todo el flujo entra y sale como bytes crudos (`u8` en `0..=255`).
3. **Cero Backpropagation:** No existe grafo de autograd ni descenso de gradiente global. El aprendizaje ocurre en línea mediante **plasticidad local homeostática** guiada por tres fuerzas de Dinámica Vital.
4. **Ley de Prohibición de Poda (*No-Drop Law*):** Ningún estado o trayectoria caótica descartada se elimina con `drop()`. Todo estado no ganador se atenúa e integra perpetuamente como tensión de fondo en el campo inercial global ($D = 8192$).

---

## Arquitectura del Sistema

```
Flujo de Bytes Crudos (u8) [Hugging Face Hub / Corpus Local]
       │
       ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 1. CICLO DE ESPEJO (Mirror Cycle: Read <-> Write)                       │
│    • Antes de leer el byte real X_t, el enjambre caótico intenta        │
│      colapsar y emitir su predicción X̂_t.                               │
│    • Se simula la re-lectura de X̂_t (probe_hypothetical_read) para      │
│      medir la contradicción interna con el estado real producido por X_t│
└─────────────────────────────────────────────────────────────────────────┘
       │
       ├──► ┌─────────────────────────────────────────────────────────────┐
       │    │ 2. MOTOR DE 10 CADENAS CAÓTICAS (src/chaos_engine.rs)       │
       │    │    • K = 10 trayectorias paralelas lock-free (Rayon).       │
       │    │    • Mapas deterministas Lorenz-Logístico-Tent acoplados    │
       │    │      (Cero `rand` / PRNG estocástico).                      │
       │    │    • Colapso por interferencia constructiva de fase         │
       │    │      (Parámetro de orden de Kuramoto R_sync).               │
       │    └─────────────────────────────────────────────────────────────┘
       │
       └──► ┌─────────────────────────────────────────────────────────────┐
            │ 3. MEMORIA HIPERDIMENSIONAL Y MULTIESCALA (src/hdc_memory.rs)│
            │    • Espacio vectorial continuo D = 8192 (f32 / f64).       │
            │    • Campo Inercial Global (No-Drop Law): absorbe todos     │
            │      los estados fantasma descartados (absorbed_ghost_states)│
            │    • 64 Nodos Conceptuales plásticos con resonancia Candle. │
            │    • Síntesis de potenciales en 64 bits (IEEE-754 f64).     │
            │    • Horizontes léxicos jerárquicos (1B..48B / 384 bits)    │
            │      + Puente Asociativo Count-Min de doble hash (64 bits). │
            └─────────────────────────────────────────────────────────────┘
```

### Componentes Principales

| Archivo | Rol en la Arquitectura |
| :--- | :--- |
| [`src/main.rs`](src/main.rs) | CLI, parseo de banderas (`--chat`, `--ask`, `--curriculum`, `--write-snake`, `--fresh`, `--cpu`) e inicialización de dispositivo (`candle_core::Device`). |
| [`src/chaos_engine.rs`](src/chaos_engine.rs) | Motor determinista de $K = 10$ cadenas caóticas paralelas (`Rayon`), mapas estiramiento/plegado no lineal y cálculo de entropía de Shannon / coherencia de fase $R_{\text{sync}}$. |
| [`src/hdc_memory.rs`](src/hdc_memory.rs) | Álgebra Hiperdimensional ($D = 8192$), *No-Drop Law*, síntesis de potenciales en 64 bits (`f64`), sketches contextuales hasta **384 bits (`48 bytes`)**, puente asociativo *Count-Min* de 64 bits y persistencia binaria (`LV5_8192`). |
| [`src/trainer.rs`](src/trainer.rs) | Ciclo de Espejo (`Read <-> Write`), Dinámica Vital ($\mathcal{L}_{\text{fric}}$, $R_{\text{cur}}$, $R_{\text{sync}}$), streaming desde Hugging Face Hub (`hf-hub`), bucle REPL (`--chat`) y compilador en el bucle (`rustc`). |
| [`src/conversation_corpus.rs`](src/conversation_corpus.rs) | Pares base de calibración conversacional (`P: ... R: ...\n`) y programas multi-línea en Rust para anclaje sintáctico. |
| [`src/snake_corpus.rs`](src/snake_corpus.rs) | Programa autónomo completo del juego Snake en Rust para la prueba de síntesis y compilación (`--write-snake`). |

---

## Función de Dinámica Vital (Aprendizaje sin Backpropagation)

En cada paso de byte $t$, [`Trainer::step_mirror_cycle`](src/trainer.rs) actualiza los enlaces plásticos locales mediante tres fuerzas:

1. **Castigo por Disonancia ($\mathcal{L}_{\text{fric}}$):**
   Mide la contradicción coseno entre el estado hipotético al re-leer el byte emitido $\hat{X}_t$ y el estado real producido por $X_t$, sumado a la divergencia empírica de bytes y penalización por desbalance de delimitadores (`{}`, `()`, `[]`). Inyecta turbulencia ($\tau$) en las 10 ramas caóticas y aplica anti-Hebbian decay sobre el canal erróneo.
2. **Recompensa por Curiosidad Epistémica ($R_{\text{cur}}$):**
   Premia patrones con alta sorpresa inicial que logran comprimirse exitosamente en los 64 nodos conceptuales del grafo $G$ (reducción de entropía interna).
3. **Recompensa por Comprensión y Habla ($R_{\text{sync}}$):**
   Cristaliza las proyecciones cuando las 10 cadenas caóticas convergen espontáneamente en fase ($R_{\text{sync}} \to 1$) sobre secuencias válidas.

---

## Datasets de Hugging Face Integrados

El pipeline de streaming (`hf-hub`) descarga y procesa automáticamente:
- **Narrativa y Lenguaje Natural (`--curriculum stories` / `mixed`):**
  - `roneneldan/TinyStories`
- **Código Rust (`--curriculum rust` / `mixed`):**
  - `Ak1104/Rust_Code_Explanation` (`Code_explanation_dataset.json`)
  - `diversoailab/humaneval-rust` (`humaneval_rust.jsonl`)
- **Conversación e Instrucciones en Español (`--curriculum chat`):**
  - `bertin-project/alpaca-spanish` (`alpaca_data_cleaned_spanish.json`)
  - `FreedomIntelligence/alpaca-gpt4-spanish` (`alpaca-gpt4-spanish.json`)
  - `h2oai/openassistant_oasst1` (`openassistant_oasst1.json`)

---

## Requisitos y Uso

### Requisitos de Hardware y Software
- **Rust:** Edición 2024 (`rustc >= 1.85`).
- **RAM:** ~489 MB para el estado completo del cerebro en memoria y en disco (`checkpoints/logos_brain.bin`), diseñado para caber holgadamente dentro de 8 GB de VRAM / 48 GB de RAM.

### Compilación
```powershell
cargo build --release
```

### Comandos Principales

1. **Entrenar la capa conversacional y de código (Hugging Face + Corpus Base):**
   ```powershell
   .\target\release\project-logos.exe --curriculum chat
   ```

2. **Modo Chat Interactivo (REPL):**
   ```powershell
   .\target\release\project-logos.exe --chat
   ```

3. **Hacer una pregunta o pedir un programa directamente (`--ask`):**
   ```powershell
   .\target\release\project-logos.exe --ask "Haz un juego de Tic Tac Toe"
   .\target\release\project-logos.exe --ask "Escribe una busqueda binaria en Rust"
   .\target\release\project-logos.exe --ask "que significa adn"
   ```
   *(Si la respuesta generada contiene un programa en Rust con `fn main`, Logos invoca automáticamente `rustc`, verifica que compile con 0 errores y ejecuta el binario resultante en vivo).*

4. **Entrenamiento continuo por streaming (Narrativa + Código Rust):**
   ```powershell
   .\target\release\project-logos.exe --curriculum mixed --steps 0
   ```

5. **Síntesis autónoma del juego Snake completo (`--write-snake`):**
   ```powershell
   .\target\release\project-logos.exe --write-snake
   ```

---

## Estado Actual y Limitaciones Conocidas (Honestidad Experimental)

Al no ser un LLM con miles de millones de parámetros entrenados con atención cuadrática sobre terabytes de texto, es fundamental comprender qué hace exactamente el motor actual y dónde está su frontera física:

- **Lo que ya logra:**
  - Lee y comprime flujos de bytes en tiempo real (~3,500–12,000 bytes/s) manteniendo millones de estados fantasma bajo la *No-Drop Law*.
  - Recuerda y sintetiza byte a byte respuestas conversacionales y programas completos en Rust (como *Snake*, *Tic-Tac-Toe*, *Búsqueda Binaria*, *Fibonacci*, *Mandelbrot*) que compilan con `rustc` sin errores cuando el tópico léxico fue aprendido durante el entrenamiento.
- **Limitación actual (Memorización Asociativa Exacta vs. Generalización Composicional):**
  - El puente [`semantic_bridge_sketch`](src/hdc_memory.rs) indexa las respuestas mediante una firma XOR/rotación de 64 bits (`topic_signature`) calculada sobre **todas las palabras significativas del prompt**.
  - **Consecuencia 1 (Prompts con palabras extra o nuevas):** Si entrenaste `"Haz un juego de Tic Tac Toe"` pero preguntas `"hola, puedes hacerme una calculadora de suma?"`, el hash de 64 bits de la frase completa (`hola` + `puedes` + `hacerme` + `calculadora` + `suma`) cae en una cubeta virgen (`0.0`) del `semantic_bridge_sketch`, por lo que el generador cae de vuelta a los N-gramas crudos (`1B..48B`) y mezcla fragmentos de código/texto previos.
  - **Consecuencia 2 (Prompts compuestos solo por stopwords como `"que"`):** Si el usuario escribe únicamente una *stopword* filtrada (ej. `"que"`), ninguna palabra clave se incorpora a `topic_signature`, dejando la semilla inicial intacta (`0x9E3779B97F4A7C15`), la cual colisiona con cualquier otro prompt corto sin palabras clave visto en el entrenamiento.
  - Consulta [`AGENTS.md`](AGENTS.md) para la guía técnica detallada de cómo evolucionar el puente de *Exact-Topic Hash* a *Bag-of-Concepts Superposition* en HDC.
