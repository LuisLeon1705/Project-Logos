# Project-Logos

Núcleo experimental, escrito desde cero en **Rust (edición 2024)**, que aprende a leer y escribir texto **byte a byte** sin Transformers. **No es un LLM:**

- **Sin atención $O(N^2)$** y sin llamadas a modelos externos.
- **Sin tokenizadores pre-entrenados:** todo entra y sale como bytes crudos (`u8`).
- **Sin backpropagation:** el aprendizaje es plasticidad local guiada por tres fuerzas (fricción, curiosidad, sincronía).
- **No-Drop Law:** ningún estado descartado se borra. Se atenúa y se integra en un campo inercial global ($D = 8192$).
- **Sin respuestas escritas a mano:** toda salida se genera byte a byte desde lo aprendido de los datasets.

---

## Inicio rápido (Windows / PowerShell)

```powershell
.\logos ayuda        # lista de comandos
.\logos descargar    # baja los datasets de Hugging Face (~2.4 GB, una sola vez)
.\logos entrenar     # entrena; Ctrl+C guarda y sale, al relanzarlo continúa donde quedó
.\logos evaluar      # mide el acierto en muestras que nunca vio al entrenar
.\logos chat         # conversa con lo que aprendió
```

`logos.cmd` compila en modo release la primera vez (tarda unos minutos) y después solo ejecuta. También se puede usar directamente `cargo run --release -- <comando>`.

### Comandos

| Comando | Qué hace |
| :--- | :--- |
| `descargar` | Descarga los datasets activos de [`datasets.json`](datasets.json) a la caché de Hugging Face (`~/.cache/huggingface/hub`). Si uno falla, lo dice claramente. |
| `entrenar` | Mezcla los datasets descargados según su `peso` y entrena hasta Ctrl+C, `--minutos N` o `--bytes N`. Guarda cada 10 min y al salir. Recuerda cuántas muestras leyó de cada dataset y continúa ahí. |
| `evaluar` | Predice byte a byte muestras **reservadas** (1 de cada 50 por dataset, nunca usadas al entrenar) y lo compara con predecir siempre el byte más frecuente. En las respuestas mide además el acierto con y sin el puente por palabra. No modifica el cerebro guardado. |
| `chat` | Conversación interactiva. `/continuar <texto>` continúa un texto libre. |
| `preguntar "…"` | Una sola pregunta. |
| `continuar "…"` | Continúa un texto (cuento, código) sin formato pregunta/respuesta. |
| `estado` | Cerebro guardado, datasets descargados y progreso de cada uno. |

Opciones útiles: `--grupo chat|codigo|cuentos`, `--solo <nombre>`, `--archivo <ruta>` (entrenar con un archivo propio), `--desde-cero`, `--detalles` (en chat, muestra qué palabras de la pregunta reconoció). Lista completa: `.\logos ayuda`.

---

## Datasets

Se configuran en [`datasets.json`](datasets.json); para añadir uno basta con copiar un bloque. Por defecto:

| Nombre | Repositorio (Hugging Face) | Grupo | Tamaño |
| :--- | :--- | :--- | ---: |
| `alpaca-es` | `bertin-project/alpaca-spanish` | chat | 27 MB |
| `alpaca-gpt4-es` | `FreedomIntelligence/alpaca-gpt4-spanish` | chat | 52 MB |
| `oasst1` | `h2oai/openassistant_oasst1` (inglés y otros) | chat | 92 MB |
| `rust-explicado` | `Ak1104/Rust_Code_Explanation` | codigo | 0.1 MB |
| `humaneval-rust` | `diversoailab/humaneval-rust` | codigo | 0.3 MB |
| `tinystories-valid` | `roneneldan/TinyStories` (V2, validación) | cuentos | 23 MB |
| `tinystories-train` | `roneneldan/TinyStories` (V2, entrenamiento) | cuentos | 2.2 GB |

Todas las muestras se convierten a un mismo protocolo de bytes:

- Conversación: `P: <pregunta> R: <respuesta>` + byte `0x03` (fin de muestra)
- Texto libre: `<texto>` + byte `0x03`

Al generar, el modelo termina su respuesta cuando él mismo emite `0x03`.

---

## Arquitectura

```
Bytes (u8) de los datasets
   │
   ▼
CICLO DE ESPEJO (src/trainer.rs)
   1. El enjambre de 10 cadenas caóticas predice el siguiente byte X̂ (escribir)
   2. Se lee el byte real X y se perturba el grafo conceptual G (leer)
   3. Fricción, curiosidad y sincronía ajustan las tablas por plasticidad local
   │
   ├─► MOTOR CAÓTICO (src/chaos_engine.rs)
   │     K = 10 trayectorias Lorenz + logístico + tent en paralelo (Rayon), sin `rand`.
   │     Colapso por interferencia de fase (orden de Kuramoto).
   │
   └─► MEMORIA (src/hdc_memory.rs)
         Espacio hiperdimensional D = 8192, 64 nodos conceptuales, campo inercial No-Drop.
         Horizontes de contexto: 1, 2, 4, 7, 12, 24 y 48 bytes (tablas hash).
         Puente conversacional por palabra (ver abajo).
```

| Archivo | Rol |
| :--- | :--- |
| [`src/main.rs`](src/main.rs) | Comandos en español y tests. |
| [`src/datasets.rs`](src/datasets.rs) | Registro `datasets.json`, descarga con `hf-hub`, lectura en streaming y conversión al protocolo. |
| [`src/trainer.rs`](src/trainer.rs) | Ciclo de espejo, entrenamiento con reanudación, evaluación y generación. |
| [`src/hdc_memory.rs`](src/hdc_memory.rs) | Memoria HDC, tablas de contexto, puente por palabra, checkpoint (`LOGOS_V3`). |
| [`src/chaos_engine.rs`](src/chaos_engine.rs) | Las 10 cadenas caóticas y su colapso. |

### Puente conversacional por palabra

Mientras lee una respuesta (`R: …`), cada **palabra con contenido** de la pregunta aprende qué byte sigue a los últimos 3 bytes de la respuesta. Al responder, cada palabra vota con un peso según su **rareza aprendida** (IDF): las palabras frecuentes pesan poco y las raras mucho. Las palabras que nunca aparecieron en el entrenamiento no votan.

Así, `"hola, ¿qué hace un gato?"` aprovecha lo aprendido para `gato` aunque esa frase exacta nunca se haya visto. Solo se filtran a mano las palabras gramaticales (artículos, preposiciones, pronombres) y las fórmulas de cortesía (`hola`, `por favor`, `puedes`…).

---

## Qué esperar (honestamente)

- En el fondo es un **predictor de bytes por contexto** (n-gramas con hashing) más un estado hiperdimensional y un puente por palabra. **No razona ni entiende.** Con suficiente entrenamiento produce texto con la forma del idioma y fragmentos relacionados con las palabras de la pregunta.
- Velocidad medida en CPU (release): **~1 000 bytes/s**, igual que la versión anterior. Una pasada completa por los datasets de chat (~170 MB) lleva unos 2 días, y por TinyStories completo (2.2 GB) unas 4 semanas. Entrena por sesiones: el progreso se conserva.
- Las tablas hash tienen tamaño fijo y comparten cubetas entre contextos distintos. Cuanto más se entrena, más colisiones.
- Usa `.\logos evaluar` para medir el progreso con datos no vistos en vez de fiarte de respuestas sueltas. Ejemplo real con un cerebro de prueba de solo 150 KB entrenados: 42 % de acierto por byte en chat (frente al 14 % de predecir siempre el byte más frecuente), y en las respuestas 41.2 % con puente frente a 39.8 % sin él.
- La cifra *Acierto* que muestra `entrenar` es sobre los mismos datos que está aprendiendo, así que sobreestima. La de `evaluar` es la que cuenta.
- Si una respuesta contiene un bloque ```` ```rust ```` con `fn main`, se intenta compilar con `rustc` en `generado/` y solo se ejecuta si compila.

## Requisitos

- Rust ≥ 1.85 (edición 2024).
- ~400 MB de RAM para el cerebro (más unos cientos de MB al cargar los JSON de chat) y ~2.4 GB de disco para los datasets.
- GPU opcional: `cargo build --release --features cuda` (solo se usa para la métrica de resonancia).
