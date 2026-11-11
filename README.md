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
| `entrenar` | Mezcla los datasets descargados según su `peso` y entrena hasta Ctrl+C, `--minutos N` o `--bytes N`. Usa varios lectores en paralelo (`--hilos`, por defecto los núcleos físicos). Guarda cada 10 min y al salir. Recuerda cuántas muestras leyó de cada dataset y continúa ahí. |
| `evaluar` | Mide **bits por byte** (BPB, menor es mejor) en muestras **reservadas** (1 de cada 50 por dataset, nunca entrenadas), frente a deflate -9 de cada muestra. Incluye una ablación: cuánto empeora al apagar cada componente (hdc, puente, horizontes largos) y cuántos nodos conceptuales se usan. No modifica el cerebro guardado. Con `--semilla N` es reproducible. |
| `medir` | Velocidad: µs por byte de cada fase del ciclo (lectura, enjambre, proyección, plasticidad). |
| `chat` | Conversación interactiva. `/continuar <texto>` continúa un texto libre. |
| `preguntar "…"` | Una sola pregunta. |
| `continuar "…"` | Continúa un texto (cuento, código) sin formato pregunta/respuesta. |
| `estado` | Cerebro guardado, datasets descargados y progreso de cada uno. |

Opciones útiles: `--grupo chat|codigo|cuentos`, `--solo <nombre>`, `--archivo <ruta>` (entrenar con un archivo propio), `--desde-cero`, `--semilla N`, `--largo N`, `--detalles` (en chat, muestra qué palabras de la pregunta reconoció), `--mezcla unica|concepto|fija`. Lista completa: `.\logos ayuda`.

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
   │     K = 10 trayectorias Lorenz + logístico + tent independientes, sin `rand`.
   │     Colapso por interferencia de fase (orden de Kuramoto) sobre la predicción mezclada.
   │
   └─► MEMORIA (src/hdc_memory.rs)
         Espacio hiperdimensional D = 8192, 64 nodos conceptuales, campo inercial No-Drop.
         Horizontes de contexto: 1, 2, 4, 7, 12, 24 y 48 bytes (tablas hash).
         Puente conversacional por palabra (ver abajo).
         Mezcla aprendida: 11 componentes -> 256 probabilidades (ver abajo).
```

| Archivo | Rol |
| :--- | :--- |
| [`src/main.rs`](src/main.rs) | Comandos en español y tests. |
| [`src/datasets.rs`](src/datasets.rs) | Registro `datasets.json`, descarga con `hf-hub`, lectura en streaming y conversión al protocolo. |
| [`src/trainer.rs`](src/trainer.rs) | Ciclo de espejo, entrenamiento con reanudación, evaluación y generación. |
| [`src/hdc_memory.rs`](src/hdc_memory.rs) | Memoria HDC, tablas de conteo por contexto, puente por palabra, mezcla aprendida, checkpoint (`LOGOS_V5`). |
| [`src/chaos_engine.rs`](src/chaos_engine.rs) | Las 10 cadenas caóticas y su colapso. |

### Puente conversacional por palabra

Mientras lee una respuesta (`R: …`), cada **palabra con contenido** de la pregunta aprende qué byte sigue a los últimos 3 bytes de la respuesta. Al responder, cada palabra vota con un peso según su **rareza aprendida** (IDF): las palabras frecuentes pesan poco y las raras mucho. Las palabras que nunca aparecieron en el entrenamiento no votan.

Así, `"hola, ¿qué hace un gato?"` aprovecha lo aprendido para `gato` aunque esa frase exacta nunca se haya visto. Solo se filtran a mano las palabras gramaticales (artículos, preposiciones, pronombres) y las fórmulas de cortesía (`hola`, `por favor`, `puedes`…).

### Mezcla aprendida

Cada predicción combina 11 componentes: la lectura del estado hiperdimensional (`hdc`), los siete horizontes de contexto, el puente, el balance de llaves/paréntesis y la habituación. Antes se sumaban con pesos fijos escritos a mano. Ahora los pesos se aprenden en línea con una regla local de una sola capa: regresión logística sobre el byte real, sin propagar gradientes a ningún otro sitio. También existe `--mezcla concepto` (un vector de pesos por nodo conceptual), pero medido rinde peor (ver tabla).

### Resultados medidos (cerebros de 2 MB, semilla 1, 30 muestras reservadas por dataset)

| Variante | BPB total | BPB en respuestas |
| :--- | ---: | ---: |
| Pesos fijos originales | 2.791 | 2.995 |
| **Mezcla aprendida única (por defecto)** | **2.328** | **2.528** |
| Mezcla por nodo conceptual | 2.396 | 2.592 |
| deflate -9 por muestra (referencia) | 4.104 | — |

En el cerebro por defecto, quitar el puente empeora las respuestas en +0.090 BPB; quitar los horizontes de 12–48 bytes, +0.037; quitar `hdc`, +0.014.

Velocidad (Ryzen 7 5800X): un lector hace **137 µs/byte (~7 300 B/s)**, frente a 925 µs/byte (~1 080 B/s) en la versión original. La optimización no cambió el modelo: el mismo cerebro da el mismo BPB con el binario viejo y con el nuevo.

### Entrenamiento con varios lectores

`entrenar` usa por defecto un lector por núcleo físico (8 en un 5800X). Cada uno tiene su copia del cerebro y lee muestras distintas. Cada 16 KB por lector (`--ronda`), lo aprendido se fusiona: las tablas de conteo suman los cambios de todos y los pesos de la mezcla se promedian. Con semilla fija el resultado no depende de qué hilo vaya más rápido.

Cada dataset se recorre como mucho `max_vueltas` veces (en `datasets.json`, por defecto 2). Con `--bytes` o `--minutos`, esas vueltas se reparten a lo largo de toda la sesión para que la mezcla sea la misma de principio a fin.

| 2 MB, semilla 1 | B/s | BPB total | BPB respuestas |
| :--- | ---: | ---: | ---: |
| 1 lector | ~7 300 | 2.328 | 2.528 |
| **8 lectores, rondas de 16 KB (por defecto)** | **~32 800** | **2.327** | **2.524** |
| 8 lectores, rondas de 64 KB | ~37 700 | 2.351 | 2.543 |

16 lectores (hilos lógicos) va más lento que 8 (~15 000 B/s en 1 MB): comparten núcleo y caché.

### Escala (semilla 1, 30 muestras reservadas por dataset)

| Entrenado | BPB total | BPB respuestas |
| :--- | ---: | ---: |
| 235 MB, versión antigua (tablas con tope) | 3.523 | 3.775 |
| 235 MB, tablas de conteo (antes de corregir la fusión) | 2.725 | 3.395 |
| 2 MB, versión actual | 2.246 | 2.514 |
| 20 MB, versión actual | **2.162** | **2.489** |
| 235 MB, versión actual | 2.222 | 2.644 |

A 235 MB los cuentos siguen mejorando (1.61 BPB), pero el chat y el código ya no: las tablas hash se llenan (ver `AGENTS.md`, hoja de ruta).

---

## Qué esperar (honestamente)

- En el fondo es un **predictor de bytes por contexto** (n-gramas con hashing) más un estado hiperdimensional y un puente por palabra. **No razona ni entiende.** Con suficiente entrenamiento produce texto con la forma del idioma y fragmentos relacionados con las palabras de la pregunta.
- A ~25 000–35 000 bytes/s (8 lectores), 235 MB llevan de 2 a 2.5 horas y TinyStories completo (2.2 GB) ~20 horas. Entrena por sesiones: el progreso se conserva.
- Las tablas hash tienen tamaño fijo y comparten cubetas entre contextos distintos. Cuanto más se entrena, más colisiones: hoy, pasados ~20 MB, el chat ya no mejora.
- Usa `.\logos evaluar` para medir el progreso con datos no vistos en vez de fiarte de respuestas sueltas.
- Con 2 MB entrenados las respuestas todavía son una mezcla de fragmentos e idiomas sin sentido. Que el BPB baje no significa que vaya a responder bien: significa que predice mejor el siguiente byte.
- La cifra *Acierto* que muestra `entrenar` es sobre los mismos datos que está aprendiendo, así que sobreestima. La de `evaluar` es la que cuenta.
- Si una respuesta contiene un bloque ```` ```rust ```` con `fn main`, se intenta compilar con `rustc` en `generado/` y solo se ejecuta si compila.

## Requisitos

- Rust ≥ 1.85 (edición 2024).
- ~400 MB de RAM para el cerebro (más unos cientos de MB al cargar los JSON de chat) y ~2.4 GB de disco para los datasets.
- GPU opcional: `cargo build --release --features cuda` (solo se usa para la métrica de resonancia).
