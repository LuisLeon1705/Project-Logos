# Project-Logos

Núcleo experimental en **Rust (edición 2024)** que aprende a leer y escribir texto **byte a byte**, sin Transformers. **No es un LLM:**

- **Sin atención $O(N^2)$** y sin llamadas a modelos externos.
- **Sin tokenizadores pre-entrenados:** todo entra y sale como bytes crudos (`u8`).
- **Sin backpropagation:** aprende por plasticidad local, guiada por tres fuerzas (fricción, curiosidad, sincronía).
- **No-Drop Law:** ningún estado caótico descartado se borra; se integra en un campo inercial global ($D = 8192$).
- **Sin respuestas escritas a mano:** toda salida se genera byte a byte desde lo aprendido.

## Documentación

| Documento | Contenido |
| :--- | :--- |
| [docs/COMANDOS.md](docs/COMANDOS.md) | **Todos los comandos y opciones**, recetas (entrenar, evaluar, comparar, archivo propio) y archivos que se crean. |
| [docs/EXPLICACION.md](docs/EXPLICACION.md) | **Cómo funciona cada pieza:** protocolo, ciclo de espejo, enjambre, tablas dispersas, puente, mezcla, entrenamiento en paralelo, evaluación, resultados medidos. |
| [docs/POTENCIAL.md](docs/POTENCIAL.md) | **Potencial, usos realistas y fallas esperadas**, con el porqué de cada una. |
| [AGENTS.md](AGENTS.md) | Reglas del proyecto y contexto técnico para quien siga desarrollándolo. |

## Inicio rápido (Windows / PowerShell)

```powershell
.\logos descargar                                                        # datasets (~2.4 GB, una vez)
.\logos entrenar --desde-cero --bytes 235000000 --semilla 1 --telemetria 20000000   # ~2.5-3 h
.\logos evaluar --semilla 1                                              # bits por byte en datos no vistos
.\logos chat                                                             # conversar
```

O, con doble clic, **`entrenar_235mb.bat`**: entrena los 235 MB desde cero (unas 2 h 20 min) y deja la evaluación en `checkpoints\evaluacion_235mb.txt`.

`logos.cmd` compila en modo release la primera vez y después solo ejecuta. Ctrl+C guarda; al relanzar `entrenar` sin `--desde-cero`, continúa donde quedó.

## Estado actual (noviembre de 2026)

- **Formato `LOGOS_V6`:** tablas de contexto dispersas de 8.2 GiB con huella y admisión TinyLFU, puente exacto por palabra y mezcla aprendida según el orden y la confianza del contexto más largo encontrado.
- **Medido** (semilla 1, 30 muestras reservadas por dataset, sin duplicados): **1.906 bits/byte con 2 MB**, **1.568 con 20 MB** y **1.430–1.432 con 235 MB** (1.697 en las respuestas de chat), frente a 4.18 de deflate -9. Los 235 MB se entrenan en ~34 min con GPU (512 flujos) o ~1.5 h en la CPU, con la misma calidad.
- **Modelo de palabras** (dos tablas de 1 GiB): casi no cambia el BPB, pero las respuestas comparten el doble de palabras con la respuesta real (F1 0.018 → 0.038 a 235 MB) y salen en el idioma correcto el 85 % de las veces (antes 73 %).
- **Velocidad:** ~121 µs/byte con un lector; 25 000–35 000 B/s con 8 lectores. Usa ~9 GB de RAM al entrenar.

## Datasets

Se configuran en [`datasets.json`](datasets.json); para añadir uno basta con copiar un bloque.

| Nombre | Repositorio (Hugging Face) | Grupo | Tamaño |
| :--- | :--- | :--- | ---: |
| `alpaca-es` | `bertin-project/alpaca-spanish` | chat | 27 MB |
| `alpaca-gpt4-es` | `FreedomIntelligence/alpaca-gpt4-spanish` | chat | 52 MB |
| `oasst1` | `h2oai/openassistant_oasst1` (inglés y otros) | chat | 92 MB |
| `rust-explicado` | `Ak1104/Rust_Code_Explanation` | codigo | 0.1 MB |
| `humaneval-rust` | `diversoailab/humaneval-rust` | codigo | 0.3 MB |
| `tinystories-valid` | `roneneldan/TinyStories` (V2, validación) | cuentos | 23 MB |
| `tinystories-train` | `roneneldan/TinyStories` (V2, entrenamiento) | cuentos | 2.2 GB |

## Código

| Archivo | Rol |
| :--- | :--- |
| [`src/main.rs`](src/main.rs) | Comandos en español y tests. |
| [`src/datasets.rs`](src/datasets.rs) | Registro, descarga con `hf-hub`, lectura en streaming, deduplicación y protocolo de bytes. |
| [`src/trainer.rs`](src/trainer.rs) | Ciclo de espejo, entrenamiento (secuencial y en paralelo), evaluación y generación. |
| [`src/hdc_memory.rs`](src/hdc_memory.rs) | Memoria hiperdimensional, nodos conceptuales, puente, mezcla aprendida y checkpoint. |
| [`src/context_tables.rs`](src/context_tables.rs) | Tablas de contexto densas y dispersas, admisión TinyLFU y listas de cambios. |
| [`src/chaos_engine.rs`](src/chaos_engine.rs) | Las 10 cadenas caóticas y su colapso. |

## Requisitos

- Rust ≥ 1.85 (edición 2024).
- **~9 GB de RAM** para entrenar o conversar (las tablas ocupan 8.2 GiB).
- Disco: ~2.4 GB para los datasets, más **~18 GB** para el cerebro (8.7 GB, más otro tanto temporal al guardar).
- **GPU opcional (NVIDIA con CUDA 12–13):** `entrenar_235mb_gpu.bat`, o `cargo build --release --features gpu` y `logos entrenar --gpu`. Entrena con 512 flujos sincronizados a ~123 000 B/s (3 veces la CPU) y genera mejor: a 20 MB, 50–56 % de respuestas que terminan solas frente a 36 %. El chat y `evaluar` siguen en la CPU.
