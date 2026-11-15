pub mod chaos_engine;
pub mod context_tables;
pub mod datasets;
#[cfg(feature = "gpu")]
pub mod gpu;
#[cfg(feature = "gpu")]
pub mod hybrid;
pub mod hdc_memory;
pub mod trainer;
pub mod word_space;

use anyhow::{Context, Result, bail};
use candle_core::Device;
use chaos_engine::ChaosEngine;
use datasets::{DatasetSpec, Formato, SampleSource};
use hdc_memory::HdcMemory;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use trainer::{LogosTrainer, TrainLimits, TrainerConfig, WeightedSource};

const AYUDA: &str = r#"Project-Logos — núcleo experimental de adquisición de lenguaje por bytes (no es un LLM)

USO
  logos <comando> [opciones]

PASOS TÍPICOS
  1. logos descargar          baja los datasets de Hugging Face listados en datasets.json
  2. logos entrenar           entrena (Ctrl+C guarda y sale; al volver a ejecutarlo continúa)
  3. logos evaluar            mide el acierto en muestras que nunca vio al entrenar
  4. logos chat               conversa con lo que aprendió

COMANDOS
  descargar                 Descarga los datasets activos de datasets.json
  entrenar                  Entrena con los datasets descargados
  evaluar                   Mide bits por byte y acierto en muestras reservadas (1 de cada 50),
                            con ablación por componente y gzip como referencia
  medir                     Mide la velocidad (µs por byte de cada fase) con un cerebro nuevo
  chat                      Conversación interactiva
  preguntar "texto"         Hace una sola pregunta
  continuar "texto"         Continúa un texto libre (cuento, código) sin formato pregunta/respuesta
  estado                    Muestra el cerebro guardado, los datasets y el progreso
  ayuda                     Muestra esta ayuda

OPCIONES
  --grupo <nombre>          Solo los datasets de ese grupo: chat, codigo o cuentos
  --solo <nombre>           Solo el dataset con ese nombre (ej. alpaca-es)
  --archivo <ruta>          Usa un archivo local en vez de datasets.json (entrenar / evaluar)
  --formato <formato>       Formato del archivo local (por defecto según extensión:
                            .json instrucciones_json, .jsonl jsonl_texto, otro texto)
  --minutos <N>             Entrena durante N minutos y para
  --bytes <N>               Entrena N bytes y para
  --desde-cero              Empieza un cerebro nuevo (ignora el guardado y el progreso)
  --guardar-cada <min>      Minutos entre guardados automáticos (por defecto 10)
  --telemetria <bytes>      Bytes entre informes de entrenamiento (por defecto 20000)
  --muestras <N>            Muestras por dataset al evaluar (por defecto 30)
  --semilla <N>             Semilla fija del enjambre caótico (resultados reproducibles)
  --hilos <N>               Lectores en paralelo al entrenar (por defecto: núcleos físicos;
                            1 = entrenamiento secuencial clásico)
  --ronda-bytes <N>         Bytes que lee cada lector antes de fusionar lo aprendido (por defecto
                            2048); las muestras siguen en la ronda siguiente
  --ronda <KB>              Rondas de muestras enteras de unos KB por lector (modo anterior: 16)
  --mezcla <modo>           Cómo se combinan los componentes en un cerebro nuevo:
                            confianza (por defecto: un vector de pesos según el contexto más
                            largo encontrado, cuántas veces se vio y si es respuesta), orden
                            (sin lo de cuántas veces), unica (un solo vector),
                            concepto (un vector por nodo conceptual) o fija (pesos originales)
  --mezcla-lr <x>           Tasa de aprendizaje de la mezcla (por defecto 0.005)
  --largo <N>               Bytes máximos por respuesta (chat/preguntar: 800, continuar: 400).
                            La respuesta termina antes si el modelo emite su fin de turno.
  --temperatura <x>         Al generar: 0 = siempre el byte más probable (por defecto); mayor
                            que 0 = elige al azar (determinista) según la probabilidad
  --gpu                     Entrena en la GPU con muchos flujos sincronizados (binario con la
                            feature gpu); --flujos N (por defecto 512), --ronda-bytes = pasos
                            entre fusiones (por defecto 64), --tf32 usa los tensor cores,
                            --solapar solapa CPU y GPU en dos mitades (más lento)
  --apagar <a,b>            Apaga componentes al predecir (experimentos), p. ej. pal2,palP
  --detalles                En chat/preguntar muestra qué palabras reconoció
  --cerebro <ruta>          Archivo del cerebro (por defecto checkpoints/logos_brain.bin)
  --datasets <ruta>         Registro de datasets (por defecto datasets.json)

EJEMPLOS
  logos descargar --grupo chat
  logos entrenar --minutos 60
  logos entrenar --solo alpaca-es --bytes 2000000
  logos preguntar "¿Qué es la fotosíntesis?" --detalles
  logos continuar "Once upon a time" --largo 300
"#;

#[derive(Default)]
struct Cli {
    command: String,
    text: Option<String>,
    grupo: Option<String>,
    solo: Option<String>,
    archivo: Option<PathBuf>,
    formato: Option<Formato>,
    minutos: Option<f64>,
    bytes: Option<u64>,
    desde_cero: bool,
    guardar_cada: Option<f64>,
    telemetria: Option<usize>,
    muestras: Option<usize>,
    semilla: Option<u64>,
    hilos: Option<usize>,
    ronda_kb: Option<usize>,
    ronda_bytes: Option<usize>,
    mezcla: Option<hdc_memory::MixerMode>,
    mezcla_lr: Option<f32>,
    temperatura: Option<f32>,
    apagar: Vec<String>,
    flujos: Vec<usize>,
    tf32: bool,
    gpu: bool,
    solapar: bool,
    largo: Option<usize>,
    detalles: bool,
    cerebro: Option<PathBuf>,
    datasets: Option<PathBuf>,
}

fn parse_cli() -> Result<Cli> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut cli = Cli::default();
    let mut i = 0;
    let value = |i: &mut usize, flag: &str| -> Result<String> {
        *i += 1;
        args.get(*i)
            .cloned()
            .with_context(|| format!("Falta el valor de {}", flag))
    };
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "--grupo" => cli.grupo = Some(value(&mut i, a)?),
            "--solo" => cli.solo = Some(value(&mut i, a)?),
            "--archivo" => cli.archivo = Some(PathBuf::from(value(&mut i, a)?)),
            "--formato" => {
                let v = value(&mut i, a)?;
                cli.formato =
                    Some(Formato::parse(&v).with_context(|| format!("Formato desconocido: {}", v))?);
            }
            "--minutos" => cli.minutos = Some(value(&mut i, a)?.parse().context("--minutos")?),
            "--bytes" => cli.bytes = Some(value(&mut i, a)?.parse().context("--bytes")?),
            "--desde-cero" => cli.desde_cero = true,
            "--guardar-cada" => {
                cli.guardar_cada = Some(value(&mut i, a)?.parse().context("--guardar-cada")?)
            }
            "--telemetria" => {
                cli.telemetria = Some(value(&mut i, a)?.parse().context("--telemetria")?)
            }
            "--muestras" => cli.muestras = Some(value(&mut i, a)?.parse().context("--muestras")?),
            "--semilla" => cli.semilla = Some(value(&mut i, a)?.parse().context("--semilla")?),
            "--hilos" => cli.hilos = Some(value(&mut i, a)?.parse().context("--hilos")?),
            "--ronda" => cli.ronda_kb = Some(value(&mut i, a)?.parse().context("--ronda")?),
            "--ronda-bytes" => cli.ronda_bytes = Some(value(&mut i, a)?.parse().context("--ronda-bytes")?),
            "--mezcla" => {
                let v = value(&mut i, a)?;
                cli.mezcla = Some(
                    hdc_memory::MixerMode::parse(&v)
                        .with_context(|| format!("Modo de mezcla desconocido: {}", v))?,
                );
            }
            "--flujos" => {
                cli.flujos = value(&mut i, a)?
                    .split(',')
                    .map(|x| x.trim().parse::<usize>())
                    .collect::<std::result::Result<_, _>>()
                    .context("--flujos")?
            }
            "--tf32" => cli.tf32 = true,
            "--gpu" => cli.gpu = true,
            "--solapar" => cli.solapar = true,
            "--apagar" => cli.apagar = value(&mut i, a)?.split(',').map(|x| x.trim().to_string()).collect(),
            "--temperatura" => cli.temperatura = Some(value(&mut i, a)?.parse().context("--temperatura")?),
            "--mezcla-lr" => cli.mezcla_lr = Some(value(&mut i, a)?.parse().context("--mezcla-lr")?),
            "--largo" => cli.largo = Some(value(&mut i, a)?.parse().context("--largo")?),
            "--detalles" => cli.detalles = true,
            "--cerebro" => cli.cerebro = Some(PathBuf::from(value(&mut i, a)?)),
            "--datasets" => cli.datasets = Some(PathBuf::from(value(&mut i, a)?)),
            "-h" | "--help" | "--ayuda" => cli.command = "ayuda".to_string(),
            _ if a.starts_with("--") => bail!("Opción desconocida: {} (usa `logos ayuda`)", a),
            _ if cli.command.is_empty() => cli.command = a.to_lowercase(),
            _ if cli.text.is_none() => cli.text = Some(a.to_string()),
            _ => {
                // Unquoted multi-word text: join it
                let t = cli.text.take().unwrap_or_default();
                cli.text = Some(format!("{} {}", t, a));
            }
        }
        i += 1;
    }
    if cli.command.is_empty() {
        cli.command = "ayuda".to_string();
    }
    Ok(cli)
}

fn select_compute_device() -> Device {
    #[cfg(feature = "cuda")]
    {
        if let Ok(dev) = Device::new_cuda(0) {
            println!("[Hardware] GPU CUDA 0");
            return dev;
        }
    }
    Device::Cpu
}

fn trainer_config(cli: &Cli) -> TrainerConfig {
    let mut cfg = TrainerConfig::default();
    if let Some(p) = &cli.cerebro {
        cfg.checkpoint_path = p.clone();
        cfg.progress_state_path = p.with_extension("progreso.json");
        cfg.progress_log_path = p.with_extension("log");
    }
    if let Some(m) = cli.guardar_cada {
        cfg.checkpoint_every = Duration::from_secs_f64((m * 60.0).max(30.0));
    }
    if let Some(t) = cli.telemetria {
        cfg.telemetry_interval = t.max(100);
    }
    cfg
}

fn registry(cli: &Cli) -> Result<Vec<DatasetSpec>> {
    let path = cli
        .datasets
        .clone()
        .unwrap_or_else(|| PathBuf::from("datasets.json"));
    let all = datasets::load_registry(&path)?;
    let mut chosen = datasets::select(&all, cli.grupo.as_deref());
    if let Some(name) = &cli.solo {
        chosen.retain(|s| s.nombre.eq_ignore_ascii_case(name));
        if chosen.is_empty() {
            bail!("No hay ningún dataset activo llamado '{}' en {:?}", name, path);
        }
    }
    Ok(chosen)
}

/// Opens the training/evaluation sources: a local file, or every downloaded dataset.
fn open_sources(cli: &Cli) -> Result<Vec<WeightedSource>> {
    if let Some(path) = &cli.archivo {
        let formato = cli.formato.unwrap_or_else(|| Formato::from_extension(path));
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "archivo-local".to_string());
        println!("[Datos] Archivo local {} (formato {:?})", path.display(), formato);
        let source = SampleSource::open(&name, path, formato)?;
        return Ok(vec![WeightedSource { source, weight: 1 }]);
    }

    let specs = registry(cli)?;
    let mut sources = Vec::new();
    let mut missing = Vec::new();
    for spec in &specs {
        let Some(path) = datasets::cached_path(spec) else {
            missing.push(spec.nombre.clone());
            continue;
        };
        print!("[Datos] Preparando {} ... ", spec.nombre);
        let mut source = SampleSource::open(&spec.nombre, &path, spec.formato)
            .with_context(|| format!("al abrir el dataset {}", spec.nombre))?;
        source.max_epochs = spec.max_vueltas;
        match source.known_len() {
            Some(n) => println!("{} muestras", n),
            None => println!("lectura en streaming"),
        }
        sources.push(WeightedSource {
            source,
            weight: spec.peso,
        });
    }
    if !missing.is_empty() {
        println!(
            "[Datos] Sin descargar (se omiten): {}. Ejecuta `logos descargar`.",
            missing.join(", ")
        );
    }
    if sources.is_empty() {
        bail!("No hay datos para entrenar. Ejecuta primero `logos descargar` (o usa --archivo <ruta>).");
    }
    Ok(sources)
}

fn new_trainer(cli: &Cli) -> Result<LogosTrainer> {
    let mut memory = HdcMemory::new(select_compute_device())?;
    memory.mixer_mode = cli.mezcla.unwrap_or(hdc_memory::MixerMode::Confianza);
    if let Some(lr) = cli.mezcla_lr {
        memory.mixer_lr = lr;
    }
    let chaos = match cli.semilla {
        Some(seed) => ChaosEngine::with_seed(seed as u128),
        None => ChaosEngine::new(),
    };
    let mut trainer = LogosTrainer::new(trainer_config(cli), memory, chaos);
    trainer.sample_temperature = cli.temperatura.unwrap_or(0.0);
    for name in &cli.apagar {
        let i = hdc_memory::COMPONENT_NAMES
            .iter()
            .position(|c| c == name)
            .with_context(|| format!("--apagar: componente desconocida '{}' (hay: {})", name, hdc_memory::COMPONENT_NAMES.join(", ")))?;
        trainer.memory.disabled_components[i] = true;
    }
    Ok(trainer)
}

/// Builds a trainer with the saved brain; fails with a clear message if there is none.
fn trained_trainer(cli: &Cli) -> Result<LogosTrainer> {
    let mut t = new_trainer(cli)?;
    if !t.load_checkpoint_if_present()? {
        bail!(
            "No hay cerebro entrenado en '{}'. Ejecuta `logos descargar` y luego `logos entrenar`.",
            t.config.checkpoint_path.display()
        );
    }
    println!(
        "[Cerebro] '{}' cargado ({} bytes aprendidos, {} preguntas/respuestas vistas)",
        t.config.checkpoint_path.display(),
        t.memory.total_steps_trained,
        t.memory.conversational_samples_seen
    );
    Ok(t)
}

fn cmd_entrenar(cli: &Cli) -> Result<()> {
    let mut sources = open_sources(cli)?;
    let mut t = new_trainer(cli)?;

    if cli.desde_cero {
        println!("[Cerebro] Empezando desde cero (el guardado anterior se sobrescribirá).");
    } else if t.load_checkpoint_if_present()? {
        println!(
            "[Cerebro] Continuando '{}' ({} bytes aprendidos)",
            t.config.checkpoint_path.display(),
            t.memory.total_steps_trained
        );
        let progress = t.load_progress_state();
        for ws in sources.iter_mut() {
            if let Some(&n) = progress.get(&ws.source.name) {
                ws.source.skip(n)?;
            }
        }
    } else {
        println!("[Cerebro] No hay cerebro guardado: se crea uno nuevo.");
    }

    let stop = Arc::new(AtomicBool::new(false));
    let flag = stop.clone();
    ctrlc::set_handler(move || {
        if flag.swap(true, Ordering::SeqCst) {
            eprintln!("\n[Ctrl+C] Segunda pulsación: saliendo sin guardar.");
            std::process::exit(130);
        }
    })
    .context("No se pudo instalar el manejador de Ctrl+C")?;

    let limits = TrainLimits {
        max_bytes: cli.bytes,
        max_duration: cli.minutos.map(|m| Duration::from_secs_f64(m * 60.0)),
    };
    if cli.gpu {
        return train_on_gpu(&mut t, &mut sources, limits, stop, cli);
    }
    let workers = cli.hilos.unwrap_or_else(default_workers).max(1);
    if workers == 1 {
        return t.train(&mut sources, limits, stop);
    }
    let seed = cli.semilla.unwrap_or_else(|| {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(1)
    });
    let round = cli.ronda_kb.unwrap_or(16).max(1) * 1024;
    // Por defecto, rondas exactas de 2 KB por lector (medido a 20 MB con 8 lectores y dos
    // semillas: idioma correcto 80-81 % frente a 73-77 % con rondas de 16 KB de muestras
    // enteras, F1 0.041-0.045 frente a 0.036-0.041, ~4 % más lento). `--ronda <KB>` vuelve al
    // modo de muestras enteras.
    let exact = match (cli.ronda_bytes, cli.ronda_kb) {
        (Some(n), _) => Some(n.max(1)),
        (None, Some(_)) => None,
        (None, None) => Some(DEFAULT_ROUND_BYTES),
    };
    t.train_parallel(&mut sources, limits, stop, workers, round, seed, exact)
}

#[cfg(feature = "gpu")]
fn train_on_gpu(t: &mut LogosTrainer, sources: &mut [WeightedSource], limits: TrainLimits, stop: Arc<AtomicBool>, cli: &Cli) -> Result<()> {
    // 512 flujos: misma calidad que 256 a 20 MB (1.569 / 1.772, cierre 56 %) y 123 000 B/s
    // frente a ~102 000.
    let streams = cli.flujos.first().copied().unwrap_or(512);
    let merge_every = cli.ronda_bytes.unwrap_or(64);
    let seed = cli.semilla.unwrap_or(1);
    // Solapar CPU y GPU en dos mitades salió más lento (256 flujos: 80 000 frente a 106 000 B/s;
    // 512: 106 000 frente a 123 000): la CPU solo es ~13 % del paso y partirlo duplica el trabajo
    // fijo de cada llamada a la GPU (nodos, proyección). Queda como opción.
    t.train_hybrid(sources, limits, stop, streams, merge_every, seed, cli.tf32, cli.solapar)
}

#[cfg(not(feature = "gpu"))]
fn train_on_gpu(_t: &mut LogosTrainer, _s: &mut [WeightedSource], _l: TrainLimits, _stop: Arc<AtomicBool>, _cli: &Cli) -> Result<()> {
    bail!("Este binario no tiene GPU. Compila con: cargo build --release --features gpu")
}

/// Bytes per reader and round in parallel training when neither `--ronda` nor `--ronda-bytes`
/// is given.
const DEFAULT_ROUND_BYTES: usize = 2048;

/// Physical cores (logical processors / 2), at least 1.
fn default_workers() -> usize {
    std::thread::available_parallelism()
        .map(|n| (n.get() / 2).max(1))
        .unwrap_or(1)
}

/// Speed benchmark: a fresh brain (fixed seed) reads real samples from the datasets.
fn cmd_medir(cli: &Cli) -> Result<()> {
    let mut sources = open_sources(cli)?;
    let warmup = 2_000usize;
    let measured = cli.bytes.unwrap_or(5_000) as usize;
    let mut data: Vec<u8> = Vec::with_capacity(warmup + measured);
    'fill: loop {
        for ws in sources.iter_mut() {
            if let Some(sample) = ws.source.next_training_sample()? {
                data.extend(sample.bytes());
            }
            if data.len() >= warmup + measured {
                break 'fill;
            }
        }
    }
    data.truncate(warmup + measured);
    let mut seeded = Cli {
        semilla: Some(cli.semilla.unwrap_or(1)),
        ..Default::default()
    };
    seeded.cerebro = cli.cerebro.clone();
    let mut t = new_trainer(&seeded)?;
    t.benchmark(&data, warmup);
    Ok(())
}

#[cfg(not(feature = "gpu"))]
fn cmd_medir_gpu(_cli: &Cli) -> Result<()> {
    bail!("Este binario no tiene GPU. Compila con: cargo build --release --features gpu")
}

/// Mide el paso denso en la GPU con B flujos y el coste por byte de la parte que queda en la CPU,
/// y estima la velocidad del entrenamiento híbrido.
#[cfg(feature = "gpu")]
fn cmd_medir_gpu(cli: &Cli) -> Result<()> {
    use std::time::Instant;
    let mut sources = open_sources(cli)?;
    let mut data: Vec<u8> = Vec::new();
    'fill: loop {
        for ws in sources.iter_mut() {
            if let Some(sample) = ws.source.next_training_sample()? {
                data.extend(sample.bytes());
            }
            if data.len() >= 12_000 {
                break 'fill;
            }
        }
    }
    let threads = cli.hilos.unwrap_or_else(default_workers).max(1);

    // 1. CPU: lo que se queda en la CPU (tablas, mezcla, plasticidad de las tablas) con el
    //    cerebro guardado si existe, para que las tablas tengan su tamaño y su contenido reales.
    println!("==========================================================================================");
    println!("  PARTE CPU (tablas de contexto, mezcla y su plasticidad), un flujo");
    let cfg = trainer_config(cli);
    let mut cpu_t = new_trainer(cli)?;
    if cfg.checkpoint_path.exists() {
        println!("  cargando {} ...", cfg.checkpoint_path.display());
        cpu_t.load_checkpoint_if_present()?;
    }
    let cpu_us = cpu_t.benchmark_cpu_side(&data[..6000], 2000);
    drop(cpu_t);

    // 2. GPU: paso denso de B flujos.
    let memory = HdcMemory::with_table_divisor(select_compute_device(), 64)?;
    let list = if cli.flujos.is_empty() { vec![1, 8, 64, 256, 512, 1024, 2048, 4096] } else { cli.flujos.clone() };
    println!("==========================================================================================");
    println!("  PARTE GPU (densa: 8192 dimensiones, 10 cadenas, 64 nodos, proyección) — GEMM en {}",
        if cli.tf32 { "TF32 (tensor cores)" } else { "FP32" });
    println!("  {:>6} {:>12} {:>14} {:>16} | {:>22} {:>12}", "B", "µs/paso GPU", "µs/byte-flujo", "B/s solo GPU", "µs/paso con transfer.", "B/s híbrido*");
    for &b in &list {
        let chaos: Vec<ChaosEngine> = (0..b).map(|k| ChaosEngine::with_seed(1 + k as u128)).collect();
        let mut g = gpu::GpuDense::new(&memory, &chaos, cli.tf32)?;
        drop(chaos);
        let depth = vec![0i32; b * 3];
        let target_at = |t: usize| -> Vec<u8> { (0..b).map(|s| data[(t * 7 + s * 131) % data.len()]).collect() };
        for t in 0..5 {
            g.launch_projection()?;
            g.use_hdc_as_potentials()?;
            g.upload_step_inputs(&target_at(t), &depth)?;
            g.launch_step()?;
        }
        g.synchronize()?;
        let steps = if b <= 64 { 300 } else if b <= 1024 { 60 } else { 20 };
        let targets: Vec<Vec<u8>> = (0..steps).map(|t| target_at(t + 5)).collect();
        let t0 = Instant::now();
        for tg in &targets {
            g.launch_projection()?;
            g.use_hdc_as_potentials()?;
            g.upload_step_inputs(tg, &depth)?;
            g.launch_step()?;
        }
        g.synchronize()?;
        let gpu_us = t0.elapsed().as_secs_f64() * 1e6 / steps as f64;
        // Con las transferencias de un paso real: bajar la lectura HDC, subir las potencias,
        // bajar los bytes emitidos y los escalares (fricción, ganancia) para la CPU.
        let t1 = Instant::now();
        for tg in &targets {
            let hdc = g.hdc_readout()?;
            g.step(&hdc, tg, &depth)?;
            let e = g.emitted()?;
            let sc = g.scalars()?;
            std::hint::black_box((e, sc));
        }
        let full_us = t1.elapsed().as_secs_f64() * 1e6 / steps as f64;
        // Híbrido sin solapar: la CPU reparte los B flujos entre sus hilos en cada paso.
        let hybrid_us = full_us + cpu_us * b as f64 / threads as f64;
        println!(
            "  {:>6} {:>12.1} {:>14.2} {:>16.0} | {:>22.1} {:>12.0}",
            b,
            gpu_us,
            gpu_us / b as f64,
            b as f64 * 1e6 / gpu_us,
            full_us,
            b as f64 * 1e6 / hybrid_us
        );
    }
    println!("  * híbrido = B / (paso GPU con transferencias + {:.1} µs de CPU por flujo / {} hilos), sin solapar CPU y GPU.", cpu_us, threads);
    println!("    Solapándolas (mitad de los flujos en cada una) el techo es el mayor de los dos tiempos.");
    Ok(())
}

fn cmd_estado(cli: &Cli) -> Result<()> {
    let cfg = trainer_config(cli);
    println!("CEREBRO");
    if cfg.checkpoint_path.exists() {
        match HdcMemory::read_checkpoint_header(&cfg.checkpoint_path) {
            Ok((steps, ghosts)) => println!(
                "  {} — {} bytes aprendidos, {} estados fantasma",
                cfg.checkpoint_path.display(),
                steps,
                ghosts
            ),
            Err(e) => println!("  {} — no se puede leer: {}", cfg.checkpoint_path.display(), e),
        }
    } else {
        println!("  (todavía no hay cerebro: ejecuta `logos entrenar`)");
    }

    let tmp = LogosTrainer::progress_from_path(&cfg.progress_state_path);
    println!("\nDATASETS (caché: {})", datasets::cache_dir().display());
    for spec in registry(cli)? {
        let state = if datasets::cached_path(&spec).is_some() {
            "descargado"
        } else {
            "SIN DESCARGAR"
        };
        let consumed = tmp.get(&spec.nombre).copied().unwrap_or(0);
        println!(
            "  {:<20} [{:<7}] {:<13} {:>7} muestras leídas  ({}/{})",
            spec.nombre, spec.grupo, state, consumed, spec.repo, spec.archivo
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    // Hypervectors are 32 KB stack values; the default 1 MB main-thread stack on Windows is not
    // enough in debug builds, so all work runs on a thread with a large stack.
    std::thread::Builder::new()
        .name("logos".to_string())
        .stack_size(256 * 1024 * 1024)
        .spawn(run)
        .context("No se pudo crear el hilo principal")?
        .join()
        .map_err(|_| anyhow::anyhow!("El hilo principal terminó con pánico"))?
}

fn run() -> Result<()> {
    let cli = parse_cli()?;
    match cli.command.as_str() {
        "ayuda" | "help" => {
            print!("{}", AYUDA);
            Ok(())
        }
        "descargar" => {
            let failures = datasets::download(&registry(&cli)?)?;
            if failures > 0 {
                bail!("{} dataset(s) no se pudieron descargar (ver arriba)", failures);
            }
            println!("\nListo. Siguiente paso: `logos entrenar`.");
            Ok(())
        }
        "entrenar" => cmd_entrenar(&cli),
        "evaluar" => {
            let mut sources = open_sources(&cli)?;
            let mut t = trained_trainer(&cli)?;
            // Never saved afterwards: evaluation must not change the brain on disk.
            t.evaluate(&mut sources, cli.muestras.unwrap_or(30))
        }
        "chat" => trained_trainer(&cli)?.run_chat(cli.largo.unwrap_or(800), cli.detalles),
        "preguntar" => {
            let q = cli.text.clone().context("Uso: logos preguntar \"tu pregunta\"")?;
            let mut t = trained_trainer(&cli)?;
            let r = t.answer(&q, cli.largo.unwrap_or(800), cli.detalles)?;
            println!("\nlogos> {}\n", r);
            trainer::compile_rust_block_if_present(&r);
            Ok(())
        }
        "continuar" => {
            let text = cli.text.clone().context("Uso: logos continuar \"texto inicial\"")?;
            let mut t = trained_trainer(&cli)?;
            let out = t.continue_text(&text, cli.largo.unwrap_or(400));
            println!("\n{}{}\n", text, out);
            Ok(())
        }
        "estado" => cmd_estado(&cli),
        "medir" => cmd_medir(&cli),
        "medir-gpu" => cmd_medir_gpu(&cli),
        other => bail!("Comando desconocido: '{}'. Usa `logos ayuda`.", other),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chaos_engine::NUM_CHAINS;
    use crate::hdc_memory::{BYTE_VOCAB, HDC_DIM};

    #[test]
    fn test_no_drop_law_and_hdc_dimensions() -> Result<()> {
        let mut memory = HdcMemory::with_table_divisor(Device::Cpu, 1024)?;
        assert_eq!(memory.global_inertial_field.data.len(), HDC_DIM);
        assert_eq!(memory.absorbed_ghost_states, 0);

        let mut chaos = ChaosEngine::new();
        assert_eq!(chaos.chains.len(), NUM_CHAINS);

        let _res = chaos.step_and_collapse(b'A', &mut memory);
        assert_eq!(memory.absorbed_ghost_states, (NUM_CHAINS - 1) as u64);
        assert!(memory.global_inertial_field.norm() > 0.0);
        Ok(())
    }

    #[test]
    fn test_checkpoint_save_and_load() -> Result<()> {
        let mut mem1 = HdcMemory::with_table_divisor(Device::Cpu, 1024)?;
        for &b in b"P: hola gato R: miau\x03" {
            mem1.read_byte(b);
        }
        std::sync::Arc::get_mut(&mut mem1.tables)
            .expect("unshared tables")
            .update(crate::context_tables::T_O12, 12345, b'x', 1.0);
        std::sync::Arc::get_mut(&mut mem1.tables)
            .expect("unshared tables")
            .update(crate::context_tables::T_W2, 777, b'z', 1.0);
        mem1.mix_sets[5][12] = 0.625;
        let ckpt_path = std::env::temp_dir().join("logos_test_brain_unit.bin");
        mem1.save_checkpoint(&ckpt_path)?;

        let mut mem2 = HdcMemory::with_table_divisor(Device::Cpu, 1024)?;
        mem2.load_checkpoint(&ckpt_path)?;
        let _ = std::fs::remove_file(&ckpt_path);

        assert_eq!(mem1.total_steps_trained, mem2.total_steps_trained);
        assert_eq!(mem1.absorbed_ghost_states, mem2.absorbed_ghost_states);
        assert_eq!(mem1.history, mem2.history);
        assert_eq!(mem1.word_df, mem2.word_df);
        assert_eq!(mem1.conversational_samples_seen, mem2.conversational_samples_seen);
        let mut lp = [0.0f32; BYTE_VOCAB];
        assert!(mem2.tables.o12.log_probs(12345, &mut lp) > 0);
        assert!(lp[b'x' as usize] > lp[b'y' as usize]);
        assert!(mem2.tables.w2.log_probs(777, &mut lp) > 0);
        assert_eq!(mem2.mix_sets[5][12], 0.625);
        let gato = HdcMemory::word_hash(b"gato");
        assert!(mem1.tables.words.centered(gato).is_some(), "gato learned a context vector");
        assert_eq!(mem1.tables.words.centered(gato), mem2.tables.words.centered(gato));
        Ok(())
    }

    /// The word-table keys depend on the words, not on case, spacing or punctuation between
    /// them; the partial word being written and the topic word change them.
    #[test]
    fn test_word_keys_ignore_spacing_and_case() {
        fn conv(text: &[u8]) -> [u8; hdc_memory::CONV_HISTORY_LEN] {
            let mut c = [b' '; hdc_memory::CONV_HISTORY_LEN];
            let n = text.len();
            c[hdc_memory::CONV_HISTORY_LEN - n..].copy_from_slice(text);
            c
        }
        let a = HdcMemory::word_keys(&conv(b"x el gato ne"), 7, 3);
        let b = HdcMemory::word_keys(&conv(b"x El,  GATO ne"), 7, 3);
        assert_eq!(a, b);
        let c = HdcMemory::word_keys(&conv(b"x el gato no"), 7, 3);
        assert_ne!(a.0, c.0);
        let d = HdcMemory::word_keys(&conv(b"x el gato ne"), 8, 4);
        assert_eq!(a.0, d.0);
        assert_ne!(a.1, d.1);
        assert_ne!(a.2, d.2);
        // After a separator, the separator is part of the key.
        let e = HdcMemory::word_keys(&conv(b"x el gato "), 7, 3);
        let f = HdcMemory::word_keys(&conv(b"x el gato,"), 7, 3);
        assert_ne!(e.0, f.0);
    }

    /// The bridge is keyed per word: a question phrased differently from every training prompt
    /// still activates the answer associated with its content word. This checks the mechanism
    /// on a toy example only; it says nothing about language ability on real data.
    #[test]
    fn test_bridge_generalizes_across_phrasings() -> Result<()> {
        let mut t = LogosTrainer::new(
            TrainerConfig::default(),
            HdcMemory::with_table_divisor(Device::Cpu, 1024)?,
            ChaosEngine::new(),
        );
        for _ in 0..12 {
            for sample in [
                "P: sonido del gato R: miau\u{3}",
                "P: sonido del perro R: guau\u{3}",
            ] {
                for b in sample.bytes() {
                    t.step_mirror_cycle(b);
                }
            }
        }

        let first_byte_potentials = |t: &mut LogosTrainer, q: &str| {
            t.memory.learning_enabled = false;
            t.memory.reset_stream_state();
            for b in std::iter::once(0x03u8).chain(format!("P: {} R: ", q).bytes()) {
                t.memory.read_byte(b);
            }
            assert!(t.memory.in_response_segment);
            let state = t.memory.active_context.clone();
            let history = t.memory.history;
            let p: [f32; BYTE_VOCAB] = t.memory.project_state_open_ended(&state, &state, &history);
            p
        };

        // Never-seen phrasings; "hola", "un", "que" are function words, "hace"/"dime" are unknown.
        let cat = first_byte_potentials(&mut t, "hola, que hace un gato?");
        assert!(cat[b'm' as usize] > cat[b'g' as usize], "gato should lead to 'miau'");
        let dog = first_byte_potentials(&mut t, "dime: el perro");
        assert!(dog[b'g' as usize] > dog[b'm' as usize], "perro should lead to 'guau'");
        Ok(())
    }

    /// Merging workers: additive tables add up every worker's change; the gradient-learned
    /// mixer averages them (summing made it diverge: 8.65 BPB at 2 MB with 8 readers). The
    /// context tables are not merged here: readers log their changes (see `context_tables`).
    #[test]
    fn test_merge_sums_tables_and_averages_mixer() -> Result<()> {
        // Three brains with 32 KB stack vectors: run on a large stack, like the real program.
        std::thread::Builder::new()
            .stack_size(256 * 1024 * 1024)
            .spawn(merge_check)?
            .join()
            .map_err(|_| anyhow::anyhow!("merge_check panicked"))?
    }

    fn merge_check() -> Result<()> {
        let mut base = HdcMemory::with_table_divisor(Device::Cpu, 1024)?;
        let mut w1 = base.clone();
        let mut w2 = base.clone();
        w1.word_df[7] += 1.0;
        w2.word_df[7] += 2.0;
        w1.mix_sets[0][3] += 0.4;
        w2.mix_sets[0][3] += 0.2;
        w1.total_steps_trained += 10;
        w2.total_steps_trained += 5;
        let before_df = base.word_df[7];
        let before_mix = base.mix_sets[0][3];
        base.merge_learning(&[&w1, &w2], 0);
        assert!((base.word_df[7] - (before_df + 3.0)).abs() < 1e-6);
        assert!((base.mix_sets[0][3] - (before_mix + 0.3)).abs() < 1e-6);
        assert_eq!(base.total_steps_trained, 15);
        Ok(())
    }

    /// A prompt made only of function words must not share a key with other such prompts.
    #[test]
    fn test_function_word_prompts_do_not_collide() -> Result<()> {
        let mut mem = HdcMemory::with_table_divisor(Device::Cpu, 1024)?;
        let mut keys = Vec::new();
        for q in ["que", "como"] {
            mem.reset_stream_state();
            for b in format!("\u{3}P: {} R: ", q).bytes() {
                mem.read_byte(b);
            }
            keys.push(mem.prompt_words.clone());
        }
        assert_eq!(keys[0].len(), 1);
        assert_eq!(keys[1].len(), 1);
        assert_ne!(keys[0], keys[1]);
        Ok(())
    }
}

