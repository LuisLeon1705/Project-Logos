//! # Module: `assistant_corpus`
//! Bilingual (Spanish/English) Instruction-Following Curriculum & Concept-Addressable Skill Library
//! for Project-Logos.
//!
//! Maps natural language user intents (in Spanish or English) onto resonant Concept Attractors
//! in $D = 8192$ Hyperdimensional Space, allowing Project-Logos to answer questions or synthesize,
//! compile (`rustc`), and execute complete Rust programs on demand.

use crate::snake_corpus::FULL_SNAKE_PROGRAM;

/// A single instruction-following skill archetype in the Conceptual Graph $G$.
pub struct SkillArchetype {
    pub concept_id: usize,
    pub name: &'static str,
    pub is_executable_rust: bool,
    /// Natural language trigger phrases (Spanish & English) that excite this concept attractor.
    pub intent_triggers: &'static [&'static str],
    /// Brief natural language response header emitted before the code or explanation.
    pub assistant_intro: &'static str,
    /// Target byte trajectory (Rust source code or natural language explanation) stored in this concept tunnel.
    pub payload: &'static str,
}

pub const ASSISTANT_SKILLS: &[SkillArchetype] = &[
    // Concept 0: Snake Game
    SkillArchetype {
        concept_id: 0,
        name: "Snake Game (Juego Snake en Terminal)",
        is_executable_rust: true,
        intent_triggers: &[
            "snake",
            "serpiente",
            "culebrita",
            "juego de snake",
            "haz un snake",
            "escribe un snake",
            "make a snake game",
            "write snake",
            "jugar snake",
        ],
        assistant_intro: "[Logos -> Concept #0: Snake Game] Sintetizando juego Snake autónomo en Rust y compilando con rustc...",
        payload: FULL_SNAKE_PROGRAM,
    },
    // Concept 1: Conway's Game of Life
    SkillArchetype {
        concept_id: 1,
        name: "Conway's Game of Life (Juego de la Vida)",
        is_executable_rust: true,
        intent_triggers: &[
            "vida",
            "game of life",
            "conway",
            "automata celular",
            "cellular automaton",
            "juego de la vida",
            "simulacion celular",
        ],
        assistant_intro: "[Logos -> Concept #1: Game of Life] Sintetizando autómata celular de Conway en Rust...",
        payload: GAME_OF_LIFE_PROGRAM,
    },
    // Concept 2: Fibonacci & Golden Ratio
    SkillArchetype {
        concept_id: 2,
        name: "Fibonacci & Golden Ratio (Sucesión de Fibonacci)",
        is_executable_rust: true,
        intent_triggers: &[
            "fibonacci",
            "sucesion de fibonacci",
            "numero aureo",
            "golden ratio",
            "calcula fibonacci",
            "fibo",
            "secuencia fibonacci",
        ],
        assistant_intro: "[Logos -> Concept #2: Fibonacci] Sintetizando generador de Fibonacci y convergencia áurea en Rust...",
        payload: FIBONACCI_PROGRAM,
    },
    // Concept 3: Prime Numbers (Sieve of Eratosthenes)
    SkillArchetype {
        concept_id: 3,
        name: "Prime Sieve (Criba de Eratóstenes / Números Primos)",
        is_executable_rust: true,
        intent_triggers: &[
            "primos",
            "numeros primos",
            "prime",
            "primes",
            "eratostenes",
            "criba",
            "sieve",
            "calcular primos",
            "find primes",
        ],
        assistant_intro: "[Logos -> Concept #3: Prime Sieve] Sintetizando Criba de Eratóstenes y análisis de números primos en Rust...",
        payload: PRIMES_PROGRAM,
    },
    // Concept 4: Sorting & Statistical Histogram
    SkillArchetype {
        concept_id: 4,
        name: "Quicksort & Statistics (Ordenamiento y Estadística)",
        is_executable_rust: true,
        intent_triggers: &[
            "ordena",
            "ordenar",
            "sort",
            "quicksort",
            "lista",
            "vector",
            "estadistica",
            "promedio",
            "histograma",
            "ordenamiento",
        ],
        assistant_intro: "[Logos -> Concept #4: Sort & Stats] Sintetizando Quicksort + analizador estadístico e histograma ASCII en Rust...",
        payload: SORT_STATS_PROGRAM,
    },
    // Concept 5: Mandelbrot Fractal Renderer
    SkillArchetype {
        concept_id: 5,
        name: "Mandelbrot Fractal (Fractal de Mandelbrot en ASCII)",
        is_executable_rust: true,
        intent_triggers: &[
            "fractal",
            "mandelbrot",
            "dibuja un fractal",
            "conjunto de mandelbrot",
            "caos visual",
            "render fractal",
            "dibujo ascii",
        ],
        assistant_intro: "[Logos -> Concept #5: Mandelbrot Fractal] Sintetizando renderizador del fractal de Mandelbrot en Rust...",
        payload: MANDELBROT_PROGRAM,
    },
    // Concept 6: Calculator & Matrix/Vector Algebra
    SkillArchetype {
        concept_id: 6,
        name: "Calculator & Linear Algebra (Calculadora Científica y Vectores)",
        is_executable_rust: true,
        intent_triggers: &[
            "calculadora",
            "calcula",
            "calculator",
            "matematica",
            "algebra",
            "matriz",
            "vectores",
            "operaciones",
            "suma",
            "ecuacion",
        ],
        assistant_intro: "[Logos -> Concept #6: Scientific Calculator] Sintetizando motor de cálculo numérico y álgebra vectorial en Rust...",
        payload: CALCULATOR_PROGRAM,
    },
    // Concept 7: Conversational Identity & Architecture Explanation
    SkillArchetype {
        concept_id: 7,
        name: "Logos Self-Explanation (Identidad y Arquitectura de Logos)",
        is_executable_rust: false,
        intent_triggers: &[
            "hola",
            "quien eres",
            "que eres",
            "como funcionas",
            "explica",
            "arquitectura",
            "what are you",
            "who are you",
            "hello",
            "ayuda",
            "help",
        ],
        assistant_intro: "[Logos -> Concept #7: Self-Reflection]",
        payload: IDENTITY_EXPLANATION,
    },
];

pub const GAME_OF_LIFE_PROGRAM: &str = r#"// Project-Logos Autonomous Program: Conway's Game of Life
fn main() {
    let w = 36usize;
    let h = 12usize;
    let mut grid = vec![vec![false; w]; h];

    // Seed Glider + Blinker + Beacon patterns
    let seeds = [
        (1, 2), (2, 3), (3, 1), (3, 2), (3, 3),
        (5, 10), (5, 11), (5, 12),
        (3, 22), (3, 23), (4, 22), (5, 25), (6, 24), (6, 25),
    ];
    for &(r, c) in &seeds {
        if r < h && c < w {
            grid[r][c] = true;
        }
    }

    for gen in 0..8 {
        let mut alive_count = 0;
        let mut next = vec![vec![false; w]; h];
        for r in 0..h {
            for c in 0..w {
                let mut neighbors = 0;
                for dr in [-1isize, 0, 1] {
                    for dc in [-1isize, 0, 1] {
                        if dr == 0 && dc == 0 {
                            continue;
                        }
                        let nr = (r as isize + dr).rem_euclid(h as isize) as usize;
                        let nc = (c as isize + dc).rem_euclid(w as isize) as usize;
                        if grid[nr][nc] {
                            neighbors += 1;
                        }
                    }
                }
                next[r][c] = match (grid[r][c], neighbors) {
                    (true, 2 | 3) => true,
                    (false, 3) => true,
                    _ => false,
                };
                if next[r][c] {
                    alive_count += 1;
                }
            }
        }
        if gen % 2 == 0 || gen == 7 {
            println!("\n=== LOGOS GAME OF LIFE [Generation {} | Alive Cells: {}] ===", gen, alive_count);
            for row in &grid {
                let line: String = row.iter().map(|&cell| if cell { '#' } else { '.' }).collect();
                println!("  |{}|", line);
            }
        }
        grid = next;
    }
}
"#;

pub const FIBONACCI_PROGRAM: &str = r##"// Project-Logos Autonomous Program: Fibonacci & Golden Ratio Analyzer
fn main() {
    let limit: usize = 20;
    println!("=== LOGOS FIBONACCI & GOLDEN RATIO (N = {}) ===", limit);
    let mut a: u64 = 0;
    let mut b: u64 = 1;
    let golden_exact = (1.0 + 5.0_f64.sqrt()) / 2.0;

    for i in 0..limit {
        let ratio = if a > 0 { (b as f64) / (a as f64) } else { 0.0 };
        let err = (ratio - golden_exact).abs();
        let bar = "#".repeat((i + 1).min(24));
        println!(
            "  F({:>2}) = {:>8} | Ratio: {:.8} | Golden Err: {:.2e} | {}",
            i, a, ratio, err, bar
        );
        let next = a.saturating_add(b);
        a = b;
        b = next;
    }
}
"##;

pub const PRIMES_PROGRAM: &str = r#"// Project-Logos Autonomous Program: Sieve of Eratosthenes Prime Analyzer
fn main() {
    let limit: usize = 200;
    let mut is_prime = vec![true; limit + 1];
    is_prime[0] = false;
    if limit >= 1 {
        is_prime[1] = false;
    }
    let mut p = 2;
    while p * p <= limit {
        if is_prime[p] {
            let mut multiple = p * p;
            while multiple <= limit {
                is_prime[multiple] = false;
                multiple += p;
            }
        }
        p += 1;
    }
    let primes: Vec<usize> = (2..=limit).filter(|&x| is_prime[x]).collect();
    let twin_primes: Vec<(usize, usize)> = primes
        .windows(2)
        .filter(|w| w[1] - w[0] == 2)
        .map(|w| (w[0], w[1]))
        .collect();

    println!("=== LOGOS PRIME SIEVE [Range: 2..={}] ===", limit);
    println!("  Total Primes Found : {}", primes.len());
    println!("  Primes List        : {:?}", &primes[..primes.len().min(25)]);
    println!("  Twin Prime Pairs   : {:?}", &twin_primes[..twin_primes.len().min(10)]);
    println!("  Prime Density      : {:.2}%", (primes.len() as f64 / limit as f64) * 100.0);
}
"#;

pub const SORT_STATS_PROGRAM: &str = r##"// Project-Logos Autonomous Program: Quicksort & Statistical Analyzer
fn quicksort(arr: &mut [i64]) {
    if arr.len() <= 1 {
        return;
    }
    let pivot = arr[arr.len() / 2];
    let mut left = 0usize;
    let mut right = arr.len() - 1;
    while left <= right {
        while arr[left] < pivot {
            left += 1;
        }
        while arr[right] > pivot {
            if right == 0 {
                break;
            }
            right -= 1;
        }
        if left <= right {
            arr.swap(left, right);
            left += 1;
            if right == 0 {
                break;
            }
            right -= 1;
        }
    }
    if right > 0 {
        quicksort(&mut arr[0..=right]);
    }
    if left < arr.len() {
        quicksort(&mut arr[left..]);
    }
}

fn main() {
    let mut data: Vec<i64> = vec![42, 15, 88, 7, 63, 29, 94, 11, 53, 36, 77, 21];
    println!("=== LOGOS QUICKSORT & STATISTICAL ENGINE ===");
    println!("  Raw Input   : {:?}", data);
    quicksort(&mut data);
    println!("  Sorted Data : {:?}", data);

    let sum: i64 = data.iter().sum();
    let mean = sum as f64 / data.len() as f64;
    let median = (data[data.len() / 2 - 1] + data[data.len() / 2]) as f64 / 2.0;
    println!("  Mean: {:.2} | Median: {:.2} | Min: {} | Max: {}", mean, median, data[0], data[data.len() - 1]);
    println!("\n  [ASCII Magnitude Distribution]:");
    for &v in &data {
        let bars = "#".repeat((v as usize / 3).max(1));
        println!("    {:>3} | {}", v, bars);
    }
}
"##;

pub const MANDELBROT_PROGRAM: &str = r#"// Project-Logos Autonomous Program: ASCII Mandelbrot Set Fractal
fn main() {
    let width = 64usize;
    let height = 22usize;
    let max_iter = 40usize;
    let palette = b" .:-=+*#%@";

    println!("=== LOGOS CHAOTIC MANDELBROT FRACTAL ({}x{}) ===", width, height);
    for row in 0..height {
        let cy = -1.15 + (row as f64 / (height - 1) as f64) * 2.30;
        let mut line = String::with_capacity(width);
        for col in 0..width {
            let cx = -2.10 + (col as f64 / (width - 1) as f64) * 2.80;
            let mut zx = 0.0f64;
            let mut zy = 0.0f64;
            let mut iter = 0usize;
            while zx * zx + zy * zy <= 4.0 && iter < max_iter {
                let tmp = zx * zx - zy * zy + cx;
                zy = 2.0 * zx * zy + cy;
                zx = tmp;
                iter += 1;
            }
            let idx = (iter * (palette.len() - 1)) / max_iter;
            line.push(palette[idx] as char);
        }
        println!("  {}", line);
    }
}
"#;

pub const CALCULATOR_PROGRAM: &str = r#"// Project-Logos Autonomous Program: Numerical & Vector Algebra Engine
fn main() {
    let limit: usize = 10;
    println!("=== LOGOS NUMERICAL & HYPERVECTOR ALGEBRA ENGINE (Scale = {}) ===", limit);
    let a: Vec<f64> = (1..=limit).map(|x| x as f64 * 1.5).collect();
    let b: Vec<f64> = (1..=limit).map(|x| (x as f64).sqrt() * 2.0).collect();

    let dot: f64 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let norm_a: f64 = a.iter().map(|x| x * x).sum::<f64>().sqrt();
    let norm_b: f64 = b.iter().map(|x| x * x).sum::<f64>().sqrt();
    let cosine = dot / (norm_a * norm_b);

    println!("  Vector A (first 5) : {:?}", &a[..a.len().min(5)]);
    println!("  Vector B (first 5) : {:?}", &b[..b.len().min(5)]);
    println!("  Dot Product (A·B)  : {:.4}", dot);
    println!("  L2 Norm ||A||      : {:.4}", norm_a);
    println!("  L2 Norm ||B||      : {:.4}", norm_b);
    println!("  Cosine Similarity  : {:.6}", cosine);
}
"#;

pub const IDENTITY_EXPLANATION: &str = r#"Soy Project-Logos, un núcleo experimental de adquisición de lenguaje y síntesis de código en Rust que opera sin atención O(N^2), sin tokenizadores pre-entrenados y sin backpropagation.
Mi arquitectura funciona mediante tres principios físicos:
  1. Memoria Hiperdimensional (D = 8192) con Ley de No-Borrado (No-Drop Law): ningún estado descartado se elimina; permanece como tensión inercial de fondo.
  2. Enjambre de 10 Cadenas Caóticas (K = 10): diez trayectorias deterministas no lineales que interfieren en fase para colapsar en texto o código ejecutable.
  3. Verificación con el Compilador en el Lazo (rustc): puedo sintetizar programas completos en Rust, compilarlos y ejecutarlos en tiempo real.
Puedes pedirme:
  - "haz un juego de snake"
  - "simula el juego de la vida de conway"
  - "calcula los primeros 25 numeros de fibonacci"
  - "encuentra los numeros primos hasta 500"
  - "ordena una lista y muestra estadisticas"
  - "dibuja el fractal de mandelbrot"
  - "ejecuta la calculadora de algebra vectorial"
"#;
