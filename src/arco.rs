//! Medición offline del "arco": ¿saber la próxima palabra meta ayuda a elegir el conector?
//!
//! Las respuestas se parten en palabras completas (letras, dígitos y bytes UTF-8; ASCII en
//! minúsculas) y signos sueltos. Las metas de cada respuesta son sus palabras de contenido más
//! raras (como el plan: hasta 6, por frecuencia de documento entre las respuestas de
//! entrenamiento). En cada posición, el foco es la siguiente meta aún no alcanzada (tras la
//! última, el fin de la respuesta) y `d` es la distancia hasta ella.
//!
//! Se compara la predicción de la palabra siguiente de:
//! - un modelo hacia delante (trigrama -> bigrama -> unigrama de palabras),
//! - el arco escalonado: (anterior, meta, d) -> (meta, d) -> (forma de la meta, d),
//! - los dos combinados (producto de probabilidades),
//! en las respuestas reservadas, con sus metas reales (oráculo).

use std::collections::HashMap;

use anyhow::Result;

use crate::trainer::WeightedSource;

const BOS: u64 = 0xB05;
const END: u64 = 0xE4D;
const MAX_KEYWORDS: usize = 6;
const MAX_DIST: usize = 3;

fn fnv(bytes: &[u8]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325_u64;
    for &b in bytes {
        h = (h ^ b as u64).wrapping_mul(0x1000_0000_01B3);
    }
    crate::context_tables::mix64(h) | 0x10_0000
}

fn mix(parts: &[u64]) -> u64 {
    let mut h = 0x9E37_79B9_7F4A_7C15_u64;
    for &p in parts {
        h = crate::context_tables::mix64(h ^ p);
    }
    h
}

/// Una palabra o un signo de la respuesta.
#[derive(Clone)]
struct Tok {
    id: u64,
    text: Vec<u8>,
    word: bool,
}

fn tokenize(text: &str) -> Vec<Tok> {
    let mut out = Vec::new();
    let mut cur: Vec<u8> = Vec::new();
    let flush = |cur: &mut Vec<u8>, out: &mut Vec<Tok>| {
        if !cur.is_empty() {
            out.push(Tok { id: fnv(cur), text: cur.clone(), word: true });
            cur.clear();
        }
    };
    for &b in text.as_bytes() {
        if b.is_ascii_alphanumeric() || b >= 0x80 {
            cur.push(b.to_ascii_lowercase());
        } else {
            flush(&mut cur, &mut out);
            if !b.is_ascii_whitespace() && b != crate::hdc_memory::END_OF_SAMPLE {
                out.push(Tok { id: fnv(&[b]), text: vec![b], word: false });
            }
        }
    }
    flush(&mut cur, &mut out);
    out
}

fn is_content(t: &Tok) -> bool {
    t.word && t.text.len() >= 4 && !crate::hdc_memory::is_function_word(&t.text)
}

/// Forma de una meta para el tercer nivel: número, fin, o sus 3 últimos bytes.
fn meta_class(meta: u64, text: &[u8]) -> u64 {
    if meta == END {
        return mix(&[0xF1]);
    }
    if text.iter().all(|b| b.is_ascii_digit()) {
        return mix(&[0x4E]);
    }
    let n = text.len();
    fnv(&text[n.saturating_sub(3)..]) ^ 0xC1A55
}

/// Posiciones de las metas de una respuesta: sus palabras de contenido más raras, en orden.
fn keyword_positions(toks: &[Tok], df: &HashMap<u64, u32>, docs: f64) -> Vec<usize> {
    let mut seen: Vec<u64> = Vec::new();
    let mut cand: Vec<(usize, f64)> = Vec::new();
    for (i, t) in toks.iter().enumerate() {
        if is_content(t) && !seen.contains(&t.id) {
            seen.push(t.id);
            let d = *df.get(&t.id).unwrap_or(&0) as f64;
            cand.push((i, ((docs + 1.0) / (d + 0.5)).ln()));
        }
    }
    cand.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    cand.truncate(MAX_KEYWORDS);
    let mut pos: Vec<usize> = cand.into_iter().map(|c| c.0).collect();
    pos.sort();
    pos
}

type Counts = HashMap<u64, HashMap<u64, u32>>;

fn add(t: &mut Counts, key: u64, next: u64) {
    *t.entry(key).or_default().entry(next).or_insert(0) += 1;
}

fn dist(t: &Counts, key: u64) -> Option<(&HashMap<u64, u32>, f64)> {
    t.get(&key).map(|m| (m, m.values().sum::<u32>() as f64))
}

/// Posiciones de una respuesta con foco a 1..=MAX_DIST: (i, prev, prev2, meta, meta_text, d, next).
fn arc_positions(toks: &[Tok], kw: &[usize]) -> Vec<(u64, u64, u64, Vec<u8>, usize, u64)> {
    let n = toks.len();
    let id = |j: isize| -> u64 { if j < 0 { BOS } else { toks[j as usize].id } };
    let mut out = Vec::new();
    for i in -1..(n as isize) {
        let next = if (i + 1) as usize >= n { END } else { toks[(i + 1) as usize].id };
        // Foco: la siguiente meta después de i (o el fin de la respuesta).
        let (meta, meta_text, a) = match kw.iter().find(|&&p| p as isize > i) {
            Some(&p) => (toks[p].id, toks[p].text.clone(), p as isize),
            None => (END, Vec::new(), n as isize),
        };
        let d = (a - i) as usize;
        if (1..=MAX_DIST).contains(&d) {
            out.push((id(i), id(i - 1), meta, meta_text, d, next));
        }
        if (i + 1) as usize >= n {
            break;
        }
    }
    out
}

#[derive(Default)]
struct Hit {
    n: u64,
    top1: u64,
    top5: u64,
}

impl Hit {
    fn add(&mut self, rank: Option<usize>) {
        self.n += 1;
        if let Some(r) = rank {
            self.top1 += (r == 0) as u64;
            self.top5 += (r < 5) as u64;
        }
    }
    fn fmt(&self) -> String {
        let p = |x: u64| 100.0 * x as f64 / self.n.max(1) as f64;
        format!("{:>7} {:>6.1}% {:>6.1}%", self.n, p(self.top1), p(self.top5))
    }
}

fn rank_of(scores: &[(u64, f64)], target: u64) -> Option<usize> {
    scores.iter().position(|s| s.0 == target)
}

fn sorted(mut v: Vec<(u64, f64)>) -> Vec<(u64, f64)> {
    v.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    v
}

pub fn run(train: &mut [WeightedSource], held: &mut [WeightedSource], budget: u64, per_source: usize) -> Result<()> {
    // 1. Respuestas de entrenamiento, con el mismo reparto por pesos que el entrenamiento.
    let mut answers: Vec<Vec<Tok>> = Vec::new();
    let mut bytes = 0u64;
    let mut alive = vec![true; train.len()];
    while bytes < budget && alive.iter().any(|&a| a) {
        for (k, ws) in train.iter_mut().enumerate() {
            if !alive[k] {
                continue;
            }
            for _ in 0..ws.weight {
                match ws.source.next_training_sample()? {
                    Some(s) => {
                        bytes += s.len() as u64;
                        if let Some(i) = s.find(" R: ") {
                            answers.push(tokenize(&s[i + 4..]));
                        }
                    }
                    None => {
                        alive[k] = false;
                        break;
                    }
                }
            }
        }
    }
    let docs = answers.len() as f64;
    let mut df: HashMap<u64, u32> = HashMap::new();
    let mut words: HashMap<u64, Vec<u8>> = HashMap::new();
    for a in &answers {
        let mut seen: Vec<u64> = Vec::new();
        for t in a {
            words.entry(t.id).or_insert_with(|| t.text.clone());
            if is_content(t) && !seen.contains(&t.id) {
                seen.push(t.id);
                *df.entry(t.id).or_insert(0) += 1;
            }
        }
    }
    words.insert(END, b"<FIN>".to_vec());
    words.insert(BOS, b"<R>".to_vec());

    // 2. Tablas: hacia delante y arco.
    let (mut tri, mut bi, mut uni): (Counts, Counts, HashMap<u64, u32>) = Default::default();
    let (mut l1, mut l2, mut l3): (Counts, Counts, Counts) = Default::default();
    let mut tokens = 0u64;
    for a in &answers {
        let mut p2 = BOS;
        let mut p1 = BOS;
        for t in a.iter().map(|t| t.id).chain(std::iter::once(END)) {
            add(&mut tri, mix(&[p2, p1]), t);
            add(&mut bi, p1, t);
            *uni.entry(t).or_insert(0) += 1;
            tokens += 1;
            p2 = p1;
            p1 = t;
        }
        let kw = keyword_positions(a, &df, docs);
        for (prev, _p2, meta, mt, d, next) in arc_positions(a, &kw) {
            add(&mut l1, mix(&[1, prev, meta, d as u64]), next);
            add(&mut l2, mix(&[2, meta, d as u64]), next);
            add(&mut l3, mix(&[3, meta_class(meta, &mt), d as u64]), next);
        }
    }
    let uni_total: f64 = uni.values().sum::<u32>() as f64;
    let mut uni_top: Vec<(u64, u32)> = uni.iter().map(|(&k, &v)| (k, v)).collect();
    uni_top.sort_by(|a, b| b.1.cmp(&a.1));
    uni_top.truncate(50);
    let p_uni = |w: u64| (*uni.get(&w).unwrap_or(&0) as f64 + 0.5) / (uni_total + 0.5 * uni.len() as f64);

    // 3. Respuestas reservadas (con sus metas reales).
    let mut held_answers: Vec<Vec<Tok>> = Vec::new();
    for ws in held.iter_mut() {
        let mut got = 0;
        let mut scanned = 0u64;
        while got < per_source && scanned < (per_source as u64 + 2) * crate::datasets::HOLDOUT_EVERY * 4 {
            let (ord, s) = match ws.source.next_sample() {
                Ok(x) => x,
                Err(_) => break,
            };
            scanned += 1;
            if !crate::datasets::is_holdout(ord) {
                continue;
            }
            if let Some(i) = s.find(" R: ") {
                held_answers.push(tokenize(&s[i + 4..]));
                got += 1;
            }
        }
    }

    let (mut fwd, mut arc, mut comb) = (Hit::default(), Hit::default(), Hit::default());
    let mut by_d: Vec<(Hit, Hit, Hit)> = (0..=MAX_DIST).map(|_| Default::default()).collect();
    let mut lvl: [Hit; 4] = Default::default(); // acierto de cada nivel donde se usa; 0 = sin arco
    // Por nivel y distancia: (delante, arco, combinado).
    let mut lvl_d: Vec<Vec<(Hit, Hit, Hit)>> = (0..4).map(|_| (0..=MAX_DIST).map(|_| Default::default()).collect()).collect();
    let mut lvl_cov = [0u64; 4];
    let mut total_words = 0u64;
    let mut examples: Vec<String> = Vec::new();
    for (ai, a) in held_answers.iter().enumerate() {
        total_words += a.len() as u64 + 1;
        let kw = keyword_positions(a, &df, docs);
        for (prev, p2, meta, mt, d, next) in arc_positions(a, &kw) {
            // Hacia delante: interpolación tri/bi/uni.
            let tri_d = dist(&tri, mix(&[p2, prev]));
            let bi_d = dist(&bi, prev);
            let mut cands: Vec<u64> = Vec::new();
            for (m, _) in [tri_d, bi_d].iter().flatten() {
                cands.extend(m.keys().copied());
            }
            cands.extend(uni_top.iter().map(|x| x.0));
            let p_fwd = |w: u64| -> f64 {
                let mut num = 0.0;
                let mut wsum = 0.0;
                if let Some((m, t)) = tri_d {
                    num += 0.6 * *m.get(&w).unwrap_or(&0) as f64 / t;
                    wsum += 0.6;
                }
                if let Some((m, t)) = bi_d {
                    num += 0.3 * *m.get(&w).unwrap_or(&0) as f64 / t;
                    wsum += 0.3;
                }
                num += 0.1 * p_uni(w);
                wsum += 0.1;
                num / wsum
            };
            // Arco escalonado.
            let keys = [
                (1usize, mix(&[1, prev, meta, d as u64]), &l1),
                (2, mix(&[2, meta, d as u64]), &l2),
                (3, mix(&[3, meta_class(meta, &mt), d as u64]), &l3),
            ];
            let used = keys.iter().find_map(|(l, k, t)| dist(t, *k).map(|x| (*l, x)));
            let (level, arc_d) = match used {
                Some((l, x)) => (l, Some(x)),
                None => (0, None),
            };
            lvl_cov[level] += 1;
            if let Some((m, _)) = arc_d {
                cands.extend(m.keys().copied());
            }
            cands.sort_unstable();
            cands.dedup();
            let p_arc = |w: u64| -> f64 {
                match arc_d {
                    Some((m, t)) => 0.9 * *m.get(&w).unwrap_or(&0) as f64 / t + 0.1 * p_uni(w),
                    None => p_uni(w),
                }
            };
            let f_scores = sorted(cands.iter().map(|&w| (w, p_fwd(w))).collect());
            let a_scores = sorted(cands.iter().map(|&w| (w, p_arc(w))).collect());
            let c_scores = sorted(cands.iter().map(|&w| (w, p_fwd(w) * p_arc(w))).collect());
            let (rf, ra, rc) = (rank_of(&f_scores, next), rank_of(&a_scores, next), rank_of(&c_scores, next));
            fwd.add(rf);
            arc.add(ra);
            comb.add(rc);
            by_d[d].0.add(rf);
            by_d[d].1.add(ra);
            by_d[d].2.add(rc);
            lvl[level].add(ra);
            lvl_d[level][d].0.add(rf);
            lvl_d[level][d].1.add(ra);
            lvl_d[level][d].2.add(rc);
            if ai < 3 && examples.len() < 24 {
                let w = |id: u64| String::from_utf8_lossy(words.get(&id).map(|v| v.as_slice()).unwrap_or(b"?")).into_owned();
                examples.push(format!(
                    "  {:<14} meta {:<14} d={} | real {:<12} | delante {:<12} arco {:<12} combinado {}",
                    w(prev), w(meta), d, w(next), w(f_scores[0].0), w(a_scores[0].0), w(c_scores[0].0)
                ));
            }
        }
    }

    println!("==========================================================================================");
    println!("  MEDICIÓN OFFLINE DEL ARCO (palabra siguiente con la meta conocida)");
    println!("==========================================================================================");
    println!("  Entrenamiento: {} respuestas, {} palabras/signos ({:.1} MB leídos)", answers.len(), tokens, bytes as f64 / 1e6);
    println!(
        "  Tablas: trigrama {} claves, bigrama {}; arco (anterior, meta, d) {}, (meta, d) {}, (forma, d) {}",
        tri.len(), bi.len(), l1.len(), l2.len(), l3.len()
    );
    let npos = fwd.n;
    println!(
        "  Reservadas: {} respuestas; {} posiciones con una meta a 1-3 palabras ({:.0} % de las palabras)",
        held_answers.len(),
        npos,
        100.0 * npos as f64 / total_words.max(1) as f64
    );
    println!("\n  {:<32} {:>7} {:>7} {:>7}", "modelo", "n", "top-1", "top-5");
    println!("  {:<32} {}", "hacia delante (tri/bi/uni)", fwd.fmt());
    println!("  {:<32} {}", "arco escalonado", arc.fmt());
    println!("  {:<32} {}", "combinado (delante x arco)", comb.fmt());
    println!("\n  Por distancia a la meta (d = 1: la siguiente palabra ES la meta)");
    for d in 1..=MAX_DIST {
        println!("  d={}  delante {}  | arco {}  | combinado {}", d, by_d[d].0.fmt(), by_d[d].1.fmt(), by_d[d].2.fmt());
    }
    println!("\n  Nivel del arco usado (cobertura y acierto del arco en esas posiciones)");
    let names = ["sin arco (unigrama)", "(anterior, meta, d)", "(meta, d)", "(forma de la meta, d)"];
    for l in [1usize, 2, 3, 0] {
        println!(
            "  {:<24} {:>5.1}% de las posiciones | {}",
            names[l],
            100.0 * lvl_cov[l] as f64 / npos.max(1) as f64,
            lvl[l].fmt()
        );
    }
    println!("\n  Conectores (d = 2 y 3) por nivel del arco: delante | arco | combinado");
    for l in [1usize, 2, 3, 0] {
        for d in 2..=MAX_DIST {
            let (f, a, c) = &lvl_d[l][d];
            if f.n > 0 {
                println!("  {:<24} d={}  {}  | {}  | {}", names[l], d, f.fmt(), a.fmt(), c.fmt());
            }
        }
    }
    println!("\n  Ejemplos (primeras respuestas reservadas): anterior, meta, distancia, real y predicciones");
    for e in &examples {
        println!("{}", e);
    }
    Ok(())
}
