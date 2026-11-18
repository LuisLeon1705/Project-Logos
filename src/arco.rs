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

// -------------------------------------------------------------------------------------------
// Paso 2: generación por palabras con el arco (metas reales = oráculo)
// -------------------------------------------------------------------------------------------

/// Modelos de palabras aprendidos de las respuestas de entrenamiento.
struct Models {
    df: HashMap<u64, u32>,
    docs: f64,
    words: HashMap<u64, Vec<u8>>,
    tri: Counts,
    bi: Counts,
    uni: HashMap<u64, u32>,
    uni_total: f64,
    uni_top: Vec<u64>,
    l1: Counts,
    l2: Counts,
    /// Costuras: tramo de 0-3 palabras (<= 24 bytes) entre dos metas seguidas.
    /// `s1`: (meta anterior, meta siguiente) -> costura; `s2`: (meta siguiente) -> costura.
    s1: Counts,
    s2: Counts,
    seams: HashMap<u64, Vec<u8>>,
    answers: usize,
    bytes: u64,
}

impl Models {
    fn p_uni(&self, w: u64) -> f64 {
        (*self.uni.get(&w).unwrap_or(&0) as f64 + 0.5) / (self.uni_total + 0.5 * self.uni.len() as f64)
    }
    fn text(&self, w: u64) -> &[u8] {
        self.words.get(&w).map(|v| v.as_slice()).unwrap_or(b"?")
    }
}

fn build_models(train: &mut [WeightedSource], budget: u64) -> Result<Models> {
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
    let (mut tri, mut bi, mut uni): (Counts, Counts, HashMap<u64, u32>) = Default::default();
    let (mut l1, mut l2): (Counts, Counts) = Default::default();
    let (mut s1, mut s2): (Counts, Counts) = Default::default();
    let mut seams: HashMap<u64, Vec<u8>> = HashMap::new();
    for a in &answers {
        let (mut p2, mut p1) = (BOS, BOS);
        for t in a.iter().map(|t| t.id).chain(std::iter::once(END)) {
            add(&mut tri, mix(&[p2, p1]), t);
            add(&mut bi, p1, t);
            *uni.entry(t).or_insert(0) += 1;
            p2 = p1;
            p1 = t;
        }
        let kw = keyword_positions(a, &df, docs);
        for (prev, _p2, meta, _mt, d, next) in arc_positions(a, &kw) {
            add(&mut l1, mix(&[1, prev, meta, d as u64]), next);
            add(&mut l2, mix(&[2, meta, d as u64]), next);
        }
        // Costuras entre metas seguidas (y desde el inicio y hasta el final).
        let mut bounds: Vec<(isize, u64)> = vec![(-1, BOS)];
        bounds.extend(kw.iter().map(|&p| (p as isize, a[p].id)));
        bounds.push((a.len() as isize, END));
        for w in bounds.windows(2) {
            let ((pa, ia), (pb, ib)) = (w[0], w[1]);
            let gap = pb - pa - 1;
            if !(0..=3).contains(&gap) {
                continue;
            }
            let mid = &a[(pa + 1) as usize..pb as usize];
            let text = render_toks(mid);
            if text.len() > 24 {
                continue;
            }
            let mut ids = vec![0x5EA_u64];
            ids.extend(mid.iter().map(|t| t.id));
            let sid = mix(&ids);
            seams.entry(sid).or_insert_with(|| text.into_bytes());
            add(&mut s1, mix(&[10, ia, ib]), sid);
            add(&mut s2, mix(&[11, ib]), sid);
        }
    }
    let uni_total = uni.values().sum::<u32>() as f64;
    let mut top: Vec<(u64, u32)> = uni.iter().map(|(&k, &v)| (k, v)).collect();
    top.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let uni_top = top.iter().take(50).map(|x| x.0).collect();
    Ok(Models { df, docs, words, tri, bi, uni, uni_total, uni_top, l1, l2, s1, s2, seams, answers: answers.len(), bytes })
}

#[derive(Clone, Copy, PartialEq)]
enum Variant {
    /// Solo hacia delante (sin metas).
    Forward,
    /// Hacia delante + arco solo para "escribir ya la meta" (d = 1).
    WhenToEmit,
    /// Hacia delante + arco completo (d = 1, 2, 3; (meta, d) solo a d = 2).
    FullArc,
}

/// Genera una respuesta palabra a palabra. `metas`: las palabras meta en orden (oráculo).
/// Devuelve los tokens, si terminó solo y cuántas metas escribió.
fn decode(m: &Models, metas: &[Tok], variant: Variant, max_tokens: usize) -> (Vec<u64>, bool, usize) {
    let (mut p2, mut p1) = (BOS, BOS);
    let mut out: Vec<u64> = Vec::new();
    let mut j = 0usize;
    let mut written = 0usize;
    let mut used_tri: Vec<(u64, u64, u64)> = Vec::new();
    for _ in 0..max_tokens {
        let meta = if variant == Variant::Forward { None } else { Some(metas.get(j).map(|t| t.id).unwrap_or(END)) };
        let tri_d = dist(&m.tri, mix(&[p2, p1]));
        let bi_d = dist(&m.bi, p1);
        let mut cands: Vec<u64> = Vec::new();
        for (c, _) in [tri_d, bi_d].iter().flatten() {
            cands.extend(c.keys().copied());
        }
        cands.extend(m.uni_top.iter().copied());
        // Distribuciones del arco por distancia.
        let mut arc: Vec<(f64, &HashMap<u64, u32>, f64)> = Vec::new();
        if let Some(mt) = meta {
            cands.push(mt);
            let dists: &[(usize, f64)] = match variant {
                Variant::WhenToEmit => &[(1, 1.0)],
                _ => &[(1, 0.40), (2, 0.35), (3, 0.25)],
            };
            for &(d, w) in dists {
                let l1 = dist(&m.l1, mix(&[1, p1, mt, d as u64]));
                let l2 = if d == 2 { dist(&m.l2, mix(&[2, mt, d as u64])) } else { None };
                if let Some((c, t)) = l1.or(l2) {
                    cands.extend(c.keys().copied());
                    arc.push((w, c, t));
                }
            }
        }
        cands.sort_unstable();
        cands.dedup();
        let p_fwd = |w: u64| -> f64 {
            let (mut num, mut ws) = (0.0, 0.0);
            if let Some((c, t)) = tri_d {
                num += 0.6 * *c.get(&w).unwrap_or(&0) as f64 / t;
                ws += 0.6;
            }
            if let Some((c, t)) = bi_d {
                num += 0.3 * *c.get(&w).unwrap_or(&0) as f64 / t;
                ws += 0.3;
            }
            num += 0.1 * m.p_uni(w);
            ws += 0.1;
            num / ws
        };
        let wsum: f64 = arc.iter().map(|a| a.0).sum();
        let p_arc = |w: u64| -> f64 {
            if arc.is_empty() {
                return 1.0;
            }
            let a: f64 = arc.iter().map(|(wt, c, t)| wt * *c.get(&w).unwrap_or(&0) as f64 / t).sum::<f64>() / wsum;
            0.9 * a + 0.1 * m.p_uni(w)
        };
        let mut best = (END, f64::NEG_INFINITY);
        for &w in &cands {
            if w == p1 && w != END {
                continue; // no repetir la misma palabra seguida
            }
            let mut s = p_fwd(w) * p_arc(w);
            if used_tri.contains(&(p2, p1, w)) {
                s *= 0.05; // no repetir trigramas
            }
            // Una palabra ya usada en las últimas 6 pesa mucho menos (los signos, menos penalizados).
            let recent = out.iter().rev().take(6).filter(|&&x| x == w).count();
            if recent > 0 {
                let is_word = m.text(w).iter().all(|b| b.is_ascii_alphanumeric() || *b >= 0x80);
                s *= if is_word { 0.02f64.powi(recent as i32) } else { 0.3f64.powi(recent as i32) };
            }
            if s > best.1 || (s == best.1 && w < best.0) {
                best = (w, s);
            }
        }
        let w = best.0;
        if w == END {
            return (out, true, written);
        }
        used_tri.push((p2, p1, w));
        out.push(w);
        if let Some(k) = metas[j.min(metas.len())..].iter().position(|t| t.id == w) {
            j += k + 1;
            written += 1;
        }
        p2 = p1;
        p1 = w;
    }
    (out, false, written)
}

/// Texto de unos tokens: espacios entre palabras, sin espacio antes de los signos de cierre.
fn render_toks(toks: &[Tok]) -> String {
    let mut s = String::new();
    for (i, t) in toks.iter().enumerate() {
        let txt = String::from_utf8_lossy(&t.text).into_owned();
        let punct = txt.len() == 1 && ",.;:!?)".contains(txt.as_str());
        if i > 0 && !punct && !s.ends_with('(') && !s.ends_with('¿') && !s.ends_with('¡') {
            s.push(' ');
        }
        s.push_str(&txt);
    }
    s
}

fn render(m: &Models, toks: &[u64]) -> String {
    let mut s = String::new();
    for (i, &t) in toks.iter().enumerate() {
        let txt = String::from_utf8_lossy(m.text(t)).into_owned();
        let punct = txt.len() == 1 && ",.;:!?)".contains(txt.as_str());
        if i > 0 && !punct && !s.ends_with('(') && !s.ends_with('¿') && !s.ends_with('¡') {
            s.push(' ');
        }
        s.push_str(&txt);
    }
    s
}

pub fn generate(train: &mut [WeightedSource], held: &mut [WeightedSource], budget: u64, per_source: usize) -> Result<()> {
    let m = build_models(train, budget)?;
    // Preguntas reservadas, como en `evaluar`.
    let mut items: Vec<(String, String, String)> = Vec::new(); // (dataset, pregunta, respuesta)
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
                let q = s[..i].trim_start_matches("P: ").to_string();
                let a = s[i + 4..].trim_end_matches(char::from(crate::hdc_memory::END_OF_SAMPLE)).to_string();
                items.push((ws.source.name.clone(), q, a));
                got += 1;
            }
        }
    }
    println!("==========================================================================================");
    println!("  GENERACIÓN POR PALABRAS CON EL ARCO (metas reales de cada respuesta reservada)");
    println!("  Entrenamiento: {} respuestas ({:.1} MB leídos); {} preguntas reservadas", m.answers, m.bytes as f64 / 1e6, items.len());
    println!("==========================================================================================");
    let content = |toks: &[Tok]| -> std::collections::HashSet<u64> { toks.iter().filter(|t| is_content(t)).map(|t| t.id).collect() };
    let variants = [
        (Variant::Forward, "solo hacia delante (sin metas)"),
        (Variant::WhenToEmit, "delante + cuándo escribir la meta"),
        (Variant::FullArc, "delante + arco completo"),
    ];
    println!("  {:<36} {:>6} {:>7} {:>7} {:>8}", "variante", "F1", "cierre", "metas", "palabras");
    let mut examples: Vec<String> = Vec::new();
    for (v, name) in variants {
        let (mut f1, mut ended, mut metas_w, mut metas_n, mut len) = (0.0f64, 0u64, 0u64, 0u64, 0u64);
        let mut last_ds = String::new();
        for (ds, q, a) in &items {
            let ref_toks = tokenize(a);
            // Metas: las palabras de contenido más raras de la respuesta entre las que el modelo
            // vio al menos 3 veces (las nunca vistas no tienen arco posible).
            let known: Vec<Tok> = ref_toks.iter().map(|t| {
                let mut t2 = t.clone();
                if is_content(t) && *m.df.get(&t.id).unwrap_or(&0) < 3 {
                    t2.word = false; // no elegible como meta
                }
                t2
            }).collect();
            let kw = keyword_positions(&known, &m.df, m.docs);
            let metas: Vec<Tok> = kw.iter().map(|&p| ref_toks[p].clone()).collect();
            let (out, end, written) = decode(&m, &metas, v, 80);
            let gen_c: std::collections::HashSet<u64> = out.iter().filter(|&&t| {
                let txt = m.text(t);
                txt.len() >= 4 && txt.iter().all(|b| b.is_ascii_alphanumeric() || *b >= 0x80) && !crate::hdc_memory::is_function_word(txt)
            }).copied().collect();
            let ref_c = content(&ref_toks);
            let common = gen_c.intersection(&ref_c).count() as f64;
            if common > 0.0 {
                let p = common / gen_c.len() as f64;
                let r = common / ref_c.len() as f64;
                f1 += 2.0 * p * r / (p + r);
            }
            ended += end as u64;
            metas_w += written as u64;
            metas_n += metas.len() as u64;
            len += out.len() as u64;
            if *ds != last_ds {
                last_ds = ds.clone();
                let qs: String = q.chars().take(60).collect();
                let metas_s: Vec<String> = metas.iter().map(|t| String::from_utf8_lossy(&t.text).into_owned()).collect();
                let txt: String = render(&m, &out).chars().take(220).collect();
                examples.push(format!("  [{}] {} | {}\n      metas: {}\n      → {}", name, ds, qs, metas_s.join(", "), txt));
            }
        }
        let n = items.len().max(1) as f64;
        println!(
            "  {:<36} {:>6.3} {:>6.0}% {:>6.0}% {:>8.1}",
            name,
            f1 / n,
            100.0 * ended as f64 / n,
            100.0 * metas_w as f64 / metas_n.max(1) as f64,
            len as f64 / n
        );
    }
    println!("\n  Ejemplos (primera pregunta reservada de cada dataset):");
    for e in &examples {
        println!("{}", e);
    }
    Ok(())
}

// -------------------------------------------------------------------------------------------
// Paso 2 completo: el modelo de bytes genera y el arco propone palabras cuando es fiable
// -------------------------------------------------------------------------------------------

/// Metas de una respuesta reservada: sus palabras de contenido más raras entre las vistas al
/// menos 3 veces en el entrenamiento, en orden.
fn known_metas(m: &Models, ref_toks: &[Tok]) -> Vec<Tok> {
    let known: Vec<Tok> = ref_toks
        .iter()
        .map(|t| {
            let mut t2 = t.clone();
            if is_content(t) && *m.df.get(&t.id).unwrap_or(&0) < 3 {
                t2.word = false;
            }
            t2
        })
        .collect();
    keyword_positions(&known, &m.df, m.docs).iter().map(|&p| ref_toks[p].clone()).collect()
}

pub fn generate_with_bytes(
    t: &mut crate::trainer::LogosTrainer,
    train: &mut [WeightedSource],
    held: &mut [WeightedSource],
    budget: u64,
    per_source: usize,
    threshold: f64,
    margin: f32,
) -> Result<()> {
    let m = build_models(train, budget)?;
    let mut items: Vec<(String, String, String)> = Vec::new();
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
                let q = s[..i].trim_start_matches("P: ").to_string();
                let a = s[i + 4..].trim_end_matches(char::from(crate::hdc_memory::END_OF_SAMPLE)).to_string();
                items.push((ws.source.name.clone(), q, a));
                got += 1;
            }
        }
    }
    println!("==========================================================================================");
    println!("  GENERACIÓN DE BYTES GUIADA POR EL ARCO (metas reales vistas >= 3 veces)");
    println!(
        "  Modelos de palabras: {} respuestas ({:.1} MB); {} preguntas; umbral del arco {:.2}, margen {:.2}",
        m.answers,
        m.bytes as f64 / 1e6,
        items.len(),
        threshold,
        margin
    );
    println!("==========================================================================================");
    println!("  {:<28} {:>6} {:>7} {:>7} {:>9} {:>7}", "variante", "F1", "cierre", "metas", "palabras*", "bytes");
    let mut examples: Vec<String> = Vec::new();
    for (mode, name) in [(0u8, "solo bytes"), (1, "bytes + arco"), (2, "bytes + costuras + arco")] {
        let steer = mode > 0;
        let (mut seams_used, mut seams_tried) = (0u64, 0u64);
        let (mut f1, mut ended, mut mw, mut mn, mut proposals, mut len) = (0.0f64, 0u64, 0u64, 0u64, 0u64, 0u64);
        let mut last_ds = String::new();
        for (ds, q, a) in &items {
            let ref_toks = tokenize(a);
            let metas = known_metas(&m, &ref_toks);
            t.read_input_pub(&format!("P: {} R: ", q));
            t.memory.plan.clear(); // sin el plan del esqueleto: solo el arco guía
            let mut j = 0usize;
            let mut proposed = 0u64;
            let mut seam_tried_for: Option<usize> = None;
            let mut prop = |out: &[u8], waves: &[f32; 256], best: f32, spread: f32| -> Option<Vec<u8>> {
                if !steer {
                    return None;
                }
                let toks = tokenize(&String::from_utf8_lossy(out));
                while j < metas.len() && toks.iter().any(|x| x.id == metas[j].id) {
                    j += 1;
                }
                // Costura: justo después de la meta anterior (o al empezar), escribir de golpe
                // el tramo aprendido entre las dos metas y la meta siguiente.
                if mode == 2 && seam_tried_for != Some(j) {
                    let prev_meta = if j == 0 { BOS } else { metas[j - 1].id };
                    let after_meta = if j == 0 { toks.is_empty() } else { toks.last().map(|x| x.id) == Some(prev_meta) };
                    if after_meta {
                        seam_tried_for = Some(j);
                        seams_tried += 1;
                        let target = metas.get(j).map(|x| x.id).unwrap_or(END);
                        let d = dist(&m.s1, mix(&[10, prev_meta, target])).or_else(|| dist(&m.s2, mix(&[11, target])));
                        if let Some((c, _)) = d {
                            let sid = c.iter().max_by(|a, b| a.1.cmp(b.1).then(b.0.cmp(a.0))).map(|x| *x.0);
                            if let Some(sid) = sid {
                                let mut sp: Vec<u8> = m.seams.get(&sid).cloned().unwrap_or_default();
                                if target == END {
                                    sp.push(crate::hdc_memory::END_OF_SAMPLE);
                                } else {
                                    let mt = &metas[j].text;
                                    if !sp.is_empty() {
                                        sp.push(b' ');
                                    }
                                    sp.extend_from_slice(mt);
                                }
                                if !sp.is_empty() {
                                    let b0 = sp[0];
                                    let up = b0.to_ascii_uppercase();
                                    let wv = waves[b0 as usize].max(waves[up as usize]);
                                    if b0 == crate::hdc_memory::END_OF_SAMPLE || wv >= best - margin * spread {
                                        if waves[up as usize] > waves[b0 as usize] {
                                            sp[0] = up;
                                        }
                                        if crate::plan::AnswerTokenizer::is_letter(sp[0]) && !out.is_empty() && !out.ends_with(b" ") {
                                            sp.insert(0, b' ');
                                        }
                                        seams_used += 1;
                                        proposed += 1;
                                        return Some(sp);
                                    }
                                }
                            }
                        }
                    }
                }
                let p1 = toks.last().map(|x| x.id).unwrap_or(BOS);
                let meta = metas.get(j).map(|x| x.id).unwrap_or(END);
                let mut arcs: Vec<(f64, &HashMap<u64, u32>, f64)> = Vec::new();
                for &(d, w) in &[(1usize, 0.40f64), (2, 0.35), (3, 0.25)] {
                    let l1 = dist(&m.l1, mix(&[1, p1, meta, d as u64]));
                    let l2 = if d == 2 { dist(&m.l2, mix(&[2, meta, d as u64])) } else { None };
                    if let Some((c, tot)) = l1.or(l2) {
                        arcs.push((w, c, tot));
                    }
                }
                if arcs.is_empty() {
                    return None;
                }
                let ws: f64 = arcs.iter().map(|a| a.0).sum();
                let mut score: HashMap<u64, f64> = HashMap::new();
                for (w, c, tot) in &arcs {
                    for (&k, &v) in c.iter() {
                        *score.entry(k).or_insert(0.0) += w * v as f64 / tot / ws;
                    }
                }
                let (best_w, best_p) = score
                    .into_iter()
                    .max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)))?;
                if best_p < threshold || best_w == p1 {
                    return None;
                }
                let mut sp: Vec<u8> = if best_w == END {
                    vec![crate::hdc_memory::END_OF_SAMPLE]
                } else {
                    m.text(best_w).to_vec()
                };
                if sp.is_empty() {
                    return None;
                }
                let b0 = sp[0];
                let up = b0.to_ascii_uppercase();
                let wv = waves[b0 as usize].max(waves[up as usize]);
                if best_w != END && wv < best - margin * spread {
                    return None;
                }
                if waves[up as usize] > waves[b0 as usize] {
                    sp[0] = up;
                }
                let is_word = sp.iter().all(|b| b.is_ascii_alphanumeric() || *b >= 0x80);
                if is_word && !out.is_empty() && !out.ends_with(b" ") {
                    sp.insert(0, b' ');
                }
                proposed += 1;
                Some(sp)
            };
            let (bytes, reason) = t.generate_steered(Some(q), 400, true, &mut prop);
            let text = String::from_utf8_lossy(&bytes).into_owned();
            let gen_toks = tokenize(&text);
            let gen_c: std::collections::HashSet<u64> = gen_toks.iter().filter(|x| is_content(x)).map(|x| x.id).collect();
            let ref_c: std::collections::HashSet<u64> = ref_toks.iter().filter(|x| is_content(x)).map(|x| x.id).collect();
            let common = gen_c.intersection(&ref_c).count() as f64;
            if common > 0.0 {
                let p = common / gen_c.len() as f64;
                let r = common / ref_c.len() as f64;
                f1 += 2.0 * p * r / (p + r);
            }
            ended += (reason != crate::trainer::StopReason::Length) as u64;
            mw += metas.iter().filter(|mt| gen_toks.iter().any(|x| x.id == mt.id)).count() as u64;
            mn += metas.len() as u64;
            proposals += proposed;
            len += bytes.len() as u64;
            if *ds != last_ds || q.contains("minutos") || q.contains("fotos") {
                last_ds = ds.clone();
                let qs: String = q.chars().take(60).collect();
                let ms: Vec<String> = metas.iter().map(|x| String::from_utf8_lossy(&x.text).into_owned()).collect();
                let tx: String = text.chars().take(240).collect::<String>().replace('\n', " ");
                examples.push(format!("  [{}] {} | {}\n      metas: {}\n      → {}", name, ds, qs, ms.join(", "), tx));
            }
        }
        let n = items.len().max(1) as f64;
        println!(
            "  {:<28} {:>6.3} {:>6.0}% {:>6.0}% {:>9.1} {:>7.0}",
            name,
            f1 / n,
            100.0 * ended as f64 / n,
            100.0 * mw as f64 / mn.max(1) as f64,
            proposals as f64 / n,
            len as f64 / n
        );
        if mode == 2 {
            println!("      costuras escritas: {} de {} ocasiones tras una meta", seams_used, seams_tried);
        }
    }
    println!("  * propuestas del arco (palabras o costuras) por respuesta");
    println!("\n  Ejemplos (primera pregunta reservada de cada dataset):");
    for e in &examples {
        println!("{}", e);
    }
    Ok(())
}
