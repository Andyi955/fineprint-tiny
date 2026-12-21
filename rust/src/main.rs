//! FinePrint-Tiny — Zero-dependency native Rust inference engine & CLI (`fineprint-scan`).
//!
//! Bit-exact parity with Python (`NumpyFinePrintEngine`) and Pure JS (`fineprint-engine.js`)
//! on the `FPT2` binary format (zero-collision sorted u32 FNV-1a lexical tables).

use std::collections::HashMap;
use std::env;
use std::fs;
use std::io::{self, Read};
use std::time::Instant;

const FNV_OFFSET: u32 = 2166136261;
const FNV_PRIME: u32 = 16777619;

const CLASS_NAMES: [&str; 8] = [
    "Limitation of liability",
    "Unilateral termination",
    "Unilateral change",
    "Content removal",
    "Contract by using",
    "Choice of law",
    "Jurisdiction",
    "Arbitration",
];

fn fnv1a_32(s: &str) -> u32 {
    let mut h = FNV_OFFSET;
    for &b in s.as_bytes() {
        h ^= b as u32;
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

pub fn normalize_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        let mapped = match ch {
            '\u{2018}' | '\u{2019}' | '\u{201a}' | '\u{201b}' => '\'',
            '\u{201c}' | '\u{201d}' | '\u{201e}' => '"',
            '\u{2010}' | '\u{2011}' | '\u{2012}' | '\u{2013}' | '\u{2014}' | '\u{2015}'
            | '\u{2212}' => '-',
            '\u{00a0}' | '\u{2026}' => ' ',
            other => other,
        };
        let code = mapped as u32;
        if (65..=90).contains(&code) {
            out.push((code as u8 + 32) as char);
        } else if (32..=126).contains(&code) {
            out.push(mapped);
        } else {
            out.push(' ');
        }
    }
    out
}

#[inline]
fn is_tok_byte(b: u8) -> bool {
    b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'\''
}

pub fn tokenize_words(text: &str, max_len: usize) -> Vec<String> {
    let norm = normalize_text(text);
    let mut tokens = Vec::new();
    let bytes = norm.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if is_tok_byte(bytes[i]) {
            let start = i;
            while i < bytes.len() && is_tok_byte(bytes[i]) {
                i += 1;
            }
            let trimmed = norm[start..i].trim_matches('\'');
            if !trimmed.is_empty() {
                tokens.push(trimmed.to_string());
                if tokens.len() >= max_len {
                    break;
                }
            }
        } else {
            i += 1;
        }
    }
    tokens
}

fn char_4gram_buckets(word: &str, v_char: usize) -> Vec<usize> {
    let mut padded = String::with_capacity(word.len() + 2);
    padded.push('<');
    padded.push_str(word);
    padded.push('>');
    if padded.len() < 4 {
        return vec![(fnv1a_32(&padded) as usize) % v_char];
    }
    let mut out = Vec::with_capacity(padded.len() - 3);
    for i in 0..=(padded.len() - 4) {
        out.push((fnv1a_32(&padded[i..i + 4]) as usize) % v_char);
    }
    out
}

pub struct FinePrintModel {
    pub v_word: usize,
    pub v_char: usize,
    pub d_word: usize,
    pub d_char: usize,
    pub d_in: usize,
    pub d_hidden: usize,
    pub num_classes: usize,
    pub max_len: usize,
    pub d_mlp: usize,
    pub k_lex_w: usize,
    pub k_lex_c: usize,
    pub lex_dim: usize,
    pub model_bytes: usize,
    token_to_id: HashMap<String, usize>,
    pub thresholds: Vec<f32>,
    lex_w_keys: Vec<u32>,
    lex_c_keys: Vec<u32>,
    idf_w: Vec<f32>,
    idf_c: Vec<f32>,
    e_word: Vec<f32>,
    e_char: Vec<f32>,
    conv3_w: Vec<f32>,
    conv3_b: Vec<f32>,
    conv5_w: Vec<f32>,
    conv5_b: Vec<f32>,
    pw_w: Vec<f32>,
    pw_b: Vec<f32>,
    skip_w: Vec<f32>,
    skip_b: Vec<f32>,
    norm_gamma: Vec<f32>,
    norm_beta: Vec<f32>,
    attn_q: Vec<f32>,
    head_w1: Vec<f32>,
    head_b1: Vec<f32>,
    head_w2: Vec<f32>,
    head_b2: Vec<f32>,
    lex_w: Vec<f32>,
    lex_b: Vec<f32>,
}

pub struct Prediction {
    pub tokens: Vec<String>,
    pub logits: Vec<f32>,
    pub probs: Vec<f32>,
    pub labels: Vec<i32>,
}

impl FinePrintModel {
    pub fn from_bytes(raw: &[u8]) -> Result<Self, String> {
        if raw.len() < 56 {
            return Err("File too short for FPT2 header".into());
        }
        if &raw[0..4] != b"FPT2" {
            return Err("Invalid magic bytes (expected FPT2)".into());
        }
        let rd_u32 = |off: usize| -> u32 {
            u32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]])
        };
        let version = rd_u32(4);
        if version != 2 {
            return Err(format!("Unsupported FPT version: {version}"));
        }
        let v_word = rd_u32(8) as usize;
        let v_char = rd_u32(12) as usize;
        let d_word = rd_u32(16) as usize;
        let d_char = rd_u32(20) as usize;
        let d_in = d_word + d_char;
        let d_hidden = rd_u32(24) as usize;
        let num_classes = rd_u32(28) as usize;
        let max_len = rd_u32(32) as usize;
        let d_mlp = rd_u32(36) as usize;
        let k_lex_w = rd_u32(40) as usize;
        let k_lex_c = rd_u32(44) as usize;
        let vocab_bytes_len = rd_u32(48) as usize;
        let _flags = rd_u32(52);
        let mut off = 56usize;

        let vocab_str = std::str::from_utf8(&raw[off..off + vocab_bytes_len])
            .map_err(|e| format!("Invalid vocab UTF-8: {e}"))?;
        let vocab: Vec<&str> = vocab_str.split('\n').collect();
        if vocab.len() != v_word {
            return Err(format!("Vocab count mismatch: {} vs {}", vocab.len(), v_word));
        }
        let mut token_to_id = HashMap::with_capacity(v_word);
        for (idx, tok) in vocab.iter().enumerate() {
            token_to_id.insert((*tok).to_string(), idx);
        }
        off += vocab_bytes_len + ((4 - (vocab_bytes_len % 4)) % 4);

        let read_f32 = |raw: &[u8], off: &mut usize, count: usize| -> Vec<f32> {
            let mut out = Vec::with_capacity(count);
            for i in 0..count {
                let p = *off + i * 4;
                out.push(f32::from_le_bytes([raw[p], raw[p + 1], raw[p + 2], raw[p + 3]]));
            }
            *off += count * 4;
            out
        };

        let read_u32 = |raw: &[u8], off: &mut usize, count: usize| -> Vec<u32> {
            let mut out = Vec::with_capacity(count);
            for i in 0..count {
                let p = *off + i * 4;
                out.push(u32::from_le_bytes([raw[p], raw[p + 1], raw[p + 2], raw[p + 3]]));
            }
            *off += count * 4;
            out
        };

        let read_idf_u8 = |raw: &[u8], off: &mut usize, count: usize| -> Vec<f32> {
            let p = *off;
            let mn = f32::from_le_bytes([raw[p], raw[p + 1], raw[p + 2], raw[p + 3]]);
            let sc = f32::from_le_bytes([raw[p + 4], raw[p + 5], raw[p + 6], raw[p + 7]]);
            *off += 8;
            let mut out = Vec::with_capacity(count);
            for i in 0..count {
                out.push(mn + (raw[*off + i] as f32) * sc);
            }
            *off += count;
            if *off % 4 != 0 {
                *off += 4 - (*off % 4);
            }
            out
        };

        let read_q = |raw: &[u8], off: &mut usize, rows: usize, cols: usize| -> Vec<f32> {
            let mut scales = Vec::with_capacity(rows);
            for r in 0..rows {
                let p = *off + r * 4;
                scales.push(f32::from_le_bytes([raw[p], raw[p + 1], raw[p + 2], raw[p + 3]]));
            }
            *off += rows * 4;
            let total = rows * cols;
            let mut out = Vec::with_capacity(total);
            for r in 0..rows {
                let s = scales[r];
                let base = *off + r * cols;
                for c in 0..cols {
                    out.push((raw[base + c] as i8 as f32) * s);
                }
            }
            *off += total;
            if *off % 4 != 0 {
                *off += 4 - (*off % 4);
            }
            out
        };

        let thresholds = read_f32(raw, &mut off, num_classes);
        let lex_w_keys = read_u32(raw, &mut off, k_lex_w);
        let lex_c_keys = read_u32(raw, &mut off, k_lex_c);
        let idf_w = read_idf_u8(raw, &mut off, k_lex_w);
        let idf_c = read_idf_u8(raw, &mut off, k_lex_c);

        let lex_dim = k_lex_w + k_lex_c;
        let e_word = read_q(raw, &mut off, v_word, d_word);
        let e_char = read_q(raw, &mut off, v_char, d_char);
        let conv3_w = read_q(raw, &mut off, d_in, 3);
        let conv3_b = read_f32(raw, &mut off, d_in);
        let conv5_w = read_q(raw, &mut off, d_in, 5);
        let conv5_b = read_f32(raw, &mut off, d_in);
        let pw_w = read_q(raw, &mut off, d_hidden, 2 * d_in);
        let pw_b = read_f32(raw, &mut off, d_hidden);
        let skip_w = read_q(raw, &mut off, d_hidden, d_in);
        let skip_b = read_f32(raw, &mut off, d_hidden);
        let norm_gamma = read_f32(raw, &mut off, d_hidden);
        let norm_beta = read_f32(raw, &mut off, d_hidden);
        let attn_q = read_q(raw, &mut off, num_classes, d_hidden);
        let head_w1 = read_q(raw, &mut off, d_mlp, d_hidden);
        let head_b1 = read_f32(raw, &mut off, d_mlp);
        let head_w2 = read_q(raw, &mut off, num_classes, d_mlp);
        let head_b2 = read_f32(raw, &mut off, num_classes);
        let lex_w = read_q(raw, &mut off, num_classes, lex_dim);
        let lex_b = read_f32(raw, &mut off, num_classes);

        if off != raw.len() {
            return Err(format!("Unconsumed trailing bytes: {off} vs {}", raw.len()));
        }

        Ok(Self {
            v_word,
            v_char,
            d_word,
            d_char,
            d_in,
            d_hidden,
            num_classes,
            max_len,
            d_mlp,
            k_lex_w,
            k_lex_c,
            lex_dim,
            model_bytes: raw.len(),
            token_to_id,
            thresholds,
            lex_w_keys,
            lex_c_keys,
            idf_w,
            idf_c,
            e_word,
            e_char,
            conv3_w,
            conv3_b,
            conv5_w,
            conv5_b,
            pw_w,
            pw_b,
            skip_w,
            skip_b,
            norm_gamma,
            norm_beta,
            attn_q,
            head_w1,
            head_b1,
            head_w2,
            head_b2,
            lex_w,
            lex_b,
        })
    }

    pub fn predict(&self, text: &str) -> Prediction {
        let tokens = tokenize_words(text, self.max_len);
        let t_len = tokens.len();
        let dw = self.d_word;
        let dc = self.d_char;
        let di = self.d_in;
        let dh = self.d_hidden;
        let dm = self.d_mlp;
        let nc = self.num_classes;

        if t_len == 0 {
            let mut logits = vec![0.0f32; nc];
            let mut probs = vec![0.0f32; nc];
            let mut labels = vec![0i32; nc];
            for c in 0..nc {
                let mut s = self.lex_b[c] + self.head_b2[c];
                let w2_base = c * dm;
                for j in 0..dm {
                    if self.head_b1[j] > 0.0 {
                        s += self.head_b1[j] * self.head_w2[w2_base + j];
                    }
                }
                logits[c] = s;
                let cl = s.clamp(-30.0, 30.0);
                probs[c] = 1.0 / (1.0 + (-cl).exp());
                labels[c] = if probs[c] >= self.thresholds[c] { 1 } else { 0 };
            }
            return Prediction { tokens, logits, probs, labels };
        }

        let mut word_ids = Vec::with_capacity(t_len);
        let mut bigram_ids = Vec::with_capacity(t_len);
        let mut char_ids = Vec::with_capacity(t_len);
        let mut cnt_w: HashMap<usize, usize> = HashMap::with_capacity(t_len * 2);
        let mut cnt_c: HashMap<usize, usize> = HashMap::with_capacity(t_len * 10);
        let mut key_buf = String::with_capacity(48);

        for t in 0..t_len {
            let w = &tokens[t];
            word_ids.push(*self.token_to_id.get(w).unwrap_or(&1));

            key_buf.clear();
            key_buf.push_str("W:");
            key_buf.push_str(w);
            if let Ok(idx) = self.lex_w_keys.binary_search(&fnv1a_32(&key_buf)) {
                *cnt_w.entry(idx).or_insert(0) += 1;
            }

            let mut bid = 0usize;
            if t + 1 < t_len {
                key_buf.clear();
                key_buf.push_str(w);
                key_buf.push('_');
                key_buf.push_str(&tokens[t + 1]);
                if let Some(&id) = self.token_to_id.get(&key_buf) {
                    bid = id;
                }
                let mut bk2 = String::with_capacity(2 + key_buf.len());
                bk2.push_str("B:");
                bk2.push_str(&key_buf);
                if let Ok(idx) = self.lex_w_keys.binary_search(&fnv1a_32(&bk2)) {
                    *cnt_w.entry(idx).or_insert(0) += 1;
                }
            }
            bigram_ids.push(bid);

            char_ids.push(char_4gram_buckets(w, self.v_char));

            let mut padded = String::with_capacity(w.len() + 2);
            padded.push('<');
            padded.push_str(w);
            padded.push('>');
            let plen = padded.len();
            for ng in 3..=5 {
                if plen >= ng {
                    let pref = match ng {
                        3 => "C3:",
                        4 => "C4:",
                        _ => "C5:",
                    };
                    for k in 0..=(plen - ng) {
                        key_buf.clear();
                        key_buf.push_str(pref);
                        key_buf.push_str(&padded[k..k + ng]);
                        if let Ok(idx) = self.lex_c_keys.binary_search(&fnv1a_32(&key_buf)) {
                            *cnt_c.entry(idx).or_insert(0) += 1;
                        }
                    }
                }
            }
        }

        let mut lex_feats: Vec<(usize, f32)> = Vec::with_capacity(cnt_w.len() + cnt_c.len());
        let mut w_nsq = 0.0f32;
        for (idx, cnt) in cnt_w {
            let v = (1.0 + (cnt as f32).ln()) * self.idf_w[idx];
            lex_feats.push((idx, v));
            w_nsq += v * v;
        }
        if w_nsq > 0.0 {
            let inv = 1.0 / w_nsq.sqrt();
            for pair in &mut lex_feats {
                pair.1 *= inv;
            }
        }
        let c_start = lex_feats.len();
        let mut c_nsq = 0.0f32;
        let c_off = self.k_lex_w;
        for (idx, cnt) in cnt_c {
            let v = (1.0 + (cnt as f32).ln()) * self.idf_c[idx];
            lex_feats.push((c_off + idx, v));
            c_nsq += v * v;
        }
        if c_nsq > 0.0 {
            let inv = 1.0 / c_nsq.sqrt();
            for pair in &mut lex_feats[c_start..] {
                pair.1 *= inv;
            }
        }

        let mut x = vec![0.0f32; t_len * di];
        for t in 0..t_len {
            let xb = t * di;
            let wb = word_ids[t] * dw;
            let bid = bigram_ids[t];
            for j in 0..dw {
                let mut v = self.e_word[wb + j];
                if bid >= 2 {
                    v += self.e_word[bid * dw + j];
                }
                x[xb + j] = v;
            }
            let cb = &char_ids[t];
            if !cb.is_empty() {
                let inv_c = 1.0 / (cb.len() as f32);
                for &b in cb {
                    let cbase = b * dc;
                    for j in 0..dc {
                        x[xb + dw + j] += self.e_char[cbase + j];
                    }
                }
                for j in 0..dc {
                    x[xb + dw + j] *= inv_c;
                }
            }
        }

        let two_di = 2 * di;
        let mut h = vec![0.0f32; t_len * dh];
        let mut c_cat = vec![0.0f32; two_di];

        for t in 0..t_len {
            for j in 0..di {
                let mut a3 = self.conv3_b[j];
                let w3b = j * 3;
                for k in 0..3 {
                    let src = t as isize + k as isize - 1;
                    if src >= 0 && (src as usize) < t_len {
                        a3 += x[(src as usize) * di + j] * self.conv3_w[w3b + k];
                    }
                }
                c_cat[j] = a3;

                let mut a5 = self.conv5_b[j];
                let w5b = j * 5;
                for k in 0..5 {
                    let src = t as isize + k as isize - 2;
                    if src >= 0 && (src as usize) < t_len {
                        a5 += x[(src as usize) * di + j] * self.conv5_w[w5b + k];
                    }
                }
                c_cat[di + j] = a5;
            }

            let hb = t * dh;
            let xb = t * di;
            let mut mean = 0.0f32;
            for o in 0..dh {
                let mut s = self.pw_b[o] + self.skip_b[o];
                let pwb = o * two_di;
                for j in 0..two_di {
                    s += c_cat[j] * self.pw_w[pwb + j];
                }
                let skb = o * di;
                for j in 0..di {
                    s += x[xb + j] * self.skip_w[skb + j];
                }
                if s < 0.0 {
                    s = 0.0;
                }
                h[hb + o] = s;
                mean += s;
            }
            mean /= dh as f32;
            let mut var_sum = 0.0f32;
            for o in 0..dh {
                let d = h[hb + o] - mean;
                var_sum += d * d;
            }
            let inv_std = 1.0 / (var_sum / (dh as f32) + 1e-5).sqrt();
            for o in 0..dh {
                h[hb + o] = (h[hb + o] - mean) * inv_std * self.norm_gamma[o] + self.norm_beta[o];
            }
        }

        let inv_sqrt_d = 1.0 / (dh as f32).sqrt();
        let mut logits = vec![0.0f32; nc];
        let mut probs = vec![0.0f32; nc];
        let mut labels = vec![0i32; nc];
        let mut z = vec![0.0f32; dh];
        let mut scores = vec![0.0f32; t_len];

        for c in 0..nc {
            let qb = c * dh;
            let mut max_s = f32::NEG_INFINITY;
            for t in 0..t_len {
                let hb = t * dh;
                let mut dot = 0.0f32;
                for o in 0..dh {
                    dot += self.attn_q[qb + o] * h[hb + o];
                }
                let sc = dot * inv_sqrt_d;
                scores[t] = sc;
                if sc > max_s {
                    max_s = sc;
                }
            }
            let mut sum_exp = 0.0f32;
            for t in 0..t_len {
                let e = (scores[t] - max_s).exp();
                scores[t] = e;
                sum_exp += e;
            }
            let inv_sum = 1.0 / sum_exp;
            for t in 0..t_len {
                scores[t] *= inv_sum;
            }

            z.fill(0.0);
            for t in 0..t_len {
                let wt = scores[t];
                let hb = t * dh;
                for o in 0..dh {
                    z[o] += wt * h[hb + o];
                }
            }

            let mut seq_logit = self.head_b2[c];
            let w2b = c * dm;
            for j in 0..dm {
                let mut m = self.head_b1[j];
                let w1b = j * dh;
                for o in 0..dh {
                    m += z[o] * self.head_w1[w1b + o];
                }
                if m > 0.0 {
                    seq_logit += m * self.head_w2[w2b + j];
                }
            }

            let mut lex_logit = self.lex_b[c];
            let lwb = c * self.lex_dim;
            for &(col, val) in &lex_feats {
                lex_logit += self.lex_w[lwb + col] * val;
            }

            let total = seq_logit + lex_logit;
            logits[c] = total;
            let cl = total.clamp(-30.0, 30.0);
            let p = 1.0 / (1.0 + (-cl).exp());
            probs[c] = p;
            labels[c] = if p >= self.thresholds[c] { 1 } else { 0 };
        }

        Prediction { tokens, logits, probs, labels }
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 32 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut model_path: Option<String> = None;
    let mut input_path: Option<String> = None;
    let mut json_mode = false;
    let mut bench_iters: usize = 0;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model" if i + 1 < args.len() => {
                model_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--input" if i + 1 < args.len() => {
                input_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--json" => {
                json_mode = true;
                i += 1;
            }
            "--benchmark" if i + 1 < args.len() => {
                bench_iters = args[i + 1].parse().unwrap_or(1);
                i += 2;
            }
            _ => i += 1,
        }
    }

    let mp = match model_path {
        Some(p) => p,
        None => {
            eprintln!("Usage: fineprint-scan --model <file.fpt> [--input <lines.txt>] [--json] [--benchmark <iters>]");
            std::process::exit(2);
        }
    };

    let raw = fs::read(&mp).unwrap_or_else(|e| {
        eprintln!("Failed to read model {mp}: {e}");
        std::process::exit(1);
    });
    let model = FinePrintModel::from_bytes(&raw).unwrap_or_else(|e| {
        eprintln!("Failed to parse model {mp}: {e}");
        std::process::exit(1);
    });

    let content = match input_path {
        Some(p) => fs::read_to_string(&p).unwrap_or_else(|e| {
            eprintln!("Failed to read input {p}: {e}");
            std::process::exit(1);
        }),
        None => {
            let mut s = String::new();
            io::stdin().read_to_string(&mut s).unwrap();
            s
        }
    };

    let lines: Vec<&str> = content.lines().collect();

    if bench_iters > 0 {
        let mut checksum = 0.0f64;
        let t0 = Instant::now();
        for _ in 0..bench_iters {
            for line in &lines {
                checksum += model.predict(line).logits[0] as f64;
            }
        }
        let elapsed_s = t0.elapsed().as_secs_f64();
        let total_clauses = bench_iters * lines.len();
        let us_per = (elapsed_s * 1_000_000.0) / (total_clauses.max(1) as f64);
        let cps = (total_clauses as f64) / elapsed_s.max(1e-9);
        println!(
            "{{\"clauses\":{total_clauses},\"elapsed_ms\":{:.3},\"us_per_clause\":{us_per:.2},\"clauses_per_sec\":{cps:.1},\"checksum\":{checksum:.4}}}",
            elapsed_s * 1000.0
        );
        return;
    }

    if json_mode {
        print!("[");
        for (idx, line) in lines.iter().enumerate() {
            if idx > 0 {
                print!(",");
            }
            let pred = model.predict(line);
            let logits_s: Vec<String> = pred.logits.iter().map(|v| format!("{v:.6}")).collect();
            let probs_s: Vec<String> = pred.probs.iter().map(|v| format!("{v:.6}")).collect();
            let labels_s: Vec<String> = pred.labels.iter().map(|v| v.to_string()).collect();
            let toks_s: Vec<String> = pred.tokens.iter().map(|t| format!("\"{}\"", json_escape(t))).collect();
            print!(
                "{{\"index\":{idx},\"logits\":[{}],\"probs\":[{}],\"labels\":[{}],\"tokens\":[{}]}}",
                logits_s.join(","),
                probs_s.join(","),
                labels_s.join(","),
                toks_s.join(",")
            );
        }
        println!("]");
        return;
    }

    for (idx, line) in lines.iter().enumerate() {
        let pred = model.predict(line);
        let flagged: Vec<&str> = (0..model.num_classes)
            .filter(|&c| pred.labels[c] == 1)
            .map(|c| CLASS_NAMES[c])
            .collect();
        if flagged.is_empty() {
            println!("[OK]   #{idx}: {}", line);
        } else {
            println!("[FLAG] #{idx} [{}]: {}", flagged.join(", "), line);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fnv1a_32_known_vectors() {
        assert_eq!(fnv1a_32(""), 2166136261);
        assert_eq!(fnv1a_32("a"), 0xe40c292c);
        assert_eq!(fnv1a_32("foobar"), 0xbf9cf968);
    }

    #[test]
    fn test_normalize_and_tokenize() {
        let s = "We\u{2019}re \u{201c}NOT\u{201d} liable \u{2014} see Sec. 4!";
        let toks = tokenize_words(s, 32);
        assert_eq!(toks, vec!["we're", "not", "liable", "see", "sec", "4"]);
    }

    #[test]
    fn test_char_4gram_buckets_deterministic() {
        let b1 = char_4gram_buckets("arbitration", 2048);
        let b2 = char_4gram_buckets("arbitration", 2048);
        assert_eq!(b1, b2);
        assert_eq!(b1.len(), 10);
        assert!(b1.iter().all(|&x| x < 2048));
    }
}
