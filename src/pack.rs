//! Zero-copy `(offset, len)` string-table packing and code generation (`--pack`).
//!
//! Given a certified superstring `pool` and original byte strings `reads`, builds a
//! compact parallel `(u32 offset, u16 len)` index in `O(|pool| + sum |s|)` time via
//! Aho-Corasick scanning, verifies 100% byte-for-byte round-trip extraction, and emits
//! self-contained zero-relocation bindings for Rust (`no_std`-compatible), C, TypeScript,
//! or JSON.

use std::collections::{HashMap, VecDeque};

const NONE: u32 = u32::MAX;

/// Output target for `--pack`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackFormat {
    Rust,
    C,
    Ts,
    Json,
}

impl PackFormat {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "rust" | "rs" => Ok(Self::Rust),
            "c" | "h" => Ok(Self::C),
            "ts" | "typescript" | "js" => Ok(Self::Ts),
            "json" => Ok(Self::Json),
            other => Err(format!(
                "invalid --pack format '{}' (expected rust, c, ts, or json)",
                other
            )),
        }
    }
}

/// Metadata embedded in generated packer headers / manifests.
#[derive(Clone, Debug)]
pub struct PackMeta<'a> {
    pub raw_bytes: usize,
    pub n_req: usize,
    pub lb: usize,
    pub lb_source: &'a str,
    pub gap_pct: f64,
    pub winner: &'a str,
    pub ms: f64,
}

/// Validate that `prefix` is a non-empty ASCII identifier (`[A-Za-z_][A-Za-z0-9_]*`).
pub fn validate_prefix(prefix: &str) -> Result<(), String> {
    let bytes = prefix.as_bytes();
    if bytes.is_empty() {
        return Err("pack --prefix must be non-empty".to_string());
    }
    if !(bytes[0].is_ascii_alphabetic() || bytes[0] == b'_') {
        return Err(format!(
            "pack --prefix '{}' must start with an ASCII letter or '_'",
            prefix
        ));
    }
    if !bytes
        .iter()
        .all(|&b| b.is_ascii_alphanumeric() || b == b'_')
    {
        return Err(format!(
            "pack --prefix '{}' may contain only ASCII letters, digits, and '_'",
            prefix
        ));
    }
    Ok(())
}

/// Build an exact `(u32 offset, u16 len)` index for every input string in `reads`
/// inside `pool` in `O(|pool| + sum |s|)` time, preserving input order (including
/// duplicate inputs) and verifying 100% byte-for-byte round-trip extraction.
pub fn build_packed_index(pool: &[u8], reads: &[Vec<u8>]) -> Result<Vec<(u32, u16)>, String> {
    if pool.len() > u32::MAX as usize {
        return Err(format!(
            "packed pool length {} exceeds u32::MAX",
            pool.len()
        ));
    }
    for (i, s) in reads.iter().enumerate() {
        if s.len() > u16::MAX as usize {
            return Err(format!(
                "input string {} has length {} > u16::MAX",
                i,
                s.len()
            ));
        }
    }

    // Deduplicate identical non-empty inputs so each distinct pattern gets one trie terminal.
    let mut uniq_map: HashMap<&[u8], usize> = HashMap::with_capacity(reads.len());
    let mut uniq_patterns: Vec<&[u8]> = Vec::with_capacity(reads.len());
    let mut orig_to_uniq: Vec<Option<usize>> = Vec::with_capacity(reads.len());
    for s in reads {
        if s.is_empty() {
            orig_to_uniq.push(None);
            continue;
        }
        if let Some(&uid) = uniq_map.get(s.as_slice()) {
            orig_to_uniq.push(Some(uid));
        } else {
            let uid = uniq_patterns.len();
            uniq_map.insert(s.as_slice(), uid);
            uniq_patterns.push(s.as_slice());
            orig_to_uniq.push(Some(uid));
        }
    }

    // Build compact Aho-Corasick automaton over `uniq_patterns`.
    let total_len: usize = uniq_patterns.iter().map(|s| s.len()).sum();
    let mut next: Vec<Vec<(u8, u32)>> = Vec::with_capacity(total_len + 1);
    let mut term: Vec<u32> = Vec::with_capacity(total_len + 1);
    next.push(Vec::new());
    term.push(NONE);

    for (uid, pat) in uniq_patterns.iter().enumerate() {
        let mut u = 0usize;
        for &b in *pat {
            let found = next[u].iter().find(|&&(c, _)| c == b).map(|&(_, v)| v);
            u = match found {
                Some(v) => v as usize,
                None => {
                    let nid = next.len() as u32;
                    next[u].push((b, nid));
                    next.push(Vec::new());
                    term.push(NONE);
                    nid as usize
                }
            };
        }
        term[u] = uid as u32;
    }
    for adj in &mut next {
        adj.sort_unstable_by_key(|&(c, _)| c);
    }

    let step = |next: &[Vec<(u8, u32)>], u: usize, ch: u8| -> Option<u32> {
        next[u]
            .binary_search_by_key(&ch, |&(c, _)| c)
            .ok()
            .map(|idx| next[u][idx].1)
    };

    let n_nodes = next.len();
    let mut fail = vec![0u32; n_nodes];
    let mut dict = vec![0u32; n_nodes];
    let mut q = VecDeque::with_capacity(n_nodes);
    for &(_, v) in &next[0] {
        fail[v as usize] = 0;
        dict[v as usize] = 0;
        q.push_back(v);
    }
    while let Some(u) = q.pop_front() {
        let fu = fail[u as usize];
        for idx in 0..next[u as usize].len() {
            let (ch, v) = next[u as usize][idx];
            let mut f = fu;
            while f != 0 && step(&next, f as usize, ch).is_none() {
                f = fail[f as usize];
            }
            let fv = step(&next, f as usize, ch).unwrap_or(0);
            fail[v as usize] = fv;
            dict[v as usize] = if term[fv as usize] != NONE {
                fv
            } else {
                dict[fv as usize]
            };
            q.push_back(v);
        }
    }

    // Scan `pool` once, recording the first occurrence offset of every pattern.
    let mut found_off: Vec<Option<u32>> = vec![None; uniq_patterns.len()];
    let mut u = 0usize;
    for (pos, &b) in pool.iter().enumerate() {
        while u != 0 && step(&next, u, b).is_none() {
            u = fail[u] as usize;
        }
        u = step(&next, u, b).unwrap_or(0) as usize;
        let mut d = u;
        while d != 0 {
            let tid = term[d];
            if tid != NONE {
                let slot = &mut found_off[tid as usize];
                if slot.is_none() {
                    let plen = uniq_patterns[tid as usize].len();
                    *slot = Some((pos + 1 - plen) as u32);
                }
            }
            d = dict[d] as usize;
        }
    }

    let mut index: Vec<(u32, u16)> = Vec::with_capacity(reads.len());
    for (i, slot) in orig_to_uniq.iter().enumerate() {
        match *slot {
            None => index.push((0, 0)),
            Some(uid) => match found_off[uid] {
                Some(off) => index.push((off, uniq_patterns[uid].len() as u16)),
                None => {
                    return Err(format!(
                        "containment failure: input string {} (len={}) not found in packed pool",
                        i,
                        reads[i].len()
                    ));
                }
            },
        }
    }

    verify_packed_index(pool, reads, &index)?;
    Ok(index)
}

/// Independent Gate 2 verifier: checks exact length match and byte-for-byte slice equality
/// for every `(offset, len)` entry against `reads`.
pub fn verify_packed_index(
    pool: &[u8],
    reads: &[Vec<u8>],
    index: &[(u32, u16)],
) -> Result<(), String> {
    if index.len() != reads.len() {
        return Err(format!(
            "index length {} != reads length {}",
            index.len(),
            reads.len()
        ));
    }
    for (i, (s, &(off, len))) in reads.iter().zip(index.iter()).enumerate() {
        let o = off as usize;
        let l = len as usize;
        if l != s.len() {
            return Err(format!("length mismatch at index {}: {} != {}", i, l, s.len()));
        }
        if o.checked_add(l).map_or(true, |end| end > pool.len()) {
            return Err(format!(
                "out-of-bounds slice at index {}: [{}..{}] vs pool len {}",
                i,
                o,
                o.saturating_add(l),
                pool.len()
            ));
        }
        if &pool[o..o + l] != s.as_slice() {
            return Err(format!("byte mismatch at index {} (off={}, len={})", i, o, l));
        }
    }
    Ok(())
}

fn rust_byte_literal(data: &[u8]) -> String {
    let mut out = String::with_capacity(data.len() + 16);
    out.push_str("b\"");
    for &b in data {
        match b {
            b'\\' => out.push_str("\\\\"),
            b'"' => out.push_str("\\\""),
            0x20..=0x7e => out.push(b as char),
            _ => {
                out.push_str(&format!("\\x{:02x}", b));
            }
        }
    }
    out.push('"');
    out
}

fn json_escape_bytes(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() + 2);
    out.push('"');
    for &b in bytes {
        match b {
            b'"' => out.push_str("\\\""),
            b'\\' => out.push_str("\\\\"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            0x20..=0x7e => out.push(b as char),
            _ => out.push_str(&format!("\\u{:04x}", b)),
        }
    }
    out.push('"');
    out
}

/// Emit self-contained zero-copy codegen or JSON manifest for `(pool, index)`.
pub fn emit_packed(
    fmt: PackFormat,
    prefix: &str,
    pool: &[u8],
    index: &[(u32, u16)],
    meta: &PackMeta<'_>,
) -> Result<String, String> {
    validate_prefix(prefix)?;
    let n = index.len();
    let savings_pct = if meta.raw_bytes == 0 {
        0.0
    } else {
        (1.0 - (pool.len() as f64) / (meta.raw_bytes as f64)) * 100.0
    };
    let pref_upper = prefix.to_ascii_uppercase();
    let pref_lower = prefix.to_ascii_lowercase();

    match fmt {
        PackFormat::Rust => {
            let is_utf8 = std::str::from_utf8(pool).is_ok();
            let mut s = String::new();
            s.push_str("// Auto-generated by scs-certify --pack rust\n");
            s.push_str(&format!(
                "// n={} (n_req={}), raw={} B -> pool={} B (-{:.2}%), LB={} ({}, gap={:.4}%)\n",
                n,
                meta.n_req,
                meta.raw_bytes,
                pool.len(),
                savings_pct,
                meta.lb,
                meta.lb_source,
                meta.gap_pct
            ));
            s.push_str(&format!("pub const {}_COUNT: usize = {};\n", pref_upper, n));
            s.push_str(&format!(
                "pub static {}_POOL: &[u8; {}] = {};\n",
                pref_upper,
                pool.len(),
                rust_byte_literal(pool)
            ));
            s.push_str(&format!("pub static {}_OFF: [u32; {}] = [\n", pref_upper, n));
            for chunk in index.chunks(12) {
                s.push_str("    ");
                for (k, &(off, _)) in chunk.iter().enumerate() {
                    if k > 0 {
                        s.push_str(", ");
                    }
                    s.push_str(&off.to_string());
                }
                s.push_str(",\n");
            }
            s.push_str("];\n");
            s.push_str(&format!("pub static {}_LEN: [u16; {}] = [\n", pref_upper, n));
            for chunk in index.chunks(16) {
                s.push_str("    ");
                for (k, &(_, len)) in chunk.iter().enumerate() {
                    if k > 0 {
                        s.push_str(", ");
                    }
                    s.push_str(&len.to_string());
                }
                s.push_str(",\n");
            }
            s.push_str("];\n\n");
            s.push_str(&format!(
                "#[inline]\npub fn {}_get_bytes(i: usize) -> &'static [u8] {{\n",
                pref_lower
            ));
            s.push_str(&format!(
                "    let off = {}_OFF[i] as usize;\n    let len = {}_LEN[i] as usize;\n    &{}_POOL[off..off + len]\n}}\n",
                pref_upper, pref_upper, pref_upper
            ));
            if is_utf8 {
                s.push_str(&format!(
                    "\n#[inline]\npub fn {}_get(i: usize) -> &'static str {{\n",
                    pref_lower
                ));
                s.push_str(&format!(
                    "    unsafe {{ core::str::from_utf8_unchecked({}_get_bytes(i)) }}\n}}\n",
                    pref_lower
                ));
            }
            Ok(s)
        }
        PackFormat::C => {
            let mut s = String::new();
            s.push_str("/* Auto-generated by scs-certify --pack c */\n");
            s.push_str(&format!(
                "/* n={} (n_req={}), raw={} B -> pool={} B (-{:.2}%), LB={} ({}, gap={:.4}%) */\n",
                n,
                meta.n_req,
                meta.raw_bytes,
                pool.len(),
                savings_pct,
                meta.lb,
                meta.lb_source,
                meta.gap_pct
            ));
            s.push_str("#include <stdint.h>\n#include <stddef.h>\n\n");
            s.push_str(&format!("#define {}_COUNT {}u\n", pref_upper, n));
            s.push_str(&format!(
                "#define {}_POOL_LEN {}u\n\n",
                pref_upper,
                pool.len()
            ));
            s.push_str(&format!(
                "static const uint8_t {}_POOL[{}] = {{\n",
                pref_upper,
                pool.len().max(1)
            ));
            if pool.is_empty() {
                s.push_str("    0x00,\n");
            } else {
                for chunk in pool.chunks(16) {
                    s.push_str("    ");
                    for (k, &b) in chunk.iter().enumerate() {
                        if k > 0 {
                            s.push_str(", ");
                        }
                        s.push_str(&format!("0x{:02x}", b));
                    }
                    s.push_str(",\n");
                }
            }
            s.push_str("};\n\n");
            s.push_str(&format!(
                "static const uint32_t {}_OFF[{}] = {{\n",
                pref_upper,
                n.max(1)
            ));
            if index.is_empty() {
                s.push_str("    0u,\n");
            } else {
                for chunk in index.chunks(12) {
                    s.push_str("    ");
                    for (k, &(off, _)) in chunk.iter().enumerate() {
                        if k > 0 {
                            s.push_str(", ");
                        }
                        s.push_str(&format!("{}u", off));
                    }
                    s.push_str(",\n");
                }
            }
            s.push_str("};\n");
            s.push_str(&format!(
                "static const uint16_t {}_LEN[{}] = {{\n",
                pref_upper,
                n.max(1)
            ));
            if index.is_empty() {
                s.push_str("    0u,\n");
            } else {
                for chunk in index.chunks(16) {
                    s.push_str("    ");
                    for (k, &(_, len)) in chunk.iter().enumerate() {
                        if k > 0 {
                            s.push_str(", ");
                        }
                        s.push_str(&format!("{}u", len));
                    }
                    s.push_str(",\n");
                }
            }
            s.push_str("};\n\n");
            s.push_str(&format!(
                "static inline const char *{}_get(size_t i, size_t *out_len) {{\n",
                pref_lower
            ));
            s.push_str(&format!(
                "    *out_len = {}_LEN[i];\n    return (const char *)(&{}_POOL[{}_OFF[i]]);\n}}\n",
                pref_upper, pref_upper, pref_upper
            ));
            Ok(s)
        }
        PackFormat::Ts => {
            if std::str::from_utf8(pool).is_err() {
                return Err("--pack ts requires valid UTF-8 input strings".to_string());
            }
            let mut s = String::new();
            s.push_str("// Auto-generated by scs-certify --pack ts\n");
            s.push_str(&format!(
                "// n={} (n_req={}), raw={} B -> pool={} B (-{:.2}%), LB={} ({}, gap={:.4}%)\n",
                n,
                meta.n_req,
                meta.raw_bytes,
                pool.len(),
                savings_pct,
                meta.lb,
                meta.lb_source,
                meta.gap_pct
            ));
            s.push_str(&format!(
                "export const {}_POOL: string = {};\n",
                pref_upper,
                json_escape_bytes(pool)
            ));
            s.push_str(&format!("export const {}_OFF = new Uint32Array([", pref_upper));
            for (k, &(off, _)) in index.iter().enumerate() {
                if k > 0 {
                    s.push(',');
                }
                s.push_str(&off.to_string());
            }
            s.push_str("]);\n");
            s.push_str(&format!("export const {}_LEN = new Uint16Array([", pref_upper));
            for (k, &(_, len)) in index.iter().enumerate() {
                if k > 0 {
                    s.push(',');
                }
                s.push_str(&len.to_string());
            }
            s.push_str("]);\n");
            s.push_str(&format!(
                "export function {}Get(i: number): string {{\n  const o = {}_OFF[i];\n  return {}_POOL.slice(o, o + {}_LEN[i]);\n}}\n",
                pref_lower, pref_upper, pref_upper, pref_upper
            ));
            Ok(s)
        }
        PackFormat::Json => {
            let mut idx_str = String::with_capacity(index.len() * 10);
            idx_str.push('[');
            for (k, &(off, len)) in index.iter().enumerate() {
                if k > 0 {
                    idx_str.push(',');
                }
                idx_str.push_str(&format!("[{},{}]", off, len));
            }
            idx_str.push(']');
            Ok(format!(
                "{{\"n_raw\":{},\"n_req\":{},\"raw_bytes\":{},\"pool_bytes\":{},\"savings_vs_raw_pct\":{:.2},\"lb\":{},\"lb_source\":\"{}\",\"gap_pct\":{:.6},\"certified_optimal\":{},\"winner\":\"{}\",\"ms\":{:.3},\"pool\":{},\"index\":{}}}\n",
                n,
                meta.n_req,
                meta.raw_bytes,
                pool.len(),
                savings_pct,
                meta.lb,
                meta.lb_source,
                meta.gap_pct,
                pool.len() == meta.lb,
                meta.winner,
                meta.ms,
                json_escape_bytes(pool),
                idx_str
            ))
        }
    }
}
