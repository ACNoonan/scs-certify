//! Zero-copy `(offset, len)` string-table packing and code generation (`--pack`).
//!
//! Given a certified superstring `pool` and original byte strings `reads`, builds a
//! compact parallel `(u32 offset, u16 len)` index in `O(|pool| + sum |s|)` worst-case
//! time via Aho-Corasick scanning, verifies 100% byte-for-byte round-trip extraction,
//! and emits self-contained zero-relocation bindings for Rust (`no_std`-compatible), C,
//! TypeScript, JavaScript, or JSON.

use std::collections::{HashMap, VecDeque};

const NONE: u32 = u32::MAX;

/// Output target for `--pack`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackFormat {
    Rust,
    C,
    Ts,
    Js,
    Json,
}

impl PackFormat {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "rust" | "rs" => Ok(Self::Rust),
            "c" | "h" => Ok(Self::C),
            "ts" | "typescript" => Ok(Self::Ts),
            "js" | "javascript" => Ok(Self::Js),
            "json" => Ok(Self::Json),
            other => Err(format!(
                "invalid --pack format '{}' (expected rust, c, ts, js, or json)",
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
    if total_len >= u32::MAX as usize {
        return Err(format!(
            "total unique pattern bytes {} exceeds u32 trie node limit",
            total_len
        ));
    }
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
    // Track visited nodes so each dict-link chain is traversed at most once overall,
    // guaranteeing strict O(|pool| + sum |s|) worst-case time even on nested patterns.
    let mut found_off: Vec<Option<u32>> = vec![None; uniq_patterns.len()];
    let mut visited = vec![false; n_nodes];
    let mut u = 0usize;
    for (pos, &b) in pool.iter().enumerate() {
        while u != 0 && step(&next, u, b).is_none() {
            u = fail[u] as usize;
        }
        u = step(&next, u, b).unwrap_or(0) as usize;
        let mut d = u;
        while d != 0 && !visited[d] {
            visited[d] = true;
            let tid = term[d];
            if tid != NONE {
                let plen = uniq_patterns[tid as usize].len();
                found_off[tid as usize] = Some((pos + 1 - plen) as u32);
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

/// Returns `Some(pool_str)` iff `pool` is valid UTF-8 AND every `(off, len)` slice
/// in `index` lies on valid UTF-8 character boundaries within `pool`.
fn validate_utf8_slices<'a>(pool: &'a [u8], index: &[(u32, u16)]) -> Option<&'a str> {
    let pool_str = std::str::from_utf8(pool).ok()?;
    for &(off, len) in index {
        let o = off as usize;
        let l = len as usize;
        let end = o.checked_add(l)?;
        if end > pool.len()
            || !pool_str.is_char_boundary(o)
            || !pool_str.is_char_boundary(end)
        {
            return None;
        }
    }
    Some(pool_str)
}

/// Map UTF-8 byte offsets/lengths in `index` to UTF-16 code-unit `(offset, len)` pairs
/// and return `(total_utf16_len, utf16_index)`.
fn build_utf16_index(
    pool_str: &str,
    index: &[(u32, u16)],
) -> Result<(u32, Vec<(u32, u16)>), String> {
    let mut byte_to_u16 = vec![0u32; pool_str.len() + 1];
    let mut u16_pos = 0u32;
    for (bi, ch) in pool_str.char_indices() {
        byte_to_u16[bi] = u16_pos;
        u16_pos = u16_pos
            .checked_add(ch.len_utf16() as u32)
            .ok_or_else(|| "UTF-16 pool length exceeds u32::MAX".to_string())?;
    }
    byte_to_u16[pool_str.len()] = u16_pos;

    let mut out = Vec::with_capacity(index.len());
    for &(off, len) in index {
        let o = byte_to_u16[off as usize];
        let end = byte_to_u16[off as usize + len as usize];
        // Every Unicode scalar value satisfies len_utf16 <= len_utf8, so end - o <= len <= u16::MAX.
        out.push((o, (end - o) as u16));
    }
    Ok((u16_pos, out))
}

fn json_escape_str(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn js_escape_str(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{2028}' => out.push_str("\\u2028"),
            '\u{2029}' => out.push_str("\\u2029"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn sanitize_comment(s: &str) -> String {
    s.replace(['\n', '\r'], " ").replace("*/", "* /")
}

fn finite_or_zero(x: f64) -> f64 {
    if x.is_finite() {
        x
    } else {
        0.0
    }
}

fn emit_ts_or_js(
    is_ts: bool,
    pref_upper: &str,
    pref_lower: &str,
    pool: &[u8],
    index: &[(u32, u16)],
    meta: &PackMeta<'_>,
    savings_pct: f64,
    gap_pct: f64,
) -> Result<String, String> {
    let n = index.len();
    let tag = if is_ts { "ts" } else { "js" };
    let mut s = String::new();
    s.push_str(&format!("// Auto-generated by scs-certify --pack {}\n", tag));
    s.push_str(&format!(
        "// n={} (n_req={}), raw={} B -> pool={} B (-{:.2}%), LB={} ({}, gap={:.4}%)\n",
        n,
        meta.n_req,
        meta.raw_bytes,
        pool.len(),
        savings_pct,
        meta.lb,
        sanitize_comment(meta.lb_source),
        gap_pct
    ));
    if is_ts {
        s.push_str(&format!("export const {}_COUNT: number = {};\n", pref_upper, n));
    } else {
        s.push_str(&format!("export const {}_COUNT = {};\n", pref_upper, n));
    }

    if let Some(pool_str) = validate_utf8_slices(pool, index) {
        let (_, u16_index) = build_utf16_index(pool_str, index)?;
        if is_ts {
            s.push_str(&format!(
                "export const {}_POOL: string = {};\n",
                pref_upper,
                js_escape_str(pool_str)
            ));
            s.push_str(&format!(
                "export const {}_OFF: Uint32Array = new Uint32Array([",
                pref_upper
            ));
        } else {
            s.push_str(&format!(
                "export const {}_POOL = {};\n",
                pref_upper,
                js_escape_str(pool_str)
            ));
            s.push_str(&format!(
                "export const {}_OFF = new Uint32Array([",
                pref_upper
            ));
        }
        for (k, &(off, _)) in u16_index.iter().enumerate() {
            if k > 0 {
                s.push(',');
            }
            s.push_str(&off.to_string());
        }
        s.push_str("]);\n");
        if is_ts {
            s.push_str(&format!(
                "export const {}_LEN: Uint16Array = new Uint16Array([",
                pref_upper
            ));
        } else {
            s.push_str(&format!(
                "export const {}_LEN = new Uint16Array([",
                pref_upper
            ));
        }
        for (k, &(_, len)) in u16_index.iter().enumerate() {
            if k > 0 {
                s.push(',');
            }
            s.push_str(&len.to_string());
        }
        s.push_str("]);\n");
        if is_ts {
            s.push_str(&format!(
                "export function {}Get(i: number): string {{\n  const o = {}_OFF[i] ?? 0;\n  return {}_POOL.slice(o, o + ({}_LEN[i] ?? 0));\n}}\n",
                pref_lower, pref_upper, pref_upper, pref_upper
            ));
        } else {
            s.push_str(&format!(
                "export function {}Get(i) {{\n  const o = {}_OFF[i];\n  return {}_POOL.slice(o, o + {}_LEN[i]);\n}}\n",
                pref_lower, pref_upper, pref_upper, pref_upper
            ));
        }
    } else {
        if is_ts {
            s.push_str(&format!(
                "export const {}_POOL: Uint8Array = new Uint8Array([",
                pref_upper
            ));
        } else {
            s.push_str(&format!(
                "export const {}_POOL = new Uint8Array([",
                pref_upper
            ));
        }
        for (k, &b) in pool.iter().enumerate() {
            if k > 0 {
                s.push(',');
            }
            s.push_str(&b.to_string());
        }
        s.push_str("]);\n");
        if is_ts {
            s.push_str(&format!(
                "export const {}_OFF: Uint32Array = new Uint32Array([",
                pref_upper
            ));
        } else {
            s.push_str(&format!(
                "export const {}_OFF = new Uint32Array([",
                pref_upper
            ));
        }
        for (k, &(off, _)) in index.iter().enumerate() {
            if k > 0 {
                s.push(',');
            }
            s.push_str(&off.to_string());
        }
        s.push_str("]);\n");
        if is_ts {
            s.push_str(&format!(
                "export const {}_LEN: Uint16Array = new Uint16Array([",
                pref_upper
            ));
        } else {
            s.push_str(&format!(
                "export const {}_LEN = new Uint16Array([",
                pref_upper
            ));
        }
        for (k, &(_, len)) in index.iter().enumerate() {
            if k > 0 {
                s.push(',');
            }
            s.push_str(&len.to_string());
        }
        s.push_str("]);\n");
        if is_ts {
            s.push_str(&format!(
                "export function {}Get(i: number): Uint8Array {{\n  const o = {}_OFF[i] ?? 0;\n  return {}_POOL.subarray(o, o + ({}_LEN[i] ?? 0));\n}}\n",
                pref_lower, pref_upper, pref_upper, pref_upper
            ));
        } else {
            s.push_str(&format!(
                "export function {}Get(i) {{\n  const o = {}_OFF[i];\n  return {}_POOL.subarray(o, o + {}_LEN[i]);\n}}\n",
                pref_lower, pref_upper, pref_upper, pref_upper
            ));
        }
    }
    Ok(s)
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
    let savings_pct = finite_or_zero(if meta.raw_bytes == 0 {
        0.0
    } else {
        (1.0 - (pool.len() as f64) / (meta.raw_bytes as f64)) * 100.0
    });
    let gap_pct = finite_or_zero(meta.gap_pct);
    let ms = finite_or_zero(meta.ms);
    let pref_upper = prefix.to_ascii_uppercase();
    let pref_lower = prefix.to_ascii_lowercase();

    match fmt {
        PackFormat::Rust => {
            let is_utf8 = validate_utf8_slices(pool, index).is_some();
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
                sanitize_comment(meta.lb_source),
                gap_pct
            ));
            s.push_str(&format!(
                "#[allow(non_upper_case_globals)]\npub const {}_COUNT: usize = {};\n",
                pref_upper, n
            ));
            s.push_str(&format!(
                "#[allow(non_upper_case_globals)]\npub static {}_POOL: [u8; {}] = *{};\n",
                pref_upper,
                pool.len(),
                rust_byte_literal(pool)
            ));
            s.push_str(&format!(
                "#[allow(non_upper_case_globals)]\npub static {}_OFF: [u32; {}] = [\n",
                pref_upper, n
            ));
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
            s.push_str(&format!(
                "#[allow(non_upper_case_globals)]\npub static {}_LEN: [u16; {}] = [\n",
                pref_upper, n
            ));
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
                "#[inline]\n#[allow(non_snake_case)]\npub fn {}_get_bytes(i: usize) -> &'static [u8] {{\n",
                pref_lower
            ));
            s.push_str(&format!(
                "    let off = {}_OFF[i] as usize;\n    let len = {}_LEN[i] as usize;\n    &{}_POOL[off..off + len]\n}}\n",
                pref_upper, pref_upper, pref_upper
            ));
            if is_utf8 {
                s.push_str(&format!(
                    "\n#[inline]\n#[allow(non_snake_case)]\npub fn {}_get(i: usize) -> &'static str {{\n",
                    pref_lower
                ));
                s.push_str(&format!(
                    "    unsafe {{ core::str::from_utf8_unchecked({}_get_bytes(i)) }}\n}}\n",
                    pref_lower
                ));
            } else {
                s.push_str(&format!(
                    "\n#[inline]\n#[allow(non_snake_case)]\npub fn {}_get(i: usize) -> &'static [u8] {{\n",
                    pref_lower
                ));
                s.push_str(&format!("    {}_get_bytes(i)\n}}\n", pref_lower));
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
                sanitize_comment(meta.lb_source),
                gap_pct
            ));
            s.push_str(&format!(
                "#ifndef {}_PACK_H\n#define {}_PACK_H\n\n",
                pref_upper, pref_upper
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
            s.push_str(&format!("\n#endif /* {}_PACK_H */\n", pref_upper));
            Ok(s)
        }
        PackFormat::Ts => emit_ts_or_js(
            true,
            &pref_upper,
            &pref_lower,
            pool,
            index,
            meta,
            savings_pct,
            gap_pct,
        ),
        PackFormat::Js => emit_ts_or_js(
            false,
            &pref_upper,
            &pref_lower,
            pool,
            index,
            meta,
            savings_pct,
            gap_pct,
        ),
        PackFormat::Json => {
            let mut idx_str = String::with_capacity(index.len() * 10 + 2);
            idx_str.push('[');
            for (k, &(off, len)) in index.iter().enumerate() {
                if k > 0 {
                    idx_str.push(',');
                }
                idx_str.push_str(&format!("[{},{}]", off, len));
            }
            idx_str.push(']');

            if let Some(pool_str) = validate_utf8_slices(pool, index) {
                let (u16_len, u16_index) = build_utf16_index(pool_str, index)?;
                let mut u16_str = String::with_capacity(u16_index.len() * 10 + 2);
                u16_str.push('[');
                for (k, &(off, len)) in u16_index.iter().enumerate() {
                    if k > 0 {
                        u16_str.push(',');
                    }
                    u16_str.push_str(&format!("[{},{}]", off, len));
                }
                u16_str.push(']');
                Ok(format!(
                    "{{\"n_raw\":{},\"n_req\":{},\"raw_bytes\":{},\"pool_bytes\":{},\"pool_utf16_len\":{},\"encoding\":\"utf-8\",\"savings_vs_raw_pct\":{:.2},\"lb\":{},\"lb_source\":{},\"gap_pct\":{:.6},\"certified_optimal\":{},\"winner\":{},\"ms\":{:.3},\"pool\":{},\"index\":{},\"index_utf16\":{}}}\n",
                    n,
                    meta.n_req,
                    meta.raw_bytes,
                    pool.len(),
                    u16_len,
                    savings_pct,
                    meta.lb,
                    json_escape_str(meta.lb_source),
                    gap_pct,
                    pool.len() == meta.lb,
                    json_escape_str(meta.winner),
                    ms,
                    json_escape_str(pool_str),
                    idx_str,
                    u16_str
                ))
            } else {
                let mut bytes_arr = String::with_capacity(pool.len() * 4 + 2);
                bytes_arr.push('[');
                for (k, &b) in pool.iter().enumerate() {
                    if k > 0 {
                        bytes_arr.push(',');
                    }
                    bytes_arr.push_str(&b.to_string());
                }
                bytes_arr.push(']');
                Ok(format!(
                    "{{\"n_raw\":{},\"n_req\":{},\"raw_bytes\":{},\"pool_bytes\":{},\"encoding\":\"bytes\",\"savings_vs_raw_pct\":{:.2},\"lb\":{},\"lb_source\":{},\"gap_pct\":{:.6},\"certified_optimal\":{},\"winner\":{},\"ms\":{:.3},\"pool\":null,\"pool_bytes_arr\":{},\"index\":{}}}\n",
                    n,
                    meta.n_req,
                    meta.raw_bytes,
                    pool.len(),
                    savings_pct,
                    meta.lb,
                    json_escape_str(meta.lb_source),
                    gap_pct,
                    pool.len() == meta.lb,
                    json_escape_str(meta.winner),
                    ms,
                    bytes_arr,
                    idx_str
                ))
            }
        }
    }
}
