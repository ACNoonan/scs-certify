//! The substring trie `V`: every distinct substring of the input, with O(1)
//! `pref`, `suf`, append and prepend transitions.

pub const NONE: u32 = u32::MAX;

pub struct Vocab {
    pub alpha: Vec<u8>,       // sorted distinct alphabet symbols (byte values)
    pub buf: Vec<u8>,         // flat concatenation of required strings (mapped to 0..alpha.len())
    pub off: Vec<u32>,        // start offset in buf for each vid
    pub len: Vec<u32>,        // length of vid
    pub pref: Vec<u32>,       // pref(s) = s[..|s|-1]
    pub suf: Vec<u32>,        // suf(s)  = s[1..]
    pub first_ch: Vec<u8>,    // first symbol (0..alpha.len())
    pub last_ch: Vec<u8>,     // last symbol (0..alpha.len())
    pub is_req: Vec<bool>,    // whether vid is a required string
    pub max_len: usize,
    // Transitions: flat table if alpha.len() <= 16, else per-node small Vec
    pub use_flat: bool,
    pub flat_next: Vec<u32>,
    pub sparse_next: Vec<Vec<(u8, u32)>>,
    pub flat_prev: Vec<u32>,
    pub sparse_prev: Vec<Vec<(u8, u32)>>,
    pub left_mask: Vec<u16>,
    pub right_mask: Vec<u16>,
}

impl Vocab {
    pub fn build(required: &[Vec<u8>]) -> Self {
        let mut present = [false; 256];
        for s in required {
            for &b in s {
                present[b as usize] = true;
            }
        }
        let mut alpha = Vec::new();
        let mut byte_to_sym = [255u8; 256];
        for b in 0..256 {
            if present[b] {
                byte_to_sym[b] = alpha.len() as u8;
                alpha.push(b as u8);
            }
        }
        let a_sz = alpha.len();
        let use_flat = a_sz <= 16;

        let mut buf = Vec::new();
        let mut req_spans = Vec::with_capacity(required.len());
        let mut max_len = 0usize;
        for s in required {
            let start = buf.len() as u32;
            for &b in s {
                buf.push(byte_to_sym[b as usize]);
            }
            req_spans.push((start, s.len() as u32));
            if s.len() > max_len {
                max_len = s.len();
            }
        }

        // Initialize vid 0 = ""
        let mut v = Vocab {
            alpha,
            buf,
            off: vec![0],
            len: vec![0],
            pref: vec![0],
            suf: vec![0],
            first_ch: vec![0],
            last_ch: vec![0],
            is_req: vec![false],
            max_len,
            use_flat,
            flat_next: if use_flat { vec![NONE; a_sz] } else { Vec::new() },
            sparse_next: if use_flat { Vec::new() } else { vec![Vec::new()] },
            flat_prev: Vec::new(),
            sparse_prev: Vec::new(),
            left_mask: Vec::new(),
            right_mask: Vec::new(),
        };

        // Insert every substring of every required string into trie
        for &(s_off, s_len) in &req_spans {
            let s_off_u = s_off as usize;
            let s_len_u = s_len as usize;
            for i in 0..s_len_u {
                let mut cur = 0u32;
                let fch = v.buf[s_off_u + i];
                for j in i..s_len_u {
                    let ch = v.buf[s_off_u + j];
                    let nxt = v.step(cur, ch);
                    if nxt != NONE {
                        cur = nxt;
                    } else {
                        let new_id = v.len.len() as u32;
                        v.set_step(cur, ch, new_id);
                        v.off.push((s_off_u + i) as u32);
                        v.len.push((j - i + 1) as u32);
                        v.pref.push(cur);
                        v.suf.push(0);
                        v.first_ch.push(fch);
                        v.last_ch.push(ch);
                        v.is_req.push(false);
                        if v.use_flat {
                            v.flat_next.resize(v.len.len() * a_sz, NONE);
                        } else {
                            v.sparse_next.push(Vec::new());
                        }
                        cur = new_id;
                    }
                }
                if i == 0 {
                    v.is_req[cur as usize] = true;
                }
            }
        }

        // Compute suf[vid] in increasing length order: suf[w] = step(suf[pref[w]], last_ch[w])
        let n_v = v.len.len();
        let mut by_len: Vec<Vec<u32>> = vec![Vec::new(); max_len + 1];
        for vid in 1..n_v {
            by_len[v.len[vid] as usize].push(vid as u32);
        }
        for &vid in &by_len[1] {
            v.suf[vid as usize] = 0;
        }
        for l in 2..=max_len {
            for &vid in &by_len[l] {
                let p = v.pref[vid as usize];
                let sp = v.suf[p as usize];
                let lc = v.last_ch[vid as usize];
                let s_id = v.step(sp, lc);
                debug_assert!(s_id != NONE);
                v.suf[vid as usize] = s_id;
            }
        }

        // Build left_step: left_step(suf[vid], first_ch[vid]) = vid, plus left_mask / right_mask
        if v.use_flat {
            v.flat_prev = vec![NONE; n_v * a_sz];
            v.left_mask = vec![0u16; n_v];
            v.right_mask = vec![0u16; n_v];
            for vid in 1..n_v {
                let s_id = v.suf[vid] as usize;
                let fc = v.first_ch[vid] as usize;
                v.flat_prev[s_id * a_sz + fc] = vid as u32;
                v.left_mask[s_id] |= 1u16 << fc;
                let p_id = v.pref[vid] as usize;
                let lc = v.last_ch[vid] as usize;
                v.right_mask[p_id] |= 1u16 << lc;
            }
        } else {
            v.sparse_prev = vec![Vec::new(); n_v];
            for vid in 1..n_v {
                let s_id = v.suf[vid] as usize;
                let fc = v.first_ch[vid];
                v.sparse_prev[s_id].push((fc, vid as u32));
            }
        }

        v
    }

    #[inline]
    pub fn size(&self) -> usize {
        self.len.len()
    }

    #[inline]
    pub fn slice(&self, vid: u32) -> &[u8] {
        let o = self.off[vid as usize] as usize;
        let l = self.len[vid as usize] as usize;
        &self.buf[o..o + l]
    }

    #[inline]
    pub fn step(&self, vid: u32, sym: u8) -> u32 {
        if self.use_flat {
            self.flat_next[vid as usize * self.alpha.len() + sym as usize]
        } else {
            for &(c, nxt) in &self.sparse_next[vid as usize] {
                if c == sym {
                    return nxt;
                }
            }
            NONE
        }
    }

    #[inline]
    pub fn left_step(&self, vid: u32, sym: u8) -> u32 {
        if self.use_flat {
            self.flat_prev[vid as usize * self.alpha.len() + sym as usize]
        } else {
            for &(c, nxt) in &self.sparse_prev[vid as usize] {
                if c == sym {
                    return nxt;
                }
            }
            NONE
        }
    }

    #[inline]
    pub fn set_step(&mut self, vid: u32, sym: u8, dst: u32) {
        if self.use_flat {
            let a_sz = self.alpha.len();
            self.flat_next[vid as usize * a_sz + sym as usize] = dst;
        } else {
            self.sparse_next[vid as usize].push((sym, dst));
        }
    }

    pub fn lookup_periodic(&self, prim: &[u8], start: i64, end: i64) -> u32 {
        if end <= start {
            return 0;
        }
        let p = prim.len() as i64;
        let mut cur = 0u32;
        for i in start..end {
            let ch = prim[i.rem_euclid(p) as usize];
            cur = self.step(cur, ch);
            if cur == NONE {
                return NONE;
            }
        }
        cur
    }
}
