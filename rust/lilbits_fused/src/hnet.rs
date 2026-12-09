//! Space-patched H-Net (`lilbits.models.space_hnet.SpaceHNet`): three GDN stacks chained.
//!
//! ```text
//! byte -> emb -> ENCODER stack (d_outer) = h
//!      -> on a patch boundary: up(rms(h)) -> MAIN stack (d_main) -> zd = down(rms(z))   (once per patch)
//!      -> y = zd + res(h) -> DECODER stack (d_outer) -> rms -> head -> logits
//! ```
//!
//! Norm gains are folded into up / down / head by `lilbits.inference.fused_hnet.export`. Boundaries follow
//! `space_hnet.boundaries`: a byte is space-like unless it is an ASCII letter / digit or a UTF-8 continuation;
//! align 0 ("end") steps the main stack on the first space-like byte after a word, align 1 ("start") on the byte
//! after it; a step is forced every max_patch bytes after the last one. Prefill runs each stack on whole blocks of
//! bytes (the main stack on the block's boundary rows only). Batch 1, one thread.
//!
//! Optional `pool` (SpaceHNet patch_pool): the main input at a boundary is up(rms(h + pool(mean of the previous
//! patch's h))). The running sum and count of the current patch's h are carried after zd (zd_len floats).
//!
//! Optional latent thinking (SpaceHNet think): after the session's first ASSISTANT byte (2), the main stack takes
//! `think_k` extra steps whose inputs are think(rms(z)) + think_emb on its own last output z; the ASSISTANT byte and
//! the bytes after it read down(rms(last thought)) until the next boundary. The last main output and a done flag are
//! carried after the pool sums. think_k is set at runtime (0 = off).

use super::*;

/// Exact-key word n-gram memory (lilbits.models.ngram): sorted key hashes with their ids, embeddings (row 0 = none),
/// the projection to the main width and the gate (its RMSNorm gain folded in), and the hash multipliers.
#[repr(C)]
pub struct NgramC {
    k1: *const i64,
    id1: *const i64,
    n1: i64,
    e1: *const f32,
    k2: *const i64,
    id2: *const i64,
    n2: i64,
    e2: *const f32,
    d_emb: i32,
    /// (d_main, 2 d_emb) row-major
    proj: *const f32,
    gate_w: *const f32,
    gate_b: f32,
    /// 64 per-position multipliers and the pair multiplier
    mult: *const i64,
    pair: i64,
}

pub struct NgramV<'a> {
    k1: &'a [i64],
    id1: &'a [i64],
    e1: &'a [f32],
    k2: &'a [i64],
    id2: &'a [i64],
    e2: &'a [f32],
    de: usize,
    proj: &'a [f32],
    gate_w: &'a [f32],
    gate_b: f32,
    mult: &'a [i64],
    pair: i64,
}

impl NgramV<'_> {
    fn lookup(keys: &[i64], ids: &[i64], h: i64) -> usize {
        match keys.binary_search(&h) {
            Ok(i) => ids[i] as usize,
            Err(_) => 0,
        }
    }

    /// (unigram id, bigram id) for the words before a patch: w_{-1} = p1, w_{-2} = p2 (0 = no word)
    fn ids(&self, p2: i64, p1: i64) -> (usize, usize) {
        let u = if p1 != 0 { Self::lookup(self.k1, self.id1, p1) } else { 0 };
        let pair = p2.wrapping_mul(self.pair).wrapping_add(p1).wrapping_add(1);
        let b = if p1 != 0 && p2 != 0 { Self::lookup(self.k2, self.id2, pair) } else { 0 };
        (u, b)
    }

    /// x (d_main) += sigmoid(gate . rms(x) + b) * proj [e1[u]; e2[b]]
    fn apply(&self, x: &mut [f32], u: usize, b: usize, eps: f32) {
        let de = self.de;
        let (e1, e2) = (&self.e1[u * de..(u + 1) * de], &self.e2[b * de..(b + 1) * de]);
        let dm = self.gate_w.len();
        let ss: f32 = x[..dm].iter().map(|v| v * v).sum();
        let r = 1.0 / (ss / dm as f32 + eps).sqrt();
        let g: f32 = self.gate_w.iter().zip(&x[..dm]).map(|(w, v)| w * v).sum::<f32>() * r + self.gate_b;
        let g = 1.0 / (1.0 + (-g).exp());
        for (j, xj) in x[..dm].iter_mut().enumerate() {
            let row = &self.proj[j * 2 * de..(j + 1) * 2 * de];
            let mut acc = 0f32;
            for k in 0..de {
                acc += row[k] * e1[k] + row[de + k] * e2[k];
            }
            *xj += g * acc;
        }
    }
}

#[repr(C)]
pub struct HModel {
    enc: Model,
    main: Model,
    dec: Model,
    up: Mat,
    down: Mat,
    res: Mat,
    align: i32,
    max_patch: i32,
    /// rows 0 = none
    pool: Mat,
    /// rows 0 = none
    think: Mat,
    think_emb: *const f32,
    think_k: i32,
    /// halt head on rms(thought) (n_think's gain folded in), null = none: stop after the first thought with logit > 0
    halt_w: *const f32,
    halt_b: f32,
    /// threads for the main stack (and its projections); the per-byte stacks stay on 1 unless outer_threads
    threads: i32,
    outer_threads: i32,
    /// main_delay 1: bytes of patch p read the main output of patch p - 1 (delay_start before the first); null = 0
    delay_start: *const f32,
    /// prefill: split each block's rows into this many ranges, one thread each (`stack_ranges`); <= 1 = off
    ranges: i32,
    /// word n-gram memory, null = none
    ngram: *const NgramC,
}

impl Mat {
    pub(crate) fn none() -> Mat {
        Mat { rows: 0, cols: 0, cpad: 0, fmt: 0, w: core::ptr::null(), s: core::ptr::null(), rpad: 0 }
    }
}

impl HModel {
    pub fn set_delay_start(&mut self, start: *const f32) {
        self.delay_start = start;
    }

    pub fn set_threads(&mut self, main: i32, outer: i32) {
        self.threads = main.max(1);
        self.outer_threads = outer.max(1);
    }

    pub fn set_ngram(&mut self, ng: *const NgramC) {
        self.ngram = ng;
    }

    pub fn set_ranges(&mut self, n: i32) {
        self.ranges = n.max(1);
    }

    pub fn set_think_k(&mut self, k: i32) {
        self.think_k = k.max(0);
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        enc: Model,
        main: Model,
        dec: Model,
        up: Mat,
        down: Mat,
        res: Mat,
        align: i32,
        max_patch: i32,
        pool: Option<Mat>,
        think: Option<(Mat, *const f32)>,
        halt: Option<(*const f32, f32)>,
    ) -> Self {
        HModel {
            enc,
            main,
            dec,
            up,
            down,
            res,
            align,
            max_patch,
            pool: pool.unwrap_or(Mat::none()),
            think: think.as_ref().map(|t| Mat { ..t.0 }).unwrap_or(Mat::none()),
            think_emb: think.map(|t| t.1).unwrap_or(core::ptr::null()),
            think_k: 0,
            halt_w: halt.map(|h| h.0).unwrap_or(core::ptr::null()),
            halt_b: halt.map(|h| h.1).unwrap_or(0.0),
            threads: 1,
            outer_threads: 1,
            delay_start: core::ptr::null(),
            ranges: 1,
            ngram: core::ptr::null(),
        }
    }
}

pub struct HModelV<'a> {
    pub enc: ModelV<'a>,
    pub main: ModelV<'a>,
    pub dec: ModelV<'a>,
    pub up: MatV<'a>,
    pub down: MatV<'a>,
    pub res: MatV<'a>,
    pub align: i32,
    pub max_patch: usize,
    pub pool: Option<MatV<'a>>,
    /// (think matrix, think_emb (main d), thought steps)
    pub think: Option<(MatV<'a>, &'a [f32], usize)>,
    pub halt: Option<(&'a [f32], f32)>,
    pub nth: usize,
    pub nth_outer: usize,
    pub delay_start: Option<&'a [f32]>,
    pub nr: usize,
    pub ngram: Option<NgramV<'a>>,
}

/// Layers-only view: emb / head of `m` are not read (the encoder's are used).
unsafe fn view_stack<'a>(m: &'a Model, emb: MatV<'a>, head: MatV<'a>) -> ModelV<'a> {
    ModelV {
        d: m.d as usize,
        dp: m.dpad as usize,
        h: m.h as usize,
        dh: m.dh as usize,
        hid: m.hid as usize,
        hp: m.hpad as usize,
        vocab: m.vocab as usize,
        eps: m.eps,
        emb,
        head,
        layers: unsafe { view_layers(m) },
        ck: m.conv_k.max(1) as usize,
    }
}

unsafe fn view<'a>(m: &'a HModel) -> HModelV<'a> {
    let enc = unsafe { view_model(&m.enc) };
    let (emb, head) = (enc.emb, enc.head);
    HModelV {
        main: unsafe { view_stack(&m.main, emb, head) },
        dec: unsafe { view_stack(&m.dec, emb, head) },
        enc,
        up: unsafe { view_mat(&m.up) },
        down: unsafe { view_mat(&m.down) },
        res: unsafe { view_mat(&m.res) },
        align: m.align,
        max_patch: m.max_patch.max(0) as usize,
        pool: if m.pool.rows > 0 { Some(unsafe { view_mat(&m.pool) }) } else { None },
        think: if m.think.rows > 0 {
            Some((unsafe { view_mat(&m.think) }, unsafe { core::slice::from_raw_parts(m.think_emb, m.main.d as usize) },
                  m.think_k.max(0) as usize))
        } else {
            None
        },
        nth: (m.threads.max(1) as usize).min(m.main.h.max(1) as usize),
        delay_start: if m.delay_start.is_null() {
            None
        } else {
            Some(unsafe { core::slice::from_raw_parts(m.delay_start, m.enc.d as usize) })
        },
        nth_outer: (m.outer_threads.max(1) as usize).min(m.enc.h.max(1) as usize),
        nr: m.ranges.max(1) as usize,
        ngram: if m.ngram.is_null() {
            None
        } else {
            let g = unsafe { &*m.ngram };
            let dm = m.main.d as usize;
            unsafe {
                Some(NgramV {
                    k1: core::slice::from_raw_parts(g.k1, g.n1 as usize),
                    id1: core::slice::from_raw_parts(g.id1, g.n1 as usize),
                    e1: core::slice::from_raw_parts(g.e1, (g.n1 as usize + 1) * g.d_emb as usize),
                    k2: core::slice::from_raw_parts(g.k2, g.n2 as usize),
                    id2: core::slice::from_raw_parts(g.id2, g.n2 as usize),
                    e2: core::slice::from_raw_parts(g.e2, (g.n2 as usize + 1) * g.d_emb as usize),
                    de: g.d_emb as usize,
                    proj: core::slice::from_raw_parts(g.proj, dm * 2 * g.d_emb as usize),
                    gate_w: core::slice::from_raw_parts(g.gate_w, dm),
                    gate_b: g.gate_b,
                    mult: core::slice::from_raw_parts(g.mult, 64),
                    pair: g.pair,
                })
            }
        },
        halt: if m.halt_w.is_null() {
            None
        } else {
            Some((unsafe { core::slice::from_raw_parts(m.halt_w, m.main.d as usize) }, m.halt_b))
        },
    }
}

/// Floats carried in `zd`: the current patch's down row (enc dpad), then with pool the running h sum (dpad) and count.
pub fn hnet_zd_len(m: &HModelV) -> usize {
    let mut n = m.enc.dp;
    if m.pool.is_some() {
        n += m.enc.dp + 1;
    }
    if m.think.is_some() {
        n += m.main.dp + 1; // last main output, thought-done flag
    }
    if m.delay_start.is_some() {
        n += m.enc.dp + 1; // the latest patch's main output, waiting for the next patch; has-one flag
    }
    if m.ngram.is_some() {
        n += 8; // n-gram word state: current word hash, its core length, the two previous words (i64 bit patterns)
    }
    n
}

fn get_i64(z: &[f32], i: usize) -> i64 {
    ((z[2 * i].to_bits() as u64) | ((z[2 * i + 1].to_bits() as u64) << 32)) as i64
}

fn put_i64(z: &mut [f32], i: usize, v: i64) {
    z[2 * i] = f32::from_bits(v as u64 as u32);
    z[2 * i + 1] = f32::from_bits(((v as u64) >> 32) as u32);
}

pub fn hnet_state_len(m: &HModelV) -> usize {
    state_len(&m.enc) + state_len(&m.main) + state_len(&m.dec)
}

fn rest_len(m: &ModelV, bt: usize) -> usize {
    work_len(m, bt) - bt * m.dp
}

pub fn hnet_work_len(m: &HModelV, bt: usize) -> usize {
    let (po, pm) = (m.enc.dp, m.main.dp);
    let rest = rest_len(&m.enc, bt).max(rest_len(&m.dec, bt));
    // h | y | zd rows | enc/dec rest | norm rows (outer) | main residual | main rest | norm rows (main)
    3 * bt * po + rest + bt * po + bt * pm + rest_len(&m.main, bt) + bt * pm + 64
}

fn spacelike(b: i32) -> bool {
    let alnum = (48..=57).contains(&b) || (65..=90).contains(&b) || (97..=122).contains(&b);
    !(alnum || (0x80..0xC0).contains(&b))
}

/// Boundary state carried between calls: [previous byte space-like (-1 none / 0 / 1), the one before, bytes since
/// the last boundary].
fn is_boundary(m: &HModelV, byte: i32, bst: &mut [i32; 3]) -> bool {
    let sp = spacelike(byte) as i32;
    let mut b = if bst[0] < 0 {
        true
    } else if m.align == 0 {
        sp == 1 && bst[0] == 0
    } else {
        bst[0] == 1 && bst[1] != 1
    };
    if !b && m.max_patch > 0 && bst[2] + 1 >= m.max_patch as i32 {
        b = true;
    }
    bst[1] = bst[0];
    bst[0] = sp;
    bst[2] = if b { 0 } else { bst[2] + 1 };
    b
}

pub struct HRun<'a> {
    pub toks: &'a [i32],
    pub state: &'a mut [f32],
    /// the current patch's down(rms(z)) row (d_outer padded), carried between calls
    pub zd: &'a mut [f32],
    pub bst: &'a mut [i32; 3],
    pub logits: &'a mut [f32],
    pub all_logits: bool,
    pub work: &'a mut [f32],
    pub bt: usize,
    /// filled with the number of main-stack steps taken
    pub main_steps: usize,
}

/// Ranges for a range-parallel stack over `rows` rows: at least 16 rows per range, None = use stack_impl.
fn ranges_for(m: &HModelV, rows: usize) -> Option<usize> {
    let nr = m.nr.min(rows / 16);
    (nr > 1).then_some(nr)
}

#[inline(always)]
fn hnet_impl<S: Simd>(simd: S, m: &HModelV, r: &mut HRun) {
    let (e, mn, dc) = (&m.enc, &m.main, &m.dec);
    let (d, po, dm, pm, v, eps) = (e.d, e.dp, mn.d, mn.dp, e.vocab, e.eps);
    let bt_max = r.bt;
    // per-byte stacks: threads only for prefill blocks; a single decode byte is too little work for a pool hand-off
    // (outer threads made decode ~10% slower at every main thread count on a 13900KF)
    let nto = if bt_max == 1 { 1 } else { m.nth_outer };
    let (se, rest) = r.state.split_at_mut(state_len(e));
    let (sm, sd) = rest.split_at_mut(state_len(mn));
    let w = &mut *r.work;
    let (hb, w) = w.split_at_mut(bt_max * po);
    let (yb, w) = w.split_at_mut(bt_max * po);
    let (zb, w) = w.split_at_mut(bt_max * po);
    let (rest_o, w) = w.split_at_mut(rest_len(e, bt_max).max(rest_len(dc, bt_max)));
    let (no, w) = w.split_at_mut(bt_max * po);
    let (xm, w) = w.split_at_mut(bt_max * pm);
    let (rest_m, w) = w.split_at_mut(rest_len(mn, bt_max));
    let (nm, _) = w.split_at_mut(bt_max * pm);
    let (zd_row, rest_zd) = r.zd.split_at_mut(po);
    let (pacc, rest_zd) = rest_zd.split_at_mut(if m.pool.is_some() { po + 1 } else { 0 });
    let (tacc, rest_zd) = rest_zd.split_at_mut(if m.think.is_some() { pm + 1 } else { 0 });
    let (dacc, ngz) = rest_zd.split_at_mut(if m.delay_start.is_some() { po + 1 } else { 0 });
    let mut ng_ids: Vec<(usize, usize)> = Vec::new();
    let tt = r.toks.len();
    let mut rows = Vec::with_capacity(bt_max);
    let mut t0 = 0;
    while t0 < tt {
        let mut bt = (tt - t0).min(bt_max);
        // thinking: end the block at the session's first ASSISTANT byte, think, then go on
        let mut think_now = false;
        if let Some((_, _, k)) = m.think {
            if k > 0 && tacc[pm] == 0.0 {
                if let Some(j) = r.toks[t0..t0 + bt].iter().position(|&b| b == 2) {
                    bt = j + 1;
                    think_now = true;
                }
            }
        }
        // encoder over the block
        for t in 0..bt {
            get_row(&e.emb, r.toks[t0 + t] as usize, &mut hb[t * po..(t + 1) * po]);
        }
        if let Some(nr) = ranges_for(m, bt) {
            stack_ranges(simd, e, &mut hb[..bt * po], bt, se, nr);
        } else {
            stack_impl(simd, e, hb, rest_o, bt_max, bt, se, nto);
        }
        // main stack on the block's boundary rows
        rows.clear();
        ng_ids.clear();
        for t in 0..bt {
            let b = is_boundary(m, r.toks[t0 + t], r.bst);
            if let Some(ng) = &m.ngram {
                // word state: at a boundary the current word is complete; then this byte joins the next word
                let (mut cur, mut pos, mut p1, mut p2) = (get_i64(ngz, 0), get_i64(ngz, 1), get_i64(ngz, 2), get_i64(ngz, 3));
                if b {
                    p2 = p1;
                    p1 = cur;
                    cur = 0;
                    pos = 0;
                    ng_ids.push(ng.ids(p2, p1));
                }
                let byte = r.toks[t0 + t];
                let core = (48..=57).contains(&byte) || (65..=90).contains(&byte) || (97..=122).contains(&byte)
                    || (0x80..0xC0).contains(&byte);
                if core {
                    cur = cur.wrapping_add(((byte as i64) + 1).wrapping_mul(ng.mult[(pos as usize).min(63)]));
                    pos += 1;
                }
                put_i64(ngz, 0, cur);
                put_i64(ngz, 1, pos);
                put_i64(ngz, 2, p1);
                put_i64(ngz, 3, p2);
            }
            if m.pool.is_some() {
                // pacc = [sum of h over the current patch (po) | count]; at a boundary its mean goes to row nb of yb
                let (sum, cnt) = pacc.split_at_mut(po);
                if b {
                    let row = &mut yb[rows.len() * po..(rows.len() + 1) * po];
                    let k = if cnt[0] > 0.0 { 1.0 / cnt[0] } else { 0.0 };
                    for (y, s) in row[..d].iter_mut().zip(&sum[..d]) {
                        *y = s * k;
                    }
                    sum[..d].copy_from_slice(&hb[t * po..t * po + d]);
                    cnt[0] = 1.0;
                } else {
                    for (s, h) in sum[..d].iter_mut().zip(&hb[t * po..t * po + d]) {
                        *s += h;
                    }
                    cnt[0] += 1.0;
                }
            }
            if b {
                rows.push(t);
            }
        }
        let nb = rows.len();
        if nb > 0 {
            if let Some(pool) = &m.pool {
                // zb = pool(previous patch means); then the main input row is rms(h + zb)
                let inp = MatIn {
                    x: yb,
                    ldx: po,
                    t: nb,
                    cols: d,
                };
                matmul(simd, pool, inp, zb, po, false, m.nth);
                for (i, &t) in rows.iter().enumerate() {
                    for (z, h) in zb[i * po..i * po + d].iter_mut().zip(&hb[t * po..t * po + d]) {
                        *z += h;
                    }
                    rms(&zb[i * po..(i + 1) * po], &mut no[i * po..(i + 1) * po], d, eps);
                }
            } else {
                for (i, &t) in rows.iter().enumerate() {
                    rms(&hb[t * po..(t + 1) * po], &mut no[i * po..(i + 1) * po], d, eps);
                }
            }
            let inp = MatIn {
                x: no,
                ldx: po,
                t: nb,
                cols: d,
            };
            matmul(simd, &m.up, inp, xm, pm, false, m.nth);
            if let Some(ng) = &m.ngram {
                for (i, &(u, b)) in ng_ids.iter().enumerate() {
                    ng.apply(&mut xm[i * pm..(i + 1) * pm], u, b, mn.eps);
                }
            }
            if nb == 1 && m.nth > 1 {
                stack_step_lockstep(simd, mn, &mut xm[..pm], sm, m.nth); // one pool hand-off for the stack
            } else if let Some(nr) = ranges_for(m, nb) {
                stack_ranges(simd, mn, &mut xm[..nb * pm], nb, sm, nr);
            } else {
                stack_impl(simd, mn, xm, rest_m, bt_max, nb, sm, m.nth);
            }
            for i in 0..nb {
                rms(&xm[i * pm..(i + 1) * pm], &mut nm[i * pm..(i + 1) * pm], dm, eps);
            }
            let inp = MatIn {
                x: nm,
                ldx: pm,
                t: nb,
                cols: dm,
            };
            matmul(simd, &m.down, inp, zb, po, false, m.nth);
            r.main_steps += nb;
            if m.think.is_some() {
                tacc[..dm].copy_from_slice(&xm[(nb - 1) * pm..(nb - 1) * pm + dm]);
            }
        }
        if think_now {
            // K main steps on the main stack's own output; the last thought's down row goes to no[..po]
            let (tm, emb, k) = m.think.as_ref().unwrap();
            let mut used = 0usize;
            // the halt head first looks at the marker patch's own output: > 0 = answer without thinking
            let think_at_all = match m.halt {
                Some((hw, hb)) => {
                    rms(&tacc[..pm], &mut nm[..pm], dm, eps);
                    hw.iter().zip(&nm[..dm]).map(|(a, b)| a * b).sum::<f32>() + hb <= 0.0
                }
                None => true,
            };
            for _ in 0..if think_at_all { *k } else { 0 } {
                rms(&tacc[..pm], &mut nm[..pm], dm, eps);
                let inp = MatIn {
                    x: nm,
                    ldx: pm,
                    t: 1,
                    cols: dm,
                };
                matmul(simd, tm, inp, xm, pm, false, m.nth);
                for (x, e) in xm[..dm].iter_mut().zip(emb.iter()) {
                    *x += e;
                }
                stack_impl(simd, mn, xm, rest_m, bt_max, 1, sm, m.nth);
                tacc[..dm].copy_from_slice(&xm[..dm]);
                used += 1;
                if let Some((hw, hb)) = m.halt {
                    rms(&tacc[..pm], &mut nm[..pm], dm, eps);
                    let logit: f32 = hw.iter().zip(&nm[..dm]).map(|(a, b)| a * b).sum::<f32>() + hb;
                    if logit > 0.0 {
                        break;
                    }
                }
            }
            rms(&tacc[..pm], &mut nm[..pm], dm, eps);
            let inp = MatIn {
                x: nm,
                ldx: pm,
                t: 1,
                cols: dm,
            };
            matmul(simd, &m.down, inp, no, po, false, m.nth);
            r.main_steps += used;
            tacc[pm] = 1.0 + used as f32; // > 0: thought; the count read back by the caller
        }
        // decoder input: y = zd(patch of the byte) + res(h)
        let inp = MatIn {
            x: hb,
            ldx: po,
            t: bt,
            cols: d,
        };
        matmul(simd, &m.res, inp, yb, po, false, nto);
        let mut next = 0;
        for t in 0..bt {
            if next < nb && rows[next] == t {
                if let Some(start) = m.delay_start {
                    // delayed: this patch reads the previous patch's main output (the start vector before any)
                    if next > 0 {
                        zd_row[..d].copy_from_slice(&zb[(next - 1) * po..(next - 1) * po + d]);
                    } else if dacc[po] > 0.0 {
                        zd_row[..d].copy_from_slice(&dacc[..d]);
                    } else {
                        zd_row[..d].copy_from_slice(start);
                    }
                } else {
                    zd_row[..d].copy_from_slice(&zb[next * po..next * po + d]);
                }
                next += 1;
            }
            if think_now && t == bt - 1 {
                zd_row[..d].copy_from_slice(&no[..d]);
            }
            for (y, z) in yb[t * po..t * po + d].iter_mut().zip(&zd_row[..d]) {
                *y += z;
            }
        }
        if m.delay_start.is_some() && nb > 0 {
            dacc[..d].copy_from_slice(&zb[(nb - 1) * po..(nb - 1) * po + d]);
            dacc[po] = 1.0;
        }
        if let Some(nr) = ranges_for(m, bt) {
            stack_ranges(simd, dc, &mut yb[..bt * po], bt, sd, nr);
        } else {
            stack_impl(simd, dc, yb, rest_o, bt_max, bt, sd, nto);
        }
        if r.all_logits {
            for t in 0..bt {
                rms(&yb[t * po..(t + 1) * po], &mut no[t * po..(t + 1) * po], d, eps);
            }
            let inp = MatIn {
                x: no,
                ldx: po,
                t: bt,
                cols: d,
            };
            matmul(simd, &e.head, inp, &mut r.logits[t0 * v..], v, false, nto);
        } else if t0 + bt == tt {
            rms(&yb[(bt - 1) * po..bt * po], &mut no[..po], d, eps);
            let inp = MatIn {
                x: no,
                ldx: po,
                t: 1,
                cols: d,
            };
            matmul(simd, &e.head, inp, &mut r.logits[..v], v, false, nto);
        }
        t0 += bt;
    }
}

pub fn hnet_forward_safe(level: Level, m: &HModelV, r: &mut HRun) {
    dispatch!(level, simd => hnet_impl(simd, m, r));
}

// ---------------------------------------------------------------------------------------------------------------
// C ABI
// ---------------------------------------------------------------------------------------------------------------

/// # Safety
/// `m` must come from `lilbits.inference.fused_hnet` (FusedHNet builds it).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hnet_work_floats(m: *const HModel, bt: i32) -> i64 {
    let mv = unsafe { view(&*m) };
    hnet_work_len(&mv, bt.max(1) as usize) as i64
}

/// main_delay 1: set the start vector (enc d floats; null = no delay).
///
/// # Safety
/// As `hnet_work_floats`; start must outlive the model.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hnet_set_delay(m: *mut HModel, start: *const f32) {
    unsafe { (*m).set_delay_start(start) };
}

/// Threads for the main stack and for the per-byte stacks.
///
/// # Safety
/// As `hnet_work_floats`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hnet_set_threads(m: *mut HModel, main: i32, outer: i32) {
    unsafe { (*m).set_threads(main, outer) };
}

/// Set the number of thought steps (0 = no thinking).
///
/// # Safety
/// As `hnet_work_floats`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hnet_set_think(m: *mut HModel, k: i32) {
    unsafe { (*m).set_think_k(k) };
}

/// Prefill ranges (one thread each, `stack_ranges`); <= 1 = off.
///
/// # Safety
/// As `hnet_work_floats`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hnet_set_ranges(m: *mut HModel, n: i32) {
    unsafe { (*m).set_ranges(n) };
}

/// Word n-gram memory (null = none); call before sizing zd (hnet_zd_floats grows by 8).
///
/// # Safety
/// As `hnet_work_floats`; `ng` and every array it points to outlive the model's use.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hnet_set_ngram(m: *mut HModel, ng: *const NgramC) {
    unsafe { (*m).set_ngram(ng) };
}

/// # Safety
/// As `hnet_work_floats`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hnet_zd_floats(m: *const HModel) -> i64 {
    let mv = unsafe { view(&*m) };
    hnet_zd_len(&mv) as i64
}

/// # Safety
/// As `hnet_work_floats`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hnet_state_floats(m: *const HModel) -> i64 {
    let mv = unsafe { view(&*m) };
    hnet_state_len(&mv) as i64
}

/// Run t bytes from the carried state. Returns the number of main-stack steps taken.
///
/// # Safety
/// toks[t], state[hnet_state_floats], zd[hnet_zd_floats], bst[3], logits[(all ? t : 1) * vocab], work[hnet_work_floats(bt)].
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn hnet_forward(
    m: *const HModel,
    toks: *const i32,
    t: i32,
    state: *mut f32,
    zd: *mut f32,
    bst: *mut i32,
    logits: *mut f32,
    all_logits: i32,
    work: *mut f32,
    bt: i32,
) -> i64 {
    let mv = unsafe { view(&*m) };
    let (t, bt) = (t.max(0) as usize, bt.max(1) as usize);
    let nl = if all_logits != 0 {
        t * mv.enc.vocab
    } else {
        mv.enc.vocab
    };
    let mut r = unsafe {
        HRun {
            toks: core::slice::from_raw_parts(toks, t),
            state: core::slice::from_raw_parts_mut(state, hnet_state_len(&mv)),
            zd: core::slice::from_raw_parts_mut(zd, hnet_zd_len(&mv)),
            bst: &mut *(bst as *mut [i32; 3]),
            logits: core::slice::from_raw_parts_mut(logits, nl),
            all_logits: all_logits != 0,
            work: core::slice::from_raw_parts_mut(work, hnet_work_len(&mv, bt)),
            bt,
            main_steps: 0,
        }
    };
    hnet_forward_safe(isa::level(isa::current()), &mv, &mut r);
    r.main_steps as i64
}

/// Greedy decode: feed `first`, write the argmax to out[0], feed it back, ... (n one-byte steps, like `generate`).
/// Returns main-stack steps.
///
/// # Safety
/// As `hnet_forward` with bt = 1; out[n].
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn hnet_generate(
    m: *const HModel,
    first: i32,
    n: i32,
    state: *mut f32,
    zd: *mut f32,
    bst: *mut i32,
    logits: *mut f32,
    work: *mut f32,
    out: *mut i32,
) -> i64 {
    let mv = unsafe { view(&*m) };
    let level = isa::level(isa::current());
    let (state, zd, bst, logits, work, out) = unsafe {
        (
            core::slice::from_raw_parts_mut(state, hnet_state_len(&mv)),
            core::slice::from_raw_parts_mut(zd, hnet_zd_len(&mv)),
            &mut *(bst as *mut [i32; 3]),
            core::slice::from_raw_parts_mut(logits, mv.enc.vocab),
            core::slice::from_raw_parts_mut(work, hnet_work_len(&mv, 1)),
            core::slice::from_raw_parts_mut(out, n.max(0) as usize),
        )
    };
    let mut steps = 0;
    let mut tok = [first];
    for o in out.iter_mut() {
        let mut r = HRun {
            toks: &tok,
            state: &mut *state,
            zd: &mut *zd,
            bst: &mut *bst,
            logits: &mut *logits,
            all_logits: false,
            work: &mut *work,
            bt: 1,
            main_steps: 0,
        };
        hnet_forward_safe(level, &mv, &mut r);
        steps += r.main_steps;
        let best = logits
            .iter()
            .enumerate()
            .fold(0, |b, (j, &x)| if x > logits[b] { j } else { b });
        *o = best as i32;
        tok[0] = best as i32;
    }
    steps as i64
}

// ---------------------------------------------------------------------------------------------------------------
// Pipelined greedy decode for main_delay 1: the main stack runs on its own thread (and pool) one patch behind, while
// this thread runs the per-byte encoder, decoder and head. Bytes of patch p read patch p - 1's main output, which
// the main thread computed while patch p - 1's bytes were decoded, so the two overlap.
// ---------------------------------------------------------------------------------------------------------------

struct Mailbox {
    req: core::cell::UnsafeCell<Vec<f32>>,
    res: core::cell::UnsafeCell<Vec<f32>>,
    posted: core::sync::atomic::AtomicUsize,
    done: core::sync::atomic::AtomicUsize,
    stop: core::sync::atomic::AtomicBool,
}
// Safety: `req` is written by the byte thread only when every posted request is done (the main thread no longer
// reads it) and read by the main thread only between seeing `posted` grow and publishing `done`; `res` is written by
// the main thread before publishing `done` and read by the byte thread only after seeing it.
unsafe impl Sync for Mailbox {}

#[inline(always)]
fn spin_until(f: impl Fn() -> bool) {
    let mut i = 0u32;
    while !f() {
        i = i.wrapping_add(1);
        if i % 64 == 0 {
            std::thread::yield_now();
        } else {
            core::hint::spin_loop();
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn generate_pipelined_impl<S: Simd>(
    simd: S,
    m: &HModelV,
    first: i32,
    out: &mut [i32],
    state: &mut [f32],
    zd: &mut [f32],
    bst: &mut [i32; 3],
    logits: &mut [f32],
) -> usize {
    use core::sync::atomic::Ordering::*;
    let (e, mn, dc) = (&m.enc, &m.main, &m.dec);
    let (d, po, dm, pm, v, eps) = (e.d, e.dp, mn.d, mn.dp, e.vocab, e.eps);
    let start = m.delay_start.expect("pipelined decode needs main_delay 1");
    let (se, rest) = state.split_at_mut(state_len(e));
    let (sm, sd) = rest.split_at_mut(state_len(mn));
    let (zd_row, rest_zd) = zd.split_at_mut(po);
    let (pacc, rest_zd) = rest_zd.split_at_mut(if m.pool.is_some() { po + 1 } else { 0 });
    let (_tacc, dacc) = rest_zd.split_at_mut(if m.think.is_some() { pm + 1 } else { 0 });
    let mb = Mailbox {
        req: core::cell::UnsafeCell::new(vec![0f32; po]),
        res: core::cell::UnsafeCell::new(vec![0f32; po]),
        posted: core::sync::atomic::AtomicUsize::new(0),
        done: core::sync::atomic::AtomicUsize::new(0),
        stop: core::sync::atomic::AtomicBool::new(false),
    };
    let mut steps = 0usize;
    std::thread::scope(|sc| {
        let mbr = &mb;
        // the main thread: rms -> up -> main stack -> rms -> down, one patch per request
        sc.spawn(move || {
            simd.vectorize(
                #[inline(always)]
                || {
                    let mut no = vec![0f32; po];
                    let mut xm = vec![0f32; pm];
                    let mut nm = vec![0f32; pm];
                    let mut seen = 0usize;
                    loop {
                        spin_until(|| mbr.posted.load(Acquire) > seen || mbr.stop.load(Acquire));
                        if mbr.posted.load(Acquire) == seen {
                            return;
                        }
                        let req = unsafe { &*mbr.req.get() };
                        rms(&req[..po], &mut no, d, eps);
                        matmul(simd, &m.up, MatIn { x: &no, ldx: po, t: 1, cols: d }, &mut xm, pm, false, m.nth);
                        stack_step_lockstep(simd, mn, &mut xm, sm, m.nth);
                        rms(&xm, &mut nm, dm, eps);
                        let res = unsafe { &mut *mbr.res.get() };
                        matmul(simd, &m.down, MatIn { x: &nm, ldx: pm, t: 1, cols: dm }, res, po, false, m.nth);
                        seen += 1;
                        mbr.done.store(seen, Release);
                    }
                },
            )
        });
        simd.vectorize(
            #[inline(always)]
            || {
                let mut hb = vec![0f32; po];
                let mut yb = vec![0f32; po];
                let mut no = vec![0f32; po];
                let mut inrow = vec![0f32; po];
                let mut mean = vec![0f32; po];
                let mut pz = vec![0f32; po];
                let mut rest_o = vec![0f32; rest_len(e, 1).max(rest_len(dc, 1))];
                let mut tok = first;
                for o in out.iter_mut() {
                    get_row(&e.emb, tok as usize, &mut hb);
                    stack_impl(simd, e, &mut hb, &mut rest_o, 1, 1, se, 1);
                    let b = is_boundary(m, tok, bst);
                    if b {
                        inrow.copy_from_slice(&hb);
                        if let Some(pool) = &m.pool {
                            let (sum, cnt) = pacc.split_at_mut(po);
                            let k = if cnt[0] > 0.0 { 1.0 / cnt[0] } else { 0.0 };
                            for (y, s) in mean[..d].iter_mut().zip(&sum[..d]) {
                                *y = s * k;
                            }
                            matmul(simd, pool, MatIn { x: &mean, ldx: po, t: 1, cols: d }, &mut pz, po, false, 1);
                            for (x, z) in inrow[..d].iter_mut().zip(&pz[..d]) {
                                *x += z;
                            }
                            sum[..d].copy_from_slice(&hb[..d]);
                            cnt[0] = 1.0;
                        }
                        // this patch reads the previous patch's main output: wait for it (or the carried / start one)
                        let posted = mbr.posted.load(Relaxed);
                        if posted > 0 {
                            spin_until(|| mbr.done.load(Acquire) == posted);
                            zd_row[..d].copy_from_slice(&unsafe { &*mbr.res.get() }[..d]);
                        } else if dacc[po] > 0.0 {
                            zd_row[..d].copy_from_slice(&dacc[..d]);
                        } else {
                            zd_row[..d].copy_from_slice(start);
                        }
                        // post this patch's main step; it runs while this patch's bytes are decoded
                        unsafe { (&mut *mbr.req.get())[..].copy_from_slice(&inrow) };
                        mbr.posted.store(posted + 1, Release);
                        steps += 1;
                    } else if m.pool.is_some() {
                        let (sum, cnt) = pacc.split_at_mut(po);
                        for (s, h) in sum[..d].iter_mut().zip(&hb[..d]) {
                            *s += h;
                        }
                        cnt[0] += 1.0;
                    }
                    matmul(simd, &m.res, MatIn { x: &hb, ldx: po, t: 1, cols: d }, &mut yb, po, false, 1);
                    for (y, z) in yb[..d].iter_mut().zip(&zd_row[..d]) {
                        *y += z;
                    }
                    stack_impl(simd, dc, &mut yb, &mut rest_o, 1, 1, sd, 1);
                    rms(&yb, &mut no, d, eps);
                    matmul(simd, &e.head, MatIn { x: &no, ldx: po, t: 1, cols: d }, &mut logits[..v], v, false, 1);
                    let best = logits[..v].iter().enumerate().fold(0, |b, (j, &x)| if x > logits[b] { j } else { b });
                    *o = best as i32;
                    tok = best as i32;
                }
                // carry the last posted patch's output for the next call (the next patch reads it)
                let posted = mbr.posted.load(Relaxed);
                if posted > 0 {
                    spin_until(|| mbr.done.load(Acquire) == posted);
                    dacc[..d].copy_from_slice(&unsafe { &*mbr.res.get() }[..d]);
                    dacc[po] = 1.0;
                }
                mbr.stop.store(true, Release);
            },
        );
    });
    steps
}

/// Greedy decode like `hnet_generate`, pipelined (main_delay 1 only): the main stack on its own thread(s).
///
/// # Safety
/// As `hnet_generate`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn hnet_generate_pipelined(
    m: *const HModel,
    first: i32,
    n: i32,
    state: *mut f32,
    zd: *mut f32,
    bst: *mut i32,
    logits: *mut f32,
    out: *mut i32,
) -> i64 {
    let mv = unsafe { view(&*m) };
    if mv.delay_start.is_none() {
        return -1;
    }
    let level = isa::level(isa::current());
    let (state, zd, bst, logits, out) = unsafe {
        (
            core::slice::from_raw_parts_mut(state, hnet_state_len(&mv)),
            core::slice::from_raw_parts_mut(zd, hnet_zd_len(&mv)),
            &mut *(bst as *mut [i32; 3]),
            core::slice::from_raw_parts_mut(logits, mv.enc.vocab),
            core::slice::from_raw_parts_mut(out, n.max(0) as usize),
        )
    };
    let steps = dispatch!(level, simd => generate_pipelined_impl(simd, &mv, first, out, state, zd, bst, logits));
    steps as i64
}
