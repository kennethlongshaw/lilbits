//! Decode-step microbenchmark: one Grassmann block vs one GDN block at the same width, batch 1, W8A8 linears.
//!
//! Both blocks use the same int8 matvec (per-row weight scales, per-token activation scale, i32 accumulation), so
//! the comparison is between the two mixers' work, not between kernels. Each block is pre-norm mixer + SwiGLU (8/3 d),
//! as in models/space_hnet.py (GrassmannBlock, StatefulBlock with conv 4).
//!
//! GDN step: q k v o (4 d x d), a / b rows (2 H x d), depthwise conv 4 on q|k|v, per head the gated delta rule on a
//! D x D state (read pass S^T k, S^T q; rank-1 write), RMSNorm, silu gate.
//! Grassmann step (mixers/grassmann.py, fused, per-offset): z = W_red x (r x d), the ring buffer of the last 16 z,
//! for each offset D the component of z_{t-D} orthogonal to z_t scaled by 1 / (|p| n), u_D (x) z_t as one m r^2
//! vector, g = A (d x m r^2, the antisymmetric expansion of the per-offset W_plu) times it, gate alpha =
//! sigmoid(W_gate [x; g]) (d x 2d), out = alpha x + (1 - alpha) g.
//!
//! Run: RUSTFLAGS="-C target-cpu=native" cargo run --release --bin grass_bench

use std::hint::black_box;
use std::time::Instant;

struct Lin {
    w: Vec<i8>,
    s: Vec<f32>,
    rows: usize,
    cols: usize,
}

impl Lin {
    fn new(rows: usize, cols: usize, seed: &mut u64) -> Lin {
        let w = (0..rows * cols).map(|_| (rnd(seed) * 127.0) as i8).collect();
        Lin { w, s: vec![1.0 / (127.0 * (cols as f32).sqrt()); rows], rows, cols }
    }
    fn bytes(&self) -> usize {
        self.w.len() + 4 * self.s.len()
    }
}

fn rnd(seed: &mut u64) -> f32 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
}

/// y = W x with x quantized per token to int8 (scratch xq).
fn mv(l: &Lin, x: &[f32], xq: &mut Vec<i8>, y: &mut [f32]) {
    let amax = x.iter().fold(0f32, |a, &v| a.max(v.abs())).max(1e-8);
    let inv = 127.0 / amax;
    xq.clear();
    xq.extend(x.iter().map(|&v| (v * inv).round() as i8));
    let xs = amax / 127.0;
    for (r, yr) in y.iter_mut().enumerate().take(l.rows) {
        let row = &l.w[r * l.cols..(r + 1) * l.cols];
        let mut acc = 0i32;
        for (a, b) in row.iter().zip(xq.iter()) {
            acc += (*a as i32) * (*b as i32);
        }
        *yr = acc as f32 * l.s[r] * xs;
    }
}

fn rms(x: &[f32], y: &mut [f32]) {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let k = 1.0 / (ms + 1e-6).sqrt();
    for (a, b) in y.iter_mut().zip(x) {
        *a = b * k;
    }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

struct Mlp {
    up: Lin,
    gate: Lin,
    down: Lin,
    h1: Vec<f32>,
    h2: Vec<f32>,
}

impl Mlp {
    fn new(d: usize, seed: &mut u64) -> Mlp {
        let h = (d * 8 / 3) / 8 * 8;
        Mlp { up: Lin::new(h, d, seed), gate: Lin::new(h, d, seed), down: Lin::new(d, h, seed), h1: vec![0.0; h], h2: vec![0.0; h] }
    }
    fn step(&mut self, n: &[f32], xq: &mut Vec<i8>, out: &mut [f32]) {
        mv(&self.up, n, xq, &mut self.h1);
        mv(&self.gate, n, xq, &mut self.h2);
        for (a, b) in self.h1.iter_mut().zip(&self.h2) {
            *a = silu(*b) * *a;
        }
        mv(&self.down, &self.h1.clone(), xq, out);
    }
    fn bytes(&self) -> usize {
        self.up.bytes() + self.gate.bytes() + self.down.bytes()
    }
}

struct Gdn {
    d: usize,
    h: usize,
    dh: usize,
    qkv: Lin,
    o: Lin,
    ab: Lin,
    conv: Vec<f32>,
    hist: Vec<f32>,
    s: Vec<f32>,
    mlp: Mlp,
    buf: Vec<f32>,
}

impl Gdn {
    fn new(d: usize, h: usize, seed: &mut u64) -> Gdn {
        let dh = d / h;
        Gdn {
            d,
            h,
            dh,
            qkv: Lin::new(4 * d, d, seed), // q k v + output gate
            o: Lin::new(d, d, seed),
            ab: Lin::new(2 * h, d, seed),
            conv: (0..4 * 3 * d).map(|_| rnd(seed) * 0.5).collect(),
            hist: vec![0.0; 3 * 3 * d],
            s: vec![0.0; h * dh * dh],
            mlp: Mlp::new(d, seed),
            buf: vec![0.0; 16 * d],
        }
    }
    fn state_bytes(&self) -> usize {
        4 * (self.s.len() + self.hist.len())
    }
    fn weight_bytes(&self) -> usize {
        self.qkv.bytes() + self.o.bytes() + self.ab.bytes() + 4 * self.conv.len() + self.mlp.bytes()
    }
    fn step(&mut self, x: &mut [f32], xq: &mut Vec<i8>) {
        let (d, dh) = (self.d, self.dh);
        let (n, rest) = self.buf.split_at_mut(d);
        let (p, rest) = rest.split_at_mut(4 * d);
        let (ab, rest) = rest.split_at_mut(2 * self.h);
        let (o, rest) = rest.split_at_mut(d);
        let (sc, _) = rest.split_at_mut(3 * dh);
        rms(x, n);
        mv(&self.qkv, n, xq, p);
        mv(&self.ab, n, xq, ab);
        // causal conv 4 on q|k|v, history = last 3 inputs
        for c in 0..3 * d {
            let cur = p[c];
            let mut y = self.conv[3 * 3 * d + c] * cur;
            for j in 0..3 {
                y += self.conv[j * 3 * d + c] * self.hist[j * 3 * d + c];
            }
            self.hist[c] = self.hist[3 * d + c];
            self.hist[3 * d + c] = self.hist[6 * d + c];
            self.hist[6 * d + c] = cur;
            p[c] = silu(y);
        }
        for hh in 0..self.h {
            let (q, k, v) = (&p[hh * dh..(hh + 1) * dh], &p[d + hh * dh..d + (hh + 1) * dh], &p[2 * d + hh * dh..2 * d + (hh + 1) * dh]);
            let sh = &mut self.s[hh * dh * dh..(hh + 1) * dh * dh];
            let (u, wv) = sc.split_at_mut(dh);
            let wv = &mut wv[..dh];
            let beta = 1.0 / (1.0 + (-ab[2 * hh + 1]).exp());
            let decay = (-(1.0 + ab[2 * hh].exp()).ln()).exp();
            u.fill(0.0);
            wv.fill(0.0);
            let mut kq = 0f32;
            for (i, row) in sh.chunks_exact(dh).enumerate() {
                let (ki, qi) = (k[i], q[i]);
                kq += ki * qi;
                for ((uj, wj), &sj) in u.iter_mut().zip(wv.iter_mut()).zip(row) {
                    *uj += sj * ki;
                    *wj += sj * qi;
                }
            }
            for j in 0..dh {
                u[j] = (v[j] - decay * u[j]) * beta;
                o[hh * dh + j] = decay * wv[j] + kq * u[j];
            }
            for (i, row) in sh.chunks_exact_mut(dh).enumerate() {
                let ki = k[i];
                for (sj, &uj) in row.iter_mut().zip(u.iter()) {
                    *sj = decay * *sj + ki * uj;
                }
            }
        }
        for j in 0..d {
            o[j] *= silu(p[3 * d + j]);
        }
        let mut y = vec![0f32; d];
        mv(&self.o, o, xq, &mut y);
        for j in 0..d {
            x[j] += y[j];
        }
        rms(x, n);
        self.mlp.step(n, xq, &mut y);
        for j in 0..d {
            x[j] += y[j];
        }
    }
}

const OFFS: [usize; 6] = [1, 2, 4, 8, 12, 16];

struct Grass {
    d: usize,
    r: usize,
    red: Lin,
    a: Lin, // d x (m r^2)
    gate: Lin,
    ring: Vec<f32>, // 16 x r
    pos: usize,
    seen: usize,
    mlp: Mlp,
    uz: Vec<f32>,
    compact: bool,
}

impl Grass {
    fn new(d: usize, r: usize, compact: bool, seed: &mut u64) -> Grass {
        let cols = if compact { r * (r - 1) / 2 } else { r * r };
        Grass {
            compact,
            d,
            r,
            red: Lin::new(r, d, seed),
            a: Lin::new(d, OFFS.len() * cols, seed),
            gate: Lin::new(d, 2 * d, seed),
            ring: vec![0.0; 16 * r],
            pos: 0,
            seen: 0,
            mlp: Mlp::new(d, seed),
            uz: vec![0.0; OFFS.len() * cols],
        }
    }
    fn state_bytes(&self) -> usize {
        4 * self.ring.len() + 16
    }
    fn weight_bytes(&self) -> usize {
        self.red.bytes() + self.a.bytes() + self.gate.bytes() + self.mlp.bytes()
    }
    fn step(&mut self, x: &mut [f32], xq: &mut Vec<i8>) {
        let (d, r) = (self.d, self.r);
        let mut n = vec![0f32; d];
        rms(x, &mut n);
        let mut z = vec![0f32; r];
        mv(&self.red, &n, xq, &mut z);
        let zz: f32 = z.iter().map(|v| v * v).sum::<f32>().max(1e-12);
        let zn = zz.sqrt();
        let valid = OFFS.iter().filter(|&&o| o <= self.seen).count().max(1) as f32;
        let mut w = vec![0f32; r];
        let cols = if self.compact { r * (r - 1) / 2 } else { r * r };
        for (m, &off) in OFFS.iter().enumerate() {
            let blk = &mut self.uz[m * cols..(m + 1) * cols];
            if off > self.seen {
                blk.fill(0.0);
                continue;
            }
            let slot = (self.pos + 16 - off) % 16;
            let other = &self.ring[slot * r..(slot + 1) * r];
            let proj: f32 = other.iter().zip(&z).map(|(a, b)| a * b).sum::<f32>() / zz;
            let mut wn = 0f32;
            let mut on = 0f32;
            for i in 0..r {
                w[i] = other[i] - proj * z[i];
                wn += w[i] * w[i];
                on += other[i] * other[i];
            }
            let pn = wn.sqrt() * zn;
            let floor = (1e-3 * on.sqrt() * zn).max(1e-6);
            let c = 1.0 / valid / pn.max(floor);
            if self.compact {
                // the Plücker minors p_ij = u_i z_j - u_j z_i, i < j (W_plu applied directly, C = r(r-1)/2 columns)
                let mut k = 0;
                for i in 0..r {
                    for j in i + 1..r {
                        blk[k] = c * (w[i] * z[j] - w[j] * z[i]);
                        k += 1;
                    }
                }
            } else {
                for i in 0..r {
                    let ui = w[i] * c;
                    for j in 0..r {
                        blk[i * r + j] = ui * z[j];
                    }
                }
            }
        }
        self.ring[self.pos * r..(self.pos + 1) * r].copy_from_slice(&z);
        self.pos = (self.pos + 1) % 16;
        self.seen += 1;
        let mut g = vec![0f32; d];
        mv(&self.a, &self.uz.clone(), xq, &mut g);
        let mut cat = n.clone();
        cat.extend_from_slice(&g);
        let mut al = vec![0f32; d];
        mv(&self.gate, &cat, xq, &mut al);
        for j in 0..d {
            let a = 1.0 / (1.0 + (-al[j]).exp());
            // block: h + (mix(n) - n), mix = a n + (1 - a) g
            x[j] += (a - 1.0) * n[j] + (1.0 - a) * g[j];
        }
        let mut y = vec![0f32; d];
        rms(x, &mut n);
        self.mlp.step(&n, xq, &mut y);
        for j in 0..d {
            x[j] += y[j];
        }
    }
}

fn time<F: FnMut()>(mut f: F, n: usize) -> f64 {
    for _ in 0..200 {
        f();
    }
    let mut best = f64::MAX;
    for _ in 0..5 {
        let t = Instant::now();
        for _ in 0..n {
            f();
        }
        best = best.min(t.elapsed().as_secs_f64() / n as f64);
    }
    best * 1e6
}

fn main() {
    let mut seed = 0x9E3779B97F4A7C15u64;
    let mut xq = Vec::with_capacity(4096);
    println!("{:>5} {:>4} | {:>8} {:>8} {:>8} {:>6} | {:>7} {:>7} | {:>8} {:>8}", "d", "D", "GDN us", "Grs r^2", "Grs C",
             "C/GDN", "GDN KB", "Grs KB", "GDN st", "Grs st");
    for &(d, h) in &[(128usize, 4usize), (256, 4), (320, 5), (384, 6)] {
        let mut g = Gdn::new(d, h, &mut seed);
        let mut m = Grass::new(d, 10, false, &mut seed);
        let mut mc = Grass::new(d, 10, true, &mut seed);
        let mut x: Vec<f32> = (0..d).map(|_| rnd(&mut seed)).collect();
        let mut x2 = x.clone();
        let mut x3 = x.clone();
        let tg = time(|| { g.step(&mut x, &mut xq); for v in x.iter_mut() { *v = v.clamp(-4.0, 4.0); } black_box(&x); }, 2000);
        let tm = time(|| { m.step(&mut x2, &mut xq); for v in x2.iter_mut() { *v = v.clamp(-4.0, 4.0); } black_box(&x2); }, 2000);
        let tc = time(|| { mc.step(&mut x3, &mut xq); for v in x3.iter_mut() { *v = v.clamp(-4.0, 4.0); } black_box(&x3); }, 2000);
        println!("{:>5} {:>4} | {:>8.2} {:>8.2} {:>8.2} {:>6.2} | {:>7.0} {:>7.0} | {:>6.1}KB {:>6.2}KB", d, d / h, tg, tm, tc, tc / tg,
                 g.weight_bytes() as f64 / 1024.0, mc.weight_bytes() as f64 / 1024.0,
                 g.state_bytes() as f64 / 1024.0, mc.state_bytes() as f64 / 1024.0);
    }
}
