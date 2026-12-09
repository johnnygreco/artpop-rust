//! Reproducible random streams for algorithm profile `rust-v1`.
//!
//! A request supplies one 64-bit master seed as 16 hexadecimal digits. Each
//! stochastic stage draws from its own ChaCha8 stream whose 256-bit key is
//! `SHA-256("artpop-rust/rng/v1" | seed | stage | keys...)`. Adding a band,
//! a component, or another stage therefore never perturbs an existing stream.
//!
//! Uniform, normal, and Poisson variates are implemented here rather than
//! taken from a distribution crate so that their algorithms are frozen with
//! the profile version:
//! - uniform: top 53 bits of a `u64`, scaled to `[0, 1)`;
//! - normal: Marsaglia polar method, second variate cached;
//! - Poisson: multiplication method for `lambda < 10`, Hörmann's PTRS
//!   transformed rejection for `lambda >= 10` (no platform substitutions).
//!
//! Bulk draws are split into fixed blocks of [`BLOCK`] elements with one
//! stream per block ([`par_blocks`]), so they parallelize deterministically.

use crate::error::{Error, Result};
#[cfg(not(target_arch = "aarch64"))]
use rand_chacha::ChaCha8Rng;
#[cfg(not(target_arch = "aarch64"))]
use rand_chacha::rand_core::{Rng, SeedableRng};
use sha2::{Digest, Sha256};

pub const RNG_ALGORITHM: &str = "chacha8-sha256-streams-v1";
pub const UNIFORM_ALGORITHM: &str = "u64-top53-v1";
pub const NORMAL_ALGORITHM: &str = "marsaglia-polar-v1";
pub const POISSON_ALGORITHM: &str = "mult-lt10-ptrs-ge10-v1";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Seed(pub u64);

impl Seed {
    /// Parse the contract's fixed-width representation: exactly 16 hex digits.
    pub fn parse(text: &str, path: &str) -> Result<Seed> {
        if text.len() != 16 || !text.chars().all(|c| c.is_ascii_hexdigit()) {
            return Err(Error::invalid(path, "Seed must be exactly 16 hexadecimal digits, e.g. \"000000000000002a\".")
                .with_details(serde_json::json!({ "received": text })));
        }
        u64::from_str_radix(text, 16)
            .map(Seed)
            .map_err(|_| Error::invalid(path, "Seed is not valid hexadecimal."))
    }

    pub fn to_hex(self) -> String {
        format!("{:016x}", self.0)
    }

    /// Derive an independent stream for a stage and a list of stable keys.
    pub fn stream(self, stage: &str, keys: &[&str]) -> Stream {
        let mut h = Sha256::new();
        h.update(b"artpop-rust/rng/v1\0");
        h.update(self.0.to_le_bytes());
        h.update(stage.as_bytes());
        for k in keys {
            h.update(b"\0");
            h.update(k.as_bytes());
        }
        let digest = h.finalize();
        let mut key = [0u8; 32];
        key.copy_from_slice(&digest);
        #[cfg(target_arch = "aarch64")]
        let rng = NeonChaCha8::from_seed(key);
        #[cfg(not(target_arch = "aarch64"))]
        let rng = ChaCha8Rng::from_seed(key);
        Stream { rng, cached_normal: None }
    }
}

/// 4-block parallel ARM64 NEON ChaCha8 generator, bit-for-bit identical to
/// `rand_chacha::ChaCha8Rng::from_seed(key)` (which falls back to scalar
/// `ppv-lite86::generic` on aarch64).
#[cfg(target_arch = "aarch64")]
struct NeonChaCha8 {
    key: [u32; 8],
    counter: u64,
    buf: [u64; 32],
    idx: usize,
}

#[cfg(target_arch = "aarch64")]
impl NeonChaCha8 {
    #[inline]
    fn from_seed(seed: [u8; 32]) -> NeonChaCha8 {
        let mut key = [0u32; 8];
        for i in 0..8 {
            key[i] = u32::from_le_bytes([seed[4 * i], seed[4 * i + 1], seed[4 * i + 2], seed[4 * i + 3]]);
        }
        NeonChaCha8 { key, counter: 0, buf: [0u64; 32], idx: 32 }
    }

    #[inline(always)]
    fn next_u64(&mut self) -> u64 {
        if self.idx >= 32 {
            self.refill4();
        }
        let v = self.buf[self.idx];
        self.idx += 1;
        v
    }

    #[inline(never)]
    fn refill4(&mut self) {
        // SAFETY: NEON is mandatory on all aarch64 targets.
        unsafe { self.refill4_neon() };
        self.idx = 0;
    }

    #[inline(always)]
    unsafe fn refill4_neon(&mut self) {
        use std::arch::aarch64::*;
        const C0: u32 = 0x6170_7865;
        const C1: u32 = 0x3320_646e;
        const C2: u32 = 0x7962_2d32;
        const C3: u32 = 0x6b20_6574;

        unsafe {
            let rot8_tbl = vld1q_u8([3u8, 0, 1, 2, 7, 4, 5, 6, 11, 8, 9, 10, 15, 12, 13, 14].as_ptr());

            let c = self.counter;
            let ctr_lo = [c as u32, c.wrapping_add(1) as u32, c.wrapping_add(2) as u32, c.wrapping_add(3) as u32];
            let ctr_hi = [
                (c >> 32) as u32,
                (c.wrapping_add(1) >> 32) as u32,
                (c.wrapping_add(2) >> 32) as u32,
                (c.wrapping_add(3) >> 32) as u32,
            ];
            self.counter = c.wrapping_add(4);

            let s0 = vdupq_n_u32(C0);
            let s1 = vdupq_n_u32(C1);
            let s2 = vdupq_n_u32(C2);
            let s3 = vdupq_n_u32(C3);
            let s4 = vdupq_n_u32(self.key[0]);
            let s5 = vdupq_n_u32(self.key[1]);
            let s6 = vdupq_n_u32(self.key[2]);
            let s7 = vdupq_n_u32(self.key[3]);
            let s8 = vdupq_n_u32(self.key[4]);
            let s9 = vdupq_n_u32(self.key[5]);
            let s10 = vdupq_n_u32(self.key[6]);
            let s11 = vdupq_n_u32(self.key[7]);
            let s12 = vld1q_u32(ctr_lo.as_ptr());
            let s13 = vld1q_u32(ctr_hi.as_ptr());
            let s14 = vdupq_n_u32(0);
            let s15 = vdupq_n_u32(0);

            let (mut x0, mut x1, mut x2, mut x3) = (s0, s1, s2, s3);
            let (mut x4, mut x5, mut x6, mut x7) = (s4, s5, s6, s7);
            let (mut x8, mut x9, mut x10, mut x11) = (s8, s9, s10, s11);
            let (mut x12, mut x13, mut x14, mut x15) = (s12, s13, s14, s15);

            macro_rules! qround {
                ($a:ident, $b:ident, $c:ident, $d:ident) => {
                    $a = vaddq_u32($a, $b);
                    $d = veorq_u32($d, $a);
                    $d = vreinterpretq_u32_u16(vrev32q_u16(vreinterpretq_u16_u32($d)));
                    $c = vaddq_u32($c, $d);
                    $b = veorq_u32($b, $c);
                    $b = vsriq_n_u32(vshlq_n_u32($b, 12), $b, 20);
                    $a = vaddq_u32($a, $b);
                    $d = veorq_u32($d, $a);
                    $d = vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32($d), rot8_tbl));
                    $c = vaddq_u32($c, $d);
                    $b = veorq_u32($b, $c);
                    $b = vsriq_n_u32(vshlq_n_u32($b, 7), $b, 25);
                };
            }

            // 4 double-rounds = 8 rounds (ChaCha8).
            for _ in 0..4 {
                qround!(x0, x4, x8, x12);
                qround!(x1, x5, x9, x13);
                qround!(x2, x6, x10, x14);
                qround!(x3, x7, x11, x15);
                qround!(x0, x5, x10, x15);
                qround!(x1, x6, x11, x12);
                qround!(x2, x7, x8, x13);
                qround!(x3, x4, x9, x14);
            }

            x0 = vaddq_u32(x0, s0);
            x1 = vaddq_u32(x1, s1);
            x2 = vaddq_u32(x2, s2);
            x3 = vaddq_u32(x3, s3);
            x4 = vaddq_u32(x4, s4);
            x5 = vaddq_u32(x5, s5);
            x6 = vaddq_u32(x6, s6);
            x7 = vaddq_u32(x7, s7);
            x8 = vaddq_u32(x8, s8);
            x9 = vaddq_u32(x9, s9);
            x10 = vaddq_u32(x10, s10);
            x11 = vaddq_u32(x11, s11);
            x12 = vaddq_u32(x12, s12);
            x13 = vaddq_u32(x13, s13);
            x14 = vaddq_u32(x14, s14);
            x15 = vaddq_u32(x15, s15);

            // Transpose 4x4 groups of u32s so each block (16 u32 = 8 u64) is
            // stored contiguously into `self.buf` (32 u64s total).
            let dst = self.buf.as_mut_ptr() as *mut u32;
            macro_rules! store_group {
                ($r0:ident, $r1:ident, $r2:ident, $r3:ident, $off:expr) => {
                    let t0 = vtrn1q_u32($r0, $r1);
                    let t1 = vtrn2q_u32($r0, $r1);
                    let t2 = vtrn1q_u32($r2, $r3);
                    let t3 = vtrn2q_u32($r2, $r3);
                    let b0 = vreinterpretq_u32_u64(vtrn1q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2)));
                    let b1 = vreinterpretq_u32_u64(vtrn1q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3)));
                    let b2 = vreinterpretq_u32_u64(vtrn2q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2)));
                    let b3 = vreinterpretq_u32_u64(vtrn2q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3)));
                    vst1q_u32(dst.add($off), b0);
                    vst1q_u32(dst.add(16 + $off), b1);
                    vst1q_u32(dst.add(32 + $off), b2);
                    vst1q_u32(dst.add(48 + $off), b3);
                };
            }
            store_group!(x0, x1, x2, x3, 0);
            store_group!(x4, x5, x6, x7, 4);
            store_group!(x8, x9, x10, x11, 8);
            store_group!(x12, x13, x14, x15, 12);
        }
    }
}

pub struct Stream {
    #[cfg(target_arch = "aarch64")]
    rng: NeonChaCha8,
    #[cfg(not(target_arch = "aarch64"))]
    rng: ChaCha8Rng,
    cached_normal: Option<f64>,
}

impl Stream {
    #[inline(always)]
    pub fn next_u64(&mut self) -> u64 {
        self.rng.next_u64()
    }

    /// Uniform double in `[0, 1)`.
    #[inline(always)]
    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9007199254740992.0)
    }

    /// Fill `out` with uniform doubles in `[0, 1)`.
    #[inline]
    pub fn fill_uniforms(&mut self, out: &mut [f64]) {
        const SCALE: f64 = 1.0 / 9007199254740992.0;
        for v in out.iter_mut() {
            *v = (self.next_u64() >> 11) as f64 * SCALE;
        }
    }

    /// Uniform double in `[lo, hi)`.
    #[inline]
    pub fn uniform_range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.uniform()
    }

    /// Standard normal variate (Marsaglia polar method).
    #[inline]
    pub fn normal(&mut self) -> f64 {
        if let Some(v) = self.cached_normal.take() {
            return v;
        }
        let (a, b) = self.normal_pair_uncached();
        self.cached_normal = Some(b);
        a
    }

    /// Two independent standard normal variates from Marsaglia polar without
    /// touching `cached_normal` (caller guarantees `cached_normal.is_none()`).
    #[inline]
    pub fn normal_pair_uncached(&mut self) -> (f64, f64) {
        debug_assert!(self.cached_normal.is_none());
        loop {
            let u = 2.0 * self.uniform() - 1.0;
            let v = 2.0 * self.uniform() - 1.0;
            let s = u * u + v * v;
            if s > 0.0 && s < 1.0 {
                let f = (-2.0 * s.ln() / s).sqrt();
                return (u * f, v * f);
            }
        }
    }

    /// Poisson variate with mean `lambda` (finite, nonnegative, below 9e18).
    #[inline]
    pub fn poisson(&mut self, lambda: f64) -> u64 {
        if lambda <= 0.0 {
            return 0;
        }
        if lambda < 10.0 {
            return self.poisson_small((-lambda).exp());
        }
        let mut p = PtrsParams::new_fast(lambda);
        self.poisson_ptrs(&mut p)
    }

    /// Multiplication method for `lambda < 10` given precomputed `enlam = exp(-lambda)`.
    #[inline(always)]
    pub fn poisson_small(&mut self, enlam: f64) -> u64 {
        let mut x = 0u64;
        let mut prod = 1.0;
        loop {
            prod *= self.uniform();
            if prod > enlam {
                x += 1;
            } else {
                return x;
            }
        }
    }

    /// Hörmann (1993) PTRS for `lambda >= 10` with lazy slow-path constants;
    /// bitwise identical to computing `loglam` and `invalpha` unconditionally.
    #[inline(always)]
    pub fn poisson_ptrs(&mut self, p: &mut PtrsParams) -> u64 {
        loop {
            let u = self.uniform() - 0.5;
            let v = self.uniform();
            let us = 0.5 - u.abs();
            let kf = floor_exact((2.0 * p.a / us + p.b) * u + p.lambda + 0.43);
            if us >= 0.07 && v <= p.vr {
                return kf as u64;
            }
            if kf < 0.0 || (us < 0.013 && v > us) {
                continue;
            }
            p.ensure_slow();
            if v.ln() + p.log_invalpha - (p.a / (us * us) + p.b).ln() <= -p.lambda + kf * p.loglam - libm::lgamma(kf + 1.0) {
                return kf as u64;
            }
        }
    }

    /// Hörmann PTRS using a fully precomputed immutable parameter set (e.g.
    /// constant sky background shared across millions of empty pixels).
    #[inline(always)]
    pub fn poisson_ptrs_precomputed(&mut self, p: &PtrsParams) -> u64 {
        debug_assert!(p.has_slow);
        loop {
            let u = self.uniform() - 0.5;
            let v = self.uniform();
            let us = 0.5 - u.abs();
            let kf = floor_exact((2.0 * p.a / us + p.b) * u + p.lambda + 0.43);
            if us >= 0.07 && v <= p.vr {
                return kf as u64;
            }
            if kf < 0.0 || (us < 0.013 && v > us) {
                continue;
            }
            if v.ln() + p.log_invalpha - (p.a / (us * us) + p.b).ln() <= -p.lambda + kf * p.loglam - libm::lgamma(kf + 1.0) {
                return kf as u64;
            }
        }
    }
}

/// Precomputed constants for Hörmann's PTRS Poisson sampler (`lambda >= 10`).
#[derive(Clone, Copy)]
pub struct PtrsParams {
    lambda: f64,
    b: f64,
    a: f64,
    vr: f64,
    loglam: f64,
    log_invalpha: f64,
    has_slow: bool,
}

impl PtrsParams {
    /// Fast-path constants only; `loglam` and `log_invalpha` are deferred to
    /// the ~10% rejection path.
    #[inline(always)]
    pub fn new_fast(lambda: f64) -> PtrsParams {
        let slam = lambda.sqrt();
        let b = 0.931 + 2.53 * slam;
        let a = -0.059 + 0.02483 * b;
        let vr = 0.9277 - 3.6224 / (b - 2.0);
        PtrsParams { lambda, b, a, vr, loglam: 0.0, log_invalpha: 0.0, has_slow: false }
    }

    /// All constants precomputed (ideal when reused across many pixels with
    /// the same mean, such as constant sky background).
    #[inline]
    pub fn new_full(lambda: f64) -> PtrsParams {
        let mut p = PtrsParams::new_fast(lambda);
        p.ensure_slow();
        p
    }

    #[inline(always)]
    fn ensure_slow(&mut self) {
        if !self.has_slow {
            self.loglam = self.lambda.ln();
            self.log_invalpha = (1.1239 + 1.1328 / (self.b - 3.4)).ln();
            self.has_slow = true;
        }
    }
}

/// `f64::floor` for |x| < 2^63 without a library call (identical results,
/// including -inf, which PTRS rejects as `kf < 0`).
#[inline]
fn floor_exact(x: f64) -> f64 {
    let t = (x as i64) as f64;
    if t > x { t - 1.0 } else { t }
}

/// Maximum Poisson mean accepted by the sampler.
pub const MAX_POISSON_MEAN: f64 = 9.0e18;

/// Elements per logical random block. Part of the `rust-v1` algorithm: each
/// block draws from its own stream keyed by its index, so results do not
/// depend on how many worker threads process the blocks.
pub const BLOCK: usize = 1 << 16;
pub const BLOCK_ALGORITHM: &str = "blocks-65536-v1";

/// Fill `out` in parallel; block `k` uses the stream `(stage, keys..., "block<k>")`.
pub fn par_blocks<T: Send>(seed: Seed, stage: &str, keys: &[&str], out: &mut [T], f: impl Fn(&mut Stream, &mut [T]) + Sync) {
    use rayon::prelude::*;
    out.par_chunks_mut(BLOCK).enumerate().for_each(|(k, chunk)| {
        let block = format!("block{k}");
        let mut all: Vec<&str> = keys.to_vec();
        all.push(&block);
        let mut st = seed.stream(stage, &all);
        f(&mut st, chunk);
    });
}

/// Two equally long outputs filled together; block `k` of both uses the
/// stream `(stage, keys..., "block<k>")`, so a `(x, y)` pair drawn in `f`
/// consumes the stream exactly as a single tuple array would.
pub fn par_blocks2<A: Send, B: Send>(seed: Seed, stage: &str, keys: &[&str], a: &mut [A], b: &mut [B], f: impl Fn(&mut Stream, &mut [A], &mut [B]) + Sync) {
    use rayon::prelude::*;
    assert_eq!(a.len(), b.len(), "paired block fills need equal lengths");
    a.par_chunks_mut(BLOCK).zip(b.par_chunks_mut(BLOCK)).enumerate().for_each(|(k, (ca, cb))| {
        let block = format!("block{k}");
        let mut all: Vec<&str> = keys.to_vec();
        all.push(&block);
        let mut st = seed.stream(stage, &all);
        f(&mut st, ca, cb);
    });
}

/// Fill `out` in parallel blocks while reading the matching block of `src`.
pub fn par_blocks_zip<T: Send, S: Sync>(seed: Seed, stage: &str, keys: &[&str], out: &mut [T], src: &[S], f: impl Fn(&mut Stream, &mut [T], &[S]) + Sync) {
    use rayon::prelude::*;
    assert_eq!(out.len(), src.len(), "zipped block fills need equal lengths");
    out.par_chunks_mut(BLOCK).zip(src.par_chunks(BLOCK)).enumerate().for_each(|(k, (chunk, s))| {
        let block = format!("block{k}");
        let mut all: Vec<&str> = keys.to_vec();
        all.push(&block);
        let mut st = seed.stream(stage, &all);
        f(&mut st, chunk, s);
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paired_and_zipped_block_fills_match_single_arrays() {
        let n = 3 * BLOCK + 17;
        let mut pairs = vec![(0.0, 0.0); n];
        par_blocks(Seed(9), "pair", &["k"], &mut pairs, |st, chunk| {
            for p in chunk.iter_mut() {
                *p = (st.uniform(), st.normal());
            }
        });
        let (mut xs, mut ys) = (vec![0.0; n], vec![0.0; n]);
        par_blocks2(Seed(9), "pair", &["k"], &mut xs, &mut ys, |st, cx, cy| {
            for (x, y) in cx.iter_mut().zip(cy.iter_mut()) {
                *x = st.uniform();
                *y = st.normal();
            }
        });
        assert!(pairs.iter().zip(xs.iter().zip(&ys)).all(|(p, (x, y))| p.0 == *x && p.1 == *y));
        let src: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let mut a = src.clone();
        par_blocks(Seed(3), "zip", &[], &mut a, |st, chunk| {
            for v in chunk.iter_mut() {
                *v += st.uniform();
            }
        });
        let mut b = vec![0.0; n];
        par_blocks_zip(Seed(3), "zip", &[], &mut b, &src, |st, chunk, s| {
            for (v, x) in chunk.iter_mut().zip(s) {
                *v = x + st.uniform();
            }
        });
        assert_eq!(a, b);
    }

    #[test]
    fn seed_parsing_is_strict() {
        assert_eq!(Seed::parse("000000000000007b", "/s").unwrap().0, 123);
        assert!(Seed::parse("7b", "/s").is_err());
        assert!(Seed::parse("00000000000000zz", "/s").is_err());
    }

    #[test]
    fn streams_are_independent_and_reproducible() {
        let s = Seed(42);
        let a: Vec<u64> = (0..4).map({
            let mut st = s.stream("mass", &["c0"]);
            move |_| st.next_u64()
        }).collect();
        let mut again = s.stream("mass", &["c0"]);
        assert_eq!(a, (0..4).map(|_| again.next_u64()).collect::<Vec<_>>());
        let mut other = s.stream("mass", &["c1"]);
        assert_ne!(a[0], other.next_u64());
    }

    #[test]
    fn stream_matches_rand_chacha_bit_for_bit() {
        use rand_chacha::rand_core::{Rng, SeedableRng};
        let s = Seed(0x0123_4567_89ab_cdef);
        let mut h = Sha256::new();
        h.update(b"artpop-rust/rng/v1\0");
        h.update(s.0.to_le_bytes());
        h.update(b"parity\0k0");
        let digest = h.finalize();
        let mut key = [0u8; 32];
        key.copy_from_slice(&digest);
        let mut reference = rand_chacha::ChaCha8Rng::from_seed(key);
        let mut stream = s.stream("parity", &["k0"]);
        for i in 0..100_000 {
            assert_eq!(stream.next_u64(), reference.next_u64(), "mismatch at draw {i}");
        }
    }

    #[test]
    fn exact_floor_matches_std() {
        for x in [-2.5, -2.0, -1.0, -0.3, 0.0, 0.7, 1.0, 1.9999, 12345.5, 9.0e18, f64::NEG_INFINITY] {
            let want = x.floor();
            let got = floor_exact(x);
            assert!(got == want || (x == f64::NEG_INFINITY && got < 0.0), "{x}: {got} vs {want}");
        }
    }

    #[test]
    fn poisson_and_normal_moments() {
        let mut st = Seed(7).stream("test", &[]);
        for &lam in &[0.5, 3.0, 12.0, 250.0, 1.0e6] {
            let n = 200_000;
            let xs: Vec<f64> = (0..n).map(|_| st.poisson(lam) as f64).collect();
            let mean = xs.iter().sum::<f64>() / n as f64;
            let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1) as f64;
            let se = (lam / n as f64).sqrt();
            assert!((mean - lam).abs() < 6.0 * se, "lambda {lam}: mean {mean}");
            assert!((var / lam - 1.0).abs() < 0.03, "lambda {lam}: var {var}");
        }
        let n = 200_000;
        let zs: Vec<f64> = (0..n).map(|_| st.normal()).collect();
        let mean = zs.iter().sum::<f64>() / n as f64;
        let var = zs.iter().map(|z| z * z).sum::<f64>() / n as f64;
        assert!(mean.abs() < 0.015 && (var - 1.0).abs() < 0.015);
    }
}
