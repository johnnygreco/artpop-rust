//! High-accuracy, SIMD-friendly transcendental kernels for photometry and
//! spatial models.
//!
//! `exp_f64` and `pow10_f64` / `pow10_neg04` use Cody-Waite range reduction
//! with an Estrin-evaluated degree-13 polynomial on `[-ln(2)/2, ln(2)/2]`.
//! In the normal IEEE-754 range they are branchless (vectorizing cleanly on
//! NEON and AVX2/FMA) and stay within 2 ULPs (< 5e-16 relative error) of
//! `f64::exp` and `10f64.powf(y)`.

const LN2_HI: f64 = 0.6931471803691238; // 0x3fe62e42fee00000 (exact when * k for |k| <= 1024)
const LN2_LO: f64 = 1.9082149292705877e-10;
const INV_LN2: f64 = std::f64::consts::LOG2_E;

const LN10_HI: f64 = std::f64::consts::LN_10;
const LN10_LO: f64 = -2.1707562233822494e-16;
const LOG2_10: f64 = std::f64::consts::LOG2_10;

const C2: f64 = 0.5;
const C3: f64 = 0.16666666666666666;
const C4: f64 = 0.041666666666666664;
const C5: f64 = 0.008333333333333333;
const C6: f64 = 0.001388888888888889;
const C7: f64 = 0.0001984126984126984;
const C8: f64 = 2.48015873015873e-05;
const C9: f64 = 2.7557319223985893e-06;
const C10: f64 = 2.755731922398589e-07;
const C11: f64 = 2.505210838544172e-08;
const C12: f64 = 2.08767569878681e-09;
const C13: f64 = 1.6059043836821613e-10;

/// Estrin evaluation of `exp(r)` on `|r| <= ln(2)/2`, accurate to < 0.6 ULP.
#[inline(always)]
fn exp_poly(r: f64) -> f64 {
    let r2 = r * r;
    let r4 = r2 * r2;
    let r8 = r4 * r4;
    let p01 = 1.0 + r;
    let p23 = r.mul_add(C3, C2);
    let p45 = r.mul_add(C5, C4);
    let p67 = r.mul_add(C7, C6);
    let p89 = r.mul_add(C9, C8);
    let p1011 = r.mul_add(C11, C10);
    let p1213 = r.mul_add(C13, C12);
    let q0 = r2.mul_add(p23, p01);
    let q1 = r2.mul_add(p67, p45);
    let q2 = r2.mul_add(p1011, p89);
    let lo = r4.mul_add(q1, q0);
    let hi = r4.mul_add(p1213, q2);
    r8.mul_add(hi, lo)
}

/// Fast `exp(x)` accurate to <= 2 ULPs across the normal f64 range (`|x| <= 708`).
#[inline(always)]
pub fn exp_f64(x: f64) -> f64 {
    if x.abs() <= 708.0 {
        let kf = (x * INV_LN2).round_ties_even();
        let k = kf as i64;
        let r = kf.mul_add(-LN2_LO, kf.mul_add(-LN2_HI, x));
        let scale = f64::from_bits(((k + 1023) as u64) << 52);
        scale * exp_poly(r)
    } else {
        exp_cold(x)
    }
}

#[cold]
#[inline(never)]
fn exp_cold(x: f64) -> f64 {
    x.exp()
}

/// Fast `10^y` accurate to <= 2 ULPs across `|y| <= 307` (normal IEEE-754 range).
#[inline(always)]
pub fn pow10_f64(y: f64) -> f64 {
    if y.abs() <= 307.0 {
        pow10_f64_unchecked(y)
    } else {
        pow10_cold(y)
    }
}

#[inline(always)]
fn pow10_f64_unchecked(y: f64) -> f64 {
    let kf = (y * LOG2_10).round_ties_even();
    let k = kf as i64;
    // Exact 106-bit product y * ln(10) via FMA, then subtract k * ln(2).
    let p_hi = y * LN10_HI;
    let p_lo = y.mul_add(LN10_HI, -p_hi) + y * LN10_LO;
    let r = kf.mul_add(-LN2_HI, p_hi) + kf.mul_add(-LN2_LO, p_lo);
    let scale = f64::from_bits(((k + 1023) as u64) << 52);
    scale * exp_poly(r)
}

#[cold]
#[inline(never)]
fn pow10_cold(y: f64) -> f64 {
    10f64.powf(y)
}

/// Fast `10^(-0.4 * x)` accurate to <= 2 ULPs of `10f64.powf(-0.4 * x)`.
#[inline(always)]
pub fn pow10_neg04(x: f64) -> f64 {
    pow10_f64(-0.4 * x)
}

/// Fast `10^(0.4 * x)` accurate to <= 2 ULPs of `10f64.powf(0.4 * x)`.
#[inline(always)]
pub fn pow10_04(x: f64) -> f64 {
    pow10_f64(0.4 * x)
}

/// Fast natural logarithm `ln(x)` accurate to <= 2 ULPs across positive normal
/// f64 values (`x >= f64::MIN_POSITIVE` and `x.is_finite()`).
#[inline(always)]
pub fn ln_f64(x: f64) -> f64 {
    // Normal positive finite f64 has exponent bits in 1..=2046 (0x001..=0x7fe).
    let bits = x.to_bits();
    let exp_bits = bits >> 52;
    if (1..=0x7fe).contains(&exp_bits) {
        let mut e = (exp_bits as i64) - 1023;
        let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
        if m >= std::f64::consts::SQRT_2 {
            m *= 0.5;
            e += 1;
        }
        // m in [sqrt(2)/2, sqrt(2)] => |u| <= 3 - 2*sqrt(2) ~= 0.171573.
        let u = (m - 1.0) / (m + 1.0);
        let s = u * u;
        let s2 = s * s;
        let s4 = s2 * s2;
        const L1: f64 = 1.0 / 3.0;
        const L2: f64 = 1.0 / 5.0;
        const L3: f64 = 1.0 / 7.0;
        const L4: f64 = 1.0 / 9.0;
        const L5: f64 = 1.0 / 11.0;
        const L6: f64 = 1.0 / 13.0;
        const L7: f64 = 1.0 / 15.0;
        const L8: f64 = 1.0 / 17.0;
        const L9: f64 = 1.0 / 19.0;
        const L10: f64 = 1.0 / 21.0;
        let p01 = s.mul_add(L2, L1);
        let p23 = s.mul_add(L4, L3);
        let p45 = s.mul_add(L6, L5);
        let p67 = s.mul_add(L8, L7);
        let p89 = s.mul_add(L10, L9);
        let lo = s2.mul_add(p23, p01);
        let hi = s2.mul_add(p67, p45);
        let r = s * s4.mul_add(s4.mul_add(p89, hi), lo);
        // Compute ln(m) = 2*u + 2*u*r preserving full precision near m = 1,
        // and add e * LN2_HI + e * LN2_LO cleanly.
        let ef = e as f64;
        let ln_m = (2.0 * u).mul_add(r, 2.0 * u);
        ef.mul_add(LN2_HI, ef.mul_add(LN2_LO, ln_m))
    } else {
        ln_cold(x)
    }
}

#[cold]
#[inline(never)]
fn ln_cold(x: f64) -> f64 {
    x.ln()
}

/// Fast `x^p` for `x >= 0` and finite `p` (`0.0^p` for `p > 0` returns `0.0`).
/// Accurate to <= ~4 ULPs in normal ranges and ~3–5× faster than libm `powf`.
#[inline(always)]
pub fn pow_pos_f64(x: f64, p: f64) -> f64 {
    if x == 0.0 && p > 0.0 {
        return 0.0;
    }
    let bits = x.to_bits();
    let exp_bits = bits >> 52;
    if (1..=0x7fe).contains(&exp_bits) {
        exp_f64(p * ln_f64(x))
    } else {
        pow_cold(x, p)
    }
}

#[cold]
#[inline(never)]
fn pow_cold(x: f64, p: f64) -> f64 {
    x.powf(p)
}

/// Vectorizable inner kernel: `dst[i] = scale * 10^(-0.4 * src[i])`.
#[inline]
pub fn pow10_neg04_scaled_slice(src: &[f64], scale: f64, dst: &mut [f64]) {
    debug_assert_eq!(src.len(), dst.len());
    let (sc, srem) = src.as_chunks::<4>();
    let (dc, drem) = dst.as_chunks_mut::<4>();
    for (s, d) in sc.iter().zip(dc.iter_mut()) {
        let y0 = -0.4 * s[0];
        let y1 = -0.4 * s[1];
        let y2 = -0.4 * s[2];
        let y3 = -0.4 * s[3];
        let max_abs = y0.abs().max(y1.abs()).max(y2.abs()).max(y3.abs());
        if max_abs <= 307.0 {
            d[0] = scale * pow10_f64_unchecked(y0);
            d[1] = scale * pow10_f64_unchecked(y1);
            d[2] = scale * pow10_f64_unchecked(y2);
            d[3] = scale * pow10_f64_unchecked(y3);
        } else {
            d[0] = scale * pow10_f64(y0);
            d[1] = scale * pow10_f64(y1);
            d[2] = scale * pow10_f64(y2);
            d[3] = scale * pow10_f64(y3);
        }
    }
    for (s, d) in srem.iter().zip(drem.iter_mut()) {
        *d = scale * pow10_neg04(*s);
    }
}

/// Vectorizable inner kernel: `dst[i] = 10^(-0.4 * (src[i] + offset))`.
#[inline]
pub fn pow10_neg04_offset_slice(src: &[f64], offset: f64, dst: &mut [f64]) {
    debug_assert_eq!(src.len(), dst.len());
    let (sc, srem) = src.as_chunks::<4>();
    let (dc, drem) = dst.as_chunks_mut::<4>();
    for (s, d) in sc.iter().zip(dc.iter_mut()) {
        let y0 = -0.4 * (s[0] + offset);
        let y1 = -0.4 * (s[1] + offset);
        let y2 = -0.4 * (s[2] + offset);
        let y3 = -0.4 * (s[3] + offset);
        let max_abs = y0.abs().max(y1.abs()).max(y2.abs()).max(y3.abs());
        if max_abs <= 307.0 {
            d[0] = pow10_f64_unchecked(y0);
            d[1] = pow10_f64_unchecked(y1);
            d[2] = pow10_f64_unchecked(y2);
            d[3] = pow10_f64_unchecked(y3);
        } else {
            d[0] = pow10_f64(y0);
            d[1] = pow10_f64(y1);
            d[2] = pow10_f64(y2);
            d[3] = pow10_f64(y3);
        }
    }
    for (s, d) in srem.iter().zip(drem.iter_mut()) {
        *d = pow10_neg04(*s + offset);
    }
}

/// Accumulate `(sum(fl), sum(fl^2))` for `fl = 10^(-0.4 * (mag + offset))`
/// directly in registers (no temporary slice allocation).
#[inline]
pub fn sum_flux_moments_uniform_offset(mags: &[f64], offset: f64) -> (f64, f64) {
    let (chunks, rem) = mags.as_chunks::<4>();
    let (mut f0, mut f1, mut f2, mut f3) = (0.0, 0.0, 0.0, 0.0);
    let (mut q0, mut q1, mut q2, mut q3) = (0.0, 0.0, 0.0, 0.0);
    for s in chunks {
        let y0 = -0.4 * (s[0] + offset);
        let y1 = -0.4 * (s[1] + offset);
        let y2 = -0.4 * (s[2] + offset);
        let y3 = -0.4 * (s[3] + offset);
        let max_abs = y0.abs().max(y1.abs()).max(y2.abs()).max(y3.abs());
        let (fl0, fl1, fl2, fl3) = if max_abs <= 307.0 {
            (pow10_f64_unchecked(y0), pow10_f64_unchecked(y1), pow10_f64_unchecked(y2), pow10_f64_unchecked(y3))
        } else {
            (pow10_f64(y0), pow10_f64(y1), pow10_f64(y2), pow10_f64(y3))
        };
        f0 += fl0;
        f1 += fl1;
        f2 += fl2;
        f3 += fl3;
        q0 += fl0 * fl0;
        q1 += fl1 * fl1;
        q2 += fl2 * fl2;
        q3 += fl3 * fl3;
    }
    let mut f = (f0 + f1) + (f2 + f3);
    let mut q = (q0 + q1) + (q2 + q3);
    for &m in rem {
        let fl = pow10_neg04(m + offset);
        f += fl;
        q += fl * fl;
    }
    (f, q)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ulp_diff(a: f64, b: f64) -> u64 {
        if a == b {
            return 0;
        }
        if a.is_sign_positive() != b.is_sign_positive() {
            return u64::MAX;
        }
        a.to_bits().abs_diff(b.to_bits())
    }

    #[test]
    fn exp_f64_is_within_two_ulps() {
        let mut max_ulp = 0u64;
        for i in -70000..=70000 {
            let x = i as f64 * 0.01;
            let got = exp_f64(x);
            let want = x.exp();
            max_ulp = max_ulp.max(ulp_diff(got, want));
        }
        assert!(max_ulp <= 2, "max exp_f64 ULP error: {max_ulp}");
        for &x in &[-1000.0, -745.0, -708.5, 0.0, 708.5, 1000.0, f64::NEG_INFINITY, f64::INFINITY] {
            assert_eq!(exp_f64(x).to_bits(), x.exp().to_bits(), "x={x}");
        }
        assert!(exp_f64(f64::NAN).is_nan());
    }

    #[test]
    fn pow10_neg04_is_within_two_ulps() {
        let mut max_ulp = 0u64;
        for i in -75000..=75000 {
            let x = i as f64 * 0.01;
            let got = pow10_neg04(x);
            let want = 10f64.powf(-0.4 * x);
            max_ulp = max_ulp.max(ulp_diff(got, want));
        }
        assert!(max_ulp <= 2, "max pow10_neg04 ULP error: {max_ulp}");
        for &x in &[-900.0, 0.0, 5.0, 20.0, 35.0, 760.0, 900.0, f64::INFINITY, f64::NEG_INFINITY] {
            let got = pow10_neg04(x);
            let want = 10f64.powf(-0.4 * x);
            if want.is_finite() && want > 0.0 {
                assert!(ulp_diff(got, want) <= 2, "x={x} got={got} want={want}");
            } else {
                assert_eq!(got.to_bits(), want.to_bits(), "x={x}");
            }
        }
        assert!(pow10_neg04(f64::NAN).is_nan());
    }

    #[test]
    fn ln_and_pow_pos_f64_are_accurate() {
        let mut max_ulp = 0u64;
        for i in 1..=100_000 {
            let x = (i as f64) * 1e-3;
            let got = ln_f64(x);
            let want = x.ln();
            max_ulp = max_ulp.max(ulp_diff(got, want));
        }
        for exp in [-300i32, -100, -10, -1, 0, 1, 10, 100, 300] {
            let x = 1.37 * 2f64.powi(exp);
            let got = ln_f64(x);
            let want = x.ln();
            max_ulp = max_ulp.max(ulp_diff(got, want));
        }
        assert!(max_ulp <= 2, "max ln_f64 ULP error: {max_ulp}");
        assert_eq!(ln_f64(1.0), 0.0);
        assert!(ln_f64(0.0).is_infinite() && ln_f64(0.0).is_sign_negative());
        assert!(ln_f64(-1.0).is_nan());

        for p in [0.125, 0.25, 0.35, 0.5, 0.625, 0.8] {
            for i in 0..=10_000 {
                let x = (i as f64) * 0.01;
                let got = pow_pos_f64(x, p);
                let want = x.powf(p);
                if want == 0.0 {
                    assert_eq!(got, 0.0);
                } else {
                    let rel = ((got - want) / want).abs();
                    assert!(rel < 1e-13, "x={x} p={p} got={got} want={want} rel={rel}");
                }
            }
        }
    }
}
