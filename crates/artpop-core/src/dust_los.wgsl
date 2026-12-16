// Line-of-sight dust build, f32 mirror of dust_los.rs (integrate_pixel). One invocation per pixel.
// P layout (all f32, integers stored exactly): see dust_los_gpu.rs `pack`.

@group(0) @binding(0) var<storage, read> P: array<f32>;
@group(0) @binding(1) var<uniform> C: vec4<u32>; // first row, rows in this chunk
@group(0) @binding(2) var<storage, read_write> OUT: array<f32>;

const H_LEVELS: u32 = 32u;
const H_STARS: u32 = 96u;
const H_DUST: u32 = 128u;
const DUST_STRIDE: u32 = 20u;
const H_OCT: u32 = 288u;
const H_WOCT: u32 = 368u;
const BIG: f32 = 1e30;
const TAU: f32 = 6.283185307179586;

fn hdr(i: u32) -> f32 { return P[i]; }
fn hdru(i: u32) -> u32 { return u32(P[i]); }

fn thash(ix: i32, iy: i32, iz: i32, o: u32) -> u32 {
    var h = (bitcast<u32>(ix) * 73856093u) ^ (bitcast<u32>(iy) * 19349663u) ^ (bitcast<u32>(iz) * 83492791u) ^ (o * 2654435761u);
    h = h ^ (h >> 16u);
    h = h * 0x7feb352du;
    h = h ^ (h >> 15u);
    h = h * 0x846ca68bu;
    return h ^ (h >> 16u);
}

fn tgrad(hh: u32, x: f32, y: f32, z: f32) -> f32 {
    let h = hh & 15u;
    let u = select(y, x, h < 8u);
    var v = z;
    if (h < 4u) { v = y; } else if (h == 12u || h == 14u) { v = x; }
    return select(u, -u, (h & 1u) != 0u) + select(v, -v, (h & 2u) != 0u);
}

fn fade(t: f32) -> f32 { return t * t * t * (t * (t * 6.0 - 15.0) + 10.0); }

fn perlin(c: f32, y: f32, z: f32, off: f32, elong: f32, o: u32) -> f32 {
    let fy = floor(y);
    let fz = floor(z);
    let yf = y - fy;
    let zf = z - fz;
    let iy = i32(fy);
    let iz = i32(fz);
    let v = fade(yf);
    let w = fade(zf);
    var r: array<f32, 4>;
    for (var dy = 0; dy < 2; dy++) {
        let per = max(i32(round(TAU * (f32(iy + dy) - off) / elong)), 3);
        let x = c * f32(per);
        let fx = floor(x);
        let xf = x - fx;
        let ix0 = ((i32(fx) % per) + per) % per;
        let ix1 = (ix0 + 1) % per;
        let u = fade(xf);
        for (var dz = 0; dz < 2; dz++) {
            let a = tgrad(thash(ix0, iy + dy, iz + dz, o), xf, yf - f32(dy), zf - f32(dz));
            let b = tgrad(thash(ix1, iy + dy, iz + dz, o), xf - 1.0, yf - f32(dy), zf - f32(dz));
            r[dy * 2 + dz] = a + u * (b - a);
        }
    }
    let z0 = r[0] + v * (r[2] - r[0]);
    let z1 = r[1] + v * (r[3] - r[1]);
    return z0 + w * (z1 - z0);
}

fn noise(base: u32, n: u32, phi: f32, rr: f32, z: f32) -> f32 {
    let c = phi / TAU;
    var g = 0.0;
    for (var k = 0u; k < n; k++) {
        let o = base + 5u * k;
        g += P[o + 2u] * perlin(c, rr * P[o] + P[o + 3u], z * P[o] + P[o + 4u], P[o + 3u], P[o + 1u], k + 1u);
    }
    return g;
}

fn sech2(x: f32) -> f32 {
    let c = cosh(min(abs(x), 40.0));
    return 1.0 / (c * c);
}

fn vert(kind: f32, z: f32, h: f32) -> f32 {
    if (kind < 0.5) { return sech2(z / h) / (2.0 * h); }
    return exp(-0.5 * (z / h) * (z / h)) / (2.5066282746310002 * h);
}

fn dust_radial(b: u32, r: f32) -> f32 {
    if (P[b] < 0.5) {
        let r0 = P[b + 2u];
        let s = select(P[b + 4u], P[b + 3u], r < r0);
        let t = (r - r0) / s;
        return exp(-0.5 * t * t);
    }
    let l = P[b + 2u];
    let hole = P[b + 3u];
    if (r > P[b + 4u]) { return 0.0; }
    var hh = 1.0;
    if (hole > 0.0) { let q = r / hole; hh = 1.0 - exp(-q * q * q); }
    return exp(-r / l) * hh;
}

// Spiral-arm modulation (see dust_los.rs SpiralArms): s = arms, winding, 4/scale, phase, kappa, inv_mean, contrast, 1/start^2.
fn spiral_factor(s: u32, phi: f32, r: f32) -> f32 {
    let psi = P[s] * (phi - P[s + 3u] - P[s + 1u] * log(1.0 + P[s + 2u] * r));
    var c = P[s + 6u];
    if (P[s + 7u] > 0.0) { c *= 1.0 - exp(-r * r * P[s + 7u]); }
    return 1.0 - c + c * exp(P[s + 4u] * (cos(psi) - 1.0)) * P[s + 5u];
}

fn dust_density(x: f32, y: f32, z: f32) -> f32 {
    let r = sqrt(x * x + y * y);
    let nd = hdru(5u);
    let any_warp = hdr(27u) > 0.5;
    let turb_on = hdr(18u) > 0.5;
    var phi = 0.0;
    if (any_warp || turb_on || hdr(28u) > 0.5) { phi = atan2(y, x); }
    var gw = 0.0;
    if (any_warp) { gw = hdr(25u) * noise(H_WOCT, hdru(7u), phi, r, 0.0); }
    var smooth_av = 0.0;
    var turb = 0.0;
    for (var k = 0u; k < nd; k++) {
        let b = H_DUST + DUST_STRIDE * k;
        let rad = dust_radial(b, r);
        if (rad < 1e-12) { continue; }
        var v = P[b + 1u] * rad * vert(P[b + 6u], z - P[b + 7u] * gw, P[b + 5u]);
        if (P[b + 11u] > 0.5) { v *= spiral_factor(b + 12u, phi, r); }
        if (P[b + 8u] > 0.5) { turb += v; } else { smooth_av += v; }
    }
    if (turb > 1e-9 && turb_on) {
        let sp = hdr(21u);
        let core = hdr(22u);
        let rf = hdr(24u);
        let phi0 = phi - (sp / sqrt(r * r + core * core) - sp / sqrt(rf * rf + core * core)) * hdr(23u);
        turb *= exp(hdr(19u) * noise(H_OCT, hdru(6u), phi0, r, z) - hdr(20u));
    }
    return smooth_av + turb;
}

fn star_density(k: u32, x: f32, y: f32, z: f32) -> f32 {
    let b = H_STARS + 8u * k;
    if (P[b] < 0.5) {
        let q = P[b + 3u];
        let r = max(sqrt(x * x + y * y + (z / q) * (z / q)), hdr(26u));
        let s = r / P[b + 1u];
        return pow(s, -P[b + 4u]) * exp(-P[b + 5u] * pow(s, P[b + 2u]));
    }
    let r = sqrt(x * x + y * y);
    let hole = P[b + 3u];
    var hh = 1.0;
    if (hole > 0.0) { let q = r / hole; hh = 1.0 - exp(-q * q * q); }
    let e = 1.0 / (1.0 + exp(min((r - P[b + 4u]) / P[b + 5u], 80.0)));
    return exp(-r / P[b + 1u]) * hh * e * sech2(z / P[b + 2u]);
}

// Depth interval where R < rmax and |Z| < zmax; returns (lo, hi) with lo >= hi when empty.
fn interval(x: f32, y: f32, rmax: f32, zmax: f32) -> vec2<f32> {
    let si = hdr(11u);
    let ci = hdr(12u);
    if (abs(x) >= rmax) { return vec2<f32>(1.0, -1.0); }
    var lo = -BIG;
    var hi = BIG;
    if (ci > 1e-9) {
        lo = max(lo, (-zmax - y * si) / ci);
        hi = min(hi, (zmax - y * si) / ci);
    } else if (abs(y * si) >= zmax) { return vec2<f32>(1.0, -1.0); }
    let a = sqrt(rmax * rmax - x * x);
    if (si > 1e-9) {
        lo = max(lo, (y * ci - a) / si);
        hi = min(hi, (y * ci + a) / si);
    } else if (abs(y * ci) >= a) { return vec2<f32>(1.0, -1.0); }
    return vec2<f32>(lo, hi);
}

fn merge(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    if (a.x >= a.y) { return b; }
    if (b.x >= b.y) { return a; }
    return vec2<f32>(min(a.x, b.x), max(a.y, b.y));
}

var<private> ACC: array<f32, 128>;
var<private> LIGHT: array<f32, 4>;

fn deposit(k: u32, l: f32, av: f32) {
    if (l <= 0.0) { return; }
    let nl = hdru(4u);
    let a = min(av, P[H_LEVELS + nl - 1u]);
    var j = 0u;
    for (var i = 1u; i < nl - 1u; i++) {
        if (P[H_LEVELS + i] <= a) { j = i; }
    }
    let l0 = P[H_LEVELS + j];
    let l1 = P[H_LEVELS + j + 1u];
    let t = clamp((a - l0) / (l1 - l0), 0.0, 1.0);
    ACC[k * nl + j] += l * (1.0 - t);
    ACC[k * nl + j + 1u] += l * t;
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = hdru(0u);
    let ix = gid.x;
    let row = gid.y;
    if (ix >= w || row >= C.y) { return; }
    let iy = C.x + row;
    let ns = hdru(3u);
    let nl = hdru(4u);
    let nd = hdru(5u);
    for (var i = 0u; i < ns * nl; i++) { ACC[i] = 0.0; }
    for (var i = 0u; i < 4u; i++) { LIGHT[i] = 0.0; }

    let ps = hdr(8u);
    let xs = (f32(ix) - hdr(9u)) * ps;
    let ys = (f32(iy) - hdr(10u)) * ps;
    let x = xs * hdr(14u) + ys * hdr(13u);
    let y = -xs * hdr(13u) + ys * hdr(14u);
    let si = hdr(11u);
    let ci = hdr(12u);

    var dust_iv = vec2<f32>(1.0, -1.0);
    for (var k = 0u; k < nd; k++) {
        let b = H_DUST + DUST_STRIDE * k;
        dust_iv = merge(dust_iv, interval(x, y, P[b + 9u], P[b + 10u]));
    }
    var thin = dust_iv;
    var has_sersic = false;
    for (var k = 0u; k < ns; k++) {
        let b = H_STARS + 8u * k;
        if (P[b] > 0.5) { thin = merge(thin, interval(x, y, P[b + 6u], P[b + 7u])); } else { has_sersic = true; }
    }
    let stride = ns * nl + ns + 1u;
    let o = (row * w + ix) * stride;
    var av = 0.0;
    if (thin.x < thin.y) {
        let has_dust = dust_iv.x < dust_iv.y;
        let lo = thin.x;
        let hi = thin.y;
        let n = u32(clamp(ceil((hi - lo) / hdr(15u)), 1.0, hdr(16u)));
        let ds = (hi - lo) / f32(n);
        let far = hdr(17u);
        if (has_dust && has_sersic) {
            var d = hi;
            var s = ds;
            let end = hi + far;
            for (var it = 0; it < 4000 && d < end; it++) {
                let step = min(s, end - d);
                let dm = d + 0.5 * step;
                let yy = y * ci - dm * si;
                let zz = y * si + dm * ci;
                for (var k = 0u; k < ns; k++) {
                    if (P[H_STARS + 8u * k] < 0.5) { deposit(k, star_density(k, x, yy, zz) * step, 0.0); }
                }
                d += step;
                s = min(s * 1.08, far / 40.0);
            }
        }
        for (var i = 0u; i < n; i++) {
            let d = hi - (f32(i) + 0.5) * ds;
            let yy = y * ci - d * si;
            let zz = y * si + d * ci;
            var dav = 0.0;
            if (has_dust) { dav = dust_density(x, yy, zz) * ds; }
            let mid = av + 0.5 * dav;
            for (var k = 0u; k < ns; k++) {
                let l = star_density(k, x, yy, zz) * ds;
                if (P[H_STARS + 8u * k] > 0.5) { LIGHT[k] += l; }
                if (has_dust) { deposit(k, l, mid); }
            }
            av += dav;
        }
        if (has_dust && has_sersic) {
            var d = lo;
            var s = ds;
            let end = lo - far;
            for (var it = 0; it < 4000 && d > end; it++) {
                let step = min(s, d - end);
                let dm = d - 0.5 * step;
                let yy = y * ci - dm * si;
                let zz = y * si + dm * ci;
                for (var k = 0u; k < ns; k++) {
                    if (P[H_STARS + 8u * k] < 0.5) { deposit(k, star_density(k, x, yy, zz) * step, av); }
                }
                d -= step;
                s = min(s * 1.08, far / 40.0);
            }
        }
    }
    for (var i = 0u; i < ns * nl; i++) { OUT[o + i] = ACC[i]; }
    for (var k = 0u; k < ns; k++) { OUT[o + ns * nl + k] = LIGHT[k]; }
    OUT[o + ns * nl + ns] = av;
}
