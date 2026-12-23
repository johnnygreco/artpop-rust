// Smooth-light profiles in f32: the per-pixel evaluation of `spatial.rs` (`add_smooth_row_range` and
// `add_row_range`) for Sersic, spiral and disk models, divided by the model amplitude.
// Pixels that the CPU refines recursively at a central cusp are recomputed on the host.

struct Chunk {
    // First pixel relative to the model's nearest pixel, then the chunk's width and rows.
    x: i32,
    y: i32,
    width: u32,
    rows: u32,
}

// Written by `pack` in gpu.rs; change both together.
//
//  slot   Sersic           spiral                disk (point evaluation)       disk (pixel integral)
//  0      model kind (KIND_*)
//  1, 2   cosine and sine of the position angle
//  3, 4   inverse scales along the major and minor axes (disk: 1/scale_radius, 1/scale_height)
//  5-8    first and last x, then y, of the pixels that need 2x2 quadrature, relative to the center pixel
//  9      1 for an exponential vertical profile, 0 for sech^2 (disks only)
//  10     -b_n             arms                  LOW: 1/cos i, HIGH: 1/sin i   scale radius r
//  11     1/(2n)           winding               LOW: shift, HIGH: slope       projected scale height h
//  12     -                arm contrast          norm over amplitude           slope
//  13     -                1/inner_taper^2       -                             height factor
//  14     -                clumpiness            -                             -
//  15     -                outer radius          -                             -
//  16     -                1/arm_start^2         -                             -
//  17     -                flocculence           -                             -
@group(0) @binding(0) var<storage, read> p: array<f32>;
@group(0) @binding(1) var<uniform> chunk: Chunk;
// Model coordinates (major, minor) of the pixels at multiples of 16 from the center pixel that are nearest to the chunk's pixels.
@group(0) @binding(2) var<storage, read> blocks: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

const KIND_SERSIC = 0;
const KIND_SPIRAL = 1;
const KIND_FACE_ON = 2;
const KIND_EDGE_ON = 3;
const KIND_LOW = 4;
const KIND_HIGH = 5;
const KIND_THIN_EDGE_ON = 6;
const KIND_THIN = 7;

const PI = 3.14159265358979;
const FAR = 1e30;

var<private> GL_X: array<f32, 8> = array<f32, 8>(
    0.0950125098, 0.2816035508, 0.4580167777, 0.6178762444, 0.7554044084, 0.8656312024, 0.9445750231, 0.9894009350);
var<private> GL_W: array<f32, 8> = array<f32, 8>(
    0.1894506105, 0.1826034150, 0.1691565194, 0.1495959888, 0.1246289713, 0.0951585117, 0.0622535239, 0.0271524594);

// Node `i` of 16 on [-1, 1].
fn gl_node(i: i32) -> f32 {
    return select(GL_X[i / 2], -GL_X[i / 2], (i & 1) == 0);
}

struct Panels {
    at: array<f32, 10>,
    n: i32,
}

// Sorted break points; unused entries hold FAR.
fn panels(lo: f32, hi: f32) -> Panels {
    return Panels(array<f32, 10>(lo, hi, FAR, FAR, FAR, FAR, FAR, FAR, FAR, FAR), 2);
}

// Insert a break point, keeping the list sorted. Written without a loop or a computed index on the left-hand side,
// which the DX12 compiler rejects.
fn cut(q: ptr<function, Panels>, c: f32) {
    if !(c > (*q).at[0] && c < (*q).at[(*q).n - 1]) || (*q).n >= 10 {
        return;
    }
    let a = (*q).at;
    (*q).at = array<f32, 10>(
        a[0],
        min(a[1], max(c, a[0])),
        min(a[2], max(c, a[1])),
        min(a[3], max(c, a[2])),
        min(a[4], max(c, a[3])),
        min(a[5], max(c, a[4])),
        min(a[6], max(c, a[5])),
        min(a[7], max(c, a[6])),
        min(a[8], max(c, a[7])),
        min(a[9], max(c, a[8])),
    );
    (*q).n++;
}

// WGSL allows sin and cos an absolute error of 2^-11, and atan2 4096 ULP. These stay near f32 precision everywhere.
fn sin_quarter(x: f32) -> f32 {
    let z = x * x;
    return x * (1.0 + z * (-1.0 / 6.0 + z * (1.0 / 120.0 + z * (-1.0 / 5040.0 + z * (1.0 / 362880.0 - z / 39916800.0)))));
}

fn wrap_angle(x: f32) -> f32 {
    let k = round(x / (2.0 * PI));
    return (x - k * 6.28125) - k * 0.00193530717958;
}

fn cosine(x: f32) -> f32 {
    return sin_quarter(0.5 * PI - abs(wrap_angle(x)));
}

fn sine(x: f32) -> f32 {
    return cosine(x - 0.5 * PI);
}

fn angle(y: f32, x: f32) -> f32 {
    let ax = abs(x);
    let ay = abs(y);
    let big = max(ax, ay);
    if big == 0.0 {
        return 0.0;
    }
    var t = min(ax, ay) / big;
    var a = 0.0;
    if t > 0.41421356 {
        t = (t - 1.0) / (t + 1.0);
        a = 0.25 * PI;
    }
    let z = t * t;
    a += (((0.0805374449538 * z - 0.138776856032) * z + 0.199777106478) * z - 0.333329491539) * z * t + t;
    if ay > ax {
        a = 0.5 * PI - a;
    }
    if x < 0.0 {
        a = PI - a;
    }
    return select(a, -a, y < 0.0);
}

// x K_1(x) for x >= 0 (Abramowitz & Stegun 9.8.3, 9.8.7 and 9.8.8).
fn x_bessel_k1(x: f32) -> f32 {
    if x < 1e-15 {
        return 1.0;
    }
    if x > 80.0 {
        return 0.0;
    }
    if x <= 2.0 {
        let y = x * x / 14.0625;
        let i1 = x * (0.5 + y * (0.87890594 + y * (0.51498869 + y * (0.15084934 + y * (0.02658733 + y * (0.00301532 + y * 0.00032411))))));
        let t = 0.25 * x * x;
        return x * log(0.5 * x) * i1
            + 1.0 + t * (0.15443144 + t * (-0.67278579 + t * (-0.18156897 + t * (-0.01919402 + t * (-0.00110404 - t * 0.00004686)))));
    }
    let t = 2.0 / x;
    return sqrt(x) * exp(-x)
        * (1.25331414 + t * (0.23498619 + t * (-0.03655620 + t * (0.01504268 + t * (-0.00780353 + t * (0.00325614 - t * 0.00068245))))));
}

fn is_exponential() -> bool {
    return p[9] != 0.0;
}

fn vertical(u: f32) -> f32 {
    let a = abs(u);
    if is_exponential() {
        return exp(-a);
    }
    let e = exp(-2.0 * a);
    return 4.0 * e / ((1.0 + e) * (1.0 + e));
}

// 1 - exp(-x) for x >= 0 without cancellation.
fn one_minus_exp(x: f32) -> f32 {
    if x < 0.2 {
        return x * (1.0 - x * (0.5 - x * (1.0 / 6.0 - x * (1.0 / 24.0 - x * (1.0 / 120.0 - x / 720.0)))));
    }
    return 1.0 - exp(-x);
}

// Integral of the vertical profile from `b0` to `b0 + d` (d >= 0), keeping its relative precision in the tails.
fn vertical_integral(b0: f32, d: f32) -> f32 {
    // Mirror so the upper limit is the one farther from the mid-plane.
    let b = select(b0, -(b0 + d), 2.0 * b0 + d < 0.0);
    let a = b + d;
    if is_exponential() {
        if b >= 0.0 {
            return exp(-b) * one_minus_exp(d);
        }
        return one_minus_exp(a) + one_minus_exp(-b);
    }
    let numerator = 2.0 * one_minus_exp(2.0 * d) / (1.0 + exp(-2.0 * a));
    if b >= 0.0 {
        let e = exp(-2.0 * b);
        return numerator * e / (1.0 + e);
    }
    return numerator / (1.0 + exp(2.0 * b));
}

fn sersic(xm: f32, ym: f32) -> f32 {
    let u = xm * p[3];
    let v = ym * p[4];
    let z2 = u * u + v * v;
    var z = 0.0;
    if z2 > 0.0 {
        z = pow(z2, p[11]);
    }
    return exp(p[10] * (z - 1.0));
}

fn spiral(xm: f32, ym: f32) -> f32 {
    let arms = p[10];
    let winding = p[11];
    let inv_taper2 = p[13];
    let clumpiness = p[14];
    let outer = p[15];
    let inv_start2 = p[16];
    let floc = p[17];
    let u = xm * p[3];
    let v = ym * p[4];
    let r2 = u * u + v * v;
    let r = sqrt(r2);
    if outer > 0.0 && r >= outer {
        return 0.0;
    }
    let phi = angle(v, u);
    let log_r = log(1.0 + 4.0 * r);
    let c1 = cosine(arms * (phi - winding * log_r));
    let c2 = 2.0 * c1 * c1 - 1.0;
    var contrast = p[12];
    if inv_start2 > 0.0 {
        contrast *= one_minus_exp(r2 * inv_start2);
    }
    var pattern = 0.72 * c1 + 0.28 * c2;
    if floc > 0.0 {
        let psi_spur = 2.0 * arms * (phi - 0.68 * winding * log_r) + 0.9;
        let psi_branch = 3.0 * arms * (phi - 1.35 * winding * log_r) - 0.6;
        let shear = sine(2.3 * r - 4.0 * phi + 0.4) * cosine(5.0 * phi - 3.7 * winding * log_r + 1.2);
        let spur = 0.5 * cosine(psi_spur) + 0.3 * cosine(psi_branch) + 0.4 * shear;
        pattern = (1.0 - 0.35 * floc) * pattern + 0.65 * floc * spur;
    }
    var value = exp(-r) * max(1.0 + contrast * pattern, 0.0);
    if inv_taper2 > 0.0 {
        value *= 1.0 - 0.75 * exp(-r2 * inv_taper2);
    }
    if outer > 0.0 {
        let t = r / outer;
        let fade = (1.0 - t) * (1.0 + t);
        value *= fade * fade;
    }
    if clumpiness > 0.0 {
        let ridge = max(c1, 0.0);
        let w = cosine(3.0 * phi + 1.9 * r + 0.3) + 0.75 * sine(5.0 * phi - 3.1 * r + 1.1) + 0.55 * cosine(9.0 * phi + 4.7 * r - 0.7)
            + 0.4 * sine(14.0 * phi - 2.3 * r + 2.4);
        value *= 1.0 + clumpiness * ridge * ridge * clamp(0.5 + 0.28 * w, 0.0, 1.5);
    }
    return value;
}

// Disk below the thickness at which the radial integral becomes the smoother one: integrate over height.
fn disk_low(xm: f32, ym: f32) -> f32 {
    let inv_hr = p[3];
    let shift = p[11];
    let y0 = abs(ym) * p[10];
    let star = y0 / shift;
    let width = max(2.0 / (inv_hr * shift), 0.25);
    var q = panels(0.0, select(18.0, 30.0, is_exponential()));
    cut(&q, 1.5);
    cut(&q, 5.0);
    cut(&q, star - width);
    cut(&q, star);
    cut(&q, star + width);
    var sum = 0.0;
    for (var k = 0; k < q.n - 1; k++) {
        let mid = 0.5 * (q.at[k] + q.at[k + 1]);
        let half = 0.5 * (q.at[k + 1] - q.at[k]);
        var part = 0.0;
        for (var i = 0; i < 16; i++) {
            let u = mid + half * gl_node(i);
            let d1 = y0 - u * shift;
            let d2 = y0 + u * shift;
            part += GL_W[i / 2] * vertical(u) * (exp(-sqrt(xm * xm + d1 * d1) * inv_hr) + exp(-sqrt(xm * xm + d2 * d2) * inv_hr));
        }
        sum += part * half;
    }
    return p[12] * sum;
}

// Thicker or steeper disks: integrate over the radial coordinate along the sight line.
fn disk_high(xm: f32, ym: f32) -> f32 {
    let slope = p[11];
    let xr = abs(xm) * p[3];
    if xr > 45.0 {
        return 0.0;
    }
    let z = ym * p[4] * p[10];
    let v_max = sqrt(32.0 * (32.0 + 2.0 * xr));
    let w_r = min(2.0 + sqrt(xr), v_max);
    var q = panels(-v_max, v_max);
    cut(&q, -w_r);
    cut(&q, 0.0);
    cut(&q, w_r);
    if slope > 1e-12 {
        let w_v = min(3.0 / slope, v_max);
        cut(&q, z / slope - w_v);
        cut(&q, z / slope);
        cut(&q, z / slope + w_v);
    }
    var sum = 0.0;
    for (var k = 0; k < q.n - 1; k++) {
        let mid = 0.5 * (q.at[k] + q.at[k + 1]);
        let half = 0.5 * (q.at[k + 1] - q.at[k]);
        var part = 0.0;
        for (var i = 0; i < 16; i++) {
            let v = mid + half * gl_node(i);
            part += GL_W[i / 2] * exp(-sqrt(xr * xr + v * v)) * vertical(z - v * slope);
        }
        sum += part * half;
    }
    return p[12] * sum;
}

fn profile(kind: i32, xm: f32, ym: f32) -> f32 {
    switch kind {
        case KIND_SERSIC: {
            return sersic(xm, ym);
        }
        case KIND_SPIRAL: {
            return spiral(xm, ym);
        }
        case KIND_FACE_ON: {
            return exp(-sqrt(xm * xm + ym * ym) * p[3]);
        }
        case KIND_EDGE_ON: {
            return p[12] * x_bessel_k1(abs(xm) * p[3]) * vertical(ym * p[4]);
        }
        case KIND_LOW: {
            return disk_low(xm, ym);
        }
        default: {
            return disk_high(xm, ym);
        }
    }
}

// Range of minor-axis coordinate with |offset - slope * v| <= 1/2.
fn chord_bounds(offset: f32, slope: f32) -> vec2<f32> {
    if abs(slope) < 1e-12 {
        return vec2<f32>(-FAR, FAR);
    }
    let a = (offset - 0.5) / slope;
    let b = (offset + 0.5) / slope;
    return vec2<f32>(min(a, b), max(a, b));
}

// Light of a thin disk between minor coordinates `lo` and `lo + d` (scale heights) at major coordinate `ur` (scale radii).
fn thin_chord(kind: i32, ur: f32, lo: f32, d: f32) -> f32 {
    let r = p[10];
    if kind == KIND_THIN_EDGE_ON {
        return r * x_bessel_k1(abs(ur)) * vertical_integral(lo, d);
    }
    let slope = p[12];
    let z0 = lo * p[13];
    let dz = d * p[13];
    var q = panels(-32.0, 32.0);
    cut(&q, -12.0);
    cut(&q, -3.0);
    cut(&q, 0.0);
    cut(&q, 3.0);
    cut(&q, 12.0);
    cut(&q, z0 / slope);
    cut(&q, (z0 + dz) / slope);
    var sum = 0.0;
    for (var k = 0; k < q.n - 1; k++) {
        let mid = 0.5 * (q.at[k] + q.at[k + 1]);
        let half = 0.5 * (q.at[k + 1] - q.at[k]);
        var part = 0.0;
        for (var i = 0; i < 16; i++) {
            let t = mid + half * gl_node(i);
            part += GL_W[i / 2] * vertical_integral(z0 - slope * t, dz) * exp(-sqrt(ur * ur + t * t));
        }
        sum += part * half;
    }
    return 0.5 * r * sum;
}

// Exact pixel integral of a thin disk (`projected_pixel`). Lengths along the major axis are relative to the pixel
// center `xm`, which keeps subpixel precision far from the galaxy center.
fn thin_pixel(kind: i32, xm: f32, ym: f32) -> f32 {
    let c = p[1];
    let s = p[2];
    let r = p[10];
    let h = p[11];
    let reach = 0.5 * (abs(c) + abs(s));
    let lo = max(-reach, -32.0 * r - xm);
    let hi = min(reach, 32.0 * r - xm);
    if lo >= hi || abs(ym) - reach > 32.0 * h {
        return 0.0;
    }
    let ox = -s * ym;
    let oy = c * ym;
    let corner = 0.5 * (abs(c) - abs(s));
    var q = panels(lo, hi);
    cut(&q, corner);
    cut(&q, -corner);
    if abs(c) > 1e-12 {
        cut(&q, (ox - 0.5) / c);
        cut(&q, (ox + 0.5) / c);
    }
    if abs(s) > 1e-12 {
        cut(&q, (oy - 0.5) / s);
        cut(&q, (oy + 0.5) / s);
    }
    cut(&q, -xm);
    var sum = 0.0;
    for (var k = 0; k < q.n - 1; k++) {
        let mid = 0.5 * (q.at[k] + q.at[k + 1]);
        let half = 0.5 * (q.at[k + 1] - q.at[k]);
        if half < 1e-6 {
            continue;
        }
        var part = 0.0;
        for (var i = 0; i < 16; i++) {
            let e = mid + half * gl_node(i);
            let bx = chord_bounds(ox - e * c, -s);
            let by = chord_bounds(oy - e * s, c);
            let low = max(max(bx.x, by.x) / h, -32.0);
            let high = min(min(bx.y, by.y) / h, 32.0);
            if high > low {
                part += GL_W[i / 2] * thin_chord(kind, (xm + e) / r, low, high - low);
            }
        }
        sum += part * half;
    }
    return sum;
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= chunk.width || id.y >= chunk.rows {
        return;
    }
    let kind = i32(p[0]);
    let x = chunk.x + i32(id.x);
    let y = chunk.y + i32(id.y);
    // The host rotates block centers in f64. Only offsets of at most 8 pixels are rotated here, so f32 rounding stays
    // far below a pixel however far the galaxy center is, even when the compiler reorders the arithmetic.
    let bx = (x + 8) >> 4u;
    let by = (y + 8) >> 4u;
    let bx0 = (chunk.x + 8) >> 4u;
    let stride = ((chunk.x + i32(chunk.width) + 7) >> 4u) - bx0 + 1;
    let block = blocks[(by - ((chunk.y + 8) >> 4u)) * stride + bx - bx0];
    let lx = f32(x - 16 * bx);
    let ly = f32(y - 16 * by);
    let xm = block.x + (lx * p[1] + ly * p[2]);
    let ym = block.y + (ly * p[1] - lx * p[2]);
    let ix = f32(x);
    let iy = f32(y);
    var value = 0.0;
    if kind >= KIND_THIN_EDGE_ON {
        value = thin_pixel(kind, xm, ym);
    } else if ix >= p[5] && ix <= p[6] && iy >= p[7] && iy <= p[8] {
        // Two-point Gauss quadrature per axis near the center.
        let g = 0.288675134594813;
        let c = p[1];
        let s = p[2];
        for (var k = 0; k < 4; k++) {
            let dx = select(-g, g, (k & 1) == 1);
            let dy = select(-g, g, k >= 2);
            value += 0.25 * profile(kind, xm + dx * c + dy * s, ym + dy * c - dx * s);
        }
    } else {
        value = profile(kind, xm, ym);
    }
    out[id.y * chunk.width + id.x] = value;
}
