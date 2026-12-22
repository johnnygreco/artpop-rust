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

// Layout written by `pack` in gpu.rs.
@group(0) @binding(0) var<storage, read> p: array<f32>;
@group(0) @binding(1) var<uniform> chunk: Chunk;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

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

fn panels(lo: f32, hi: f32) -> Panels {
    var q: Panels;
    q.at[0] = lo;
    q.at[1] = hi;
    q.n = 2;
    return q;
}

// Insert a break point, keeping the list sorted.
fn cut(q: ptr<function, Panels>, c: f32) {
    let last = (*q).n - 1;
    if !(c > (*q).at[0] && c < (*q).at[last]) || (*q).n >= 10 {
        return;
    }
    var j = last;
    (*q).at[j + 1] = (*q).at[j];
    while j > 0 && (*q).at[j - 1] > c {
        (*q).at[j] = (*q).at[j - 1];
        j--;
    }
    (*q).at[j] = c;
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
    return p[14] != 0.0;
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
    let u = xm * p[7];
    let v = ym * p[8];
    let z2 = u * u + v * v;
    var z = 0.0;
    if z2 > 0.0 {
        z = pow(z2, p[16]);
    }
    return exp(p[15] * (z - 1.0));
}

fn spiral(xm: f32, ym: f32) -> f32 {
    let arms = p[15];
    let winding = p[16];
    let inv_taper2 = p[18];
    let clumpiness = p[19];
    let outer = p[20];
    let inv_start2 = p[21];
    let floc = p[22];
    let u = xm * p[7];
    let v = ym * p[8];
    let r2 = u * u + v * v;
    let r = sqrt(r2);
    if outer > 0.0 && r >= outer {
        return 0.0;
    }
    let phi = angle(v, u);
    let log_r = log(1.0 + 4.0 * r);
    let c1 = cosine(arms * (phi - winding * log_r));
    let c2 = 2.0 * c1 * c1 - 1.0;
    var contrast = p[17];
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
    let inv_hr = p[7];
    let shift = p[16];
    let y0 = abs(ym) * p[15];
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
    return p[17] * sum;
}

// Thicker or steeper disks: integrate over the radial coordinate along the sight line.
fn disk_high(xm: f32, ym: f32) -> f32 {
    let slope = p[16];
    let xr = abs(xm) * p[7];
    if xr > 45.0 {
        return 0.0;
    }
    let z = ym * p[8] * p[15];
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
    return p[17] * sum;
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
            return exp(-sqrt(xm * xm + ym * ym) * p[7]);
        }
        case KIND_EDGE_ON: {
            return p[17] * x_bessel_k1(abs(xm) * p[7]) * vertical(ym * p[8]);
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
    let r = p[15];
    if kind == KIND_THIN_EDGE_ON {
        return r * x_bessel_k1(abs(ur)) * vertical_integral(lo, d);
    }
    let slope = p[17];
    let z0 = lo * p[18];
    let dz = d * p[18];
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
    let c = p[1] + p[2];
    let s = p[3] + p[4];
    let r = p[15];
    let h = p[16];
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
    let ix = f32(chunk.x + i32(id.x));
    let iy = f32(chunk.y + i32(id.y));
    // The high parts of the direction cosines have 10 fractional bits, so these products and their cancelling
    // difference are exact for offsets up to 8192 pixels.
    let xm = (ix * p[1] + iy * p[3]) + ((ix * p[2] + iy * p[4]) - p[5]);
    let ym = (iy * p[1] - ix * p[3]) + ((iy * p[2] - ix * p[4]) - p[6]);
    var value = 0.0;
    if kind >= KIND_THIN_EDGE_ON {
        value = thin_pixel(kind, xm, ym);
    } else if ix >= p[9] && ix <= p[10] && iy >= p[11] && iy <= p[12] {
        // Two-point Gauss quadrature per axis near the center.
        let g = 0.288675134594813;
        let c = p[1] + p[2];
        let s = p[3] + p[4];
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
