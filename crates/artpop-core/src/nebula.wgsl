// Emission measure through resolved H II regions: the f32 twin of nebula::Blob::value. noise.wgsl and the constants
// REACH, NOISE_RMS and DEPTH_STEPS are added by nebula_gpu.rs.

struct Stamp {
    dx0: f32,        // first sample relative to the region centre, pixels
    dy0: f32,
    stride: f32,
    r: f32,
    cavity: f32,
    sigma: f32,
    seed: u32,
    nx: u32,
    start: u32,      // index of the first sample in the output
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

struct Batch { stamps: u32, samples: u32, row: u32, pad: u32 }

@group(0) @binding(0) var<storage, read> stamps: array<Stamp>;
@group(0) @binding(1) var<uniform> batch: Batch;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

fn noise(p: vec3<f32>, seed: u32) -> f32 {
    let f = floor(p);
    let q = p - f;
    let i = vec3<i32>(f);
    let u = fade(q.x);
    let v = fade(q.y);
    let w = fade(q.z);
    var s = 0.0;
    for (var dx = 0; dx < 2; dx++) {
        for (var dy = 0; dy < 2; dy++) {
            for (var dz = 0; dz < 2; dz++) {
                let k = select(1.0 - u, u, dx == 1) * select(1.0 - v, v, dy == 1) * select(1.0 - w, w, dz == 1);
                s += k * tgrad(thash(i.x + dx, i.y + dy, i.z + dz, seed), q.x - f32(dx), q.y - f32(dy), q.z - f32(dz));
            }
        }
    }
    return s / NOISE_RMS;
}

fn kolmogorov(p: vec3<f32>, seed: u32) -> f32 {
    var s = 0.0;
    var f = 1.0;
    var a = 0.698;
    for (var o = 0u; o < 3u; o++) {
        s += a * noise(f * p + vec3<f32>(3.1, 9.7, 1.3), seed ^ (o + 1u));
        f *= 2.0;
        a *= 0.794;
    }
    return s;
}

fn value(s: Stamp, px: f32, py: f32) -> f32 {
    let d = vec2<f32>(px, py) / s.r;
    let b2 = dot(d, d);
    if (b2 >= REACH * REACH) { return 0.0; }
    let zmax = sqrt(REACH * REACH - b2);
    let step = 2.0 * zmax / f32(DEPTH_STEPS);
    let soft = min(s.r, 20.0);
    var sum = 0.0;
    for (var k = 0; k < DEPTH_STEPS; k++) {
        let p = vec3<f32>(d, -zmax + (f32(k) + 0.5) * step);
        let r = max(sqrt(b2 + p.z * p.z), 1e-6);
        let g = kolmogorov(p / r, s.seed ^ 8u);
        let edge = min(exp(-2.0 / 3.0 * s.sigma * clamp(g, -2.0, 2.0)), REACH - 0.05);
        let outer = clamp((edge - r) * soft + 0.5, 0.0, 1.0);
        if (outer == 0.0) { continue; }
        let inner = clamp((r - s.cavity * edge) * soft + 0.5, 0.0, 1.0);
        sum += outer * inner * exp(2.0 * s.sigma * kolmogorov(2.0 * p, s.seed));
    }
    return sum * step;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = id.y * batch.row + id.x;
    if (n >= batch.samples) { return; }
    // Last stamp that starts at or before this sample.
    var lo = 0u;
    var hi = batch.stamps;
    while (hi - lo > 1u) {
        let mid = (lo + hi) / 2u;
        if (stamps[mid].start <= n) { lo = mid; } else { hi = mid; }
    }
    let s = stamps[lo];
    let k = n - s.start;
    out[n] = value(s, s.dx0 + f32(k % s.nx) * s.stride, s.dy0 + f32(k / s.nx) * s.stride);
}
