// Integer hash, gradient and fade of the gradient noise; the f32 twins of dust_los::{hash, grad, fade}.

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
