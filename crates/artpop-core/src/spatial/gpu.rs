//! Optional GPU evaluation of smooth light (`--features gpu`): Sérsic, spiral and disk profiles in f32 through wgpu.
//!
//! The kernel mirrors [`PreparedModel::add_smooth_row_range`] and [`PreparedModel::add_row_range`]. The few pixels that
//! the CPU refines recursively at a central cusp are computed by that same f64 code here too. Accumulation, dust and
//! flux sums stay on the host in f64, so backends differ only in the per-pixel profile.

use super::*;
use crate::gpu::{Kernel, gpu_err};
use std::ops::Range;
use std::sync::{Mutex, OnceLock};
use wgpu::util::DeviceExt;

const PARAMS: usize = 24;
/// Largest offset between a pixel and the model center for which pixel coordinates stay exact in f32.
const MAX_OFFSET: f64 = 1e6;

struct Shared {
    kernel: Kernel,
    /// One dispatch at a time keeps timings meaningful and GPU memory bounded. Never held across rayon work.
    busy: Mutex<()>,
}

/// The process-wide device and pipeline: creating them costs far more than rendering one band.
fn shared() -> Result<&'static Shared> {
    static SHARED: OnceLock<Result<Shared>> = OnceLock::new();
    SHARED
        .get_or_init(|| {
            let kernel = pollster::block_on(Kernel::new("smooth light", include_str!("smooth.wgsl")))?;
            Ok(Shared { kernel, busy: Mutex::new(()) })
        })
        .as_ref()
        .map_err(Clone::clone)
}

/// Approximate CPU cost of one pixel in core-nanoseconds, or `None` when the kernel does not implement the model.
/// Plummer, King, Gaussian and flat profiles cost less than transferring the result, so they stay on the CPU.
fn cpu_cost(m: &PreparedModel, integrate: bool) -> Option<f64> {
    let (x0, y0, amplitude, cost) = match m.kind {
        PreparedKind::Sersic { x0, y0, amplitude, .. } => (x0, y0, amplitude, 150.0),
        PreparedKind::Spiral { x0, y0, amplitude, .. } => (x0, y0, amplitude, 500.0),
        PreparedKind::Disk { x0, y0, amplitude, proj, .. } => {
            let inclined = matches!(proj, DiskProjection::InclinedLow { .. } | DiskProjection::InclinedHigh { .. });
            let cost = match (inclined, integrate && m.projected_axes().is_some()) {
                (true, true) => 250_000.0,
                (true, false) => 25_000.0,
                (false, true) => 5_000.0,
                (false, false) => 150.0,
            };
            (x0, y0, amplitude, cost)
        }
        _ => return None,
    };
    (amplitude != 0.0 && x0.abs() < MAX_OFFSET && y0.abs() < MAX_OFFSET).then_some(cost)
}

/// Whether the kernel implements `m`.
pub fn supports(m: &PreparedModel) -> bool {
    cpu_cost(m, false).is_some()
}

/// Whether `pixels` pixels of `m` take the CPU long enough (20 core-seconds) to repay GPU start-up and transfers.
pub fn worthwhile(m: &PreparedModel, integrate: bool, pixels: usize) -> bool {
    cpu_cost(m, integrate).is_some_and(|ns| ns * pixels as f64 > 2e10)
}

/// Split a direction cosine so that its high part times a pixel offset is exact in f32.
fn split(v: f64) -> [f64; 2] {
    let hi = (v * 1024.0).round() / 1024.0;
    [hi, v - hi]
}

fn pack(m: &PreparedModel, integrate: bool, center: (f64, f64)) -> [f32; PARAMS] {
    let mut p = [0f64; PARAMS];
    let (x0, y0, c, s) = match m.kind {
        PreparedKind::Sersic { x0, y0, c_r, s_r, .. } | PreparedKind::Spiral { x0, y0, c_r, s_r, .. } => {
            let inv = c_r.hypot(s_r);
            (x0, y0, c_r / inv, s_r / inv)
        }
        PreparedKind::Disk { x0, y0, cos_t, sin_t, .. } => (x0, y0, cos_t, sin_t),
        _ => unreachable!("unsupported model"),
    };
    let (fx, fy) = (x0 - center.0, y0 - center.1);
    p[1..3].copy_from_slice(&split(c));
    p[3..5].copy_from_slice(&split(s));
    p[5] = fx * c + fy * s;
    p[6] = fy * c - fx * s;
    // An empty box unless the core is integrated.
    p[9..13].copy_from_slice(&[1.0, 0.0, 1.0, 0.0]);
    if integrate && let Some(core) = m.core() {
        for (k, f) in [(9, fx), (11, fy)] {
            p[k] = (f - core.radius).ceil();
            p[k + 1] = (f + core.radius).floor();
        }
    }
    match m.kind {
        PreparedKind::Sersic { c_r, s_r, neg_s_b, c_b, neg_bn, pow, .. } => {
            p[7] = c_r.hypot(s_r);
            p[8] = neg_s_b.hypot(c_b);
            p[15] = neg_bn;
            p[16] = match pow {
                SersicPower::Half => 1.0,
                SersicPower::One => 0.5,
                SersicPower::Two => 0.25,
                SersicPower::Three => 0.5 / 3.0,
                SersicPower::Four => 0.125,
                SersicPower::General(v) => v,
            };
        }
        PreparedKind::Spiral {
            c_r, s_r, neg_s_b, c_b, arms, winding, arm_contrast, inv_taper2, clumpiness, outer_radius, inv_arm_start2, flocculence, ..
        } => {
            p[0] = 1.0;
            p[7] = c_r.hypot(s_r);
            p[8] = neg_s_b.hypot(c_b);
            p[15..23].copy_from_slice(&[arms, winding, arm_contrast, inv_taper2, clumpiness, outer_radius, inv_arm_start2, flocculence]);
        }
        PreparedKind::Disk { amplitude, scale_radius, inv_hr, inv_hz, vertical_profile, proj, .. } => {
            p[7] = inv_hr;
            p[8] = inv_hz;
            p[14] = f64::from(vertical_profile == VerticalProfile::Exponential);
            if let Some((.., r, h)) = m.projected_axes().filter(|_| integrate) {
                p[0] = if matches!(proj, DiskProjection::EdgeOn) { 6.0 } else { 7.0 };
                let (slope, factor) = match proj {
                    DiskProjection::InclinedLow { shift, .. } => (r / shift, r / shift),
                    DiskProjection::InclinedHigh { z_slope, .. } => (z_slope, 1.0),
                    _ => (1.0, 1.0),
                };
                p[15..19].copy_from_slice(&[r, h, slope, factor]);
            } else {
                match proj {
                    DiskProjection::FaceOn => p[0] = 2.0,
                    DiskProjection::EdgeOn => {
                        p[0] = 3.0;
                        p[17] = scale_radius * inv_hz;
                    }
                    DiskProjection::InclinedLow { inv_cos, shift, norm } => {
                        p[0] = 4.0;
                        p[15..18].copy_from_slice(&[inv_cos, shift, norm / amplitude]);
                    }
                    DiskProjection::InclinedHigh { inv_sin, z_slope, norm } => {
                        p[0] = 5.0;
                        p[15..18].copy_from_slice(&[inv_sin, z_slope, norm / amplitude]);
                    }
                }
            }
        }
        _ => {}
    }
    p.map(|v| v as f32)
}

/// One model bound to the GPU.
pub struct GpuModel<'a> {
    model: &'a PreparedModel,
    integrate: bool,
    shared: &'static Shared,
    params: wgpu::Buffer,
    chunk: wgpu::Buffer,
    center: (f64, f64),
    amplitude: f64,
    /// Pixels per dispatch, adapted to stay well under OS GPU watchdog limits.
    budget: usize,
}

impl<'a> GpuModel<'a> {
    /// Bind a model for which [`supports`] holds. `integrate` selects [`PreparedModel::add_smooth_row_range`] over
    /// [`PreparedModel::add_row_range`].
    pub fn new(model: &'a PreparedModel, integrate: bool) -> Result<GpuModel<'a>> {
        let (x0, y0, amplitude) = match model.kind {
            PreparedKind::Sersic { x0, y0, amplitude, .. } | PreparedKind::Spiral { x0, y0, amplitude, .. } | PreparedKind::Disk { x0, y0, amplitude, .. }
                if supports(model) =>
            {
                (x0, y0, amplitude)
            }
            _ => return Err(gpu_err("The GPU kernel does not implement this profile.")),
        };
        let shared = shared()?;
        let center = (x0.round(), y0.round());
        let device = &shared.kernel.device;
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("smooth params"),
            contents: bytemuck::cast_slice(&pack(model, integrate, center)),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let chunk = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("smooth chunk"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Ok(GpuModel { model, integrate, shared, params, chunk, center, amplitude, budget: 1 << 14 })
    }

    /// Factor that converts the values from [`GpuModel::eval`] to the model's units.
    pub fn amplitude(&self) -> f64 {
        self.amplitude
    }

    /// Profile over amplitude on pixels `xs` x `ys`, row-major.
    pub fn eval(&mut self, xs: Range<usize>, ys: Range<usize>) -> Result<Vec<f32>> {
        let kernel = &self.shared.kernel;
        let width = xs.len();
        let mut out = Vec::with_capacity(width * ys.len());
        if width == 0 {
            return Ok(out);
        }
        let limit = (kernel.limits.max_storage_buffer_binding_size.min(kernel.limits.max_buffer_size) / 4).min(1 << 24) as usize;
        let mut y = ys.start;
        while y < ys.end {
            let rows = (self.budget.min(limit) / width).clamp(1, (ys.end - y).min(65_535));
            let origin = [xs.start as i64 - self.center.0 as i64, y as i64 - self.center.1 as i64].map(|v| v as i32);
            let dt = {
                let _busy = self.shared.busy.lock().unwrap_or_else(|e| e.into_inner());
                kernel.queue.write_buffer(&self.chunk, 0, bytemuck::cast_slice(&[origin[0], origin[1], width as i32, rows as i32]));
                let t0 = std::time::Instant::now();
                kernel.run(&[&self.params, &self.chunk], (width * rows * 4) as u64, (width.div_ceil(64) as u32, rows as u32), |v| out.extend_from_slice(v))?;
                t0.elapsed().as_secs_f64()
            };
            y += rows;
            if dt < 0.1 {
                self.budget = (self.budget * 4).min(limit);
            } else if dt > 0.4 {
                self.budget = (self.budget / 2).max(1);
            }
        }
        if let Some(i) = out.iter().position(|v| !v.is_finite()) {
            return Err(gpu_err(format!("The GPU returned a non-finite value at pixel ({}, {}).", xs.start + i % width, ys.start + i / width)));
        }
        self.refine(&xs, &ys, &mut out);
        Ok(out)
    }

    /// Replace the pixels that the CPU refines at a central cusp.
    fn refine(&self, xs: &Range<usize>, ys: &Range<usize>, out: &mut [f32]) {
        let Some(core) = self.model.core().filter(|_| self.integrate && self.model.projected_axes().is_none()) else { return };
        let [a, b, c, d] = core.metric;
        let span = |r: &Range<usize>, x0: f64| {
            let clip = |v: f64| (v.max(0.0) as usize).clamp(r.start, r.end);
            clip((x0 - core.radius).ceil())..clip((x0 + core.radius).floor() + 1.0)
        };
        for y in span(ys, core.y0) {
            for x in span(xs, core.x0) {
                let (dx, dy) = (x as f64 - core.x0, y as f64 - core.y0);
                let (u, v) = (a * dx + b * dy, c * dx + d * dy);
                if u * u + v * v < 2.25 {
                    let value = self.model.add_smooth_row_range(y as f64, x, &mut [0.0]);
                    out[(y - ys.start) * xs.len() + x - xs.start] = (value / self.amplitude) as f32;
                }
            }
        }
    }
}

/// GPU version of [`WeightGrid::from_model`]; terms of a sum that the kernel does not implement run on the CPU.
pub fn weight_grid(model: &Model, width: usize, height: usize, max_pixels: u64) -> Result<WeightGrid> {
    let mut weights = mem::zeroed_f64(checked_pixels(width, height, max_pixels)?);
    add_points(&model.prepare()?, width, &mut weights)?;
    WeightGrid::from_weights(width, height, weights)
}

fn add_points(m: &PreparedModel, width: usize, weights: &mut [f64]) -> Result<()> {
    if matches!(m.kind, PreparedKind::Sum) {
        return m.children.iter().try_for_each(|c| add_points(c, width, weights));
    }
    if !supports(m) {
        weights.par_chunks_mut(width).enumerate().for_each(|(y, row)| {
            m.add_row_range(y as f64, 0, row);
        });
        return Ok(());
    }
    let mut gpu = GpuModel::new(m, false)?;
    let rows = ((1 << 24) / width).max(1);
    for (k, block) in weights.chunks_mut(width * rows).enumerate() {
        let v = gpu.eval(0..width, k * rows..k * rows + block.len() / width)?;
        block.par_chunks_mut(mem::PAR_CHUNK).zip(v.par_chunks(mem::PAR_CHUNK)).for_each(|(dst, src)| {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d += f64::from(s) * gpu.amplitude;
            }
        });
    }
    Ok(())
}

/// Whether building a grid on the GPU repays its start-up cost (see [`worthwhile`]).
pub fn grid_worthwhile(model: &Model, pixels: usize) -> bool {
    fn any(m: &PreparedModel, pixels: usize) -> bool {
        worthwhile(m, false, pixels) || m.children.iter().any(|c| any(c, pixels))
    }
    model.prepare().is_ok_and(|m| any(&m, pixels))
}

/// Adapter name and API, starting the device if needed.
pub fn adapter() -> Result<&'static str> {
    Ok(&shared()?.kernel.adapter)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn disk(x0: f64, y0: f64, scale_radius: f64, scale_height: f64, inclination_deg: f64, theta: f64, vertical_profile: VerticalProfile) -> Model {
        Model::Disk { x0, y0, amplitude: 3e-7, scale_radius, scale_height, inclination_deg, theta, vertical_profile }
    }

    /// Every kernel branch against the f64 path: pixel by pixel relative to the brightest pixel and to the pixel itself, and in total.
    #[test]
    fn gpu_matches_cpu_within_f32_tolerance() {
        if let Err(e) = shared() {
            assert!(e.message.starts_with("No GPU adapter"), "{}", e.message);
            eprintln!("skipping: {}", e.message);
            return;
        }
        let (w, h) = (160usize, 96usize);
        let (x0, y0) = (79.3, 47.8);
        let mut cases: Vec<(String, Model)> = Vec::new();
        for n in [0.5, 1.0, 2.0, 2.7, 3.0, 4.0, 8.0] {
            for (r_eff, ellip) in [(30.0, 0.3), (1.5, 0.8)] {
                cases.push((format!("sersic n={n} r={r_eff}"), Model::Sersic { x0, y0, amplitude: 2e5, r_eff, n, ellip, theta: 0.7 }));
            }
        }
        for (scale_radius, extra) in [(18.0, 0.0), (18.0, 0.6), (4.0, 0.6)] {
            cases.push((
                format!("spiral {scale_radius} {extra}"),
                Model::Spiral {
                    x0,
                    y0,
                    amplitude: 4.0,
                    scale_radius,
                    arms: 3,
                    pitch_deg: 9.0,
                    arm_contrast: 0.8,
                    ellip: 0.3,
                    theta: 2.1,
                    inner_taper: extra,
                    clumpiness: extra,
                    outer_radius: 5.0 * extra,
                    arm_start_radius: extra,
                    flocculence: extra,
                },
            ));
        }
        for vp in [VerticalProfile::Sech2, VerticalProfile::Exponential] {
            for (hr, hz) in [(20.0, 8.0), (14.0, 1.0), (3.0, 1.0), (40.0, 0.3)] {
                for inc in [0.0, 35.0, 75.0, 87.0, 89.5, 90.0] {
                    for theta in [0.0, 0.4] {
                        cases.push((format!("disk {hr} {hz} i={inc} pa={theta} {vp:?}"), disk(x0, y0, hr, hz, inc, theta, vp)));
                    }
                }
            }
        }
        // A frame far from the galaxy center.
        cases.push(("offset disk".into(), disk(-6000.4, -3000.2, 1500.0, 40.0, 80.0, 0.4637, VerticalProfile::Sech2)));
        cases.push(("offset thin disk".into(), disk(-6000.4, -3000.2, 1500.0, 4.0, 89.9, 0.4637, VerticalProfile::Sech2)));
        let mut worst = [(0.0f64, String::new()), (0.0, String::new()), (0.0, String::new())];
        for (name, model) in &cases {
            let m = model.prepare().unwrap();
            for integrate in [false, true] {
                let cpu: Vec<f64> = (0..h)
                    .into_par_iter()
                    .flat_map_iter(|y| {
                        let mut row = vec![0.0; w];
                        if integrate {
                            m.add_smooth_row_range(y as f64, 0, &mut row)
                        } else {
                            m.add_row_range(y as f64, 0, &mut row)
                        };
                        row
                    })
                    .collect();
                let mut g = GpuModel::new(&m, integrate).unwrap();
                // Uneven blocks and an offset column start must not change anything.
                let mut gpu = vec![0.0; w * h];
                for ys in [0..37, 37..h] {
                    for xs in [0..53, 53..w] {
                        let v = g.eval(xs.clone(), ys.clone()).unwrap();
                        for (i, v) in v.into_iter().enumerate() {
                            gpu[(ys.start + i / xs.len()) * w + xs.start + i % xs.len()] = f64::from(v) * g.amplitude();
                        }
                    }
                }
                let peak = cpu.iter().copied().fold(0.0, f64::max);
                let (sum_c, sum_g) = (cpu.iter().sum::<f64>(), gpu.iter().sum::<f64>());
                let abs = cpu.iter().zip(&gpu).map(|(c, g)| (c - g).abs() / peak).fold(0.0, f64::max);
                // Between spiral arms the light is a small difference of large terms, where only the absolute error means anything.
                let relative = !matches!(model, Model::Spiral { .. });
                let rel = cpu.iter().zip(&gpu).filter(|(c, _)| relative && **c > 1e-6 * peak).map(|(c, g)| (c - g).abs() / c).fold(0.0, f64::max);
                for (slot, v) in worst.iter_mut().zip([abs, rel, (sum_g / sum_c - 1.0).abs()]) {
                    if v > slot.0 {
                        *slot = (v, format!("{name} integrate={integrate}"));
                    }
                }
            }
        }
        eprintln!("GPU vs CPU: largest difference over peak, relative difference, relative flux difference: {worst:?}");
        assert!(worst[0].0 < 1e-5 && worst[1].0 < 1e-4 && worst[2].0 < 1e-5, "{worst:?}");
    }

    #[test]
    fn gpu_weight_grid_matches_cpu() {
        if shared().is_err() {
            return;
        }
        let sum = Model::Sum {
            terms: vec![disk(60.0, 40.0, 12.0, 3.0, 60.0, 0.3, VerticalProfile::Sech2), Model::Gaussian { x0: 20.0, y0: 20.0, amplitude: 1e-7, sigma: 4.0 }],
        };
        let (c, g) = (WeightGrid::from_model(&sum, 121, 81, 1 << 20).unwrap(), weight_grid(&sum, 121, 81, 1 << 20).unwrap());
        assert!((g.total / c.total - 1.0).abs() < 1e-5);
        assert!(c.weights.iter().zip(&g.weights).all(|(a, b)| (a - b).abs() < 1e-5 * 3e-7));
    }
}
