//! Optional GPU evaluation of smooth light (`--features gpu`): Sérsic, spiral and disk profiles in f32 through wgpu.
//!
//! The kernel mirrors [`PreparedModel::add_smooth_row_range`] and [`PreparedModel::add_row_range`]. The few pixels that
//! the CPU refines recursively at a central cusp are computed by that same f64 code here too. Accumulation, dust and
//! flux sums stay on the host in f64, so backends differ only in the per-pixel profile.

use super::*;
use crate::gpu::{Kernel, gpu_err};
use std::ops::Range;
use std::sync::{Mutex, OnceLock};

const PARAMS: usize = 18;
/// Largest distance of a model center from the frame's origin, which keeps pixel offsets exact in f32.
const MAX_OFFSET: f64 = 1e6;

/// The complete shader, as compiled at run time.
fn source() -> String {
    include_str!("smooth.wgsl").to_string()
}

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
            let kernel = pollster::block_on(Kernel::new("smooth light", &source()))?;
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

/// Orientation of a model and its center, split into the nearest pixel and the remaining fraction.
struct Frame {
    pixel: (i64, i64),
    fx: f64,
    fy: f64,
    cos: f64,
    sin: f64,
}

/// Pixels between the block centers that the host rotates in f64; `smooth.wgsl` uses the same number.
const BLOCK: i64 = 16;

impl Frame {
    /// The frame and amplitude of a model that the kernel implements.
    fn new(m: &PreparedModel) -> Option<(Frame, f64)> {
        cpu_cost(m, false)?;
        let (x0, y0, amplitude, c, s) = match m.kind {
            PreparedKind::Sersic { x0, y0, amplitude, c_r, s_r, .. } | PreparedKind::Spiral { x0, y0, amplitude, c_r, s_r, .. } => {
                let inv = c_r.hypot(s_r);
                (x0, y0, amplitude, c_r / inv, s_r / inv)
            }
            PreparedKind::Disk { x0, y0, amplitude, cos_t, sin_t, .. } => (x0, y0, amplitude, cos_t, sin_t),
            _ => return None,
        };
        let (mut fx, mut fy) = (x0 - x0.round(), y0 - y0.round());
        if at_center(fx, fy) {
            (fx, fy) = (0.0, 0.0);
        }
        Some((Frame { pixel: (x0.round() as i64, y0.round() as i64), fx, fy, cos: c, sin: s }, amplitude))
    }

    /// Model coordinates of the block centers around the `size` pixels from `origin` (relative to the center pixel).
    fn blocks(&self, origin: [i64; 2], size: [usize; 2]) -> Vec<f32> {
        let range = |k: usize| (origin[k] + BLOCK / 2).div_euclid(BLOCK)..=(origin[k] + size[k] as i64 - 1 + BLOCK / 2).div_euclid(BLOCK);
        let mut out = Vec::with_capacity(2 * range(0).count() * range(1).count());
        for by in range(1) {
            for bx in range(0) {
                let (dx, dy) = ((bx * BLOCK) as f64 - self.fx, (by * BLOCK) as f64 - self.fy);
                out.extend([dx * self.cos + dy * self.sin, dy * self.cos - dx * self.sin].map(|v| v as f32));
            }
        }
        out
    }
}

/// Pixels per workgroup along x, as in `smooth.wgsl`.
const GROUP: usize = 64;

/// Size of the next dispatch within `width` x `height` remaining pixels: about `budget` pixels, and never more than
/// `max_pixels` in all or `max_groups` workgroups along either axis.
fn tile(width: usize, height: usize, budget: usize, max_pixels: usize, max_groups: usize) -> (usize, usize) {
    let pixels = budget.max(GROUP).min(max_pixels);
    let w = width.min(max_groups.saturating_mul(GROUP)).min(pixels);
    (w, (pixels / w).clamp(1, height.min(max_groups)))
}

/// The parameter block; `smooth.wgsl` documents the slots.
fn pack(m: &PreparedModel, integrate: bool, frame: &Frame) -> [f32; PARAMS] {
    let mut p = [0f64; PARAMS];
    p[1..3].copy_from_slice(&[frame.cos, frame.sin]);
    // An empty box unless the core is integrated.
    p[5..9].copy_from_slice(&[1.0, 0.0, 1.0, 0.0]);
    if integrate && let Some(core) = m.core() {
        for (k, f) in [(5, frame.fx), (7, frame.fy)] {
            p[k] = (f - core.radius).ceil();
            p[k + 1] = (f + core.radius).floor();
        }
    }
    match m.kind {
        PreparedKind::Sersic { c_r, s_r, neg_s_b, c_b, neg_bn, pow, .. } => {
            p[3] = c_r.hypot(s_r);
            p[4] = neg_s_b.hypot(c_b);
            p[10] = neg_bn;
            p[11] = match pow {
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
            p[3] = c_r.hypot(s_r);
            p[4] = neg_s_b.hypot(c_b);
            p[10..18].copy_from_slice(&[arms, winding, arm_contrast, inv_taper2, clumpiness, outer_radius, inv_arm_start2, flocculence]);
        }
        PreparedKind::Disk { amplitude, scale_radius, inv_hr, inv_hz, vertical_profile, proj, .. } => {
            p[3] = inv_hr;
            p[4] = inv_hz;
            p[9] = f64::from(vertical_profile == VerticalProfile::Exponential);
            if let Some((.., r, h)) = m.projected_axes().filter(|_| integrate) {
                p[0] = if matches!(proj, DiskProjection::EdgeOn) { 6.0 } else { 7.0 };
                let (slope, factor) = match proj {
                    DiskProjection::InclinedLow { shift, .. } => (r / shift, r / shift),
                    DiskProjection::InclinedHigh { z_slope, .. } => (z_slope, 1.0),
                    _ => (1.0, 1.0),
                };
                p[10..14].copy_from_slice(&[r, h, slope, factor]);
            } else {
                match proj {
                    DiskProjection::FaceOn => p[0] = 2.0,
                    DiskProjection::EdgeOn => {
                        p[0] = 3.0;
                        p[12] = scale_radius * inv_hz;
                    }
                    DiskProjection::InclinedLow { inv_cos, shift, norm } => {
                        p[0] = 4.0;
                        p[10..13].copy_from_slice(&[inv_cos, shift, norm / amplitude]);
                    }
                    DiskProjection::InclinedHigh { inv_sin, z_slope, norm } => {
                        p[0] = 5.0;
                        p[10..13].copy_from_slice(&[inv_sin, z_slope, norm / amplitude]);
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
    frame: Frame,
    amplitude: f64,
    /// Pixels per dispatch, adapted to stay well under OS GPU watchdog limits.
    budget: usize,
}

impl<'a> GpuModel<'a> {
    /// Bind a model for which [`supports`] holds. `integrate` selects [`PreparedModel::add_smooth_row_range`] over
    /// [`PreparedModel::add_row_range`].
    pub fn new(model: &'a PreparedModel, integrate: bool) -> Result<GpuModel<'a>> {
        let (frame, amplitude) = Frame::new(model).ok_or_else(|| gpu_err("The GPU kernel does not implement this profile."))?;
        let shared = shared()?;
        let kernel = &shared.kernel;
        let (params, chunk) = Kernel::scoped(&kernel.device, || {
            Ok((
                kernel.upload("smooth params", &pack(model, integrate, &frame), wgpu::BufferUsages::STORAGE),
                kernel.upload("smooth chunk", &[0.0; 4], wgpu::BufferUsages::UNIFORM),
            ))
        })?;
        Ok(GpuModel { model, integrate, shared, params, chunk, frame, amplitude, budget: 1 << 14 })
    }

    /// Factor that converts the values from [`GpuModel::eval`] to the model's units.
    pub fn amplitude(&self) -> f64 {
        self.amplitude
    }

    /// Profile over amplitude on pixels `xs` x `ys`, row-major.
    pub fn eval(&mut self, xs: Range<usize>, ys: Range<usize>) -> Result<Vec<f32>> {
        let kernel = &self.shared.kernel;
        let (width, height) = (xs.len(), ys.len());
        let mut out = vec![0f32; width * height];
        if out.is_empty() {
            return Ok(out);
        }
        let limits = &kernel.limits;
        let max_pixels = (limits.max_storage_buffer_binding_size.min(limits.max_buffer_size) / 4).min(1 << 24) as usize;
        let max_groups = limits.max_compute_workgroups_per_dimension as usize;
        let mut y = 0;
        while y < height {
            // One band of tiles: the budget may change between bands, the number of rows not within one.
            let (w, rows) = tile(width, height - y, self.budget, max_pixels, max_groups);
            let mut slowest = 0f64;
            for x in (0..width).step_by(w) {
                let w = w.min(width - x);
                let origin = [(xs.start + x) as i64 - self.frame.pixel.0, (ys.start + y) as i64 - self.frame.pixel.1];
                let blocks = self.frame.blocks(origin, [w, rows]);
                let _busy = self.shared.busy.lock().unwrap_or_else(|e| e.into_inner());
                let t0 = std::time::Instant::now();
                let blocks = Kernel::scoped(&kernel.device, || {
                    kernel.queue.write_buffer(&self.chunk, 0, bytemuck::cast_slice(&[origin[0] as i32, origin[1] as i32, w as i32, rows as i32]));
                    Ok(kernel.upload("smooth blocks", &blocks, wgpu::BufferUsages::STORAGE))
                })?;
                let groups = (w.div_ceil(GROUP) as u32, rows as u32);
                kernel.run(&[&self.params, &self.chunk, &blocks], (w * rows * 4) as u64, groups, |v| {
                    for (row, src) in v.chunks_exact(w).enumerate() {
                        out[(y + row) * width + x..][..w].copy_from_slice(src);
                    }
                })?;
                slowest = slowest.max(t0.elapsed().as_secs_f64());
            }
            y += rows;
            if slowest < 0.1 {
                self.budget = (self.budget * 4).min(max_pixels);
            } else if slowest > 0.4 {
                self.budget = (self.budget / 2).max(GROUP);
            }
        }
        if let Some(i) = out.iter().position(|v| !v.is_finite()) {
            return Err(gpu_err(format!("The GPU returned a non-finite value at pixel ({}, {}).", xs.start + i % width, ys.start + i / width)));
        }
        self.refine(&xs, &ys, &mut out);
        Ok(out)
    }

    /// Replace the pixels that the CPU refines at a central cusp, or the one that contains a point-sampled cusp.
    fn refine(&self, xs: &Range<usize>, ys: &Range<usize>, out: &mut [f32]) {
        if !self.integrate && matches!(self.model.kind, PreparedKind::Sersic { .. }) {
            // A steep Sersic profile amplifies the last bits of the center's position, so take them from the CPU's row.
            if let (Ok(x), Ok(y)) = (usize::try_from(self.frame.pixel.0), usize::try_from(self.frame.pixel.1))
                && xs.contains(&x)
                && ys.contains(&y)
            {
                let mut row = vec![0.0; x + 1];
                self.model.add_row_range(y as f64, 0, &mut row);
                out[(y - ys.start) * xs.len() + x - xs.start] = (row[x] / self.amplitude) as f32;
            }
            return;
        }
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

/// Numbers of terms of `model` that [`weight_grid`] evaluates on the GPU and on the CPU.
pub fn grid_terms(model: &Model) -> Result<(usize, usize)> {
    fn count(m: &PreparedModel) -> (usize, usize) {
        if matches!(m.kind, PreparedKind::Sum) {
            return m.children.iter().map(count).fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        }
        if supports(m) { (1, 0) } else { (0, 1) }
    }
    Ok(count(&model.prepare()?))
}

/// GPU version of [`WeightGrid::from_model`]; terms of a sum that the kernel does not implement run on the CPU.
/// Without any term for the GPU (see [`grid_terms`]) this is the CPU's grid.
pub fn weight_grid(model: &Model, width: usize, height: usize, max_pixels: u64) -> Result<WeightGrid> {
    if grid_terms(model)?.0 == 0 {
        return WeightGrid::from_model(model, width, height, max_pixels);
    }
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

    fn centered_spiral(x0: f64, y0: f64) -> Model {
        Model::Spiral {
            x0,
            y0,
            amplitude: 1.0,
            scale_radius: 15.0,
            arms: 3,
            pitch_deg: 12.0,
            arm_contrast: 0.9,
            ellip: 0.3,
            theta: 0.4,
            inner_taper: 0.0,
            clumpiness: 0.0,
            outer_radius: 0.0,
            arm_start_radius: 0.0,
            flocculence: 0.0,
        }
    }

    /// Without a GPU: every kernel parses and validates as assembled at run time.
    #[test]
    fn shaders_are_valid() {
        for source in [source(), crate::dust_los_gpu::source(), crate::nebula_gpu::source()] {
            let module = wgpu::naga::front::wgsl::parse_str(&source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
            wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::empty())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        }
    }

    /// Without a GPU: tiles respect both device limits along both axes.
    #[test]
    fn tiles_respect_device_limits() {
        const G: usize = 65_535;
        let widest = G * GROUP;
        assert_eq!(widest, 4_194_240);
        assert_eq!(tile(widest, 1, 1 << 24, 1 << 24, G), (widest, 1));
        assert_eq!(tile(widest + 1, 1, 1 << 24, 1 << 24, G), (widest, 1));
        assert_eq!(tile(1, 1 << 20, 1 << 24, 1 << 24, G), (1, G));
        assert_eq!(tile(1000, 1000, 1 << 14, 1 << 24, G), (1000, 16));
        // Small buffers and small budgets split a single row.
        assert_eq!(tile(1000, 5, 1 << 24, 100, G), (100, 1));
        assert_eq!(tile(1000, 5, 1, 1 << 24, G), (GROUP, 1));
        for (w, h) in [(1, 1), (63, 7), (4_194_304, 1), (5_000_000, 3), (3, 5_000_000)] {
            for budget in [1, 1 << 14, 1 << 24] {
                let (tw, th) = tile(w, h, budget, 1 << 22, G);
                assert!(tw >= 1 && th >= 1 && tw <= w && th <= h && tw * th <= 1 << 22 && tw.div_ceil(GROUP) <= G && th <= G);
            }
        }
    }

    /// One row wider than a dispatch, and device errors that surface as errors.
    #[test]
    fn wide_rows_and_invalid_dispatches() {
        let Ok(shared) = shared() else { return };
        for width in [4_194_240, 4_194_241, 4_194_304] {
            let model = Model::Sersic { x0: 4_194_200.3, y0: 0.0, amplitude: 1.0, r_eff: 50_000.0, n: 1.0, ellip: 0.2, theta: 0.3 };
            // The center is beyond the kernel's range: the CPU evaluates the grid.
            assert_eq!(grid_terms(&model).unwrap(), (0, 1));
            let model = Model::Sersic { x0: 900_000.3, y0: 0.0, amplitude: 1.0, r_eff: 800_000.0, n: 1.0, ellip: 0.2, theta: 0.3 };
            let (c, g) = (WeightGrid::from_model(&model, width, 1, 1 << 23).unwrap(), weight_grid(&model, width, 1, 1 << 23).unwrap());
            let peak = c.weights.iter().copied().fold(0.0, f64::max);
            let worst = c.weights.iter().zip(&g.weights).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
            assert!(worst < 1e-5 * peak, "{width}: {worst} of {peak}");
        }
        let model = centered_spiral(5.0, 5.0).prepare().unwrap();
        let gpu = GpuModel::new(&model, false).unwrap();
        let kernel = &shared.kernel;
        let _busy = shared.busy.lock().unwrap();
        let run = |size: u64, groups| kernel.run(&[&gpu.params, &gpu.chunk, &gpu.params], size, groups, |v| v.len());
        // Too many workgroups, then a buffer that the device does not allow.
        for (size, groups) in [(1024, (kernel.limits.max_compute_workgroups_per_dimension + 1, 1)), ((kernel.limits.max_buffer_size + 4) & !3, (1, 1))] {
            let e = run(size, groups).unwrap_err();
            assert_eq!(e.code, ErrorCode::ResourceLimit);
            assert!(e.message.starts_with("GPU request failed"), "{}", e.message);
        }
        // The device still works.
        assert_eq!(run(1024, (1, 1)).unwrap(), 256);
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
        cases.push(("distant disk".into(), disk(-40_000.4, 9_000.2, 9000.0, 2000.0, 60.0, 0.4637, VerticalProfile::Sech2)));
        cases.push(("distant thin disk".into(), disk(-40_000.4, -19_998.0, 9000.0, 3.0, 89.9, 0.4637, VerticalProfile::Sech2)));
        // Centers exactly on a pixel, where rounding decides between the arms of a spiral and a cusp is steepest.
        cases.push(("centered spiral".into(), centered_spiral(80.0, 47.0)));
        for n in [1.0, 4.0, 8.0] {
            cases.push((format!("centered sersic n={n}"), Model::Sersic { x0: 80.0, y0: 47.0, amplitude: 2.0, r_eff: 30.0, n, ellip: 0.3, theta: 0.7 }));
        }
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
        assert_eq!(grid_terms(&sum).unwrap(), (1, 1));
        let (c, g) = (WeightGrid::from_model(&centered_spiral(50.0, 50.0), 101, 101, 1 << 20), weight_grid(&centered_spiral(50.0, 50.0), 101, 101, 1 << 20));
        for grid in [c.unwrap(), g.unwrap()] {
            assert!((grid.weights[50 * 101 + 50] - 1.9).abs() < 1e-6, "{}", grid.weights[50 * 101 + 50]);
        }
    }
}
