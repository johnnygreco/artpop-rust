//! Optional GPU sampler for resolved H II regions (`--features gpu`): [`crate::nebula::Blob::value`] in f32 by a WGSL
//! compute shader. Normalization and accumulation stay in f64 on the CPU and are shared with the canonical path, so
//! photon totals match exactly and pixels agree to f32 precision (see the tolerance test).

use crate::error::Result;
use crate::gpu::{Kernel, NOISE_WGSL};
use crate::nebula::{Blob, DEPTH_STEPS, NOISE_RMS, REACH, Sampler, Stamp};
use wgpu::util::DeviceExt;

const SRC: &str = include_str!("nebula.wgsl");
/// Invocations per dispatch row; a multiple of the workgroup size within the default limits.
const ROW: u32 = 64 * 1024;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuStamp {
    dx0: f32,
    dy0: f32,
    stride: f32,
    r: f32,
    cavity: f32,
    sigma: f32,
    seed: u32,
    nx: u32,
    start: u32,
    pad: [u32; 3],
}

pub struct Gpu(Kernel);

impl Gpu {
    /// Open the fastest adapter and compile the kernel.
    pub fn new() -> Result<Gpu> {
        let source =
            format!("const REACH: f32 = {REACH:?};\nconst NOISE_RMS: f32 = {NOISE_RMS:?};\nconst DEPTH_STEPS: i32 = {DEPTH_STEPS};\n{SRC}\n{NOISE_WGSL}");
        pollster::block_on(Kernel::new("nebula", &source)).map(Gpu)
    }

    /// Adapter name and API.
    pub fn adapter(&self) -> &str {
        &self.0.adapter
    }
}

impl Sampler for Gpu {
    fn sample(&mut self, blobs: &[Blob], stamps: &[Stamp]) -> Result<Vec<Vec<f64>>> {
        let mut start = 0u32;
        let packed: Vec<GpuStamp> = stamps
            .iter()
            .map(|s| {
                let b = &blobs[s.blob];
                let g = GpuStamp {
                    dx0: (s.x0 as f64 - b.cx) as f32,
                    dy0: (s.y0 as f64 - b.cy) as f32,
                    stride: s.stride as f32,
                    r: b.r as f32,
                    cavity: b.cavity as f32,
                    sigma: b.sigma as f32,
                    seed: b.seed,
                    nx: s.nx as u32,
                    start,
                    pad: [0; 3],
                };
                start += s.len() as u32;
                g
            })
            .collect();
        if start == 0 {
            return Ok(vec![vec![]; stamps.len()]);
        }
        let device = &self.0.device;
        let init = |contents: &[u8], usage| device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents, usage });
        let list = init(bytemuck::cast_slice(&packed), wgpu::BufferUsages::STORAGE);
        let batch = init(bytemuck::cast_slice(&[stamps.len() as u32, start, ROW, 0]), wgpu::BufferUsages::UNIFORM);
        let groups = (start.min(ROW).div_ceil(64), start.div_ceil(ROW));
        self.0.run(&[&list, &batch], start as u64 * 4, groups, |data| {
            packed.iter().zip(stamps).map(|(g, s)| data[g.start as usize..][..s.len()].iter().map(|v| *v as f64).collect()).collect()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nebula::{Cpu, Frame, region_image, sample_regions, tests::model};
    use crate::rng::Seed;

    #[test]
    fn gpu_matches_cpu_within_f32_tolerance() {
        let mut gpu = match Gpu::new() {
            Ok(g) => g,
            Err(e) if e.message.starts_with("No GPU adapter") => {
                eprintln!("skipped: {}", e.message);
                return;
            }
            Err(e) => panic!("{}", e.message),
        };
        let m = model(0.3);
        let regions = sample_regions(&m, Seed(7)).unwrap();
        // Whole regions, and a close-up where the largest exceed the full lattice and cross the edge.
        for (n, pixel_pc) in [(900, 8.0), (700, 0.3)] {
            let big = regions.iter().max_by(|a, b| a.radius.total_cmp(&b.radius)).unwrap();
            let center = if pixel_pc < 1.0 { (300.0 - big.x / pixel_pc, 350.0 - big.y / pixel_pc) } else { (450.0, 450.0) };
            let f = Frame { width: n, height: n, pixel_pc, center };
            let a = region_image(&m, &regions, &f, &mut Cpu).unwrap();
            let b = region_image(&m, &regions, &f, &mut gpu).unwrap();
            let peak = a.data.iter().copied().fold(0.0, f64::max);
            let worst = a.data.iter().zip(&b.data).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max) / peak;
            let (sa, sb) = (a.sum(), b.sum());
            eprintln!("{} at {pixel_pc} pc/px: worst pixel {worst:.1e} of peak, total {:.1e}", gpu.adapter(), sb / sa - 1.0);
            assert!(peak > 0.0 && worst < 1e-4 && (sb / sa - 1.0).abs() < 1e-5);
        }
    }
}
