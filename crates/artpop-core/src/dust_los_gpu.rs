//! Optional GPU line-of-sight pass (`--features gpu`): the model of [`crate::dust_los`] evaluated in f32 by a WGSL
//! compute shader through wgpu (Vulkan, Metal or DX12). Results go through the same [`crate::dust_los::assemble`]
//! as the canonical f64 CPU pass; they agree to f32 precision (see the tolerance test).

use crate::dust_los::{DustShape, LosModel, RowRaw, StarComponent, Vertical};
use crate::error::{Error, ErrorCode, Result};
use wgpu::util::DeviceExt;

const SRC: &str = include_str!("dust_los.wgsl");
const H_LEVELS: usize = 32;
const H_STARS: usize = 96;
const H_DUST: usize = 128;
const DUST_STRIDE: usize = 20;
const H_OCT: usize = H_DUST + 8 * DUST_STRIDE;
const H_WOCT: usize = H_OCT + 80;
const LEN: usize = H_WOCT + 80;

fn gpu_err(msg: impl Into<String>) -> Error {
    Error::new(ErrorCode::ResourceLimit, msg)
}

fn finite(v: f64) -> f32 {
    if v.is_finite() { v as f32 } else { 1e30 }
}

/// Flatten the model into the shader's parameter block.
pub fn pack(m: &LosModel, r_floor: f64) -> Result<Vec<f32>> {
    let (ns, nl, nd) = (m.stars.len(), m.levels.len(), m.dust.len());
    let noct = m.turbulence.as_ref().map_or(0, |t| t.octaves.len());
    let nw = m.warp.as_ref().map_or(0, |w| w.octaves.len());
    if ns > 4 || nd > 8 || nl > 64 || ns * nl > 128 || noct > 16 || nw > 16 {
        return Err(gpu_err("Model too large for the GPU kernel (at most 4 stellar x 64 levels <= 128, 8 dust components, 16 octaves)."));
    }
    let mut p = vec![0f32; LEN];
    let (si, ci) = m.inclination.sin_cos();
    let (sp, cp) = m.position_angle.sin_cos();
    let hdr = [
        m.width as f64,
        0.0,
        0.0,
        ns as f64,
        nl as f64,
        nd as f64,
        noct as f64,
        nw as f64,
        m.pixel_scale,
        m.center.0,
        m.center.1,
        si,
        ci,
        sp,
        cp,
        m.step,
        m.max_steps as f64,
    ];
    for (i, v) in hdr.iter().enumerate() {
        p[i] = *v as f32;
    }
    p[17] = (m.stars.iter().filter_map(|s| if let StarComponent::Sersic { re, .. } = s { Some(*re) } else { None }).fold(0.0, f64::max) * 40.0) as f32;
    if let Some(t) = &m.turbulence {
        p[18] = 1.0;
        p[19] = t.scale as f32;
        p[20] = t.shift as f32;
        p[21] = t.speed as f32;
        p[22] = t.core as f32;
        p[23] = t.shear_time as f32;
        p[24] = t.r_ref as f32;
        for (k, o) in t.octaves.iter().enumerate() {
            p[H_OCT + 5 * k..H_OCT + 5 * k + 5].copy_from_slice(&[
                o.inv_lambda as f32,
                o.elongation as f32,
                o.amplitude as f32,
                o.offset_r as f32,
                o.offset_z as f32,
            ]);
        }
    }
    if let Some(w) = &m.warp {
        p[25] = w.norm as f32;
        p[27] = if m.dust.iter().any(|d| d.warp > 0.0) { 1.0 } else { 0.0 };
        for (k, o) in w.octaves.iter().enumerate() {
            p[H_WOCT + 5 * k..H_WOCT + 5 * k + 5].copy_from_slice(&[
                o.inv_lambda as f32,
                o.elongation as f32,
                o.amplitude as f32,
                o.offset_r as f32,
                o.offset_z as f32,
            ]);
        }
    }
    p[26] = r_floor as f32;
    p[28] = if m.dust.iter().any(|d| d.spiral.is_some()) { 1.0 } else { 0.0 };
    for (i, l) in m.levels.iter().enumerate() {
        p[H_LEVELS + i] = *l as f32;
    }
    for (k, s) in m.stars.iter().enumerate() {
        let (rmax, zmax) = m.star_support(k).unwrap_or((0.0, 0.0));
        let v = match *s {
            StarComponent::Sersic { re, n, q } => [0.0, re, 1.0 / n, q, 1.0 - 0.6097 / n + 0.05463 / (n * n), crate::special::sersic_bn(n)?, rmax, zmax],
            StarComponent::Disk { scale_length, scale_height, hole, edge, edge_width } => [1.0, scale_length, scale_height, hole, edge, edge_width, rmax, zmax],
        };
        for (i, x) in v.iter().enumerate() {
            p[H_STARS + 8 * k + i] = finite(*x);
        }
    }
    for (k, d) in m.dust.iter().enumerate() {
        let (rmax, zmax) = m.dust_support(d);
        let (kind, a, b, c) = match d.shape {
            DustShape::Ring { r0, s_in, s_out } => (0.0, r0, s_in, s_out),
            DustShape::Exponential { scale_length, hole, edge } => (1.0, scale_length, hole, edge),
        };
        let v = [
            kind,
            d.amplitude,
            a,
            b,
            c,
            d.scale_height,
            if d.vertical == Vertical::Sech2 { 0.0 } else { 1.0 },
            d.warp,
            if d.turbulent { 1.0 } else { 0.0 },
            rmax,
            zmax,
            if d.spiral.is_some() { 1.0 } else { 0.0 },
        ];
        for (i, x) in v.iter().enumerate() {
            p[H_DUST + DUST_STRIDE * k + i] = finite(*x);
        }
        if let Some(s) = &d.spiral {
            let w = [s.arms, s.winding, 4.0 / s.scale, s.phase, s.kappa, s.inv_mean, s.contrast, if s.start > 0.0 { 1.0 / (s.start * s.start) } else { 0.0 }];
            for (i, x) in w.iter().enumerate() {
                p[H_DUST + DUST_STRIDE * k + 12 + i] = finite(*x);
            }
        }
    }
    Ok(p)
}

/// GPU line-of-sight pass over rows `r0..r1`; returns the rows and the adapter description.
pub fn integrate_rows_gpu(m: &LosModel, r0: usize, r1: usize) -> Result<(Vec<RowRaw>, String)> {
    m.validate()?;
    let params = pack(m, 0.25 * m.pixel_scale)?;
    pollster::block_on(run(m, &params, r0, r1))
}

async fn run(m: &LosModel, params: &[f32], r0: usize, r1: usize) -> Result<(Vec<RowRaw>, String)> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            ..Default::default()
        })
        .await
        .map_err(|e| gpu_err(format!("No GPU adapter: {e}")))?;
    let info = adapter.get_info();
    let lim = adapter.limits();
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("artpop dust los"),
            required_limits: wgpu::Limits {
                max_storage_buffer_binding_size: lim.max_storage_buffer_binding_size,
                max_buffer_size: lim.max_buffer_size,
                ..wgpu::Limits::default()
            },
            ..Default::default()
        })
        .await
        .map_err(|e| gpu_err(format!("GPU device request failed: {e}")))?;
    // Report shader and pipeline problems as errors instead of panicking in wgpu's default handler.
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("dust_los.wgsl"), source: wgpu::ShaderSource::Wgsl(SRC.into()) });
    let cinfo = module.get_compilation_info().await;
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("dust los"),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    if let Some(e) = scope.pop().await {
        let msgs: Vec<String> = cinfo.messages.iter().map(|m| format!("{:?} {}", m.location.map(|l| (l.line_number, l.line_position)), m.message)).collect();
        return Err(Error::internal(format!("GPU kernel failed to build: {e}; {}", msgs.join("; "))));
    }
    let pbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("params"),
        contents: bytemuck::cast_slice(params),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let cbuf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("chunk"),
        size: 16,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let (ns, nl, w) = (m.stars.len(), m.levels.len(), m.width);
    let stride = ns * nl + ns + 1;
    let row_bytes = (w * stride * 4) as u64;
    let max_rows = ((lim.max_storage_buffer_binding_size as u64).min(lim.max_buffer_size).min(256 << 20) / row_bytes).clamp(1, 256) as usize;
    let mut out = Vec::with_capacity(r1.saturating_sub(r0));
    // Short dispatches keep each submission well under OS GPU watchdog limits; grow while they are quick.
    let mut chunk = 2usize.min(max_rows);
    let mut y = r0;
    while y < r1 {
        let n = chunk.min(r1 - y);
        let size = n as u64 * row_bytes;
        let obuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("out"),
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let rbuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&cbuf, 0, bytemuck::cast_slice(&[y as u32, n as u32, 0, 0]));
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: pbuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: cbuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: obuf.as_entire_binding() },
            ],
        });
        let t0 = std::time::Instant::now();
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(w.div_ceil(64) as u32, n as u32, 1);
        }
        enc.copy_buffer_to_buffer(&obuf, 0, &rbuf, 0, size);
        queue.submit([enc.finish()]);
        let slice = rbuf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| gpu_err(format!("GPU poll failed: {e}")))?;
        rx.recv().map_err(|_| gpu_err("GPU readback was cancelled"))?.map_err(|e| gpu_err(format!("GPU readback failed: {e}")))?;
        {
            let view = slice.get_mapped_range().map_err(|e| gpu_err(format!("GPU readback failed: {e}")))?;
            let data: &[f32] = bytemuck::cast_slice(&view);
            for r in 0..n {
                let mut row = RowRaw { levels: vec![0.0; ns * w * nl], light: vec![0.0; ns * w], av: vec![0.0; w] };
                for ix in 0..w {
                    let px = &data[(r * w + ix) * stride..(r * w + ix + 1) * stride];
                    for k in 0..ns {
                        for l in 0..nl {
                            row.levels[(k * w + ix) * nl + l] = px[k * nl + l] as f64;
                        }
                        row.light[k * w + ix] = px[ns * nl + k] as f64;
                    }
                    row.av[ix] = px[ns * nl + ns] as f64;
                }
                out.push(row);
            }
        }
        rbuf.unmap();
        y += n;
        let dt = t0.elapsed().as_secs_f64();
        if dt < 0.15 {
            chunk = (chunk * 2).min(max_rows);
        } else if dt > 0.6 && chunk > 1 {
            chunk /= 2;
        }
    }
    Ok((out, format!("{} ({:?})", info.name, info.backend)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dust_los::*;

    #[test]
    fn gpu_matches_cpu_within_f32_tolerance() {
        let oct = octaves(2.0, 0.25, 3.0, 6.0, 7);
        let (scale, shift) = normalization(&oct, 1.0, 10.0, 1.5, 3);
        let m = LosModel {
            width: 96,
            height: 48,
            pixel_scale: 0.3,
            center: (47.5, 23.5),
            inclination: 82f64.to_radians(),
            position_angle: 0.05,
            stars: vec![
                StarComponent::Sersic { re: 4.0, n: 3.0, q: 0.7 },
                StarComponent::Disk { scale_length: 5.0, scale_height: 0.4, hole: 1.0, edge: 14.0, edge_width: 0.5 },
            ],
            dust: vec![
                DustComponent {
                    amplitude: 1.5,
                    shape: DustShape::Ring { r0: 10.0, s_in: 1.0, s_out: 2.5 },
                    scale_height: 0.3,
                    vertical: Vertical::Sech2,
                    warp: 0.2,
                    turbulent: true,
                    spiral: Some(SpiralArms::new(2.0, 18.0, 6.0, 0.2, 0.2, 0.8, 2.0)),
                },
                DustComponent {
                    amplitude: 0.3,
                    shape: DustShape::Exponential { scale_length: 4.0, hole: 0.0, edge: f64::INFINITY },
                    scale_height: 0.1,
                    vertical: Vertical::Gaussian,
                    warp: 0.0,
                    turbulent: false,
                    spiral: None,
                },
            ],
            turbulence: Some(Turbulence { octaves: oct, scale, shift, speed: 0.5, core: 2.0, shear_time: 10.0, r_ref: 10.0 }),
            warp: Some(Warp { octaves: octaves(4.0, 2.0, 3.0, 4.0, 9), norm: 3.0 }),
            levels: vec![0.0, 0.25, 0.6, 1.0, 1.6, 2.4, 3.5, 5.0, 7.0, 10.0, 14.0],
            step: 0.05,
            max_steps: 20_000,
        };
        let (r0, r1) = thin_rows(&m);
        let cpu = integrate_rows_cpu(&m, r0, r1).unwrap();
        let gpu = match integrate_rows_gpu(&m, r0, r1) {
            Ok((g, _)) => g,
            Err(e) if e.message.starts_with("No GPU adapter") => {
                eprintln!("skipping: {}", e.message);
                return;
            }
            Err(e) => panic!("{}", e.message),
        };
        let (ns, nl, w) = (m.stars.len(), m.levels.len(), m.width);
        let mut worst_av = 0.0f64;
        let mut worst_t = 0.0f64;
        let trans: Vec<f64> = m.levels.iter().map(|a| 10f64.powf(-0.4 * a)).collect();
        for (c, g) in cpu.iter().zip(&gpu) {
            for ix in 0..w {
                worst_av = worst_av.max((c.av[ix] - g.av[ix]).abs() / (1.0 + c.av[ix]));
                for k in 0..ns {
                    let t = |r: &RowRaw| {
                        let v = &r.levels[(k * w + ix) * nl..(k * w + ix + 1) * nl];
                        let s: f64 = v.iter().sum();
                        if s > 0.0 { v.iter().zip(&trans).map(|(a, b)| a * b).sum::<f64>() / s } else { 1.0 }
                    };
                    worst_t = worst_t.max((t(c) - t(g)).abs());
                }
            }
        }
        eprintln!("GPU vs CPU: max A_V difference {worst_av:.2e}, max transmission difference {worst_t:.2e}");
        assert!(worst_av < 2e-3, "A_V differs by {worst_av}");
        assert!(worst_t < 2e-3, "mean V transmission differs by {worst_t}");
        let (a, b) = (assemble(&m, r0, cpu).unwrap(), assemble(&m, r0, gpu).unwrap());
        let diff = a.maps[1].fractions.iter().zip(&b.maps[1].fractions).map(|(x, y)| (*x as i32 - *y as i32).abs()).max().unwrap();
        eprintln!("max quantized fraction difference {diff}/255");
        assert!(diff <= 3, "quantized fractions differ by {diff}");
    }
}
