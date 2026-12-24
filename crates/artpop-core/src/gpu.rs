//! Device setup and readback shared by the optional GPU kernels (`--features gpu`; wgpu on Vulkan, Metal or DX12).

use crate::error::{Error, ErrorCode, Result};

/// Gradient-noise primitives shared by the kernels.
pub(crate) const NOISE_WGSL: &str = include_str!("noise.wgsl");

pub(crate) fn gpu_err(msg: impl Into<String>) -> Error {
    Error::new(ErrorCode::ResourceLimit, msg)
}

/// A device with one compiled compute kernel.
pub(crate) struct Kernel {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub pipeline: wgpu::ComputePipeline,
    pub limits: wgpu::Limits,
    /// Adapter name and API.
    pub adapter: String,
}

impl Kernel {
    /// Run `f`, returning any validation, allocation or internal error it raises on this thread instead of letting
    /// wgpu's default handler panic. The device's error takes precedence over the one `f` returns.
    pub fn scoped<T>(device: &wgpu::Device, f: impl FnOnce() -> Result<T>) -> Result<T> {
        let memory = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let internal = device.push_error_scope(wgpu::ErrorFilter::Internal);
        let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let out = f();
        let errors = [pollster::block_on(validation.pop()), pollster::block_on(internal.pop()), pollster::block_on(memory.pop())];
        match errors.into_iter().flatten().next() {
            Some(e) => Err(gpu_err(format!("GPU request failed: {e}"))),
            None => out,
        }
    }

    /// Compile `source` (entry point `main`) on the fastest adapter.
    pub async fn new(label: &str, source: &str) -> Result<Kernel> {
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
        let available = adapter.limits();
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some(label),
                required_limits: wgpu::Limits {
                    max_storage_buffer_binding_size: available.max_storage_buffer_binding_size,
                    max_buffer_size: available.max_buffer_size,
                    ..wgpu::Limits::default()
                },
                ..Default::default()
            })
            .await
            .map_err(|e| gpu_err(format!("GPU device request failed: {e}")))?;
        let mut messages = String::new();
        let pipeline = Kernel::scoped(&device, || {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(source.into()) });
            for m in pollster::block_on(module.get_compilation_info()).messages {
                messages += &format!("; {:?} {}", m.location.map(|l| (l.line_number, l.line_position)), m.message);
            }
            Ok(device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            }))
        })
        .map_err(|e| Error::internal(format!("GPU kernel failed to build: {}{messages}", e.message)))?;
        // What the device enforces, which can be less than the adapter offers.
        let limits = device.limits();
        Ok(Kernel { device, queue, pipeline, limits, adapter: format!("{} ({:?})", info.name, info.backend) })
    }

    /// A buffer holding `data`. Call inside [`Kernel::scoped`].
    pub fn upload<T: bytemuck::Pod>(&self, label: &str, data: &[T], usage: wgpu::BufferUsages) -> wgpu::Buffer {
        let size = size_of_val(data) as u64;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: usage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&buffer, 0, bytemuck::cast_slice(data));
        buffer
    }

    /// Run `groups` workgroups writing `size` bytes to the output at the last binding, and read them back.
    pub fn run<T>(&self, inputs: &[&wgpu::Buffer], size: u64, groups: (u32, u32), read: impl FnOnce(&[f32]) -> T) -> Result<T> {
        Kernel::scoped(&self.device, || self.dispatch(inputs, size, groups, read))
    }

    fn dispatch<T>(&self, inputs: &[&wgpu::Buffer], size: u64, groups: (u32, u32), read: impl FnOnce(&[f32]) -> T) -> Result<T> {
        let buffer = |label, usage| self.device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false });
        let obuf = buffer("out", wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        let rbuf = buffer("readback", wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        let entries: Vec<wgpu::BindGroupEntry> = inputs
            .iter()
            .copied()
            .chain([&obuf])
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() })
            .collect();
        let bind =
            self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.pipeline.get_bind_group_layout(0), entries: &entries });
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(groups.0, groups.1, 1);
        }
        enc.copy_buffer_to_buffer(&obuf, 0, &rbuf, 0, size);
        self.queue.submit([enc.finish()]);
        let slice = rbuf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| gpu_err(format!("GPU poll failed: {e}")))?;
        rx.recv().map_err(|_| gpu_err("GPU readback was cancelled"))?.map_err(|e| gpu_err(format!("GPU readback failed: {e}")))?;
        let out = {
            let view = slice.get_mapped_range().map_err(|e| gpu_err(format!("GPU readback failed: {e}")))?;
            read(bytemuck::cast_slice(&view))
        };
        rbuf.unmap();
        Ok(out)
    }
}
