use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::compile_ptx;
use std::time::Instant;

const SRC: &str = r#"
extern "C" __global__ void vacio() {}
extern "C" __global__ void suma(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += 1.0f;
}
"#;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = CudaContext::new(0)?;
    println!("dispositivo: {}", ctx.name()?);
    let stream = ctx.default_stream();
    let ptx = compile_ptx(SRC)?;
    let module = ctx.load_module(ptx)?;
    let vacio = module.load_function("vacio")?;
    let suma = module.load_function("suma")?;
    let n = 8192i32;
    let mut buf = stream.alloc_zeros::<f32>(n as usize)?;
    let cfg1 = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (1, 1, 1), shared_mem_bytes: 0 };
    for _ in 0..200 {
        unsafe { stream.launch_builder(&vacio).launch(cfg1)?; }
        stream.synchronize()?;
    }
    let reps = 5000;
    let mut v = Vec::with_capacity(reps);
    for _ in 0..reps {
        let t = Instant::now();
        unsafe { stream.launch_builder(&vacio).launch(cfg1)?; }
        stream.synchronize()?;
        v.push(t.elapsed().as_secs_f64() * 1e6);
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!("cudarc: kernel vacío + sincronizar: mediana {:.1} us, p90 {:.1} us", v[reps / 2], v[reps * 9 / 10]);
    let t = Instant::now();
    for _ in 0..reps {
        unsafe { stream.launch_builder(&suma).arg(&mut buf).arg(&n).launch(LaunchConfig::for_num_elems(n as u32))?; }
    }
    stream.synchronize()?;
    println!("cudarc: {} lanzamientos encadenados: {:.2} us por kernel", reps, t.elapsed().as_secs_f64() * 1e6 / reps as f64);
    let host = stream.clone_dtoh(&buf)?;
    println!("comprobación: x[0] = {} (esperado {})", host[0], reps);
    Ok(())
}
