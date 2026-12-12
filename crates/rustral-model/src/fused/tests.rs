use super::*;
use candle_core::Var;

pub(super) fn compare(a: &Tensor, b: &Tensor, tol: f32) {
    let a = a
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let b = b
        .to_device(&Device::Cpu)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let scale = a.iter().map(|v| v.abs()).fold(0.0f32, f32::max).max(1e-8);
    let err = a
        .iter()
        .zip(&b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert!(a.iter().chain(&b).all(|v| v.is_finite()));
    assert!(
        err <= tol * scale,
        "max error {err}, scale {scale}, tolerance {tol}"
    );
}
#[test]
fn rms_cuda_forward_backward() {
    let gpu = Device::new_cuda(0).unwrap();
    for dtype in [DType::F32, DType::BF16, DType::F16] {
        for (rows, d) in [(7, 64), (13, 96), (5, 769), (3, 16385)] {
            let input = Tensor::randn(0f32, 1f32, (rows, d), &Device::Cpu)
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
            let weight = Tensor::randn(1f32, 0.1f32, d, &Device::Cpu).unwrap();
            let grad = Tensor::randn(0f32, 1f32, (rows, d), &Device::Cpu)
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
            let x = Var::from_tensor(&input).unwrap();
            let w = Var::from_tensor(&weight).unwrap();
            let gx = Var::from_tensor(&input.to_device(&gpu).unwrap()).unwrap();
            let gw = Var::from_tensor(&weight.to_device(&gpu).unwrap()).unwrap();
            let y = reference(&x, &w, 1e-5).unwrap();
            let gy = rms_norm(&gx, &gw, 1e-5).unwrap();
            let gpu_reference = reference(&gx, &gw, 1e-5).unwrap();
            let tol = if dtype == DType::F32 { 1e-5 } else { 2e-2 };
            compare(&y, &gy, tol);
            compare(&gpu_reference, &gy, tol);
            let grads = (&y * &grad)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .sum_all()
                .unwrap()
                .backward()
                .unwrap();
            let ggrads = (&gy * grad.to_device(&gpu).unwrap())
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .sum_all()
                .unwrap()
                .backward()
                .unwrap();
            compare(grads.get(&x).unwrap(), ggrads.get(&gx).unwrap(), tol);
            compare(grads.get(&w).unwrap(), ggrads.get(&gw).unwrap(), tol);
        }
    }
}

#[test]
fn qk_rope_cuda_forward_backward() {
    let gpu = Device::new_cuda(0).unwrap();
    for dtype in [DType::F32, DType::BF16, DType::F16] {
        for d in [64, 96, 12290] {
            let shape = (2, 7, 3, d);
            let input = Tensor::randn(0f32, 1f32, shape, &Device::Cpu)
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
            let weight = Tensor::randn(1f32, 0.1f32, d, &Device::Cpu).unwrap();
            let grad = Tensor::randn(0f32, 1f32, (2, 3, 7, d), &Device::Cpu)
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
            let (cos, sin) = crate::precompute_freqs_cis(d, 10, 1e6, None, &Device::Cpu).unwrap();
            let cos = cos.narrow(0, 3, 7).unwrap();
            let sin = sin.narrow(0, 3, 7).unwrap();
            let x = Var::from_tensor(&input).unwrap();
            let w = Var::from_tensor(&weight).unwrap();
            let gx = Var::from_tensor(&input.to_device(&gpu).unwrap()).unwrap();
            let gw = Var::from_tensor(&weight.to_device(&gpu).unwrap()).unwrap();
            let n = reference(&x, &w, 1e-5).unwrap();
            let (y, _) = crate::apply_rotary_pos_emb(&n, &n, &cos, &sin).unwrap();
            let y = y.transpose(1, 2).unwrap().contiguous().unwrap();
            let gc = cos.to_device(&gpu).unwrap();
            let gs = sin.to_device(&gpu).unwrap();
            let gy = qk_rope(&gx, &gw, 1e-5, &gc, &gs).unwrap();
            let gn = reference(&gx, &gw, 1e-5).unwrap();
            let (gr, _) = crate::apply_rotary_pos_emb(&gn, &gn, &gc, &gs).unwrap();
            let gr = gr.transpose(1, 2).unwrap().contiguous().unwrap();
            let tol = if dtype == DType::F32 { 1e-5 } else { 2e-2 };
            compare(&y, &gy, tol);
            compare(&gr, &gy, tol);
            let grads = y
                .mul(&grad)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .sum_all()
                .unwrap()
                .backward()
                .unwrap();
            let ggrads = gy
                .mul(&grad.to_device(&gpu).unwrap())
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .sum_all()
                .unwrap()
                .backward()
                .unwrap();
            compare(grads.get(&x).unwrap(), ggrads.get(&gx).unwrap(), tol);
            compare(grads.get(&w).unwrap(), ggrads.get(&gw).unwrap(), tol);
        }
    }
}

#[test]
fn swiglu_cuda_forward_backward() {
    let gpu = Device::new_cuda(0).unwrap();
    for dtype in [DType::F32, DType::BF16, DType::F16] {
        let input = Tensor::randn(0f32, 1f32, (7, 97), &Device::Cpu)
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
        let up = Tensor::randn(0f32, 1f32, (7, 97), &Device::Cpu)
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
        let grad = Tensor::randn(0f32, 1f32, (7, 97), &Device::Cpu)
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
        let x = Var::from_tensor(&input).unwrap();
        let u = Var::from_tensor(&up).unwrap();
        let gx = Var::from_tensor(&input.to_device(&gpu).unwrap()).unwrap();
        let gu = Var::from_tensor(&up.to_device(&gpu).unwrap()).unwrap();
        let y = x.silu().unwrap().mul(&u).unwrap();
        let gy = swiglu(&gx, &gu).unwrap();
        let tol = if dtype == DType::F32 { 1e-5 } else { 2e-2 };
        compare(&y, &gy, tol);
        let grads = y
            .mul(&grad)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .sum_all()
            .unwrap()
            .backward()
            .unwrap();
        let ggrads = gy
            .mul(&grad.to_device(&gpu).unwrap())
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .sum_all()
            .unwrap()
            .backward()
            .unwrap();
        compare(grads.get(&x).unwrap(), ggrads.get(&gx).unwrap(), tol);
        compare(grads.get(&u).unwrap(), ggrads.get(&gu).unwrap(), tol);
    }
}

#[test]
#[ignore = "explicit GPU performance measurement"]
fn swiglu_gpu_timing() {
    let gpu = Device::new_cuda(0).unwrap();
    let x = Var::from_tensor(
        &Tensor::randn(0f32, 1f32, (2720, 2432), &gpu)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap(),
    )
    .unwrap();
    let u = Var::from_tensor(
        &Tensor::randn(0f32, 1f32, (2720, 2432), &gpu)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap(),
    )
    .unwrap();
    for fused in [false, true, false, true] {
        for _ in 0..5 {
            let y = if fused {
                swiglu(&x, &u).unwrap()
            } else {
                x.silu().unwrap().mul(&u).unwrap()
            };
            y.to_dtype(DType::F32)
                .unwrap()
                .sum_all()
                .unwrap()
                .backward()
                .unwrap();
        }
        gpu.synchronize().unwrap();
        let now = std::time::Instant::now();
        for _ in 0..50 {
            let y = if fused {
                swiglu(&x, &u).unwrap()
            } else {
                x.silu().unwrap().mul(&u).unwrap()
            };
            y.to_dtype(DType::F32)
                .unwrap()
                .sum_all()
                .unwrap()
                .backward()
                .unwrap();
        }
        gpu.synchronize().unwrap();
        println!(
            "swiglu fused={fused} fwd+bwd_ms={:.6}",
            now.elapsed().as_secs_f64() * 1000. / 50.
        );
    }
}

#[test]
fn trainable_rope_tables_keep_their_gradients() {
    let gpu = Device::new_cuda(0).unwrap();
    let mut cfg = crate::RustralConfig::new(32, 1, false);
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 8;
    cfg.intermediate_size = 64;
    cfg.max_position_embeddings = 16;
    let vm = candle_nn::VarMap::new();
    let attn = crate::Attention::load(
        &cfg,
        candle_nn::VarBuilder::from_varmap(&vm, DType::F32, &gpu),
    )
    .unwrap();
    let input = Tensor::randn(0f32, 1f32, (2, 7, 32), &gpu).unwrap();
    let (cos, sin) = crate::precompute_freqs_cis(8, 7, 1e6, None, &gpu).unwrap();
    let cos = Var::from_tensor(&cos).unwrap();
    let sin = Var::from_tensor(&sin).unwrap();
    set_enabled(false);
    let reference = attn.forward(&input, &cos, &sin, None, None).unwrap();
    set_enabled(true);
    let fused = attn.forward(&input, &cos, &sin, None, None).unwrap();
    compare(&reference, &fused, 1e-5);
    let a = reference.sum_all().unwrap().backward().unwrap();
    let b = fused.sum_all().unwrap().backward().unwrap();
    compare(a.get(&cos).unwrap(), b.get(&cos).unwrap(), 1e-5);
    compare(a.get(&sin).unwrap(), b.get(&sin).unwrap(), 1e-5);
}
