use super::tests::compare;
use super::*;
use candle_core::Var;

#[test]
fn xent_cuda_forward_backward_and_ignored() {
    let gpu = Device::new_cuda(0).unwrap();
    for dtype in [DType::F32, DType::BF16, DType::F16] {
        for ignored in [false, true] {
            let input = Tensor::randn(0f32, 4f32, (2, 7, 97), &Device::Cpu)
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
            let data = if ignored {
                vec![-100i64; 14]
            } else {
                vec![999, 1, 96, -100, 7, 3, 0, 999, 11, -100, 2, 6, 9, 41]
            };
            let labels = Tensor::from_vec(data, (2, 7), &Device::Cpu).unwrap();
            let x = Var::from_tensor(&input).unwrap();
            let gx = Var::from_tensor(&input.to_device(&gpu).unwrap()).unwrap();
            let gl = labels.to_device(&gpu).unwrap();
            let y = crate::causal_lm_loss(&x, &labels).unwrap();
            set_enabled(true);
            let gy = crate::causal_lm_loss(&gx, &gl).unwrap();
            set_enabled(false);
            let reference = crate::causal_lm_loss(&gx, &gl).unwrap();
            set_enabled(true);
            let tol = if dtype == DType::F32 { 1e-5 } else { 2e-2 };
            compare(&y, &gy, tol);
            compare(&reference, &gy, tol);
            let grads = y.backward().unwrap();
            let ggrads = gy.backward().unwrap();
            compare(grads.get(&x).unwrap(), ggrads.get(&gx).unwrap(), tol);
            let refgrads = reference.backward().unwrap();
            compare(refgrads.get(&gx).unwrap(), ggrads.get(&gx).unwrap(), tol);
            if ignored {
                assert_eq!(gy.to_scalar::<f32>().unwrap(), 0.);
                assert_eq!(
                    ggrads
                        .get(&gx)
                        .unwrap()
                        .to_dtype(DType::F32)
                        .unwrap()
                        .abs()
                        .unwrap()
                        .sum_all()
                        .unwrap()
                        .to_scalar::<f32>()
                        .unwrap(),
                    0.
                );
            }
        }
    }
}
#[test]
fn xent_cuda_rejects_invalid_labels() {
    let gpu = Device::new_cuda(0).unwrap();
    let x = Tensor::zeros((1, 3, 5), DType::F32, &gpu).unwrap();
    for bad in [-1i64, 5, i64::MAX] {
        let labels = Tensor::new(&[[0i64, bad, 2]], &gpu).unwrap();
        assert!(crate::causal_lm_loss(&x, &labels).is_err());
    }
}
