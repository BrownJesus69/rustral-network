use super::*;

#[test]
fn device_resolution_and_summary_cover_errors_and_moe_params() {
    // Missing accelerators fail clearly; an available accelerator must resolve successfully.
    let cuda = resolve_device(DeviceSpec::Cuda(0), TrainDType::F32);
    if candle_core::utils::cuda_is_available() {
        assert!(cuda.unwrap().device.is_cuda());
    } else {
        assert!(matches!(cuda, Err(TrainError::UnsupportedDevice(_))));
    }
    if !candle_core::utils::metal_is_available() {
        assert!(matches!(
            resolve_device(DeviceSpec::Metal, TrainDType::F32),
            Err(TrainError::UnsupportedDevice(_))
        ));
    }

    // CPU + F32 always resolves cleanly.
    let resolved = resolve_device(DeviceSpec::Cpu, TrainDType::F32).unwrap();
    assert_eq!(resolved.device_label, "cpu");
    let auto = resolve_device(DeviceSpec::Auto, TrainDType::F32).unwrap();
    assert_eq!(
        auto.device.is_cuda(),
        candle_core::utils::cuda_is_available()
    );

    // MoE active param count must be strictly smaller than total param count.
    let mut moe_cfg = tiny_config();
    moe_cfg.use_moe = true;
    moe_cfg.num_experts = 4;
    moe_cfg.num_experts_per_tok = 1;
    let counts = compute_param_counts(&moe_cfg, 1000);
    assert!(counts.active < counts.total);

    let summary = RunSummary {
        mode: TrainMode::Pretrain,
        preset: Some(Preset::Tiny),
        params: counts,
        use_moe: true,
        tokens_per_opt_step: 1024,
        total_steps: 100,
        epochs: 2,
        max_seq_len: 128,
        dtype: TrainDType::F32,
        device: "cpu".to_string(),
    };
    let table = summary.format_table();
    assert!(table.contains("active"));
    assert!(table.contains("tiny"));
}
