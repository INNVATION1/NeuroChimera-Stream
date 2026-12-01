"""CI unit, equivalence, latency, & acoustic tests for Stream B (`CausalArticulatoryNet`)."""

from __future__ import annotations

import gc
import os
import time
from pathlib import Path

import numpy as np
import torch

from neurovocal.articulatory_bridge.sparc_to_chimera import (
    SPARC15DFeatures,
    SPARC15DToChimera8DCalibrator,
)
from neurovocal.config import StoragePaths
from neurovocal.decoders.stream_b_articulatory import (
    CausalArticulatoryConfig,
    CausalArticulatoryNet,
    DualBandwidthKalmanSmoother,
    MonotonicQuantileCalibrator,
    SchmittVADGate,
    StatefulONNXArticulatoryDecoder,
    VarianceRestorationCalibrator,
    export_stream_b_step_onnx,
)
from neurovocal.decoders.stream_b_vsmc_b2t import (
    StatefulONNXVSMCArticulatoryDecoder,
    VSMCCausalArticulatoryConfig,
    VSMCCausalArticulatoryNet,
    export_vsmc_stream_b_onnx,
    smooth_trial_batch_torch,
    viterbi_forced_align_b2t_phrases,
)
from neurovocal.evaluation.articulatory_metrics import (
    evaluate_8d_trajectories_with_permutation,
    mel_cepstral_distortion_db,
)
from neurovocal.neuro_dsp.causal_ieeg_dsp import (
    CausalIEEGDSPConfig,
    CausalIEEGFeatureExtractor,
    TrainSplitFeatureScaler,
)
from neurovocal.synthesizers import render_tract_via_chimera_cli


def test_causal_ieeg_dsp_arbitrary_chunk_exact_equivalence() -> None:
    """Full-recording causal SOS DSP and irregular LSL chunks (20/21 samples) must match < 1e-6."""
    rng = np.random.default_rng(77)
    channels = ["LH1", "LH2", "LH3", "LH4", "RH1", "RH2", "RH3", "RH4"]
    raw_ieeg = rng.standard_normal((4096, len(channels))).astype(np.float32)

    cfg = CausalIEEGDSPConfig(srate_hz=1024.0, target_fps_hz=50.0)
    dsp_batch = CausalIEEGFeatureExtractor(channels, cfg)
    feat_batch = dsp_batch.push_samples(raw_ieeg)
    assert feat_batch.shape == (200, dsp_batch.feature_dim)

    # Fit zero-leakage scaler strictly on first 140 frames
    scaler = TrainSplitFeatureScaler.fit(feat_batch[:140])
    dsp_batch.reset()
    dsp_batch.set_scaler(scaler)
    scaled_batch = dsp_batch.push_samples(raw_ieeg)

    # Stream in realistic 1024 Hz / 50 Hz alternating 20- and 21-sample LSL chunks
    dsp_stream = CausalIEEGFeatureExtractor(channels, cfg, scaler=scaler)
    parts = []
    pos = 0
    step_idx = 0
    while pos < raw_ieeg.shape[0]:
        chunk_len = 20 if (step_idx % 2 == 0) else 21
        step_idx += 1
        out = dsp_stream.push_samples(raw_ieeg[pos : pos + chunk_len])
        if out.shape[0] > 0:
            parts.append(out)
        pos += chunk_len

    scaled_stream = np.concatenate(parts, axis=0)
    assert scaled_batch.shape == scaled_stream.shape
    max_diff = float(np.max(np.abs(scaled_batch - scaled_stream)))
    assert max_diff < 1e-6, f"Causal iEEG DSP batch vs chunked mismatch: {max_diff}"


def test_stream_b_pytorch_batch_vs_stateful_onnx_equivalence_and_latency(
    tmp_path: Path,
) -> None:
    """Batch `CausalArticulatoryNet` and 20 ms stateful ONNX step must agree < 1e-5 & P99 < 3ms."""
    torch.manual_seed(2026)
    cfg = CausalArticulatoryConfig(in_features=240, spatial_dim=128, hidden_dim=128, gru_layers=2)
    net = CausalArticulatoryNet(cfg).eval()

    onnx_path = export_stream_b_step_onnx(net, tmp_path / "stream_b_step.onnx")
    dec_raw = StatefulONNXArticulatoryDecoder(
        onnx_path, enable_kalman=False, enable_schmitt_vad=False
    )

    rng = np.random.default_rng(101)
    x_np = rng.standard_normal((160, cfg.in_features)).astype(np.float32)

    with torch.no_grad():
        batch_tract_t, batch_vad_logits = net.forward_batch(torch.from_numpy(x_np).unsqueeze(0))
        batch_tract = batch_tract_t.squeeze(0).numpy()
        batch_vad = torch.sigmoid(batch_vad_logits).squeeze(0).numpy()

    stream_tracts = []
    stream_vads = []
    for t in range(x_np.shape[0]):
        tr_8d, v_prob, _ = dec_raw.step_raw_probs(x_np[t])
        stream_tracts.append(tr_8d)
        stream_vads.append(v_prob)

    stream_tract_mat = np.stack(stream_tracts, axis=0)
    stream_vad_vec = np.asarray(stream_vads, dtype=np.float32)

    assert float(np.max(np.abs(batch_tract - stream_tract_mat))) < 1e-5
    assert float(np.max(np.abs(batch_vad - stream_vad_vec))) < 1e-5

    # Benchmark full ONNX + Steady-State Kalman + Schmitt VAD latency over 500 frames
    dec_full = StatefulONNXArticulatoryDecoder(
        onnx_path, enable_kalman=True, enable_schmitt_vad=True
    )
    bench_x = rng.standard_normal((540, cfg.in_features)).astype(np.float32)
    for i in range(40):
        dec_full.step_event(bench_x[i])
    gc.collect()

    lat_ms = []
    for i in range(40, 540):
        t0 = time.perf_counter_ns()
        ev = dec_full.step_event(bench_x[i])
        lat_ms.append((time.perf_counter_ns() - t0) * 1e-6)
        assert len(ev.tract_params) == 8

    p50 = float(np.percentile(lat_ms, 50))
    p99 = float(np.percentile(lat_ms, 99))
    ci_scale = 3.0 if os.environ.get("CI") == "true" else 1.0
    assert p50 < 1.0 * ci_scale, f"Stream B step P50 too slow: {p50:.3f} ms"
    assert p99 < 3.0 * ci_scale, f"Stream B step P99 exceeded 3.0 ms: {p99:.3f} ms"


def test_kalman_schmitt_calibrator_and_chimera_tract_cli(tmp_path: Path) -> None:
    """Verify 8D calibrator, permutation/MCD metrics, and native `chimera render tract`."""
    gate = SchmittVADGate(open_thresh=0.55, close_thresh=0.35)
    assert gate.step(0.40) == 0.0
    assert gate.step(0.60) >= 0.55
    assert gate.step(0.42) >= 0.50  # Hysteresis holds gate open above 0.35!
    assert gate.step(0.20) == 0.0

    kalman = DualBandwidthKalmanSmoother()
    step_in = np.ones(8, dtype=np.float32) * 0.8
    kalman.step(np.zeros(8, dtype=np.float32))
    out1 = kalman.step(step_in)
    # Fast channels (e.g. tongue_tip=2, lip_aperture=4) respond faster than slow jaw_open=3
    assert out1[2] > out1[3]

    # Calibrator + permutation test
    t_len = 240
    t_grid = np.linspace(0.0, 4.0 * np.pi, t_len, dtype=np.float32)
    ema = np.column_stack([np.sin(t_grid + 0.3 * k) for k in range(12)]).astype(np.float32)
    vad = (np.sin(t_grid) > -0.2).astype(np.float32)
    sparc = SPARC15DFeatures(
        ema_12d=ema,
        pitch_hz=(130.0 + 25.0 * np.sin(t_grid)).astype(np.float32),
        periodicity=(0.85 * vad).astype(np.float32),
        loudness=(0.25 * vad + 0.02).astype(np.float32),
        nasal_ratio=np.full(t_len, 0.3, dtype=np.float32),
        vad_mask=vad,
    )
    cal = SPARC15DToChimera8DCalibrator.fit_on_train(sparc, train_end_frame=160)
    tract_8d, vad_out = cal.transform(sparc)
    assert tract_8d.shape == (t_len, 8)
    assert float(np.min(tract_8d)) >= 0.0 and float(np.max(tract_8d)) <= 1.0

    noisy_pred = np.clip(
        tract_8d + 0.05 * np.random.default_rng(3).standard_normal(tract_8d.shape), 0.0, 1.0
    )
    summary = evaluate_8d_trajectories_with_permutation(
        tract_8d, noisy_pred, num_permutations=200, min_shift_frames=30
    )
    assert summary.mean_pearson_r > 0.80
    assert summary.overall_perm_p_value < 0.02

    # Verify headless `chimera render tract` synthesizes real voiced audio if vendor binary exists
    paths = StoragePaths.from_env()
    chimera_bin = paths.vendor_chimera / "target" / "release" / "chimera"
    if chimera_bin.exists():
        wav_path = render_tract_via_chimera_cli(
            tract_8d[:60],
            tmp_path / "tract_test.wav",
            vad_probs=vad_out[:60],
            chimera_bin=chimera_bin,
            chimera_repo_dir=paths.vendor_chimera,
            body="male",
        )
        assert wav_path.exists() and wav_path.stat().st_size > 48000
        # MCD of a signal with itself must be identically 0.0 dB
        dummy_sig = np.sin(2.0 * np.pi * 160.0 * np.arange(16000) / 16000.0)
        assert mel_cepstral_distortion_db(dummy_sig, dummy_sig, 16000, 16000) == 0.0


def test_vsmc_stream_b_batch_vs_onnx_equivalence_and_latency(tmp_path: Path) -> None:
    """`VSMCCausalArticulatoryNet` batch PyTorch vs 20 ms ONNX step must match < 1e-5."""
    torch.manual_seed(2026)
    cfg = VSMCCausalArticulatoryConfig(
        neural_dim=512,
        conv_dim=128,
        hidden_dim=160,
        gru_layers=3,
        num_days=4,
    )
    net = VSMCCausalArticulatoryNet(cfg).eval()
    with torch.no_grad():
        net.day_biases.normal_(0.0, 0.15)
        net.day_weights.add_(0.03 * torch.randn_like(net.day_weights))

    onnx_path = export_vsmc_stream_b_onnx(net, tmp_path / "vsmc_step.onnx")
    dec_raw = StatefulONNXVSMCArticulatoryDecoder(
        onnx_path, day_idx=2, enable_kalman=False, enable_schmitt_vad=False
    )

    rng = np.random.default_rng(314)
    raw_trial = rng.standard_normal((120, 512)).astype(np.float32)

    with torch.no_grad():
        sm_t = smooth_trial_batch_torch(raw_trial, cfg).unsqueeze(0)
        day_t = torch.tensor([2], dtype=torch.int64)
        batch_tr_t, batch_vad_logits = net.forward_batch(sm_t, day_t)
        batch_tr = batch_tr_t.squeeze(0).numpy()
        batch_vad = torch.sigmoid(batch_vad_logits).squeeze(0).numpy()

    stream_tr, stream_vad, _ = dec_raw.decode_trial_streaming(raw_trial)
    assert float(np.max(np.abs(batch_tr - stream_tr))) < 1e-5
    assert float(np.max(np.abs(batch_vad - stream_vad))) < 1e-5

    dec_prod = StatefulONNXVSMCArticulatoryDecoder(
        onnx_path, day_idx=2, enable_kalman=False, enable_schmitt_vad=True
    )
    bench = rng.standard_normal((340, 512)).astype(np.float32)
    for i in range(40):
        dec_prod.push_raw_frame(bench[i])
    gc.collect()

    lat_ms = []
    for i in range(40, 340):
        t0 = time.perf_counter_ns()
        ev = dec_prod.push_raw_frame(bench[i])
        lat_ms.append((time.perf_counter_ns() - t0) * 1e-6)
        assert len(ev.tract_params) == 8
    ci_scale = 3.0 if os.environ.get("CI") == "true" else 1.0
    assert float(np.percentile(lat_ms, 50)) < 1.5 * ci_scale
    assert float(np.percentile(lat_ms, 99)) < 4.0 * ci_scale


def test_variance_restoration_and_viterbi_forced_align() -> None:
    """Verify zero-leakage `VarianceRestorationCalibrator` and monotonic CTC Viterbi alignment."""
    rng = np.random.default_rng(19)
    gt = np.clip(0.5 + 0.25 * rng.standard_normal((300, 8)), 0.0, 1.0).astype(np.float32)
    shrunk = (0.5 + 0.45 * (gt - 0.5)).astype(np.float32)
    vad = np.ones(300, dtype=np.float32)

    cal = VarianceRestorationCalibrator.fit_on_train(shrunk[:200], gt[:200], vad[:200])
    restored = np.stack([cal.apply(shrunk[i]) for i in range(200, 300)], axis=0)
    assert float(np.std(restored)) > float(np.std(shrunk[200:])) * 1.6

    q_cal = MonotonicQuantileCalibrator.fit_on_train(shrunk[:200], gt[:200], vad[:200])
    q_restored = np.stack([q_cal.apply(shrunk[i]) for i in range(200, 300)], axis=0)
    assert float(np.std(q_restored[:, 0])) > float(np.std(shrunk[200:, 0])) * 1.6

    # Synthetic 30-step CTC log-posterior sequence for targets [27 (P), 2 (AE), 31 (T), 40 (SIL)]
    logits = np.full((30, 41), -8.0, dtype=np.float32)
    logits[0:4, 0] = 0.0
    logits[4:9, 27] = 0.0
    logits[9:16, 2] = 0.0
    logits[16:21, 31] = 0.0
    logits[21:30, 40] = 0.0
    log_probs = logits - np.logaddexp.reduce(logits, axis=1, keepdims=True)
    targets = np.array([27, 2, 31, 40], dtype=np.int64)

    phrases = viterbi_forced_align_b2t_phrases(log_probs, targets, patch_stride_sec=0.08)
    assert len(phrases) == 1
    t0, segs = phrases[0]
    assert 0.25 <= t0 <= 0.40
    assert [s["ipa"] for s in segs] == ["p", "æ", "t"]
    assert segs[-1]["word_end"] is True
