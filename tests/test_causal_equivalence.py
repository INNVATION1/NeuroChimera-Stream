"""CI tests enforcing strict offline-batch vs. 20 ms ONNX streaming equivalence (< 1e-5 / 1e-6)."""

from __future__ import annotations

import gc
import os
import time
from pathlib import Path

import numpy as np
import torch

from neurovocal.datasets.b2t25_dataset import edit_distance, phoneme_error_rate
from neurovocal.decoders.stream_a_phoneme_ctc import (
    CausalPhonemeCTCConfig,
    CausalPhonemeCTCNet,
    StatefulONNXPhonemeDecoder,
    StreamingCTCEmitter,
    batch_smooth_numpy_to_torch,
    ctc_greedy_decode_ids,
    export_streaming_step_onnx,
)
from neurovocal.neuro_dsp.causal_b2t_dsp import (
    CausalPatchAccumulator,
    CausalSpikeSmoother,
    smooth_batch_causal,
)


def test_causal_spike_smoother_and_patcher_exact_equivalence() -> None:
    """Frame-by-frame 20 ms smoother + patcher must match batch left-padded tensors."""
    rng = np.random.default_rng(123)
    raw = rng.standard_normal((164, 64)).astype(np.float32)

    batch_sm = smooth_batch_causal(raw, kernel_len=5, sigma_bins=2.0)

    smoother = CausalSpikeSmoother(num_features=64, kernel_len=5, sigma_bins=2.0)
    stream_sm = np.stack([smoother.step(raw[t]) for t in range(raw.shape[0])], axis=0)

    max_diff = float(np.max(np.abs(batch_sm - stream_sm)))
    assert max_diff < 1e-6, f"Causal smoother batch vs stream mismatch: {max_diff}"

    # Verify CausalPatchAccumulator against CausalPhonemeCTCNet.extract_causal_patches
    cfg = CausalPhonemeCTCConfig(neural_dim=64, patch_size=14, patch_stride=4)
    net = CausalPhonemeCTCNet(cfg)
    batch_patches = (
        net.extract_causal_patches(torch.from_numpy(batch_sm).unsqueeze(0)).squeeze(0).numpy()
    )

    patcher = CausalPatchAccumulator(num_features=64, patch_size=14, patch_stride=4)
    stream_patches_list = []
    for t in range(batch_sm.shape[0]):
        p = patcher.push_frame(batch_sm[t])
        if p is not None:
            stream_patches_list.append(p)
    stream_patches = np.stack(stream_patches_list, axis=0)

    assert batch_patches.shape == stream_patches.shape
    np.testing.assert_allclose(batch_patches, stream_patches, atol=1e-6)


def test_pytorch_batch_vs_stateful_onnx_streaming_equivalence(tmp_path: Path) -> None:
    """Full-trial PyTorch forward and 20 ms step-by-step ONNX Runtime must match < 1e-5."""
    torch.manual_seed(7)
    cfg = CausalPhonemeCTCConfig(
        neural_dim=128,
        hidden_dim=192,
        num_layers=3,
        num_days=4,
        patch_size=14,
        patch_stride=4,
    )
    net = CausalPhonemeCTCNet(cfg).eval()

    # Perturb day weights & non-zero biases so day-specific boundary handling is exercised
    with torch.no_grad():
        net.day_weights.add_(0.05 * torch.randn_like(net.day_weights))
        net.day_biases.normal_(mean=0.0, std=0.15)

    onnx_path = export_streaming_step_onnx(net, tmp_path / "test_step.onnx")
    stream_dec = StatefulONNXPhonemeDecoder(onnx_path, day_idx=2)

    rng = np.random.default_rng(99)
    raw_trial = rng.standard_normal((200, cfg.neural_dim)).astype(np.float32)

    with torch.no_grad():
        x_sm = batch_smooth_numpy_to_torch(raw_trial, cfg)
        day_t = torch.tensor([2], dtype=torch.int64)
        batch_lp_t, _ = net.forward_batch(x_sm, day_t)
        batch_lp = batch_lp_t.squeeze(0).numpy()

    stream_lp = stream_dec.decode_trial_streaming(raw_trial)
    assert batch_lp.shape == stream_lp.shape == (50, cfg.num_classes)

    max_err = float(np.max(np.abs(batch_lp - stream_lp)))
    assert max_err < 1e-5, f"Batch PyTorch vs 20 ms ONNX streaming max error {max_err} >= 1e-5"

    # Greedy CTC collapse and StreamingCTCEmitter with min_confidence=0 must agree 100%
    offline_ids = ctc_greedy_decode_ids(batch_lp, min_prob=0.0)
    emitter = StreamingCTCEmitter(min_confidence=0.0)
    for step_idx in range(stream_lp.shape[0]):
        emitter.step(stream_lp[step_idx])
    assert list(emitter.emitted_b2t_ids) == offline_ids


def test_512d_onnx_single_step_latency_budget(tmp_path: Path) -> None:
    """Full 512-dim 4-layer GRU single-step ONNX inference must satisfy P99 < 3.0 ms."""
    cfg = CausalPhonemeCTCConfig(
        neural_dim=512,
        hidden_dim=384,
        num_layers=4,
        num_days=6,
        patch_size=14,
        patch_stride=4,
    )
    net = CausalPhonemeCTCNet(cfg).eval()
    onnx_path = export_streaming_step_onnx(net, tmp_path / "full_512d_step.onnx")
    stream_dec = StatefulONNXPhonemeDecoder(onnx_path, day_idx=0)

    rng = np.random.default_rng(2026)
    frames = rng.standard_normal((1200, 512)).astype(np.float32)

    # Warm-up 40 frames (10 ONNX GRU steps) and flush pytest collection garbage
    for i in range(40):
        stream_dec.push_raw_frame(frames[i])
    gc.collect()

    onnx_step_times_ms: list[float] = []
    for i in range(40, 1200):
        t0 = time.perf_counter_ns()
        lp, _ = stream_dec.push_raw_frame(frames[i])
        dt_ms = (time.perf_counter_ns() - t0) * 1e-6
        if lp is not None:
            onnx_step_times_ms.append(dt_ms)

    p50 = float(np.percentile(onnx_step_times_ms, 50))
    p99 = float(np.percentile(onnx_step_times_ms, 99))
    ci_scale = 6.0 if os.environ.get("CI") == "true" else 1.0
    assert p50 < 1.5 * ci_scale, f"ONNX step P50 too slow: {p50:.3f} ms"
    assert p99 < 3.0 * ci_scale, (
        f"ONNX step P99 exceeded {3.0 * ci_scale:.1f} ms budget: {p99:.3f} ms"
    )


def test_per_edit_distance_metric() -> None:
    assert edit_distance([1, 2, 3], [1, 2, 3]) == 0
    assert edit_distance([1, 2, 3, 4], [1, 3, 5]) == 2
    assert phoneme_error_rate([[1, 2, 3, 4]], [[1, 2, 4, 4]]) == 0.25
