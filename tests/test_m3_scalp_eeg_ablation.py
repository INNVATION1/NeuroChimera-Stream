"""CI unit, causal equivalence, & EMG-honesty rejection tests for M3 (`causal_scalp_eeg_dsp`)."""

from __future__ import annotations

import numpy as np

from neurovocal.neuro_dsp.causal_ieeg_dsp import TrainSplitFeatureScaler
from neurovocal.neuro_dsp.causal_scalp_eeg_dsp import (
    CausalScalpEEGDSPConfig,
    CausalScalpEEGFeatureExtractor,
    ScalpBandRegime,
    SpatialFilterMode,
    TrainSplitArtifactRegressor,
    build_spatial_projection_matrix,
)

_TEST_CHANS: tuple[str, ...] = (
    "FP1",
    "FP2",
    "F7",
    "F3",
    "FZ",
    "F4",
    "F8",
    "FT7",
    "FC5",
    "FC3",
    "C5",
    "C3",
    "CZ",
    "C4",
    "C6",
    "T7",
    "T8",
    "CP5",
    "CP3",
    "PZ",
)


def test_scalp_eeg_dsp_batch_vs_chunked_exact_equivalence() -> None:
    """Batch vs irregular LSL chunks (19/21 samples) must match < 1e-6 across regimes."""
    rng = np.random.default_rng(2026)
    raw_eeg = rng.standard_normal((5000, len(_TEST_CHANS))).astype(np.float32)
    raw_ref = rng.standard_normal((5000, 4)).astype(np.float32)

    art_reg = TrainSplitArtifactRegressor.fit(raw_eeg[:3500], raw_ref[:3500])

    for regime in (
        ScalpBandRegime.FULL_BAND_WITH_EMG,
        ScalpBandRegime.MOTOR_LOW_FREQ_0_30HZ,
        ScalpBandRegime.PURE_MU_BETA_8_30HZ,
    ):
        cfg = CausalScalpEEGDSPConfig(
            srate_hz=1000.0,
            target_fps_hz=50.0,
            spatial_mode=SpatialFilterMode.SURFACE_LAPLACIAN,
            band_regime=regime,
        )
        dsp_init = CausalScalpEEGFeatureExtractor(
            _TEST_CHANS, cfg, artifact_regressor=art_reg
        )
        unscaled = dsp_init.push_samples(raw_eeg, raw_ref)
        assert unscaled.shape == (250, dsp_init.feature_dim)

        scaler = TrainSplitFeatureScaler.fit(unscaled[:175])
        dsp_batch = CausalScalpEEGFeatureExtractor(
            _TEST_CHANS, cfg, scaler=scaler, artifact_regressor=art_reg
        )
        batch_out = dsp_batch.push_samples(raw_eeg, raw_ref)

        dsp_stream = CausalScalpEEGFeatureExtractor(
            _TEST_CHANS, cfg, scaler=scaler, artifact_regressor=art_reg
        )
        chunks = []
        pos = 0
        step = 0
        while pos < raw_eeg.shape[0]:
            c_len = 19 if (step % 2 == 0) else 21
            step += 1
            out = dsp_stream.push_samples(
                raw_eeg[pos : pos + c_len], raw_ref[pos : pos + c_len]
            )
            if out.shape[0] > 0:
                chunks.append(out)
            pos += c_len

        stream_out = np.concatenate(chunks, axis=0)
        assert batch_out.shape == stream_out.shape
        max_diff = float(np.max(np.abs(batch_out - stream_out)))
        assert max_diff < 1e-6, f"Mismatch for {regime}: {max_diff}"


def test_surface_laplacian_and_low_freq_regime_reject_myoelectric_emg() -> None:
    """Verify `0.5-30 Hz` + Surface Laplacian + Ref Regression rejects 85 Hz facial EMG."""
    fs = 1000.0
    n_samp = 6000
    t = np.arange(n_samp, dtype=np.float64) / fs

    # Focal 10 Hz mu-rhythm speech motor envelope on C3 (index 11)
    c3_idx = _TEST_CHANS.index("C3")
    motor_env = 0.5 * (1.0 - np.cos(2.0 * np.pi * 0.8 * t))
    cortical_10hz = motor_env * np.sin(2.0 * np.pi * 10.5 * t)

    # Massive 12x amplitude 85 Hz temporalis EMG burst during simulated mouth opening
    emg_gate = (np.sin(2.0 * np.pi * 1.3 * t) > 0.2).astype(np.float64)
    emg_burst = 12.0 * emg_gate * np.sin(2.0 * np.pi * 85.0 * t)

    eeg = 0.05 * np.random.default_rng(7).standard_normal((n_samp, len(_TEST_CHANS)))
    eeg[:, c3_idx] += cortical_10hz
    # Realistic non-uniform temporalis EMG spatial gradient (leaks past CAR!)
    emg_spatial_gain = np.linspace(1.0, 0.15, len(_TEST_CHANS), dtype=np.float64)
    eeg += emg_burst[:, np.newaxis] * emg_spatial_gain[np.newaxis, :]
    ref = np.column_stack([emg_burst, 0.3 * np.sin(2.0 * np.pi * 2.0 * t)])

    # 1. Surface Laplacian must annihilate spatially uniform common-mode potentials (< 1e-12)
    lap_mat = build_spatial_projection_matrix(_TEST_CHANS, SpatialFilterMode.SURFACE_LAPLACIAN)
    uniform_vec = np.ones(len(_TEST_CHANS), dtype=np.float64)
    assert float(np.max(np.abs(lap_mat @ uniform_vec))) < 1e-12

    # 2. Compare broadband CAR (no EMG stripping) vs 0.5-30 Hz Laplacian + Ref Regression
    dsp_naive = CausalScalpEEGFeatureExtractor(
        _TEST_CHANS,
        CausalScalpEEGDSPConfig(
            srate_hz=fs,
            spatial_mode=SpatialFilterMode.CAR,
            band_regime=ScalpBandRegime.FULL_BAND_WITH_EMG,
        ),
    )
    feats_naive = dsp_naive.push_samples(eeg)

    reg = TrainSplitArtifactRegressor.fit(eeg[:4000], ref[:4000])
    dsp_clean = CausalScalpEEGFeatureExtractor(
        _TEST_CHANS,
        CausalScalpEEGDSPConfig(
            srate_hz=fs,
            spatial_mode=SpatialFilterMode.SURFACE_LAPLACIAN,
            band_regime=ScalpBandRegime.MOTOR_LOW_FREQ_0_30HZ,
        ),
        artifact_regressor=reg,
    )
    feats_clean = dsp_clean.push_samples(eeg, ref)

    # Naive broadband gamma/EMG channel tracks the 85 Hz EMG gate closely
    emg_50hz = emg_gate[19::20]
    n_ch = len(_TEST_CHANS)
    naive_emg_band_c3 = feats_naive[:, 3 * n_ch + c3_idx]
    r_naive_to_emg = float(np.corrcoef(naive_emg_band_c3[25:], emg_50hz[25:])[0, 1])
    assert r_naive_to_emg > 0.65

    # Clean 0.5-30 Hz mu-band on C3 recovers true 10 Hz cortical envelope (causal delay ~7 frames)
    gt_env_50hz = np.log(np.square(motor_env[19::20]) * 0.5 + 1e-3)
    clean_mu_c3 = feats_clean[:, 1 * n_ch + c3_idx]
    lag = 7  # ~140 ms physical group delay of causal 4th-order 5 Hz narrowband 8-13 Hz SOS + EMA
    r_clean_to_motor = float(np.corrcoef(clean_mu_c3[35 + lag :], gt_env_50hz[35:-lag])[0, 1])
    r_clean_to_emg = abs(float(np.corrcoef(clean_mu_c3[35:], emg_50hz[35:])[0, 1]))
    assert r_clean_to_motor > 0.85
    assert r_clean_to_emg < 0.25
