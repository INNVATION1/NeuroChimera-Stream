"""Quantitative evaluation metrics for Stream B continuous articulatory & acoustic synthesis.

Includes:
  1. Per-dimension Pearson correlation `r` and `RMSE`.
  2. Circular-Shift Permutation Test (`1,000` shifts, `min_shift >= 5 s`) preserving exact
     signal autocorrelation spectra to guard against spurious slow-drift correlations.
  3. Mel-Cepstral Distortion (`MCD`, in dB) over 13 MFCCs (`c_1..c_13`) on active speech frames.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy import fft, signal

Float32Array = npt.NDArray[np.float32]
Float64Array = npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class ArticulatoryEvalSummary:
    """Statistical summary across CHIMERA's 8 continuous articulatory registers."""

    pearson_r_per_dim: tuple[float, ...]
    rmse_per_dim: tuple[float, ...]
    perm_p_value_per_dim: tuple[float, ...]
    mean_pearson_r: float
    mean_rmse: float
    overall_perm_p_value: float


def pearson_r_1d(y_true: npt.NDArray[np.floating], y_pred: npt.NDArray[np.floating]) -> float:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    t_c = yt - np.mean(yt)
    p_c = yp - np.mean(yp)
    denom = float(np.sqrt(np.sum(t_c * t_c) * np.sum(p_c * p_c)))
    if denom < 1e-12:
        return 0.0
    return float(np.sum(t_c * p_c) / denom)


def evaluate_8d_trajectories_with_permutation(
    y_true_t8: npt.NDArray[np.floating],
    y_pred_t8: npt.NDArray[np.floating],
    *,
    num_permutations: int = 1000,
    min_shift_frames: int = 150,
    seed: int = 42,
) -> ArticulatoryEvalSummary:
    """Compute per-dim `r`, `RMSE`, and 1,000-iteration circular-shift permutation p-values."""
    yt = np.asarray(y_true_t8, dtype=np.float64)
    yp = np.asarray(y_pred_t8, dtype=np.float64)
    if yt.shape != yp.shape or yt.ndim != 2 or yt.shape[1] != 8:
        raise ValueError(f"Mismatched or non-8D trajectory shapes: {yt.shape} vs {yp.shape}")

    n_frames = int(yt.shape[0])
    eff_min_shift = min(min_shift_frames, max(1, n_frames // 5))
    max_shift = max(eff_min_shift + 1, n_frames - eff_min_shift)

    obs_r = [pearson_r_1d(yt[:, k], yp[:, k]) for k in range(8)]
    rmses = [float(np.sqrt(np.mean(np.square(yt[:, k] - yp[:, k])))) for k in range(8)]
    obs_mean_r = float(np.mean(obs_r))

    # Vectorized normalized signals for fast exact 1,000-shift circular correlation
    yt_norm = yt - np.mean(yt, axis=0, keepdims=True)
    yp_norm = yp - np.mean(yp, axis=0, keepdims=True)
    yt_sd = np.sqrt(np.sum(np.square(yt_norm), axis=0, keepdims=True)) + 1e-12
    yp_sd = np.sqrt(np.sum(np.square(yp_norm), axis=0, keepdims=True)) + 1e-12
    yt_u = yt_norm / yt_sd
    yp_u = yp_norm / yp_sd

    rng = np.random.default_rng(seed)
    shifts = rng.integers(eff_min_shift, max_shift, size=num_permutations)

    exceed_counts = np.zeros(8, dtype=np.int64)
    exceed_mean = 0
    for sh in shifts:
        shifted = np.roll(yp_u, int(sh), axis=0)
        r_null = np.sum(yt_u * shifted, axis=0)  # (8,)
        exceed_counts += (r_null >= np.asarray(obs_r)).astype(np.int64)
        if float(np.mean(r_null)) >= obs_mean_r:
            exceed_mean += 1

    denom_p = float(num_permutations + 1)
    p_vals = tuple(float((int(c) + 1) / denom_p) for c in exceed_counts)
    overall_p = float((exceed_mean + 1) / denom_p)

    return ArticulatoryEvalSummary(
        pearson_r_per_dim=tuple(round(r, 4) for r in obs_r),
        rmse_per_dim=tuple(round(e, 4) for e in rmses),
        perm_p_value_per_dim=tuple(round(p, 5) for p in p_vals),
        mean_pearson_r=round(obs_mean_r, 4),
        mean_rmse=round(float(np.mean(rmses)), 4),
        overall_perm_p_value=round(overall_p, 5),
    )


def _hz_to_mel(hz: Float64Array | float) -> Float64Array | float:
    return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)


def _mel_to_hz(mel: Float64Array) -> Float64Array:
    out: Float64Array = 700.0 * (np.power(10.0, mel / 2595.0) - 1.0)
    return out


def _build_mel_filterbank(sr: int, n_fft: int, n_mels: int = 26) -> Float64Array:
    f_min = 60.0
    f_max = min(7600.0, 0.48 * sr)
    mels = np.linspace(float(_hz_to_mel(f_min)), float(_hz_to_mel(f_max)), n_mels + 2)
    hz_pts = _mel_to_hz(mels)
    bins = np.floor((n_fft + 1) * hz_pts / sr).astype(np.int64)
    n_bins = n_fft // 2 + 1
    fb = np.zeros((n_mels, n_bins), dtype=np.float64)
    for m in range(1, n_mels + 1):
        b_left, b_center, b_right = int(bins[m - 1]), int(bins[m]), int(bins[m + 1])
        if b_center > b_left:
            for k in range(b_left, b_center):
                fb[m - 1, k] = (k - b_left) / (b_center - b_left)
        if b_right > b_center:
            for k in range(b_center, b_right):
                fb[m - 1, k] = (b_right - k) / (b_right - b_center)
    return fb


def _extract_mfcc_13(
    audio: npt.NDArray[np.floating], sr: int, target_sr: int = 16000
) -> tuple[Float64Array, Float64Array]:
    wav = np.asarray(audio, dtype=np.float64).reshape(-1)
    if sr != target_sr and wav.size > 0:
        g = math.gcd(int(sr), int(target_sr))
        wav = signal.resample_poly(wav, target_sr // g, sr // g)

    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if peak > 1e-8:
        wav = wav / peak

    win = int(0.025 * target_sr)  # 400
    hop = int(0.020 * target_sr)  # 320 (50 Hz)
    n_fft = 512
    if wav.size < win:
        wav = np.pad(wav, (0, win - wav.size))

    _, _, zxx = signal.stft(
        wav,
        fs=target_sr,
        window="hann",
        nperseg=win,
        noverlap=win - hop,
        nfft=n_fft,
        boundary=None,
        padded=False,
    )
    power = np.square(np.abs(zxx)).T  # (T_frames, n_bins)
    rms_env = np.sqrt(np.mean(power, axis=-1))
    fb = _build_mel_filterbank(target_sr, n_fft, n_mels=26)
    # Kubichek (1993) log-magnitude Mel cepstrum: c_m = (1/M) * sum_k ln(A_k) * cos(...)
    log_mag_mel = 0.5 * np.log(np.maximum(power @ fb.T, 1e-10))
    mfcc_all = fft.dct(log_mag_mel, type=2, axis=-1, norm=None) / (2.0 * 26.0)
    return mfcc_all[:, 1:14], rms_env


def mel_cepstral_distortion_db(
    ref_audio: npt.NDArray[np.floating],
    syn_audio: npt.NDArray[np.floating],
    sr_ref: int,
    sr_syn: int,
) -> float:
    """Compute Mel-Cepstral Distortion (MCD, dB) over `c_1..c_13` on active reference frames."""
    c_ref, env_ref = _extract_mfcc_13(ref_audio, sr_ref)
    c_syn, _ = _extract_mfcc_13(syn_audio, sr_syn)
    n = min(c_ref.shape[0], c_syn.shape[0])
    if n == 0:
        return 0.0
    c_ref = c_ref[:n]
    c_syn = c_syn[:n]
    env_ref = env_ref[:n]

    thresh = float(np.percentile(env_ref, 25)) + 0.10 * (
        float(np.percentile(env_ref, 95)) - float(np.percentile(env_ref, 25))
    )
    active = env_ref >= thresh
    if int(np.sum(active)) < 3:
        active = np.ones(n, dtype=bool)

    diff = c_ref[active] - c_syn[active]
    euc = np.sqrt(np.sum(np.square(diff), axis=-1))
    scale = (10.0 * math.sqrt(2.0)) / math.log(10.0)
    return round(float(scale * np.mean(euc)), 3)
