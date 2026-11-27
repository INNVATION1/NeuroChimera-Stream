"""Strictly causal multi-subband intracranial sEEG/ECoG DSP pipeline (`1024/2048 Hz -> 50 Hz`).

Enforces 100% online causality (zero `filtfilt`, zero lookahead, explicit `zi` filter states):
  1. Local bipolar shaft re-referencing (`LH2 - LH1`, etc.) to reject common-mode volume conduction.
  2. Cascaded causal IIR notch bank (`50, 100, 150 Hz` or `60, 120, 180 Hz`).
  3. Three parallel causal neural feature pathways decimated to exact `50 Hz` (`20 ms` grid):
     - Subband 1: Low High-Gamma (`70-105 Hz` 4th-order Butterworth SOS) log-power envelope
     - Subband 2: High High-Gamma (`105-150 Hz` 4th-order Butterworth SOS) log-power envelope
     - Subband 3: Low-frequency motor potential / mu-beta (`0.5-22 Hz` Nyquist-safe SOS)

Guarantees exact batch-vs-chunked streaming equivalence (`max |batch - chunked| < 1e-6`)
across arbitrary incoming LSL chunk sizes.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy import signal

Float32Array = npt.NDArray[np.float32]
Float64Array = npt.NDArray[np.float64]

_SHAFT_RE = re.compile(r"^([A-Za-z]+)(\d+)$")


def build_sEEG_bipolar_pairs(channel_names: Sequence[str]) -> list[tuple[int, int, str]]:
    """Pair adjacent contacts along each sEEG electrode shaft (`(idx_plus, idx_minus, label)`).

    Falls back to consecutive channel differences if names do not follow `<SHAFT><NUM>` format.
    """
    shaft_groups: dict[str, list[tuple[int, int, str]]] = {}
    for idx, raw_name in enumerate(channel_names):
        clean = raw_name.strip()
        m = _SHAFT_RE.match(clean)
        if m is not None:
            shaft = m.group(1).upper()
            contact_num = int(m.group(2))
            shaft_groups.setdefault(shaft, []).append((contact_num, idx, clean))

    pairs: list[tuple[int, int, str]] = []
    for shaft in sorted(shaft_groups.keys()):
        contacts = sorted(shaft_groups[shaft], key=lambda item: item[0])
        for k in range(len(contacts) - 1):
            num_a, idx_a, name_a = contacts[k]
            num_b, idx_b, name_b = contacts[k + 1]
            # Only pair contiguous or near-contiguous contacts on the same physical shaft
            if (num_b - num_a) <= 2:
                pairs.append((idx_b, idx_a, f"{name_b}-{name_a}"))

    if not pairs and len(channel_names) >= 2:
        for idx in range(len(channel_names) - 1):
            pairs.append((idx + 1, idx, f"{channel_names[idx + 1]}-{channel_names[idx]}"))
    return pairs


@dataclass(frozen=True, slots=True)
class CausalIEEGDSPConfig:
    """Configuration for `CausalIEEGFeatureExtractor`."""

    srate_hz: float = 1024.0
    target_fps_hz: float = 50.0
    line_freq_hz: float = 50.0
    notch_q: float = 30.0
    hg_low_band_hz: tuple[float, float] = (70.0, 105.0)
    hg_high_band_hz: tuple[float, float] = (105.0, 150.0)
    lf_motor_band_hz: tuple[float, float] = (0.5, 22.0)
    envelope_tau_ms: float = 25.0
    log_eps: float = 1e-5
    zscore_clip: float = 6.0


@dataclass(frozen=True, slots=True)
class TrainSplitFeatureScaler:
    """Zero-leakage feature standardization fitted strictly on the chronological train split."""

    mean: Float32Array
    std: Float32Array
    clip: float = 6.0

    @classmethod
    def fit(cls, train_features_tf: Float32Array, clip: float = 6.0) -> TrainSplitFeatureScaler:
        arr = np.asarray(train_features_tf, dtype=np.float64)
        mu = np.mean(arr, axis=0)
        sd = np.std(arr, axis=0)
        sd = np.where(sd < 1e-6, 1.0, sd)
        return cls(
            mean=mu.astype(np.float32),
            std=sd.astype(np.float32),
            clip=clip,
        )

    def transform(self, features_tf: Float32Array) -> Float32Array:
        normed = (features_tf - self.mean) / self.std
        clipped: Float32Array = np.clip(normed, -self.clip, self.clip).astype(
            np.float32, copy=False
        )
        return clipped


class CausalIEEGFeatureExtractor:
    """Stateful sample-exact causal sEEG feature extractor (`(N_samp, C) -> (N_50Hz, 3*C_bip)`)."""

    def __init__(
        self,
        channel_names: Sequence[str],
        cfg: CausalIEEGDSPConfig | None = None,
        scaler: TrainSplitFeatureScaler | None = None,
    ) -> None:
        self.cfg = cfg if cfg is not None else CausalIEEGDSPConfig()
        self.bipolar_pairs = build_sEEG_bipolar_pairs(channel_names)
        if not self.bipolar_pairs:
            raise ValueError("Need at least 2 channels to construct bipolar sEEG derivations.")

        self._idx_plus = np.array([p[0] for p in self.bipolar_pairs], dtype=np.int64)
        self._idx_minus = np.array([p[1] for p in self.bipolar_pairs], dtype=np.int64)
        self._n_bip = len(self.bipolar_pairs)
        self._scaler = scaler

        fs = self.cfg.srate_hz
        nyq = 0.5 * fs

        # 1. Cascaded causal line-noise notch SOS (50/100/150 Hz)
        notch_sections: list[Float64Array] = []
        harmonic = self.cfg.line_freq_hz
        while harmonic < (nyq - 5.0):
            b_n, a_n = signal.iirnotch(harmonic, self.cfg.notch_q, fs=fs)
            notch_sections.append(signal.tf2sos(b_n, a_n))
            harmonic += self.cfg.line_freq_hz
        self._sos_notch: Float64Array = np.vstack(notch_sections)

        # 2. Dual High-Gamma 4th-order Butterworth bandpass SOS + Low-Freq Motor SOS
        self._sos_hg1: Float64Array = signal.butter(
            4, self.cfg.hg_low_band_hz, btype="bandpass", fs=fs, output="sos"
        )
        self._sos_hg2: Float64Array = signal.butter(
            4, self.cfg.hg_high_band_hz, btype="bandpass", fs=fs, output="sos"
        )
        self._sos_lf: Float64Array = signal.butter(
            4, self.cfg.lf_motor_band_hz, btype="bandpass", fs=fs, output="sos"
        )

        # 3. Sample-rate 1-pole causal EMA smoother on squared High-Gamma power
        tau_samples = max(1.0, (self.cfg.envelope_tau_ms / 1000.0) * fs)
        alpha = float(1.0 - np.exp(-1.0 / tau_samples))
        self._env_b = np.array([alpha], dtype=np.float64)
        self._env_a = np.array([1.0, -(1.0 - alpha)], dtype=np.float64)

        self._zi_notch = np.zeros((self._sos_notch.shape[0], 2, self._n_bip), dtype=np.float64)
        self._zi_hg1 = np.zeros((self._sos_hg1.shape[0], 2, self._n_bip), dtype=np.float64)
        self._zi_hg2 = np.zeros((self._sos_hg2.shape[0], 2, self._n_bip), dtype=np.float64)
        self._zi_lf = np.zeros((self._sos_lf.shape[0], 2, self._n_bip), dtype=np.float64)
        self._zi_env1 = np.zeros((1, self._n_bip), dtype=np.float64)
        self._zi_env2 = np.zeros((1, self._n_bip), dtype=np.float64)

        self._samples_seen: int = 0
        self._frames_emitted: int = 0

    @property
    def num_bipolar_channels(self) -> int:
        return self._n_bip

    @property
    def feature_dim(self) -> int:
        return 3 * self._n_bip

    def set_scaler(self, scaler: TrainSplitFeatureScaler | None) -> None:
        self._scaler = scaler

    def reset(self) -> None:
        """Zero all IIR filter state registers and reset sample/frame clocks."""
        self._zi_notch.fill(0.0)
        self._zi_hg1.fill(0.0)
        self._zi_hg2.fill(0.0)
        self._zi_lf.fill(0.0)
        self._zi_env1.fill(0.0)
        self._zi_env2.fill(0.0)
        self._samples_seen = 0
        self._frames_emitted = 0

    def _next_emit_sample_index(self) -> int:
        """Exact 1-based sample count at which frame `self._frames_emitted` completes."""
        return int(
            round((self._frames_emitted + 1) * (self.cfg.srate_hz / self.cfg.target_fps_hz))
        )

    def push_samples(self, raw_samples_nc: npt.NDArray[np.floating]) -> Float32Array:
        """Process `(N_samples, C_raw)` chunk causally and return `(K_ready, 3 * C_bip)` frames."""
        x = np.asarray(raw_samples_nc, dtype=np.float64)
        if x.ndim == 1:
            x = x[np.newaxis, :]
        n_samp = int(x.shape[0])
        if n_samp == 0:
            return np.zeros((0, self.feature_dim), dtype=np.float32)

        # 1. Local bipolar shaft derivation
        bip = x[:, self._idx_plus] - x[:, self._idx_minus]

        # 2. Causal line-noise notch cascade
        clean, self._zi_notch = signal.sosfilt(self._sos_notch, bip, axis=0, zi=self._zi_notch)

        # 3. Parallel subbands + causal power envelopes
        hg1, self._zi_hg1 = signal.sosfilt(self._sos_hg1, clean, axis=0, zi=self._zi_hg1)
        hg2, self._zi_hg2 = signal.sosfilt(self._sos_hg2, clean, axis=0, zi=self._zi_hg2)
        lf, self._zi_lf = signal.sosfilt(self._sos_lf, clean, axis=0, zi=self._zi_lf)

        env1, self._zi_env1 = signal.lfilter(
            self._env_b, self._env_a, np.square(hg1), axis=0, zi=self._zi_env1
        )
        env2, self._zi_env2 = signal.lfilter(
            self._env_b, self._env_a, np.square(hg2), axis=0, zi=self._zi_env2
        )

        # 4. Sample at exact 50 Hz (20 ms) sample boundaries -> zero drift across chunk sizes!
        start_sample = self._samples_seen
        end_sample = start_sample + n_samp
        local_pick_indices: list[int] = []
        while True:
            target_cum = self._next_emit_sample_index()
            if target_cum <= end_sample:
                local_pick_indices.append(target_cum - start_sample - 1)
                self._frames_emitted += 1
            else:
                break
        self._samples_seen = end_sample

        if not local_pick_indices:
            return np.zeros((0, self.feature_dim), dtype=np.float32)

        idx_arr = np.asarray(local_pick_indices, dtype=np.int64)
        eps = self.cfg.log_eps
        f_hg1 = np.log(np.maximum(env1[idx_arr], 0.0) + eps)
        f_hg2 = np.log(np.maximum(env2[idx_arr], 0.0) + eps)
        f_lf = lf[idx_arr]

        feat = np.concatenate([f_hg1, f_hg2, f_lf], axis=-1).astype(np.float32)
        if self._scaler is not None:
            feat = self._scaler.transform(feat)
        return feat
