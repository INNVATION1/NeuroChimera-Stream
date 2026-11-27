"""Strictly causal Scalp EEG DSP with Surface Laplacian & EMG/EOG Honesty Ablation (`M3`).

Implements zero-lookahead (`0` future samples, zero `filtfilt`, explicit `zi` filter states)
multi-regime Scalp EEG feature extraction at `50 Hz` (`20 ms` frame grid):
  1. Optional zero-leakage causal artifact regression (`TrainSplitArtifactRegressor`) removing
     dedicated `EMG`/`EOG` or peripheral muscular-rim (`FP1/FP2/F7/F8/FT7/FT8`) projections
     fitted strictly on `[0 : train_end]`.
  2. Spatial re-referencing (`CAR` Common Average Reference vs. 3D inverse-distance-weighted
     `k=4` Nearest-Neighbor `SURFACE_LAPLACIAN` sharpening ventral sensorimotor cortex).
  3. Three causal frequency-band honesty regimes (`ScalpBandRegime`):
     - `FULL_BAND_WITH_EMG` (`0.5-145 Hz`: `LMP 0.5-8 Hz` + `Mu 8-13 Hz` + `Beta 13-30 Hz`
       + `High-Freq Gamma/EMG 32-145 Hz` -> quantifies facial myoelectric inflation).
     - `MOTOR_LOW_FREQ_0_30HZ` (`0.5-30 Hz`: `LMP` + `Mu` + `Beta` -> strips `> 30 Hz` EMG).
     - `PURE_MU_BETA_8_30HZ` (`8-30 Hz`: `Mu` + `Beta` only -> strips both `> 30 Hz` EMG and
       `< 8 Hz` glossokinetic/movement slow drift, per Anastasopoulou et al., 2024).

Guarantees exact batch-vs-chunked streaming equivalence (`max |batch - chunked| < 1e-6`).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np
import numpy.typing as npt
from scipy import signal

from neurovocal.neuro_dsp.causal_ieeg_dsp import TrainSplitFeatureScaler

Float32Array = npt.NDArray[np.float32]
Float64Array = npt.NDArray[np.float64]


class SpatialFilterMode(str, Enum):
    """Spatial re-referencing operator applied sample-by-sample prior to spectral filtering."""

    CAR = "car"
    SURFACE_LAPLACIAN = "surface_laplacian"


class ScalpBandRegime(str, Enum):
    """Frequency-band honesty ablation regimes for overt/imagined Scalp EEG speech decoding."""

    FULL_BAND_WITH_EMG = "full_band_0_5_145hz"
    MOTOR_LOW_FREQ_0_30HZ = "motor_low_freq_0_5_30hz"
    PURE_MU_BETA_8_30HZ = "pure_mu_beta_8_30hz"


def _sph_deg_to_xyz(theta_deg: float, phi_deg: float) -> tuple[float, float, float]:
    """Convert EEGLAB spherical `(theta_deg, phi_deg)` to 3D unit-sphere `(x, y, z)`."""
    th = math.radians(theta_deg)
    ph = math.radians(phi_deg)
    r_xy = math.cos(ph)
    # x = anterior (+nose), y = left (+T7), z = superior (+Cz)
    x = r_xy * math.cos(th)
    y = -r_xy * math.sin(th)
    z = math.sin(ph)
    return (x, y, z)


# Standard 64-channel 10-10 / Neuroscan Quick-Cap spherical angles `(theta_deg, phi_deg)`
_STANDARD_1010_ANGLES: dict[str, tuple[float, float]] = {
    "FP1": (-18.0, 2.0),
    "FPZ": (0.0, 2.0),
    "FP2": (18.0, 2.0),
    "AF3": (-23.0, 22.0),
    "AF4": (23.0, 22.0),
    "F7": (-54.0, 2.0),
    "F5": (-49.0, 21.0),
    "F3": (-39.0, 39.0),
    "F1": (-22.0, 52.0),
    "FZ": (0.0, 58.0),
    "F2": (22.0, 52.0),
    "F4": (39.0, 39.0),
    "F6": (49.0, 21.0),
    "F8": (54.0, 2.0),
    "FT7": (-72.0, 2.0),
    "FC5": (-69.0, 24.0),
    "FC3": (-62.0, 46.0),
    "FC1": (-45.0, 67.0),
    "FCZ": (0.0, 74.0),
    "FC2": (45.0, 67.0),
    "FC4": (62.0, 46.0),
    "FC6": (69.0, 24.0),
    "FT8": (72.0, 2.0),
    "T7": (-90.0, 2.0),
    "T3": (-90.0, 2.0),
    "C5": (-90.0, 24.0),
    "C3": (-90.0, 46.0),
    "C1": (-90.0, 68.0),
    "CZ": (0.0, 90.0),
    "C2": (90.0, 68.0),
    "C4": (90.0, 46.0),
    "C6": (90.0, 24.0),
    "T8": (90.0, 2.0),
    "T4": (90.0, 2.0),
    "TP7": (-108.0, 2.0),
    "CP5": (-111.0, 24.0),
    "CP3": (-118.0, 46.0),
    "CP1": (-135.0, 67.0),
    "CPZ": (180.0, 74.0),
    "CP2": (135.0, 67.0),
    "CP4": (118.0, 46.0),
    "CP6": (111.0, 24.0),
    "TP8": (108.0, 2.0),
    "P7": (-126.0, 2.0),
    "T5": (-126.0, 2.0),
    "P5": (-131.0, 21.0),
    "P3": (-141.0, 39.0),
    "P1": (-158.0, 52.0),
    "PZ": (180.0, 58.0),
    "P2": (158.0, 52.0),
    "P4": (141.0, 39.0),
    "P6": (131.0, 21.0),
    "P8": (126.0, 2.0),
    "T6": (126.0, 2.0),
    "PO7": (-144.0, 2.0),
    "PO5": (-148.0, 18.0),
    "PO3": (-157.0, 28.0),
    "POZ": (180.0, 34.0),
    "PO4": (157.0, 28.0),
    "PO6": (148.0, 18.0),
    "PO8": (144.0, 2.0),
    "CB1": (-155.0, -14.0),
    "O1": (-162.0, 2.0),
    "OZ": (180.0, 2.0),
    "O2": (162.0, 2.0),
    "CB2": (155.0, -14.0),
}

STANDARD_1020_COORDS_3D: dict[str, tuple[float, float, float]] = {
    k: _sph_deg_to_xyz(th, ph) for k, (th, ph) in _STANDARD_1010_ANGLES.items()
}

# Peripheral frontopolar / temporal-rim electrodes heavily coupled to frontalis/temporalis EMG
PERIPHERAL_MUSCLE_RIM_CHANNELS: frozenset[str] = frozenset(
    {"FP1", "FPZ", "FP2", "F7", "F8", "FT7", "FT8", "T7", "T8", "T3", "T4", "TP7", "TP8"}
)


def resolve_channel_coords_3d(
    channel_names: Sequence[str],
    coords_override: Mapping[str, tuple[float, float, float]] | Float64Array | None = None,
) -> Float64Array:
    """Resolve `(C, 3)` 3D scalp electrode coordinates for Surface Laplacian construction."""
    c_len = len(channel_names)
    if isinstance(coords_override, np.ndarray):
        arr = np.asarray(coords_override, dtype=np.float64)
        if arr.shape != (c_len, 3):
            raise ValueError(f"Expected `(C, 3)` coords array, got {arr.shape}")
        return arr

    out = np.zeros((c_len, 3), dtype=np.float64)
    for idx, raw_name in enumerate(channel_names):
        key = raw_name.strip().upper()
        if coords_override is not None and key in coords_override:
            out[idx] = coords_override[key]
        elif key in STANDARD_1020_COORDS_3D:
            out[idx] = STANDARD_1020_COORDS_3D[key]
        else:
            # Deterministic ring fallback if synthetic test names (e.g. "CH01") are passed
            ang = 2.0 * math.pi * idx / max(1, c_len)
            out[idx] = (math.cos(ang), math.sin(ang), 0.25)
    return out


def build_spatial_projection_matrix(
    channel_names: Sequence[str],
    mode: SpatialFilterMode,
    *,
    coords_override: Mapping[str, tuple[float, float, float]] | Float64Array | None = None,
    k_neighbors: int = 4,
) -> Float64Array:
    """Build linear spatial projection matrix `P` (`(C, C)`) so `x_spat = x_nc @ P.T`."""
    n_ch = len(channel_names)
    if n_ch < 2:
        raise ValueError("Need at least 2 scalp EEG channels for spatial filtering.")

    if mode == SpatialFilterMode.CAR:
        return np.eye(n_ch, dtype=np.float64) - np.full((n_ch, n_ch), 1.0 / n_ch, dtype=np.float64)

    coords = resolve_channel_coords_3d(channel_names, coords_override)
    diff = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=-1))
    np.fill_diagonal(dist, np.inf)

    k_eff = min(k_neighbors, n_ch - 1)
    lap = np.eye(n_ch, dtype=np.float64)
    for i in range(n_ch):
        nbr_idx = np.argsort(dist[i])[:k_eff]
        inv_d = 1.0 / np.maximum(dist[i, nbr_idx], 1e-4)
        weights = inv_d / np.sum(inv_d)
        lap[i, nbr_idx] = -weights
    return lap


@dataclass(frozen=True, slots=True)
class TrainSplitArtifactRegressor:
    """Zero-leakage linear EMG/EOG artifact regressor fitted strictly on `[0 : train_end]`."""

    weights_rc: Float64Array  # (N_ref, N_eeg)

    @classmethod
    def fit(
        cls,
        train_eeg_nc: npt.NDArray[np.floating],
        train_ref_nr: npt.NDArray[np.floating],
        *,
        ridge_lambda: float = 1e-2,
    ) -> TrainSplitArtifactRegressor:
        eeg = np.asarray(train_eeg_nc, dtype=np.float64)
        ref = np.asarray(train_ref_nr, dtype=np.float64)
        if eeg.shape[0] != ref.shape[0] or eeg.ndim != 2 or ref.ndim != 2:
            raise ValueError(f"Mismatched train EEG {eeg.shape} and Ref {ref.shape} shapes.")
        eeg_c = eeg - np.mean(eeg, axis=0, keepdims=True)
        ref_c = ref - np.mean(ref, axis=0, keepdims=True)
        n_samp = max(1, eeg.shape[0])
        rtr = (ref_c.T @ ref_c) / n_samp + ridge_lambda * np.eye(ref.shape[1], dtype=np.float64)
        rtx = (ref_c.T @ eeg_c) / n_samp
        w_rc: Float64Array = np.linalg.solve(rtr, rtx)
        return cls(weights_rc=w_rc)

    def apply(
        self, eeg_nc: npt.NDArray[np.floating], ref_nr: npt.NDArray[np.floating]
    ) -> Float64Array:
        eeg = np.asarray(eeg_nc, dtype=np.float64)
        ref = np.asarray(ref_nr, dtype=np.float64)
        cleaned: Float64Array = eeg - (ref @ self.weights_rc)
        return cleaned


@dataclass(frozen=True, slots=True)
class CausalScalpEEGDSPConfig:
    """Configuration for `CausalScalpEEGFeatureExtractor`."""

    srate_hz: float = 1000.0
    target_fps_hz: float = 50.0
    spatial_mode: SpatialFilterMode = SpatialFilterMode.SURFACE_LAPLACIAN
    band_regime: ScalpBandRegime = ScalpBandRegime.MOTOR_LOW_FREQ_0_30HZ
    line_freq_hz: float = 60.0  # 60 Hz North America (KaraOne) or 50 Hz Europe (SWISSUbase)
    notch_q: float = 30.0
    lmp_band_hz: tuple[float, float] = (0.5, 8.0)
    mu_band_hz: tuple[float, float] = (8.0, 13.0)
    beta_band_hz: tuple[float, float] = (13.0, 30.0)
    emg_gamma_band_hz: tuple[float, float] = (32.0, 145.0)
    envelope_tau_ms: float = 40.0
    log_eps: float = 1e-5
    laplacian_neighbors: int = 4


class CausalScalpEEGFeatureExtractor:
    """Stateful sample-exact causal Scalp EEG feature extractor (`1000/2048 Hz -> 50 Hz`)."""

    def __init__(
        self,
        channel_names: Sequence[str],
        cfg: CausalScalpEEGDSPConfig | None = None,
        *,
        scaler: TrainSplitFeatureScaler | None = None,
        artifact_regressor: TrainSplitArtifactRegressor | None = None,
        coords_override: Mapping[str, tuple[float, float, float]] | Float64Array | None = None,
    ) -> None:
        self.cfg = cfg if cfg is not None else CausalScalpEEGDSPConfig()
        self.channel_names = tuple(channel_names)
        self._n_ch = len(self.channel_names)
        if self._n_ch < 2:
            raise ValueError("Need >= 2 channels for Scalp EEG feature extraction.")

        self._proj_mat = build_spatial_projection_matrix(
            self.channel_names,
            self.cfg.spatial_mode,
            coords_override=coords_override,
            k_neighbors=self.cfg.laplacian_neighbors,
        )
        self._scaler = scaler
        self._art_reg = artifact_regressor

        fs = self.cfg.srate_hz
        nyq = 0.5 * fs

        # 1. Cascaded causal power-line notch SOS (e.g. 60, 120, 180 Hz)
        notch_list: list[Float64Array] = []
        harm = self.cfg.line_freq_hz
        while harm < (nyq - 5.0):
            bn, an = signal.iirnotch(harm, self.cfg.notch_q, fs=fs)
            notch_list.append(signal.tf2sos(bn, an))
            harm += self.cfg.line_freq_hz
        self._sos_notch: Float64Array = np.vstack(notch_list)

        # 2. Causal Butterworth bandpass banks per regime
        self._sos_lmp: Float64Array | None = None
        if self.cfg.band_regime in (
            ScalpBandRegime.FULL_BAND_WITH_EMG,
            ScalpBandRegime.MOTOR_LOW_FREQ_0_30HZ,
        ):
            self._sos_lmp = signal.butter(
                3, self.cfg.lmp_band_hz, btype="bandpass", fs=fs, output="sos"
            )

        self._sos_mu: Float64Array = signal.butter(
            4, self.cfg.mu_band_hz, btype="bandpass", fs=fs, output="sos"
        )
        self._sos_beta: Float64Array = signal.butter(
            4, self.cfg.beta_band_hz, btype="bandpass", fs=fs, output="sos"
        )

        self._sos_emg: Float64Array | None = None
        if self.cfg.band_regime == ScalpBandRegime.FULL_BAND_WITH_EMG:
            hi_cut = min(self.cfg.emg_gamma_band_hz[1], nyq * 0.90)
            lo_cut = min(self.cfg.emg_gamma_band_hz[0], hi_cut - 5.0)
            self._sos_emg = signal.butter(
                4, (lo_cut, hi_cut), btype="bandpass", fs=fs, output="sos"
            )

        tau_samp = max(1.0, (self.cfg.envelope_tau_ms / 1000.0) * fs)
        alpha = float(1.0 - np.exp(-1.0 / tau_samp))
        self._env_b = np.array([alpha], dtype=np.float64)
        self._env_a = np.array([1.0, -(1.0 - alpha)], dtype=np.float64)

        self._zi_notch = np.zeros((self._sos_notch.shape[0], 2, self._n_ch), dtype=np.float64)
        self._zi_lmp = (
            np.zeros((self._sos_lmp.shape[0], 2, self._n_ch), dtype=np.float64)
            if self._sos_lmp is not None
            else None
        )
        self._zi_mu = np.zeros((self._sos_mu.shape[0], 2, self._n_ch), dtype=np.float64)
        self._zi_beta = np.zeros((self._sos_beta.shape[0], 2, self._n_ch), dtype=np.float64)
        self._zi_emg = (
            np.zeros((self._sos_emg.shape[0], 2, self._n_ch), dtype=np.float64)
            if self._sos_emg is not None
            else None
        )

        self._zi_env_mu = np.zeros((1, self._n_ch), dtype=np.float64)
        self._zi_env_beta = np.zeros((1, self._n_ch), dtype=np.float64)
        self._zi_env_emg = (
            np.zeros((1, self._n_ch), dtype=np.float64) if self._sos_emg is not None else None
        )

        self._samples_seen: int = 0
        self._frames_emitted: int = 0

    @property
    def num_subbands(self) -> int:
        if self.cfg.band_regime == ScalpBandRegime.FULL_BAND_WITH_EMG:
            return 4
        if self.cfg.band_regime == ScalpBandRegime.MOTOR_LOW_FREQ_0_30HZ:
            return 3
        return 2

    @property
    def feature_dim(self) -> int:
        return self.num_subbands * self._n_ch

    def set_scaler(self, scaler: TrainSplitFeatureScaler | None) -> None:
        self._scaler = scaler

    def set_artifact_regressor(self, regressor: TrainSplitArtifactRegressor | None) -> None:
        self._art_reg = regressor

    def reset(self) -> None:
        """Clear all causal SOS & EMA delay lines to zero."""
        self._zi_notch.fill(0.0)
        if self._zi_lmp is not None:
            self._zi_lmp.fill(0.0)
        self._zi_mu.fill(0.0)
        self._zi_beta.fill(0.0)
        if self._zi_emg is not None:
            self._zi_emg.fill(0.0)
        self._zi_env_mu.fill(0.0)
        self._zi_env_beta.fill(0.0)
        if self._zi_env_emg is not None:
            self._zi_env_emg.fill(0.0)
        self._samples_seen = 0
        self._frames_emitted = 0

    def push_samples(
        self,
        raw_eeg_nc: npt.NDArray[np.floating],
        raw_ref_nr: npt.NDArray[np.floating] | None = None,
    ) -> Float32Array:
        """Process arbitrary-length `(N_samp, C)` scalp EEG chunk -> `(K, F)` 50 Hz features."""
        x = np.asarray(raw_eeg_nc, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self._n_ch:
            raise ValueError(f"Expected `(N, {self._n_ch})` scalp EEG chunk, got {x.shape}")
        n_samp = int(x.shape[0])
        if n_samp == 0:
            return np.zeros((0, self.feature_dim), dtype=np.float32)
        if not np.all(np.isfinite(x)):
            x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

        if self._art_reg is not None and raw_ref_nr is not None:
            x = self._art_reg.apply(x, raw_ref_nr)

        # Instantaneous spatial filter (`CAR` or `Surface Laplacian`)
        spat = x @ self._proj_mat.T
        notched, self._zi_notch = signal.sosfilt(self._sos_notch, spat, axis=0, zi=self._zi_notch)

        bands_at_samp: list[Float64Array] = []
        if self._sos_lmp is not None and self._zi_lmp is not None:
            lmp, self._zi_lmp = signal.sosfilt(self._sos_lmp, notched, axis=0, zi=self._zi_lmp)
            bands_at_samp.append(lmp)

        mu_sig, self._zi_mu = signal.sosfilt(self._sos_mu, notched, axis=0, zi=self._zi_mu)
        mu_pow, self._zi_env_mu = signal.lfilter(
            self._env_b, self._env_a, np.square(mu_sig), axis=0, zi=self._zi_env_mu
        )
        bands_at_samp.append(np.log(np.maximum(mu_pow, 0.0) + self.cfg.log_eps))

        beta_sig, self._zi_beta = signal.sosfilt(self._sos_beta, notched, axis=0, zi=self._zi_beta)
        beta_pow, self._zi_env_beta = signal.lfilter(
            self._env_b, self._env_a, np.square(beta_sig), axis=0, zi=self._zi_env_beta
        )
        bands_at_samp.append(np.log(np.maximum(beta_pow, 0.0) + self.cfg.log_eps))

        if self._sos_emg is not None and self._zi_emg is not None and self._zi_env_emg is not None:
            emg_sig, self._zi_emg = signal.sosfilt(self._sos_emg, notched, axis=0, zi=self._zi_emg)
            emg_pow, self._zi_env_emg = signal.lfilter(
                self._env_b, self._env_a, np.square(emg_sig), axis=0, zi=self._zi_env_emg
            )
            bands_at_samp.append(np.log(np.maximum(emg_pow, 0.0) + self.cfg.log_eps))

        # Exact sample-aligned 50 Hz decimation matching `CausalIEEGFeatureExtractor`
        prev_seen = self._samples_seen
        new_seen = prev_seen + n_samp
        ratio = self.cfg.srate_hz / self.cfg.target_fps_hz

        local_indices: list[int] = []
        while True:
            target_cum_sample = int(round((self._frames_emitted + 1) * ratio)) - 1
            if target_cum_sample < new_seen:
                local_indices.append(max(0, target_cum_sample - prev_seen))
                self._frames_emitted += 1
            else:
                break
        self._samples_seen = new_seen

        if not local_indices:
            return np.zeros((0, self.feature_dim), dtype=np.float32)

        idx_arr = np.asarray(local_indices, dtype=np.int64)
        decimated = np.concatenate([b[idx_arr] for b in bands_at_samp], axis=1).astype(np.float32)
        if self._scaler is not None:
            return self._scaler.transform(decimated)
        return decimated
