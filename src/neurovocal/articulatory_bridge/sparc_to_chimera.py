"""Berkeley SPARC 15D Acoustic-Articulatory Inverter & Jaw-Decoupled CHIMERA 8D Calibrator.

Offline ground-truth target extraction from synchronized participant speech audio:
  1. `SPARCFeatureInverter`: runs `WavLM-Large` Layer 9 (`50 Hz x 1024`) + 10 Hz lowpass +
     official Berkeley SPARC MNGU0 linear probe (`wavlm_large-9_cut-10_mngu_linear.pkl`)
     yielding 12D EMA (`TDX, TDY, TBX, TBY, TTX, TTY, LIX, LIY, ULX, ULY, LLX, LLY`),
     plus 50 Hz autocorrelation `F0`, `periodicity`, RMS `loudness`, and `nasal_ratio`.
  2. `SPARC15DToChimera8DCalibrator`: fits speaker Z-score & pitch statistics strictly on the
     chronological training split (zero val/test leakage) and maps jaw-decoupled EMA + source
     features into CHIMERA's calibrated `[0, 1]^8` physical vocal-tract register space.
"""

from __future__ import annotations

import os
import pickle
import warnings
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import numpy.typing as npt
import torch
from scipy import signal

Float32Array = npt.NDArray[np.float32]
Float64Array = npt.NDArray[np.float64]

SPARC_EMA_12D_NAMES: tuple[str, ...] = (
    "TDX",
    "TDY",
    "TBX",
    "TBY",
    "TTX",
    "TTY",
    "LIX",
    "LIY",
    "ULX",
    "ULY",
    "LLX",
    "LLY",
)


@dataclass(frozen=True, slots=True)
class SPARC15DFeatures:
    """50 Hz (20 ms) acoustic-articulatory kinematics & glottal source features."""

    ema_12d: Float32Array  # (T, 12) in SPARC_EMA_12D_NAMES order
    pitch_hz: Float32Array  # (T,) fundamental frequency in Hz
    periodicity: Float32Array  # (T,) harmonicity in [0, 1]
    loudness: Float32Array  # (T,) RMS amplitude envelope
    nasal_ratio: Float32Array  # (T,) 200-400 Hz nasal murmur ratio in [0, 1]
    vad_mask: Float32Array  # (T,) active speech target in {0.0, 1.0}


def extract_source_and_nasal_50hz(
    audio: npt.NDArray[np.floating],
    sr: int,
    num_frames: int,
    *,
    fmin_hz: float = 70.0,
    fmax_hz: float = 380.0,
) -> tuple[Float32Array, Float32Array, Float32Array, Float32Array, Float32Array]:
    """Extract 50 Hz `(pitch_hz, periodicity, loudness, nasal_ratio, vad_mask)` from mono audio."""
    wav = np.asarray(audio, dtype=np.float64).reshape(-1)
    if wav.size == 0 or num_frames <= 0:
        z = np.zeros(max(0, num_frames), dtype=np.float32)
        return z, z, z, z, z

    # Center-zero-mean & normalize peak
    wav = wav - np.mean(wav)
    peak = float(np.max(np.abs(wav)))
    if peak > 1e-8:
        wav = wav / peak

    hop = sr / 50.0
    win_len = max(int(round(0.040 * sr)), 64)
    min_lag = max(1, int(round(sr / fmax_hz)))
    max_lag = min(win_len - 2, int(round(sr / fmin_hz)))
    hann = np.hanning(win_len)
    freqs_rfft = np.fft.rfftfreq(win_len, d=1.0 / sr)
    nasal_band = (freqs_rfft >= 180.0) & (freqs_rfft <= 420.0)
    oral_band = (freqs_rfft >= 650.0) & (freqs_rfft <= 2800.0)

    pitch = np.zeros(num_frames, dtype=np.float32)
    periodicity = np.zeros(num_frames, dtype=np.float32)
    loudness = np.zeros(num_frames, dtype=np.float32)
    nasal_ratio = np.zeros(num_frames, dtype=np.float32)

    for idx in range(num_frames):
        center = int(round((idx + 0.5) * hop))
        start = center - win_len // 2
        end = start + win_len
        if start < 0 or end > wav.size:
            s_clamped = max(0, start)
            e_clamped = min(wav.size, end)
            frame = np.zeros(win_len, dtype=np.float64)
            chunk = wav[s_clamped:e_clamped]
            frame[: chunk.size] = chunk
        else:
            frame = wav[start:end]

        rms = float(np.sqrt(np.mean(np.square(frame)) + 1e-12))
        loudness[idx] = rms

        w_frame = frame * hann
        spec_pow = np.square(np.abs(np.fft.rfft(w_frame)))
        e_nasal = float(np.sum(spec_pow[nasal_band]))
        e_oral = float(np.sum(spec_pow[oral_band]))
        nasal_ratio[idx] = float(e_nasal / (e_nasal + e_oral + 1e-9))

        # Normalized autocorrelation via Wiener-Khinchin theorem
        n_fft = 1 << (2 * win_len - 1).bit_length()
        acf_full = np.fft.irfft(np.square(np.abs(np.fft.rfft(w_frame, n=n_fft))), n=n_fft)
        r0 = float(acf_full[0])
        if r0 > 1e-8 and max_lag > min_lag:
            lag_slice = acf_full[min_lag : max_lag + 1] / r0
            best_rel = int(np.argmax(lag_slice))
            best_corr = float(np.clip(lag_slice[best_rel], 0.0, 1.0))
            best_lag = min_lag + best_rel
            periodicity[idx] = best_corr
            pitch[idx] = float(sr / best_lag) if best_corr >= 0.25 else 0.0

    # Adaptive noise-floor VAD threshold (25th percentile silence floor -> robust speech mask)
    p25 = float(np.percentile(loudness, 25))
    p95 = float(np.percentile(loudness, 95))
    thresh = p25 + 0.16 * max(1e-4, p95 - p25)
    raw_vad = (loudness >= thresh).astype(np.float32)
    # Morphological 3-frame median cleanup so 20 ms micro-dips inside plosives stay active
    vad_clean = signal.medfilt(raw_vad, kernel_size=5).astype(np.float32)
    return pitch, periodicity, loudness, nasal_ratio, vad_clean


class SPARCFeatureInverter:
    """Official Berkeley SPARC WavLM-9 -> 12D MNGU0 EMA + 3D Source Inverter (`50 Hz`)."""

    def __init__(self, linear_pkl_path: Path, device: torch.device | str | None = None) -> None:
        import torchaudio

        if device is None:
            if torch.cuda.is_available():
                dev_str = "cuda"
            elif torch.backends.mps.is_available():
                dev_str = "mps"
            else:
                dev_str = "cpu"
            self.device = torch.device(dev_str)
        else:
            self.device = torch.device(device)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with linear_pkl_path.open("rb") as f:
                reg = pickle.load(f)

        self._weight = np.asarray(reg.coef_, dtype=np.float32)  # (12, 1024)
        self._bias = np.asarray(reg.intercept_, dtype=np.float32)  # (12,)

        bundle = torchaudio.pipelines.WAVLM_LARGE
        self._wavlm = bundle.get_model().eval().to(self.device)
        self._sr_target = int(bundle.sample_rate)  # 16000 Hz

    def invert_audio(
        self,
        audio: npt.NDArray[np.floating],
        sr: int,
        *,
        expected_frames_50hz: int | None = None,
        chunk_sec: float = 10.0,
    ) -> SPARC15DFeatures:
        """Invert mono speech waveform into aligned 50 Hz `SPARC15DFeatures`."""
        import torchaudio.functional as AF

        wav_np = np.asarray(audio, dtype=np.float32).reshape(-1)
        wav_t = torch.from_numpy(wav_np)
        if sr != self._sr_target:
            wav_t = AF.resample(wav_t, orig_freq=sr, new_freq=self._sr_target)

        # SPARC normalization: global Z-score on 16 kHz waveform
        wav_norm = (wav_t - wav_t.mean()) / (wav_t.std() + 1e-8)

        # Extract WavLM Layer 9 (`features[8]`) in MPS-safe (<65536 conv frames) windows
        chunk_samp = int(round(chunk_sec * self._sr_target))
        overlap_samp = int(round(0.64 * self._sr_target))
        total_samp = int(wav_norm.numel())

        hidden_parts: list[np.ndarray] = []
        pos = 0
        with torch.no_grad():
            while pos < total_samp:
                win_start = max(0, pos - overlap_samp)
                win_end = min(total_samp, pos + chunk_samp + overlap_samp)
                seg = wav_norm[win_start:win_end].unsqueeze(0).to(self.device)
                feats, _ = self._wavlm.extract_features(seg, num_layers=9)
                h9 = feats[8].squeeze(0).detach().cpu().numpy()  # (~50 Hz, 1024)

                # Trim overlap in 50 Hz frame coordinates (320 samples per 20 ms frame)
                trim_left = (pos - win_start) // 320
                rem_samp = min(total_samp, pos + chunk_samp) - pos
                keep_frames = min(h9.shape[0] - trim_left, (rem_samp + 319) // 320)
                hidden_parts.append(h9[trim_left : trim_left + keep_frames])
                pos += chunk_samp

        states_50hz = np.concatenate(hidden_parts, axis=0)  # (L, 1024)

        # Exact SPARC 5th-order 10 Hz lowpass on offline audio states before MNGU0 linear projection
        if states_50hz.shape[0] > 18:
            b_lp, a_lp = signal.butter(5, 10.0, fs=50.0, btype="low")
            states_50hz = signal.filtfilt(b_lp, a_lp, states_50hz, axis=0).astype(np.float32)

        ema_12d: Float32Array = (states_50hz @ self._weight.T + self._bias).astype(np.float32)

        target_len = (
            expected_frames_50hz if expected_frames_50hz is not None else int(ema_12d.shape[0])
        )
        if ema_12d.shape[0] != target_len:
            x_old = np.linspace(0.0, 1.0, ema_12d.shape[0], dtype=np.float64)
            x_new = np.linspace(0.0, 1.0, target_len, dtype=np.float64)
            ema_resampled = np.column_stack(
                [np.interp(x_new, x_old, ema_12d[:, k]) for k in range(12)]
            ).astype(np.float32)
            ema_12d = ema_resampled

        pitch, period, loud, nasal, vad = extract_source_and_nasal_50hz(wav_np, sr, target_len)
        return SPARC15DFeatures(
            ema_12d=ema_12d,
            pitch_hz=pitch,
            periodicity=period,
            loudness=loud,
            nasal_ratio=nasal,
            vad_mask=vad,
        )


@dataclass(frozen=True, slots=True)
class SPARC15DToChimera8DCalibrator:
    """Zero-leakage jaw-decoupled anatomical calibrator (`SPARC 15D -> CHIMERA [0, 1]^8`)."""

    ema_mean: Float32Array  # (12,)
    ema_std: Float32Array  # (12,)
    log_f0_min: float
    log_f0_max: float
    loud_p10: float
    loud_p95: float
    jaw_coupling_tb: float = 0.35
    jaw_coupling_tt: float = 0.50

    @classmethod
    def fit_on_train(
        cls,
        sparc: SPARC15DFeatures,
        train_end_frame: int,
    ) -> SPARC15DToChimera8DCalibrator:
        """Estimate speaker anatomical means/stds strictly on `[:train_end_frame]`."""
        ema_tr = sparc.ema_12d[:train_end_frame]
        vad_tr = sparc.vad_mask[:train_end_frame] > 0.5
        active_ema = ema_tr[vad_tr] if int(np.sum(vad_tr)) >= 25 else ema_tr

        mu = np.mean(active_ema, axis=0).astype(np.float32)
        sd = np.std(active_ema, axis=0).astype(np.float32)
        sd = np.where(sd < 1e-5, 1.0, sd).astype(np.float32)

        p_tr = sparc.pitch_hz[:train_end_frame]
        per_tr = sparc.periodicity[:train_end_frame]
        voiced_f0 = p_tr[(per_tr >= 0.35) & vad_tr & (p_tr > 55.0)]
        if voiced_f0.size >= 10:
            lf0 = np.log(voiced_f0)
            lf0_min = float(np.percentile(lf0, 5)) - 0.12
            lf0_max = float(np.percentile(lf0, 95)) + 0.12
        else:
            lf0_min = float(np.log(90.0))
            lf0_max = float(np.log(240.0))

        loud_tr = sparc.loudness[:train_end_frame]
        l_p10 = float(np.percentile(loud_tr, 10))
        l_p95 = max(l_p10 + 1e-4, float(np.percentile(loud_tr, 95)))

        return cls(
            ema_mean=mu,
            ema_std=sd,
            log_f0_min=lf0_min,
            log_f0_max=max(lf0_min + 0.25, lf0_max),
            loud_p10=l_p10,
            loud_p95=l_p95,
        )

    def transform(self, sparc: SPARC15DFeatures) -> tuple[Float32Array, Float32Array]:
        """Map `SPARC15DFeatures` into `(chimera_8d [T, 8], vad_target [T])`."""
        z = (sparc.ema_12d - self.ema_mean) / self.ema_std
        # 0..11: TDX, TDY, TBX, TBY, TTX, TTY, LIX, LIY, ULX, ULY, LLX, LLY
        tdx, _, tbx, tby, _, tty, _, liy, _, uly, _, lly = (z[:, i] for i in range(12))

        # Smooth 120 ms speech-presence weight: suppresses WavLM room-hiss hallucinations in silence
        # while preserving 100% of spoken coarticulatory onset/offset transitions
        k_win = np.hanning(11)
        k_win = k_win / np.sum(k_win)
        g_speech = np.clip(
            np.convolve(sparc.vad_mask.astype(np.float64), k_win, mode="same") * 1.25,
            0.0,
            1.0,
        )

        # 0: tongue_x (anterior-posterior F2 control; neutral rest = 0.48)
        raw_tbx = np.clip(0.48 + 0.16 * (0.60 * tbx + 0.40 * tdx), 0.08, 0.92)
        u_tbx = g_speech * raw_tbx + (1.0 - g_speech) * 0.48
        # 1: tongue_y (jaw-decoupled vertical F1 control; neutral rest = 0.43)
        raw_tby = np.clip(0.43 + 0.17 * (tby - self.jaw_coupling_tb * liy), 0.06, 0.92)
        u_tby = g_speech * raw_tby + (1.0 - g_speech) * 0.43
        # 2: tongue_tip (jaw-decoupled coronal elevation; neutral rest = 0.34)
        raw_tty = np.clip(0.36 + 0.18 * (tty - self.jaw_coupling_tt * liy), 0.08, 0.92)
        u_tty = g_speech * raw_tty + (1.0 - g_speech) * 0.34
        # 3: jaw_open (lower incisor depression = -LIY; closed rest = 0.16)
        raw_jaw = np.clip(0.38 + 0.16 * (-liy), 0.05, 0.88)
        u_jaw = g_speech * raw_jaw + (1.0 - g_speech) * 0.16
        # 4: lip_aperture (inter-lip vertical distance ULY - LLY; closed rest = 0.18)
        raw_lip = np.clip(0.43 + 0.17 * (uly - lly), 0.08, 0.88)
        u_lip = g_speech * raw_lip + (1.0 - g_speech) * 0.18
        # 5: velum (sealed ~0.05 during oral/rest; opens up to 0.62 during high nasal murmur)
        raw_vel = np.clip(0.05 + 0.65 * np.maximum(0.0, sparc.nasal_ratio - 0.58), 0.04, 0.68)
        u_vel = g_speech * raw_vel + (1.0 - g_speech) * 0.05

        # 6: lung_pressure (speech envelope gated cleanly by VAD mask)
        loud_span = self.loud_p95 - self.loud_p10
        loud_norm = np.clip((sparc.loudness - self.loud_p10) / loud_span, 0.0, 1.0)
        u_lung = sparc.vad_mask * (0.35 + 0.52 * loud_norm)

        # 7: vocal_fold_tension (<0.18 = active unvoiced frication; >=0.24 = voiced log-F0;
        #    neutral rest = 0.48 while lung_pressure=0 keeps silence completely quiet)
        safe_f0 = np.maximum(sparc.pitch_hz, 50.0)
        f0_norm = np.clip(
            (np.log(safe_f0) - self.log_f0_min) / (self.log_f0_max - self.log_f0_min),
            0.0,
            1.0,
        )
        is_active = sparc.vad_mask > 0.5
        is_voiced = is_active & (sparc.periodicity >= 0.30) & (sparc.pitch_hz > 55.0)
        active_fold = np.where(is_voiced, 0.28 + 0.64 * f0_norm, 0.08)
        u_fold = g_speech * active_fold + (1.0 - g_speech) * 0.48

        tract_8d = np.column_stack(
            [u_tbx, u_tby, u_tty, u_jaw, u_lip, u_vel, u_lung, u_fold]
        ).astype(np.float32)
        return tract_8d, sparc.vad_mask.astype(np.float32)
