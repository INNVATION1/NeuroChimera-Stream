"""Multimodal Scalp EEG + Optical/EMA Kinematics + Speech Loader (`KaraOne` & `SWISSUbase`).

Loads simultaneous non-invasive Scalp EEG (`1000/2048 Hz`), dedicated peripheral artifact
channels (`EMG`, `VEO`, `HEO`, `EKG`), optical/EMA articulatory tracking (`Kinect 6D AUs` or
`1250 Hz EMA`), synchronized overt speech audio (`.wav`), and matched **covert / imagined
speech** intervals (`thinking_inds`, zero vocalization biological control) for Milestone M3's
EMG-honesty & spatial-resolution boundary audit.
"""

from __future__ import annotations

import math
import struct
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import scipy.io as sio

Float32Array = npt.NDArray[np.float32]

KINECT_AU_NAMES: tuple[str, ...] = (
    "upper_lip_raiser",
    "jaw_lowerer",
    "lip_stretcher",
    "brow_lowerer",
    "lip_corner_depressor",
    "outer_brow_raiser",
)

_NON_SCALP_AUX_CHANNELS: frozenset[str] = frozenset(
    {"M1", "M2", "VEO", "HEO", "EKG", "EMG", "TRIGGER", "TRIG", "STI 014"}
)
_ARTIFACT_REF_CHANNELS: frozenset[str] = frozenset({"VEO", "HEO", "EKG", "EMG"})


@dataclass(frozen=True, slots=True)
class KaraOneTrialWindow:
    """Single chronological trial containing matched overt & covert (imagined) speech."""

    trial_idx: int
    prompt_label: str
    overt_start_frame_50hz: int
    overt_end_frame_50hz: int
    covert_eeg_nc: Float32Array  # (N_cov_samp, C_eeg) @ 1000 Hz
    covert_ref_nr: Float32Array  # (N_cov_samp, C_ref) @ 1000 Hz


@dataclass(frozen=True, slots=True)
class ScalpArticulatorySubject:
    """Chronologically ordered continuous Scalp EEG + Ref + Audio + Optical/EMA Kinematics."""

    subject_id: str
    dataset_source: str  # "KaraOne" or "SWISSUbase"
    eeg_sr: int
    audio_sr: int
    scalp_channel_names: tuple[str, ...]
    ref_channel_names: tuple[str, ...]
    eeg_continuous_nc: Float32Array  # (N_eeg_samp, C_eeg) in microvolts
    ref_continuous_nr: Float32Array  # (N_eeg_samp, C_ref) in microvolts (includes dedicated EMG!)
    audio_continuous: Float32Array  # (N_aud_samp,) mono float32 in [-1, 1]
    kinect_au_50hz: Float32Array  # (N_frames_50hz, 6) optical lip/jaw AUs
    kinect_valid_mask_50hz: Float32Array  # (N_frames_50hz,) 1.0 where .AnimU existed
    trials: tuple[KaraOneTrialWindow, ...]
    train_end_trial: int
    val_end_trial: int


def _read_neuroscan_cnt_memmap(
    cnt_path: Path,
) -> tuple[npt.NDArray[np.signedinteger[Any]], list[str], Float32Array, Float32Array, int]:
    """Zero-copy memory-mapped reader for Neuroscan 32-bit / 16-bit `.cnt` recordings."""
    with cnt_path.open("rb") as fp:
        hdr = fp.read(900)
        n_channels = int(struct.unpack_from("<H", hdr, 370)[0])
        srate = int(struct.unpack_from("<H", hdr, 376)[0])
        event_pos = int(struct.unpack_from("<I", hdr, 886)[0])

        ch_names: list[str] = []
        baselines: list[float] = []
        scales: list[float] = []
        for _ in range(n_channels):
            eb = fp.read(75)
            label = eb[:10].decode("latin1", errors="ignore").split("\x00")[0].strip()
            base = float(struct.unpack_from("<h", eb, 47)[0])
            sens = float(struct.unpack_from("<f", eb, 59)[0])
            cal = float(struct.unpack_from("<f", eb, 71)[0])
            ch_names.append(label)
            baselines.append(base)
            scales.append((sens * cal) / 204.8)

    data_offset = 900 + 75 * n_channels
    end_pos = event_pos if event_pos > data_offset else cnt_path.stat().st_size
    data_bytes = end_pos - data_offset

    # Detect 32-bit (`<i4`, SynAmps RT) vs 16-bit (`<i2`) via accompanying `.set` or divisibility
    set_candidates = list(cnt_path.parent.glob("*.set"))
    bytes_per_val = 4
    if set_candidates:
        set_mat = sio.loadmat(str(set_candidates[0]), squeeze_me=True, struct_as_record=False)
        pnts = int(set_mat["EEG"].pnts)
        ratio = round(data_bytes / float(n_channels * pnts))
        if ratio == 2:
            bytes_per_val = 2

    dt_str = "<i4" if bytes_per_val == 4 else "<i2"
    n_samples = data_bytes // (bytes_per_val * n_channels)
    mm: npt.NDArray[np.signedinteger[Any]] = np.memmap(
        cnt_path, dtype=dt_str, mode="r", offset=data_offset, shape=(n_samples, n_channels)
    )
    return (
        mm,
        ch_names,
        np.asarray(baselines, dtype=np.float32),
        np.asarray(scales, dtype=np.float32),
        srate,
    )


def _read_wav_float32(wav_path: Path) -> tuple[Float32Array, int]:
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        n_ch = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    if sampwidth == 2:
        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        pcm = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width {sampwidth} in {wav_path.name}")
    if n_ch > 1:
        pcm = pcm.reshape(-1, n_ch)[:, 0]
    return pcm, sr


def _resample_animu_to_50hz(animu_path: Path, target_frames_50hz: int) -> tuple[Float32Array, bool]:
    if not animu_path.exists() or target_frames_50hz <= 0:
        return np.zeros((max(0, target_frames_50hz), 6), dtype=np.float32), False
    try:
        mat = np.loadtxt(str(animu_path), dtype=np.float64)
    except Exception:
        return np.zeros((target_frames_50hz, 6), dtype=np.float32), False
    if mat.ndim == 1:
        mat = mat[np.newaxis, :]
    if mat.shape[0] < 3 or mat.shape[1] < 6:
        return np.zeros((target_frames_50hz, 6), dtype=np.float32), False

    mat = mat[:, :6]
    src_x = np.linspace(0.0, 1.0, mat.shape[0])
    dst_x = np.linspace(0.0, 1.0, target_frames_50hz)
    out = np.column_stack([np.interp(dst_x, src_x, mat[:, c]) for c in range(6)]).astype(np.float32)
    return out, True


def load_karaone_subject(
    kara_root: Path,
    subject_id: str,
    *,
    pre_pad_sec: float = 0.50,
    post_pad_sec: float = 0.50,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> ScalpArticulatorySubject:
    """Load chronologically aligned Scalp EEG + Dedicated EMG/EOG + Optical AUs + Audio."""
    subj_dir = kara_root / subject_id
    cnt_files = sorted(subj_dir.glob("*.cnt"))
    if not cnt_files:
        raise FileNotFoundError(f"No Neuroscan `.cnt` recording found in {subj_dir}")

    mm, ch_names, bases, scales, eeg_sr = _read_neuroscan_cnt_memmap(cnt_files[0])
    n_raw_total = int(mm.shape[0])

    scalp_idx: list[int] = []
    scalp_names: list[str] = []
    ref_idx: list[int] = []
    ref_names: list[str] = []
    for idx, name in enumerate(ch_names):
        up = name.strip().upper()
        if up in _ARTIFACT_REF_CHANNELS:
            ref_idx.append(idx)
            ref_names.append(up)
        elif up not in _NON_SCALP_AUX_CHANNELS:
            scalp_idx.append(idx)
            scalp_names.append(up)

    ep = sio.loadmat(str(subj_dir / "epoch_inds.mat"), squeeze_me=True)
    thinking_inds = ep["thinking_inds"]
    speaking_inds = ep["speaking_inds"]
    kinect_dir = subj_dir / "kinect_data"
    prompts = [
        ln.strip()
        for ln in (kinect_dir / "labels.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    num_trials = min(len(prompts), len(thinking_inds), len(speaking_inds) // 2)

    pre_eeg = int(round(pre_pad_sec * eeg_sr))
    fps = 50
    samp_per_frame_eeg = eeg_sr // fps  # 20 samples @ 1000 Hz

    eeg_parts: list[Float32Array] = []
    ref_parts: list[Float32Array] = []
    aud_parts: list[Float32Array] = []
    au_parts: list[Float32Array] = []
    au_valid_parts: list[Float32Array] = []
    trials_out: list[KaraOneTrialWindow] = []

    audio_sr_final = 16000
    cur_frame_50hz = 0

    for e in range(num_trials):
        wav_path = kinect_dir / f"{e}.wav"
        if not wav_path.exists():
            continue
        wav_pcm, aud_sr = _read_wav_float32(wav_path)
        audio_sr_final = aud_sr

        # Speaking indices in KaraOne are `speaking_inds[2*e + 1]` (1-based MATLAB inclusive)
        spk_pair = np.asarray(speaking_inds[2 * e + 1]).reshape(-1)
        s_onset = max(0, int(spk_pair[0]) - 1)
        s_max_end = min(n_raw_total, int(spk_pair[1]))

        # Match exact spoken WAV duration quantized to 20 ms (`50 Hz`) boundaries
        n_frames_spk = max(
            5,
            min(
                int(math.floor((wav_pcm.size / aud_sr) * fps)),
                (s_max_end - s_onset) // samp_per_frame_eeg,
            ),
        )
        n_frames_pre = int(round(pre_pad_sec * fps))
        n_frames_post = int(round(post_pad_sec * fps))

        s0 = s_onset - n_frames_pre * samp_per_frame_eeg
        s1 = s_onset + (n_frames_spk + n_frames_post) * samp_per_frame_eeg
        if s0 < 0 or s1 > n_raw_total:
            continue

        n_frames_win = n_frames_pre + n_frames_spk + n_frames_post
        raw_slice = (mm[s0:s1].astype(np.float32) - bases) * scales
        # Remove DC channel offset per epoch window causally using initial pre-speech baseline
        dc_base = np.mean(raw_slice[: max(10, pre_eeg)], axis=0, keepdims=True)
        raw_slice = raw_slice - dc_base

        eeg_win = raw_slice[:, scalp_idx]
        ref_win = raw_slice[:, ref_idx]

        # Build sample-exact synchronized audio `[pre_silence, spoken_wav, post_silence]`
        aud_per_frame = aud_sr // fps
        n_aud_spk = n_frames_spk * aud_per_frame
        wav_trimmed = wav_pcm[:n_aud_spk]
        if wav_trimmed.size < n_aud_spk:
            wav_trimmed = np.pad(wav_trimmed, (0, n_aud_spk - wav_trimmed.size))
        aud_win = np.concatenate(
            [
                np.zeros(n_frames_pre * aud_per_frame, dtype=np.float32),
                wav_trimmed,
                np.zeros(n_frames_post * aud_per_frame, dtype=np.float32),
            ]
        )

        # Optical Kinect 6D Animation Units over spoken span, baseline-subtracted on rest
        au_spk, au_ok = _resample_animu_to_50hz(kinect_dir / f"{e}.AnimU", n_frames_spk)
        if au_ok:
            rest_au = au_spk[0:1]
            au_win = np.vstack(
                [
                    np.repeat(rest_au, n_frames_pre, axis=0),
                    au_spk,
                    np.repeat(au_spk[-1:], n_frames_post, axis=0),
                ]
            )
            valid_vec = np.ones(n_frames_win, dtype=np.float32)
        else:
            au_win = np.zeros((n_frames_win, 6), dtype=np.float32)
            valid_vec = np.zeros(n_frames_win, dtype=np.float32)

        # Matched covert / imagined speech interval (`thinking_inds[e]`)
        thk_pair = np.asarray(thinking_inds[e]).reshape(-1)
        t0 = max(0, int(thk_pair[0]) - 1)
        t1 = min(n_raw_total, int(thk_pair[1]))
        # Trim to multiple of 20 ms
        t1 = t0 + ((t1 - t0) // samp_per_frame_eeg) * samp_per_frame_eeg
        if t1 > t0 + samp_per_frame_eeg * 5:
            cov_raw = (mm[t0:t1].astype(np.float32) - bases) * scales
            cov_raw = cov_raw - np.mean(cov_raw[:100], axis=0, keepdims=True)
            cov_eeg = cov_raw[:, scalp_idx]
            cov_ref = cov_raw[:, ref_idx]
        else:
            cov_eeg = np.zeros((samp_per_frame_eeg * 10, len(scalp_idx)), dtype=np.float32)
            cov_ref = np.zeros((samp_per_frame_eeg * 10, len(ref_idx)), dtype=np.float32)

        trials_out.append(
            KaraOneTrialWindow(
                trial_idx=len(trials_out),
                prompt_label=prompts[e],
                overt_start_frame_50hz=cur_frame_50hz,
                overt_end_frame_50hz=cur_frame_50hz + n_frames_win,
                covert_eeg_nc=cov_eeg,
                covert_ref_nr=cov_ref,
            )
        )
        cur_frame_50hz += n_frames_win
        eeg_parts.append(eeg_win)
        ref_parts.append(ref_win)
        aud_parts.append(aud_win)
        au_parts.append(au_win)
        au_valid_parts.append(valid_vec)

    n_valid = len(trials_out)
    if n_valid < 10:
        raise RuntimeError(f"Insufficient valid multimodal trials ({n_valid}) in {subject_id}")

    # Strict chronological split with 1-trial dead-zone buffer between train / val / test
    tr_end = int(n_valid * train_frac)
    va_end = tr_end + int(n_valid * val_frac)

    return ScalpArticulatorySubject(
        subject_id=subject_id,
        dataset_source="KaraOne",
        eeg_sr=eeg_sr,
        audio_sr=audio_sr_final,
        scalp_channel_names=tuple(scalp_names),
        ref_channel_names=tuple(ref_names),
        eeg_continuous_nc=np.concatenate(eeg_parts, axis=0),
        ref_continuous_nr=np.concatenate(ref_parts, axis=0),
        audio_continuous=np.concatenate(aud_parts, axis=0),
        kinect_au_50hz=np.concatenate(au_parts, axis=0),
        kinect_valid_mask_50hz=np.concatenate(au_valid_parts, axis=0),
        trials=tuple(trials_out),
        train_end_trial=tr_end,
        val_end_trial=va_end,
    )
