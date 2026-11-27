"""Loader & zero-leakage chronological splitter for `SingleWordProductionDutch-iBIDS` NWB files.

Reads NWB HDF5 directly via `h5py` (`acquisition/iEEG/data` @ 1024 Hz, `acquisition/Audio/data`
@ 48000 Hz, `acquisition/Stimulus/data`, plus `channels.tsv` & `events.tsv` BIDS sidecars)
and enforces a strict `70% / 15% / 15%` chronological split with a `2.0 s` dead-zone buffer
at split boundaries so zero IIR filter tails or neural receptive-field contexts leak across splits.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import numpy.typing as npt

Float32Array = npt.NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class WordEventInterval:
    """Single word production trial annotation from BIDS `*_events.tsv`."""

    word: str
    onset_s: float
    duration_s: float


@dataclass(frozen=True, slots=True)
class ChronologicalSplitIndices:
    """50 Hz frame ranges `(start, end)` with explicit dead-zone gaps between splits."""

    train_range: tuple[int, int]
    val_range: tuple[int, int]
    test_range: tuple[int, int]
    dead_zone_frames: int


@dataclass(frozen=True, slots=True)
class DutchSpeechSubject:
    """Synchronized sEEG (`1024 Hz`), Audio (`48 kHz`), and BIDS annotations for one subject."""

    subject_id: str
    sex: str  # "F" or "M"
    ieeg_raw: Float32Array  # (N_ieeg, C_raw) @ 1024 Hz
    ieeg_sr: int
    channel_names: tuple[str, ...]
    audio_raw: Float32Array  # (N_audio,) @ 48000 Hz
    audio_sr: int
    word_events: tuple[WordEventInterval, ...]

    @property
    def chimera_body(self) -> str:
        return "female" if self.sex.upper().startswith("F") else "male"


def compute_chronological_split_50hz(
    total_frames: int,
    *,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    dead_zone_sec: float = 2.0,
    fps_hz: float = 50.0,
) -> ChronologicalSplitIndices:
    """Partition `total_frames` chronologically into `train / dead / val / dead / test`."""
    dead = int(round(dead_zone_sec * fps_hz))
    if total_frames < (3 * dead + 60):
        raise ValueError(f"Recording too short ({total_frames} frames) for dead-zone split.")

    tr_end = int(round(total_frames * train_frac))
    val_start = tr_end + dead
    val_end = val_start + int(round(total_frames * val_frac))
    test_start = val_end + dead
    if test_start >= total_frames - 10:
        raise ValueError("Insufficient test frames remaining after dead-zone buffers.")

    return ChronologicalSplitIndices(
        train_range=(0, tr_end),
        val_range=(val_start, val_end),
        test_range=(test_start, total_frames),
        dead_zone_frames=dead,
    )


def _read_participant_sex(dutch_root: Path, subject_id: str) -> str:
    participants_tsv = dutch_root / "participants.tsv"
    if not participants_tsv.exists():
        return "M"
    with participants_tsv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            if row.get("participant_id", "").strip() == subject_id:
                return row.get("sex", "M").strip()
    return "M"


def _read_channel_names(channels_tsv: Path, fallback_count: int) -> tuple[str, ...]:
    if not channels_tsv.exists():
        return tuple(f"CH{i + 1}" for i in range(fallback_count))
    names: list[str] = []
    with channels_tsv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            nm = row.get("name", "").strip()
            ch_type = row.get("type", "SEEG").strip().upper()
            if nm and ch_type in ("SEEG", "ECOG", "IEEG"):
                names.append(nm)
    if len(names) != fallback_count:
        # Fallback: take first `fallback_count` rows verbatim
        with channels_tsv.open("r", encoding="utf-8") as f:
            reader2 = csv.DictReader(f, delimiter="\t")
            all_nms = [r.get("name", "").strip() for r in reader2 if r.get("name")]
        return tuple(all_nms[:fallback_count])
    return tuple(names)


def _read_word_events(events_tsv: Path) -> tuple[WordEventInterval, ...]:
    if not events_tsv.exists():
        return ()
    events: list[WordEventInterval] = []
    with events_tsv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            t_type = row.get("trial_type", "").strip().lower()
            val = row.get("value", "").strip()
            if t_type == "word" and val and val != "+":
                events.append(
                    WordEventInterval(
                        word=val,
                        onset_s=float(row.get("onset", "0.0")),
                        duration_s=float(row.get("duration", "2.0")),
                    )
                )
    return tuple(events)


def load_dutch_ibids_subject(
    dutch_root: Path,
    subject_id: str = "sub-01",
) -> DutchSpeechSubject:
    """Load `sub-XX` NWB + BIDS metadata from `data/raw/dutch_ibids`."""
    ieeg_dir = dutch_root / subject_id / "ieeg"
    nwb_path = ieeg_dir / f"{subject_id}_task-wordProduction_ieeg.nwb"
    if not nwb_path.exists():
        raise FileNotFoundError(
            f"Missing NWB file at {nwb_path}. Run `scripts/download_dutch_ibids_subset.py`."
        )

    with h5py.File(nwb_path, "r") as hf:
        ieeg_grp = hf["acquisition/iEEG"]
        audio_grp = hf["acquisition/Audio"]
        ieeg_raw = np.asarray(ieeg_grp["data"][:], dtype=np.float32)
        audio_raw = np.asarray(audio_grp["data"][:], dtype=np.float32).reshape(-1)

        if "starting_time" in ieeg_grp:
            ieeg_sr = int(round(float(ieeg_grp["starting_time"].attrs.get("rate", 1024.0))))
        else:
            ts_e = np.asarray(ieeg_grp["timestamps"][:2], dtype=np.float64)
            ieeg_sr = int(round(1.0 / float(ts_e[1] - ts_e[0])))

        if "starting_time" in audio_grp:
            audio_sr = int(round(float(audio_grp["starting_time"].attrs.get("rate", 48000.0))))
        else:
            ts_a = np.asarray(audio_grp["timestamps"][:100], dtype=np.float64)
            raw_sr = int(round(1.0 / float(np.median(np.diff(ts_a)))))
            audio_sr = 48000 if abs(raw_sr - 48000) <= 10 else raw_sr

    if not np.all(np.isfinite(ieeg_raw)):
        ieeg_raw = np.nan_to_num(ieeg_raw, nan=0.0, posinf=0.0, neginf=0.0)

    # Peak-normalize raw audio to [-1, 1]
    a_peak = float(np.max(np.abs(audio_raw))) if audio_raw.size else 0.0
    if a_peak > 1e-8:
        audio_raw = (audio_raw / a_peak).astype(np.float32)

    channels_tsv = ieeg_dir / f"{subject_id}_task-wordProduction_channels.tsv"
    events_tsv = ieeg_dir / f"{subject_id}_task-wordProduction_events.tsv"

    ch_names = _read_channel_names(channels_tsv, fallback_count=int(ieeg_raw.shape[1]))
    word_events = _read_word_events(events_tsv)
    sex = _read_participant_sex(dutch_root, subject_id)

    return DutchSpeechSubject(
        subject_id=subject_id,
        sex=sex,
        ieeg_raw=ieeg_raw,
        ieeg_sr=ieeg_sr,
        channel_names=ch_names,
        audio_raw=audio_raw,
        audio_sr=audio_sr,
        word_events=word_events,
    )
