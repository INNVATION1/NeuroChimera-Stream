"""Loader, chronological splitter, and PER metrics for Brain-to-Text '25 HDF5 sessions.

Matches the official Card et al. (NEJM 2024) HDF5 schema (`input_features` [T, 512],
`seq_class_ids` with `0=BLANK`, `1..39=AA..ZH`, `40=' | '` word-boundary silence).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import numpy.typing as npt

from neurovocal.articulatory_bridge.phoneme_map import ARPABET_TO_ID, arpabet_to_ipa

# Exact 41-class logit ordering of Brain-to-Text '25 HDF5 targets (`0 = BLANK`, `40 = SIL`)
B2T_LOGIT_TO_PHONEME: tuple[str, ...] = (
    "BLANK",
    "AA",
    "AE",
    "AH",
    "AO",
    "AW",
    "AY",
    "B",
    "CH",
    "D",
    "DH",
    "EH",
    "ER",
    "EY",
    "F",
    "G",
    "HH",
    "IH",
    "IY",
    "JH",
    "K",
    "L",
    "M",
    "N",
    "NG",
    "OW",
    "OY",
    "P",
    "R",
    "S",
    "SH",
    "T",
    "TH",
    "UH",
    "UW",
    "V",
    "W",
    "Y",
    "Z",
    "ZH",
    "SIL",
)

B2T_BLANK_ID: int = 0
B2T_SIL_ID: int = 40
B2T_NUM_CLASSES: int = len(B2T_LOGIT_TO_PHONEME)
assert B2T_NUM_CLASSES == 41


def b2t_id_to_ipa_and_arpabet(logit_id: int) -> tuple[str, int]:
    """Map a non-blank B2T class ID (`1..40`) to `(ipa_symbol, neurovocal_arpabet_id)`."""
    if logit_id <= 0 or logit_id >= B2T_NUM_CLASSES:
        raise ValueError(f"Expected non-blank B2T class ID in [1, 40], got {logit_id}.")
    arpa = B2T_LOGIT_TO_PHONEME[logit_id]
    if arpa == "SIL":
        return "SIL", ARPABET_TO_ID["SIL"]
    return arpabet_to_ipa(arpa), ARPABET_TO_ID[arpa]


def _decode_char_array(arr: npt.NDArray[np.generic] | bytes | str | None) -> str:
    if arr is None:
        return ""
    if isinstance(arr, str):
        return arr.strip()
    if isinstance(arr, bytes):
        return arr.decode("utf-8", errors="ignore").strip()
    flat = np.asarray(arr).reshape(-1)
    chars: list[str] = []
    for v in flat:
        code = int(v)
        if code == 0:
            break
        chars.append(chr(code))
    return "".join(chars).strip()


@dataclass(frozen=True, slots=True)
class B2TTrial:
    """Single sentence trial from a 256-electrode intracortical session."""

    session_name: str
    day_idx: int
    block_num: int
    trial_num: int
    input_features: npt.NDArray[np.float32]  # (T, 512) @ 20 ms
    target_ids: npt.NDArray[np.int64]  # (L,) values in 1..40
    sentence_text: str


class BrainToTextSessionStore:
    """In-memory store of chronologically ordered Brain-to-Text '25 sessions."""

    def __init__(
        self,
        session_names: Sequence[str],
        train_trials: list[B2TTrial],
        val_trials: list[B2TTrial],
        test_trials: list[B2TTrial],
    ) -> None:
        self.session_names: tuple[str, ...] = tuple(session_names)
        self.train_trials = train_trials
        self.val_trials = val_trials
        self.test_trials = test_trials

    @property
    def num_days(self) -> int:
        return len(self.session_names)

    @classmethod
    def load_from_dir(
        cls,
        b2t_root: Path,
        session_names: Sequence[str] | None = None,
        val_holdout_ratio_for_test: float = 0.5,
    ) -> BrainToTextSessionStore:
        """Load HDF5 sessions from `b2t_root/<session>/data_{train,val}.hdf5`.

        Official `data_train.hdf5` and `data_val.hdf5` are already block-chronologically
        partitioned by the clinical benchmark. We further split `data_val.hdf5` chronologically
        into validation (first half of blocks/trials) and held-out test (second half) so
        model checkpoint selection never touches the final evaluation sentences.
        """
        if session_names is None:
            discovered = sorted(
                p.name
                for p in b2t_root.iterdir()
                if p.is_dir() and (p / "data_train.hdf5").exists()
            )
            session_names = discovered

        if not session_names:
            raise FileNotFoundError(f"No Brain-to-Text HDF5 sessions found in {b2t_root}")

        train_all: list[B2TTrial] = []
        val_all: list[B2TTrial] = []
        test_all: list[B2TTrial] = []

        for day_idx, sess in enumerate(session_names):
            sess_dir = b2t_root / sess
            train_h5 = sess_dir / "data_train.hdf5"
            val_h5 = sess_dir / "data_val.hdf5"

            if train_h5.exists():
                train_all.extend(_read_hdf5_trials(train_h5, sess, day_idx))

            if val_h5.exists():
                day_eval = _read_hdf5_trials(val_h5, sess, day_idx)
                day_eval.sort(key=lambda tr: (tr.block_num, tr.trial_num))
                split_pt = max(1, int(len(day_eval) * (1.0 - val_holdout_ratio_for_test)))
                val_all.extend(day_eval[:split_pt])
                test_all.extend(day_eval[split_pt:])

        return cls(
            session_names=session_names,
            train_trials=train_all,
            val_trials=val_all,
            test_trials=test_all,
        )


def _read_hdf5_trials(h5_path: Path, session_name: str, day_idx: int) -> list[B2TTrial]:
    trials: list[B2TTrial] = []
    with h5py.File(h5_path, "r") as hf:
        for key in sorted(hf.keys()):
            grp = hf[key]
            feats_raw = np.asarray(grp["input_features"][:], dtype=np.float32)
            n_steps = int(grp.attrs.get("n_time_steps", feats_raw.shape[0]))
            feats = feats_raw[:n_steps]
            if not np.all(np.isfinite(feats)):
                feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)

            if "seq_class_ids" not in grp:
                continue
            seq_raw = np.asarray(grp["seq_class_ids"][:], dtype=np.int64)
            seq_len = int(grp.attrs.get("seq_len", seq_raw.shape[0]))
            targets = seq_raw[:seq_len]
            targets = targets[targets > 0]  # strip trailing zero padding
            if targets.size == 0:
                continue

            text = ""
            if "transcription" in grp:
                text = _decode_char_array(grp["transcription"][:])
            elif "sentence_label" in grp.attrs:
                text = _decode_char_array(grp.attrs["sentence_label"])

            block_num = int(grp.attrs.get("block_num", 0))
            trial_num = int(grp.attrs.get("trial_num", 0))
            trials.append(
                B2TTrial(
                    session_name=session_name,
                    day_idx=day_idx,
                    block_num=block_num,
                    trial_num=trial_num,
                    input_features=feats,
                    target_ids=targets,
                    sentence_text=text,
                )
            )
    trials.sort(key=lambda tr: (tr.block_num, tr.trial_num))
    return trials


def edit_distance(ref: Sequence[int], hyp: Sequence[int]) -> int:
    """Standard Levenshtein edit distance between two integer phoneme ID sequences."""
    n, m = len(ref), len(hyp)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        curr[0] = i
        r_i = ref[i - 1]
        for j in range(1, m + 1):
            cost = 0 if r_i == hyp[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev, curr = curr, prev
    return prev[m]


def phoneme_error_rate(
    references: Sequence[Sequence[int]],
    hypotheses: Sequence[Sequence[int]],
) -> float:
    """Compute corpus-level Phoneme Error Rate (`total_edits / total_ref_phonemes`)."""
    if len(references) != len(hypotheses):
        raise ValueError("Mismatched reference and hypothesis counts.")
    total_edits = 0
    total_ref = 0
    for ref, hyp in zip(references, hypotheses, strict=True):
        total_edits += edit_distance(ref, hyp)
        total_ref += len(ref)
    if total_ref == 0:
        return 0.0
    return float(total_edits) / float(total_ref)
