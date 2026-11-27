"""Self-Supervised `SPARC 15D -> CHIMERA Exact 8D` Nonlinear Inverse Calibrator.

Solves consonant-closure & fricative-threshold compression in heuristic linear mappings by:
  1. Synthesizing phonetically balanced utterances directly through CHIMERA (`dump-tract`)
     yielding ground-truth `(48 kHz Audio, Exact 50 Hz 8D Effective Articulatory Targets)`.
  2. Inverting those waveforms via `SPARCFeatureInverter` (`WavLM-Large` Layer 9 + MNGU0 EMA
     + pitch/periodicity/loudness/nasal -> speaker-invariant 16D normalized features).
  3. Training a residual 1D-Conv network (`SPARCToChimera8DNet`) with closure-weighted loss
     so bilabials (`/p, b, m/`), coronals (`/t, d, s, z, n/`), velars (`/k, g/`), and
     voiceless glottal abductions hit CHIMERA's exact physical contact & turbulence regimes.
"""

from __future__ import annotations

import tempfile
import wave
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from torch import nn

from neurovocal.articulatory_bridge.sparc_to_chimera import (
    SPARC15DFeatures,
    SPARCFeatureInverter,
)
from neurovocal.synthesizers.backend1_chimera_ws import dump_tract_via_chimera_cli

Float32Array = npt.NDArray[np.float32]

_CONSONANTS_IPA: tuple[str, ...] = (
    "p",
    "b",
    "m",
    "f",
    "v",
    "θ",
    "ð",
    "t",
    "d",
    "n",
    "s",
    "z",
    "l",
    "ʃ",
    "ʒ",
    "tʃ",
    "dʒ",
    "ɹ",
    "j",
    "w",
    "k",
    "ɡ",
    "h",
    "x",
)
_VOWELS_IPA: tuple[str, ...] = (
    "i",
    "ɪ",
    "eɪ",
    "ɛ",
    "æ",
    "ɑ",
    "ɔ",
    "oʊ",
    "ʊ",
    "u",
    "ʌ",
    "ɝ",
    "aɪ",
    "aʊ",
)


def build_calibration_utterances(
    num_utterances: int = 120, seed: int = 42
) -> list[tuple[str, str]]:
    """Generate phonetically balanced `(ipa_utterance, body)` pairs covering all constrictions."""
    rng = np.random.default_rng(seed)
    pairs: list[tuple[str, str]] = []
    for idx in range(num_utterances):
        body = "female" if (idx % 2 == 1) else "male"
        words: list[str] = []
        for _ in range(5):
            c1 = _CONSONANTS_IPA[int(rng.integers(0, len(_CONSONANTS_IPA)))]
            v1 = _VOWELS_IPA[int(rng.integers(0, len(_VOWELS_IPA)))]
            c2 = _CONSONANTS_IPA[int(rng.integers(0, len(_CONSONANTS_IPA)))]
            v2 = _VOWELS_IPA[int(rng.integers(0, len(_VOWELS_IPA)))]
            c3 = _CONSONANTS_IPA[int(rng.integers(0, len(_CONSONANTS_IPA)))]
            words.append(f"ˈ{c1}{v1}{c2}{v2}{c3}")
        pairs.append((" ".join(words), body))
    return pairs


@dataclass(frozen=True, slots=True)
class SpeakerSPARCStats:
    """Zero-leakage speaker normalization stats fitted strictly on chronological train frames."""

    ema_mean: Float32Array  # (12,)
    ema_std: Float32Array  # (12,)
    log_f0_min: float
    log_f0_max: float
    loud_p10: float
    loud_p95: float

    @classmethod
    def fit(cls, sparc: SPARC15DFeatures, train_end_frame: int | None = None) -> SpeakerSPARCStats:
        end = int(sparc.ema_12d.shape[0]) if train_end_frame is None else train_end_frame
        ema_tr = sparc.ema_12d[:end]
        vad_tr = sparc.vad_mask[:end] > 0.5
        active = ema_tr[vad_tr] if int(np.sum(vad_tr)) >= 20 else ema_tr

        mu = np.mean(active, axis=0).astype(np.float32)
        sd = np.std(active, axis=0).astype(np.float32)
        sd = np.where(sd < 1e-5, 1.0, sd).astype(np.float32)

        p_tr = sparc.pitch_hz[:end]
        per_tr = sparc.periodicity[:end]
        voiced_f0 = p_tr[(per_tr >= 0.30) & vad_tr & (p_tr > 55.0)]
        if voiced_f0.size >= 10:
            lf0 = np.log(voiced_f0)
            lf0_min = float(np.percentile(lf0, 5)) - 0.10
            lf0_max = max(lf0_min + 0.30, float(np.percentile(lf0, 95)) + 0.10)
        else:
            lf0_min = float(np.log(90.0))
            lf0_max = float(np.log(220.0))

        loud_tr = sparc.loudness[:end]
        lp10 = float(np.percentile(loud_tr, 10))
        lp95 = max(lp10 + 1e-4, float(np.percentile(loud_tr, 95)))
        return cls(
            ema_mean=mu,
            ema_std=sd,
            log_f0_min=lf0_min,
            log_f0_max=lf0_max,
            loud_p10=lp10,
            loud_p95=lp95,
        )

    def normalize_16d(self, sparc: SPARC15DFeatures) -> Float32Array:
        """Pack speaker-invariant `(T, 16)` feature matrix for `SPARCToChimera8DNet`."""
        z_ema = np.clip((sparc.ema_12d - self.ema_mean) / self.ema_std, -4.5, 4.5)
        f0_norm = np.clip(
            (np.log(np.maximum(sparc.pitch_hz, 50.0)) - self.log_f0_min)
            / (self.log_f0_max - self.log_f0_min),
            0.0,
            1.0,
        )
        per = np.clip(sparc.periodicity, 0.0, 1.0)
        loud = np.clip((sparc.loudness - self.loud_p10) / (self.loud_p95 - self.loud_p10), 0.0, 1.2)
        nasal = np.clip(sparc.nasal_ratio, 0.0, 1.0)
        packed: Float32Array = np.column_stack([z_ema, f0_norm, per, loud, nasal]).astype(
            np.float32
        )
        return packed


class SPARCToChimera8DNet(nn.Module):
    """Short-context 1D-Conv + Residual MLP mapping normalized SPARC 16D -> CHIMERA `[0, 1]^8`."""

    def __init__(self, in_dim: int = 16, hidden_dim: int = 128) -> None:
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.conv1 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.out_head = nn.Linear(hidden_dim, 8)

    def forward(self, x_bt16: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.in_proj(x_bt16))
        c1 = F.gelu(self.norm1(self.conv1(h.transpose(1, 2)).transpose(1, 2)))
        h = h + c1
        c2 = F.gelu(self.norm2(self.conv2(h.transpose(1, 2)).transpose(1, 2)))
        h = h + c2
        out: torch.Tensor = torch.sigmoid(self.out_head(h))
        return out


class SelfSupervisedSPARCCalibrator:
    """Trained `SPARC 15D -> Exact CHIMERA 8D` inverse mapping preserving consonant closures."""

    def __init__(self, net: SPARCToChimera8DNet, device: torch.device) -> None:
        self._net = net.eval().to(device)
        self._device = device

    @classmethod
    def load_or_train(
        cls,
        *,
        cache_dir: Path,
        chimera_bin: Path,
        chimera_repo_dir: Path,
        inverter: SPARCFeatureInverter,
        num_utterances: int = 100,
        steps: int = 900,
    ) -> SelfSupervisedSPARCCalibrator:
        cache_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = cache_dir / "sparc_to_chimera_8d_calibrator.pt"
        pairs_npz = cache_dir / "sparc_chimera_synth_pairs.npz"
        dev = inverter.device

        if ckpt_path.exists():
            net = SPARCToChimera8DNet()
            state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            net.load_state_dict(state)
            return cls(net, dev)

        if pairs_npz.exists():
            data = np.load(pairs_npz)
            x_all = np.asarray(data["x_16d"], dtype=np.float32)
            y_all = np.asarray(data["y_8d"], dtype=np.float32)
            vad_all = np.asarray(data["vad"], dtype=np.float32)
        else:
            utterances = build_calibration_utterances(num_utterances=num_utterances)
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)

                def _synth_one(
                    item: tuple[int, tuple[str, str]],
                ) -> tuple[Float32Array, Float32Array, Float32Array, int]:
                    idx, (ipa_u, body) = item
                    fr_8d, v_m, w_p = dump_tract_via_chimera_cli(
                        {"ipa_utterance": ipa_u},
                        td_p / f"cal_{idx:03d}",
                        chimera_bin=chimera_bin,
                        chimera_repo_dir=chimera_repo_dir,
                        body=body,
                    )
                    with wave.open(str(w_p), "rb") as wf:
                        sr = wf.getframerate()
                        pcm = (
                            np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(
                                np.float32
                            )
                            / 32768.0
                        )
                    return fr_8d, v_m, pcm, sr

                with ThreadPoolExecutor(max_workers=8) as pool:
                    synth_results = list(pool.map(_synth_one, enumerate(utterances)))

            male_sparc: list[SPARC15DFeatures] = []
            male_y: list[Float32Array] = []
            female_sparc: list[SPARC15DFeatures] = []
            female_y: list[Float32Array] = []

            for (_, (_, body)), (fr_8d, _, pcm, sr) in zip(
                enumerate(utterances), synth_results, strict=True
            ):
                sp = inverter.invert_audio(pcm, sr, expected_frames_50hz=int(fr_8d.shape[0]))
                if body == "female":
                    female_sparc.append(sp)
                    female_y.append(fr_8d)
                else:
                    male_sparc.append(sp)
                    male_y.append(fr_8d)

            def _concat_and_norm(
                sp_list: list[SPARC15DFeatures], y_list: list[Float32Array]
            ) -> tuple[Float32Array, Float32Array, Float32Array]:
                merged = SPARC15DFeatures(
                    ema_12d=np.concatenate([s.ema_12d for s in sp_list], axis=0),
                    pitch_hz=np.concatenate([s.pitch_hz for s in sp_list], axis=0),
                    periodicity=np.concatenate([s.periodicity for s in sp_list], axis=0),
                    loudness=np.concatenate([s.loudness for s in sp_list], axis=0),
                    nasal_ratio=np.concatenate([s.nasal_ratio for s in sp_list], axis=0),
                    vad_mask=np.concatenate([s.vad_mask for s in sp_list], axis=0),
                )
                stats = SpeakerSPARCStats.fit(merged)
                return stats.normalize_16d(merged), np.concatenate(y_list, axis=0), merged.vad_mask

            xm, ym, vm = _concat_and_norm(male_sparc, male_y)
            xf, yf, vf = _concat_and_norm(female_sparc, female_y)
            x_all = np.concatenate([xm, xf], axis=0)
            y_all = np.concatenate([ym, yf], axis=0)
            vad_all = np.concatenate([vm, vf], axis=0)
            np.savez_compressed(pairs_npz, x_16d=x_all, y_8d=y_all, vad=vad_all)

        torch.manual_seed(2026)
        net = SPARCToChimera8DNet().to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=2.5e-3, weight_decay=1e-4)
        rng = np.random.default_rng(2026)

        xt = torch.from_numpy(x_all).to(dev)
        yt = torch.from_numpy(y_all).to(dev)
        win = 128
        max_s = int(xt.shape[0]) - win - 1
        offsets = torch.arange(win, device=dev).unsqueeze(0)

        net.train()
        for _ in range(steps):
            starts = torch.from_numpy(rng.integers(0, max_s, size=48)).to(dev).unsqueeze(1)
            idx = starts + offsets
            bx = xt[idx]
            by = yt[idx]

            pred = net(bx)
            # Boost weight on extreme consonant closures & voiceless glottal openings!
            closure_boost = (
                1.0
                + 2.5 * (by[:, :, 4:5] < 0.12).float()
                + 2.5 * (by[:, :, 2:3] > 0.62).float()
                + 2.0 * (by[:, :, 1:2] > 0.72).float()
                + 2.0 * (by[:, :, 7:8] < 0.30).float()
            )
            l1 = torch.mean(torch.abs(pred - by) * closure_boost)
            vel = F.mse_loss(pred[:, 1:, :] - pred[:, :-1, :], by[:, 1:, :] - by[:, :-1, :])
            loss = l1 + 1.5 * vel
            opt.zero_grad(set_to_none=True)
            loss.backward()  # type: ignore[no-untyped-call]
            opt.step()

        net.eval()
        cpu_state = {k: v.detach().cpu() for k, v in net.state_dict().items()}
        torch.save(cpu_state, ckpt_path)
        return cls(net, dev)

    def map_speaker_sparc(
        self,
        sparc: SPARC15DFeatures,
        stats: SpeakerSPARCStats,
    ) -> tuple[Float32Array, Float32Array]:
        """Map real speaker's `SPARC15DFeatures` -> calibrated `(chimera_8d [T,8], vad [T])`."""
        x16 = stats.normalize_16d(sparc)
        with torch.no_grad():
            xt = torch.from_numpy(x16).unsqueeze(0).to(self._device)
            pred = self._net(xt).squeeze(0).detach().cpu().numpy()

        # Relax smoothly to neutral closed-mouth rest during silence while keeping speech crisp
        k_win = np.hanning(9)
        k_win = k_win / np.sum(k_win)
        g_sp = np.clip(
            np.convolve(sparc.vad_mask.astype(np.float64), k_win, mode="same") * 1.35,
            0.0,
            1.0,
        )[:, np.newaxis]
        neutral = np.array([[0.48, 0.43, 0.34, 0.14, 0.16, 0.05, 0.0, 0.50]], dtype=np.float64)
        blended = g_sp * pred.astype(np.float64) + (1.0 - g_sp) * neutral
        # Ensure lung gate during silence is strictly 0.0
        blended[:, 6] = sparc.vad_mask * np.clip(blended[:, 6] * 1.15, 0.0, 0.96)
        return blended.astype(np.float32), sparc.vad_mask.astype(np.float32)
