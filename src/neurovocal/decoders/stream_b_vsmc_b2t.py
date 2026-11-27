"""Stream B High-SNR Intracortical (`T15` 256-ch Area 6v vSMC -> `50 Hz` Continuous 8D Tract).

Proves Stream B's pure continuous physical-vocal-tract capability when electrodes sit directly
in ventral precentral speech motor cortex (`Brain-to-Text '25`, 1,589 sentences):
  1. `viterbi_forced_align_b2t`: aligns ground-truth ARPAbet phonemes (`target_ids`) to exact
     `80 ms / 20 ms` neural speech timing on each trial so CHIMERA's `dump-tract` generates
     millisecond-synchronized `50 Hz x 8D` coarticulated trajectories (`zero test leakage`).
  2. `VSMCCausalArticulatoryNet`: strictly causal `20 ms` (`50 Hz`, zero downsampling, zero
     lookahead) network (`Day-Specific Softsign -> 140 ms Causal Conv -> 3-Layer Stateful GRU
     -> Continuous [0, 1]^8 + VAD`), outputting 8D physical airway registers directly with
     ZERO discrete phoneme vocabulary, ZERO CTC, and ZERO language model at runtime.
  3. `StatefulONNXVSMCArticulatoryDecoder`: CPU 1-thread `20 ms` step ONNX decoder (`< 1.5 ms`).
"""

from __future__ import annotations

import inspect
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import onnxruntime as ort
import torch
import torch.nn.functional as F
from torch import nn

from neurovocal.datasets.b2t25_dataset import (
    B2T_BLANK_ID,
    B2T_SIL_ID,
    b2t_id_to_ipa_and_arpabet,
)
from neurovocal.decoders.stream_b_articulatory import (
    DualBandwidthKalmanSmoother,
    MonotonicQuantileCalibrator,
    SchmittVADGate,
    VarianceRestorationCalibrator,
)
from neurovocal.neuro_dsp.causal_b2t_dsp import CausalSpikeSmoother, smooth_batch_causal
from neurovocal.synthesizers.base_router import TractFrameEvent

Float32Array = npt.NDArray[np.float32]


def viterbi_forced_align_b2t_phrases(
    log_probs_nc: Float32Array,
    target_ids: npt.NDArray[np.int64],
    *,
    patch_stride_sec: float = 0.080,
) -> list[tuple[float, list[dict[str, Any]]]]:
    """Monotonic CTC Viterbi forced alignment returning timed IPA phrases for `dump-tract`."""
    n_steps = int(log_probs_nc.shape[0])
    targets = [int(x) for x in target_ids if int(x) > 0]
    if n_steps == 0 or not targets:
        return []

    # Build standard CTC extended state sequence: [BLANK, t_0, BLANK, t_1, ..., BLANK]
    ext: list[int] = [B2T_BLANK_ID]
    for tid in targets:
        ext.append(tid)
        ext.append(B2T_BLANK_ID)
    n_ext = len(ext)

    neg_inf = -1e18
    dp = np.full((n_steps, n_ext), neg_inf, dtype=np.float64)
    bp = np.zeros((n_steps, n_ext), dtype=np.int32)

    dp[0, 0] = float(log_probs_nc[0, ext[0]])
    if n_ext > 1:
        dp[0, 1] = float(log_probs_nc[0, ext[1]])

    for t in range(1, n_steps):
        lp_t = log_probs_nc[t]
        for s in range(n_ext):
            best_prev = dp[t - 1, s]
            best_idx = s
            if s >= 1 and dp[t - 1, s - 1] > best_prev:
                best_prev = dp[t - 1, s - 1]
                best_idx = s - 1
            if (
                s >= 2
                and ext[s] != B2T_BLANK_ID
                and ext[s] != ext[s - 2]
                and dp[t - 1, s - 2] > best_prev
            ):
                best_prev = dp[t - 1, s - 2]
                best_idx = s - 2
            if best_prev > neg_inf * 0.5:
                dp[t, s] = best_prev + float(lp_t[ext[s]])
                bp[t, s] = best_idx

    # Backtrack from final blank or final token
    end_s = n_ext - 1
    if n_ext >= 2 and dp[n_steps - 1, n_ext - 2] > dp[n_steps - 1, n_ext - 1]:
        end_s = n_ext - 2

    state_path = [0] * n_steps
    cur_s = end_s
    for t in range(n_steps - 1, -1, -1):
        state_path[t] = cur_s
        cur_s = int(bp[t, cur_s])

    # Extract [start_step, end_step] span for each odd index `s = 2*k + 1` (target_ids[k])
    token_spans: list[tuple[int, float, float]] = []
    for k, tid in enumerate(targets):
        s_target = 2 * k + 1
        frames_k = [t for t, st in enumerate(state_path) if st == s_target]
        if frames_k:
            t0 = frames_k[0] * patch_stride_sec
            t1 = (frames_k[-1] + 1) * patch_stride_sec
        else:
            # Interpolate smoothly if sequence was heavily compressed
            frac0 = k / max(1, len(targets))
            frac1 = (k + 1) / max(1, len(targets))
            t0 = frac0 * n_steps * patch_stride_sec
            t1 = frac1 * n_steps * patch_stride_sec
        token_spans.append((tid, t0, max(t0 + 0.040, t1)))

    # Group non-SIL phoneme runs into contiguous timed phrases separated by SIL word/pause breaks
    phrases: list[tuple[float, list[dict[str, Any]]]] = []
    cur_words_segs: list[dict[str, Any]] = []
    phrase_t0: float | None = None
    last_end_t: float = 0.0

    for idx, (tid, t0, t1) in enumerate(token_spans):
        if tid == B2T_SIL_ID:
            if cur_words_segs:
                cur_words_segs[-1]["word_end"] = True
            # Split into a separate breath/phrase only if inter-word pause exceeds 180 ms
            next_t0 = token_spans[idx + 1][1] if (idx + 1 < len(token_spans)) else (t1 + 0.5)
            if cur_words_segs and (next_t0 - last_end_t) >= 0.18:
                assert phrase_t0 is not None
                phrases.append((phrase_t0, cur_words_segs))
                cur_words_segs = []
                phrase_t0 = None
            continue

        ipa, _ = b2t_id_to_ipa_and_arpabet(tid)
        if phrase_t0 is None:
            phrase_t0 = max(0.02, t0)
        # Allocate gap before next non-SIL phone to smooth natural coarticulatory duration
        next_start = t1
        if idx + 1 < len(token_spans) and token_spans[idx + 1][0] != B2T_SIL_ID:
            next_start = max(t1, token_spans[idx + 1][1])
        dur = min(0.22, max(0.045, next_start - t0))
        cur_words_segs.append(
            {
                "ipa": ipa,
                "dur": round(dur, 4),
                "stress": 1 if len(cur_words_segs) == 0 else 0,
                "word_end": False,
            }
        )
        last_end_t = t1

    if cur_words_segs and phrase_t0 is not None:
        cur_words_segs[-1]["word_end"] = True
        phrases.append((phrase_t0, cur_words_segs))
    return phrases


@dataclass(frozen=True, slots=True)
class VSMCCausalArticulatoryConfig:
    """Hyperparameters for `VSMCCausalArticulatoryNet` (`20 ms` / `50 Hz` frame rate)."""

    neural_dim: int = 512
    conv_dim: int = 256
    hidden_dim: int = 320
    gru_layers: int = 3
    num_days: int = 6
    conv_kernel: int = 7  # 7 * 20 ms = 140 ms causal motor preparation window
    smooth_kernel_len: int = 5
    smooth_sigma_bins: float = 2.0
    input_dropout: float = 0.20
    rnn_dropout: float = 0.30


class VSMCCausalArticulatoryNet(nn.Module):
    """Strictly causal `20 ms` (`50 Hz`) 256-electrode vSMC -> Continuous 8D Tract Decoder."""

    def __init__(self, cfg: VSMCCausalArticulatoryConfig) -> None:
        super().__init__()
        self.cfg = cfg

        eye = torch.eye(cfg.neural_dim, dtype=torch.float32).unsqueeze(0)
        self.day_weights = nn.Parameter(eye.repeat(cfg.num_days, 1, 1).clone())
        self.day_biases = nn.Parameter(torch.zeros(cfg.num_days, 1, cfg.neural_dim))
        self.day_act = nn.Softsign()
        self.day_drop = nn.Dropout(cfg.input_dropout)

        self.pad_len = cfg.conv_kernel - 1
        self.causal_conv = nn.Conv1d(cfg.neural_dim, cfg.conv_dim, kernel_size=cfg.conv_kernel)
        self.conv_norm = nn.LayerNorm(cfg.conv_dim)

        self.gru = nn.GRU(
            input_size=cfg.conv_dim,
            hidden_size=cfg.hidden_dim,
            num_layers=cfg.gru_layers,
            dropout=cfg.rnn_dropout if cfg.gru_layers > 1 else 0.0,
            batch_first=True,
            bidirectional=False,
        )
        for name, param in self.gru.named_parameters():
            if "weight_hh" in name:
                nn.init.orthogonal_(param)
            elif "weight_ih" in name:
                nn.init.xavier_uniform_(param)

        self.tract_head = nn.Linear(cfg.hidden_dim, 8)
        self.vad_head = nn.Linear(cfg.hidden_dim, 1)
        self.h0 = nn.Parameter(torch.zeros(cfg.gru_layers, 1, cfg.hidden_dim))
        nn.init.xavier_uniform_(self.h0)

    def initial_states(
        self, batch_size: int = 1, device: torch.device | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dev = device if device is not None else self.h0.device
        conv_buf = torch.zeros((batch_size, self.pad_len, self.cfg.neural_dim), device=dev)
        h = self.h0.expand(self.cfg.gru_layers, batch_size, self.cfg.hidden_dim).contiguous()
        return conv_buf, h.to(dev)

    def forward_batch(
        self,
        x_smoothed_btd: torch.Tensor,
        day_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Full-trial `50 Hz` causal forward `(B, T, 512) -> (tract [B,T,8], vad_logits [B,T])`."""
        w_day = self.day_weights[day_idx]
        b_day = self.day_biases[day_idx]
        proj = self.day_act(torch.bmm(x_smoothed_btd, w_day) + b_day)
        if self.training and self.cfg.input_dropout > 0.0:
            proj = self.day_drop(proj)

        # Left-pad zeros on `proj` (matches `conv_buf` initialized to zeros in ONNX!)
        padded = F.pad(proj.transpose(1, 2), (self.pad_len, 0))
        conv_out = F.gelu(self.conv_norm(self.causal_conv(padded).transpose(1, 2)))

        _, h0 = self.initial_states(x_smoothed_btd.shape[0], x_smoothed_btd.device)
        gru_out, _ = self.gru(conv_out, h0)
        tract_pred = torch.sigmoid(self.tract_head(gru_out))
        vad_logits = self.vad_head(gru_out).squeeze(-1)
        return tract_pred, vad_logits

    def forward_step(
        self,
        x_step_b1d: torch.Tensor,
        day_idx: torch.Tensor,
        conv_buf_in: torch.Tensor,
        h_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single `20 ms` frame step for stateful ONNX streaming."""
        w_day = self.day_weights[day_idx]
        b_day = self.day_biases[day_idx]
        proj = self.day_act(torch.bmm(x_step_b1d, w_day) + b_day)

        win = torch.cat([conv_buf_in, proj], dim=1)
        conv_buf_out = win[:, 1:, :].contiguous()
        conv_out = F.gelu(self.conv_norm(self.causal_conv(win.transpose(1, 2)).transpose(1, 2)))

        gru_out, h_out = self.gru(conv_out, h_in)
        tract_prob = torch.sigmoid(self.tract_head(gru_out))
        vad_prob = torch.sigmoid(self.vad_head(gru_out))
        return tract_prob, vad_prob, conv_buf_out, h_out


class _VSMCStepONNXWrapper(nn.Module):
    def __init__(self, net: VSMCCausalArticulatoryNet) -> None:
        super().__init__()
        self.net = net

    def forward(
        self,
        x_step: torch.Tensor,
        day_idx: torch.Tensor,
        conv_buf_in: torch.Tensor,
        h_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.net.forward_step(x_step, day_idx, conv_buf_in, h_in)


def export_vsmc_stream_b_onnx(model: VSMCCausalArticulatoryNet, onnx_path: Path) -> Path:
    """Export single `20 ms` step stateful ONNX graph (`stream_b_vsmc_step.onnx`)."""
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    cpu_net = VSMCCausalArticulatoryNet(model.cfg)
    cpu_net.load_state_dict(model.state_dict())
    cpu_net.eval()

    wrapper = _VSMCStepONNXWrapper(cpu_net).eval()
    cfg = cpu_net.cfg
    dummy_x = torch.zeros((1, 1, cfg.neural_dim), dtype=torch.float32)
    dummy_day = torch.zeros((1,), dtype=torch.int64)
    conv_buf, h0 = cpu_net.initial_states(batch_size=1, device=torch.device("cpu"))

    export_kwargs: dict[str, Any] = {
        "input_names": ["x_step", "day_idx", "conv_buf_in", "h_in"],
        "output_names": ["tract_prob", "vad_prob", "conv_buf_out", "h_out"],
        "opset_version": 17,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(wrapper, (dummy_x, dummy_day, conv_buf, h0), str(onnx_path), **export_kwargs)
    np.savez(
        onnx_path.with_suffix(".init.npz"),
        h0=h0.detach().cpu().numpy(),
        neural_dim=cfg.neural_dim,
        pad_len=cpu_net.pad_len,
        smooth_kernel_len=cfg.smooth_kernel_len,
        smooth_sigma_bins=cfg.smooth_sigma_bins,
    )
    return onnx_path


class StatefulONNXVSMCArticulatoryDecoder:
    """CPU 1-thread `20 ms` (`50 Hz`) ONNX Runtime streaming decoder for 256-ch vSMC Stream B."""

    def __init__(
        self,
        onnx_path: Path,
        *,
        day_idx: int = 0,
        enable_kalman: bool = False,
        enable_schmitt_vad: bool = True,
        variance_calibrator: VarianceRestorationCalibrator
        | MonotonicQuantileCalibrator
        | None = None,
    ) -> None:
        meta = np.load(onnx_path.with_suffix(".init.npz"))
        self._h0: Float32Array = np.asarray(meta["h0"], dtype=np.float32)
        self._neural_dim = int(meta["neural_dim"])
        self._pad_len = int(meta["pad_len"])
        k_len = int(meta["smooth_kernel_len"])
        sigma = float(meta["smooth_sigma_bins"])

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 1
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._session = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self._smoother = CausalSpikeSmoother(
            num_features=self._neural_dim, kernel_len=k_len, sigma_bins=sigma
        )
        self._x_buf = np.zeros((1, 1, self._neural_dim), dtype=np.float32)
        self._day_arr = np.array([day_idx], dtype=np.int64)
        self._conv_buf = np.zeros((1, self._pad_len, self._neural_dim), dtype=np.float32)
        self._h_state: Float32Array = self._h0.copy()

        self._kalman = (
            DualBandwidthKalmanSmoother(q_fast=14.0, q_slow=4.0, r_obs=0.015)
            if enable_kalman
            else None
        )
        self._vad_gate = (
            SchmittVADGate(open_thresh=0.48, close_thresh=0.28) if enable_schmitt_vad else None
        )
        self._var_cal = variance_calibrator

    def set_day_idx(self, day_idx: int) -> None:
        self._day_arr[0] = int(day_idx)

    def reset_state(self) -> None:
        self._smoother.reset()
        self._conv_buf.fill(0.0)
        np.copyto(self._h_state, self._h0)
        if self._kalman is not None:
            self._kalman.reset()
        if self._vad_gate is not None:
            self._vad_gate.reset()

    def push_raw_frame(
        self, raw_frame_512d: Float32Array, *, lsl_timestamp: float = 0.0
    ) -> TractFrameEvent:
        """Process one `20 ms` 512D neural spike frame -> immediate `TractFrameEvent`."""
        t0 = time.perf_counter_ns()
        sm = self._smoother.step(raw_frame_512d)
        self._x_buf[0, 0] = sm
        outputs = self._session.run(
            None,
            {
                "x_step": self._x_buf,
                "day_idx": self._day_arr,
                "conv_buf_in": self._conv_buf,
                "h_in": self._h_state,
            },
        )
        raw_tract: Float32Array = np.asarray(outputs[0][0, 0], dtype=np.float32)
        raw_vad = float(outputs[1][0, 0, 0])
        np.copyto(self._conv_buf, np.asarray(outputs[2], dtype=np.float32))
        np.copyto(self._h_state, np.asarray(outputs[3], dtype=np.float32))

        tract = self._kalman.step(raw_tract) if self._kalman is not None else raw_tract.copy()
        eff_vad = self._vad_gate.step(raw_vad) if self._vad_gate is not None else raw_vad
        if self._vad_gate is not None and eff_vad < 0.35:
            tract[6] = 0.0
        elif self._var_cal is not None:
            tract = self._var_cal.apply(tract)
        infer_us = int((time.perf_counter_ns() - t0) // 1000)
        vals = tuple(float(x) for x in tract)
        return TractFrameEvent(
            tract_params=(
                vals[0],
                vals[1],
                vals[2],
                vals[3],
                vals[4],
                vals[5],
                vals[6],
                vals[7],
            ),
            vad_prob=eff_vad,
            lsl_timestamp=lsl_timestamp,
            dsp_infer_us=infer_us,
        )

    def decode_trial_streaming(
        self, raw_trial_td: Float32Array
    ) -> tuple[Float32Array, Float32Array, list[int]]:
        """Stream `(T, 512)` 1 frame (20 ms) at a time returning `(tract [T,8], vad [T], us)`."""
        self.reset_state()
        tracts: list[tuple[float, ...]] = []
        vads: list[float] = []
        us_list: list[int] = []
        for t in range(raw_trial_td.shape[0]):
            ev = self.push_raw_frame(raw_trial_td[t])
            tracts.append(tuple(ev.tract_params))
            vads.append(ev.vad_prob)
            us_list.append(ev.dsp_infer_us)
        return (
            np.asarray(tracts, dtype=np.float32),
            np.asarray(vads, dtype=np.float32),
            us_list,
        )


def smooth_trial_batch_torch(
    raw_td: Float32Array, cfg: VSMCCausalArticulatoryConfig
) -> torch.Tensor:
    sm = smooth_batch_causal(
        raw_td, kernel_len=cfg.smooth_kernel_len, sigma_bins=cfg.smooth_sigma_bins
    )
    return torch.from_numpy(sm)
