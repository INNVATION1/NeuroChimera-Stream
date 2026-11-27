"""Stream A: Strictly causal `CausalPhonemeCTCNet`, stateful ONNX exporter, and CTC emitter.

Guarantees exact equivalence (`max |batch - stream| < 1e-6`) between:
  1. Offline full-trial sequence forward (`CausalPhonemeCTCNet.forward_batch`)
  2. Online 20 ms frame-by-frame streaming (`StatefulONNXPhonemeDecoder.push_raw_frame`)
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
    B2T_NUM_CLASSES,
    B2T_SIL_ID,
    b2t_id_to_ipa_and_arpabet,
)
from neurovocal.neuro_dsp.causal_b2t_dsp import (
    CausalPatchAccumulator,
    CausalSpikeSmoother,
    smooth_batch_causal,
)
from neurovocal.synthesizers.base_router import PhonemeEvent

Float32Array = npt.NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class CausalPhonemeCTCConfig:
    """Hyperparameters for `CausalPhonemeCTCNet`."""

    neural_dim: int = 512
    hidden_dim: int = 384
    num_layers: int = 4
    num_days: int = 6
    num_classes: int = B2T_NUM_CLASSES
    patch_size: int = 14
    patch_stride: int = 4
    smooth_kernel_len: int = 5
    smooth_sigma_bins: float = 2.0
    input_dropout: float = 0.20
    rnn_dropout: float = 0.35


class CausalPhonemeCTCNet(nn.Module):
    """Day-Specific Linear + Causal Strided Patch Unfold + Unidirectional GRU + CTC head."""

    def __init__(self, cfg: CausalPhonemeCTCConfig) -> None:
        super().__init__()
        self.cfg = cfg

        eye_stack = torch.eye(cfg.neural_dim, dtype=torch.float32).unsqueeze(0)
        self.day_weights = nn.Parameter(eye_stack.repeat(cfg.num_days, 1, 1).clone())
        self.day_biases = nn.Parameter(torch.zeros(cfg.num_days, 1, cfg.neural_dim))
        self.day_act = nn.Softsign()
        self.day_drop = nn.Dropout(cfg.input_dropout)

        gru_in_dim = cfg.neural_dim * cfg.patch_size
        self.gru = nn.GRU(
            input_size=gru_in_dim,
            hidden_size=cfg.hidden_dim,
            num_layers=cfg.num_layers,
            dropout=cfg.rnn_dropout if cfg.num_layers > 1 else 0.0,
            batch_first=True,
            bidirectional=False,
        )
        for name, param in self.gru.named_parameters():
            if "weight_hh" in name:
                nn.init.orthogonal_(param)
            elif "weight_ih" in name:
                nn.init.xavier_uniform_(param)

        self.head = nn.Linear(cfg.hidden_dim, cfg.num_classes)
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)

        self.h0 = nn.Parameter(torch.zeros(cfg.num_layers, 1, cfg.hidden_dim))
        nn.init.xavier_uniform_(self.h0)

    def initial_state(
        self, batch_size: int = 1, device: torch.device | None = None
    ) -> torch.Tensor:
        h = self.h0.expand(self.cfg.num_layers, batch_size, self.cfg.hidden_dim).contiguous()
        return h.to(device) if device is not None else h

    def forward_patches(
        self,
        patches: torch.Tensor,
        day_idx: torch.Tensor,
        h_in: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward over causal patches `(B, N_patches, patch_size, D)` -> `(log_probs, h_out)`."""
        bsz, n_patches, p_size, feat_dim = patches.shape
        w_day = self.day_weights[day_idx]  # (B, D, D)
        b_day = self.day_biases[day_idx].unsqueeze(1)  # (B, 1, 1, D)

        flat_time = patches.reshape(bsz, n_patches * p_size, feat_dim)
        proj = torch.bmm(flat_time, w_day).reshape(bsz, n_patches, p_size, feat_dim) + b_day
        proj = self.day_act(proj)
        if self.training and self.cfg.input_dropout > 0.0:
            proj = self.day_drop(proj)

        gru_in = proj.reshape(bsz, n_patches, p_size * feat_dim)
        state = self.initial_state(bsz, patches.device) if h_in is None else h_in
        gru_out, h_out = self.gru(gru_in, state)
        logits = self.head(gru_out)
        log_probs = F.log_softmax(logits, dim=-1)
        return log_probs, h_out

    def extract_causal_patches(self, x_smoothed: torch.Tensor) -> torch.Tensor:
        """Convert smoothed `(B, T, D)` into left-zero-padded causal patches `(B, N, P, D)`."""
        bsz, t_steps, feat_dim = x_smoothed.shape
        stride = self.cfg.patch_stride
        p_size = self.cfg.patch_size
        t_aligned = (t_steps // stride) * stride
        if t_aligned == 0:
            raise ValueError(f"Sequence length {t_steps} shorter than patch_stride {stride}.")

        trimmed = x_smoothed[:, :t_aligned, :]
        pad_left = p_size - stride
        if pad_left > 0:
            zeros = torch.zeros(
                (bsz, pad_left, feat_dim), dtype=trimmed.dtype, device=trimmed.device
            )
            padded = torch.cat([zeros, trimmed], dim=1)
        else:
            padded = trimmed

        # unfold along dim=1 yields (B, N_patches, D, patch_size) -> permute to (B, N, P, D)
        unfolded = padded.unfold(dimension=1, size=p_size, step=stride)
        return unfolded.permute(0, 1, 3, 2).contiguous()

    def forward_batch(
        self,
        x_smoothed: torch.Tensor,
        day_idx: torch.Tensor,
        h_in: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Full-trial causal forward from smoothed `(B, T, D)` -> `(log_probs, h_out)`."""
        patches = self.extract_causal_patches(x_smoothed)
        return self.forward_patches(patches, day_idx, h_in=h_in)


class _SingleStepONNXWrapper(nn.Module):
    """Thin inference-mode wrapper exposing `(patch, day_idx, h_in) -> (log_probs, h_out)`."""

    def __init__(self, net: CausalPhonemeCTCNet) -> None:
        super().__init__()
        self.net = net

    def forward(
        self,
        patch: torch.Tensor,
        day_idx: torch.Tensor,
        h_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.net.forward_patches(patch, day_idx, h_in=h_in)


def export_streaming_step_onnx(
    model: CausalPhonemeCTCNet,
    onnx_path: Path,
) -> Path:
    """Export single-patch (`N_patches=1, B=1`) stateful causal GRU step graph to ONNX."""
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    cpu_model = CausalPhonemeCTCNet(model.cfg)
    cpu_model.load_state_dict(model.state_dict())
    cpu_model.eval()

    wrapper = _SingleStepONNXWrapper(cpu_model).eval()
    cfg = cpu_model.cfg
    dummy_patch = torch.zeros((1, 1, cfg.patch_size, cfg.neural_dim), dtype=torch.float32)
    dummy_day = torch.zeros((1,), dtype=torch.int64)
    dummy_h = cpu_model.initial_state(batch_size=1)

    export_kwargs: dict[str, Any] = {
        "input_names": ["patch", "day_idx", "h_in"],
        "output_names": ["log_probs", "h_out"],
        "opset_version": 17,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(
        wrapper,
        (dummy_patch, dummy_day, dummy_h),
        str(onnx_path),
        **export_kwargs,
    )

    # Save initial learned h0 and config metadata next to ONNX for exact state initialization
    meta_npz = onnx_path.with_suffix(".init.npz")
    np.savez(
        meta_npz,
        h0=cpu_model.initial_state(batch_size=1).detach().cpu().numpy(),
        neural_dim=cfg.neural_dim,
        hidden_dim=cfg.hidden_dim,
        num_layers=cfg.num_layers,
        num_days=cfg.num_days,
        num_classes=cfg.num_classes,
        patch_size=cfg.patch_size,
        patch_stride=cfg.patch_stride,
        smooth_kernel_len=cfg.smooth_kernel_len,
        smooth_sigma_bins=cfg.smooth_sigma_bins,
    )
    return onnx_path


class StatefulONNXPhonemeDecoder:
    """CPU-pinned single-thread ONNX Runtime streaming decoder (`20 ms` frame input)."""

    def __init__(self, onnx_path: Path, day_idx: int = 0) -> None:
        meta = np.load(onnx_path.with_suffix(".init.npz"))
        self._h0: Float32Array = np.asarray(meta["h0"], dtype=np.float32)
        self._neural_dim = int(meta["neural_dim"])
        self._patch_size = int(meta["patch_size"])
        self._patch_stride = int(meta["patch_stride"])
        self._smooth_kernel_len = int(meta["smooth_kernel_len"])
        self._smooth_sigma_bins = float(meta["smooth_sigma_bins"])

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
            num_features=self._neural_dim,
            kernel_len=self._smooth_kernel_len,
            sigma_bins=self._smooth_sigma_bins,
        )
        self._patcher = CausalPatchAccumulator(
            num_features=self._neural_dim,
            patch_size=self._patch_size,
            patch_stride=self._patch_stride,
        )
        self._day_arr = np.array([day_idx], dtype=np.int64)
        self._h_state: Float32Array = self._h0.copy()
        self._patch_buf = np.zeros(
            (1, 1, self._patch_size, self._neural_dim), dtype=np.float32
        )

    @property
    def patch_stride(self) -> int:
        return self._patch_stride

    def set_day_idx(self, day_idx: int) -> None:
        self._day_arr[0] = int(day_idx)

    def reset_state(self) -> None:
        """Reset causal smoother, sliding patch accumulator, and GRU hidden state."""
        self._smoother.reset()
        self._patcher.reset()
        np.copyto(self._h_state, self._h0)

    def push_raw_frame(self, raw_frame_512d: Float32Array) -> tuple[Float32Array | None, int]:
        """Ingest one 20 ms raw spike frame; return `(log_probs_41d, infer_us)` every stride."""
        t0 = time.perf_counter_ns()
        smoothed = self._smoother.step(raw_frame_512d)
        patch = self._patcher.push_frame(smoothed)
        if patch is None:
            return None, int((time.perf_counter_ns() - t0) // 1000)

        self._patch_buf[0, 0] = patch
        outputs = self._session.run(
            None,
            {
                "patch": self._patch_buf,
                "day_idx": self._day_arr,
                "h_in": self._h_state,
            },
        )
        log_probs_1d: Float32Array = np.asarray(outputs[0][0, 0], dtype=np.float32)
        np.copyto(self._h_state, np.asarray(outputs[1], dtype=np.float32))
        infer_us = int((time.perf_counter_ns() - t0) // 1000)
        return log_probs_1d, infer_us

    def decode_trial_streaming(self, raw_trial_td: Float32Array) -> Float32Array:
        """Feed an entire `(T, D)` trial 1 bin (20 ms) at a time and stack emitted log_probs."""
        self.reset_state()
        emitted: list[Float32Array] = []
        for t in range(raw_trial_td.shape[0]):
            lp, _ = self.push_raw_frame(raw_trial_td[t])
            if lp is not None:
                emitted.append(lp)
        if not emitted:
            return np.zeros((0, B2T_NUM_CLASSES), dtype=np.float32)
        stacked: Float32Array = np.stack(emitted, axis=0).astype(np.float32, copy=False)
        return stacked


def ctc_greedy_decode_ids(log_probs_nc: Float32Array, min_prob: float = 0.0) -> list[int]:
    """Collapse frame-level `(N, 41)` log-probabilities into non-blank B2T class IDs."""
    if log_probs_nc.size == 0:
        return []
    preds = np.argmax(log_probs_nc, axis=-1)
    collapsed: list[int] = []
    prev = B2T_BLANK_ID
    for idx, cls_id_raw in enumerate(preds):
        cls_id = int(cls_id_raw)
        prob = float(np.exp(log_probs_nc[idx, cls_id]))
        if cls_id != B2T_BLANK_ID and cls_id != prev and prob >= min_prob:
            collapsed.append(cls_id)
        prev = cls_id
    return collapsed


class StreamingCTCEmitter:
    """Real-time causal CTC peak & transition emitter generating `PhonemeEvent`s."""

    def __init__(
        self,
        *,
        step_duration_ms: int = 80,
        min_confidence: float = 0.30,
    ) -> None:
        self._step_ms = step_duration_ms
        self._min_conf = min_confidence
        self._prev_cls: int = B2T_BLANK_ID
        self._emitted_ids: list[int] = []

    @property
    def emitted_b2t_ids(self) -> tuple[int, ...]:
        return tuple(self._emitted_ids)

    def reset(self) -> None:
        self._prev_cls = B2T_BLANK_ID
        self._emitted_ids.clear()

    def step(
        self,
        log_probs_41d: Float32Array,
        *,
        lsl_timestamp: float = 0.0,
        dsp_infer_us: int = 0,
    ) -> PhonemeEvent | None:
        """Process one 80 ms step's log-probs and emit a `PhonemeEvent` on transition."""
        cls_id = int(np.argmax(log_probs_41d))
        prob = float(np.exp(log_probs_41d[cls_id]))

        event: PhonemeEvent | None = None
        if cls_id != B2T_BLANK_ID and cls_id != self._prev_cls and prob >= self._min_conf:
            ipa, nv_arpa_id = b2t_id_to_ipa_and_arpabet(cls_id)
            self._emitted_ids.append(cls_id)
            event = PhonemeEvent(
                ipa_symbol=ipa,
                arpabet_id=nv_arpa_id,
                duration_ms=self._step_ms if cls_id != B2T_SIL_ID else 65,
                confidence=prob,
                is_word_boundary=(cls_id == B2T_SIL_ID),
                lsl_timestamp=lsl_timestamp,
                dsp_infer_us=dsp_infer_us,
            )
        self._prev_cls = cls_id
        return event


def batch_smooth_numpy_to_torch(
    raw_trial_td: Float32Array,
    cfg: CausalPhonemeCTCConfig,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Helper applying exact causal FIR smoothing to `(T, D)` -> `(1, T, D)` tensor."""
    sm = smooth_batch_causal(
        raw_trial_td,
        kernel_len=cfg.smooth_kernel_len,
        sigma_bins=cfg.smooth_sigma_bins,
    )
    t = torch.from_numpy(sm).unsqueeze(0)
    return t.to(device) if device is not None else t
