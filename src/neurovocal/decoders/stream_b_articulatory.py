"""Stream B: Strictly causal `CausalArticulatoryNet`, dual-bandwidth Kalman filter, & ONNX runtime.

Architecture (`~1.8M` params, `50 Hz` / `20 ms` step):
  1. Spatial Linear Bottleneck + Group Lasso ($L_{2,1}$) channel sparsity (`vSMC` shafts).
  2. 2-Layer Causal Dilated Depthwise-Separable TCN (`K=5, d={1, 2}` -> `260 ms` causal context)
     with explicit ring-buffer state tensors (`buf_tcn1`, `buf_tcn2`) for exact ONNX streaming.
  3. 2-Layer Stateful Unidirectional GRU (`hidden_dim=128`, `h_in / h_out`).
  4. Dual Heads:
     - `tract_head`: continuous 8D articulatory vector in `[0, 1]^8`
     - `vad_head`: voicing/speech activity probability in `[0, 1]`
  5. Post-ONNX `DualBandwidthKalmanSmoother` (fast $Q$ for `tongue_tip`, `lip_aperture`,
     `lung_pressure`; slow $Q$ for `tongue_x/y`, `jaw_open`, `velum`, `vocal_fold_tension`)
     + dual-threshold `SchmittVADGate`.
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
from scipy import linalg
from torch import nn

from neurovocal.synthesizers.base_router import TractFrameEvent

Float32Array = npt.NDArray[np.float32]
Float64Array = npt.NDArray[np.float64]

TRACT_8D_NAMES: tuple[str, ...] = (
    "tongue_x",
    "tongue_y",
    "tongue_tip",
    "jaw_open",
    "lip_aperture",
    "velum",
    "lung_pressure",
    "vocal_fold_tension",
)
FAST_ARTIC_INDICES: frozenset[int] = frozenset({2, 4, 6})


@dataclass(frozen=True, slots=True)
class CausalArticulatoryConfig:
    """Hyperparameters for `CausalArticulatoryNet`."""

    in_features: int = 360
    spatial_dim: int = 128
    hidden_dim: int = 128
    gru_layers: int = 2
    tcn_kernel: int = 5
    dropout: float = 0.25


class _CausalSepTCNBlock(nn.Module):
    """Depthwise-separable causal 1D convolution block supporting batch & ring-buffer step."""

    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.pad_len = (kernel_size - 1) * dilation
        self.dw_conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            dilation=dilation,
            groups=channels,
        )
        self.pw_conv = nn.Conv1d(channels, channels, kernel_size=1)
        self.norm = nn.LayerNorm(channels)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward_batch(self, x_bth: torch.Tensor) -> torch.Tensor:
        """Full-sequence causal forward `(B, T, H) -> (B, T, H)`."""
        x_bht = x_bth.transpose(1, 2)
        padded = F.pad(x_bht, (self.pad_len, 0))
        y = self.pw_conv(self.dw_conv(padded)).transpose(1, 2)
        y = self.drop(self.act(self.norm(y)))
        out: torch.Tensor = x_bth + y
        return out

    def forward_step(
        self, x_step_b1h: torch.Tensor, ring_buf_bph: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-frame causal step `(B, 1, H) + (B, pad_len, H) -> (y_b1h, next_buf_bph)`."""
        window_bth = torch.cat([ring_buf_bph, x_step_b1h], dim=1)
        next_buf = window_bth[:, 1:, :].contiguous()
        y = self.pw_conv(self.dw_conv(window_bth.transpose(1, 2))).transpose(1, 2)
        y = self.act(self.norm(y))
        return x_step_b1h + y, next_buf


class CausalArticulatoryNet(nn.Module):
    """Stream B causal neural-to-8D-articulatory regression + VAD gating network."""

    def __init__(self, cfg: CausalArticulatoryConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.spatial_proj = nn.Linear(cfg.in_features, cfg.spatial_dim)
        self.spatial_norm = nn.LayerNorm(cfg.spatial_dim)
        self.spatial_drop = nn.Dropout(cfg.dropout)

        self.tcn1 = _CausalSepTCNBlock(
            cfg.spatial_dim, kernel_size=cfg.tcn_kernel, dilation=1, dropout=cfg.dropout
        )
        self.tcn2 = _CausalSepTCNBlock(
            cfg.spatial_dim, kernel_size=cfg.tcn_kernel, dilation=2, dropout=cfg.dropout
        )

        self.gru = nn.GRU(
            input_size=cfg.spatial_dim,
            hidden_size=cfg.hidden_dim,
            num_layers=cfg.gru_layers,
            dropout=cfg.dropout if cfg.gru_layers > 1 else 0.0,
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

    @property
    def pad1(self) -> int:
        return self.tcn1.pad_len

    @property
    def pad2(self) -> int:
        return self.tcn2.pad_len

    def initial_states(
        self, batch_size: int = 1, device: torch.device | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dev = device if device is not None else self.h0.device
        b1 = torch.zeros((batch_size, self.pad1, self.cfg.spatial_dim), device=dev)
        b2 = torch.zeros((batch_size, self.pad2, self.cfg.spatial_dim), device=dev)
        h = self.h0.expand(self.cfg.gru_layers, batch_size, self.cfg.hidden_dim).contiguous()
        return b1, b2, h.to(dev)

    def group_lasso_penalty(self) -> torch.Tensor:
        """Compute $L_{2,1}$ column norm on `spatial_proj.weight` to sparsify noisy channels."""
        # spatial_proj.weight has shape (spatial_dim, in_features)
        col_l2 = torch.sqrt(torch.sum(self.spatial_proj.weight.pow(2), dim=0) + 1e-8)
        return torch.mean(col_l2)

    def forward_batch(self, x_btf: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Full-sequence forward `(B, T, F) -> (tract_pred [B,T,8], vad_logits [B,T])`."""
        z0 = self.spatial_drop(F.gelu(self.spatial_norm(self.spatial_proj(x_btf))))
        z1 = self.tcn1.forward_batch(z0)
        z2 = self.tcn2.forward_batch(z1)
        _, _, h0 = self.initial_states(x_btf.shape[0], x_btf.device)
        gru_out, _ = self.gru(z2, h0)
        tract_pred = torch.sigmoid(self.tract_head(gru_out))
        vad_logits = self.vad_head(gru_out).squeeze(-1)
        return tract_pred, vad_logits

    def forward_step(
        self,
        x_step_b1f: torch.Tensor,
        buf1_in: torch.Tensor,
        buf2_in: torch.Tensor,
        h_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single 20 ms step forward for stateful ONNX streaming."""
        z0 = F.gelu(self.spatial_norm(self.spatial_proj(x_step_b1f)))
        z1, buf1_out = self.tcn1.forward_step(z0, buf1_in)
        z2, buf2_out = self.tcn2.forward_step(z1, buf2_in)
        gru_out, h_out = self.gru(z2, h_in)
        tract_prob = torch.sigmoid(self.tract_head(gru_out))
        vad_prob = torch.sigmoid(self.vad_head(gru_out))
        return tract_prob, vad_prob, buf1_out, buf2_out, h_out


def compute_articulatory_loss(
    tract_pred: torch.Tensor,
    vad_logits: torch.Tensor,
    tract_target: torch.Tensor,
    vad_target: torch.Tensor,
    model: CausalArticulatoryNet,
    *,
    vel_weight: float = 2.5,
    vad_weight: float = 0.40,
    group_lasso_weight: float = 1e-3,
) -> torch.Tensor:
    """Physics-aware composite loss: weighted L1 + velocity MSE + VAD BCE + Group Lasso."""
    # Emphasize active speech frames (4x weight) and critical constriction/voicing channels
    dim_weights = tract_pred.new_tensor([1.1, 1.2, 1.3, 1.0, 1.25, 0.8, 1.5, 1.2])
    frame_weights = (1.0 + 3.0 * vad_target).unsqueeze(-1)
    l1_pos = torch.mean(torch.abs(tract_pred - tract_target) * dim_weights * frame_weights)

    if tract_pred.shape[1] > 1:
        vel_pred = tract_pred[:, 1:, :] - tract_pred[:, :-1, :]
        vel_tgt = tract_target[:, 1:, :] - tract_target[:, :-1, :]
        l2_vel = F.mse_loss(vel_pred, vel_tgt)
    else:
        l2_vel = tract_pred.new_tensor(0.0)

    pos_w = tract_pred.new_tensor(3.0)
    bce_vad = F.binary_cross_entropy_with_logits(vad_logits, vad_target, pos_weight=pos_w)
    gl_pen = model.group_lasso_penalty()
    return l1_pos + vel_weight * l2_vel + vad_weight * bce_vad + group_lasso_weight * gl_pen


class _StreamBSingleStepWrapper(nn.Module):
    def __init__(self, net: CausalArticulatoryNet) -> None:
        super().__init__()
        self.net = net

    def forward(
        self,
        x_step: torch.Tensor,
        buf1_in: torch.Tensor,
        buf2_in: torch.Tensor,
        h_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.net.forward_step(x_step, buf1_in, buf2_in, h_in)


def export_stream_b_step_onnx(model: CausalArticulatoryNet, onnx_path: Path) -> Path:
    """Export single-step stateful ONNX graph (`x_step, buf1_in, buf2_in, h_in`)."""
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    cpu_net = CausalArticulatoryNet(model.cfg)
    cpu_net.load_state_dict(model.state_dict())
    cpu_net.eval()

    wrapper = _StreamBSingleStepWrapper(cpu_net).eval()
    cfg = cpu_net.cfg
    dummy_x = torch.zeros((1, 1, cfg.in_features), dtype=torch.float32)
    b1, b2, h0 = cpu_net.initial_states(batch_size=1, device=torch.device("cpu"))

    export_kwargs: dict[str, Any] = {
        "input_names": ["x_step", "buf1_in", "buf2_in", "h_in"],
        "output_names": ["tract_prob", "vad_prob", "buf1_out", "buf2_out", "h_out"],
        "opset_version": 17,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(wrapper, (dummy_x, b1, b2, h0), str(onnx_path), **export_kwargs)

    np.savez(
        onnx_path.with_suffix(".init.npz"),
        h0=h0.detach().cpu().numpy(),
        in_features=cfg.in_features,
        spatial_dim=cfg.spatial_dim,
        hidden_dim=cfg.hidden_dim,
        gru_layers=cfg.gru_layers,
        pad1=cpu_net.pad1,
        pad2=cpu_net.pad2,
    )
    return onnx_path


class SchmittVADGate:
    """Dual-threshold hysteresis gate preventing chatter on low-SNR voicing boundaries."""

    def __init__(self, open_thresh: float = 0.52, close_thresh: float = 0.34) -> None:
        if close_thresh >= open_thresh:
            raise ValueError("close_thresh must be strictly less than open_thresh.")
        self._open = open_thresh
        self._close = close_thresh
        self._active: bool = False

    @property
    def is_active(self) -> bool:
        return self._active

    def reset(self) -> None:
        self._active = False

    def step(self, vad_prob: float) -> float:
        """Return effective VAD probability (`>= 0.35` when open, `0.0` when closed)."""
        if self._active:
            if vad_prob < self._close:
                self._active = False
        elif vad_prob >= self._open:
            self._active = True
        return max(0.50, float(vad_prob)) if self._active else 0.0


class DualBandwidthKalmanSmoother:
    """16-state (position + velocity) steady-state causal Kalman filter for 8D tract control.

    Uses higher process noise (`q_fast`) on consonant/plosive channels (`tongue_tip`,
    `lip_aperture`, `lung_pressure`) to preserve crisp bursts, and lower process noise
    (`q_slow`) on vowel posture channels (`tongue_x`, `tongue_y`, `jaw_open`, `velum`, `f0`).
    """

    def __init__(
        self,
        *,
        dt_s: float = 0.020,
        q_fast: float = 8.0,
        q_slow: float = 1.2,
        r_obs: float = 0.04,
    ) -> None:
        self._f_mat = np.array([[1.0, dt_s], [0.0, 0.92]], dtype=np.float64)
        h_vec = np.array([[1.0, 0.0]], dtype=np.float64)
        r_mat = np.array([[r_obs]], dtype=np.float64)

        self._gains = np.zeros((8, 2), dtype=np.float64)
        for dim_idx in range(8):
            q_scale = q_fast if dim_idx in FAST_ARTIC_INDICES else q_slow
            q_mat = q_scale * np.array(
                [[0.25 * (dt_s**4), 0.5 * (dt_s**3)], [0.5 * (dt_s**3), dt_s**2]],
                dtype=np.float64,
            )
            p_inf = linalg.solve_discrete_are(self._f_mat.T, h_vec.T, q_mat, r_mat)
            s_cov = float((h_vec @ p_inf @ h_vec.T + r_mat)[0, 0])
            k_gain = (p_inf @ h_vec.T).reshape(2) / s_cov
            self._gains[dim_idx] = k_gain

        self._states = np.zeros((8, 2), dtype=np.float64)
        self._initialized = False

    def reset(self) -> None:
        self._states.fill(0.0)
        self._initialized = False

    def step(self, raw_tract_8d: Float32Array) -> Float32Array:
        obs = np.asarray(raw_tract_8d, dtype=np.float64).reshape(8)
        if not self._initialized:
            self._states[:, 0] = obs
            self._states[:, 1] = 0.0
            self._initialized = True
            return np.clip(obs, 0.0, 1.0).astype(np.float32)

        # Vectorized predict + steady-state update across all 8 channels (`< 5 microseconds`)
        pred = self._states @ self._f_mat.T  # (8, 2)
        innov = obs - pred[:, 0]  # (8,)
        self._states = pred + innov[:, np.newaxis] * self._gains
        smoothed: Float32Array = np.clip(self._states[:, 0], 0.0, 1.0).astype(np.float32)
        return smoothed


@dataclass(frozen=True, slots=True)
class VarianceRestorationCalibrator:
    """Zero-leakage train-split excursion calibrator preventing L1/L2 regression shrinkage."""

    pred_mean: Float32Array  # (8,)
    target_mean: Float32Array  # (8,)
    gain: Float32Array  # (8,)

    @classmethod
    def fit_on_train(
        cls,
        train_pred_8d: Float32Array,
        train_target_8d: Float32Array,
        train_vad_mask: Float32Array,
        *,
        max_gain: float = 2.3,
    ) -> VarianceRestorationCalibrator:
        active = train_vad_mask > 0.5
        p_act = train_pred_8d[active] if int(np.sum(active)) >= 25 else train_pred_8d
        t_act = train_target_8d[active] if int(np.sum(active)) >= 25 else train_target_8d

        mu_p = np.mean(p_act, axis=0).astype(np.float32)
        mu_t = np.mean(t_act, axis=0).astype(np.float32)
        sd_p = np.maximum(np.std(p_act, axis=0), 0.025)
        sd_t = np.std(t_act, axis=0)
        gain = np.clip(sd_t / sd_p, 0.85, max_gain).astype(np.float32)
        return cls(pred_mean=mu_p, target_mean=mu_t, gain=gain)

    def apply(self, tract_8d: Float32Array) -> Float32Array:
        stretched = self.target_mean + self.gain * (tract_8d - self.pred_mean)
        out: Float32Array = np.clip(stretched, 0.0, 1.0).astype(np.float32)
        return out


@dataclass(frozen=True, slots=True)
class MonotonicQuantileCalibrator:
    """Zero-leakage train-split CDF calibrator restoring plosive closures & glottal abduction."""

    xp_knots: Float32Array  # (8, K)
    fp_knots: Float32Array  # (8, K)

    @classmethod
    def fit_on_train(
        cls,
        train_pred_8d: Float32Array,
        train_target_8d: Float32Array,
        train_vad_mask: Float32Array,
        *,
        num_knots: int = 25,
    ) -> MonotonicQuantileCalibrator:
        active = train_vad_mask > 0.5
        p_act = train_pred_8d[active] if int(np.sum(active)) >= 50 else train_pred_8d
        t_act = train_target_8d[active] if int(np.sum(active)) >= 50 else train_target_8d
        qs = np.linspace(1.0, 99.0, num_knots)
        xp = np.zeros((8, num_knots), dtype=np.float32)
        fp = np.zeros((8, num_knots), dtype=np.float32)
        for d in range(8):
            xp_d = np.percentile(p_act[:, d], qs).astype(np.float32)
            # Ensure strictly non-decreasing knots for `np.interp`
            xp[d] = np.maximum.accumulate(
                xp_d + np.linspace(0.0, 1e-5, num_knots, dtype=np.float32)
            )
            fp[d] = np.percentile(t_act[:, d], qs).astype(np.float32)
        return cls(xp_knots=xp, fp_knots=fp)

    def apply(self, tract_8d: Float32Array) -> Float32Array:
        out = tract_8d.copy()
        for d in range(8):
            if d != 6:  # Preserve lung_pressure gate directly
                out[d] = float(np.interp(float(tract_8d[d]), self.xp_knots[d], self.fp_knots[d]))
        clipped: Float32Array = np.clip(out, 0.0, 1.0).astype(np.float32)
        return clipped


class StatefulONNXArticulatoryDecoder:
    """CPU-pinned 1-thread ONNX Runtime decoder for Stream B (`20 ms` -> `TractFrameEvent`)."""

    def __init__(
        self,
        onnx_path: Path,
        *,
        enable_kalman: bool = True,
        enable_schmitt_vad: bool = True,
        variance_calibrator: VarianceRestorationCalibrator | None = None,
    ) -> None:
        meta = np.load(onnx_path.with_suffix(".init.npz"))
        self._h0: Float32Array = np.asarray(meta["h0"], dtype=np.float32)
        self._in_features = int(meta["in_features"])
        self._spatial_dim = int(meta["spatial_dim"])
        self._pad1 = int(meta["pad1"])
        self._pad2 = int(meta["pad2"])

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 1
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._session = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )

        self._x_buf = np.zeros((1, 1, self._in_features), dtype=np.float32)
        self._buf1 = np.zeros((1, self._pad1, self._spatial_dim), dtype=np.float32)
        self._buf2 = np.zeros((1, self._pad2, self._spatial_dim), dtype=np.float32)
        self._h_state: Float32Array = self._h0.copy()

        self._kalman = DualBandwidthKalmanSmoother() if enable_kalman else None
        self._vad_gate = SchmittVADGate() if enable_schmitt_vad else None
        self._var_cal = variance_calibrator

    @property
    def in_features(self) -> int:
        return self._in_features

    def reset_state(self) -> None:
        self._buf1.fill(0.0)
        self._buf2.fill(0.0)
        np.copyto(self._h_state, self._h0)
        if self._kalman is not None:
            self._kalman.reset()
        if self._vad_gate is not None:
            self._vad_gate.reset()

    def step_raw_probs(self, feat_1d: Float32Array) -> tuple[Float32Array, float, int]:
        """Run one 20 ms ONNX step returning unsmoothed `(tract_8d, vad_prob, infer_us)`."""
        t0 = time.perf_counter_ns()
        self._x_buf[0, 0] = feat_1d
        outputs = self._session.run(
            None,
            {
                "x_step": self._x_buf,
                "buf1_in": self._buf1,
                "buf2_in": self._buf2,
                "h_in": self._h_state,
            },
        )
        tract_8d: Float32Array = np.asarray(outputs[0][0, 0], dtype=np.float32)
        vad_prob = float(outputs[1][0, 0, 0])
        np.copyto(self._buf1, np.asarray(outputs[2], dtype=np.float32))
        np.copyto(self._buf2, np.asarray(outputs[3], dtype=np.float32))
        np.copyto(self._h_state, np.asarray(outputs[4], dtype=np.float32))
        infer_us = int((time.perf_counter_ns() - t0) // 1000)
        return tract_8d, vad_prob, infer_us

    def step_event(
        self,
        feat_1d: Float32Array,
        *,
        lsl_timestamp: float = 0.0,
        dsp_us: int = 0,
    ) -> TractFrameEvent:
        """Run ONNX step + Kalman smoothing + Schmitt VAD gating -> `TractFrameEvent`."""
        t0 = time.perf_counter_ns()
        raw_tract, raw_vad, _ = self.step_raw_probs(feat_1d)
        tract = self._kalman.step(raw_tract) if self._kalman is not None else raw_tract
        eff_vad = self._vad_gate.step(raw_vad) if self._vad_gate is not None else raw_vad
        tract = tract.copy()
        if eff_vad < 0.35:
            tract[6] = 0.0  # Gate lung_pressure cleanly to silence
        else:
            if self._var_cal is not None:
                tract = self._var_cal.apply(tract)
            # Ensure supra-threshold physiological subglottal pressure (~7 cmH2O) during speech
            tract[6] = float(np.clip(max(float(tract[6]), 0.45 + 0.45 * raw_vad), 0.0, 0.96))
        total_us = dsp_us + int((time.perf_counter_ns() - t0) // 1000)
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
            dsp_infer_us=total_us,
        )
