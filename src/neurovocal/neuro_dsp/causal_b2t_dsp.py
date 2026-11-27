"""Strictly causal spike-bin smoothing and strided patch accumulation (zero future lookahead).

Replaces non-causal symmetric `padding='same'` Gaussian smoothing with a strictly causal
left-padded half-Gaussian FIR filter so offline batch training and 20 ms single-frame
streaming produce identical floating-point tensors (`max |batch - stream| < 1e-6`).
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

Float32Array = npt.NDArray[np.float32]


def build_causal_half_gaussian_kernel(
    kernel_len: int = 5,
    sigma_bins: float = 2.0,
) -> Float32Array:
    """Build a causal 1D FIR weights vector `w[0..K-1]` where `w[-1]` weights current `x_t`.

    In convolution order over `[x_{t-K+1}, ..., x_{t-1}, x_t]`, lag `tau = K - 1 - i` has
    weight proportional to `exp(-tau^2 / (2 * sigma^2))`, normalized to unit DC gain.
    """
    if kernel_len < 1:
        raise ValueError(f"kernel_len must be >= 1, got {kernel_len}.")
    if sigma_bins <= 0.0:
        raise ValueError(f"sigma_bins must be > 0, got {sigma_bins}.")
    lags = np.arange(kernel_len - 1, -1, -1, dtype=np.float64)
    weights = np.exp(-0.5 * (lags / sigma_bins) ** 2)
    weights /= np.sum(weights)
    return weights.astype(np.float32)


def smooth_batch_causal(
    x_btc: Float32Array,
    kernel_len: int = 5,
    sigma_bins: float = 2.0,
) -> Float32Array:
    """Apply causal FIR smoothing along axis 1 of `(B, T, C)` or axis 0 of `(T, C)`.

    Left-pads `(kernel_len - 1)` zero frames so `y[t]` depends exclusively on `x[<= t]`.
    """
    squeeze_batch = False
    arr = np.asarray(x_btc, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[np.newaxis, :, :]
        squeeze_batch = True
    elif arr.ndim != 3:
        raise ValueError(f"Expected 2D (T, C) or 3D (B, T, C), got shape {arr.shape}.")

    if kernel_len == 1:
        return arr[0] if squeeze_batch else arr

    w = build_causal_half_gaussian_kernel(kernel_len=kernel_len, sigma_bins=sigma_bins)
    bsz, t_steps, n_ch = arr.shape
    pad = np.zeros((bsz, kernel_len - 1, n_ch), dtype=np.float32)
    padded = np.concatenate([pad, arr], axis=1)

    out = np.zeros_like(arr, dtype=np.float32)
    for k in range(kernel_len):
        out += w[k] * padded[:, k : k + t_steps, :]

    return out[0] if squeeze_batch else out


class CausalSpikeSmoother:
    """Stateful 20 ms frame-by-frame causal FIR smoother matching `smooth_batch_causal`."""

    def __init__(
        self,
        num_features: int = 512,
        kernel_len: int = 5,
        sigma_bins: float = 2.0,
    ) -> None:
        if num_features < 1:
            raise ValueError("num_features must be >= 1.")
        self._num_features = num_features
        self._kernel_len = kernel_len
        self._weights = build_causal_half_gaussian_kernel(
            kernel_len=kernel_len, sigma_bins=sigma_bins
        )
        self._history = np.zeros((kernel_len, num_features), dtype=np.float32)

    def reset(self) -> None:
        """Clear causal filter delay line to zero (e.g. trial or session reset)."""
        self._history.fill(0.0)

    def step(self, frame_1d: Float32Array) -> Float32Array:
        """Process one incoming 20 ms feature vector `(C,)` and return smoothed `(C,)`."""
        x = np.asarray(frame_1d, dtype=np.float32).reshape(self._num_features)
        if not np.all(np.isfinite(x)):
            x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        if self._kernel_len > 1:
            self._history[:-1] = self._history[1:]
        self._history[-1] = x
        out: Float32Array = np.dot(self._weights, self._history).astype(np.float32, copy=False)
        return out


class CausalPatchAccumulator:
    """Stateful causal sliding-window patch builder (`patch_size`, `patch_stride`).

    Pre-fills `(patch_size - patch_stride)` zero frames so that every `patch_stride`
    incoming 20 ms frames emits one `(patch_size, C)` causal context patch identical
    to left-padded PyTorch `unfold(size=patch_size, step=patch_stride)`.
    """

    def __init__(
        self,
        num_features: int = 512,
        patch_size: int = 14,
        patch_stride: int = 4,
    ) -> None:
        if patch_size < 1 or patch_stride < 1 or patch_stride > patch_size:
            raise ValueError(
                f"Require 1 <= patch_stride <= patch_size, got ({patch_stride}, {patch_size})."
            )
        self._num_features = num_features
        self._patch_size = patch_size
        self._patch_stride = patch_stride
        self._window = np.zeros((patch_size, num_features), dtype=np.float32)
        self._step_counter: int = 0

    @property
    def patch_size(self) -> int:
        return self._patch_size

    @property
    def patch_stride(self) -> int:
        return self._patch_stride

    def reset(self) -> None:
        """Reset sliding causal buffer and stride phase."""
        self._window.fill(0.0)
        self._step_counter = 0

    def push_frame(self, smoothed_frame_1d: Float32Array) -> Float32Array | None:
        """Append one 20 ms frame; return `(patch_size, C)` every `patch_stride` frames."""
        x = np.asarray(smoothed_frame_1d, dtype=np.float32).reshape(self._num_features)
        if self._patch_size > 1:
            self._window[:-1] = self._window[1:]
        self._window[-1] = x
        self._step_counter += 1
        if self._step_counter % self._patch_stride == 0:
            copied: Float32Array = np.asarray(self._window.copy(), dtype=np.float32)
            return copied
        return None


def compute_num_causal_patches(num_frames: int, patch_stride: int) -> int:
    """Number of strided causal patches emitted for `num_frames` 20 ms steps."""
    if num_frames <= 0:
        return 0
    return int(math.floor(num_frames / patch_stride))
