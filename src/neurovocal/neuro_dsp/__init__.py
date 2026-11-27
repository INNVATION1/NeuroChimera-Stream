"""Strictly causal digital signal processing operators for streaming neural decoding."""

from __future__ import annotations

from neurovocal.neuro_dsp.causal_b2t_dsp import (
    CausalPatchAccumulator,
    CausalSpikeSmoother,
    build_causal_half_gaussian_kernel,
    smooth_batch_causal,
)
from neurovocal.neuro_dsp.causal_ieeg_dsp import (
    CausalIEEGDSPConfig,
    CausalIEEGFeatureExtractor,
    TrainSplitFeatureScaler,
    build_sEEG_bipolar_pairs,
)
from neurovocal.neuro_dsp.causal_scalp_eeg_dsp import (
    PERIPHERAL_MUSCLE_RIM_CHANNELS,
    STANDARD_1020_COORDS_3D,
    CausalScalpEEGDSPConfig,
    CausalScalpEEGFeatureExtractor,
    ScalpBandRegime,
    SpatialFilterMode,
    TrainSplitArtifactRegressor,
    build_spatial_projection_matrix,
)

__all__ = [
    "CausalIEEGDSPConfig",
    "CausalIEEGFeatureExtractor",
    "CausalPatchAccumulator",
    "CausalScalpEEGDSPConfig",
    "CausalScalpEEGFeatureExtractor",
    "CausalSpikeSmoother",
    "PERIPHERAL_MUSCLE_RIM_CHANNELS",
    "STANDARD_1020_COORDS_3D",
    "ScalpBandRegime",
    "SpatialFilterMode",
    "TrainSplitArtifactRegressor",
    "TrainSplitFeatureScaler",
    "build_causal_half_gaussian_kernel",
    "build_sEEG_bipolar_pairs",
    "build_spatial_projection_matrix",
    "smooth_batch_causal",
]
