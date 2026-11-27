"""Causal streaming neural decoders (Stream A Phoneme CTC, Streaming P2G, & Stream B)."""

from __future__ import annotations

from neurovocal.decoders.stream_a_phoneme_ctc import (
    CausalPhonemeCTCConfig,
    CausalPhonemeCTCNet,
    StatefulONNXPhonemeDecoder,
    StreamingCTCEmitter,
    ctc_greedy_decode_ids,
    export_streaming_step_onnx,
)
from neurovocal.decoders.stream_b_articulatory import (
    FAST_ARTIC_INDICES,
    TRACT_8D_NAMES,
    CausalArticulatoryConfig,
    CausalArticulatoryNet,
    DualBandwidthKalmanSmoother,
    MonotonicQuantileCalibrator,
    SchmittVADGate,
    StatefulONNXArticulatoryDecoder,
    VarianceRestorationCalibrator,
    compute_articulatory_loss,
    export_stream_b_step_onnx,
)
from neurovocal.decoders.stream_b_vsmc_b2t import (
    StatefulONNXVSMCArticulatoryDecoder,
    VSMCCausalArticulatoryConfig,
    VSMCCausalArticulatoryNet,
    export_vsmc_stream_b_onnx,
    smooth_trial_batch_torch,
    viterbi_forced_align_b2t_phrases,
)
from neurovocal.decoders.streaming_p2g import (
    CompactLexiconTrieLM,
    LexiconWordSpec,
    P2GWordCommit,
    StreamingLexiconP2G,
    StreamingP2GStepResult,
    normalize_english_words,
    parse_arpabet_pronunciation,
    word_error_rate,
)

__all__ = [
    "CausalArticulatoryConfig",
    "CausalArticulatoryNet",
    "CausalPhonemeCTCConfig",
    "CausalPhonemeCTCNet",
    "CompactLexiconTrieLM",
    "DualBandwidthKalmanSmoother",
    "FAST_ARTIC_INDICES",
    "LexiconWordSpec",
    "MonotonicQuantileCalibrator",
    "P2GWordCommit",
    "SchmittVADGate",
    "StatefulONNXArticulatoryDecoder",
    "StatefulONNXPhonemeDecoder",
    "StatefulONNXVSMCArticulatoryDecoder",
    "StreamingCTCEmitter",
    "StreamingLexiconP2G",
    "StreamingP2GStepResult",
    "TRACT_8D_NAMES",
    "VSMCCausalArticulatoryConfig",
    "VSMCCausalArticulatoryNet",
    "VarianceRestorationCalibrator",
    "compute_articulatory_loss",
    "ctc_greedy_decode_ids",
    "export_stream_b_step_onnx",
    "export_streaming_step_onnx",
    "export_vsmc_stream_b_onnx",
    "normalize_english_words",
    "parse_arpabet_pronunciation",
    "smooth_trial_batch_torch",
    "viterbi_forced_align_b2t_phrases",
    "word_error_rate",
]
