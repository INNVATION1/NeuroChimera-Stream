"""Articulatory coordinate calibrations and ARPAbet <-> IPA phoneme mappings."""

from __future__ import annotations

from neurovocal.articulatory_bridge.phoneme_map import (
    ARPABET_TO_ID,
    ARPABET_TO_IPA,
    ARPABET_VOCAB,
    BLANK_ID,
    IPA_TO_ARPABET_ID,
    IPA_TO_DEFAULT_TRACT_8D,
    SILENCE_ID,
    arpabet_to_ipa,
    ipa_to_tract_target,
)
from neurovocal.articulatory_bridge.self_supervised_calibrator import (
    SelfSupervisedSPARCCalibrator,
    SPARCToChimera8DNet,
    SpeakerSPARCStats,
    build_calibration_utterances,
)
from neurovocal.articulatory_bridge.sparc_to_chimera import (
    SPARC_EMA_12D_NAMES,
    SPARC15DFeatures,
    SPARC15DToChimera8DCalibrator,
    SPARCFeatureInverter,
    extract_source_and_nasal_50hz,
)

__all__ = [
    "ARPABET_TO_ID",
    "ARPABET_TO_IPA",
    "ARPABET_VOCAB",
    "BLANK_ID",
    "IPA_TO_ARPABET_ID",
    "IPA_TO_DEFAULT_TRACT_8D",
    "SILENCE_ID",
    "SPARC15DFeatures",
    "SPARC15DToChimera8DCalibrator",
    "SPARCToChimera8DNet",
    "SPARC_EMA_12D_NAMES",
    "SPARCFeatureInverter",
    "SelfSupervisedSPARCCalibrator",
    "SpeakerSPARCStats",
    "arpabet_to_ipa",
    "build_calibration_utterances",
    "extract_source_and_nasal_50hz",
    "ipa_to_tract_target",
]
