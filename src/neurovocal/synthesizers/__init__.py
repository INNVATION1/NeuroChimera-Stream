"""Pluggable synthesis backends and 2x2 type-safe routing gate."""

from __future__ import annotations

from neurovocal.synthesizers.backend1_chimera_ws import (
    ChimeraBackendStats,
    ChimeraWebSocketBackend,
    dump_tract_via_chimera_cli,
    render_hybrid_via_chimera_cli,
    render_ipa_via_chimera_cli,
    render_tract_via_chimera_cli,
)
from neurovocal.synthesizers.backend2_phoneme_tts import (
    FormantFallbackDriver,
    HannCrossfadeBuffer,
    KokoroMLXDriver,
    NeuralPhonemeTTSBackend,
    PhonemeBurst,
    PhonemeBurstAssembler,
    PhonemeTTSDriver,
    PiperONNXDriver,
)
from neurovocal.synthesizers.base_router import (
    ALLOWED_ROUTES,
    BackendId,
    BasePhonemeBackend,
    BasePhysicalBackend,
    DecoderStream,
    IncompatibleRouteError,
    PhonemeEvent,
    RouteConfig,
    SynthesisRouter,
    TractFrameEvent,
    available_backends_for_stream,
    is_route_compatible,
)

__all__ = [
    "ALLOWED_ROUTES",
    "BackendId",
    "BasePhonemeBackend",
    "BasePhysicalBackend",
    "ChimeraBackendStats",
    "ChimeraWebSocketBackend",
    "DecoderStream",
    "FormantFallbackDriver",
    "HannCrossfadeBuffer",
    "IncompatibleRouteError",
    "KokoroMLXDriver",
    "NeuralPhonemeTTSBackend",
    "PhonemeBurst",
    "PhonemeBurstAssembler",
    "PhonemeEvent",
    "PhonemeTTSDriver",
    "PiperONNXDriver",
    "RouteConfig",
    "SynthesisRouter",
    "TractFrameEvent",
    "available_backends_for_stream",
    "dump_tract_via_chimera_cli",
    "is_route_compatible",
    "render_hybrid_via_chimera_cli",
    "render_ipa_via_chimera_cli",
    "render_tract_via_chimera_cli",
]
