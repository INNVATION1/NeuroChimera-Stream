"""Type-safe 2x2 routing gate between dual neural decoders and dual synthesis backends.

Capability Matrix:
  - (STREAM_A_PHONEME,      BACKEND_1_CHIMERA)    -> ALLOWED (Interface 1: IPA Gestural Queue)
  - (STREAM_A_PHONEME,      BACKEND_2_NEURAL_TTS) -> ALLOWED (Direct IPA TTS + CHIMERA visual sync)
  - (STREAM_B_ARTICULATORY, BACKEND_1_CHIMERA)    -> ALLOWED (Interface 2: 8D Continuous Tract)
  - (STREAM_B_ARTICULATORY, BACKEND_2_NEURAL_TTS) -> FORBIDDEN (raises IncompatibleRouteError)
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Protocol, runtime_checkable

from neurovocal.streaming.protocol_64b import (
    PacketFlags,
    encode_direct_tract_packet,
    encode_phoneme_packet,
)


class DecoderStream(str, Enum):
    """Active upstream neural decoding stream."""

    STREAM_A_PHONEME = "stream_a_phoneme"
    STREAM_B_ARTICULATORY = "stream_b_articulatory"


class BackendId(str, Enum):
    """Pluggable downstream speech synthesis backend."""

    BACKEND_1_CHIMERA = "backend_1_chimera"
    BACKEND_2_NEURAL_TTS = "backend_2_neural_tts"


class IncompatibleRouteError(RuntimeError):
    """Raised when attempting an illegal decoder-to-backend route or event dispatch."""


ALLOWED_ROUTES: frozenset[tuple[DecoderStream, BackendId]] = frozenset(
    {
        (DecoderStream.STREAM_A_PHONEME, BackendId.BACKEND_1_CHIMERA),
        (DecoderStream.STREAM_A_PHONEME, BackendId.BACKEND_2_NEURAL_TTS),
        (DecoderStream.STREAM_B_ARTICULATORY, BackendId.BACKEND_1_CHIMERA),
    }
)


def is_route_compatible(stream: DecoderStream, backend: BackendId) -> bool:
    """Return True iff (stream, backend) is permitted by the 2x2 capability matrix."""
    return (stream, backend) in ALLOWED_ROUTES


def available_backends_for_stream(stream: DecoderStream) -> tuple[BackendId, ...]:
    """Return ordered tuple of valid synthesis backends selectable for `stream`."""
    if stream == DecoderStream.STREAM_A_PHONEME:
        return (BackendId.BACKEND_1_CHIMERA, BackendId.BACKEND_2_NEURAL_TTS)
    if stream == DecoderStream.STREAM_B_ARTICULATORY:
        return (BackendId.BACKEND_1_CHIMERA,)
    raise ValueError(f"Unknown decoder stream: {stream!r}")


@dataclass(frozen=True, slots=True)
class PhonemeEvent:
    """Discrete IPA gesture emitted by Stream A (`CausalPhonemeCTCNet`)."""

    ipa_symbol: str
    arpabet_id: int
    duration_ms: int = 90
    confidence: float = 1.0
    pitch_hz: float = 0.0
    is_word_boundary: bool = False
    is_stressed: bool = False
    flush_queue: bool = False
    lsl_timestamp: float = 0.0
    dsp_infer_us: int = 0


@dataclass(frozen=True, slots=True)
class TractFrameEvent:
    """Continuous 50 Hz 8D physical vocal-tract frame emitted by Stream B."""

    tract_params: Sequence[float]
    vad_prob: float = 1.0
    lsl_timestamp: float = 0.0
    dsp_infer_us: int = 0
    hybrid_overlay: bool = False


@dataclass(frozen=True, slots=True)
class RouteConfig:
    """Validated runtime routing configuration."""

    stream: DecoderStream
    backend: BackendId
    chimera_visual_sync: bool = True
    av_sync_offset_ms: float = 40.0
    allow_hybrid_prosody: bool = False

    def __post_init__(self) -> None:
        if not is_route_compatible(self.stream, self.backend):
            raise IncompatibleRouteError(
                f"Illegal route ({self.stream.value} -> {self.backend.value}): "
                "Backend 2 (Neural Phoneme TTS) is strictly available only when "
                "Stream A (Phoneme Streaming Decoder) is active."
            )
        if self.av_sync_offset_ms < 0.0 or self.av_sync_offset_ms > 500.0:
            raise ValueError(f"av_sync_offset_ms out of [0, 500] range: {self.av_sync_offset_ms}")


@runtime_checkable
class BasePhysicalBackend(Protocol):
    """Contract for Backend 1 (CHIMERA Dual-API WebSocket / Wasm engine)."""

    async def send_nvcs_packet(self, packet_bytes: bytes) -> None:
        """Send a packed 64-byte NVCS binary frame to CHIMERA."""


@runtime_checkable
class BasePhonemeBackend(Protocol):
    """Contract for Backend 2 (Stream A exclusive direct-IPA Neural Phoneme TTS)."""

    async def push_phoneme_event(self, event: PhonemeEvent) -> None:
        """Ingest a Stream A IPA phoneme event into the burst assembler & synthesizer."""


class SynthesisRouter:
    """Stateful, hot-swappable 2x2 synthesis router with strict capability enforcement."""

    def __init__(
        self,
        config: RouteConfig,
        *,
        backend1_chimera: BasePhysicalBackend | None = None,
        backend2_phoneme_tts: BasePhonemeBackend | None = None,
    ) -> None:
        self._config = config
        self._backend1 = backend1_chimera
        self._backend2 = backend2_phoneme_tts
        self._seq_id: int = 0
        self._validate_attached_backends(config)

    @property
    def config(self) -> RouteConfig:
        return self._config

    @property
    def seq_id(self) -> int:
        return self._seq_id

    def _validate_attached_backends(self, cfg: RouteConfig) -> None:
        if cfg.backend == BackendId.BACKEND_1_CHIMERA and self._backend1 is None:
            raise ValueError("Backend 1 (CHIMERA) selected, but backend1_chimera is None.")
        if cfg.backend == BackendId.BACKEND_2_NEURAL_TTS and self._backend2 is None:
            raise ValueError(
                "Backend 2 (Neural Phoneme TTS) selected, but backend2_phoneme_tts is None."
            )

    def switch_route(self, new_config: RouteConfig) -> None:
        """Hot-switch active route after validating 2x2 compatibility and backend availability."""
        self._validate_attached_backends(new_config)
        self._config = new_config

    def _next_seq_id(self) -> int:
        cur = self._seq_id
        self._seq_id = (self._seq_id + 1) & 0xFFFF
        return cur

    async def dispatch_phoneme(self, event: PhonemeEvent) -> bytes | None:
        """Route a Stream A discrete IPA phoneme event to Backend 1 and/or Backend 2."""
        if self._config.stream != DecoderStream.STREAM_A_PHONEME:
            raise IncompatibleRouteError(
                f"Cannot dispatch PhonemeEvent while router is on {self._config.stream.value}."
            )

        flags = PacketFlags.NONE
        if event.flush_queue:
            flags |= PacketFlags.FLUSH_QUEUE
        if event.is_word_boundary or event.ipa_symbol == "SIL":
            flags |= PacketFlags.IS_WORD_BOUNDARY
        if event.is_stressed:
            flags |= PacketFlags.IS_STRESSED

        if self._config.backend == BackendId.BACKEND_1_CHIMERA:
            assert self._backend1 is not None
            pkt = encode_phoneme_packet(
                seq_id=self._next_seq_id(),
                lsl_timestamp=event.lsl_timestamp,
                send_monotonic_s=time.monotonic(),
                ipa_symbol=event.ipa_symbol,
                arpabet_id=event.arpabet_id,
                duration_ms=event.duration_ms,
                confidence=event.confidence,
                pitch_hz=event.pitch_hz,
                flags=flags,
                dsp_infer_us=event.dsp_infer_us,
            )
            await self._backend1.send_nvcs_packet(pkt)
            return pkt

        # Active route: (STREAM_A_PHONEME, BACKEND_2_NEURAL_TTS)
        assert self._backend2 is not None
        await self._backend2.push_phoneme_event(event)

        if self._config.chimera_visual_sync and self._backend1 is not None:
            visual_flags = flags | PacketFlags.CHIMERA_VISUAL_ONLY
            pkt = encode_phoneme_packet(
                seq_id=self._next_seq_id(),
                lsl_timestamp=event.lsl_timestamp,
                send_monotonic_s=time.monotonic(),
                ipa_symbol=event.ipa_symbol,
                arpabet_id=event.arpabet_id,
                duration_ms=event.duration_ms,
                confidence=event.confidence,
                pitch_hz=event.pitch_hz,
                flags=visual_flags,
                dsp_infer_us=event.dsp_infer_us,
            )
            if self._config.av_sync_offset_ms > 0.0:
                delay_s = self._config.av_sync_offset_ms / 1000.0
                asyncio.create_task(self._delayed_visual_mirror(pkt, delay_s))
            else:
                await self._backend1.send_nvcs_packet(pkt)
            return pkt

        return None

    async def _delayed_visual_mirror(self, pkt: bytes, delay_s: float) -> None:
        assert self._backend1 is not None
        await asyncio.sleep(delay_s)
        await self._backend1.send_nvcs_packet(pkt)

    async def dispatch_direct_tract(self, event: TractFrameEvent) -> bytes:
        """Route a Stream B 8D vocal-tract frame (or Mode C hybrid prosody overlay)."""
        if self._config.stream == DecoderStream.STREAM_B_ARTICULATORY:
            assert self._config.backend == BackendId.BACKEND_1_CHIMERA
            assert self._backend1 is not None
            pkt = encode_direct_tract_packet(
                seq_id=self._next_seq_id(),
                lsl_timestamp=event.lsl_timestamp,
                send_monotonic_s=time.monotonic(),
                tract_params=event.tract_params,
                vad_prob=event.vad_prob,
                hybrid_overlay=False,
                flags=PacketFlags.NONE,
                dsp_infer_us=event.dsp_infer_us,
            )
            await self._backend1.send_nvcs_packet(pkt)
            return pkt

        # Stream A is active: only permitted when hybrid prosody overlay is explicitly enabled
        if not (self._config.allow_hybrid_prosody and event.hybrid_overlay):
            raise IncompatibleRouteError(
                "Cannot dispatch DirectTractEvent on Stream A unless "
                "allow_hybrid_prosody=True and event.hybrid_overlay=True."
            )
        if self._backend1 is None:
            raise IncompatibleRouteError(
                "Hybrid prosody overlay requires Backend 1 (CHIMERA) instance."
            )

        flags = PacketFlags.NONE
        if self._config.backend == BackendId.BACKEND_2_NEURAL_TTS:
            flags |= PacketFlags.CHIMERA_VISUAL_ONLY

        pkt = encode_direct_tract_packet(
            seq_id=self._next_seq_id(),
            lsl_timestamp=event.lsl_timestamp,
            send_monotonic_s=time.monotonic(),
            tract_params=event.tract_params,
            vad_prob=event.vad_prob,
            hybrid_overlay=True,
            flags=flags,
            dsp_infer_us=event.dsp_infer_us,
        )
        await self._backend1.send_nvcs_packet(pkt)
        return pkt
