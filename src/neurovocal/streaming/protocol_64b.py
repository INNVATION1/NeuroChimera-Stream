"""Fixed 64-byte Little-Endian binary WebSocket protocol ('NVCS') codec.

Byte layout (64 bytes total, `<IBBHdd36sI`):
  - [0..3]   magic            : uint32 = 0x4E564353 ("NVCS")
  - [4]      msg_type         : uint8  (0x01=Phoneme, 0x02=DirectTract, 0x03=HybridProsody)
  - [5]      flags            : uint8  bitmask (PacketFlags)
  - [6..7]   seq_id_lo        : uint16 wrapping sequence counter
  - [8..15]  lsl_timestamp    : float64 neural sample timestamp (s)
  - [16..23] send_monotonic_s : float64 monotonic clock before IPC send (s)
  - [24..59] payload          : 36-byte union (PhonemeGesturePayload | DirectTractPayload)
  - [60..63] dsp_infer_us     : uint32 Python DSP + decoder latency (us)
"""

from __future__ import annotations

import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum, IntFlag

PACKET_MAGIC: int = 0x4E564353
PACKET_SIZE_BYTES: int = 64
PAYLOAD_SIZE_BYTES: int = 36
NUM_TRACT_PARAMS: int = 8

DURATION_MIN_MS: int = 45
DURATION_MAX_MS: int = 280

TRACT_PARAM_NAMES: tuple[str, ...] = (
    "tongue_x",
    "tongue_y",
    "tongue_tip",
    "jaw_open",
    "lip_aperture",
    "velum",
    "lung_pressure",
    "vocal_fold_tension",
)

_ENVELOPE_STRUCT = struct.Struct("<IBBHdd36sI")
_PHONEME_PAYLOAD_STRUCT = struct.Struct("<8sHHff16s")
_TRACT_PAYLOAD_STRUCT = struct.Struct("<8ff")

assert _ENVELOPE_STRUCT.size == PACKET_SIZE_BYTES
assert _PHONEME_PAYLOAD_STRUCT.size == PAYLOAD_SIZE_BYTES
assert _TRACT_PAYLOAD_STRUCT.size == PAYLOAD_SIZE_BYTES


class ProtocolError(ValueError):
    """Raised when a binary NVCS frame is malformed or violates invariants."""


class MsgType(IntEnum):
    """Discriminator for the 36-byte payload union."""

    PHONEME_GESTURE = 0x01
    DIRECT_TRACT = 0x02
    HYBRID_PROSODY = 0x03


class PacketFlags(IntFlag):
    """Bitfield flags controlling queue management, prosody, and visual-only sync."""

    NONE = 0
    FLUSH_QUEUE = 1 << 0
    IS_WORD_BOUNDARY = 1 << 1
    IS_STRESSED = 1 << 2
    CHIMERA_VISUAL_ONLY = 1 << 3


def _clamp_unit(value: float) -> float:
    """Sanitize NaN/Inf to 0.0 and clamp a floating-point parameter into [0.0, 1.0]."""
    if not math.isfinite(value):
        return 0.0
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return float(value)


def _clamp_int(value: int, low: int, high: int) -> int:
    if value < low:
        return low
    if value > high:
        return high
    return int(value)


@dataclass(frozen=True, slots=True)
class PhonemeGesturePayload:
    """Payload A (`msg_type == 0x01`): Stream A discrete IPA gesture event."""

    ipa_symbol: str
    arpabet_id: int
    duration_ms: int
    confidence: float = 1.0
    pitch_hz: float = 0.0

    def to_bytes(self) -> bytes:
        raw_ipa = self.ipa_symbol.encode("utf-8")
        if len(raw_ipa) > 8:
            raise ProtocolError(
                f"IPA symbol {self.ipa_symbol!r} encodes to {len(raw_ipa)} UTF-8 bytes (max 8)."
            )
        if not (0 <= self.arpabet_id <= 65535):
            raise ProtocolError(f"arpabet_id out of uint16 range: {self.arpabet_id}")
        ipa_padded = raw_ipa.ljust(8, b"\x00")
        dur_clamped = _clamp_int(self.duration_ms, DURATION_MIN_MS, DURATION_MAX_MS)
        conf_clamped = _clamp_unit(self.confidence)
        is_valid_pitch = math.isfinite(self.pitch_hz) and self.pitch_hz > 0.0
        pitch_clean = float(self.pitch_hz) if is_valid_pitch else 0.0
        return _PHONEME_PAYLOAD_STRUCT.pack(
            ipa_padded,
            self.arpabet_id,
            dur_clamped,
            conf_clamped,
            pitch_clean,
            b"\x00" * 16,
        )

    @classmethod
    def from_bytes(cls, buf: bytes) -> PhonemeGesturePayload:
        if len(buf) != PAYLOAD_SIZE_BYTES:
            raise ProtocolError(f"Expected 36-byte phoneme payload, got {len(buf)}.")
        ipa_raw, arpabet_id, duration_ms, confidence, pitch_hz, _ = (
            _PHONEME_PAYLOAD_STRUCT.unpack(buf)
        )
        ipa_symbol = ipa_raw.split(b"\x00", 1)[0].decode("utf-8")
        return cls(
            ipa_symbol=ipa_symbol,
            arpabet_id=int(arpabet_id),
            duration_ms=int(duration_ms),
            confidence=float(confidence),
            pitch_hz=float(pitch_hz),
        )


@dataclass(frozen=True, slots=True)
class DirectTractPayload:
    """Payload B (`msg_type == 0x02 | 0x03`): Stream B 8D physical vocal-tract state."""

    tract_params: tuple[float, float, float, float, float, float, float, float]
    vad_prob: float = 1.0

    @classmethod
    def from_sequence(cls, params: Sequence[float], vad_prob: float = 1.0) -> DirectTractPayload:
        if len(params) != NUM_TRACT_PARAMS:
            raise ProtocolError(f"Expected {NUM_TRACT_PARAMS} tract params, got {len(params)}.")
        cleaned = tuple(_clamp_unit(float(v)) for v in params)
        assert len(cleaned) == 8
        return cls(
            tract_params=(
                cleaned[0],
                cleaned[1],
                cleaned[2],
                cleaned[3],
                cleaned[4],
                cleaned[5],
                cleaned[6],
                cleaned[7],
            ),
            vad_prob=_clamp_unit(vad_prob),
        )

    def to_bytes(self) -> bytes:
        clamped = tuple(_clamp_unit(v) for v in self.tract_params)
        return _TRACT_PAYLOAD_STRUCT.pack(*clamped, _clamp_unit(self.vad_prob))

    @classmethod
    def from_bytes(cls, buf: bytes) -> DirectTractPayload:
        if len(buf) != PAYLOAD_SIZE_BYTES:
            raise ProtocolError(f"Expected 36-byte tract payload, got {len(buf)}.")
        unpacked = _TRACT_PAYLOAD_STRUCT.unpack(buf)
        return cls(
            tract_params=(
                float(unpacked[0]),
                float(unpacked[1]),
                float(unpacked[2]),
                float(unpacked[3]),
                float(unpacked[4]),
                float(unpacked[5]),
                float(unpacked[6]),
                float(unpacked[7]),
            ),
            vad_prob=float(unpacked[8]),
        )


@dataclass(frozen=True, slots=True)
class NVCSPacket:
    """Decoded 64-byte NVCS frame."""

    msg_type: MsgType
    flags: PacketFlags
    seq_id_lo: int
    lsl_timestamp: float
    send_monotonic_s: float
    payload: PhonemeGesturePayload | DirectTractPayload
    dsp_infer_us: int

    def to_bytes(self) -> bytes:
        return _ENVELOPE_STRUCT.pack(
            PACKET_MAGIC,
            int(self.msg_type),
            int(self.flags) & 0xFF,
            int(self.seq_id_lo) & 0xFFFF,
            float(self.lsl_timestamp),
            float(self.send_monotonic_s),
            self.payload.to_bytes(),
            _clamp_int(self.dsp_infer_us, 0, 0xFFFFFFFF),
        )


def encode_phoneme_packet(
    *,
    seq_id: int,
    lsl_timestamp: float,
    send_monotonic_s: float,
    ipa_symbol: str,
    arpabet_id: int,
    duration_ms: int = 90,
    confidence: float = 1.0,
    pitch_hz: float = 0.0,
    flags: PacketFlags = PacketFlags.NONE,
    dsp_infer_us: int = 0,
) -> bytes:
    """Pack a Stream A discrete IPA phoneme frame into a 64-byte Little-Endian buffer."""
    payload = PhonemeGesturePayload(
        ipa_symbol=ipa_symbol,
        arpabet_id=arpabet_id,
        duration_ms=duration_ms,
        confidence=confidence,
        pitch_hz=pitch_hz,
    )
    pkt = NVCSPacket(
        msg_type=MsgType.PHONEME_GESTURE,
        flags=flags,
        seq_id_lo=seq_id & 0xFFFF,
        lsl_timestamp=lsl_timestamp,
        send_monotonic_s=send_monotonic_s,
        payload=payload,
        dsp_infer_us=dsp_infer_us,
    )
    return pkt.to_bytes()


def encode_direct_tract_packet(
    *,
    seq_id: int,
    lsl_timestamp: float,
    send_monotonic_s: float,
    tract_params: Sequence[float],
    vad_prob: float = 1.0,
    hybrid_overlay: bool = False,
    flags: PacketFlags = PacketFlags.NONE,
    dsp_infer_us: int = 0,
) -> bytes:
    """Pack a Stream B (or Mode C hybrid) 8D vocal-tract frame into 64 bytes."""
    payload = DirectTractPayload.from_sequence(tract_params, vad_prob=vad_prob)
    pkt = NVCSPacket(
        msg_type=MsgType.HYBRID_PROSODY if hybrid_overlay else MsgType.DIRECT_TRACT,
        flags=flags,
        seq_id_lo=seq_id & 0xFFFF,
        lsl_timestamp=lsl_timestamp,
        send_monotonic_s=send_monotonic_s,
        payload=payload,
        dsp_infer_us=dsp_infer_us,
    )
    return pkt.to_bytes()


def decode_packet(buf: bytes | bytearray | memoryview) -> NVCSPacket:
    """Unpack and validate a 64-byte Little-Endian NVCS frame."""
    raw = bytes(buf)
    if len(raw) != PACKET_SIZE_BYTES:
        raise ProtocolError(f"Expected {PACKET_SIZE_BYTES}-byte NVCS packet, got {len(raw)} bytes.")
    magic, msg_type_raw, flags_raw, seq_id_lo, lsl_ts, send_mono, payload_bytes, dsp_us = (
        _ENVELOPE_STRUCT.unpack(raw)
    )
    if magic != PACKET_MAGIC:
        raise ProtocolError(f"Invalid NVCS magic: 0x{magic:08X} != 0x{PACKET_MAGIC:08X}.")
    try:
        msg_type = MsgType(msg_type_raw)
    except ValueError as exc:
        raise ProtocolError(f"Unsupported NVCS msg_type: 0x{msg_type_raw:02X}.") from exc

    flags = PacketFlags(flags_raw)
    payload: PhonemeGesturePayload | DirectTractPayload
    if msg_type == MsgType.PHONEME_GESTURE:
        payload = PhonemeGesturePayload.from_bytes(payload_bytes)
    else:
        payload = DirectTractPayload.from_bytes(payload_bytes)

    return NVCSPacket(
        msg_type=msg_type,
        flags=flags,
        seq_id_lo=int(seq_id_lo),
        lsl_timestamp=float(lsl_ts),
        send_monotonic_s=float(send_mono),
        payload=payload,
        dsp_infer_us=int(dsp_us),
    )
