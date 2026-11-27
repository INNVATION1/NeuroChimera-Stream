"""Real-time low-latency streaming protocol and runtime components."""

from __future__ import annotations

from neurovocal.streaming.protocol_64b import (
    PACKET_MAGIC,
    PACKET_SIZE_BYTES,
    TRACT_PARAM_NAMES,
    DirectTractPayload,
    MsgType,
    NVCSPacket,
    PacketFlags,
    PhonemeGesturePayload,
    ProtocolError,
    decode_packet,
    encode_direct_tract_packet,
    encode_phoneme_packet,
)

__all__ = [
    "DirectTractPayload",
    "MsgType",
    "NVCSPacket",
    "PACKET_MAGIC",
    "PACKET_SIZE_BYTES",
    "PacketFlags",
    "PhonemeGesturePayload",
    "ProtocolError",
    "TRACT_PARAM_NAMES",
    "decode_packet",
    "encode_direct_tract_packet",
    "encode_phoneme_packet",
]
