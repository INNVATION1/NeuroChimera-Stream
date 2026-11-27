"""Unit and integration tests for 64-byte NVCS protocol, 2x2 routing gate, and dual backends."""

from __future__ import annotations

import struct

import numpy as np
import pytest
import websockets

from neurovocal.articulatory_bridge.phoneme_map import ARPABET_TO_ID, arpabet_to_ipa
from neurovocal.streaming.protocol_64b import (
    DURATION_MAX_MS,
    DURATION_MIN_MS,
    PACKET_MAGIC,
    PACKET_SIZE_BYTES,
    DirectTractPayload,
    MsgType,
    PacketFlags,
    PhonemeGesturePayload,
    ProtocolError,
    decode_packet,
    encode_direct_tract_packet,
    encode_phoneme_packet,
)
from neurovocal.synthesizers import (
    BackendId,
    ChimeraWebSocketBackend,
    DecoderStream,
    FormantFallbackDriver,
    HannCrossfadeBuffer,
    IncompatibleRouteError,
    NeuralPhonemeTTSBackend,
    PhonemeBurstAssembler,
    PhonemeEvent,
    RouteConfig,
    SynthesisRouter,
    TractFrameEvent,
    available_backends_for_stream,
    is_route_compatible,
)


def test_protocol_64b_exact_byte_offsets_phoneme() -> None:
    """Verify byte-level Little-Endian offsets match the TypeScript DataView parser."""
    pkt = encode_phoneme_packet(
        seq_id=0x12345,
        lsl_timestamp=1024.5,
        send_monotonic_s=2048.25,
        ipa_symbol="tʃ",
        arpabet_id=ARPABET_TO_ID["CH"],
        duration_ms=110,
        confidence=0.92,
        pitch_hz=145.0,
        flags=PacketFlags.IS_STRESSED | PacketFlags.CHIMERA_VISUAL_ONLY,
        dsp_infer_us=850,
    )
    assert len(pkt) == PACKET_SIZE_BYTES == 64

    # Verify exact offsets expected by neuroBridge.ts DataView
    assert struct.unpack_from("<I", pkt, 0)[0] == PACKET_MAGIC
    assert pkt[4] == int(MsgType.PHONEME_GESTURE)
    assert pkt[5] == int(PacketFlags.IS_STRESSED | PacketFlags.CHIMERA_VISUAL_ONLY)
    assert struct.unpack_from("<H", pkt, 6)[0] == (0x12345 & 0xFFFF)
    assert struct.unpack_from("<d", pkt, 8)[0] == pytest.approx(1024.5)
    assert struct.unpack_from("<d", pkt, 16)[0] == pytest.approx(2048.25)
    assert struct.unpack_from("<H", pkt, 32)[0] == ARPABET_TO_ID["CH"]
    assert struct.unpack_from("<H", pkt, 34)[0] == 110
    assert struct.unpack_from("<f", pkt, 36)[0] == pytest.approx(0.92, rel=1e-5)
    assert struct.unpack_from("<f", pkt, 40)[0] == pytest.approx(145.0, rel=1e-5)
    assert struct.unpack_from("<I", pkt, 60)[0] == 850

    decoded = decode_packet(pkt)
    assert decoded.msg_type == MsgType.PHONEME_GESTURE
    assert isinstance(decoded.payload, PhonemeGesturePayload)
    assert decoded.payload.ipa_symbol == "tʃ"
    assert decoded.payload.duration_ms == 110


def test_protocol_64b_clamping_and_validation() -> None:
    """Verify out-of-range durations, NaNs, bad magic, and oversized UTF-8 are handled."""
    pkt_short = encode_phoneme_packet(
        seq_id=1,
        lsl_timestamp=1.0,
        send_monotonic_s=1.0,
        ipa_symbol="ɑ",
        arpabet_id=0,
        duration_ms=5,
    )
    dec_short = decode_packet(pkt_short)
    assert isinstance(dec_short.payload, PhonemeGesturePayload)
    assert dec_short.payload.duration_ms == DURATION_MIN_MS

    pkt_long = encode_phoneme_packet(
        seq_id=2,
        lsl_timestamp=1.0,
        send_monotonic_s=1.0,
        ipa_symbol="i",
        arpabet_id=17,
        duration_ms=999,
    )
    dec_long = decode_packet(pkt_long)
    assert isinstance(dec_long.payload, PhonemeGesturePayload)
    assert dec_long.payload.duration_ms == DURATION_MAX_MS

    # NaN / out-of-bounds tract params sanitize into [0, 1]
    pkt_tract = encode_direct_tract_packet(
        seq_id=3,
        lsl_timestamp=2.0,
        send_monotonic_s=2.0,
        tract_params=[-0.5, 1.8, float("nan"), float("inf"), 0.2, 0.3, 0.7, 0.5],
        vad_prob=1.5,
    )
    dec_tract = decode_packet(pkt_tract)
    assert dec_tract.msg_type == MsgType.DIRECT_TRACT
    assert isinstance(dec_tract.payload, DirectTractPayload)
    assert dec_tract.payload.tract_params[:4] == (0.0, 1.0, 0.0, 0.0)
    assert dec_tract.payload.vad_prob == 1.0

    with pytest.raises(ProtocolError):
        decode_packet(b"\x00" * 64)
    with pytest.raises(ProtocolError):
        decode_packet(b"short")
    with pytest.raises(ProtocolError):
        encode_phoneme_packet(
            seq_id=1,
            lsl_timestamp=0.0,
            send_monotonic_s=0.0,
            ipa_symbol="ʃʃʃʃʃ",  # 10 UTF-8 bytes > 8
            arpabet_id=0,
        )


def test_2x2_capability_matrix_and_strict_gate() -> None:
    """Assert Backend 2 is strictly restricted to Stream A and blocked on Stream B."""
    assert is_route_compatible(DecoderStream.STREAM_A_PHONEME, BackendId.BACKEND_1_CHIMERA)
    assert is_route_compatible(DecoderStream.STREAM_A_PHONEME, BackendId.BACKEND_2_NEURAL_TTS)
    assert is_route_compatible(DecoderStream.STREAM_B_ARTICULATORY, BackendId.BACKEND_1_CHIMERA)
    assert not is_route_compatible(
        DecoderStream.STREAM_B_ARTICULATORY, BackendId.BACKEND_2_NEURAL_TTS
    )

    assert available_backends_for_stream(DecoderStream.STREAM_A_PHONEME) == (
        BackendId.BACKEND_1_CHIMERA,
        BackendId.BACKEND_2_NEURAL_TTS,
    )
    assert available_backends_for_stream(DecoderStream.STREAM_B_ARTICULATORY) == (
        BackendId.BACKEND_1_CHIMERA,
    )

    with pytest.raises(IncompatibleRouteError):
        RouteConfig(
            stream=DecoderStream.STREAM_B_ARTICULATORY,
            backend=BackendId.BACKEND_2_NEURAL_TTS,
        )


@pytest.mark.asyncio
async def test_router_dual_backend_switching_and_visual_only_mirror() -> None:
    """Verify live hot-switching between Backend 1 and Backend 2 + CHIMERA visual-only sync."""
    b1 = ChimeraWebSocketBackend()
    b1.set_record_history(True)
    b2 = NeuralPhonemeTTSBackend(driver=FormantFallbackDriver(), crossfade_ms=15.0)

    router = SynthesisRouter(
        RouteConfig(
            stream=DecoderStream.STREAM_A_PHONEME,
            backend=BackendId.BACKEND_1_CHIMERA,
        ),
        backend1_chimera=b1,
        backend2_phoneme_tts=b2,
    )

    # 1. Stream A -> Backend 1 (full physical audio, CHIMERA_VISUAL_ONLY = 0)
    ev_h = PhonemeEvent(ipa_symbol=arpabet_to_ipa("HH"), arpabet_id=ARPABET_TO_ID["HH"])
    pkt1 = await router.dispatch_phoneme(ev_h)
    assert pkt1 is not None
    dec1 = decode_packet(pkt1)
    assert not (dec1.flags & PacketFlags.CHIMERA_VISUAL_ONLY)
    assert b2.bursts_synthesized == 0

    # 2. Hot-switch to Stream A -> Backend 2 with immediate visual mirror (offset=0 ms)
    router.switch_route(
        RouteConfig(
            stream=DecoderStream.STREAM_A_PHONEME,
            backend=BackendId.BACKEND_2_NEURAL_TTS,
            chimera_visual_sync=True,
            av_sync_offset_ms=0.0,
        )
    )
    for arpa in ("EH1", "L", "OW1", "SIL"):
        ipa = arpabet_to_ipa(arpa)
        await router.dispatch_phoneme(
            PhonemeEvent(
                ipa_symbol=ipa,
                arpabet_id=ARPABET_TO_ID[arpa.rstrip("012")],
                is_stressed=arpa.endswith("1"),
            )
        )

    audio = b2.flush()
    assert b2.bursts_synthesized == 1
    assert audio.size > 2000
    assert b1.stats.visual_only_frames == 4

    # 3. Stream B -> Backend 1 works; Stream A PhonemeEvent on Stream B is rejected
    router.switch_route(
        RouteConfig(
            stream=DecoderStream.STREAM_B_ARTICULATORY,
            backend=BackendId.BACKEND_1_CHIMERA,
        )
    )
    tract_pkt = await router.dispatch_direct_tract(
        TractFrameEvent(tract_params=[0.5, 0.6, 0.3, 0.4, 0.5, 0.02, 0.7, 0.5], vad_prob=0.9)
    )
    assert decode_packet(tract_pkt).msg_type == MsgType.DIRECT_TRACT

    with pytest.raises(IncompatibleRouteError):
        await router.dispatch_phoneme(ev_h)


def test_burst_assembler_and_hann_crossfade_continuity() -> None:
    """Verify max-cap/timeout/SIL burst triggers and smooth partition-of-unity crossfading."""
    asm = PhonemeBurstAssembler(max_phonemes_per_burst=3, timeout_s=0.220)
    e = PhonemeEvent(ipa_symbol="ɑ", arpabet_id=0)
    assert asm.push(e, now_s=1.00) == []
    assert asm.push(e, now_s=1.05) == []
    bursts_cap = asm.push(e, now_s=1.10)
    assert len(bursts_cap) == 1
    assert bursts_cap[0].trigger_reason == "max_cap"

    # Timeout trigger
    assert asm.push(e, now_s=2.00) == []
    stale = asm.flush_if_stale(now_s=2.30)
    assert stale is not None
    assert stale.trigger_reason == "timeout"

    # Partition-of-unity check: two constant-1.0 DC chunks crossfaded must equal 1.0 everywhere!
    xf = HannCrossfadeBuffer(sample_rate=24000, crossfade_ms=15.0)
    ones = np.ones(2400, dtype=np.float32)
    xf.append_chunk(ones)
    xf.append_chunk(ones)
    stitched = xf.drain_all()
    expected_len = 2400 + 2400 - xf.crossfade_samples
    assert stitched.size == expected_len
    np.testing.assert_allclose(stitched, 1.0, atol=1e-6)


@pytest.mark.asyncio
async def test_live_websocket_loopback_binary_delivery() -> None:
    """Verify real TCP_NODELAY loopback WebSocket transmits 64B frames intact."""
    server = ChimeraWebSocketBackend(host="127.0.0.1", port=0)
    await server.start()
    try:
        uri = f"ws://127.0.0.1:{server.port}"
        async with websockets.connect(uri, proxy=None) as client:
            pkt_out = encode_phoneme_packet(
                seq_id=7,
                lsl_timestamp=12.34,
                send_monotonic_s=56.78,
                ipa_symbol="ʃ",
                arpabet_id=ARPABET_TO_ID["SH"],
                duration_ms=95,
            )
            await server.send_nvcs_packet(pkt_out)
            received = await client.recv()
            assert isinstance(received, bytes)
            assert received == pkt_out
    finally:
        await server.stop()
