"""CI unit tests for M4 `DualStreamRuntime` hot-swapping & `Mode C Hybrid` (`0x01 + 0x03`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from neurovocal.config import StoragePaths
from neurovocal.decoders.stream_a_phoneme_ctc import (
    CausalPhonemeCTCConfig,
    CausalPhonemeCTCNet,
    StatefulONNXPhonemeDecoder,
    export_streaming_step_onnx,
)
from neurovocal.decoders.stream_b_vsmc_b2t import (
    StatefulONNXVSMCArticulatoryDecoder,
    VSMCCausalArticulatoryConfig,
    VSMCCausalArticulatoryNet,
    export_vsmc_stream_b_onnx,
)
from neurovocal.streaming.dual_stream_runtime import DualStreamRuntime, OperatingMode
from neurovocal.streaming.protocol_64b import MsgType, PacketFlags, decode_packet
from neurovocal.synthesizers import (
    BackendId,
    DecoderStream,
    FormantFallbackDriver,
    IncompatibleRouteError,
    NeuralPhonemeTTSBackend,
    PhonemeEvent,
    render_hybrid_via_chimera_cli,
    render_ipa_via_chimera_cli,
)


class _DummyChimeraBackend:
    def __init__(self) -> None:
        self.packets: list[bytes] = []

    async def send_nvcs_packet(self, packet_bytes: bytes) -> None:
        self.packets.append(packet_bytes)


@pytest.mark.asyncio
async def test_dual_stream_runtime_4_modes_hot_swap_and_illegal_route_block(
    tmp_path: Path,
) -> None:
    """Verify zero-restart hot-swapping across A1, A2, B1, Mode C & blocking Stream B -> B2."""
    torch.manual_seed(2026)
    net_a = CausalPhonemeCTCNet(
        CausalPhonemeCTCConfig(neural_dim=64, hidden_dim=48, num_layers=2, num_days=2)
    ).eval()
    # Force high confidence on phoneme class 2 ('AE') so StreamingCTCEmitter fires immediately
    with torch.no_grad():
        net_a.head.bias.fill_(-5.0)
        net_a.head.bias[2] = 6.0

    net_b = VSMCCausalArticulatoryNet(
        VSMCCausalArticulatoryConfig(
            neural_dim=64, conv_dim=32, hidden_dim=48, gru_layers=2, num_days=2
        )
    ).eval()

    onnx_a = export_streaming_step_onnx(net_a, tmp_path / "a.onnx")
    onnx_b = export_vsmc_stream_b_onnx(net_b, tmp_path / "b.onnx")

    dec_a = StatefulONNXPhonemeDecoder(onnx_a, day_idx=0)
    dec_b = StatefulONNXVSMCArticulatoryDecoder(onnx_b, day_idx=0, enable_schmitt_vad=False)
    b1 = _DummyChimeraBackend()
    b2 = NeuralPhonemeTTSBackend(driver=FormantFallbackDriver())

    rt = DualStreamRuntime(
        mode=OperatingMode.MODE_A1_PHONEME_CHIMERA,
        stream_a_decoder=dec_a,
        stream_b_decoder=dec_b,
        backend1_chimera=b1,
        backend2_phoneme_tts=b2,
        chimera_visual_sync=True,
        av_sync_offset_ms=0.0,
    )

    rng = np.random.default_rng(42)
    frames = rng.standard_normal((16, 64)).astype(np.float32)

    # 1. Mode A1: emits MSG_TYPE = 0x01 (visual_only = 0)
    for t in range(4):
        await rt.step_frame_512d(frames[t])
    assert any(decode_packet(p).msg_type == MsgType.PHONEME_GESTURE for p in b1.packets)
    assert all(not (decode_packet(p).flags & PacketFlags.CHIMERA_VISUAL_ONLY) for p in b1.packets)

    # 2. Hot-swap to Mode A2: Backend 2 TTS + Backend 1 visual-only mirror
    b1.packets.clear()
    rt.switch_mode(OperatingMode.MODE_A2_PHONEME_NEURAL_TTS)
    for t in range(4, 8):
        await rt.step_frame_512d(frames[t])
    await b2.push_phoneme_event(
        PhonemeEvent(ipa_symbol="SIL", arpabet_id=40, is_word_boundary=True)
    )
    assert any(bool(decode_packet(p).flags & PacketFlags.CHIMERA_VISUAL_ONLY) for p in b1.packets)
    assert b2.bursts_synthesized >= 1 and b2.flush().size > 0

    # 3. Hot-swap to Mode B1: emits MSG_TYPE = 0x02 every 20 ms frame
    b1.packets.clear()
    rt.switch_mode(OperatingMode.MODE_B1_CONTINUOUS_8D_CHIMERA)
    for t in range(8, 12):
        await rt.step_frame_512d(frames[t])
    assert len(b1.packets) == 4
    assert all(decode_packet(p).msg_type == MsgType.DIRECT_TRACT for p in b1.packets)

    # 4. Hot-swap to Mode C Hybrid: emits BOTH 0x01 supraglottal IPA AND 0x03 prosody overlay!
    b1.packets.clear()
    rt.switch_mode(OperatingMode.MODE_C_HYBRID_PROSODY_CHIMERA)
    for t in range(12, 16):
        await rt.step_frame_512d(frames[t])
    msg_types = {decode_packet(p).msg_type for p in b1.packets}
    assert MsgType.PHONEME_GESTURE in msg_types
    assert MsgType.HYBRID_PROSODY in msg_types

    # 5. Illegal route combinations MUST raise IncompatibleRouteError!
    with pytest.raises(IncompatibleRouteError):
        rt.switch_route_explicit(
            DecoderStream.STREAM_B_ARTICULATORY, BackendId.BACKEND_2_NEURAL_TTS
        )
    with pytest.raises(IncompatibleRouteError):
        rt.switch_route_explicit(
            DecoderStream.STREAM_A_PHONEME, BackendId.BACKEND_2_NEURAL_TTS, hybrid_prosody=True
        )


def test_chimera_hybrid_prosody_modulates_fundamental_frequency(tmp_path: Path) -> None:
    """Verify `chimera render hybrid` produces distinct waveforms for low vs high brain F0."""
    paths = StoragePaths.from_env()
    chimera_bin = paths.vendor_chimera / "target" / "release" / "chimera"
    if not chimera_bin.exists():
        pytest.skip("chimera release binary not built")

    ipa_tokens = ["ˈaɪ", "SIL", "ˈlaɪk", "SIL", "ˈɪt"]
    low_pros = np.column_stack([np.full(60, 0.45), np.full(60, 0.40)]).astype(np.float32)
    high_pros = np.column_stack([np.full(60, 0.92), np.full(60, 0.95)]).astype(np.float32)

    w_flat = render_ipa_via_chimera_cli(
        ipa_tokens,
        tmp_path / "flat.wav",
        chimera_bin=chimera_bin,
        chimera_repo_dir=paths.vendor_chimera,
    )
    w_low = render_hybrid_via_chimera_cli(
        ipa_tokens,
        low_pros,
        tmp_path / "hyb_low.wav",
        chimera_bin=chimera_bin,
        chimera_repo_dir=paths.vendor_chimera,
    )
    w_high = render_hybrid_via_chimera_cli(
        ipa_tokens,
        high_pros,
        tmp_path / "hyb_high.wav",
        chimera_bin=chimera_bin,
        chimera_repo_dir=paths.vendor_chimera,
    )
    assert w_flat.exists() and w_low.exists() and w_high.exists()
    b_low = w_low.read_bytes()
    b_high = w_high.read_bytes()
    assert len(b_low) > 48000 and b_low != b_high
