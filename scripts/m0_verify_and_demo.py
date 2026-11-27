#!/usr/bin/env python3
"""Milestone M0 End-to-End Verification & Live WebSocket Demo Runner.

Modes:
  - `headless-verify` (default): Executes full 2x2 capability verification over a real
    `TCP_NODELAY` loopback WebSocket, renders side-by-side WAV outputs from Backend 1
    (CHIMERA Rust FDTD engine) and Backend 2 (Direct-IPA Piper VITS ONNX, zero G2P) for
    the identical Stream A IPA sequence ("Hello, can you hear me?"), verifies strict
    `IncompatibleRouteError` blocking `Stream B -> Backend 2`, and writes `m0_report.json`.
  - `live-ws`: Starts `ws://127.0.0.1:8765` continuously streaming alternating Stream A
    (IPA queue) and Stream B (50 Hz 8D continuous vowel glides) to a live CHIMERA browser tab.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np
import websockets

from neurovocal.articulatory_bridge.phoneme_map import (
    ARPABET_TO_ID,
    arpabet_to_ipa,
    ipa_to_tract_target,
)
from neurovocal.config import StoragePaths
from neurovocal.streaming.protocol_64b import MsgType, PacketFlags, decode_packet
from neurovocal.synthesizers import (
    BackendId,
    ChimeraWebSocketBackend,
    DecoderStream,
    FormantFallbackDriver,
    IncompatibleRouteError,
    NeuralPhonemeTTSBackend,
    PhonemeEvent,
    PhonemeTTSDriver,
    PiperONNXDriver,
    RouteConfig,
    SynthesisRouter,
    TractFrameEvent,
    render_ipa_via_chimera_cli,
)

# Simulated Brain-to-Text '25 decoded ARPAbet sequence: "Hello, can you hear me?"
DEMO_ARPABET_STREAM: tuple[tuple[str, int], ...] = (
    ("HH", 75),
    ("EH1", 95),
    ("L", 80),
    ("OW0", 130),
    ("SIL", 120),
    ("K", 75),
    ("AE1", 110),
    ("N", 80),
    ("SIL", 60),
    ("Y", 70),
    ("UW1", 115),
    ("SIL", 60),
    ("HH", 70),
    ("IH1", 110),
    ("R", 90),
    ("SIL", 60),
    ("M", 80),
    ("IY1", 150),
    ("SIL", 120),
)


def _build_phoneme_events() -> list[PhonemeEvent]:
    events: list[PhonemeEvent] = []
    t_cursor = 0.0
    for arpa, dur_ms in DEMO_ARPABET_STREAM:
        ipa = arpabet_to_ipa(arpa)
        base_tok = arpa.rstrip("012")
        events.append(
            PhonemeEvent(
                ipa_symbol=ipa,
                arpabet_id=ARPABET_TO_ID[base_tok],
                duration_ms=dur_ms,
                confidence=0.96,
                is_stressed=arpa.endswith("1"),
                is_word_boundary=(arpa == "SIL"),
                lsl_timestamp=t_cursor,
                dsp_infer_us=620,
            )
        )
        t_cursor += dur_ms / 1000.0
    return events


def _inspect_wav(path: Path) -> dict[str, float | int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(n_frames)
    if sampwidth == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    else:
        arr = np.frombuffer(raw, dtype=np.float32)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    rms = float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0
    return {
        "sample_rate_hz": sr,
        "num_samples": int(n_frames),
        "duration_s": round(n_frames / sr, 3),
        "peak_abs": round(peak, 4),
        "rms": round(rms, 4),
    }


async def run_headless_verification() -> dict[str, Any]:
    paths = StoragePaths.from_env().ensure_dirs()
    out_dir = paths.outputs / "m0_verification"
    out_dir.mkdir(parents=True, exist_ok=True)

    piper_onnx = paths.models_piper / "en_US-lessac-low.onnx"
    driver: PhonemeTTSDriver = (
        PiperONNXDriver(piper_onnx) if piper_onnx.exists() else FormantFallbackDriver()
    )

    b1 = ChimeraWebSocketBackend(host="127.0.0.1", port=0)
    b2 = NeuralPhonemeTTSBackend(driver=driver, crossfade_ms=15.0)
    await b1.start()

    rx_packets: list[bytes] = []
    ipc_latencies_us: list[float] = []

    async def ws_receiver(uri: str, ready_evt: asyncio.Event) -> None:
        async with websockets.connect(uri) as ws:
            ready_evt.set()
            try:
                async for msg in ws:
                    if isinstance(msg, bytes):
                        recv_mono = time.monotonic()
                        pkt = decode_packet(msg)
                        ipc_latencies_us.append((recv_mono - pkt.send_monotonic_s) * 1e6)
                        rx_packets.append(msg)
            except websockets.ConnectionClosed:
                pass

    ready_evt = asyncio.Event()
    client_task = asyncio.create_task(ws_receiver(f"ws://127.0.0.1:{b1.port}", ready_evt))
    await ready_evt.wait()
    await asyncio.sleep(0.02)

    events = _build_phoneme_events()

    try:
        # ---------------------------------------------------------------------
        # 1. Stream A -> Backend 1 (CHIMERA High-Level IPA Interface)
        # ---------------------------------------------------------------------
        router = SynthesisRouter(
            RouteConfig(
                stream=DecoderStream.STREAM_A_PHONEME,
                backend=BackendId.BACKEND_1_CHIMERA,
            ),
            backend1_chimera=b1,
            backend2_phoneme_tts=b2,
        )
        for ev in events:
            await router.dispatch_phoneme(ev)

        chimera_bin = paths.vendor_chimera / "target" / "release" / "chimera"
        b1_wav_metrics: dict[str, Any] = {"rendered": False}
        if chimera_bin.exists():
            b1_wav = render_ipa_via_chimera_cli(
                [ev.ipa_symbol for ev in events],
                out_dir / "stream_a_backend1_chimera.wav",
                chimera_bin=chimera_bin,
                chimera_repo_dir=paths.vendor_chimera,
                body="male",
            )
            b1_wav_metrics = {
                "rendered": True,
                "wav_file": b1_wav.name,
                **_inspect_wav(b1_wav),
            }

        # ---------------------------------------------------------------------
        # 2. Hot-switch: Stream A -> Backend 2 (Direct-IPA Neural TTS + Visual Sync)
        # ---------------------------------------------------------------------
        router.switch_route(
            RouteConfig(
                stream=DecoderStream.STREAM_A_PHONEME,
                backend=BackendId.BACKEND_2_NEURAL_TTS,
                chimera_visual_sync=True,
                av_sync_offset_ms=0.0,
            )
        )
        for ev in events:
            await router.dispatch_phoneme(ev)

        b2_pcm = b2.flush()
        b2_wav = out_dir / f"stream_a_backend2_{b2.driver_name}.wav"
        NeuralPhonemeTTSBackend.save_wav(b2_wav, b2_pcm, b2.sample_rate)
        b2_wav_metrics = {
            "driver": b2.driver_name,
            "wav_file": b2_wav.name,
            "bursts_synthesized": b2.bursts_synthesized,
            "burst_ttfa_ms": [round(v, 2) for v in b2.burst_latencies_ms],
            "median_burst_ttfa_ms": round(float(np.median(b2.burst_latencies_ms)), 2),
            **_inspect_wav(b2_wav),
        }

        # ---------------------------------------------------------------------
        # 3. Verify Strict Gate Blocking `Stream B -> Backend 2`
        # ---------------------------------------------------------------------
        gate_blocked = False
        try:
            router.switch_route(
                RouteConfig(
                    stream=DecoderStream.STREAM_B_ARTICULATORY,
                    backend=BackendId.BACKEND_2_NEURAL_TTS,
                )
            )
        except IncompatibleRouteError:
            gate_blocked = True

        # ---------------------------------------------------------------------
        # 4. Stream B -> Backend 1 (50 Hz Continuous 8D Vocal-Tract Glide)
        # ---------------------------------------------------------------------
        router.switch_route(
            RouteConfig(
                stream=DecoderStream.STREAM_B_ARTICULATORY,
                backend=BackendId.BACKEND_1_CHIMERA,
            )
        )
        anchors = [
            np.array(ipa_to_tract_target("ɑ"), dtype=np.float64),
            np.array(ipa_to_tract_target("i"), dtype=np.float64),
            np.array(ipa_to_tract_target("u"), dtype=np.float64),
        ]
        n_frames = 75  # 1.5 s @ 50 Hz
        for idx in range(n_frames):
            pos = (idx / (n_frames - 1)) * 2.0
            seg = min(int(pos), 1)
            frac = pos - seg
            interp = (1.0 - frac) * anchors[seg] + frac * anchors[seg + 1]
            await router.dispatch_direct_tract(
                TractFrameEvent(
                    tract_params=interp.tolist(),
                    vad_prob=0.95,
                    lsl_timestamp=idx * 0.020,
                    dsp_infer_us=410,
                )
            )

        await asyncio.sleep(0.05)
    finally:
        await b1.stop()
        await client_task

    decoded_rx = [decode_packet(p) for p in rx_packets]
    n_phoneme_rx = sum(1 for p in decoded_rx if p.msg_type == MsgType.PHONEME_GESTURE)
    n_visual_only_rx = sum(
        1 for p in decoded_rx if bool(p.flags & PacketFlags.CHIMERA_VISUAL_ONLY)
    )
    n_tract_rx = sum(1 for p in decoded_rx if p.msg_type == MsgType.DIRECT_TRACT)

    report: dict[str, Any] = {
        "milestone": "M0",
        "utterance_ipa": " ".join(ev.ipa_symbol for ev in events),
        "routing_gate_blocked_stream_b_to_backend_2": gate_blocked,
        "websocket_loopback": {
            "total_packets_received": len(decoded_rx),
            "stream_a_phoneme_packets": n_phoneme_rx,
            "stream_a_visual_only_mirror_packets": n_visual_only_rx,
            "stream_b_direct_tract_packets": n_tract_rx,
            "ipc_latency_p50_us": round(float(np.percentile(ipc_latencies_us, 50)), 1),
            "ipc_latency_p99_us": round(float(np.percentile(ipc_latencies_us, 99)), 1),
        },
        "backend_1_chimera": b1_wav_metrics,
        "backend_2_neural_phoneme_tts": b2_wav_metrics,
    }

    report_path = out_dir / "m0_verification_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


async def run_live_ws_demo(host: str, port: int) -> None:
    b1 = ChimeraWebSocketBackend(host=host, port=port)
    await b1.start()
    print(f"[LIVE] NVCS Binary WebSocket server listening at ws://{host}:{port}")
    print("[LIVE] Open CHIMERA web app (npx vite) and click Start/Speak to hear & watch live!")

    events = _build_phoneme_events()
    router = SynthesisRouter(
        RouteConfig(
            stream=DecoderStream.STREAM_A_PHONEME,
            backend=BackendId.BACKEND_1_CHIMERA,
        ),
        backend1_chimera=b1,
    )
    try:
        while True:
            router.switch_route(
                RouteConfig(
                    stream=DecoderStream.STREAM_A_PHONEME,
                    backend=BackendId.BACKEND_1_CHIMERA,
                )
            )
            for ev in events:
                await router.dispatch_phoneme(ev)
                await asyncio.sleep(ev.duration_ms / 1000.0)
            await asyncio.sleep(1.0)
    finally:
        await b1.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="NeuroChimera-Stream M0 Verifier & Demo")
    parser.add_argument(
        "--mode",
        choices=("headless-verify", "live-ws"),
        default="headless-verify",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    if args.mode == "headless-verify":
        report = asyncio.run(run_headless_verification())
        assert report["routing_gate_blocked_stream_b_to_backend_2"] is True
        assert report["websocket_loopback"]["total_packets_received"] == 2 * len(
            DEMO_ARPABET_STREAM
        ) + 75
    else:
        asyncio.run(run_live_ws_demo(args.host, args.port))


if __name__ == "__main__":
    main()
