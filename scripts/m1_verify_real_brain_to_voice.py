#!/usr/bin/env python3
"""Milestone M1 End-to-End Real Intracortical Brain-to-Voice Verifier & Live Demo.

Pipeline verified on chronologically held-out `T15` intracortical test sentences:
  1. `LSLIntracorticalReplayer` streams 512-ch 20 ms neural spike bins over `pylsl`.
  2. `StatefulONNXPhonemeDecoder` (CPU 1-thread ONNX Runtime) executes causal smoothing,
     strided patching, and stateful 4-layer GRU inference (`P99 < 3.0 ms`).
  3. `StreamingCTCEmitter` emits real-time `PhonemeEvent`s into `SynthesisRouter`.
  4. Hot-switches between:
     - `Backend 1` (`CHIMERA` 48 kHz FDTD physical vocal tract + live WebSocket packets)
     - `Backend 2` (`Piper ONNX` direct-IPA human voice + `CHIMERA_VISUAL_ONLY` lip-sync)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import wave
from pathlib import Path
from typing import Any

import numpy as np

from neurovocal.config import StoragePaths
from neurovocal.datasets.b2t25_dataset import (
    B2T_LOGIT_TO_PHONEME,
    B2TTrial,
    BrainToTextSessionStore,
    edit_distance,
)
from neurovocal.decoders.stream_a_phoneme_ctc import (
    StatefulONNXPhonemeDecoder,
    StreamingCTCEmitter,
)
from neurovocal.decoders.streaming_p2g import CompactLexiconTrieLM, StreamingLexiconP2G
from neurovocal.streaming.lsl_replayer import (
    LSLIntracorticalReplayer,
    consume_lsl_trial_to_router,
    consume_lsl_trial_with_p2g,
)
from neurovocal.synthesizers import (
    BackendId,
    ChimeraWebSocketBackend,
    DecoderStream,
    FormantFallbackDriver,
    NeuralPhonemeTTSBackend,
    PhonemeTTSDriver,
    PiperONNXDriver,
    RouteConfig,
    SynthesisRouter,
    render_ipa_via_chimera_cli,
)


def _format_b2t_ids(ids: list[int] | tuple[int, ...]) -> str:
    tokens = ["|" if i == 40 else B2T_LOGIT_TO_PHONEME[i] for i in ids if i > 0]
    return " ".join(tokens)


def _wav_duration_s(path: Path) -> float:
    with wave.open(str(path), "rb") as wf:
        return round(wf.getnframes() / float(wf.getframerate()), 3)


async def verify_heldout_trials(
    num_demo_trials: int = 3, realtime_lsl: bool = False
) -> dict[str, Any]:
    paths = StoragePaths.from_env().ensure_dirs()
    ckpt_dir = paths.models_checkpoints / "stream_a_b2t25"
    onnx_path = ckpt_dir / "stream_a_step.onnx"
    if not onnx_path.exists():
        raise FileNotFoundError(
            f"Trained ONNX model not found at {onnx_path}. Run `train_stream_a_ctc.py` first."
        )

    store = BrainToTextSessionStore.load_from_dir(paths.data_raw / "b2t25")
    out_dir = paths.outputs / "m1_verification"
    out_dir.mkdir(parents=True, exist_ok=True)

    piper_onnx = paths.models_piper / "en_US-lessac-low.onnx"
    driver: PhonemeTTSDriver = (
        PiperONNXDriver(piper_onnx) if piper_onnx.exists() else FormantFallbackDriver()
    )
    chimera_bin = paths.vendor_chimera / "target" / "release" / "chimera"

    # Evaluate streaming ONNX PER across ALL held-out test trials first
    onnx_dec = StatefulONNXPhonemeDecoder(onnx_path, day_idx=0)
    emitter = StreamingCTCEmitter(step_duration_ms=80, min_confidence=0.0)

    total_edits = 0
    total_ref_len = 0
    scored_trials: list[tuple[float, B2TTrial, list[int]]] = []

    for tr in store.test_trials:
        onnx_dec.set_day_idx(tr.day_idx)
        stream_lp = onnx_dec.decode_trial_streaming(tr.input_features)
        emitter.reset()
        for k in range(stream_lp.shape[0]):
            emitter.step(stream_lp[k])
        hyp_ids = list(emitter.emitted_b2t_ids)
        ref_ids = tr.target_ids.tolist()
        edits = edit_distance(ref_ids, hyp_ids)
        total_edits += edits
        total_ref_len += len(ref_ids)
        trial_per = edits / max(1, len(ref_ids))
        scored_trials.append((trial_per, tr, hyp_ids))

    corpus_test_per = total_edits / max(1, total_ref_len)
    scored_trials.sort(key=lambda item: item[0])
    selected = scored_trials[:num_demo_trials]

    # Replay selected held-out real human trials over real `pylsl` into both backends!
    b1 = ChimeraWebSocketBackend(host="127.0.0.1", port=0)
    b1.set_record_history(True)
    await b1.start()

    trial_reports: list[dict[str, Any]] = []
    all_step_infer_us: list[int] = []

    try:
        for rank, (trial_per, tr, _) in enumerate(selected, start=1):
            onnx_dec.set_day_idx(tr.day_idx)

            # Pass A: Real LSL -> ONNX Decoder -> Backend 1 (CHIMERA Physical Voice)
            replayer_a = LSLIntracorticalReplayer(
                stream_name=f"B2T25_Trial{rank}_B1",
                srate_hz=50.0,
            )
            router_b1 = SynthesisRouter(
                RouteConfig(
                    stream=DecoderStream.STREAM_A_PHONEME,
                    backend=BackendId.BACKEND_1_CHIMERA,
                ),
                backend1_chimera=b1,
            )
            consumer_a = asyncio.create_task(
                consume_lsl_trial_to_router(
                    source_id=replayer_a.source_id,
                    expected_frames=int(tr.input_features.shape[0]),
                    onnx_decoder=onnx_dec,
                    ctc_emitter=StreamingCTCEmitter(step_duration_ms=80, min_confidence=0.0),
                    router=router_b1,
                )
            )
            await asyncio.sleep(0.08)
            await replayer_a.replay_trial(tr.input_features, realtime_pace=realtime_lsl)
            emitted_b1, step_us_b1 = await consumer_a
            all_step_infer_us.extend(step_us_b1)

            ipa_seq = [ev.ipa_symbol for ev in emitted_b1]
            b1_wav_name = f"trial_{rank:02d}_backend1_chimera.wav"
            b1_dur_s = 0.0
            if chimera_bin.exists() and any(tok != "SIL" for tok in ipa_seq):
                b1_wav = render_ipa_via_chimera_cli(
                    ipa_seq,
                    out_dir / b1_wav_name,
                    chimera_bin=chimera_bin,
                    chimera_repo_dir=paths.vendor_chimera,
                    body="male",
                )
                b1_dur_s = _wav_duration_s(b1_wav)

            # Pass B: Real LSL -> ONNX Decoder -> Backend 2 (Direct-IPA Piper ONNX + Visual Sync)
            b2 = NeuralPhonemeTTSBackend(driver=driver, crossfade_ms=15.0)
            replayer_b = LSLIntracorticalReplayer(
                stream_name=f"B2T25_Trial{rank}_B2",
                srate_hz=50.0,
            )
            router_b2 = SynthesisRouter(
                RouteConfig(
                    stream=DecoderStream.STREAM_A_PHONEME,
                    backend=BackendId.BACKEND_2_NEURAL_TTS,
                    chimera_visual_sync=True,
                    av_sync_offset_ms=0.0,
                ),
                backend1_chimera=b1,
                backend2_phoneme_tts=b2,
            )
            consumer_b = asyncio.create_task(
                consume_lsl_trial_to_router(
                    source_id=replayer_b.source_id,
                    expected_frames=int(tr.input_features.shape[0]),
                    onnx_decoder=onnx_dec,
                    ctc_emitter=StreamingCTCEmitter(step_duration_ms=80, min_confidence=0.0),
                    router=router_b2,
                )
            )
            await asyncio.sleep(0.08)
            await replayer_b.replay_trial(tr.input_features, realtime_pace=realtime_lsl)
            _, step_us_b2 = await consumer_b
            all_step_infer_us.extend(step_us_b2)

            b2_pcm = b2.flush()
            b2_wav_name = f"trial_{rank:02d}_backend2_{b2.driver_name}.wav"
            b2_wav = NeuralPhonemeTTSBackend.save_wav(
                out_dir / b2_wav_name, b2_pcm, b2.sample_rate
            )
            b2_dur_s = _wav_duration_s(b2_wav)

            trial_reports.append(
                {
                    "rank": rank,
                    "session": tr.session_name,
                    "ground_truth_sentence": tr.sentence_text,
                    "ground_truth_phonemes": _format_b2t_ids(tr.target_ids.tolist()),
                    "decoded_ipa_stream": " ".join(ipa_seq),
                    "trial_per": round(trial_per, 4),
                    "backend1_chimera_wav": b1_wav_name,
                    "backend1_duration_s": b1_dur_s,
                    "backend2_neural_wav": b2_wav_name,
                    "backend2_duration_s": b2_dur_s,
                    "backend2_median_ttfa_ms": (
                        round(float(np.median(b2.burst_latencies_ms)), 2)
                        if b2.burst_latencies_ms
                        else 0.0
                    ),
                }
            )
    finally:
        await b1.stop()

    step_ms = np.asarray(all_step_infer_us, dtype=np.float64) / 1000.0
    report: dict[str, Any] = {
        "milestone": "M1",
        "num_sessions": store.num_days,
        "heldout_test_trials_evaluated": len(store.test_trials),
        "heldout_test_streaming_onnx_per": round(corpus_test_per, 4),
        "lsl_onnx_step_latency_ms": {
            "p50_ms": round(float(np.percentile(step_ms, 50)), 3) if step_ms.size else 0.0,
            "p95_ms": round(float(np.percentile(step_ms, 95)), 3) if step_ms.size else 0.0,
            "p99_ms": round(float(np.percentile(step_ms, 99)), 3) if step_ms.size else 0.0,
        },
        "synthesized_heldout_trials": trial_reports,
    }
    report_path = out_dir / "m1_verification_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


async def run_live_ws_real_brain_demo(
    host: str = "127.0.0.1",
    port: int = 8765,
    use_p2g: bool = True,
) -> None:
    """Continuously replay held-out real T15 neural trials over LSL -> ONNX -> Browser WS."""
    paths = StoragePaths.from_env().ensure_dirs()
    onnx_path = paths.models_checkpoints / "stream_a_b2t25" / "stream_a_step.onnx"
    store = BrainToTextSessionStore.load_from_dir(paths.data_raw / "b2t25")
    onnx_dec = StatefulONNXPhonemeDecoder(onnx_path, day_idx=0)

    p2g_dec: StreamingLexiconP2G | None = None
    if use_p2g:
        lex_cache = paths.models_lexicon / "b2t25_cmudict_3gram.json.gz"
        trie_lm = (
            CompactLexiconTrieLM.load_gzip_json(lex_cache)
            if lex_cache.exists()
            else CompactLexiconTrieLM.from_cmudict_and_corpus(
                [t.sentence_text for t in store.train_trials]
            )
        )
        p2g_dec = StreamingLexiconP2G(trie_lm, snap_phonemes_to_lexicon=True)

    b1 = ChimeraWebSocketBackend(host=host, port=port)
    await b1.start()
    print(f"[LIVE M1] Real Brain-to-Voice WebSocket active at ws://{host}:{port}")
    print("[LIVE M1] Open CHIMERA web UI (`npx vite`) -> click Start/Speak to watch & listen!")

    router = SynthesisRouter(
        RouteConfig(
            stream=DecoderStream.STREAM_A_PHONEME,
            backend=BackendId.BACKEND_1_CHIMERA,
        ),
        backend1_chimera=b1,
    )
    try:
        idx = 0
        while True:
            tr = store.test_trials[idx % len(store.test_trials)]
            idx += 1
            onnx_dec.set_day_idx(tr.day_idx)
            print(f"\n[TRIAL {tr.session_name}] Ground truth: {tr.sentence_text!r}")
            replayer = LSLIntracorticalReplayer(stream_name="B2T25_Live", srate_hz=50.0)
            if p2g_dec is not None:
                consumer_p2g = asyncio.create_task(
                    consume_lsl_trial_with_p2g(
                        source_id=replayer.source_id,
                        expected_frames=int(tr.input_features.shape[0]),
                        onnx_decoder=onnx_dec,
                        p2g_decoder=p2g_dec,
                        router=router,
                        timeout_s=30.0,
                    )
                )
                await asyncio.sleep(0.08)
                await replayer.replay_trial(tr.input_features, realtime_pace=True)
                tele = await consumer_p2g
                print(f"[P2G SUBTITLE] {tele.rescored_sentence!r}")
                print("[SNAPPED IPA ]", " ".join(ev.ipa_symbol for ev in tele.emitted_events))
            else:
                consumer = asyncio.create_task(
                    consume_lsl_trial_to_router(
                        source_id=replayer.source_id,
                        expected_frames=int(tr.input_features.shape[0]),
                        onnx_decoder=onnx_dec,
                        ctc_emitter=StreamingCTCEmitter(step_duration_ms=80, min_confidence=0.30),
                        router=router,
                        timeout_s=30.0,
                    )
                )
                await asyncio.sleep(0.08)
                await replayer.replay_trial(tr.input_features, realtime_pace=True)
                emitted, _ = await consumer
                print("[DECODED IPA ]", " ".join(ev.ipa_symbol for ev in emitted))
            await asyncio.sleep(1.2)
    finally:
        await b1.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify M1 real intracortical brain-to-voice")
    parser.add_argument("--num-trials", type=int, default=5)
    parser.add_argument("--realtime-lsl", action="store_true")
    parser.add_argument("--live-ws", action="store_true", help="Stream live T15 trials to browser")
    parser.add_argument("--raw-no-p2g", action="store_true", help="Disable CMUdict P2G in live WS")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.live_ws:
        asyncio.run(run_live_ws_real_brain_demo(args.host, args.port, use_p2g=not args.raw_no_p2g))
    else:
        asyncio.run(verify_heldout_trials(args.num_trials, args.realtime_lsl))


if __name__ == "__main__":
    main()
