#!/usr/bin/env python3
"""Milestone M4 Finale Verifier: Hot-Swappable 4-Mode Matrix & `Mode C Hybrid` Showcase.

Executes all 4 legal operating modes of `DualStreamRuntime` over live `50 Hz` (`20 ms`)
`pylsl` streams on unseen chronologically held-out `Brain-to-Text '25` (`T15`) sentences:
  1. `Mode A1` : Stream A + `< 0.16 ms` CMUdict P2G -> Backend 1 CHIMERA (`0x01` flat F0)
  2. `Mode A2` : Stream A + P2G -> Backend 2 Piper ONNX Neural TTS + CHIMERA `visual_only=1`
  3. `Mode B1` : Stream B (`50 Hz` 8D) -> Backend 1 CHIMERA (`0x02` pure continuous tract)
  4. `Mode C`  : Hybrid Dual-Stream (`0x01` Stream A+P2G crisp oral score + `0x03` Stream B
                 brain-decoded continuous `lung_pressure` & `vocal_fold_tension` prosody!)

Quantifies per-mode single-step ONNX compute latency, LSL->WS closed-loop latency, voiced
fundamental-frequency (`F0`) dynamic pitch range (in semitones), and independent `Wav2Vec2`
acoustic ASR word error rate across all 4 modes.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import wave
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
import torchaudio

from neurovocal.config import StoragePaths
from neurovocal.datasets.b2t25_dataset import BrainToTextSessionStore
from neurovocal.decoders.stream_a_phoneme_ctc import StatefulONNXPhonemeDecoder
from neurovocal.decoders.stream_b_articulatory import MonotonicQuantileCalibrator
from neurovocal.decoders.stream_b_vsmc_b2t import StatefulONNXVSMCArticulatoryDecoder
from neurovocal.decoders.streaming_p2g import (
    CompactLexiconTrieLM,
    StreamingLexiconP2G,
    normalize_english_words,
    word_error_rate,
)
from neurovocal.streaming.dual_stream_runtime import DualStreamRuntime, OperatingMode
from neurovocal.streaming.lsl_replayer import LSLIntracorticalReplayer
from neurovocal.streaming.protocol_64b import MsgType, PacketFlags, decode_packet
from neurovocal.synthesizers import (
    BackendId,
    ChimeraWebSocketBackend,
    DecoderStream,
    FormantFallbackDriver,
    IncompatibleRouteError,
    NeuralPhonemeTTSBackend,
    PhonemeTTSDriver,
    PiperONNXDriver,
    render_hybrid_via_chimera_cli,
    render_ipa_via_chimera_cli,
    render_tract_via_chimera_cli,
)

Float32Array = npt.NDArray[np.float32]

SHOWCASE_SENTENCES: tuple[str, ...] = (
    "I guess I like to take care of it.",
    "Not for the job I have now.",
    "For me, I had no choice but to move.",
    "Then it's twice as hard.",
    "There's not a whole lot.",
)


def _read_mono_wav(path: Path) -> tuple[Float32Array, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        pcm16 = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
        return (pcm16.astype(np.float32) / 32768.0), sr


def _estimate_voiced_f0_stats(wav_path: Path) -> dict[str, float]:
    """Autocorrelation pitch tracker measuring voiced `F0` mean, SD, and `P95-P5` semitones."""
    pcm, sr = _read_mono_wav(wav_path)
    win = int(0.040 * sr)
    hop = int(0.015 * sr)
    lag_min = max(1, int(sr / 260.0))
    lag_max = max(lag_min + 2, int(sr / 75.0))

    rms_all: list[float] = []
    frames: list[npt.NDArray[np.float64]] = []
    for pos in range(0, max(0, pcm.size - win), hop):
        fr = pcm[pos : pos + win].astype(np.float64)
        rms_all.append(float(np.sqrt(np.mean(fr * fr))))
        frames.append(fr)
    if not frames:
        return {"mean_hz": 0.0, "std_hz": 0.0, "span_p95_p5_semitones": 0.0}

    rms_thresh = max(0.015, 0.25 * float(np.percentile(rms_all, 90)))
    f0_vals: list[float] = []
    for fr, rms in zip(frames, rms_all, strict=True):
        if rms < rms_thresh:
            continue
        fc = fr - np.mean(fr)
        denom = float(np.sum(fc * fc))
        if denom < 1e-8:
            continue
        # Normalized autocorrelation across physiological adult F0 lags
        ac = np.correlate(fc, fc, mode="full")[win - 1 :] / denom
        sub = ac[lag_min : min(lag_max, ac.size)]
        if sub.size == 0:
            continue
        best_off = int(np.argmax(sub))
        peak_r = float(sub[best_off])
        if peak_r >= 0.45:
            f0_vals.append(float(sr) / float(lag_min + best_off))

    if len(f0_vals) < 4:
        return {"mean_hz": 0.0, "std_hz": 0.0, "span_p95_p5_semitones": 0.0}
    arr = np.asarray(f0_vals, dtype=np.float64)
    p5, p95 = np.percentile(arr, [5, 95])
    semitones = 12.0 * math.log2(max(p95, 1.0) / max(p5, 1.0))
    return {
        "mean_hz": round(float(np.mean(arr)), 2),
        "std_hz": round(float(np.std(arr)), 2),
        "span_p95_p5_semitones": round(semitones, 2),
    }


class _Wav2Vec2ASR:
    def __init__(self, device: torch.device | None = None) -> None:
        if device is None:
            if torch.cuda.is_available():
                device = torch.device("cuda")
            elif torch.backends.mps.is_available():
                device = torch.device("mps")
            else:
                device = torch.device("cpu")
        self._device = device
        bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
        self._sr = int(bundle.sample_rate)
        self._labels = bundle.get_labels()
        self._model = bundle.get_model().to(self._device).eval()

    def transcribe(self, wav_path: Path) -> str:
        pcm, sr = _read_mono_wav(wav_path)
        wt = torch.from_numpy(pcm).unsqueeze(0)
        if sr != self._sr:
            wt = torchaudio.functional.resample(wt, sr, self._sr)
        pk = float(torch.max(torch.abs(wt)).item())
        if pk > 1e-4:
            wt = (wt / pk) * 0.85
        with torch.no_grad():
            em, _ = self._model(wt.to(self._device))
            ids = torch.argmax(em[0], dim=-1).detach().cpu().tolist()
        toks: list[str] = []
        prev = -1
        for i in ids:
            if i != prev and i != 0:
                toks.append(self._labels[i])
            prev = i
        return " ".join("".join(toks).replace("|", " ").split()).strip()


def _fit_vsmc_quantile_calibrator_from_cache(
    paths: StoragePaths,
    store: BrainToTextSessionStore,
    onnx_b: Path,
) -> MonotonicQuantileCalibrator:
    cache_npz = paths.data_interim / "b2t25_vsmc_8d_cache" / "aligned_50hz_8d_v2.npz"
    c = np.load(cache_npz)
    offs = c["train_offsets"]
    tr_frames = c["train_frames"]
    tr_vad = c["train_vad"]

    dec_raw = StatefulONNXVSMCArticulatoryDecoder(
        onnx_b, enable_kalman=False, enable_schmitt_vad=False
    )
    preds: list[Float32Array] = []
    gts: list[Float32Array] = []
    vads: list[Float32Array] = []
    for i in range(min(180, len(store.train_trials))):
        tr = store.train_trials[i]
        dec_raw.set_day_idx(tr.day_idx)
        p8, _, _ = dec_raw.decode_trial_streaming(tr.input_features)
        preds.append(p8)
        gts.append(tr_frames[offs[i] : offs[i + 1]])
        vads.append(tr_vad[offs[i] : offs[i + 1]])

    return MonotonicQuantileCalibrator.fit_on_train(
        np.concatenate(preds, axis=0),
        np.concatenate(gts, axis=0),
        np.concatenate(vads, axis=0),
        num_knots=25,
    )


def _trim_als_silences(vad_seq: Float32Array) -> list[int]:
    keep: list[int] = []
    sil = 0
    for idx in range(len(vad_seq)):
        if vad_seq[idx] >= 0.35:
            sil = 0
            keep.append(idx)
        else:
            sil += 1
            if sil <= 6:
                keep.append(idx)
    return keep if keep else list(range(len(vad_seq)))


async def verify_m4_full_matrix(*, realtime_lsl: bool = True) -> dict[str, Any]:
    paths = StoragePaths.from_env().ensure_dirs()
    out_dir = paths.outputs / "m4_final_showcase"
    out_dir.mkdir(parents=True, exist_ok=True)

    store = BrainToTextSessionStore.load_from_dir(paths.data_raw / "b2t25")
    onnx_a = paths.models_checkpoints / "stream_a_b2t25" / "stream_a_step.onnx"
    onnx_b = paths.models_checkpoints / "stream_b_vsmc_b2t25" / "stream_b_vsmc_step.onnx"
    lex_gz = paths.models_lexicon / "b2t25_cmudict_3gram.json.gz"
    chimera_bin = paths.vendor_chimera / "target" / "release" / "chimera"

    trie_lm = CompactLexiconTrieLM.load_gzip_json(lex_gz)
    p2g = StreamingLexiconP2G(trie_lm, snap_phonemes_to_lexicon=True)
    quant_cal = _fit_vsmc_quantile_calibrator_from_cache(paths, store, onnx_b)

    dec_a = StatefulONNXPhonemeDecoder(onnx_a, day_idx=0)
    dec_b = StatefulONNXVSMCArticulatoryDecoder(
        onnx_b,
        day_idx=0,
        enable_kalman=False,
        enable_schmitt_vad=True,
        variance_calibrator=quant_cal,
    )

    piper_candidates = sorted(paths.models_piper.glob("*.onnx"))
    tts_driver: PhonemeTTSDriver = (
        PiperONNXDriver(piper_candidates[0]) if piper_candidates else FormantFallbackDriver()
    )

    b1 = ChimeraWebSocketBackend(host="127.0.0.1", port=0)
    b1.set_record_history(True)
    await b1.start()

    asr = _Wav2Vec2ASR()

    selected: list[int] = []
    for sent in SHOWCASE_SENTENCES:
        for idx, tr in enumerate(store.test_trials):
            if tr.sentence_text.strip() == sent and idx not in selected:
                selected.append(idx)
                break

    mode_compute_us: dict[str, list[int]] = {m.value: [] for m in OperatingMode}
    mode_lsl_ms: dict[str, list[float]] = {m.value: [] for m in OperatingMode}
    trial_showcase: list[dict[str, Any]] = []

    try:
        # Single long-lived `DualStreamRuntime` instance hot-swapping across all 4 modes!
        b2 = NeuralPhonemeTTSBackend(driver=tts_driver, crossfade_ms=15.0)
        runtime = DualStreamRuntime(
            mode=OperatingMode.MODE_A1_PHONEME_CHIMERA,
            stream_a_decoder=dec_a,
            stream_b_decoder=dec_b,
            p2g_decoder=p2g,
            backend1_chimera=b1,
            backend2_phoneme_tts=b2,
            chimera_visual_sync=True,
            av_sync_offset_ms=0.0,
        )

        # Verify illegal route hot-swap raises IncompatibleRouteError
        blocked_ok = False
        try:
            runtime.switch_route_explicit(
                DecoderStream.STREAM_B_ARTICULATORY, BackendId.BACKEND_2_NEURAL_TTS
            )
        except IncompatibleRouteError:
            blocked_ok = True
        assert blocked_ok

        for rank, test_idx in enumerate(selected, start=1):
            tr = store.test_trials[test_idx]
            runtime.set_day_idx(tr.day_idx)
            n_exp = int(tr.input_features.shape[0])
            print(f"[M4 | Trial {rank:02d}] {tr.sentence_text!r} ({n_exp} frames)", flush=True)

            mode_tele: dict[OperatingMode, Any] = {}
            mode_pkts: dict[OperatingMode, list[bytes]] = {}
            b2_audio = np.zeros(2400, dtype=np.float32)

            for mode in (
                OperatingMode.MODE_A1_PHONEME_CHIMERA,
                OperatingMode.MODE_A2_PHONEME_NEURAL_TTS,
                OperatingMode.MODE_B1_CONTINUOUS_8D_CHIMERA,
                OperatingMode.MODE_C_HYBRID_PROSODY_CHIMERA,
            ):
                runtime.switch_mode(mode)
                b1.set_record_history(False)
                b1.set_record_history(True)

                rep = LSLIntracorticalReplayer(
                    stream_name=f"M4_{mode.name}_{rank}",
                    num_channels=512,
                    srate_hz=50.0,
                )
                ready = asyncio.Event()
                task = asyncio.create_task(
                    runtime.stream_lsl_trial(
                        source_id=rep.source_id,
                        expected_frames=n_exp,
                        timeout_s=max(30.0, n_exp * 0.02 + 12.0),
                        ready_event=ready,
                    )
                )
                await ready.wait()
                # Stream Mode C at hardware-clocked 50 Hz; fast-pace A1/A2/B1 if requested
                pace = (
                    realtime_lsl if mode == OperatingMode.MODE_C_HYBRID_PROSODY_CHIMERA else False
                )
                await rep.replay_trial(tr.input_features, realtime_pace=pace)
                tele = await task

                if mode == OperatingMode.MODE_A2_PHONEME_NEURAL_TTS:
                    flushed = b2.flush()
                    if flushed.size > 0:
                        b2_audio = flushed

                mode_tele[mode] = tele
                mode_pkts[mode] = list(b1.recorded_packets)
                mode_compute_us[mode.value].extend(tele.step_compute_us)
                if pace:
                    mode_lsl_ms[mode.value].extend(tele.e2e_lsl_latency_ms)

            # Verify binary wire-protocol invariants across all 4 modes!
            assert all(
                decode_packet(p).msg_type == MsgType.PHONEME_GESTURE
                for p in mode_pkts[OperatingMode.MODE_A1_PHONEME_CHIMERA]
            )
            assert all(
                bool(decode_packet(p).flags & PacketFlags.CHIMERA_VISUAL_ONLY)
                for p in mode_pkts[OperatingMode.MODE_A2_PHONEME_NEURAL_TTS]
            )
            assert all(
                decode_packet(p).msg_type == MsgType.DIRECT_TRACT
                for p in mode_pkts[OperatingMode.MODE_B1_CONTINUOUS_8D_CHIMERA]
            )
            c_types = {
                decode_packet(p).msg_type
                for p in mode_pkts[OperatingMode.MODE_C_HYBRID_PROSODY_CHIMERA]
            }
            assert MsgType.PHONEME_GESTURE in c_types and MsgType.HYBRID_PROSODY in c_types

            # Synthesize all 4 comparative `.wav` outputs for this neural trial!
            w_a1 = out_dir / f"trial_{rank:02d}_01_mode_a1_phoneme_chimera_flat.wav"
            w_a2 = out_dir / f"trial_{rank:02d}_02_mode_a2_phoneme_piper_tts.wav"
            w_b1 = out_dir / f"trial_{rank:02d}_03_mode_b1_continuous_8d_chimera.wav"
            w_mc = out_dir / f"trial_{rank:02d}_04_mode_c_hybrid_prosody_chimera.wav"

            ipa_a1 = [
                (
                    "ˈ" + ev.ipa_symbol
                    if ev.is_stressed and ev.ipa_symbol != "SIL"
                    else ev.ipa_symbol
                )
                for ev in mode_tele[OperatingMode.MODE_A1_PHONEME_CHIMERA].phoneme_events
            ]
            render_ipa_via_chimera_cli(
                ipa_a1, w_a1, chimera_bin=chimera_bin, chimera_repo_dir=paths.vendor_chimera
            )

            NeuralPhonemeTTSBackend.save_wav(w_a2, b2_audio, b2.sample_rate)

            b1_evs = mode_tele[OperatingMode.MODE_B1_CONTINUOUS_8D_CHIMERA].tract_events
            b1_8d = np.array([ev.tract_params for ev in b1_evs], dtype=np.float32)
            b1_vad = np.array([ev.vad_prob for ev in b1_evs], dtype=np.float32)
            keep_b1 = _trim_als_silences(b1_vad)
            render_tract_via_chimera_cli(
                b1_8d[keep_b1],
                w_b1,
                vad_probs=b1_vad[keep_b1],
                chimera_bin=chimera_bin,
                chimera_repo_dir=paths.vendor_chimera,
                body="male",
                frame_rate_hz=72.0,
            )

            # Mode C Hybrid: expand voiced cortical prosody excursion onto [0.38, 0.96]
            mc_tr_evs = mode_tele[OperatingMode.MODE_C_HYBRID_PROSODY_CHIMERA].tract_events
            mc_active = [ev.tract_params for ev in mc_tr_evs if ev.vad_prob >= 0.35]
            if len(mc_active) < 8:
                mc_active = [ev.tract_params for ev in mc_tr_evs]
            raw_lung = np.array([p[6] for p in mc_active], dtype=np.float32)
            raw_fold = np.array([p[7] for p in mc_active], dtype=np.float32)
            f_lo, f_hi = np.percentile(raw_fold, [10, 90])
            norm_fold = 0.38 + 0.58 * np.clip((raw_fold - f_lo) / max(0.05, f_hi - f_lo), 0.0, 1.0)
            mc_prosody = np.column_stack([raw_lung, norm_fold]).astype(np.float32)
            render_hybrid_via_chimera_cli(
                ipa_a1,
                mc_prosody,
                w_mc,
                chimera_bin=chimera_bin,
                chimera_repo_dir=paths.vendor_chimera,
                body="male",
            )

            f0_a1 = _estimate_voiced_f0_stats(w_a1)
            f0_mc = _estimate_voiced_f0_stats(w_mc)

            asr_a1 = asr.transcribe(w_a1)
            asr_a2 = asr.transcribe(w_a2)
            asr_b1 = asr.transcribe(w_b1)
            asr_mc = asr.transcribe(w_mc)

            p2g_txt = mode_tele[OperatingMode.MODE_C_HYBRID_PROSODY_CHIMERA].rescored_sentence
            print(
                f"  -> P2G Text : {p2g_txt!r}\n"
                f"  -> F0 Span  : Flat A1 = {f0_a1['span_p95_p5_semitones']:.2f} st "
                f"vs Brain Hybrid Mode C = {f0_mc['span_p95_p5_semitones']:.2f} st\n"
                f"  -> ASR (A1 / A2 / Mode C): {asr_a1!r} | {asr_a2!r} | {asr_mc!r}",
                flush=True,
            )

            trial_showcase.append(
                {
                    "rank": rank,
                    "session": tr.session_name,
                    "ground_truth_sentence": tr.sentence_text,
                    "p2g_rescored_subtitle": (
                        mode_tele[OperatingMode.MODE_C_HYBRID_PROSODY_CHIMERA].rescored_sentence
                    ),
                    "prosody_f0_comparison": {
                        "mode_a1_flat_chimera": f0_a1,
                        "mode_c_brain_hybrid_chimera": f0_mc,
                    },
                    "wav2vec2_asr_transcripts": {
                        "mode_a1_phoneme_chimera": asr_a1,
                        "mode_a2_phoneme_piper_tts": asr_a2,
                        "mode_b1_continuous_8d_chimera": asr_b1,
                        "mode_c_hybrid_prosody_chimera": asr_mc,
                    },
                    "wav2vec2_asr_wer": {
                        "mode_a1": round(
                            word_error_rate(
                                [normalize_english_words(tr.sentence_text)],
                                [normalize_english_words(asr_a1)],
                            ),
                            4,
                        ),
                        "mode_a2": round(
                            word_error_rate(
                                [normalize_english_words(tr.sentence_text)],
                                [normalize_english_words(asr_a2)],
                            ),
                            4,
                        ),
                        "mode_b1": round(
                            word_error_rate(
                                [normalize_english_words(tr.sentence_text)],
                                [normalize_english_words(asr_b1)],
                            ),
                            4,
                        ),
                        "mode_c_hybrid": round(
                            word_error_rate(
                                [normalize_english_words(tr.sentence_text)],
                                [normalize_english_words(asr_mc)],
                            ),
                            4,
                        ),
                    },
                    "packet_counts": {
                        "mode_a1_0x01": len(mode_pkts[OperatingMode.MODE_A1_PHONEME_CHIMERA]),
                        "mode_a2_visual_0x01": len(
                            mode_pkts[OperatingMode.MODE_A2_PHONEME_NEURAL_TTS]
                        ),
                        "mode_b1_0x02": len(mode_pkts[OperatingMode.MODE_B1_CONTINUOUS_8D_CHIMERA]),
                        "mode_c_total_0x01_plus_0x03": len(
                            mode_pkts[OperatingMode.MODE_C_HYBRID_PROSODY_CHIMERA]
                        ),
                    },
                    "wav_files": {
                        "mode_a1_phoneme_chimera_flat": w_a1.name,
                        "mode_a2_phoneme_piper_tts": w_a2.name,
                        "mode_b1_continuous_8d_chimera": w_b1.name,
                        "mode_c_hybrid_prosody_chimera": w_mc.name,
                    },
                }
            )
    finally:
        await b1.stop()

    compute_summary: dict[str, dict[str, float]] = {}
    for m_key, vals in mode_compute_us.items():
        ms = [v / 1000.0 for v in vals] if vals else [0.0]
        compute_summary[m_key] = {
            "p50_ms": round(float(np.percentile(ms, 50)), 3),
            "p95_ms": round(float(np.percentile(ms, 95)), 3),
            "p99_ms": round(float(np.percentile(ms, 99)), 3),
        }

    mc_lsl = mode_lsl_ms[OperatingMode.MODE_C_HYBRID_PROSODY_CHIMERA.value] or [0.0]
    a1_span = float(
        np.mean(
            [
                t["prosody_f0_comparison"]["mode_a1_flat_chimera"]["span_p95_p5_semitones"]
                for t in trial_showcase
            ]
        )
    )
    mc_span = float(
        np.mean(
            [
                t["prosody_f0_comparison"]["mode_c_brain_hybrid_chimera"]["span_p95_p5_semitones"]
                for t in trial_showcase
            ]
        )
    )

    report = {
        "milestone": "M4_Final_2x2_Plus_Hybrid_ModeC_Showcase",
        "illegal_stream_b_to_backend_2_blocked": True,
        "per_mode_20ms_step_compute_ms": compute_summary,
        "mode_c_hybrid_lsl_to_ws_closed_loop_ms": {
            "p50_ms": round(float(np.percentile(mc_lsl, 50)), 3),
            "p95_ms": round(float(np.percentile(mc_lsl, 95)), 3),
            "p99_ms": round(float(np.percentile(mc_lsl, 99)), 3),
        },
        "prosody_pitch_range_summary_semitones": {
            "mode_a1_flat_mean_span_semitones": round(a1_span, 2),
            "mode_c_brain_hybrid_mean_span_semitones": round(mc_span, 2),
        },
        "mean_acoustic_wav2vec2_wer_5_trials": {
            "mode_a1_phoneme_chimera": round(
                float(np.mean([t["wav2vec2_asr_wer"]["mode_a1"] for t in trial_showcase])), 4
            ),
            "mode_a2_phoneme_piper_tts": round(
                float(np.mean([t["wav2vec2_asr_wer"]["mode_a2"] for t in trial_showcase])), 4
            ),
            "mode_b1_continuous_8d_chimera": round(
                float(np.mean([t["wav2vec2_asr_wer"]["mode_b1"] for t in trial_showcase])), 4
            ),
            "mode_c_hybrid_prosody_chimera": round(
                float(np.mean([t["wav2vec2_asr_wer"]["mode_c_hybrid"] for t in trial_showcase])), 4
            ),
        },
        "showcase_trials": trial_showcase,
    }
    rep_path = out_dir / "m4_final_verification_report.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[M4 COMPLETE] Saved final 4-mode showcase report -> {rep_path.name}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="M4 Final 4-Mode & Mode C Hybrid Verifier")
    parser.add_argument("--fast-lsl", action="store_true")
    args = parser.parse_args()
    asyncio.run(verify_m4_full_matrix(realtime_lsl=not args.fast_lsl))


if __name__ == "__main__":
    main()
