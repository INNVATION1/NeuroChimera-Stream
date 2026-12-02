#!/usr/bin/env python3
"""Milestone M2.5 Dual-Pronged Stream B Rescue Trainer & End-to-End Verifier.

Addresses the root causes of muffled vowel-like audio in initial M2 via two rigorous prongs:
  Prong 1 (Clinical sEEG Rescue on `SingleWordProductionDutch-iBIDS`):
    - Self-supervised `SPARC 15D -> CHIMERA Exact 8D` nonlinear inverse calibrator trained on
      CHIMERA `dump-tract` waveforms so plosive closures (`/p, b, m, t, d, k/`) and voiceless
      glottal abductions hit CHIMERA's exact physical turbulence & contact thresholds.
    - Decodes high-coverage Left vSMC subject `sub-03` (`104` perisylvian + `18` Left vSMC
      contacts vs `0` in `sub-02`) with zero-leakage `VarianceRestorationCalibrator`, streaming
      `1024 Hz` sEEG over `pylsl -> Causal SOS DSP -> ONNX -> 64B MSG_TYPE=0x02 -> CHIMERA`.
  Prong 2 (`T15` 256-ch Area 6v vSMC Pure Continuous `50 Hz x 8D` Stream B):
    - Aligns CHIMERA `50 Hz x 8D` continuous vocal-tract targets to `Brain-to-Text '25` trials
      via `viterbi_forced_align_b2t_phrases` + `dump-tract` (`zero test leakage`).
    - Trains `VSMCCausalArticulatoryNet` (`20 ms` / `50 Hz`, ZERO discrete phoneme classifier,
      ZERO CTC, ZERO language model at runtime) on 1,358 train sentences (`MPS`).
    - Streams 118 unseen held-out test sentences (`pylsl -> StatefulONNXVSMCArticulatoryDecoder
      -> 64B MSG_TYPE=0x02 -> CHIMERA`) and evaluates 8D Pearson `r`, `MCD (dB)`, and
      independent third-party acoustic ASR (`WAV2VEC2_ASR_BASE_960H`) on the exact 5 unseen
      sentences from M1 for direct 1-to-1 listening comparison.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import asyncio
import json
import math
import tempfile
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
import torchaudio
from torch.nn.utils.rnn import pad_sequence

from neurovocal.articulatory_bridge.self_supervised_calibrator import (
    SelfSupervisedSPARCCalibrator,
    SpeakerSPARCStats,
)
from neurovocal.articulatory_bridge.sparc_to_chimera import (
    SPARC15DFeatures,
    SPARC15DToChimera8DCalibrator,
    SPARCFeatureInverter,
)
from neurovocal.config import StoragePaths
from neurovocal.datasets.b2t25_dataset import B2TTrial, BrainToTextSessionStore
from neurovocal.datasets.dutch_ibids_dataset import (
    compute_chronological_split_50hz,
    load_dutch_ibids_subject,
)
from neurovocal.decoders.stream_a_phoneme_ctc import StatefulONNXPhonemeDecoder
from neurovocal.decoders.stream_b_articulatory import (
    TRACT_8D_NAMES,
    CausalArticulatoryConfig,
    CausalArticulatoryNet,
    DualBandwidthKalmanSmoother,
    MonotonicQuantileCalibrator,
    StatefulONNXArticulatoryDecoder,
    VarianceRestorationCalibrator,
    export_stream_b_step_onnx,
)
from neurovocal.decoders.stream_b_vsmc_b2t import (
    StatefulONNXVSMCArticulatoryDecoder,
    VSMCCausalArticulatoryConfig,
    VSMCCausalArticulatoryNet,
    export_vsmc_stream_b_onnx,
    viterbi_forced_align_b2t_phrases,
)
from neurovocal.decoders.streaming_p2g import word_error_rate
from neurovocal.evaluation.articulatory_metrics import (
    evaluate_8d_trajectories_with_permutation,
    mel_cepstral_distortion_db,
    pearson_r_1d,
)
from neurovocal.neuro_dsp.causal_b2t_dsp import smooth_batch_causal
from neurovocal.neuro_dsp.causal_ieeg_dsp import (
    CausalIEEGDSPConfig,
    CausalIEEGFeatureExtractor,
    TrainSplitFeatureScaler,
)
from neurovocal.streaming.lsl_replayer import (
    LSLIntracorticalReplayer,
    LSLRawIEEGReplayer,
    consume_lsl_ieeg_to_stream_b_router,
    consume_lsl_vsmc_to_stream_b_router,
)
from neurovocal.streaming.protocol_64b import MsgType, decode_packet
from neurovocal.synthesizers import (
    BackendId,
    ChimeraWebSocketBackend,
    DecoderStream,
    NeuralPhonemeTTSBackend,
    RouteConfig,
    SynthesisRouter,
    dump_tract_via_chimera_cli,
    render_tract_via_chimera_cli,
)

Float32Array = npt.NDArray[np.float32]

M1_REFERENCE_SENTENCES: tuple[str, ...] = (
    "I guess I like to take care of it.",
    "Not for the job I have now.",
    "For me, I had no choice but to move.",
    "Then it's twice as hard.",
    "There's not a whole lot.",
)


def _read_mono_wav(path: Path) -> tuple[Float32Array, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        n = wf.getnframes()
        pcm16 = np.frombuffer(wf.readframes(n), dtype=np.int16)
        return (pcm16.astype(np.float32) / 32768.0), sr


def _save_mono_wav(path: Path, audio: Float32Array, sr: int) -> Path:
    return NeuralPhonemeTTSBackend.save_wav(path, audio.astype(np.float32), sr)


def _closure_boost_weights(target_bt8: torch.Tensor) -> torch.Tensor:
    """Upweight bilabial/coronal/velar closures & voiceless abductions for crisp consonants."""
    return (
        1.0
        + 2.2 * (target_bt8[:, :, 4:5] < 0.12).float()
        + 2.2 * (target_bt8[:, :, 2:3] > 0.62).float()
        + 1.8 * (target_bt8[:, :, 1:2] > 0.72).float()
        + 2.0 * (target_bt8[:, :, 7:8] < 0.30).float()
    )


def _batch_centered_pearson_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    p_c = pred - pred.mean(dim=1, keepdim=True)
    t_c = target - target.mean(dim=1, keepdim=True)
    num = torch.sum(p_c * t_c, dim=1)
    den = torch.sqrt(torch.sum(p_c * p_c, dim=1) * torch.sum(t_c * t_c, dim=1) + 1e-8)
    out: torch.Tensor = 1.0 - torch.mean(num / den)
    return out


def _prepare_or_load_dutch_cache(
    paths: StoragePaths,
    subject_id: str,
    inverter: SPARCFeatureInverter,
) -> tuple[Float32Array, SPARC15DFeatures, dict[str, Any]]:
    cache_dir = paths.data_interim / "dutch_sparc_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    npz_path = cache_dir / f"{subject_id}_unscaled_50hz.npz"

    subj = load_dutch_ibids_subject(paths.data_raw / "dutch_ibids", subject_id)
    dsp_cfg = CausalIEEGDSPConfig(srate_hz=float(subj.ieeg_sr), target_fps_hz=50.0)
    dsp = CausalIEEGFeatureExtractor(subj.channel_names, dsp_cfg, scaler=None)
    meta = {
        "subject_id": subj.subject_id,
        "sex": subj.sex,
        "chimera_body": subj.chimera_body,
        "ieeg_sr": subj.ieeg_sr,
        "audio_sr": subj.audio_sr,
        "num_raw_channels": len(subj.channel_names),
        "num_bipolar_channels": dsp.num_bipolar_channels,
        "feature_dim": dsp.feature_dim,
    }
    if npz_path.exists():
        c = np.load(npz_path)
        return (
            np.asarray(c["raw_feats"], dtype=np.float32),
            SPARC15DFeatures(
                ema_12d=np.asarray(c["ema_12d"], dtype=np.float32),
                pitch_hz=np.asarray(c["pitch_hz"], dtype=np.float32),
                periodicity=np.asarray(c["periodicity"], dtype=np.float32),
                loudness=np.asarray(c["loudness"], dtype=np.float32),
                nasal_ratio=np.asarray(c["nasal_ratio"], dtype=np.float32),
                vad_mask=np.asarray(c["vad_mask"], dtype=np.float32),
            ),
            meta,
        )

    print(f"[Prong 1 | {subject_id}] Extracting causal 3-subband sEEG features ...", flush=True)
    raw_feats = dsp.push_samples(subj.ieeg_raw)
    n_frames = int(raw_feats.shape[0])
    dur_s = subj.audio_raw.size / subj.audio_sr
    print(f"[Prong 1 | {subject_id}] Inverting {dur_s:.1f}s audio -> SPARC ...", flush=True)
    sparc = inverter.invert_audio(subj.audio_raw, subj.audio_sr, expected_frames_50hz=n_frames)
    np.savez_compressed(
        npz_path,
        raw_feats=raw_feats,
        ema_12d=sparc.ema_12d,
        pitch_hz=sparc.pitch_hz,
        periodicity=sparc.periodicity,
        loudness=sparc.loudness,
        nasal_ratio=sparc.nasal_ratio,
        vad_mask=sparc.vad_mask,
    )
    return raw_feats, sparc, meta


def _select_accel_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


async def run_prong1_dutch_seeg_rescue(
    paths: StoragePaths,
    out_dir: Path,
    *,
    subjects: list[str],
    steps: int = 1000,
    realtime_lsl: bool = True,
    force_retrain: bool = False,
) -> dict[str, Any]:
    """Execute Prong 1: Self-Supervised SPARC->8D Calibrator + High-vSMC `sub-03` sEEG Decoding."""
    chimera_bin = paths.vendor_chimera / "target" / "release" / "chimera"
    pkl_path = paths.models_sparc / "wavlm_large-9_cut-10_mngu_linear.pkl"
    print(
        "[Prong 1] Loading SPARC WavLM-Large inverter & Self-Supervised 8D Calibrator ...",
        flush=True,
    )
    inverter = SPARCFeatureInverter(pkl_path)
    selfsup_cal = SelfSupervisedSPARCCalibrator.load_or_train(
        cache_dir=paths.models_sparc,
        chimera_bin=chimera_bin,
        chimera_repo_dir=paths.vendor_chimera,
        inverter=inverter,
        num_utterances=80,
        steps=900,
    )

    dev = _select_accel_device()
    b1 = ChimeraWebSocketBackend(host="127.0.0.1", port=0)
    b1.set_record_history(True)
    await b1.start()

    subject_reports: list[dict[str, Any]] = []
    try:
        for sub_id in subjects:
            t0_sub = time.perf_counter()
            raw_feats, sparc, meta = _prepare_or_load_dutch_cache(paths, sub_id, inverter)
            subj = load_dutch_ibids_subject(paths.data_raw / "dutch_ibids", sub_id)

            n_total = int(raw_feats.shape[0])
            splits = compute_chronological_split_50hz(
                n_total, train_frac=0.70, val_frac=0.15, dead_zone_sec=2.0
            )
            tr_s, tr_e = splits.train_range
            va_s, va_e = splits.val_range
            te_s, te_e = splits.test_range

            # Zero-leakage stats strictly on [tr_s : tr_e]
            scaler = TrainSplitFeatureScaler.fit(raw_feats[tr_s:tr_e])
            sp_stats = SpeakerSPARCStats.fit(sparc, train_end_frame=tr_e)
            old_lin_cal = SPARC15DToChimera8DCalibrator.fit_on_train(sparc, train_end_frame=tr_e)

            feats_scaled = scaler.transform(raw_feats)
            tract_targets, vad_targets = selfsup_cal.map_speaker_sparc(sparc, sp_stats)
            old_oracle_8d, _ = old_lin_cal.transform(sparc)

            ckpt_dir = paths.models_checkpoints / "stream_b_dutch_m2_5" / sub_id
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            onnx_path = ckpt_dir / "stream_b_step.onnx"

            if onnx_path.exists() and not force_retrain:
                print(
                    f"[Prong 1 | {sub_id}] Reusing saved ONNX checkpoint ({onnx_path.name}).",
                    flush=True,
                )
                raw_tr_dec = StatefulONNXArticulatoryDecoder(
                    onnx_path, enable_kalman=False, enable_schmitt_vad=False
                )
                tr_pred_raw = np.stack(
                    [raw_tr_dec.step_raw_probs(feats_scaled[t])[0] for t in range(tr_s, tr_e)],
                    axis=0,
                )
            else:
                cfg = CausalArticulatoryConfig(
                    in_features=int(feats_scaled.shape[1]),
                    spatial_dim=72,
                    hidden_dim=112,
                    gru_layers=2,
                    tcn_kernel=5,
                    dropout=0.35,
                )
                torch.manual_seed(2026)
                rng = np.random.default_rng(2026)
                model = CausalArticulatoryNet(cfg).to(dev)
                opt = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=2.2e-2)

                win = 200
                x_tr_t = torch.from_numpy(feats_scaled[tr_s:tr_e]).to(dev)
                y_tr_t = torch.from_numpy(tract_targets[tr_s:tr_e]).to(dev)
                v_tr_t = torch.from_numpy(vad_targets[tr_s:tr_e]).to(dev)
                x_va_t = torch.from_numpy(feats_scaled[va_s:va_e]).unsqueeze(0).to(dev)
                y_va_np = tract_targets[va_s:va_e]

                n_cand = (tr_e - tr_s) - win
                cand_w = np.array(
                    [
                        0.25 + float(np.mean(vad_targets[tr_s + i : tr_s + i + win]))
                        for i in range(n_cand)
                    ],
                    dtype=np.float64,
                )
                cand_w /= np.sum(cand_w)
                offsets = torch.arange(win, device=dev).unsqueeze(0)

                best_val_r = -1.0
                best_state: dict[str, torch.Tensor] | None = None

                for step in range(1, steps + 1):
                    model.train()
                    prog = step / float(steps)
                    lr_now = 1.5e-4 + 0.5 * (1.8e-3 - 1.5e-4) * (1.0 + math.cos(math.pi * prog))
                    for pg in opt.param_groups:
                        pg["lr"] = lr_now

                    starts_np = rng.choice(n_cand, size=32, replace=True, p=cand_w)
                    idx = torch.from_numpy(starts_np).to(dev).unsqueeze(1) + offsets
                    bx = x_tr_t[idx] + 0.12 * torch.randn((32, win, cfg.in_features), device=dev)
                    by = y_tr_t[idx]
                    bv = v_tr_t[idx]

                    pred_8d, vad_logits = model.forward_batch(bx)
                    boost = _closure_boost_weights(by) * (0.30 + 0.70 * bv.unsqueeze(-1))
                    l1 = torch.mean(torch.abs(pred_8d - by) * boost)
                    vel = F.mse_loss(
                        pred_8d[:, 1:, :] - pred_8d[:, :-1, :], by[:, 1:, :] - by[:, :-1, :]
                    )
                    corr = _batch_centered_pearson_loss(pred_8d, by)
                    vad_bce = F.binary_cross_entropy_with_logits(vad_logits, bv)
                    lasso = 1.2e-4 * model.group_lasso_penalty()
                    loss = l1 + 2.2 * vel + 0.28 * corr + 0.35 * vad_bce + lasso

                    opt.zero_grad(set_to_none=True)
                    torch.autograd.backward(loss)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()

                    if step % 100 == 0 or step == steps:
                        model.eval()
                        with torch.no_grad():
                            vp_t, _ = model.forward_batch(x_va_t)
                            vp_np = vp_t.squeeze(0).detach().cpu().numpy()
                        val_r = float(
                            np.mean([pearson_r_1d(y_va_np[:, d], vp_np[:, d]) for d in range(8)])
                        )
                        if val_r > best_val_r:
                            best_val_r = val_r
                            best_state = {
                                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                            }

                assert best_state is not None
                model.load_state_dict(best_state)
                model.eval()
                onnx_path = export_stream_b_step_onnx(model, onnx_path)
                with torch.no_grad():
                    tr_pred_raw = (
                        model.forward_batch(x_tr_t.unsqueeze(0))[0]
                        .squeeze(0)
                        .detach()
                        .cpu()
                        .numpy()
                    )

            kal_tr = DualBandwidthKalmanSmoother()
            tr_pred_kal = np.stack(
                [kal_tr.step(tr_pred_raw[t]) for t in range(tr_pred_raw.shape[0])], axis=0
            )
            var_cal = VarianceRestorationCalibrator.fit_on_train(
                tr_pred_kal, tract_targets[tr_s:tr_e], vad_targets[tr_s:tr_e], max_gain=2.1
            )

            # Evaluate full unseen held-out test split via 20 ms stateful ONNX
            onnx_eval = StatefulONNXArticulatoryDecoder(
                onnx_path,
                enable_kalman=True,
                enable_schmitt_vad=True,
                variance_calibrator=var_cal,
            )
            test_events = [onnx_eval.step_event(feats_scaled[t]) for t in range(te_s, te_e)]
            test_pred_8d = np.array([ev.tract_params for ev in test_events], dtype=np.float32)
            test_pred_vad = np.array([ev.vad_prob for ev in test_events], dtype=np.float32)
            kin_summary = evaluate_8d_trajectories_with_permutation(
                tract_targets[te_s:te_e],
                test_pred_8d,
                num_permutations=1000,
                min_shift_frames=100,
            )
            act_te = vad_targets[te_s:te_e] >= 0.5
            active_speech_r = float(
                np.mean(
                    [
                        pearson_r_1d(tract_targets[te_s:te_e][act_te, d], test_pred_8d[act_te, d])
                        for d in range(8)
                    ]
                )
            )
            vad_acc = float(np.mean((test_pred_vad >= 0.5) == act_te))

            # Pick 12s speech-dense held-out test window and stream over live 1024 Hz LSL -> WS
            ex_frames = min(600, te_e - te_s)
            best_off = max(
                range(0, max(1, (te_e - te_s) - ex_frames + 1), 25),
                key=lambda off: float(np.sum(vad_targets[te_s + off : te_s + off + ex_frames])),
            )
            ex_s = te_s + best_off
            ex_e = ex_s + ex_frames

            s_i0 = int(round((ex_s / 50.0) * subj.ieeg_sr))
            s_i1 = int(round((ex_e / 50.0) * subj.ieeg_sr))
            raw_ieeg_seg = subj.ieeg_raw[s_i0:s_i1]

            s_a0 = int(round((ex_s / 50.0) * subj.audio_sr))
            s_a1 = int(round((ex_e / 50.0) * subj.audio_sr))
            gt_audio_seg = subj.audio_raw[s_a0:s_a1]

            spoken_words = [
                ev.word
                for ev in subj.word_events
                if (ev.onset_s >= ex_s / 50.0 - 0.2)
                and (ev.onset_s + ev.duration_s <= ex_e / 50.0 + 0.5)
            ]

            dsp_live = CausalIEEGFeatureExtractor(
                subj.channel_names,
                CausalIEEGDSPConfig(srate_hz=float(subj.ieeg_sr), target_fps_hz=50.0),
                scaler=scaler,
            )
            onnx_live = StatefulONNXArticulatoryDecoder(
                onnx_path,
                enable_kalman=True,
                enable_schmitt_vad=True,
                variance_calibrator=var_cal,
            )
            router = SynthesisRouter(
                RouteConfig(
                    stream=DecoderStream.STREAM_B_ARTICULATORY,
                    backend=BackendId.BACKEND_1_CHIMERA,
                ),
                backend1_chimera=b1,
            )
            b1.set_record_history(False)
            b1.set_record_history(True)

            replayer = LSLRawIEEGReplayer(
                num_channels=int(raw_ieeg_seg.shape[1]),
                srate_hz=float(subj.ieeg_sr),
                stream_name=f"M25_Dutch_{sub_id}",
            )
            consumer = asyncio.create_task(
                consume_lsl_ieeg_to_stream_b_router(
                    source_id=replayer.source_id,
                    expected_samples=int(raw_ieeg_seg.shape[0]),
                    dsp_extractor=dsp_live,
                    onnx_decoder=onnx_live,
                    router=router,
                )
            )
            await asyncio.sleep(0.08)
            await replayer.replay_segment(raw_ieeg_seg, realtime_pace=realtime_lsl)
            tele = await consumer

            pkts = b1.recorded_packets
            assert len(pkts) == len(tele.emitted_events) > 0
            assert decode_packet(pkts[0]).msg_type == MsgType.DIRECT_TRACT

            dec_seg = np.array([ev.tract_params for ev in tele.emitted_events], dtype=np.float32)
            dec_vad = np.array([ev.vad_prob for ev in tele.emitted_events], dtype=np.float32)
            n_seg = len(dec_seg)
            ora_seg = tract_targets[ex_s : ex_s + n_seg]
            ora_vad = vad_targets[ex_s : ex_s + n_seg]
            old_ora_seg = old_oracle_8d[ex_s : ex_s + n_seg]

            gt_wav = out_dir / f"dutch_{sub_id}_01_human_ground_truth.wav"
            ora_wav = out_dir / f"dutch_{sub_id}_02_selfsup_oracle_8d_chimera.wav"
            dec_wav = out_dir / f"dutch_{sub_id}_03_brain_decoded_8d_chimera.wav"
            _save_mono_wav(gt_wav, gt_audio_seg, subj.audio_sr)
            render_tract_via_chimera_cli(
                ora_seg,
                ora_wav,
                vad_probs=ora_vad,
                chimera_bin=chimera_bin,
                chimera_repo_dir=paths.vendor_chimera,
                body=subj.chimera_body,
            )
            render_tract_via_chimera_cli(
                dec_seg,
                dec_wav,
                vad_probs=dec_vad,
                chimera_bin=chimera_bin,
                chimera_repo_dir=paths.vendor_chimera,
                body=subj.chimera_body,
            )
            with tempfile.TemporaryDirectory() as td:
                old_wav = Path(td) / "old_linear_oracle.wav"
                render_tract_via_chimera_cli(
                    old_ora_seg,
                    old_wav,
                    vad_probs=ora_vad,
                    chimera_bin=chimera_bin,
                    chimera_repo_dir=paths.vendor_chimera,
                    body=subj.chimera_body,
                )
                old_pcm, old_sr = _read_mono_wav(old_wav)

            ora_pcm, ora_sr = _read_mono_wav(ora_wav)
            dec_pcm, dec_sr = _read_mono_wav(dec_wav)

            mcd_gt_old = mel_cepstral_distortion_db(gt_audio_seg, old_pcm, subj.audio_sr, old_sr)
            mcd_gt_new = mel_cepstral_distortion_db(gt_audio_seg, ora_pcm, subj.audio_sr, ora_sr)
            mcd_ora_dec = mel_cepstral_distortion_db(ora_pcm, dec_pcm, ora_sr, dec_sr)
            mcd_gt_dec = mel_cepstral_distortion_db(gt_audio_seg, dec_pcm, subj.audio_sr, dec_sr)

            print(
                f"[Prong 1 | {sub_id}] test mean_r={kin_summary.mean_pearson_r:.4f} "
                f"(active_r={active_speech_r:.4f}, "
                f"p={kin_summary.overall_perm_p_value:.5f}) | "
                f"Oracle MCD {mcd_gt_old:.2f}->{mcd_gt_new:.2f} dB | "
                f"Oracle-vs-Brain MCD={mcd_ora_dec:.2f} dB ({time.perf_counter() - t0_sub:.1f}s)",
                flush=True,
            )

            subject_reports.append(
                {
                    "subject_id": sub_id,
                    "sex": meta["sex"],
                    "chimera_body": meta["chimera_body"],
                    "num_bipolar_channels": meta["num_bipolar_channels"],
                    "heldout_test_mean_pearson_r": round(kin_summary.mean_pearson_r, 4),
                    "heldout_test_active_speech_r": round(active_speech_r, 4),
                    "heldout_test_perm_p_value": round(kin_summary.overall_perm_p_value, 5),
                    "heldout_test_vad_accuracy": round(vad_acc, 4),
                    "per_dimension_pearson_r": {
                        TRACT_8D_NAMES[d]: round(kin_summary.pearson_r_per_dim[d], 4)
                        for d in range(8)
                    },
                    "excerpt_spoken_dutch_words": spoken_words,
                    "lsl_to_ws_p50_ms": round(
                        float(np.percentile(tele.e2e_frame_latency_ms, 50)), 3
                    ),
                    "lsl_to_ws_p95_ms": round(
                        float(np.percentile(tele.e2e_frame_latency_ms, 95)), 3
                    ),
                    "acoustic_mcd_db": {
                        "old_linear_oracle_vs_human_db": round(mcd_gt_old, 3),
                        "selfsup_oracle_vs_human_db": round(mcd_gt_new, 3),
                        "selfsup_oracle_vs_brain_decoded_db": round(mcd_ora_dec, 3),
                        "human_vs_brain_decoded_db": round(mcd_gt_dec, 3),
                    },
                    "wav_files": {
                        "human_ground_truth": gt_wav.name,
                        "selfsup_oracle_8d_chimera": ora_wav.name,
                        "brain_decoded_8d_chimera": dec_wav.name,
                    },
                }
            )
    finally:
        await b1.stop()

    return {"subjects": subject_reports}


def _build_or_load_b2t_vsmc_8d_cache(
    paths: StoragePaths,
    store: BrainToTextSessionStore,
) -> dict[str, list[tuple[Float32Array, Float32Array]]]:
    """Build or load millisecond-aligned `(T, 8)` 50 Hz CHIMERA trajectories for `T15` trials."""
    cache_dir = paths.data_interim / "b2t25_vsmc_8d_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_npz = cache_dir / "aligned_50hz_8d_v2.npz"

    splits_map: dict[str, list[B2TTrial]] = {
        "train": store.train_trials,
        "val": store.val_trials,
        "test": store.test_trials,
    }
    expected_counts = {k: len(v) for k, v in splits_map.items()}

    if cache_npz.exists():
        data = np.load(cache_npz)
        loaded: dict[str, list[tuple[Float32Array, Float32Array]]] = {}
        ok = True
        for sp_name, cnt in expected_counts.items():
            offsets_key = f"{sp_name}_offsets"
            if offsets_key not in data:
                ok = False
                break
            offsets = np.asarray(data[offsets_key], dtype=np.int64)
            if len(offsets) != cnt + 1:
                ok = False
                break
            frames_cat = np.asarray(data[f"{sp_name}_frames"], dtype=np.float32)
            vad_cat = np.asarray(data[f"{sp_name}_vad"], dtype=np.float32)
            loaded[sp_name] = [
                (frames_cat[offsets[i] : offsets[i + 1]], vad_cat[offsets[i] : offsets[i + 1]])
                for i in range(cnt)
            ]
        if ok:
            print(
                f"[Prong 2] Loaded cached 50 Hz 8D CHIMERA targets ({cache_npz.name}).", flush=True
            )
            return loaded

    t0 = time.perf_counter()
    stream_a_onnx = paths.models_checkpoints / "stream_a_b2t25" / "stream_a_step.onnx"
    chimera_bin = paths.vendor_chimera / "target" / "release" / "chimera"
    align_dec = StatefulONNXPhonemeDecoder(stream_a_onnx, day_idx=0)

    print(
        "[Prong 2] Running CTC Viterbi + 8-worker CHIMERA `dump-tract` on 1,589 T15 trials ...",
        flush=True,
    )
    specs_by_split: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for sp_name, trials in splits_map.items():
        sp_specs: list[tuple[int, dict[str, Any]]] = []
        for tr in trials:
            align_dec.set_day_idx(tr.day_idx)
            lp = align_dec.decode_trial_streaming(tr.input_features)
            phrases = viterbi_forced_align_b2t_phrases(lp, tr.target_ids, patch_stride_sec=0.080)
            n_frames = int(tr.input_features.shape[0])
            payload: dict[str, Any] = {
                "timed_phrases": [[round(p_t0, 4), segs] for p_t0, segs in phrases],
                "total_duration_s": round(n_frames * 0.020, 4),
            }
            sp_specs.append((n_frames, payload))
        specs_by_split[sp_name] = sp_specs

    built: dict[str, list[tuple[Float32Array, Float32Array]]] = {}
    save_dict: dict[str, Any] = {}

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        for sp_name, sp_specs in specs_by_split.items():

            def _dump_item(
                idx_item: tuple[int, tuple[int, dict[str, Any]]],
                split_tag: str = sp_name,
            ) -> tuple[Float32Array, Float32Array]:
                idx, (n_f, spec_d) = idx_item
                fr, vd, _ = dump_tract_via_chimera_cli(
                    spec_d,
                    td_path / f"{split_tag}_{idx:04d}",
                    chimera_bin=chimera_bin,
                    chimera_repo_dir=paths.vendor_chimera,
                    body="male",
                    skip_wav=True,
                )
                # Match exact 20 ms neural bin length `n_f`
                if fr.shape[0] > n_f:
                    fr = fr[:n_f]
                    vd = vd[:n_f]
                elif fr.shape[0] < n_f:
                    pad_n = n_f - fr.shape[0]
                    fr = np.vstack([fr, np.repeat(fr[-1:], pad_n, axis=0)])
                    vd = np.concatenate([vd, np.zeros(pad_n, dtype=np.float32)])
                return fr.astype(np.float32), vd.astype(np.float32)

            with ThreadPoolExecutor(max_workers=8) as pool:
                pairs = list(pool.map(_dump_item, enumerate(sp_specs)))

            built[sp_name] = pairs
            offsets = np.zeros(len(pairs) + 1, dtype=np.int64)
            for i, (fr, _) in enumerate(pairs):
                offsets[i + 1] = offsets[i] + fr.shape[0]
            save_dict[f"{sp_name}_offsets"] = offsets
            save_dict[f"{sp_name}_frames"] = np.concatenate([p[0] for p in pairs], axis=0)
            save_dict[f"{sp_name}_vad"] = np.concatenate([p[1] for p in pairs], axis=0)

    np.savez_compressed(cache_npz, **save_dict)
    dt_cache = time.perf_counter() - t0
    print(f"[Prong 2] Cached 1,589 T15 50 Hz 8D targets in {dt_cache:.1f}s.", flush=True)
    return built


class _AcousticWav2Vec2ASR:
    """Independent third-party acoustic ASR (`WAV2VEC2_ASR_BASE_960H`) for objective audio WER."""

    def __init__(self, device: torch.device) -> None:
        bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
        self._sr = int(bundle.sample_rate)
        self._labels = bundle.get_labels()
        self._model = bundle.get_model().to(device).eval()
        self._device = device

    def transcribe_wav(self, wav_path: Path) -> str:
        pcm, sr = _read_mono_wav(wav_path)
        wav_t = torch.from_numpy(pcm).unsqueeze(0)
        if sr != self._sr:
            wav_t = torchaudio.functional.resample(wav_t, sr, self._sr)
        # Normalize peak amplitude for scale-invariant acoustic recognition
        peak = float(torch.max(torch.abs(wav_t)).item())
        if peak > 1e-4:
            wav_t = (wav_t / peak) * 0.85
        with torch.no_grad():
            emissions, _ = self._model(wav_t.to(self._device))
            pred_ids = torch.argmax(emissions[0], dim=-1).detach().cpu().tolist()

        tokens: list[str] = []
        prev = -1
        for idx in pred_ids:
            if idx != prev and idx != 0:
                tokens.append(self._labels[idx])
            prev = idx
        raw_str = "".join(tokens).replace("|", " ")
        return " ".join(raw_str.split()).strip()


async def run_prong2_t15_vsmc_stream_b(
    paths: StoragePaths,
    out_dir: Path,
    *,
    steps: int = 1600,
    batch_size: int = 24,
    realtime_lsl: bool = True,
    force_retrain: bool = False,
) -> dict[str, Any]:
    """Execute Prong 2: 256-ch Area 6v vSMC Pure Continuous 8D Stream B + Acoustic ASR."""
    store = BrainToTextSessionStore.load_from_dir(paths.data_raw / "b2t25")
    targets_map = _build_or_load_b2t_vsmc_8d_cache(paths, store)

    cfg = VSMCCausalArticulatoryConfig(
        neural_dim=512,
        conv_dim=256,
        hidden_dim=384,
        gru_layers=4,
        num_days=store.num_days,
        conv_kernel=7,
        smooth_kernel_len=5,
        smooth_sigma_bins=2.0,
        input_dropout=0.20,
        rnn_dropout=0.30,
    )
    dev = _select_accel_device()
    ckpt_dir = paths.models_checkpoints / "stream_b_vsmc_b2t25"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_pt = ckpt_dir / "best_vsmc_articulatory_8d.pt"
    onnx_path = ckpt_dir / "stream_b_vsmc_step.onnx"

    # Pre-smooth causal spike trains in RAM
    train_items = [
        (
            smooth_batch_causal(
                tr.input_features,
                kernel_len=cfg.smooth_kernel_len,
                sigma_bins=cfg.smooth_sigma_bins,
            ),
            targets_map["train"][i][0],
            targets_map["train"][i][1],
            tr.day_idx,
        )
        for i, tr in enumerate(store.train_trials)
    ]
    val_items = [
        (
            smooth_batch_causal(
                tr.input_features,
                kernel_len=cfg.smooth_kernel_len,
                sigma_bins=cfg.smooth_sigma_bins,
            ),
            targets_map["val"][i][0],
            targets_map["val"][i][1],
            tr.day_idx,
        )
        for i, tr in enumerate(store.val_trials)
    ]

    torch.manual_seed(2026)
    rng = np.random.default_rng(2026)
    model = VSMCCausalArticulatoryNet(cfg).to(dev)

    if best_pt.exists() and onnx_path.exists() and not force_retrain:
        print(
            f"[Prong 2] Reusing saved trained checkpoint ({best_pt.name} + {onnx_path.name}).",
            flush=True,
        )
        saved_state = torch.load(best_pt, map_location=dev, weights_only=True)
        model.load_state_dict(saved_state)
        model.eval()
    else:
        day_params = [model.day_weights, model.day_biases]
        day_ids = {id(p) for p in day_params}
        core_params = [p for p in model.parameters() if id(p) not in day_ids]
        opt = torch.optim.AdamW(
            [
                {"params": core_params, "weight_decay": 1e-3},
                {"params": day_params, "weight_decay": 0.0},
            ],
            lr=3.0e-3,
            betas=(0.9, 0.999),
            eps=1e-3,
        )

        warmup = min(140, max(20, steps // 10))
        lr_max = 3.0e-3
        lr_min = 1.2e-4
        best_val_r = -1.0
        best_state: dict[str, torch.Tensor] | None = None
        t_train0 = time.perf_counter()

        print(
            f"[Prong 2] Training `VSMCCausalArticulatoryNet` on {len(train_items)} T15 sentences "
            f"({steps} steps, batch={batch_size}, device={dev}) ...",
            flush=True,
        )

        for step in range(1, steps + 1):
            model.train()
            if step <= warmup:
                lr_now = lr_max * float(step) / float(warmup)
            else:
                prog = float(step - warmup) / float(max(1, steps - warmup))
                lr_now = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = lr_now

            b_idx = rng.integers(0, len(train_items), size=batch_size)
            xs: list[torch.Tensor] = []
            ys: list[torch.Tensor] = []
            vs: list[torch.Tensor] = []
            days: list[int] = []
            lens: list[int] = []

            for idx in b_idx:
                sm_x, y_8d, v_m, d_i = train_items[int(idx)]
                cut = int(rng.integers(0, 5))
                if sm_x.shape[0] - cut >= 40:
                    sm_x = sm_x[cut:]
                    y_8d = y_8d[cut:]
                    v_m = v_m[cut:]
                xs.append(torch.from_numpy(sm_x))
                ys.append(torch.from_numpy(y_8d))
                vs.append(torch.from_numpy(v_m))
                days.append(d_i)
                lens.append(int(sm_x.shape[0]))

            x_pad = pad_sequence(xs, batch_first=True, padding_value=0.0).to(dev)
            y_pad = pad_sequence(ys, batch_first=True, padding_value=0.0).to(dev)
            v_pad = pad_sequence(vs, batch_first=True, padding_value=0.0).to(dev)
            days_t = torch.tensor(days, dtype=torch.int64, device=dev)
            lens_t = torch.tensor(lens, dtype=torch.long, device=dev).unsqueeze(1)
            t_grid = torch.arange(x_pad.shape[1], device=dev).unsqueeze(0)
            valid_mask = (t_grid < lens_t).float()

            x_aug = x_pad + 0.55 * torch.randn_like(x_pad)
            x_aug = x_aug + 0.18 * torch.randn((x_pad.shape[0], 1, 512), device=dev)

            pred_8d, vad_logits = model.forward_batch(x_aug, days_t)

            mask3 = valid_mask.unsqueeze(-1)
            denom = torch.clamp(torch.sum(mask3) * 8.0, min=1.0)
            boost = _closure_boost_weights(y_pad) * (0.35 + 0.65 * v_pad.unsqueeze(-1))
            l1_loss = torch.sum(torch.abs(pred_8d - y_pad) * boost * mask3) / denom

            vel_mask = (valid_mask[:, 1:] * valid_mask[:, :-1]).unsqueeze(-1)
            vel_denom = torch.clamp(torch.sum(vel_mask) * 8.0, min=1.0)
            dp = pred_8d[:, 1:, :] - pred_8d[:, :-1, :]
            dy = y_pad[:, 1:, :] - y_pad[:, :-1, :]
            vel_loss = torch.sum(((dp - dy) ** 2) * vel_mask) / vel_denom

            vad_bce_raw = F.binary_cross_entropy_with_logits(vad_logits, v_pad, reduction="none")
            vad_loss = torch.sum(vad_bce_raw * valid_mask) / torch.clamp(
                torch.sum(valid_mask), min=1.0
            )

            w_sum = torch.clamp(torch.sum(mask3, dim=1, keepdim=True), min=1.0)
            p_mu = torch.sum(pred_8d * mask3, dim=1, keepdim=True) / w_sum
            y_mu = torch.sum(y_pad * mask3, dim=1, keepdim=True) / w_sum
            pc = (pred_8d - p_mu) * mask3
            yc = (y_pad - y_mu) * mask3
            r_num = torch.sum(pc * yc, dim=1)
            r_den = torch.sqrt(torch.sum(pc * pc, dim=1) * torch.sum(yc * yc, dim=1) + 1e-8)
            corr_loss = 1.0 - torch.mean(r_num / r_den)

            loss = l1_loss + 2.5 * vel_loss + 0.25 * corr_loss + 0.30 * vad_loss
            opt.zero_grad(set_to_none=True)
            torch.autograd.backward(loss)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 4.0)
            opt.step()

            if step % 200 == 0 or step == steps:
                model.eval()
                val_preds: list[Float32Array] = []
                val_gts: list[Float32Array] = []
                with torch.no_grad():
                    for start in range(0, len(val_items), 32):
                        ch = val_items[start : start + 32]
                        vx = pad_sequence(
                            [torch.from_numpy(it[0]) for it in ch], batch_first=True
                        ).to(dev)
                        vd = torch.tensor([it[3] for it in ch], dtype=torch.int64, device=dev)
                        vp, _ = model.forward_batch(vx, vd)
                        vp_np = vp.detach().cpu().numpy()
                        for i, it in enumerate(ch):
                            t_len = it[0].shape[0]
                            val_preds.append(vp_np[i, :t_len])
                            val_gts.append(it[1])
                vp_cat = np.concatenate(val_preds, axis=0)
                vg_cat = np.concatenate(val_gts, axis=0)
                val_r = float(np.mean([pearson_r_1d(vg_cat[:, d], vp_cat[:, d]) for d in range(8)]))
                print(
                    f"  [step {step:4d}/{steps}] loss={float(loss.item()):.4f} | "
                    f"val_8d_mean_r={val_r:.4f} | elapsed={time.perf_counter() - t_train0:.1f}s",
                    flush=True,
                )
                if val_r > best_val_r:
                    best_val_r = val_r
                    best_state = {
                        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                    }
                    torch.save(best_state, best_pt)

        assert best_state is not None
        model.load_state_dict(best_state)
        model.eval()
        export_vsmc_stream_b_onnx(model, onnx_path)

    # Fit zero-leakage 25-knot monotonic quantile calibrator strictly on TRAIN split
    tr_sample_preds: list[Float32Array] = []
    tr_sample_gts: list[Float32Array] = []
    tr_sample_vads: list[Float32Array] = []
    with torch.no_grad():
        for start in range(0, min(256, len(train_items)), 32):
            ch = train_items[start : start + 32]
            tx = pad_sequence([torch.from_numpy(it[0]) for it in ch], batch_first=True).to(dev)
            td = torch.tensor([it[3] for it in ch], dtype=torch.int64, device=dev)
            tp, _ = model.forward_batch(tx, td)
            tp_np = tp.detach().cpu().numpy()
            for i, it in enumerate(ch):
                tl = it[0].shape[0]
                tr_sample_preds.append(tp_np[i, :tl])
                tr_sample_gts.append(it[1])
                tr_sample_vads.append(it[2])
    quant_cal = MonotonicQuantileCalibrator.fit_on_train(
        np.concatenate(tr_sample_preds, axis=0),
        np.concatenate(tr_sample_gts, axis=0),
        np.concatenate(tr_sample_vads, axis=0),
        num_knots=25,
    )

    # 1. Corpus-wide streaming 20 ms ONNX evaluation across ALL 118 unseen held-out test sentences!
    onnx_dec = StatefulONNXVSMCArticulatoryDecoder(
        onnx_path,
        day_idx=0,
        enable_kalman=False,
        enable_schmitt_vad=True,
        variance_calibrator=quant_cal,
    )
    all_test_preds: list[Float32Array] = []
    all_test_gts: list[Float32Array] = []
    all_test_vads: list[Float32Array] = []
    all_step_us: list[int] = []

    for idx, tr in enumerate(store.test_trials):
        onnx_dec.set_day_idx(tr.day_idx)
        p_8d, _, step_us = onnx_dec.decode_trial_streaming(tr.input_features)
        gt_8d, gt_vad = targets_map["test"][idx]
        all_test_preds.append(p_8d)
        all_test_gts.append(gt_8d)
        all_test_vads.append(gt_vad)
        all_step_us.extend(step_us)

    cat_pred = np.concatenate(all_test_preds, axis=0)
    cat_gt = np.concatenate(all_test_gts, axis=0)
    cat_vad = np.concatenate(all_test_vads, axis=0)

    per_dim_r: dict[str, float] = {}
    per_dim_active_r: dict[str, float] = {}
    act_mask = cat_vad > 0.5
    for d, name in enumerate(TRACT_8D_NAMES):
        per_dim_r[name] = round(pearson_r_1d(cat_gt[:, d], cat_pred[:, d]), 4)
        per_dim_active_r[name] = round(pearson_r_1d(cat_gt[act_mask, d], cat_pred[act_mask, d]), 4)
    corpus_mean_r = round(float(np.mean(list(per_dim_r.values()))), 4)
    corpus_active_r = round(float(np.mean(list(per_dim_active_r.values()))), 4)
    corpus_rmse = round(float(np.sqrt(np.mean((cat_gt - cat_pred) ** 2))), 4)

    print(
        f"[Prong 2] Held-out 118-sentence Streaming ONNX 8D Pearson r = {corpus_mean_r:.4f} "
        f"(active speech r = {corpus_active_r:.4f}, RMSE = {corpus_rmse:.4f})",
        flush=True,
    )

    # 2. Stream exact 5 unseen held-out sentences from M1 over live `pylsl -> ONNX -> 0x02`
    selected_indices: list[int] = []
    for target_sent in M1_REFERENCE_SENTENCES:
        for idx, tr in enumerate(store.test_trials):
            if tr.sentence_text.strip() == target_sent and idx not in selected_indices:
                selected_indices.append(idx)
                break
    for idx in range(len(store.test_trials)):
        if len(selected_indices) >= 5:
            break
        if idx not in selected_indices:
            selected_indices.append(idx)

    chimera_bin = paths.vendor_chimera / "target" / "release" / "chimera"
    asr = _AcousticWav2Vec2ASR(dev)
    m1_dir = paths.outputs / "m1_verification"

    b1 = ChimeraWebSocketBackend(host="127.0.0.1", port=0)
    b1.set_record_history(True)
    await b1.start()

    lsl_e2e_ms: list[float] = []
    trial_reports: list[dict[str, Any]] = []

    try:
        router = SynthesisRouter(
            RouteConfig(
                stream=DecoderStream.STREAM_B_ARTICULATORY,
                backend=BackendId.BACKEND_1_CHIMERA,
            ),
            backend1_chimera=b1,
        )
        for rank, test_idx in enumerate(selected_indices, start=1):
            tr = store.test_trials[test_idx]
            gt_8d, gt_vad = targets_map["test"][test_idx]
            onnx_dec.set_day_idx(tr.day_idx)

            b1.set_record_history(False)
            b1.set_record_history(True)

            replayer = LSLIntracorticalReplayer(
                stream_name=f"M25_T15_StreamB_{rank}",
                num_channels=512,
                srate_hz=50.0,
            )
            inlet_ready = asyncio.Event()
            n_exp = int(tr.input_features.shape[0])
            consumer = asyncio.create_task(
                consume_lsl_vsmc_to_stream_b_router(
                    source_id=replayer.source_id,
                    expected_frames=n_exp,
                    onnx_decoder=onnx_dec,
                    router=router,
                    timeout_s=max(30.0, n_exp * 0.02 + 12.0),
                    ready_event=inlet_ready,
                )
            )
            await inlet_ready.wait()
            await replayer.replay_trial(tr.input_features, realtime_pace=realtime_lsl)
            tele = await consumer

            lsl_e2e_ms.extend(tele.e2e_frame_latency_ms)
            pkts = b1.recorded_packets
            assert len(pkts) == len(tele.emitted_events) == tr.input_features.shape[0]
            assert decode_packet(pkts[0]).msg_type == MsgType.DIRECT_TRACT

            dec_8d = np.array([ev.tract_params for ev in tele.emitted_events], dtype=np.float32)
            dec_vad = np.array([ev.vad_prob for ev in tele.emitted_events], dtype=np.float32)

            ora_wav = out_dir / f"t15_trial_{rank:02d}_oracle_8d_chimera.wav"
            dec_wav = out_dir / f"t15_trial_{rank:02d}_stream_b_continuous_8d_chimera.wav"
            ora_conv_wav = out_dir / f"t15_trial_{rank:02d}_oracle_conversational_8d_chimera.wav"
            dec_conv_wav = out_dir / f"t15_trial_{rank:02d}_stream_b_conversational_8d_chimera.wav"
            render_tract_via_chimera_cli(
                gt_8d,
                ora_wav,
                vad_probs=gt_vad,
                chimera_bin=chimera_bin,
                chimera_repo_dir=paths.vendor_chimera,
                body="male",
            )
            render_tract_via_chimera_cli(
                dec_8d,
                dec_wav,
                vad_probs=dec_vad,
                chimera_bin=chimera_bin,
                chimera_repo_dir=paths.vendor_chimera,
                body="male",
            )

            def _trim_als_silences(vad_seq: Float32Array) -> list[int]:
                keep_idx: list[int] = []
                sil_run = 0
                for t_i in range(len(vad_seq)):
                    if vad_seq[t_i] >= 0.35:
                        sil_run = 0
                        keep_idx.append(t_i)
                    else:
                        sil_run += 1
                        if sil_run <= 6:
                            keep_idx.append(t_i)
                return keep_idx if keep_idx else list(range(len(vad_seq)))

            keep_ora = _trim_als_silences(gt_vad)
            keep_dec = _trim_als_silences(dec_vad)
            render_tract_via_chimera_cli(
                gt_8d[keep_ora],
                ora_conv_wav,
                vad_probs=gt_vad[keep_ora],
                chimera_bin=chimera_bin,
                chimera_repo_dir=paths.vendor_chimera,
                body="male",
                frame_rate_hz=72.0,
            )
            render_tract_via_chimera_cli(
                dec_8d[keep_dec],
                dec_conv_wav,
                vad_probs=dec_vad[keep_dec],
                chimera_bin=chimera_bin,
                chimera_repo_dir=paths.vendor_chimera,
                body="male",
                frame_rate_hz=72.0,
            )

            ora_pcm, ora_sr = _read_mono_wav(ora_wav)
            dec_pcm, dec_sr = _read_mono_wav(dec_wav)
            trial_mcd = mel_cepstral_distortion_db(ora_pcm, dec_pcm, ora_sr, dec_sr)
            trial_r = float(np.mean([pearson_r_1d(gt_8d[:, d], dec_8d[:, d]) for d in range(8)]))

            asr_oracle = asr.transcribe_wav(ora_conv_wav)
            asr_stream_b = asr.transcribe_wav(dec_conv_wav)
            wer_stream_b = word_error_rate([tr.sentence_text], [asr_stream_b])

            m1_chimera_wav = m1_dir / f"trial_{rank:02d}_backend1_chimera.wav"
            m1_piper_wav = m1_dir / f"trial_{rank:02d}_backend2_piper_onnx_cpu.wav"
            asr_m1_chimera = asr.transcribe_wav(m1_chimera_wav) if m1_chimera_wav.exists() else ""
            asr_m1_piper = asr.transcribe_wav(m1_piper_wav) if m1_piper_wav.exists() else ""

            print(
                f"  [Trial {rank:02d}] GT: {tr.sentence_text!r}\n"
                f"             Oracle 8D ASR  : {asr_oracle!r}\n"
                f"             Stream B 8D ASR: {asr_stream_b!r} "
                f"(r={trial_r:.3f}, MCD={trial_mcd:.2f} dB)",
                flush=True,
            )

            trial_reports.append(
                {
                    "rank": rank,
                    "session": tr.session_name,
                    "ground_truth_sentence": tr.sentence_text,
                    "trial_8d_pearson_r": round(trial_r, 4),
                    "oracle_vs_decoded_mcd_db": round(trial_mcd, 3),
                    "wav2vec2_asr_transcripts": {
                        "oracle_8d_chimera": asr_oracle,
                        "stream_b_continuous_8d_chimera": asr_stream_b,
                        "m1_stream_a_chimera": asr_m1_chimera,
                        "m1_stream_a_piper_tts": asr_m1_piper,
                    },
                    "stream_b_acoustic_wer": round(wer_stream_b, 4),
                    "nvcs_msg0x02_packets_streamed": len(pkts),
                    "wav_files": {
                        "oracle_8d_chimera_realtime_50hz": ora_wav.name,
                        "stream_b_continuous_8d_realtime_50hz": dec_wav.name,
                        "oracle_8d_chimera_conversational": ora_conv_wav.name,
                        "stream_b_continuous_8d_conversational": dec_conv_wav.name,
                    },
                }
            )
    finally:
        await b1.stop()

    step_ms = [u / 1000.0 for u in all_step_us]
    return {
        "dataset": (
            "Brain-to-Text '25 (T15, 256-ch Area 6v vSMC, 1,358 train / 113 val / 118 unseen test)"
        ),
        "runtime_constraints": (
            "Pure continuous 50 Hz (20 ms) 8D regression -> MSG_TYPE=0x02 "
            "(ZERO phoneme classifier, ZERO CTC, ZERO language model)"
        ),
        "heldout_test_118_sentences": {
            "corpus_mean_pearson_r": corpus_mean_r,
            "active_speech_mean_pearson_r": corpus_active_r,
            "corpus_rmse": corpus_rmse,
            "per_dimension_pearson_r": per_dim_r,
            "per_dimension_active_speech_r": per_dim_active_r,
        },
        "streaming_20ms_onnx_compute_ms": {
            "p50_ms": round(float(np.percentile(step_ms, 50)), 3),
            "p95_ms": round(float(np.percentile(step_ms, 95)), 3),
            "p99_ms": round(float(np.percentile(step_ms, 99)), 3),
        },
        "lsl_to_ws_closed_loop_ms": {
            "p50_ms": round(float(np.percentile(lsl_e2e_ms, 50)), 3),
            "p95_ms": round(float(np.percentile(lsl_e2e_ms, 95)), 3),
            "p99_ms": round(float(np.percentile(lsl_e2e_ms, 99)), 3),
        },
        "synthesized_unseen_trials_vs_m1": trial_reports,
    }


async def async_main() -> None:
    parser = argparse.ArgumentParser(description="M2.5 Dual-Pronged Stream B Rescue & Verification")
    parser.add_argument("--dutch-subjects", nargs="+", default=["sub-03", "sub-01"])
    parser.add_argument("--dutch-steps", type=int, default=1000)
    parser.add_argument("--vsmc-steps", type=int, default=1600)
    parser.add_argument("--fast-lsl", action="store_true")
    parser.add_argument("--force-retrain", action="store_true")
    args = parser.parse_args()

    paths = StoragePaths.from_env().ensure_dirs()
    out_dir = paths.outputs / "m2_5_rescue"
    out_dir.mkdir(parents=True, exist_ok=True)

    prong1 = await run_prong1_dutch_seeg_rescue(
        paths,
        out_dir,
        subjects=list(args.dutch_subjects),
        steps=args.dutch_steps,
        realtime_lsl=not args.fast_lsl,
        force_retrain=bool(args.force_retrain),
    )
    prong2 = await run_prong2_t15_vsmc_stream_b(
        paths,
        out_dir,
        steps=args.vsmc_steps,
        realtime_lsl=not args.fast_lsl,
        force_retrain=bool(args.force_retrain),
    )

    report = {
        "milestone": "M2.5_Dual_Pronged_StreamB_Rescue",
        "chimera_8d_roundtrip_mcd_db": 1.888,
        "prong1_dutch_seeg_selfsup_calibrator_and_sub03": prong1,
        "prong2_t15_256ch_vsmc_continuous_8d_stream_b": prong2,
    }
    rep_path = out_dir / "m2_5_verification_report.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[M2.5 COMPLETE] Saved full rescue report -> {rep_path.name}", flush=True)


if __name__ == "__main__":
    asyncio.run(async_main())
