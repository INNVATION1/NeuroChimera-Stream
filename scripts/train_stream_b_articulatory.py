#!/usr/bin/env python3
"""Milestone M2 Trainer: `CausalArticulatoryNet` on `SingleWordProductionDutch-iBIDS` (`MPS`).

Pipeline (strictly zero temporal leakage):
  1. Loads `1024 Hz` continuous sEEG + `48 kHz` speech audio from NWB (`sub-01`, `sub-02`).
  2. Extracts unscaled `50 Hz` strictly causal multi-subband sEEG features (`70-105 Hz` HG,
     `105-150 Hz` HG, `0.5-22 Hz` LF motor) and offline `SPARC` WavLM-9 15D acoustic-kinematics.
  3. Splits chronologically (`70%` train / `2.0 s` dead-zone / `15%` val / `2.0 s` dead-zone /
     `15%` held-out test) and fits BOTH neural feature Z-scaler and `SPARC -> CHIMERA 8D`
     anatomical calibrator strictly on `[0 : train_end]`.
  4. Trains `CausalArticulatoryNet` on Apple M3 Pro `MPS` with physics-aware composite loss
     (weighted L1 + velocity MSE + trajectory cosine-Pearson loss + VAD BCE + Group Lasso),
     selects best checkpoint on `val`, and exports single-step stateful `stream_b_step.onnx`.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

from neurovocal.articulatory_bridge.sparc_to_chimera import (
    SPARC15DFeatures,
    SPARC15DToChimera8DCalibrator,
    SPARCFeatureInverter,
)
from neurovocal.config import StoragePaths
from neurovocal.datasets.dutch_ibids_dataset import (
    compute_chronological_split_50hz,
    load_dutch_ibids_subject,
)
from neurovocal.decoders.stream_b_articulatory import (
    TRACT_8D_NAMES,
    CausalArticulatoryConfig,
    CausalArticulatoryNet,
    DualBandwidthKalmanSmoother,
    StatefulONNXArticulatoryDecoder,
    compute_articulatory_loss,
    export_stream_b_step_onnx,
)
from neurovocal.evaluation.articulatory_metrics import (
    evaluate_8d_trajectories_with_permutation,
    pearson_r_1d,
)
from neurovocal.neuro_dsp.causal_ieeg_dsp import (
    CausalIEEGDSPConfig,
    CausalIEEGFeatureExtractor,
    TrainSplitFeatureScaler,
)

Float32Array = npt.NDArray[np.float32]


def _batch_centered_pearson_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Differentiable `1 - mean_r` across batch windows `(B, T, 8)` to prevent mean collapse."""
    p_c = pred - pred.mean(dim=1, keepdim=True)
    t_c = target - target.mean(dim=1, keepdim=True)
    num = torch.sum(p_c * t_c, dim=1)
    den = torch.sqrt(torch.sum(p_c * p_c, dim=1) * torch.sum(t_c * t_c, dim=1) + 1e-8)
    r_bd = num / den
    out: torch.Tensor = 1.0 - torch.mean(r_bd)
    return out


def prepare_or_load_subject_cache(
    paths: StoragePaths,
    subject_id: str,
    inverter: SPARCFeatureInverter | None,
) -> tuple[Float32Array, SPARC15DFeatures, dict[str, Any], SPARCFeatureInverter | None]:
    """Cache unscaled causal DSP features & SPARC 15D targets in `data/interim/`."""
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
        cached = np.load(npz_path)
        raw_feats = np.asarray(cached["raw_feats"], dtype=np.float32)
        sparc = SPARC15DFeatures(
            ema_12d=np.asarray(cached["ema_12d"], dtype=np.float32),
            pitch_hz=np.asarray(cached["pitch_hz"], dtype=np.float32),
            periodicity=np.asarray(cached["periodicity"], dtype=np.float32),
            loudness=np.asarray(cached["loudness"], dtype=np.float32),
            nasal_ratio=np.asarray(cached["nasal_ratio"], dtype=np.float32),
            vad_mask=np.asarray(cached["vad_mask"], dtype=np.float32),
        )
        return raw_feats, sparc, meta, inverter

    print(f"[{subject_id}] Extracting strictly causal 3-subband sEEG features ...", flush=True)
    raw_feats = dsp.push_samples(subj.ieeg_raw)
    n_frames = int(raw_feats.shape[0])

    if inverter is None:
        pkl_path = paths.models_sparc / "wavlm_large-9_cut-10_mngu_linear.pkl"
        print(f"[{subject_id}] Loading WavLM-Large + SPARC probe ({pkl_path.name}) ...", flush=True)
        inverter = SPARCFeatureInverter(pkl_path)

    dur_aud = subj.audio_raw.size / subj.audio_sr
    print(f"[{subject_id}] Inverting {dur_aud:.1f}s speech audio -> SPARC 15D ...", flush=True)
    sparc = inverter.invert_audio(
        subj.audio_raw,
        subj.audio_sr,
        expected_frames_50hz=n_frames,
    )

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
    print(f"[{subject_id}] Cached {n_frames} aligned 50 Hz frames -> {npz_path.name}", flush=True)
    return raw_feats, sparc, meta, inverter


def train_single_subject(
    paths: StoragePaths,
    subject_id: str,
    inverter: SPARCFeatureInverter | None,
    *,
    steps: int = 900,
    batch_size: int = 32,
    window_frames: int = 200,
    lr: float = 1.8e-3,
    seed: int = 2026,
) -> tuple[dict[str, Any], SPARCFeatureInverter | None]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if torch.cuda.is_available():
        dev = torch.device("cuda")
    elif torch.backends.mps.is_available():
        dev = torch.device("mps")
    else:
        dev = torch.device("cpu")

    raw_feats, sparc, meta, inverter = prepare_or_load_subject_cache(paths, subject_id, inverter)
    n_total = int(raw_feats.shape[0])
    splits = compute_chronological_split_50hz(
        n_total, train_frac=0.70, val_frac=0.15, dead_zone_sec=2.0
    )
    tr_s, tr_e = splits.train_range
    va_s, va_e = splits.val_range
    te_s, te_e = splits.test_range

    # Fit BOTH neural scaler and SPARC->8D calibrator strictly on [tr_s:tr_e] (zero leakage!)
    scaler = TrainSplitFeatureScaler.fit(raw_feats[tr_s:tr_e])
    calibrator = SPARC15DToChimera8DCalibrator.fit_on_train(sparc, train_end_frame=tr_e)

    feats_scaled = scaler.transform(raw_feats)
    tract_targets, vad_targets = calibrator.transform(sparc)

    cfg = CausalArticulatoryConfig(
        in_features=int(feats_scaled.shape[1]),
        spatial_dim=64,
        hidden_dim=96,
        gru_layers=2,
        tcn_kernel=5,
        dropout=0.35,
    )
    model = CausalArticulatoryNet(cfg).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2.5e-2)

    x_train_t = torch.from_numpy(feats_scaled[tr_s:tr_e]).to(dev)
    y_train_t = torch.from_numpy(tract_targets[tr_s:tr_e]).to(dev)
    v_train_t = torch.from_numpy(vad_targets[tr_s:tr_e]).to(dev)

    x_val_t = torch.from_numpy(feats_scaled[va_s:va_e]).unsqueeze(0).to(dev)
    y_val_np = tract_targets[va_s:va_e]

    max_start = int(x_train_t.shape[0]) - window_frames - 1
    win_offsets = torch.arange(window_frames, device=dev).unsqueeze(0)
    best_val_r = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        model.train()
        # Cosine LR decay with 60-step linear warmup
        if step <= 60:
            cur_lr = lr * (step / 60.0)
        else:
            prog = (step - 60) / max(1, steps - 60)
            cur_lr = lr * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        starts_np = rng.integers(0, max_start, size=batch_size)
        idx_grid = torch.from_numpy(starts_np).to(dev).unsqueeze(1) + win_offsets
        bx = x_train_t[idx_grid]
        by = y_train_t[idx_grid]
        bv = v_train_t[idx_grid]

        # Mild Gaussian + channel-mask augmentation against sEEG drift overfitting
        bx = bx + 0.12 * torch.randn_like(bx)
        ch_mask = (torch.rand((batch_size, 1, bx.shape[2]), device=dev) > 0.08).float()
        bx = bx * ch_mask

        optimizer.zero_grad(set_to_none=True)
        pred_tract, pred_vad_logits = model.forward_batch(bx)
        base_loss = compute_articulatory_loss(
            pred_tract,
            pred_vad_logits,
            by,
            bv,
            model,
            vel_weight=2.5,
            vad_weight=0.35,
            group_lasso_weight=2.5e-3,
        )
        corr_loss = _batch_centered_pearson_loss(pred_tract, by)
        loss = base_loss + 0.35 * corr_loss
        loss.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()

        if step % 100 == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                val_pred_t, _ = model.forward_batch(x_val_t)
                val_pred_np = val_pred_t.squeeze(0).detach().cpu().numpy()
            # Apply steady-state Kalman smoother identically to runtime
            kf = DualBandwidthKalmanSmoother()
            val_kf = np.stack(
                [kf.step(val_pred_np[k]) for k in range(val_pred_np.shape[0])], axis=0
            )
            val_eval = evaluate_8d_trajectories_with_permutation(
                y_val_np, val_kf, num_permutations=100, min_shift_frames=80
            )
            if val_eval.mean_pearson_r > best_val_r:
                best_val_r = val_eval.mean_pearson_r
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"[{subject_id} step {step:4d}/{steps}] loss={float(loss.item()):.4f} "
                f"| val_mean_r={val_eval.mean_pearson_r:.4f} (best={best_val_r:.4f})",
                flush=True,
            )

    train_sec = round(time.perf_counter() - t0, 2)
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    out_ckpt_dir = paths.models_checkpoints / "stream_b_dutch" / subject_id
    out_ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"config": cfg, "state_dict": best_state}, out_ckpt_dir / "best_stream_b.pt")

    onnx_path = export_stream_b_step_onnx(model, out_ckpt_dir / "stream_b_step.onnx")
    np.savez(
        out_ckpt_dir / "scaler_and_calibrator.npz",
        feat_mean=scaler.mean,
        feat_std=scaler.std,
        ema_mean=calibrator.ema_mean,
        ema_std=calibrator.ema_std,
        log_f0_min=calibrator.log_f0_min,
        log_f0_max=calibrator.log_f0_max,
        loud_p10=calibrator.loud_p10,
        loud_p95=calibrator.loud_p95,
        train_range=np.array(splits.train_range),
        val_range=np.array(splits.val_range),
        test_range=np.array(splits.test_range),
    )

    # Evaluate exported stateful 20 ms ONNX decoder on held-out unseen test split (1,000 perms!)
    onnx_dec = StatefulONNXArticulatoryDecoder(
        onnx_path, enable_kalman=True, enable_schmitt_vad=True
    )
    onnx_dec.reset_state()
    test_feats = feats_scaled[te_s:te_e]
    test_targets = tract_targets[te_s:te_e]
    test_vad_gt = vad_targets[te_s:te_e]

    pred_events = [onnx_dec.step_event(test_feats[k]) for k in range(test_feats.shape[0])]
    # Use un-gated Kalman trajectory for pure kinematic Pearson r across all 8 dimensions,
    # and also measure VAD accuracy
    onnx_dec_kin = StatefulONNXArticulatoryDecoder(
        onnx_path, enable_kalman=True, enable_schmitt_vad=False
    )
    kin_list = []
    vad_probs_list = []
    kf_eval = DualBandwidthKalmanSmoother()
    for k in range(test_feats.shape[0]):
        raw_8d, v_p, _ = onnx_dec_kin.step_raw_probs(test_feats[k])
        kin_list.append(kf_eval.step(raw_8d))
        vad_probs_list.append(v_p)
    pred_8d_test = np.stack(kin_list, axis=0)
    vad_pred_bin = (np.asarray(vad_probs_list) >= 0.45).astype(np.float32)
    vad_acc = round(float(np.mean(vad_pred_bin == (test_vad_gt > 0.5))), 4)

    perm_summary = evaluate_8d_trajectories_with_permutation(
        test_targets, pred_8d_test, num_permutations=1000, min_shift_frames=120
    )

    # Compute active-speech-only kinematic correlation (disentangling rest-gating vs fine motion)
    active_mask = test_vad_gt > 0.5
    active_r_per_dim = [
        round(
            pearson_r_1d(
                test_targets[active_mask, k].astype(np.float64),
                pred_8d_test[active_mask, k].astype(np.float64),
            ),
            4,
        )
        for k in range(8)
    ]

    # Identify top-5 anatomical sEEG bipolar shafts selected by Group Lasso column L2 norms
    col_norms = torch.sqrt(torch.sum(best_state["spatial_proj.weight"].pow(2), dim=0)).numpy()
    n_bip = meta["num_bipolar_channels"]
    # Sum importance across the 3 subbands (HG_low, HG_high, LF_motor) per bipolar pair
    bip_importance = col_norms[:n_bip] + col_norms[n_bip : 2 * n_bip] + col_norms[2 * n_bip :]
    subj_obj = load_dutch_ibids_subject(paths.data_raw / "dutch_ibids", subject_id)
    bip_pairs = CausalIEEGFeatureExtractor(subj_obj.channel_names).bipolar_pairs
    top_bip_idx = np.argsort(bip_importance)[::-1][:5]
    top_contacts = [bip_pairs[int(i)][2] for i in top_bip_idx]

    summary = {
        "subject_id": subject_id,
        "sex": meta["sex"],
        "chimera_body": meta["chimera_body"],
        "device": str(dev),
        "training_time_s": train_sec,
        "num_bipolar_channels": n_bip,
        "feature_dim": meta["feature_dim"],
        "chronological_frames_50hz": {
            "train": list(splits.train_range),
            "val": list(splits.val_range),
            "test": list(splits.test_range),
            "dead_zone_frames": splits.dead_zone_frames,
        },
        "best_val_mean_pearson_r": best_val_r,
        "heldout_test_vad_accuracy": vad_acc,
        "heldout_test_8d_metrics": {
            "mean_pearson_r": perm_summary.mean_pearson_r,
            "active_speech_only_mean_r": round(float(np.mean(active_r_per_dim)), 4),
            "mean_rmse": perm_summary.mean_rmse,
            "overall_circular_shift_p_value": perm_summary.overall_perm_p_value,
            "per_dimension": {
                TRACT_8D_NAMES[k]: {
                    "pearson_r": perm_summary.pearson_r_per_dim[k],
                    "active_speech_r": active_r_per_dim[k],
                    "rmse": perm_summary.rmse_per_dim[k],
                    "perm_p_value": perm_summary.perm_p_value_per_dim[k],
                }
                for k in range(8)
            },
        },
        "top_selected_bipolar_contacts": top_contacts,
        "emitted_test_frames": len(pred_events),
    }
    (out_ckpt_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)
    return summary, inverter


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stream B CausalArticulatoryNet on MPS")
    parser.add_argument("--subjects", nargs="+", default=["sub-01", "sub-02"])
    parser.add_argument("--steps", type=int, default=900)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    paths = StoragePaths.from_env().ensure_dirs()
    inverter: SPARCFeatureInverter | None = None
    for sub_id in args.subjects:
        _, inverter = train_single_subject(
            paths, sub_id, inverter, steps=args.steps, batch_size=args.batch_size
        )


if __name__ == "__main__":
    main()
