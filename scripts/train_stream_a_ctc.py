#!/usr/bin/env python3
"""Train strictly causal `CausalPhonemeCTCNet` on Brain-to-Text '25 HDF5 sessions (M3 Pro MPS).

Features:
  - Strictly causal half-Gaussian spike smoothing pre-cached in Unified Memory
  - White-noise + constant-offset + random-start-cut augmentations (Card et al., NEJM 2024)
  - Separate AdamW parameter groups (0 weight decay on Day-Specific Linear adapters)
  - MPS-accelerated forward/backward with CPU float32 `F.ctc_loss` stability
  - Automatic best-PER checkpointing + stateful step ONNX export (`stream_a_step.onnx`)
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from neurovocal.config import StoragePaths
from neurovocal.datasets.b2t25_dataset import (
    B2T_BLANK_ID,
    B2TTrial,
    BrainToTextSessionStore,
    phoneme_error_rate,
)
from neurovocal.decoders.stream_a_phoneme_ctc import (
    CausalPhonemeCTCConfig,
    CausalPhonemeCTCNet,
    ctc_greedy_decode_ids,
    export_streaming_step_onnx,
)
from neurovocal.neuro_dsp.causal_b2t_dsp import smooth_batch_causal


def select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        mac_ver = platform.mac_ver()[0]
        major = int(mac_ver.split(".")[0]) if mac_ver and mac_ver[0].isdigit() else 0
        torch_major_minor = tuple(int(x) for x in torch.__version__.split(".")[:2] if x.isdigit())
        # PyTorch >= 2.7 MPS linear uses macOS 15+ MPSNDArray selector; use AMX CPU on macOS 14
        if major >= 15 or torch_major_minor < (2, 7):
            return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def precompute_causal_smoothed_trials(
    trials: list[B2TTrial],
    kernel_len: int,
    sigma_bins: float,
) -> list[tuple[np.ndarray, np.ndarray, int, str]]:
    """Pre-smooth all trials causally in RAM (`(T, 512)`, `target_ids`, `day_idx`, `text`)."""
    cached: list[tuple[np.ndarray, np.ndarray, int, str]] = []
    for tr in trials:
        sm = smooth_batch_causal(
            tr.input_features, kernel_len=kernel_len, sigma_bins=sigma_bins
        )
        cached.append((sm, tr.target_ids, tr.day_idx, tr.sentence_text))
    return cached


def evaluate_split(
    model: CausalPhonemeCTCNet,
    cached_trials: list[tuple[np.ndarray, np.ndarray, int, str]],
    device: torch.device,
    batch_size: int = 32,
) -> tuple[float, float]:
    """Return `(val_ctc_loss, val_per)` over chronologically held-out trials."""
    model.eval()
    refs: list[list[int]] = []
    hyps: list[list[int]] = []
    losses: list[float] = []
    stride = model.cfg.patch_stride

    with torch.no_grad():
        for start in range(0, len(cached_trials), batch_size):
            chunk = cached_trials[start : start + batch_size]
            xs = [torch.from_numpy(item[0]) for item in chunk]
            ys = [torch.from_numpy(item[1]) for item in chunk]
            days = torch.tensor([item[2] for item in chunk], dtype=torch.int64, device=device)

            in_patch_lens = torch.tensor(
                [x.shape[0] // stride for x in xs], dtype=torch.long
            )
            tgt_lens = torch.tensor([y.shape[0] for y in ys], dtype=torch.long)

            x_pad = pad_sequence(xs, batch_first=True, padding_value=0.0).to(device)
            y_cat = torch.cat(ys, dim=0).to(torch.long)

            log_probs, _ = model.forward_batch(x_pad, days)
            lp_cpu = log_probs.float().cpu()  # (B, N_max, 41)

            loss = F.ctc_loss(
                lp_cpu.transpose(0, 1),
                y_cat,
                in_patch_lens,
                tgt_lens,
                blank=B2T_BLANK_ID,
                zero_infinity=True,
            )
            losses.append(float(loss.item()))

            lp_np = lp_cpu.numpy()
            for i, item in enumerate(chunk):
                n_valid = int(in_patch_lens[i].item())
                pred_ids = ctc_greedy_decode_ids(lp_np[i, :n_valid])
                refs.append(item[1].tolist())
                hyps.append(pred_ids)

    mean_loss = float(np.mean(losses)) if losses else 0.0
    per = phoneme_error_rate(refs, hyps)
    return mean_loss, per


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stream A CausalPhonemeCTCNet on B2T25")
    parser.add_argument("--steps", type=int, default=1800, help="Number of training batches")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--lr-max", type=float, default=3.5e-3)
    parser.add_argument("--val-every", type=int, default=200)
    parser.add_argument("--white-noise-std", type=float, default=0.8)
    parser.add_argument("--offset-std", type=float, default=0.2)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.set_num_threads(6)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    paths = StoragePaths.from_env().ensure_dirs()
    b2t_dir = paths.data_raw / "b2t25"
    store = BrainToTextSessionStore.load_from_dir(b2t_dir)
    device = select_device(args.device)

    print(
        f"[DATA] Loaded {store.num_days} sessions ({', '.join(store.session_names)}): "
        f"train={len(store.train_trials)}, val={len(store.val_trials)}, "
        f"test={len(store.test_trials)} | device={device}"
    )

    cfg = CausalPhonemeCTCConfig(
        neural_dim=512,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_days=store.num_days,
        patch_size=14,
        patch_stride=4,
        smooth_kernel_len=5,
        smooth_sigma_bins=2.0,
        input_dropout=0.20,
        rnn_dropout=0.35,
    )

    train_cache = precompute_causal_smoothed_trials(
        store.train_trials, cfg.smooth_kernel_len, cfg.smooth_sigma_bins
    )
    val_cache = precompute_causal_smoothed_trials(
        store.val_trials, cfg.smooth_kernel_len, cfg.smooth_sigma_bins
    )
    test_cache = precompute_causal_smoothed_trials(
        store.test_trials, cfg.smooth_kernel_len, cfg.smooth_sigma_bins
    )

    model = CausalPhonemeCTCNet(cfg).to(device)
    day_params = [model.day_weights, model.day_biases]
    day_param_ids = {id(p) for p in day_params}
    core_params = [p for p in model.parameters() if id(p) not in day_param_ids]

    optimizer = torch.optim.AdamW(
        [
            {"params": core_params, "weight_decay": 1e-3},
            {"params": day_params, "weight_decay": 0.0},
        ],
        lr=args.lr_max,
        betas=(0.9, 0.999),
        eps=1e-3,
    )

    warmup_steps = min(150, max(20, args.steps // 10))
    lr_min = 1e-4

    def set_step_lr(step: int) -> float:
        if step < warmup_steps:
            lr = args.lr_max * float(step + 1) / float(warmup_steps)
        else:
            prog = float(step - warmup_steps) / float(max(1, args.steps - warmup_steps))
            lr = lr_min + 0.5 * (args.lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        return float(lr)

    ckpt_dir = paths.models_checkpoints / "stream_a_b2t25"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_pt = ckpt_dir / "best_causal_phoneme_ctc.pt"
    best_onnx = ckpt_dir / "stream_a_step.onnx"

    best_val_per = 1.0
    history: list[dict[str, float | int]] = []
    t_start = time.perf_counter()
    n_train = len(train_cache)
    stride = cfg.patch_stride

    for step in range(1, args.steps + 1):
        model.train()
        cur_lr = set_step_lr(step - 1)

        batch_indices = rng.integers(0, n_train, size=args.batch_size)
        xs: list[torch.Tensor] = []
        ys: list[torch.Tensor] = []
        day_list: list[int] = []

        for idx in batch_indices:
            sm_np, tgt_np, d_idx, _ = train_cache[int(idx)]
            cut = int(rng.integers(0, 4))
            min_len = cfg.patch_size + stride * 2
            sm_slice = sm_np[cut:] if sm_np.shape[0] - cut >= min_len else sm_np
            xs.append(torch.from_numpy(sm_slice))
            ys.append(torch.from_numpy(tgt_np))
            day_list.append(d_idx)

        in_patch_lens = torch.tensor([x.shape[0] // stride for x in xs], dtype=torch.long)
        tgt_lens = torch.tensor([y.shape[0] for y in ys], dtype=torch.long)
        x_pad = pad_sequence(xs, batch_first=True, padding_value=0.0).to(device)
        days_t = torch.tensor(day_list, dtype=torch.int64, device=device)
        y_cat = torch.cat(ys, dim=0).to(torch.long)

        if args.white_noise_std > 0.0:
            x_pad = x_pad + args.white_noise_std * torch.randn_like(x_pad)
        if args.offset_std > 0.0:
            offset = args.offset_std * torch.randn(
                (x_pad.shape[0], 1, x_pad.shape[2]), device=device, dtype=x_pad.dtype
            )
            x_pad = x_pad + offset

        optimizer.zero_grad(set_to_none=True)
        log_probs, _ = model.forward_batch(x_pad, days_t)
        loss = F.ctc_loss(
            log_probs.float().cpu().transpose(0, 1),
            y_cat,
            in_patch_lens,
            tgt_lens,
            blank=B2T_BLANK_ID,
            zero_infinity=True,
        )
        torch.autograd.backward(loss)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        optimizer.step()

        if step % 50 == 0 or step == 1:
            elapsed = time.perf_counter() - t_start
            print(
                f"[STEP {step:4d}/{args.steps}] train_ctc={loss.item():.4f} | "
                f"lr={cur_lr:.5f} | elapsed={elapsed:.1f}s",
                flush=True,
            )

        if step % args.val_every == 0 or step == args.steps:
            val_loss, val_per = evaluate_split(model, val_cache, device)
            elapsed = time.perf_counter() - t_start
            print(
                f"  --> [VAL @ {step:4d}] val_ctc={val_loss:.4f} | "
                f"val_PER={val_per * 100:.2f}% | best_PER={min(best_val_per, val_per) * 100:.2f}%",
                flush=True,
            )
            history.append(
                {
                    "step": step,
                    "val_ctc_loss": round(val_loss, 4),
                    "val_per": round(val_per, 4),
                    "elapsed_s": round(elapsed, 1),
                }
            )
            if val_per < best_val_per:
                best_val_per = val_per
                torch.save(
                    {
                        "cfg": cfg,
                        "state_dict": model.state_dict(),
                        "session_names": store.session_names,
                        "best_val_per": best_val_per,
                    },
                    best_pt,
                )
                export_streaming_step_onnx(model, best_onnx)

    # Load best checkpoint and evaluate on chronologically held-out TEST split
    best_blob = torch.load(best_pt, map_location=device, weights_only=False)
    model.load_state_dict(best_blob["state_dict"])
    test_loss, test_per = evaluate_split(model, test_cache, device)
    total_s = time.perf_counter() - t_start

    summary = {
        "sessions": list(store.session_names),
        "num_train_trials": len(train_cache),
        "num_val_trials": len(val_cache),
        "num_test_trials": len(test_cache),
        "steps": args.steps,
        "device": str(device),
        "total_train_time_s": round(total_s, 1),
        "best_val_per": round(best_val_per, 4),
        "heldout_test_ctc_loss": round(test_loss, 4),
        "heldout_test_per": round(test_per, 4),
        "onnx_model": str(best_onnx.name),
        "history": history,
    }
    meta_out = ckpt_dir / "training_summary.json"
    meta_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[DONE] Best val PER: {best_val_per * 100:.2f}% | "
        f"Held-out test PER: {test_per * 100:.2f}%"
    )


if __name__ == "__main__":
    main()
