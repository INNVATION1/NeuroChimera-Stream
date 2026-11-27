#!/usr/bin/env python3
"""Download a multi-session subset of Brain-to-Text '25 (Card et al., NEJM 2024) HDF5 files.

Fetches pre-binned 20 ms 256-electrode intracortical neural recordings (`input_features` [T, 512],
`seq_class_ids`, and ground-truth `transcription`) into git-ignored `data/raw/b2t25/`.
"""

from __future__ import annotations

import argparse
import shutil
import urllib.request
from pathlib import Path

from neurovocal.config import StoragePaths

HF_BASE = (
    "https://huggingface.co/datasets/Paulownia/Brain-to-text_25_data/resolve/main/"
    "neural_data_unzipped/hdf5_data_final"
)

DEFAULT_SESSIONS: tuple[str, ...] = (
    "t15.2023.08.13",
    "t15.2023.08.18",
    "t15.2023.08.20",
    "t15.2023.08.25",
    "t15.2023.08.27",
    "t15.2023.09.01",
)


def _download_file(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 1024 * 100:
        mb = dst.stat().st_size / 1e6
        print(f"[SKIP] {dst.parent.name}/{dst.name} already present ({mb:.1f} MB)")
        return
    tmp_dst = dst.with_suffix(dst.suffix + ".part")
    print(f"[GET]  {url} -> {dst.parent.name}/{dst.name}")
    req = urllib.request.Request(url, headers={"User-Agent": "neurovocal-m1/0.1"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(tmp_dst, "wb") as out_f:
        shutil.copyfileobj(resp, out_f, length=1024 * 1024)
    tmp_dst.replace(dst)
    print(f"[OK]   {dst.parent.name}/{dst.name} ({dst.stat().st_size / 1e6:.1f} MB)")


def download_b2t25_sessions(
    sessions: tuple[str, ...] = DEFAULT_SESSIONS,
    target_root: Path | None = None,
) -> Path:
    paths = StoragePaths.from_env().ensure_dirs()
    b2t_dir = (target_root if target_root is not None else paths.data_raw) / "b2t25"
    b2t_dir.mkdir(parents=True, exist_ok=True)

    for sess in sessions:
        for split_file in ("data_train.hdf5", "data_val.hdf5"):
            url = f"{HF_BASE}/{sess}/{split_file}"
            dst = b2t_dir / sess / split_file
            _download_file(url, dst)

    return b2t_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Brain-to-Text '25 HDF5 sessions")
    parser.add_argument(
        "--sessions",
        nargs="+",
        default=list(DEFAULT_SESSIONS),
        help="Session IDs to download (e.g. t15.2023.08.13)",
    )
    args = parser.parse_args()
    out = download_b2t25_sessions(tuple(args.sessions))
    print(f"[DONE] Brain-to-Text '25 sessions ready under {out}")


if __name__ == "__main__":
    main()
