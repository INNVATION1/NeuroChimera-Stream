#!/usr/bin/env python3
"""Download open-source MIT Piper English ONNX voice into git-ignored `models/piper/`."""

from __future__ import annotations

import urllib.request
from pathlib import Path

from neurovocal.config import StoragePaths

VOICE_STEM = "en_US-lessac-low"
BASE_URL = (
    "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/low"
)


def download_piper_voice(target_dir: Path | None = None) -> tuple[Path, Path]:
    paths = StoragePaths.from_env().ensure_dirs()
    out_dir = target_dir if target_dir is not None else paths.models_piper
    out_dir.mkdir(parents=True, exist_ok=True)

    onnx_path = out_dir / f"{VOICE_STEM}.onnx"
    json_path = out_dir / f"{VOICE_STEM}.onnx.json"

    for filename, dst in (
        (f"{VOICE_STEM}.onnx", onnx_path),
        (f"{VOICE_STEM}.onnx.json", json_path),
    ):
        if dst.exists() and dst.stat().st_size > 1024:
            print(f"[SKIP] Already present: {dst.name} ({dst.stat().st_size} bytes)")
            continue
        url = f"{BASE_URL}/{filename}"
        print(f"[GET]  Downloading {url} -> {dst.name} ...")
        urllib.request.urlretrieve(url, dst)
        print(f"[OK]   Saved {dst.name} ({dst.stat().st_size} bytes)")

    return onnx_path, json_path


if __name__ == "__main__":
    download_piper_voice()
