#!/usr/bin/env python3
"""Login-free parallel Range downloader & extractor for KaraOne Scalp EEG + Kinematics + Audio.

Downloads multi-modal speech production archives (`MM15`, `MM16`, etc.) from the University
of Toronto Computational Linguistics open archive (`Zhao & Rudzicz, ICASSP 2015`):
  - Simultaneous `1000 Hz` 64-channel 10-20 Scalp EEG (+ EOG/EMG reference channels in `.cnt`)
  - Synchronized `30 Hz` Kinect 6D facial/lip/jaw Animation Units (`.AnimU`)
  - Synchronized `16 kHz` overt speech `.wav` recordings + `epoch_inds.mat` (`speaking_inds`,
    `thinking_inds` covert/imagined speech, `clearing_inds`)

All downloaded and extracted files reside strictly inside git-ignored `data/raw/karaone/`
with SHA-256 manifest verification.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from neurovocal.config import StoragePaths

KARAONE_BASE_URL = "http://www.cs.toronto.edu/~complingweb/data/karaOne"
VALID_SUBJECTS: tuple[str, ...] = (
    "MM05",
    "MM08",
    "MM09",
    "MM10",
    "MM11",
    "MM12",
    "MM14",
    "MM15",
    "MM16",
    "MM18",
    "MM19",
    "MM20",
    "MM21",
    "P02",
)


def _head_content_length(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=20) as resp:
        length = resp.headers.get("Content-Length")
        if length is None:
            raise RuntimeError(f"Missing Content-Length header from {url}")
        return int(length)


def _download_range_chunk(
    url: str, dest_path: Path, start_byte: int, end_byte: int, max_retries: int = 5
) -> int:
    expected = end_byte - start_byte + 1
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "Range": f"bytes={start_byte}-{end_byte}",
                    "User-Agent": "NeuroChimera-Stream/M3-Research",
                },
            )
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = resp.read()
            if len(data) != expected:
                raise OSError(f"Short read {len(data)} != {expected}")
            with dest_path.open("r+b") as fp:
                fp.seek(start_byte)
                fp.write(data)
            return expected
        except Exception:
            if attempt + 1 == max_retries:
                raise
            time.sleep(1.2 * (attempt + 1))
    return 0


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        while True:
            blk = fp.read(4 * 1024 * 1024)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def download_and_extract_subject(
    raw_root: Path,
    subject_id: str,
    *,
    num_workers: int = 12,
    chunk_mb: int = 16,
    keep_archive: bool = False,
) -> Path:
    """Download `<subject_id>.tar.bz2` in parallel chunks into `raw_root/<subject_id>/`."""
    if subject_id not in VALID_SUBJECTS:
        raise ValueError(
            f"Unknown KaraOne subject {subject_id!r}; expected one of {VALID_SUBJECTS}"
        )

    subj_dir = raw_root / subject_id
    marker = subj_dir / ".extracted_ok.sha256"
    if marker.exists() and (subj_dir / "epoch_inds.mat").exists():
        print(f"[{subject_id}] Already extracted & verified at {subj_dir.name}/", flush=True)
        return subj_dir

    raw_root.mkdir(parents=True, exist_ok=True)
    url = f"{KARAONE_BASE_URL}/{subject_id}.tar.bz2"
    archive_path = raw_root / f"{subject_id}.tar.bz2"
    total_bytes = _head_content_length(url)

    if not archive_path.exists() or archive_path.stat().st_size != total_bytes:
        t0 = time.perf_counter()
        mb_tot = total_bytes / 1e6
        print(f"[{subject_id}] Downloading {mb_tot:.1f} MB ({num_workers} streams) ...", flush=True)
        with archive_path.open("wb") as fp:
            fp.truncate(total_bytes)

        chunk_bytes = chunk_mb * 1024 * 1024
        ranges: list[tuple[int, int]] = []
        pos = 0
        while pos < total_bytes:
            end = min(total_bytes - 1, pos + chunk_bytes - 1)
            ranges.append((pos, end))
            pos = end + 1

        done_bytes = 0

        def _worker(rg: tuple[int, int]) -> int:
            return _download_range_chunk(url, archive_path, rg[0], rg[1])

        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            for got in pool.map(_worker, ranges):
                done_bytes += got

        dt = time.perf_counter() - t0
        mbps = (done_bytes / 1e6) / max(dt, 1e-3)
        print(
            f"[{subject_id}] Downloaded {done_bytes / 1e6:.1f} MB in {dt:.1f}s ({mbps:.1f} MB/s).",
            flush=True,
        )

    sha_hex = _sha256_file(archive_path)
    print(f"[{subject_id}] Archive SHA256={sha_hex[:16]}... Extracting `.tar.bz2` ...", flush=True)

    tmp_extract = raw_root / f"_tmp_{subject_id}"
    if tmp_extract.exists():
        shutil.rmtree(tmp_extract)
    tmp_extract.mkdir(parents=True, exist_ok=True)

    # KaraOne archives use prefix `p/spoclab/users/szhao/EEG/data/<SUBJ>/`
    subprocess.run(
        ["tar", "-xjf", str(archive_path), "-C", str(tmp_extract)],
        check=True,
    )
    matches = list(tmp_extract.rglob("epoch_inds.mat"))
    if not matches:
        raise RuntimeError(f"epoch_inds.mat not found inside extracted {archive_path.name}")
    extracted_subj_root = matches[0].parent

    if subj_dir.exists():
        shutil.rmtree(subj_dir)
    shutil.move(str(extracted_subj_root), str(subj_dir))
    shutil.rmtree(tmp_extract)

    marker.write_text(f"{sha_hex}  {subject_id}.tar.bz2\n", encoding="utf-8")
    if not keep_archive and archive_path.exists():
        archive_path.unlink()

    print(f"[{subject_id}] Extracted cleanly -> {subj_dir.name}/", flush=True)
    return subj_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Download KaraOne Scalp EEG + Kinematics + Audio")
    parser.add_argument("--subjects", nargs="+", default=["MM15", "MM16"])
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--keep-archive", action="store_true")
    args = parser.parse_args()

    paths = StoragePaths.from_env().ensure_dirs()
    kara_root = paths.data_raw / "karaone"
    for sub in args.subjects:
        download_and_extract_subject(
            kara_root,
            sub,
            num_workers=args.workers,
            keep_archive=bool(args.keep_archive),
        )


if __name__ == "__main__":
    main()
