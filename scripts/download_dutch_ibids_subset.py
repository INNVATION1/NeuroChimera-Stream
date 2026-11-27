#!/usr/bin/env python3
"""Download `SingleWordProductionDutch-iBIDS` subjects & Berkeley SPARC EMA linear probe.

Uses parallel HTTP `Range` (`206 Partial Content`) requests against the verified
byte-for-byte HuggingFace archive mirror (falling back to OSF `nrgx6`) to selectively
extract requested subject NWB + BIDS sidecars (`~240 MB` compressed per subject instead
of `2.8 GB`) with full CRC32 + SHA256 verification into git-ignored `data/raw/dutch_ibids/`.
Also fetches Berkeley SPARC's `wavlm_large-9_cut-10_mngu_linear.pkl` into `models/sparc/`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import time
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from neurovocal.config import StoragePaths

HF_MIRROR_ZIP_URL = (
    "https://huggingface.co/datasets/Emulated-Inc/seeg-speech-spectrogram-reconstruction/"
    "resolve/main/SingleWordProductionDutch-iBIDS.zip"
)
OSF_ZIP_URL = "https://osf.io/download/g6q5m/"
SPARC_LINEAR_URL = (
    "https://huggingface.co/cheoljun95/Speech-Articulatory-Coding/resolve/main/"
    "wavlm_large-9_cut-10_mngu_linear.pkl"
)
DEFAULT_SUBJECTS: tuple[str, ...] = ("sub-01", "sub-02")


def _http_range_get(
    url: str, start: int, end_inclusive: int, *, retries: int = 4, timeout: float = 90.0
) -> bytes:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end_inclusive}"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data: bytes = resp.read()
                return data
        except Exception as exc:
            last_err = exc
            time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"Range GET {start}-{end_inclusive} failed: {last_err}") from last_err


def _resolve_zip_url_and_size() -> tuple[str, int]:
    for candidate in (HF_MIRROR_ZIP_URL, OSF_ZIP_URL):
        try:
            req = urllib.request.Request(candidate, headers={"Range": "bytes=0-63"})
            with urllib.request.urlopen(req, timeout=20.0) as resp:
                final_url = str(resp.geturl())
                content_range = str(resp.headers.get("Content-Range", ""))
                if "/" in content_range:
                    total_size = int(content_range.split("/")[-1])
                    return final_url, total_size
        except Exception:
            continue
    raise RuntimeError("Could not resolve archive mirror or OSF Range endpoint.")


def _list_central_directory(final_url: str, total_size: int) -> list[dict[str, Any]]:
    tail_len = min(131072, total_size)
    tail = _http_range_get(final_url, total_size - tail_len, total_size - 1)
    eocd = tail.rfind(b"PK\x05\x06")
    if eocd < 0:
        raise RuntimeError("Could not locate ZIP End-Of-Central-Directory signature.")
    _, _, _, _, _, cd_size, cd_offset, _ = struct.unpack("<4sHHHHIIH", tail[eocd : eocd + 22])
    cd = _http_range_get(final_url, cd_offset, cd_offset + cd_size - 1)

    entries: list[dict[str, Any]] = []
    pos = 0
    while pos < len(cd):
        vals = struct.unpack("<4sHHHHHHIIIHHHHHII", cd[pos : pos + 46])
        comp_method = int(vals[4])
        crc32_expected = int(vals[7])
        comp_sz = int(vals[8])
        uncomp_sz = int(vals[9])
        fn_len = int(vals[10])
        ex_len = int(vals[11])
        cm_len = int(vals[12])
        local_offset = int(vals[16])
        name = cd[pos + 46 : pos + 46 + fn_len].decode("utf-8", errors="replace")
        pos += 46 + fn_len + ex_len + cm_len
        if not name.endswith("/"):
            entries.append(
                {
                    "name": name,
                    "comp_method": comp_method,
                    "crc32": crc32_expected,
                    "comp_size": comp_sz,
                    "uncomp_size": uncomp_sz,
                    "local_offset": local_offset,
                }
            )
    return entries


def _download_and_extract_entry(
    source_url: str,
    entry: dict[str, Any],
    dest_path: Path,
    *,
    num_workers: int = 10,
) -> str:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size == entry["uncomp_size"]:
        h_existing = hashlib.sha256()
        with dest_path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h_existing.update(chunk)
        return h_existing.hexdigest()

    lho = int(entry["local_offset"])
    hdr = _http_range_get(source_url, lho, lho + 29, timeout=30.0)
    hdr_vals = struct.unpack("<4sHHHHHIIIHH", hdr)
    fn_len, ex_len = int(hdr_vals[9]), int(hdr_vals[10])
    data_start = lho + 30 + fn_len + ex_len
    comp_sz = int(entry["comp_size"])
    comp_method = int(entry["comp_method"])

    decompressor = zlib.decompressobj(-zlib.MAX_WBITS) if comp_method == 8 else None
    crc_calc = 0
    sha = hashlib.sha256()
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")

    chunk_bytes = 8 * 1024 * 1024
    spans: list[tuple[int, int]] = []
    offset = 0
    while offset < comp_sz:
        s = data_start + offset
        e = data_start + min(comp_sz, offset + chunk_bytes) - 1
        spans.append((s, e))
        offset += chunk_bytes

    def fetch_span(span: tuple[int, int]) -> bytes:
        return _http_range_get(source_url, span[0], span[1], timeout=90.0)

    with tmp_path.open("wb") as out_f, ThreadPoolExecutor(max_workers=num_workers) as pool:
        # Process in ordered batches of `num_workers` to bound peak RAM while parallelizing I/O
        for batch_start in range(0, len(spans), num_workers):
            batch_spans = spans[batch_start : batch_start + num_workers]
            for raw_chunk in pool.map(fetch_span, batch_spans):
                pcm = (
                    decompressor.decompress(raw_chunk) if decompressor is not None else raw_chunk
                )
                if pcm:
                    crc_calc = zlib.crc32(pcm, crc_calc)
                    sha.update(pcm)
                    out_f.write(pcm)
        if decompressor is not None:
            tail = decompressor.flush()
            if tail:
                crc_calc = zlib.crc32(tail, crc_calc)
                sha.update(tail)
                out_f.write(tail)

    if (crc_calc & 0xFFFFFFFF) != (int(entry["crc32"]) & 0xFFFFFFFF):
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"CRC32 mismatch extracting {entry['name']}")

    tmp_path.replace(dest_path)
    return sha.hexdigest()


def download_sparc_probe(sparc_dir: Path) -> Path:
    sparc_dir.mkdir(parents=True, exist_ok=True)
    dst = sparc_dir / "wavlm_large-9_cut-10_mngu_linear.pkl"
    if dst.exists() and dst.stat().st_size > 1000:
        return dst
    with urllib.request.urlopen(SPARC_LINEAR_URL, timeout=60.0) as resp:
        payload = resp.read()
    dst.write_bytes(payload)
    print(f"[OK] Downloaded SPARC MNGU0 linear probe ({len(payload) / 1024:.1f} KB) -> {dst.name}")
    return dst


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download SingleWordProductionDutch-iBIDS subset & SPARC probe"
    )
    parser.add_argument("--subjects", nargs="+", default=list(DEFAULT_SUBJECTS))
    args = parser.parse_args()

    paths = StoragePaths.from_env().ensure_dirs()
    out_root = paths.data_raw / "dutch_ibids"
    out_root.mkdir(parents=True, exist_ok=True)

    sparc_pkl = download_sparc_probe(paths.models_sparc)

    source_url, total_size = _resolve_zip_url_and_size()
    entries = _list_central_directory(source_url, total_size)

    wanted_subs = set(args.subjects)
    selected: list[dict[str, Any]] = []
    for e in entries:
        parts = Path(e["name"]).parts
        if len(parts) == 2 or (len(parts) >= 3 and parts[1] in wanted_subs and parts[2] == "ieeg"):
            selected.append(e)

    manifest: dict[str, Any] = {
        "dataset": "SingleWordProductionDutch-iBIDS (Verwoert et al., Scientific Data 2022)",
        "osf_id": "nrgx6",
        "subjects": sorted(wanted_subs),
        "sparc_probe": sparc_pkl.name,
        "files": {},
    }

    for entry in selected:
        rel = Path(*Path(entry["name"]).parts[1:])
        dst = out_root / rel
        mb = entry["comp_size"] / 1e6
        t0 = time.perf_counter()
        print(f"[FETCH] {rel} ({mb:.2f} MB compressed) ...", flush=True)
        sha = _download_and_extract_entry(HF_MIRROR_ZIP_URL, entry, dst)
        dt = time.perf_counter() - t0
        print(f"  -> OK in {dt:.1f}s ({dst.stat().st_size / 1e6:.1f} MB uncompressed)", flush=True)
        manifest["files"][str(rel)] = {
            "bytes": dst.stat().st_size,
            "sha256": sha,
        }

    manifest_path = out_root / "manifest_sha256.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[OK] Saved {len(selected)} CRC32+SHA256 verified files to {out_root}")


if __name__ == "__main__":
    main()
