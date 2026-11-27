"""Backend 1: CHIMERA dual-interface WebSocket broadcaster & headless Rust CLI bridge.

Supports two operating modes over the same CHIMERA Rust engine:
  1. Live WebSocket mode (`ws://127.0.0.1:8765`, `TCP_NODELAY`): streams 64-byte NVCS binary
     frames (`MSG_TYPE=0x01` IPA gesture queue or `MSG_TYPE=0x02` 8D continuous tract registers,
     plus `CHIMERA_VISUAL_ONLY` bitflag) to the browser AudioWorklet + 60 FPS cutaway UI.
  2. Headless CLI verification mode: invokes the native Rust `chimera-cli` (`render speech`) to
     synthesize deterministic 48 kHz FDTD physical vocal-tract WAV audio for automated M0 checks.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import socket
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import websockets
from websockets.asyncio.server import Server, ServerConnection

from neurovocal.streaming.protocol_64b import PACKET_SIZE_BYTES, decode_packet


@dataclass(slots=True)
class ChimeraBackendStats:
    """Live telemetry counters for the CHIMERA WebSocket broadcaster."""

    packets_sent: int = 0
    bytes_sent: int = 0
    phoneme_frames: int = 0
    tract_frames: int = 0
    visual_only_frames: int = 0


class ChimeraWebSocketBackend:
    """Low-latency local binary WebSocket server feeding the CHIMERA dual-API frontend."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8765) -> None:
        self._host = host
        self._port = port
        self._clients: set[ServerConnection] = set()
        self._server: Server | None = None
        self._stats = ChimeraBackendStats()
        self._history: list[bytes] = []
        self._record_history: bool = False

    @property
    def host(self) -> str:
        return self._host

    @property
    def port(self) -> int:
        return self._port

    @property
    def client_count(self) -> int:
        return len(self._clients)

    @property
    def stats(self) -> ChimeraBackendStats:
        return self._stats

    @property
    def recorded_packets(self) -> tuple[bytes, ...]:
        return tuple(self._history)

    def set_record_history(self, enabled: bool) -> None:
        """Enable or disable in-memory packet capture for deterministic unit testing."""
        self._record_history = enabled
        if not enabled:
            self._history.clear()

    async def start(self) -> None:
        """Start the local binary WebSocket server with TCP_NODELAY low-jitter sockets."""
        if self._server is not None:
            return
        self._server = await websockets.serve(
            self._handle_client,
            self._host,
            self._port,
            compression=None,
            max_size=4096,
        )
        for sock in self._server.sockets:
            if sock.family in (socket.AF_INET, socket.AF_INET6):
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        if self._port == 0 and self._server.sockets:
            bound = self._server.sockets[0].getsockname()
            self._port = int(bound[1])

    async def stop(self) -> None:
        """Gracefully close all active browser connections and stop listening."""
        if self._server is None:
            return
        self._server.close()
        await self._server.wait_closed()
        self._server = None
        self._clients.clear()

    async def _handle_client(self, ws: ServerConnection) -> None:
        transport = ws.transport
        if transport is not None:
            raw_sock: Any = transport.get_extra_info("socket")
            if raw_sock is not None:
                with contextlib.suppress(OSError):
                    raw_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._clients.add(ws)
        try:
            async for _ in ws:
                # Telemetry return channel reserved for client RTT echo if needed
                pass
        finally:
            self._clients.discard(ws)

    async def send_nvcs_packet(self, packet_bytes: bytes) -> None:
        """Validate and broadcast a 64-byte NVCS binary frame to all connected UIs."""
        if len(packet_bytes) != PACKET_SIZE_BYTES:
            raise ValueError(f"Expected {PACKET_SIZE_BYTES} bytes, got {len(packet_bytes)}.")
        decoded = decode_packet(packet_bytes)

        self._stats.packets_sent += 1
        self._stats.bytes_sent += len(packet_bytes)
        if int(decoded.msg_type) == 0x01:
            self._stats.phoneme_frames += 1
        else:
            self._stats.tract_frames += 1
        if int(decoded.flags) & (1 << 3):
            self._stats.visual_only_frames += 1

        if self._record_history:
            self._history.append(packet_bytes)

        if not self._clients:
            return

        stale: list[ServerConnection] = []
        send_tasks = []
        clients_snapshot = tuple(self._clients)
        for ws in clients_snapshot:
            send_tasks.append(self._safe_send(ws, packet_bytes, stale))
        if send_tasks:
            await asyncio.gather(*send_tasks)
        for ws in stale:
            self._clients.discard(ws)

    @staticmethod
    async def _safe_send(
        ws: ServerConnection, payload: bytes, stale: list[ServerConnection]
    ) -> None:
        try:
            await ws.send(payload)
        except websockets.ConnectionClosed:
            stale.append(ws)


def render_ipa_via_chimera_cli(
    ipa_tokens: Sequence[str],
    output_wav_path: Path,
    *,
    chimera_bin: Path,
    chimera_repo_dir: Path,
    body: str = "male",
) -> Path:
    """Render an IPA token stream to a 48 kHz WAV file using the native Rust `chimera-cli`."""
    words: list[str] = []
    cur_word: list[str] = []
    for tok in ipa_tokens:
        if tok == "SIL":
            if cur_word:
                words.append("".join(cur_word))
                cur_word = []
        elif tok:
            cur_word.append(tok)
    if cur_word:
        words.append("".join(cur_word))

    ipa_utterance = " ".join(words).strip()
    if not ipa_utterance:
        raise ValueError("Cannot render empty IPA token sequence.")

    output_wav_path.parent.mkdir(parents=True, exist_ok=True)
    out_stem = str(output_wav_path.with_suffix(""))
    cmd = [str(chimera_bin), "render", "speech", out_stem, ipa_utterance, body]
    proc = subprocess.run(
        cmd,
        cwd=str(chimera_repo_dir),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"chimera-cli failed (exit {proc.returncode}): {proc.stderr or proc.stdout}"
        )
    return output_wav_path.with_suffix(".wav")


def render_tract_via_chimera_cli(
    frames_8d: npt.NDArray[np.float32] | Sequence[Sequence[float]],
    output_wav_path: Path,
    *,
    vad_probs: npt.NDArray[np.float32] | Sequence[float] | None = None,
    chimera_bin: Path,
    chimera_repo_dir: Path,
    body: str = "male",
    frame_rate_hz: float = 50.0,
) -> Path:
    """Render 50 Hz 8D continuous trajectories via native Rust `chimera render tract`."""
    arr = np.asarray(frames_8d, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 8 or arr.shape[0] == 0:
        raise ValueError(f"Expected non-empty `(T, 8)` trajectory, got shape {arr.shape}.")

    vad_list = (
        np.asarray(vad_probs, dtype=np.float64).reshape(-1).tolist()
        if vad_probs is not None
        else [1.0] * int(arr.shape[0])
    )

    output_wav_path.parent.mkdir(parents=True, exist_ok=True)
    out_stem = str(output_wav_path.with_suffix(""))
    payload = {
        "frame_rate_hz": float(frame_rate_hz),
        "frames": arr.tolist(),
        "vad": vad_list,
    }

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", encoding="utf-8", delete=True) as tf:
        json.dump(payload, tf)
        tf.flush()
        cmd = [str(chimera_bin), "render", "tract", tf.name, out_stem, body]
        proc = subprocess.run(
            cmd,
            cwd=str(chimera_repo_dir),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    if proc.returncode != 0:
        raise RuntimeError(
            f"chimera-cli render tract failed (exit {proc.returncode}): "
            f"{proc.stderr or proc.stdout}"
        )
    return output_wav_path.with_suffix(".wav")


def dump_tract_via_chimera_cli(
    spec_payload: dict[str, Any],
    output_stem_path: Path,
    *,
    chimera_bin: Path,
    chimera_repo_dir: Path,
    body: str = "male",
    skip_wav: bool = False,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32], Path]:
    """Plan an utterance in CHIMERA and export `(frames_8d [T,8], vad [T], wav_path)` at 50 Hz."""
    output_stem_path.parent.mkdir(parents=True, exist_ok=True)
    stem_str = str(output_stem_path.with_suffix(""))
    payload = dict(spec_payload)
    if skip_wav:
        payload["skip_wav"] = True
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", encoding="utf-8", delete=True) as tf:
        json.dump(payload, tf)
        tf.flush()
        cmd = [
            str(chimera_bin.resolve()),
            "render",
            "dump-tract",
            tf.name,
            stem_str,
            body,
        ]
        proc = subprocess.run(
            cmd,
            cwd=str(chimera_repo_dir.resolve()),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    if proc.returncode != 0:
        raise RuntimeError(
            f"chimera-cli dump-tract failed (exit {proc.returncode}): {proc.stderr or proc.stdout}"
        )
    json_out = Path(f"{stem_str}.json")
    wav_out = Path(f"{stem_str}.wav")
    parsed = json.loads(json_out.read_text(encoding="utf-8"))
    frames = np.asarray(parsed["frames"], dtype=np.float32)
    vad = np.asarray(parsed["vad"], dtype=np.float32)
    return frames, vad, wav_out


def render_hybrid_via_chimera_cli(
    ipa_tokens: Sequence[str],
    prosody_lung_fold_t2: npt.NDArray[np.float32] | Sequence[Sequence[float]],
    output_wav_path: Path,
    *,
    chimera_bin: Path,
    chimera_repo_dir: Path,
    body: str = "male",
) -> Path:
    """Render Mode C Hybrid speech (Stream A IPA score + Stream B prosody/effort) via CLI."""
    words: list[str] = []
    cur_word: list[str] = []
    for tok in ipa_tokens:
        if tok == "SIL":
            if cur_word:
                words.append("".join(cur_word))
                cur_word = []
        elif tok:
            cur_word.append(tok)
    if cur_word:
        words.append("".join(cur_word))

    ipa_utterance = " ".join(words).strip()
    if not ipa_utterance:
        raise ValueError("Cannot render empty IPA token sequence in Mode C Hybrid.")

    pros_arr = np.asarray(prosody_lung_fold_t2, dtype=np.float64)
    if pros_arr.ndim != 2 or pros_arr.shape[1] != 2 or pros_arr.shape[0] == 0:
        raise ValueError(
            f"Expected non-empty `(T, 2)` `[lung, fold]` prosody array, got {pros_arr.shape}."
        )

    output_wav_path.parent.mkdir(parents=True, exist_ok=True)
    out_stem = str(output_wav_path.with_suffix(""))
    payload = {
        "ipa_utterance": ipa_utterance,
        "prosody_frames": pros_arr.tolist(),
    }
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", encoding="utf-8", delete=True) as tf:
        json.dump(payload, tf)
        tf.flush()
        cmd = [str(chimera_bin), "render", "hybrid", tf.name, out_stem, body]
        proc = subprocess.run(
            cmd,
            cwd=str(chimera_repo_dir),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    if proc.returncode != 0:
        raise RuntimeError(
            f"chimera-cli render hybrid failed (exit {proc.returncode}): "
            f"{proc.stderr or proc.stdout}"
        )
    return output_wav_path.with_suffix(".wav")
