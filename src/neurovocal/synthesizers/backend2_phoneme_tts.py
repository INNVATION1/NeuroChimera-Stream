"""Backend 2 (Stream A Exclusive): Direct-IPA Neural Phoneme-to-Speech Synthesizer.

Bypasses text-to-phoneme (G2P) completely by feeding Stream A's decoded IPA tokens directly
into local Apple Silicon phoneme-level neural synthesizers:
  - Low-Latency tier : `PiperONNXDriver` (VITS ONNX CPU EP, ~20M params, TTFA ~15-45 ms)
  - High-Fidelity tier: `KokoroMLXDriver` (Apple Metal / MLX native direct IPA token IDs)
  - Zero-Weight CI tier: `FormantFallbackDriver` (deterministic NumPy Klatt resonator for CI)

Includes:
  1. `PhonemeBurstAssembler`: causal word-boundary (`SIL`), 6-phoneme cap, & 220 ms timeout trigger.
  2. `HannCrossfadeBuffer`: partition-of-unity 15 ms raised-cosine overlap-add crossfader.
"""

from __future__ import annotations

import math
import time
import wave
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt
from scipy import signal

from neurovocal.synthesizers.base_router import PhonemeEvent

AudioArray = npt.NDArray[np.float32]

_VOWEL_IPA_SET: frozenset[str] = frozenset(
    {"ɑ", "æ", "ʌ", "ɔ", "aʊ", "aɪ", "ɛ", "ɝ", "eɪ", "ɪ", "i", "oʊ", "ɔɪ", "ʊ", "u"}
)

# Canonical (F1, F2, F3) in Hz + voiced flag for deterministic zero-weight fallback synthesis
_IPA_FORMANT_TABLE: dict[str, tuple[float, float, float, bool]] = {
    "ɑ": (730.0, 1090.0, 2440.0, True),
    "æ": (660.0, 1720.0, 2410.0, True),
    "ʌ": (640.0, 1190.0, 2390.0, True),
    "ɔ": (570.0, 840.0, 2410.0, True),
    "aʊ": (680.0, 1100.0, 2400.0, True),
    "aɪ": (680.0, 1550.0, 2420.0, True),
    "ɛ": (530.0, 1840.0, 2480.0, True),
    "ɝ": (490.0, 1350.0, 1690.0, True),
    "eɪ": (420.0, 2050.0, 2600.0, True),
    "ɪ": (390.0, 1990.0, 2550.0, True),
    "i": (270.0, 2290.0, 3010.0, True),
    "oʊ": (450.0, 900.0, 2400.0, True),
    "ɔɪ": (520.0, 1450.0, 2450.0, True),
    "ʊ": (440.0, 1020.0, 2240.0, True),
    "u": (300.0, 870.0, 2240.0, True),
    "m": (280.0, 1100.0, 2200.0, True),
    "n": (280.0, 1650.0, 2500.0, True),
    "ŋ": (280.0, 2100.0, 2700.0, True),
    "l": (360.0, 1300.0, 2600.0, True),
    "ɹ": (420.0, 1300.0, 1650.0, True),
    "w": (310.0, 750.0, 2200.0, True),
    "j": (280.0, 2200.0, 2950.0, True),
    "b": (320.0, 1100.0, 2300.0, True),
    "d": (320.0, 1700.0, 2600.0, True),
    "ɡ": (320.0, 2000.0, 2700.0, True),
    "v": (340.0, 1250.0, 2400.0, True),
    "ð": (360.0, 1550.0, 2550.0, True),
    "z": (340.0, 1800.0, 2800.0, True),
    "ʒ": (350.0, 1950.0, 2650.0, True),
    "dʒ": (350.0, 1950.0, 2650.0, True),
    "p": (400.0, 1100.0, 2300.0, False),
    "t": (400.0, 1750.0, 2650.0, False),
    "k": (400.0, 2050.0, 2750.0, False),
    "f": (550.0, 1400.0, 2500.0, False),
    "θ": (550.0, 1650.0, 2650.0, False),
    "s": (600.0, 2200.0, 3200.0, False),
    "ʃ": (550.0, 2000.0, 2700.0, False),
    "tʃ": (550.0, 2000.0, 2700.0, False),
    "h": (500.0, 1500.0, 2500.0, False),
}


@dataclass(frozen=True, slots=True)
class PhonemeBurst:
    """Assembled word or sub-word phoneme group ready for neural waveform generation."""

    events: tuple[PhonemeEvent, ...]
    trailing_pause_ms: int = 0
    trigger_reason: str = "word_boundary"


class PhonemeBurstAssembler:
    """Causal accumulator grouping Stream A IPA events into prosodically coherent bursts."""

    def __init__(
        self,
        *,
        max_phonemes_per_burst: int = 6,
        timeout_s: float = 0.220,
    ) -> None:
        if max_phonemes_per_burst < 1:
            raise ValueError("max_phonemes_per_burst must be >= 1.")
        if timeout_s <= 0.0:
            raise ValueError("timeout_s must be > 0.")
        self._max_phonemes = max_phonemes_per_burst
        self._timeout_s = timeout_s
        self._buffer: list[PhonemeEvent] = []
        self._last_push_s: float | None = None

    @property
    def pending_count(self) -> int:
        return len(self._buffer)

    def push(self, event: PhonemeEvent, *, now_s: float | None = None) -> list[PhonemeBurst]:
        """Push one phoneme event and return 0, 1, or 2 triggered bursts."""
        ts = time.monotonic() if now_s is None else now_s
        emitted: list[PhonemeBurst] = []

        if event.flush_queue and self._buffer:
            emitted.append(
                PhonemeBurst(events=tuple(self._buffer), trigger_reason="explicit_flush")
            )
            self._buffer.clear()

        if (
            self._buffer
            and self._last_push_s is not None
            and (ts - self._last_push_s) >= self._timeout_s
        ):
            emitted.append(PhonemeBurst(events=tuple(self._buffer), trigger_reason="timeout"))
            self._buffer.clear()

        self._last_push_s = ts

        if event.ipa_symbol == "SIL":
            if self._buffer:
                emitted.append(
                    PhonemeBurst(
                        events=tuple(self._buffer),
                        trailing_pause_ms=max(40, event.duration_ms),
                        trigger_reason="word_boundary_sil",
                    )
                )
                self._buffer.clear()
            return emitted

        self._buffer.append(event)

        if event.is_word_boundary:
            emitted.append(
                PhonemeBurst(
                    events=tuple(self._buffer),
                    trailing_pause_ms=45,
                    trigger_reason="word_boundary_flag",
                )
            )
            self._buffer.clear()
        elif len(self._buffer) >= self._max_phonemes:
            emitted.append(PhonemeBurst(events=tuple(self._buffer), trigger_reason="max_cap"))
            self._buffer.clear()

        return emitted

    def flush_if_stale(self, *, now_s: float | None = None) -> PhonemeBurst | None:
        """Emit pending phonemes if `timeout_s` has elapsed since the last push."""
        if not self._buffer or self._last_push_s is None:
            return None
        ts = time.monotonic() if now_s is None else now_s
        if (ts - self._last_push_s) >= self._timeout_s:
            burst = PhonemeBurst(events=tuple(self._buffer), trigger_reason="timeout")
            self._buffer.clear()
            return burst
        return None

    def flush(self) -> PhonemeBurst | None:
        """Force-emit any remaining buffered phonemes (e.g. end of trial)."""
        if not self._buffer:
            return None
        burst = PhonemeBurst(events=tuple(self._buffer), trigger_reason="end_of_stream")
        self._buffer.clear()
        return burst


class HannCrossfadeBuffer:
    """Partition-of-unity raised-cosine (15 ms) overlap-add audio stream stitcher."""

    def __init__(self, sample_rate: int, crossfade_ms: float = 15.0) -> None:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive.")
        if crossfade_ms < 0.0:
            raise ValueError("crossfade_ms must be non-negative.")
        self._sample_rate = sample_rate
        self._xfade_samples = int(round(sample_rate * (crossfade_ms / 1000.0)))
        self._tail: AudioArray = np.zeros(0, dtype=np.float32)
        self._committed: list[AudioArray] = []

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def crossfade_samples(self) -> int:
        return self._xfade_samples

    def append_chunk(self, chunk: AudioArray) -> AudioArray:
        """Stitch `chunk` onto the running stream and return newly ready PCM samples."""
        pcm = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if pcm.size == 0:
            return np.zeros(0, dtype=np.float32)

        n_xf = min(self._xfade_samples, self._tail.size, pcm.size)
        if n_xf > 1:
            t = np.linspace(0.0, math.pi, n_xf, dtype=np.float32)
            fade_in = 0.5 * (1.0 - np.cos(t))
            fade_out = 1.0 - fade_in
            blended = self._tail[:n_xf] * fade_out + pcm[:n_xf] * fade_in
            if self._tail.size > n_xf:
                blended = np.concatenate([blended, self._tail[n_xf:]])
            remainder = pcm[n_xf:]
            ready_input = np.concatenate([blended, remainder])
        else:
            ready_input = np.concatenate([self._tail, pcm]) if self._tail.size else pcm

        hold = min(self._xfade_samples, ready_input.size)
        ready: AudioArray
        if hold > 0:
            ready = np.asarray(ready_input[:-hold].copy(), dtype=np.float32)
            self._tail = np.asarray(ready_input[-hold:].copy(), dtype=np.float32)
        else:
            ready = np.asarray(ready_input.copy(), dtype=np.float32)
            self._tail = np.zeros(0, dtype=np.float32)

        if ready.size > 0:
            self._committed.append(ready)
        return ready

    def drain_all(self) -> AudioArray:
        """Flush trailing crossfade hold buffer and return the complete waveform."""
        parts = list(self._committed)
        if self._tail.size > 0:
            parts.append(self._tail.copy())
            self._tail = np.zeros(0, dtype=np.float32)
        self._committed.clear()
        if not parts:
            return np.zeros(0, dtype=np.float32)
        merged: AudioArray = np.concatenate(parts).astype(np.float32, copy=False)
        return merged


@runtime_checkable
class PhonemeTTSDriver(Protocol):
    """Pluggable local phoneme-to-waveform driver contract."""

    @property
    def sample_rate(self) -> int: ...

    @property
    def driver_name(self) -> str: ...

    def synthesize_burst(self, burst: PhonemeBurst) -> AudioArray:
        """Convert a discrete IPA PhonemeBurst directly into mono float32 [-1, 1] PCM."""


class PiperONNXDriver:
    """Direct-IPA VITS ONNX driver via `piper-tts` (CPU Execution Provider, zero G2P)."""

    def __init__(self, model_onnx_path: Path, config_json_path: Path | None = None) -> None:
        from piper.voice import PiperVoice

        self._voice = PiperVoice.load(
            model_path=model_onnx_path,
            config_path=config_json_path,
            use_cuda=False,
        )
        self._sample_rate = int(self._voice.config.sample_rate)

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def driver_name(self) -> str:
        return "piper_onnx_cpu"

    def _events_to_piper_codepoints(self, events: Sequence[PhonemeEvent]) -> list[str]:
        id_map = self._voice.config.phoneme_id_map
        tokens: list[str] = []
        for ev in events:
            if ev.is_stressed and ev.ipa_symbol in _VOWEL_IPA_SET and "ˈ" in id_map:
                tokens.append("ˈ")
            # Piper's IPA phoneme_id_map indexes individual Unicode codepoints
            for ch in ev.ipa_symbol:
                if ch in id_map:
                    tokens.append(ch)
            if ev.is_word_boundary and " " in id_map:
                tokens.append(" ")
        return tokens

    def synthesize_burst(self, burst: PhonemeBurst) -> AudioArray:
        codepoints = self._events_to_piper_codepoints(burst.events)
        if not codepoints:
            return np.zeros(0, dtype=np.float32)
        phoneme_ids = self._voice.phonemes_to_ids(codepoints)
        raw_audio = self._voice.phoneme_ids_to_audio(phoneme_ids)
        audio = np.asarray(raw_audio, dtype=np.float32).reshape(-1)
        audio = np.clip(audio, -1.0, 1.0)
        if burst.trailing_pause_ms > 0:
            pause_n = int(round(self._sample_rate * (burst.trailing_pause_ms / 1000.0)))
            audio = np.concatenate([audio, np.zeros(pause_n, dtype=np.float32)])
        return audio


class KokoroMLXDriver:
    """Direct-IPA Apple Silicon Metal (`mlx-audio`) driver for high-fidelity voice output."""

    def __init__(self, model_id_or_dir: str | Path, voice_preset: str = "af_heart") -> None:
        try:
            import mlx_audio
        except ImportError as exc:
            raise RuntimeError(
                "KokoroMLXDriver requires `mlx-audio` installed on Apple Silicon."
            ) from exc
        self._mlx_audio: Any = mlx_audio
        self._model_ref = str(model_id_or_dir)
        self._voice = voice_preset
        self._sample_rate = 24000

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def driver_name(self) -> str:
        return "kokoro_82m_mlx"

    def synthesize_burst(self, burst: PhonemeBurst) -> AudioArray:
        ipa_str = "".join(
            ("ˈ" if (e.is_stressed and e.ipa_symbol in _VOWEL_IPA_SET) else "") + e.ipa_symbol
            for e in burst.events
        )
        if not ipa_str:
            return np.zeros(0, dtype=np.float32)
        # Delegate direct phoneme string to MLX Kokoro pipeline when loaded
        gen_fn = getattr(self._mlx_audio, "generate_from_phonemes", None)
        if callable(gen_fn):
            out = gen_fn(model=self._model_ref, phonemes=ipa_str, voice=self._voice)
            return np.asarray(out, dtype=np.float32).reshape(-1)
        raise RuntimeError("Installed mlx_audio version lacks direct phoneme entrypoint.")


class FormantFallbackDriver:
    """Zero-weight deterministic Klatt cascade formant synthesizer for offline CI verification."""

    def __init__(self, sample_rate: int = 24000, base_f0_hz: float = 125.0) -> None:
        self._sample_rate = sample_rate
        self._base_f0 = base_f0_hz
        self._phase: float = 0.0
        self._rng = np.random.default_rng(42)

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def driver_name(self) -> str:
        return "klatt_formant_ci_fallback"

    def synthesize_burst(self, burst: PhonemeBurst) -> AudioArray:
        segments: list[AudioArray] = []
        sr = self._sample_rate
        for ev in burst.events:
            n_samp = max(int(round(sr * (ev.duration_ms / 1000.0))), 64)
            f1, f2, f3, voiced = _IPA_FORMANT_TABLE.get(
                ev.ipa_symbol, (500.0, 1500.0, 2500.0, True)
            )
            stress_mult = 1.12 if ev.is_stressed else 1.0
            f0 = ev.pitch_hz if ev.pitch_hz > 40.0 else (self._base_f0 * stress_mult)
            if voiced:
                inc = (2.0 * math.pi * f0) / sr
                phases = self._phase + inc * np.arange(n_samp, dtype=np.float64)
                self._phase = float((phases[-1] + inc) % (2.0 * math.pi))
                # Band-limited glottal harmonic stack + mild aspiration
                src = (
                    0.55 * np.sin(phases)
                    + 0.30 * np.sin(2.0 * phases)
                    + 0.15 * np.sin(3.0 * phases)
                    + 0.08 * np.sin(4.0 * phases)
                ).astype(np.float32)
            else:
                src = (0.28 * self._rng.standard_normal(n_samp)).astype(np.float32)

            y = src
            for freq, bw in ((f1, 90.0), (f2, 130.0), (f3, 180.0)):
                r = math.exp(-math.pi * bw / sr)
                theta = 2.0 * math.pi * min(freq, 0.45 * sr) / sr
                b = np.array([1.0 - r], dtype=np.float64)
                a = np.array([1.0, -2.0 * r * math.cos(theta), r * r], dtype=np.float64)
                y = signal.lfilter(b, a, y).astype(np.float32)

            # Smooth 5 ms edge taper per phone before crossfading
            edge = min(int(0.005 * sr), n_samp // 4)
            if edge > 1:
                ramp = np.linspace(0.0, 1.0, edge, dtype=np.float32)
                y[:edge] *= ramp
                y[-edge:] *= ramp[::-1]
            peak = float(np.max(np.abs(y)))
            if peak > 1e-6:
                y = (0.55 * y / peak).astype(np.float32)
            segments.append(y)

        if burst.trailing_pause_ms > 0:
            pause_n = int(round(sr * (burst.trailing_pause_ms / 1000.0)))
            segments.append(np.zeros(pause_n, dtype=np.float32))

        if not segments:
            return np.zeros(0, dtype=np.float32)
        joined: AudioArray = np.concatenate(segments).astype(np.float32, copy=False)
        return joined


class NeuralPhonemeTTSBackend:
    """Stream A exclusive synthesis backend combining burst assembly, TTS, and 15 ms crossfade."""

    def __init__(
        self,
        driver: PhonemeTTSDriver | None = None,
        *,
        max_phonemes_per_burst: int = 6,
        timeout_s: float = 0.220,
        crossfade_ms: float = 15.0,
        on_audio_chunk: Callable[[AudioArray, int], None] | None = None,
    ) -> None:
        self._driver: PhonemeTTSDriver = driver if driver is not None else FormantFallbackDriver()
        self._assembler = PhonemeBurstAssembler(
            max_phonemes_per_burst=max_phonemes_per_burst,
            timeout_s=timeout_s,
        )
        self._crossfader = HannCrossfadeBuffer(
            sample_rate=self._driver.sample_rate,
            crossfade_ms=crossfade_ms,
        )
        self._on_audio_chunk = on_audio_chunk
        self._burst_latencies_ms: list[float] = []
        self._bursts_synthesized: int = 0

    @property
    def driver_name(self) -> str:
        return self._driver.driver_name

    @property
    def sample_rate(self) -> int:
        return self._driver.sample_rate

    @property
    def bursts_synthesized(self) -> int:
        return self._bursts_synthesized

    @property
    def burst_latencies_ms(self) -> tuple[float, ...]:
        return tuple(self._burst_latencies_ms)

    async def push_phoneme_event(self, event: PhonemeEvent) -> None:
        """Receive one Stream A IPA event and synthesize immediately if a burst triggers."""
        bursts = self._assembler.push(event)
        for burst in bursts:
            self._synthesize_and_emit(burst)

    def flush(self) -> AudioArray:
        """Synthesize any trailing pending phonemes and drain the crossfade buffer."""
        tail_burst = self._assembler.flush()
        if tail_burst is not None:
            self._synthesize_and_emit(tail_burst)
        return self._crossfader.drain_all()

    def _synthesize_and_emit(self, burst: PhonemeBurst) -> None:
        t0 = time.perf_counter()
        raw_chunk = self._driver.synthesize_burst(burst)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self._burst_latencies_ms.append(dt_ms)
        self._bursts_synthesized += 1

        ready_pcm = self._crossfader.append_chunk(raw_chunk)
        if ready_pcm.size > 0 and self._on_audio_chunk is not None:
            self._on_audio_chunk(ready_pcm, self.sample_rate)

    @staticmethod
    def save_wav(path: Path, audio: AudioArray, sample_rate: int) -> Path:
        """Write mono float32 [-1, 1] audio to a 16-bit PCM WAV file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        clipped = np.clip(np.asarray(audio, dtype=np.float32).reshape(-1), -1.0, 1.0)
        pcm16 = (clipped * 32767.0).astype(np.int16)
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm16.tobytes())
        return path
