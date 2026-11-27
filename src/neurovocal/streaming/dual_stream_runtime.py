"""Unified hot-swappable `2x2 + Mode C Hybrid` real-time neural decoding & synthesis runtime.

Consolidates all legal operating modes of `NeuroChimera-Stream` behind one stateful engine:
  1. `MODE_A1_PHONEME_CHIMERA`      : Stream A (+ `< 2 ms` CMUdict P2G) -> Backend 1 (`0x01` IPA)
  2. `MODE_A2_PHONEME_NEURAL_TTS`   : Stream A (+ P2G) -> Backend 2 (Piper/Kokoro) + CHIMERA sync
  3. `MODE_B1_CONTINUOUS_8D_CHIMERA`: Stream B (`50 Hz` 8D) -> Backend 1 (`0x02` Direct Tract)
  4. `MODE_C_HYBRID_PROSODY_CHIMERA`: Dual-Stream Concurrent (`0x01` IPA Oral Score + `0x03`
                                      `50 Hz` Brain-Decoded `lung_pressure` & `F0` Prosody)

Illegal combinations (`Stream B -> Backend 2`) are rejected via `IncompatibleRouteError`.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from enum import Enum

import numpy as np
import numpy.typing as npt
import pylsl

from neurovocal.decoders.stream_a_phoneme_ctc import (
    StatefulONNXPhonemeDecoder,
    StreamingCTCEmitter,
)
from neurovocal.decoders.stream_b_vsmc_b2t import StatefulONNXVSMCArticulatoryDecoder
from neurovocal.decoders.streaming_p2g import StreamingLexiconP2G
from neurovocal.synthesizers.base_router import (
    BackendId,
    BasePhonemeBackend,
    BasePhysicalBackend,
    DecoderStream,
    IncompatibleRouteError,
    PhonemeEvent,
    RouteConfig,
    SynthesisRouter,
    TractFrameEvent,
)

Float32Array = npt.NDArray[np.float32]


class OperatingMode(str, Enum):
    """Canonical runtime operating modes across the `2x2 + Hybrid` capability matrix."""

    MODE_A1_PHONEME_CHIMERA = "mode_a1_phoneme_chimera"
    MODE_A2_PHONEME_NEURAL_TTS = "mode_a2_phoneme_neural_tts"
    MODE_B1_CONTINUOUS_8D_CHIMERA = "mode_b1_continuous_8d_chimera"
    MODE_C_HYBRID_PROSODY_CHIMERA = "mode_c_hybrid_prosody_chimera"


def route_config_for_mode(
    mode: OperatingMode,
    *,
    chimera_visual_sync: bool = True,
    av_sync_offset_ms: float = 0.0,
) -> RouteConfig:
    """Construct validated `RouteConfig` for a high-level `OperatingMode`."""
    if mode == OperatingMode.MODE_A1_PHONEME_CHIMERA:
        return RouteConfig(
            stream=DecoderStream.STREAM_A_PHONEME,
            backend=BackendId.BACKEND_1_CHIMERA,
            allow_hybrid_prosody=False,
        )
    if mode == OperatingMode.MODE_A2_PHONEME_NEURAL_TTS:
        return RouteConfig(
            stream=DecoderStream.STREAM_A_PHONEME,
            backend=BackendId.BACKEND_2_NEURAL_TTS,
            chimera_visual_sync=chimera_visual_sync,
            av_sync_offset_ms=av_sync_offset_ms,
            allow_hybrid_prosody=False,
        )
    if mode == OperatingMode.MODE_B1_CONTINUOUS_8D_CHIMERA:
        return RouteConfig(
            stream=DecoderStream.STREAM_B_ARTICULATORY,
            backend=BackendId.BACKEND_1_CHIMERA,
            allow_hybrid_prosody=False,
        )
    if mode == OperatingMode.MODE_C_HYBRID_PROSODY_CHIMERA:
        return RouteConfig(
            stream=DecoderStream.STREAM_A_PHONEME,
            backend=BackendId.BACKEND_1_CHIMERA,
            allow_hybrid_prosody=True,
        )
    raise ValueError(f"Unsupported OperatingMode: {mode!r}")


@dataclass(frozen=True, slots=True)
class DualStreamTrialTelemetry:
    """End-to-end streaming telemetry returned by `DualStreamRuntime`."""

    mode: OperatingMode
    phoneme_events: tuple[PhonemeEvent, ...]
    tract_events: tuple[TractFrameEvent, ...]
    committed_sentence: str
    rescored_sentence: str
    step_compute_us: tuple[int, ...]
    e2e_lsl_latency_ms: tuple[float, ...]


class DualStreamRuntime:
    """Zero-restart hot-swappable dual-stream neural decoding & dual-backend synthesis engine."""

    def __init__(
        self,
        *,
        mode: OperatingMode,
        stream_a_decoder: StatefulONNXPhonemeDecoder | None = None,
        stream_b_decoder: StatefulONNXVSMCArticulatoryDecoder | None = None,
        p2g_decoder: StreamingLexiconP2G | None = None,
        ctc_emitter: StreamingCTCEmitter | None = None,
        backend1_chimera: BasePhysicalBackend | None = None,
        backend2_phoneme_tts: BasePhonemeBackend | None = None,
        chimera_visual_sync: bool = True,
        av_sync_offset_ms: float = 0.0,
    ) -> None:
        self._stream_a = stream_a_decoder
        self._stream_b = stream_b_decoder
        self._p2g = p2g_decoder
        self._ctc_emitter = ctc_emitter if ctc_emitter is not None else StreamingCTCEmitter()
        self._chimera_visual_sync = chimera_visual_sync
        self._av_sync_offset_ms = av_sync_offset_ms

        init_cfg = route_config_for_mode(
            mode,
            chimera_visual_sync=chimera_visual_sync,
            av_sync_offset_ms=av_sync_offset_ms,
        )
        self._router = SynthesisRouter(
            init_cfg,
            backend1_chimera=backend1_chimera,
            backend2_phoneme_tts=backend2_phoneme_tts,
        )
        self._mode = mode
        self._validate_decoders_for_mode(mode)

    @property
    def mode(self) -> OperatingMode:
        return self._mode

    @property
    def router(self) -> SynthesisRouter:
        return self._router

    def _validate_decoders_for_mode(self, mode: OperatingMode) -> None:
        if (
            mode
            in (
                OperatingMode.MODE_A1_PHONEME_CHIMERA,
                OperatingMode.MODE_A2_PHONEME_NEURAL_TTS,
                OperatingMode.MODE_C_HYBRID_PROSODY_CHIMERA,
            )
            and self._stream_a is None
        ):
            raise ValueError(f"{mode.value} requires `stream_a_decoder`.")
        if (
            mode
            in (
                OperatingMode.MODE_B1_CONTINUOUS_8D_CHIMERA,
                OperatingMode.MODE_C_HYBRID_PROSODY_CHIMERA,
            )
            and self._stream_b is None
        ):
            raise ValueError(f"{mode.value} requires `stream_b_decoder`.")

    def set_day_idx(self, day_idx: int) -> None:
        if self._stream_a is not None:
            self._stream_a.set_day_idx(day_idx)
        if self._stream_b is not None:
            self._stream_b.set_day_idx(day_idx)

    def reset_state(self) -> None:
        if self._stream_a is not None:
            self._stream_a.reset_state()
        if self._stream_b is not None:
            self._stream_b.reset_state()
        if self._p2g is not None:
            self._p2g.reset()
        self._ctc_emitter.reset()

    def switch_route_explicit(
        self,
        stream: DecoderStream,
        backend: BackendId,
        *,
        hybrid_prosody: bool = False,
    ) -> OperatingMode:
        """Validate explicit `(stream, backend, hybrid_prosody)` and hot-switch mode."""
        # Enforce 2x2 capability gate first (raises IncompatibleRouteError on Stream B -> B2!)
        new_cfg = RouteConfig(
            stream=stream,
            backend=backend,
            chimera_visual_sync=self._chimera_visual_sync,
            av_sync_offset_ms=self._av_sync_offset_ms,
            allow_hybrid_prosody=hybrid_prosody,
        )
        if hybrid_prosody and backend != BackendId.BACKEND_1_CHIMERA:
            raise IncompatibleRouteError(
                "Mode C Hybrid Prosody requires Backend 1 (CHIMERA) as primary vocal tract."
            )
        if stream == DecoderStream.STREAM_B_ARTICULATORY:
            target_mode = OperatingMode.MODE_B1_CONTINUOUS_8D_CHIMERA
        elif hybrid_prosody:
            target_mode = OperatingMode.MODE_C_HYBRID_PROSODY_CHIMERA
        elif backend == BackendId.BACKEND_1_CHIMERA:
            target_mode = OperatingMode.MODE_A1_PHONEME_CHIMERA
        else:
            target_mode = OperatingMode.MODE_A2_PHONEME_NEURAL_TTS

        self._validate_decoders_for_mode(target_mode)
        self._router.switch_route(new_cfg)
        self._mode = target_mode
        self.reset_state()
        return target_mode

    def switch_mode(self, new_mode: OperatingMode) -> None:
        """Hot-swap operating mode at runtime without restarting decoders or sockets."""
        new_cfg = route_config_for_mode(
            new_mode,
            chimera_visual_sync=self._chimera_visual_sync,
            av_sync_offset_ms=self._av_sync_offset_ms,
        )
        self._validate_decoders_for_mode(new_mode)
        self._router.switch_route(new_cfg)
        self._mode = new_mode
        self.reset_state()

    async def step_frame_512d(
        self,
        raw_frame_512d: Float32Array,
        *,
        lsl_timestamp: float = 0.0,
    ) -> tuple[list[PhonemeEvent], TractFrameEvent | None, int]:
        """Process one `20 ms` 512D intracortical frame according to the active `OperatingMode`."""
        t0_ns = time.perf_counter_ns()
        emitted_ph: list[PhonemeEvent] = []
        emitted_tr: TractFrameEvent | None = None

        if self._mode == OperatingMode.MODE_B1_CONTINUOUS_8D_CHIMERA:
            assert self._stream_b is not None
            tr_ev = self._stream_b.push_raw_frame(raw_frame_512d, lsl_timestamp=lsl_timestamp)
            await self._router.dispatch_direct_tract(tr_ev)
            emitted_tr = tr_ev
            total_us = int((time.perf_counter_ns() - t0_ns) // 1000)
            return emitted_ph, emitted_tr, total_us

        # Modes A1, A2, and Mode C Hybrid all run Stream A on supraglottal phoneme events
        assert self._stream_a is not None
        log_probs, a_us = self._stream_a.push_raw_frame(raw_frame_512d)
        if log_probs is not None:
            if self._p2g is not None:
                ready_evs, _ = self._p2g.step(
                    log_probs, lsl_timestamp=lsl_timestamp, dsp_infer_us=a_us
                )
                for ev in ready_evs:
                    emitted_ph.append(ev)
                    await self._router.dispatch_phoneme(ev)
            else:
                ev_opt = self._ctc_emitter.step(
                    log_probs, lsl_timestamp=lsl_timestamp, dsp_infer_us=a_us
                )
                if ev_opt is not None:
                    emitted_ph.append(ev_opt)
                    await self._router.dispatch_phoneme(ev_opt)

        # Mode C Hybrid ALSO runs Stream B concurrently every 20 ms -> MSG_TYPE = 0x03!
        if self._mode == OperatingMode.MODE_C_HYBRID_PROSODY_CHIMERA:
            assert self._stream_b is not None
            raw_tr = self._stream_b.push_raw_frame(raw_frame_512d, lsl_timestamp=lsl_timestamp)
            hyb_ev = TractFrameEvent(
                tract_params=raw_tr.tract_params,
                vad_prob=raw_tr.vad_prob,
                lsl_timestamp=lsl_timestamp,
                dsp_infer_us=a_us + raw_tr.dsp_infer_us,
                hybrid_overlay=True,
            )
            await self._router.dispatch_direct_tract(hyb_ev)
            emitted_tr = hyb_ev

        total_us = int((time.perf_counter_ns() - t0_ns) // 1000)
        return emitted_ph, emitted_tr, total_us

    async def finalize_utterance(
        self, *, lsl_timestamp: float = 0.0
    ) -> tuple[list[PhonemeEvent], str, str]:
        """Flush trailing word buffer in `StreamingLexiconP2G` at end of sentence."""
        if self._mode != OperatingMode.MODE_B1_CONTINUOUS_8D_CHIMERA and self._p2g is not None:
            tail_evs, _, rescored = self._p2g.finalize(lsl_timestamp=lsl_timestamp)
            for ev in tail_evs:
                await self._router.dispatch_phoneme(ev)
            return list(tail_evs), self._p2g.committed_sentence, rescored
        return [], "", ""

    async def stream_lsl_trial(
        self,
        *,
        source_id: str,
        expected_frames: int,
        timeout_s: float = 35.0,
        ready_event: asyncio.Event | None = None,
    ) -> DualStreamTrialTelemetry:
        """Pull `expected_frames` `20 ms` LSL frames and execute active mode closed-loop."""
        streams = pylsl.resolve_byprop("source_id", source_id, minimum=1, timeout=5.0)
        if not streams:
            raise TimeoutError(f"Could not resolve LSL source_id={source_id!r}")

        inlet = pylsl.StreamInlet(streams[0], max_buflen=120, processing_flags=pylsl.proc_clocksync)
        inlet.open_stream(timeout=5.0)
        self.reset_state()
        if ready_event is not None:
            ready_event.set()

        ph_all: list[PhonemeEvent] = []
        tr_all: list[TractFrameEvent] = []
        compute_us_all: list[int] = []
        e2e_ms_all: list[float] = []
        last_ts = 0.0
        frames_rx = 0
        deadline = time.monotonic() + timeout_s

        try:
            while frames_rx < expected_frames and time.monotonic() < deadline:
                sample, lsl_ts = inlet.pull_sample(timeout=0.0)
                if sample is None:
                    await asyncio.sleep(0.001)
                    continue
                frames_rx += 1
                last_ts = float(lsl_ts) if lsl_ts else float(pylsl.local_clock())
                arr = np.asarray(sample, dtype=np.float32)
                phs, tr_ev, comp_us = await self.step_frame_512d(arr, lsl_timestamp=last_ts)
                ph_all.extend(phs)
                if tr_ev is not None:
                    tr_all.append(tr_ev)
                compute_us_all.append(comp_us)
                e2e_ms_all.append(max(0.05, (float(pylsl.local_clock()) - last_ts) * 1000.0))

            tail_phs, committed, rescored = await self.finalize_utterance(lsl_timestamp=last_ts)
            ph_all.extend(tail_phs)
        finally:
            inlet.close_stream()

        return DualStreamTrialTelemetry(
            mode=self._mode,
            phoneme_events=tuple(ph_all),
            tract_events=tuple(tr_all),
            committed_sentence=committed,
            rescored_sentence=rescored,
            step_compute_us=tuple(compute_us_all),
            e2e_lsl_latency_ms=tuple(round(x, 3) for x in e2e_ms_all),
        )
