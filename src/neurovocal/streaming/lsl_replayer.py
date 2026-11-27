"""Lab Streaming Layer (LSL) 50 Hz (20 ms) intracortical neural replayer & receiver."""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pylsl

from neurovocal.decoders.stream_a_phoneme_ctc import (
    StatefulONNXPhonemeDecoder,
    StreamingCTCEmitter,
)
from neurovocal.decoders.stream_b_articulatory import StatefulONNXArticulatoryDecoder
from neurovocal.decoders.stream_b_vsmc_b2t import StatefulONNXVSMCArticulatoryDecoder
from neurovocal.decoders.streaming_p2g import StreamingLexiconP2G
from neurovocal.neuro_dsp.causal_ieeg_dsp import CausalIEEGFeatureExtractor
from neurovocal.neuro_dsp.causal_scalp_eeg_dsp import CausalScalpEEGFeatureExtractor
from neurovocal.synthesizers.base_router import PhonemeEvent, SynthesisRouter, TractFrameEvent

Float32Array = npt.NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class LSLP2GTrialTelemetry:
    """End-to-end streaming telemetry from `consume_lsl_trial_with_p2g`."""

    emitted_events: tuple[PhonemeEvent, ...]
    onnx_step_us: tuple[int, ...]
    p2g_step_us: tuple[int, ...]
    committed_sentence: str
    rescored_sentence: str


class LSLIntracorticalReplayer:
    """Pushes 512-channel 20 ms neural spike bins over a hardware-clocked LSL outlet."""

    def __init__(
        self,
        stream_name: str = "NeuroVocal_B2T25_512ch",
        source_id: str | None = None,
        num_channels: int = 512,
        srate_hz: float = 50.0,
    ) -> None:
        self._source_id = source_id if source_id is not None else f"nvcs-{uuid.uuid4().hex[:8]}"
        self._num_channels = num_channels
        self._srate_hz = srate_hz
        info = pylsl.StreamInfo(
            name=stream_name,
            type="IntracorticalSpikes",
            channel_count=num_channels,
            nominal_srate=srate_hz,
            channel_format="float32",
            source_id=self._source_id,
        )
        self._outlet = pylsl.StreamOutlet(info, chunk_size=1, max_buffered=360)

    @property
    def source_id(self) -> str:
        return self._source_id

    async def replay_trial(
        self,
        trial_features_td: Float32Array,
        *,
        realtime_pace: bool = True,
    ) -> int:
        """Stream a `(T, 512)` trial frame-by-frame at `20 ms` intervals over LSL."""
        feats = np.asarray(trial_features_td, dtype=np.float32)
        dt_ns = int(round(1e9 / self._srate_hz))
        start_ns = time.perf_counter_ns()
        n_steps = int(feats.shape[0])

        for step_idx in range(n_steps):
            lsl_ts = pylsl.local_clock()
            self._outlet.push_sample(feats[step_idx].tolist(), timestamp=lsl_ts)
            if realtime_pace:
                target_ns = start_ns + (step_idx + 1) * dt_ns
                rem_s = (target_ns - time.perf_counter_ns()) * 1e-9
                if rem_s > 0.001:
                    await asyncio.sleep(rem_s)
            elif step_idx % 16 == 0:
                await asyncio.sleep(0)

        return n_steps


async def consume_lsl_trial_to_router(
    *,
    source_id: str,
    expected_frames: int,
    onnx_decoder: StatefulONNXPhonemeDecoder,
    ctc_emitter: StreamingCTCEmitter,
    router: SynthesisRouter,
    timeout_s: float = 15.0,
) -> tuple[list[PhonemeEvent], list[int]]:
    """Resolve LSL stream by `source_id`, pull `expected_frames` 20 ms samples, & dispatch."""
    streams = pylsl.resolve_byprop("source_id", source_id, minimum=1, timeout=5.0)
    if not streams:
        raise TimeoutError(f"Could not resolve LSL stream with source_id={source_id!r}")

    inlet = pylsl.StreamInlet(streams[0], max_buflen=60, processing_flags=pylsl.proc_clocksync)
    inlet.open_stream(timeout=5.0)

    onnx_decoder.reset_state()
    ctc_emitter.reset()

    emitted_events: list[PhonemeEvent] = []
    step_infer_us_list: list[int] = []
    frames_rx = 0
    deadline = time.monotonic() + timeout_s

    try:
        while frames_rx < expected_frames and time.monotonic() < deadline:
            sample, lsl_ts = inlet.pull_sample(timeout=0.05)
            if sample is None:
                await asyncio.sleep(0.002)
                continue
            frames_rx += 1
            frame_arr = np.asarray(sample, dtype=np.float32)
            log_probs, infer_us = onnx_decoder.push_raw_frame(frame_arr)
            if log_probs is not None:
                step_infer_us_list.append(infer_us)
                ev = ctc_emitter.step(
                    log_probs,
                    lsl_timestamp=float(lsl_ts),
                    dsp_infer_us=infer_us,
                )
                if ev is not None:
                    emitted_events.append(ev)
                    await router.dispatch_phoneme(ev)
    finally:
        inlet.close_stream()

    return emitted_events, step_infer_us_list


async def consume_lsl_trial_with_p2g(
    *,
    source_id: str,
    expected_frames: int,
    onnx_decoder: StatefulONNXPhonemeDecoder,
    p2g_decoder: StreamingLexiconP2G,
    router: SynthesisRouter,
    timeout_s: float = 15.0,
) -> LSLP2GTrialTelemetry:
    """Pull 20 ms LSL neural bins -> ONNX CTC -> `< 2 ms` CMUdict P2G -> dual synthesis backends."""
    streams = pylsl.resolve_byprop("source_id", source_id, minimum=1, timeout=5.0)
    if not streams:
        raise TimeoutError(f"Could not resolve LSL stream with source_id={source_id!r}")

    inlet = pylsl.StreamInlet(streams[0], max_buflen=60, processing_flags=pylsl.proc_clocksync)
    inlet.open_stream(timeout=5.0)

    onnx_decoder.reset_state()
    p2g_decoder.reset()

    emitted_events: list[PhonemeEvent] = []
    onnx_step_us: list[int] = []
    p2g_step_us: list[int] = []
    last_lsl_ts: float = 0.0
    frames_rx = 0
    deadline = time.monotonic() + timeout_s

    try:
        while frames_rx < expected_frames and time.monotonic() < deadline:
            sample, lsl_ts = inlet.pull_sample(timeout=0.05)
            if sample is None:
                await asyncio.sleep(0.002)
                continue
            frames_rx += 1
            last_lsl_ts = float(lsl_ts)
            frame_arr = np.asarray(sample, dtype=np.float32)
            log_probs, infer_us = onnx_decoder.push_raw_frame(frame_arr)
            if log_probs is not None:
                onnx_step_us.append(infer_us)
                ready_events, step_res = p2g_decoder.step(
                    log_probs,
                    lsl_timestamp=last_lsl_ts,
                    dsp_infer_us=infer_us,
                )
                p2g_step_us.append(step_res.step_latency_us)
                for ev in ready_events:
                    emitted_events.append(ev)
                    await router.dispatch_phoneme(ev)

        tail_events, _, rescored_sentence = p2g_decoder.finalize(lsl_timestamp=last_lsl_ts)
        for ev in tail_events:
            emitted_events.append(ev)
            await router.dispatch_phoneme(ev)
    finally:
        inlet.close_stream()

    return LSLP2GTrialTelemetry(
        emitted_events=tuple(emitted_events),
        onnx_step_us=tuple(onnx_step_us),
        p2g_step_us=tuple(p2g_step_us),
        committed_sentence=p2g_decoder.committed_sentence,
        rescored_sentence=rescored_sentence,
    )


@dataclass(frozen=True, slots=True)
class LSLStreamBTrialTelemetry:
    """End-to-end streaming telemetry for Stream B (`1024 Hz LSL -> DSP -> ONNX -> CHIMERA`)."""

    emitted_events: tuple[TractFrameEvent, ...]
    e2e_frame_latency_ms: tuple[float, ...]
    dsp_plus_onnx_us: tuple[int, ...]


class LSLRawIEEGReplayer:
    """Streams raw continuous `1024/2048 Hz` sEEG waveforms over LSL in `20 ms` chunks."""

    def __init__(
        self,
        num_channels: int,
        srate_hz: float = 1024.0,
        stream_name: str = "NeuroVocal_Dutch_sEEG",
        source_id: str | None = None,
    ) -> None:
        self._source_id = source_id if source_id is not None else f"nvcs-b-{uuid.uuid4().hex[:8]}"
        self._num_channels = num_channels
        self._srate_hz = srate_hz
        info = pylsl.StreamInfo(
            name=stream_name,
            type="sEEG",
            channel_count=num_channels,
            nominal_srate=srate_hz,
            channel_format="float32",
            source_id=self._source_id,
        )
        self._outlet = pylsl.StreamOutlet(info, chunk_size=21, max_buffered=30)

    @property
    def source_id(self) -> str:
        return self._source_id

    async def replay_segment(
        self,
        raw_ieeg_nc: Float32Array,
        *,
        target_fps_hz: float = 50.0,
        realtime_pace: bool = True,
    ) -> int:
        """Push exact `20 ms` (`20/21`-sample @ 1024 Hz) chunks over LSL."""
        data = np.asarray(raw_ieeg_nc, dtype=np.float32)
        n_total = int(data.shape[0])
        dt_ns = int(round(1e9 / target_fps_hz))
        start_ns = time.perf_counter_ns()

        prev_end = 0
        chunk_idx = 0
        while prev_end < n_total:
            next_end = min(
                n_total,
                int(round((chunk_idx + 1) * (self._srate_hz / target_fps_hz))),
            )
            if next_end <= prev_end:
                next_end = prev_end + 1
            chunk = data[prev_end:next_end]
            self._outlet.push_chunk(chunk.tolist(), timestamp=pylsl.local_clock())
            prev_end = next_end
            chunk_idx += 1

            if realtime_pace:
                target_ns = start_ns + chunk_idx * dt_ns
                rem_s = (target_ns - time.perf_counter_ns()) * 1e-9
                if rem_s > 0.001:
                    await asyncio.sleep(rem_s)
            elif chunk_idx % 8 == 0:
                await asyncio.sleep(0)

        return n_total


async def consume_lsl_ieeg_to_stream_b_router(
    *,
    source_id: str,
    expected_samples: int,
    dsp_extractor: CausalIEEGFeatureExtractor | CausalScalpEEGFeatureExtractor,
    onnx_decoder: StatefulONNXArticulatoryDecoder,
    router: SynthesisRouter,
    timeout_s: float = 30.0,
) -> LSLStreamBTrialTelemetry:
    """Pull raw `1024 Hz` sEEG chunks from LSL -> Causal SOS DSP -> ONNX + Kalman -> CHIMERA 8D."""
    streams = pylsl.resolve_byprop("source_id", source_id, minimum=1, timeout=5.0)
    if not streams:
        raise TimeoutError(f"Could not resolve Stream B LSL source_id={source_id!r}")

    inlet = pylsl.StreamInlet(streams[0], max_buflen=30, processing_flags=pylsl.proc_clocksync)
    inlet.open_stream(timeout=5.0)

    dsp_extractor.reset()
    onnx_decoder.reset_state()

    emitted: list[TractFrameEvent] = []
    e2e_ms_list: list[float] = []
    dsp_onnx_us_list: list[int] = []
    samples_rx = 0
    deadline = time.monotonic() + timeout_s

    try:
        while samples_rx < expected_samples and time.monotonic() < deadline:
            chunk, timestamps = inlet.pull_chunk(timeout=0.0, max_samples=32)
            if not chunk:
                await asyncio.sleep(0.001)
                continue
            samples_rx += len(chunk)
            lsl_ts = float(timestamps[-1]) if timestamps else float(pylsl.local_clock())

            t0_ns = time.perf_counter_ns()
            chunk_arr = np.asarray(chunk, dtype=np.float32)
            feats_kf = dsp_extractor.push_samples(chunk_arr)
            dsp_us = int((time.perf_counter_ns() - t0_ns) // 1000)

            for k in range(feats_kf.shape[0]):
                ev = onnx_decoder.step_event(
                    feats_kf[k],
                    lsl_timestamp=lsl_ts,
                    dsp_us=dsp_us,
                )
                await router.dispatch_direct_tract(ev)
                e2e_ms = (float(pylsl.local_clock()) - lsl_ts) * 1000.0
                emitted.append(ev)
                e2e_ms_list.append(max(0.05, e2e_ms))
                dsp_onnx_us_list.append(ev.dsp_infer_us)
    finally:
        inlet.close_stream()

    return LSLStreamBTrialTelemetry(
        emitted_events=tuple(emitted),
        e2e_frame_latency_ms=tuple(round(x, 3) for x in e2e_ms_list),
        dsp_plus_onnx_us=tuple(dsp_onnx_us_list),
    )


async def consume_lsl_vsmc_to_stream_b_router(
    *,
    source_id: str,
    expected_frames: int,
    onnx_decoder: StatefulONNXVSMCArticulatoryDecoder,
    router: SynthesisRouter,
    timeout_s: float = 35.0,
    ready_event: asyncio.Event | None = None,
) -> LSLStreamBTrialTelemetry:
    """Pull `50 Hz x 512D` intracortical vSMC spikes from LSL -> ONNX 8D -> CHIMERA `0x02`."""
    streams = pylsl.resolve_byprop("source_id", source_id, minimum=1, timeout=5.0)
    if not streams:
        raise TimeoutError(f"Could not resolve VSMC Stream B LSL source_id={source_id!r}")

    inlet = pylsl.StreamInlet(streams[0], max_buflen=120, processing_flags=pylsl.proc_clocksync)
    inlet.open_stream(timeout=5.0)
    onnx_decoder.reset_state()
    if ready_event is not None:
        ready_event.set()

    emitted: list[TractFrameEvent] = []
    e2e_ms_list: list[float] = []
    dsp_onnx_us_list: list[int] = []
    frames_rx = 0
    deadline = time.monotonic() + timeout_s

    try:
        while frames_rx < expected_frames and time.monotonic() < deadline:
            sample, lsl_ts = inlet.pull_sample(timeout=0.0)
            if sample is None:
                await asyncio.sleep(0.001)
                continue
            frames_rx += 1
            ts_f = float(lsl_ts) if lsl_ts else float(pylsl.local_clock())
            frame_arr = np.asarray(sample, dtype=np.float32)
            ev = onnx_decoder.push_raw_frame(frame_arr, lsl_timestamp=ts_f)
            await router.dispatch_direct_tract(ev)
            e2e_ms = (float(pylsl.local_clock()) - ts_f) * 1000.0
            emitted.append(ev)
            e2e_ms_list.append(max(0.05, e2e_ms))
            dsp_onnx_us_list.append(ev.dsp_infer_us)
    finally:
        inlet.close_stream()

    return LSLStreamBTrialTelemetry(
        emitted_events=tuple(emitted),
        e2e_frame_latency_ms=tuple(round(x, 3) for x in e2e_ms_list),
        dsp_plus_onnx_us=tuple(dsp_onnx_us_list),
    )
