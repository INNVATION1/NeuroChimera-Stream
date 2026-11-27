"""M0 latency micro-benchmarks verifying P99 < 3.0 ms routing & direct-IPA TTS TTFA."""

from __future__ import annotations

import time

import numpy as np
import pytest

from neurovocal.config import StoragePaths
from neurovocal.synthesizers import (
    BackendId,
    ChimeraWebSocketBackend,
    DecoderStream,
    NeuralPhonemeTTSBackend,
    PhonemeBurst,
    PhonemeEvent,
    PiperONNXDriver,
    RouteConfig,
    SynthesisRouter,
    TractFrameEvent,
)


@pytest.mark.asyncio
async def test_10000_frame_streaming_router_p99_latency() -> None:
    """10,000 consecutive single-step frames must achieve P99 << 3.0 ms on M3 Pro."""
    b1 = ChimeraWebSocketBackend()
    router = SynthesisRouter(
        RouteConfig(
            stream=DecoderStream.STREAM_B_ARTICULATORY,
            backend=BackendId.BACKEND_1_CHIMERA,
        ),
        backend1_chimera=b1,
    )
    frame = TractFrameEvent(
        tract_params=(0.55, 0.62, 0.30, 0.42, 0.50, 0.02, 0.72, 0.52),
        vad_prob=0.95,
        lsl_timestamp=1.0,
    )

    # Warm-up
    for _ in range(100):
        await router.dispatch_direct_tract(frame)

    n_iters = 10_000
    latencies_ms = np.empty(n_iters, dtype=np.float64)
    for i in range(n_iters):
        t0 = time.perf_counter_ns()
        await router.dispatch_direct_tract(frame)
        latencies_ms[i] = (time.perf_counter_ns() - t0) * 1e-6

    p50 = float(np.percentile(latencies_ms, 50))
    p99 = float(np.percentile(latencies_ms, 99))
    assert p50 < 0.25, f"P50 router+codec latency too high: {p50:.4f} ms"
    assert p99 < 3.00, f"P99 router+codec latency exceeded 3.0 ms SLO: {p99:.4f} ms"


def test_piper_onnx_direct_ipa_ttfa_if_available() -> None:
    """Measure real direct-IPA VITS ONNX synthesis latency when local voice model exists."""
    paths = StoragePaths.from_env()
    onnx_file = paths.models_piper / "en_US-lessac-low.onnx"
    if not onnx_file.exists():
        pytest.skip("Optional local Piper ONNX voice not downloaded in this environment.")

    driver = PiperONNXDriver(onnx_file)
    burst = PhonemeBurst(
        events=(
            PhonemeEvent(ipa_symbol="h", arpabet_id=15),
            PhonemeEvent(ipa_symbol="ɛ", arpabet_id=10, is_stressed=True),
            PhonemeEvent(ipa_symbol="l", arpabet_id=20),
            PhonemeEvent(ipa_symbol="oʊ", arpabet_id=24, is_word_boundary=True),
        ),
        trailing_pause_ms=50,
    )
    # Warm-up ONNX Runtime arena
    _ = driver.synthesize_burst(burst)

    runs_ms = []
    audio_len = 0
    for _ in range(5):
        t0 = time.perf_counter()
        pcm = driver.synthesize_burst(burst)
        runs_ms.append((time.perf_counter() - t0) * 1000.0)
        audio_len = int(pcm.size)

    median_ttfa_ms = float(np.median(runs_ms))
    assert audio_len > 4000
    # Real VITS ONNX direct-IPA word burst on M3 Pro CPU should easily be < 80 ms
    assert median_ttfa_ms < 80.0, f"Piper ONNX direct-IPA TTFA too slow: {median_ttfa_ms:.2f} ms"

    # Also verify full Backend 2 integration
    backend2 = NeuralPhonemeTTSBackend(driver=driver)
    assert backend2.driver_name == "piper_onnx_cpu"
