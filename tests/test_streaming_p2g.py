"""CI unit & latency tests for M1.5 `< 2 ms` CMUdict Prefix Trie + 3-gram Streaming P2G."""

from __future__ import annotations

import gc
from pathlib import Path

import numpy as np

from neurovocal.datasets.b2t25_dataset import (
    B2T_BLANK_ID,
    B2T_LOGIT_TO_PHONEME,
    B2T_NUM_CLASSES,
    B2T_SIL_ID,
)
from neurovocal.decoders.stream_a_phoneme_ctc import ctc_greedy_decode_ids
from neurovocal.decoders.streaming_p2g import (
    CompactLexiconTrieLM,
    LexiconWordSpec,
    StreamingLexiconP2G,
    normalize_english_words,
    parse_arpabet_pronunciation,
    word_error_rate,
)

_PH_ID = {ph: idx for idx, ph in enumerate(B2T_LOGIT_TO_PHONEME)}


def _make_spec(word: str, arpabet_str: str, logp: float = -5.0) -> LexiconWordSpec:
    parsed = parse_arpabet_pronunciation(arpabet_str.split())
    assert parsed is not None
    pids, smask = parsed
    return LexiconWordSpec(
        word=word,
        pronunciations=(pids,),
        stress_masks=(smask,),
        unigram_logp=logp,
    )


def _one_hot_log_probs(
    primary_id: int,
    *,
    primary_prob: float = 0.85,
    runner_up_id: int | None = None,
    runner_up_prob: float = 0.10,
) -> np.ndarray:
    probs = np.full(B2T_NUM_CLASSES, 1e-4, dtype=np.float64)
    probs[primary_id] = primary_prob
    if runner_up_id is not None:
        probs[runner_up_id] = runner_up_prob
    probs /= probs.sum()
    return np.log(probs).astype(np.float32)


def test_noisy_ctc_snapback_and_primary_stress_restoration(tmp_path: Path) -> None:
    """Greedy CTC fails on `F UH K AH L`, while Trie P2G recovers `vocal` (`V OW1 K AH0 L`)."""
    entries = [
        _make_spec("quite", "K W AY1 T", logp=-4.5),
        _make_spec("vocal", "V OW1 K AH0 L", logp=-4.8),
        _make_spec("about", "AH0 B AW1 T", logp=-4.2),
    ]
    trie = CompactLexiconTrieLM.from_entries(
        entries,
        train_sentences=["quite vocal about"],
    )

    # Verify gzip JSON roundtrip serialization
    cache_path = trie.save_gzip_json(tmp_path / "mini_lexicon.json.gz")
    trie_loaded = CompactLexiconTrieLM.load_gzip_json(cache_path)
    assert trie_loaded.vocab_size == trie.vocab_size

    # Construct a CTC sequence for "quite vocal" where 'vocal' has F>V and UH>OW acoustically
    frames = [
        _one_hot_log_probs(_PH_ID["K"]),
        _one_hot_log_probs(_PH_ID["W"]),
        _one_hot_log_probs(_PH_ID["AY"]),
        _one_hot_log_probs(_PH_ID["T"]),
        _one_hot_log_probs(B2T_SIL_ID),
        # Noisy onset of "vocal": F (0.52) beats V (0.38), UH (0.50) beats OW (0.40)
        _one_hot_log_probs(
            _PH_ID["F"], primary_prob=0.52, runner_up_id=_PH_ID["V"], runner_up_prob=0.38
        ),
        _one_hot_log_probs(
            _PH_ID["UH"], primary_prob=0.50, runner_up_id=_PH_ID["OW"], runner_up_prob=0.40
        ),
        _one_hot_log_probs(_PH_ID["K"]),
        _one_hot_log_probs(_PH_ID["AH"]),
        _one_hot_log_probs(_PH_ID["L"]),
        _one_hot_log_probs(B2T_SIL_ID),
    ]
    lp_mat = np.stack(frames, axis=0)

    # 1. Verify raw greedy CTC makes 2 phoneme substitutions (`F`, `UH`)
    greedy_ids = ctc_greedy_decode_ids(lp_mat)
    assert _PH_ID["F"] in greedy_ids and _PH_ID["UH"] in greedy_ids

    # 2. Verify StreamingLexiconP2G snaps to "quite vocal" & restores primary stress on OW1
    p2g_snap = StreamingLexiconP2G(trie_loaded, snap_phonemes_to_lexicon=True)
    emitted_events = []
    for t in range(lp_mat.shape[0]):
        evs, _ = p2g_snap.step(lp_mat[t])
        emitted_events.extend(evs)
    tail_evs, _, final_text = p2g_snap.finalize()
    emitted_events.extend(tail_evs)

    assert p2g_snap.committed_sentence == "quite vocal"
    assert final_text == "quite vocal"
    expected_ids = (
        _PH_ID["K"],
        _PH_ID["W"],
        _PH_ID["AY"],
        _PH_ID["T"],
        B2T_SIL_ID,
        _PH_ID["V"],
        _PH_ID["OW"],
        _PH_ID["K"],
        _PH_ID["AH"],
        _PH_ID["L"],
        B2T_SIL_ID,
    )
    assert p2g_snap.emitted_b2t_ids == expected_ids
    # Check primary stress restored on 'oʊ' ('OW1' in 'vocal')
    ow_events = [e for e in emitted_events if e.ipa_symbol == "oʊ"]
    assert len(ow_events) == 1 and ow_events[0].is_stressed is True

    # 3. Verify snap_phonemes_to_lexicon=False preserves raw CTC phonemes while still decoding P2G
    p2g_raw = StreamingLexiconP2G(trie_loaded, snap_phonemes_to_lexicon=False)
    for t in range(lp_mat.shape[0]):
        p2g_raw.step(lp_mat[t])
    _, _, raw_mode_text = p2g_raw.finalize()
    assert raw_mode_text == "quite vocal"
    assert list(p2g_raw.emitted_b2t_ids) == greedy_ids


def test_trigram_homophone_disambiguation() -> None:
    """3-gram context must disambiguate exact homophones (`to` vs `too` on `T UW`)."""
    entries = [
        _make_spec("not", "N AA1 T", logp=-4.0),
        _make_spec("going", "G OW1 IH0 NG", logp=-4.2),
        _make_spec("to", "T UW1", logp=-3.2),
        _make_spec("too", "T UW1", logp=-4.5),
        _make_spec("hard", "HH AA1 R D", logp=-4.8),
        _make_spec("move", "M UW1 V", logp=-4.8),
    ]
    trie = CompactLexiconTrieLM.from_entries(
        entries,
        train_sentences=[
            "not too hard",
            "not too hard",
            "going to move",
            "going to move",
        ],
    )
    p2g = StreamingLexiconP2G(trie, lm_weight=1.2, snap_phonemes_to_lexicon=True)

    seq_not_too = [
        _one_hot_log_probs(_PH_ID["N"]),
        _one_hot_log_probs(_PH_ID["AA"]),
        _one_hot_log_probs(_PH_ID["T"]),
        _one_hot_log_probs(B2T_SIL_ID),
        _one_hot_log_probs(_PH_ID["T"]),
        _one_hot_log_probs(_PH_ID["UW"]),
        _one_hot_log_probs(B2T_SIL_ID),
        _one_hot_log_probs(_PH_ID["HH"]),
        _one_hot_log_probs(_PH_ID["AA"]),
        _one_hot_log_probs(_PH_ID["R"]),
        _one_hot_log_probs(_PH_ID["D"]),
        _one_hot_log_probs(B2T_SIL_ID),
    ]
    for lp in seq_not_too:
        p2g.step(lp)
    _, _, text_out = p2g.finalize()
    assert text_out == "not too hard"


def test_full_cmudict_70k_trie_step_latency_under_2ms() -> None:
    """Full ~71k-word CMUdict Prefix Trie + 3-gram beam must run with P99 < 2.0 ms per step."""
    trie = CompactLexiconTrieLM.from_cmudict_and_corpus(
        train_sentences=[
            "I guess I like to take care of it.",
            "For me, I had no choice but to move.",
            "There's not a whole lot.",
        ],
        max_general_vocab=50000,
    )
    assert trie.vocab_size > 40000
    assert trie.num_nodes > 80000

    p2g = StreamingLexiconP2G(trie, beam_width=36, top_k_acoustic=8)
    rng = np.random.default_rng(2026)

    # Simulate realistic peaked CTC log-probability streams across 600 steps (48 seconds of speech)
    logits = rng.normal(loc=-4.0, scale=1.5, size=(600, B2T_NUM_CLASSES)).astype(np.float32)
    for t in range(600):
        if t % 9 == 0:
            logits[t, B2T_SIL_ID] = 3.5
        elif t % 3 == 0:
            logits[t, B2T_BLANK_ID] = 3.0
        else:
            logits[t, int(rng.integers(1, B2T_SIL_ID))] = 3.2
    # Normalize to log-softmax
    max_l = np.max(logits, axis=-1, keepdims=True)
    log_probs = logits - max_l - np.log(np.sum(np.exp(logits - max_l), axis=-1, keepdims=True))

    # Warm-up 40 steps and flush cyclic GC before P99 microbenchmark
    for t in range(40):
        p2g.step(log_probs[t])
    p2g.reset()
    gc.collect()

    for t in range(40, 600):
        p2g.step(log_probs[t])

    lat_ms = np.asarray(p2g.step_latencies_us, dtype=np.float64) / 1000.0
    p50_ms = float(np.percentile(lat_ms, 50))
    p99_ms = float(np.percentile(lat_ms, 99))
    assert p50_ms < 0.60, f"Full CMUdict Trie P50 latency too high: {p50_ms:.3f} ms"
    assert p99_ms < 2.00, f"Full CMUdict Trie P99 latency exceeded 2.0 ms budget: {p99_ms:.3f} ms"


def test_word_error_rate_and_normalization() -> None:
    assert normalize_english_words("Then, it's twice as hard!") == [
        "then",
        "it's",
        "twice",
        "as",
        "hard",
    ]
    assert word_error_rate([["i", "have", "no", "choice"]], [["i", "have", "no", "choice"]]) == 0.0
    assert word_error_rate([["i", "have", "no", "choice"]], [["i", "had", "no", "voice"]]) == 0.5
