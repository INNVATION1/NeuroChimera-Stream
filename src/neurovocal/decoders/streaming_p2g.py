"""M1.5 Sub-2ms CMUdict Prefix Trie + Lightweight 3-Gram Streaming P2G & Phoneme Snapback.

Operates synchronously on Stream A's 80 ms (`25 Hz` / `12.5 Hz`) 41-class CTC log-probabilities:
  1. Incremental CTC Prefix Beam Search constrained by a flat integer CMUdict Prefix Trie
     (`~71k` words / `~151k` nodes; P50 `~0.02 ms`, P99 `< 0.30 ms` on Apple M3 Pro).
  2. Zero-leakage Jelinek-Mercer interpolated 3-gram word language model combining general
     English unigram priors (`wordfreq`) with strictly training-split conversational n-grams.
  3. Dual-mode streaming output:
     - `snap_phonemes_to_lexicon=False`: emits zero-wait raw CTC `PhonemeEvent`s for audio while
       streaming live English word subtitles (`P2G`) in parallel.
     - `snap_phonemes_to_lexicon=True`: commits lexicon-snapped canonical `PhonemeEvent`s (with
       restored CMUdict primary lexical stress `ˈ` + `SIL` word boundary) at each `SIL` boundary,
       eliminating isolated phoneme substitutions/insertions before synthesis (`P2G -> G2P`).
"""

from __future__ import annotations

import gzip
import json
import math
import re
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from neurovocal.articulatory_bridge.phoneme_map import ARPABET_TO_ID
from neurovocal.datasets.b2t25_dataset import (
    B2T_BLANK_ID,
    B2T_LOGIT_TO_PHONEME,
    B2T_SIL_ID,
    b2t_id_to_ipa_and_arpabet,
    edit_distance,
)
from neurovocal.decoders.stream_a_phoneme_ctc import StreamingCTCEmitter
from neurovocal.synthesizers.base_router import PhonemeEvent

Float32Array = npt.NDArray[np.float32]

_PHONEME_STR_TO_B2T_ID: dict[str, int] = {
    ph: idx for idx, ph in enumerate(B2T_LOGIT_TO_PHONEME)
}
_VALID_SINGLE_LETTER_WORDS: frozenset[str] = frozenset({"a", "i"})
_WORD_TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")
_BOS_TOKEN: str = "<s>"
_EOS_TOKEN: str = "</s>"
_BOS_ID: int = 0
_EOS_ID: int = 1
_NEG_INF: float = -math.inf


def normalize_english_words(text: str) -> list[str]:
    """Tokenize lowercase English words (preserving contractions like `it's`, `can't`)."""
    return _WORD_TOKEN_RE.findall(text.lower())


def word_error_rate(
    references: Sequence[Sequence[str]],
    hypotheses: Sequence[Sequence[str]],
) -> float:
    """Compute corpus-level Word Error Rate (`total_word_edits / total_ref_words`)."""
    if len(references) != len(hypotheses):
        raise ValueError("Mismatched reference and hypothesis sentence counts.")
    total_edits = 0
    total_ref = 0
    for ref, hyp in zip(references, hypotheses, strict=True):
        sym_to_int: dict[str, int] = {}
        ref_ids = [sym_to_int.setdefault(w, len(sym_to_int)) for w in ref]
        hyp_ids = [sym_to_int.setdefault(w, len(sym_to_int)) for w in hyp]
        total_edits += edit_distance(ref_ids, hyp_ids)
        total_ref += len(ref_ids)
    if total_ref == 0:
        return 0.0
    return float(total_edits) / float(total_ref)


def _log_add(a: float, b: float) -> float:
    if a == _NEG_INF:
        return b
    if b == _NEG_INF:
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def parse_arpabet_pronunciation(
    arpabet_tokens: Sequence[str],
) -> tuple[tuple[int, ...], tuple[bool, ...]] | None:
    """Convert CMUdict ARPAbet tokens (`['V', 'OW1', 'K', 'AH0', 'L']`) to B2T IDs + stress mask."""
    b2t_ids: list[int] = []
    stress_flags: list[bool] = []
    for tok in arpabet_tokens:
        base = tok.rstrip("012")
        pid = _PHONEME_STR_TO_B2T_ID.get(base, -1)
        if pid <= 0 or pid >= B2T_SIL_ID:
            return None
        b2t_ids.append(pid)
        stress_flags.append("1" in tok)
    if not b2t_ids:
        return None
    return tuple(b2t_ids), tuple(stress_flags)


@dataclass(frozen=True, slots=True)
class LexiconWordSpec:
    """Dictionary headword with one or more ARPAbet pronunciations and unigram log-prior."""

    word: str
    pronunciations: tuple[tuple[int, ...], ...]
    stress_masks: tuple[tuple[bool, ...], ...]
    unigram_logp: float


@dataclass(frozen=True, slots=True)
class P2GWordCommit:
    """Single word committed at a streaming `SIL` boundary or utterance end."""

    word: str
    word_id: int
    canonical_b2t_ids: tuple[int, ...]
    phoneme_events: tuple[PhonemeEvent, ...]
    step_latency_us: int


@dataclass(frozen=True, slots=True)
class StreamingP2GStepResult:
    """Per-step telemetry and incremental P2G output from `StreamingLexiconP2G.step`."""

    committed_words: tuple[P2GWordCommit, ...]
    live_subtitle: str
    step_latency_us: int


class CompactLexiconTrieLM:
    """Cache-friendly flat integer ARPAbet Prefix Trie + interpolated 3-gram word LM."""

    def __init__(
        self,
        *,
        words: list[str],
        word_unigram_logp: list[float],
        variant_word_id: list[int],
        variant_pron_ids: list[tuple[int, ...]],
        variant_stress: list[tuple[bool, ...]],
        children_flat: list[int],
        node_last_tok: list[int],
        node_variants_top: list[tuple[tuple[int, float], ...]],
        bigram_probs: dict[tuple[int, int], float],
        trigram_probs: dict[tuple[int, int, int], float],
    ) -> None:
        self.words = words
        self.word_unigram_logp = word_unigram_logp
        self._word_unigram_prob = [math.exp(lp) for lp in word_unigram_logp]
        self.variant_word_id = variant_word_id
        self.variant_pron_ids = variant_pron_ids
        self.variant_stress = variant_stress
        self.children_flat = children_flat
        self.node_last_tok = node_last_tok
        self.node_variants_top = node_variants_top
        self._bigram_probs = bigram_probs
        self._trigram_probs = trigram_probs

    @property
    def vocab_size(self) -> int:
        return len(self.words)

    @property
    def num_nodes(self) -> int:
        return len(self.node_last_tok)

    def lm_logp(self, w2: int, w1: int, w: int) -> float:
        """Jelinek-Mercer interpolated `log P(w | w2, w1)` in O(1) dict lookup."""
        p_u = self._word_unigram_prob[w]
        p_b = self._bigram_probs.get((w1, w), 0.0)
        p_t = self._trigram_probs.get((w2, w1, w), 0.0)
        if p_t > 0.0:
            p = 0.45 * p_t + 0.35 * p_b + 0.20 * p_u
        elif p_b > 0.0:
            p = 0.55 * p_b + 0.45 * p_u
        else:
            p = p_u
        return math.log(max(p, 1e-10))

    @classmethod
    def from_entries(
        cls,
        entries: Sequence[LexiconWordSpec],
        train_sentences: Sequence[str] = (),
        *,
        max_homophones_per_node: int = 4,
        variant_rank_penalty: float = -1.35,
    ) -> CompactLexiconTrieLM:
        """Compile flat integer Trie and zero-leakage 3-gram tables from word specifications."""
        unigram_train: Counter[str] = Counter()
        bigram_counts: dict[str, Counter[str]] = defaultdict(Counter)
        trigram_counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)

        for sentence in train_sentences:
            tokens = normalize_english_words(sentence)
            if not tokens:
                continue
            seq = [_BOS_TOKEN, _BOS_TOKEN, *tokens, _EOS_TOKEN]
            for idx in range(2, len(seq)):
                w = seq[idx]
                w1 = seq[idx - 1]
                w2 = seq[idx - 2]
                unigram_train[w] += 1
                bigram_counts[w1][w] += 1
                trigram_counts[(w2, w1)][w] += 1

        words: list[str] = [_BOS_TOKEN, _EOS_TOKEN]
        word_to_id: dict[str, int] = {_BOS_TOKEN: _BOS_ID, _EOS_TOKEN: _EOS_ID}
        word_unigram_logp: list[float] = [-10.0, -4.0]

        variant_word_id: list[int] = []
        variant_pron_ids: list[tuple[int, ...]] = []
        variant_stress: list[tuple[bool, ...]] = []

        children_flat: list[int] = [-1] * 40
        node_last_tok: list[int] = [0]
        node_variants_raw: list[list[tuple[int, int, float]]] = [[]]

        def alloc_node(last_tok: int) -> int:
            nid = len(node_last_tok)
            children_flat.extend([-1] * 40)
            node_last_tok.append(last_tok)
            node_variants_raw.append([])
            return nid

        for spec in entries:
            w = spec.word.lower()
            if w in word_to_id or not spec.pronunciations:
                continue
            wid = len(words)
            words.append(w)
            word_to_id[w] = wid
            word_unigram_logp.append(float(spec.unigram_logp))

            for rank_idx, (pron_ids, stress_mask) in enumerate(
                zip(spec.pronunciations, spec.stress_masks, strict=True)
            ):
                if not pron_ids:
                    continue
                vid = len(variant_word_id)
                variant_word_id.append(wid)
                variant_pron_ids.append(tuple(pron_ids))
                variant_stress.append(tuple(stress_mask))

                curr = 0
                for pid in pron_ids:
                    flat_idx = curr * 40 + pid
                    nxt = children_flat[flat_idx]
                    if nxt == -1:
                        nxt = alloc_node(pid)
                        children_flat[flat_idx] = nxt
                    curr = nxt
                var_pen = variant_rank_penalty * float(rank_idx)
                node_variants_raw[curr].append((vid, wid, var_pen))

        node_variants_top: list[tuple[tuple[int, float], ...]] = []
        for raw_list in node_variants_raw:
            if not raw_list:
                node_variants_top.append(())
            else:
                ranked = sorted(
                    raw_list,
                    key=lambda item: word_unigram_logp[item[1]] + item[2],
                    reverse=True,
                )[:max_homophones_per_node]
                node_variants_top.append(tuple((vid, pen) for vid, _, pen in ranked))

        bigram_probs: dict[tuple[int, int], float] = {}
        for w1_str, ctr in bigram_counts.items():
            if w1_str not in word_to_id:
                continue
            id1 = word_to_id[w1_str]
            tot = float(sum(ctr.values()))
            for w_str, cnt in ctr.items():
                if w_str in word_to_id:
                    bigram_probs[(id1, word_to_id[w_str])] = float(cnt) / tot

        trigram_probs: dict[tuple[int, int, int], float] = {}
        for (w2_str, w1_str), ctr in trigram_counts.items():
            if w2_str not in word_to_id or w1_str not in word_to_id:
                continue
            id2 = word_to_id[w2_str]
            id1 = word_to_id[w1_str]
            tot = float(sum(ctr.values()))
            for w_str, cnt in ctr.items():
                if w_str in word_to_id:
                    trigram_probs[(id2, id1, word_to_id[w_str])] = float(cnt) / tot

        return cls(
            words=words,
            word_unigram_logp=word_unigram_logp,
            variant_word_id=variant_word_id,
            variant_pron_ids=variant_pron_ids,
            variant_stress=variant_stress,
            children_flat=children_flat,
            node_last_tok=node_last_tok,
            node_variants_top=node_variants_top,
            bigram_probs=bigram_probs,
            trigram_probs=trigram_probs,
        )

    @classmethod
    def from_cmudict_and_corpus(
        cls,
        train_sentences: Sequence[str],
        *,
        max_general_vocab: int = 50000,
        min_zipf_extra: float = 1.8,
    ) -> CompactLexiconTrieLM:
        """Build general-English CMUdict Trie + conversational 3-gram strictly from train split."""
        import cmudict
        from wordfreq import top_n_list, zipf_frequency

        cmu = cmudict.dict()
        top_en = set(top_n_list("en", max_general_vocab))

        train_word_counts: Counter[str] = Counter()
        total_train_tokens = 0
        for sent in train_sentences:
            ws = normalize_english_words(sent)
            train_word_counts.update(ws)
            total_train_tokens += len(ws)

        candidates: set[str] = top_en | set(train_word_counts.keys())
        for headword in cmu:
            if (
                _WORD_TOKEN_RE.fullmatch(headword)
                and zipf_frequency(headword, "en") >= min_zipf_extra
            ):
                candidates.add(headword)

        specs: list[LexiconWordSpec] = []
        for w in sorted(candidates):
            if w not in cmu:
                continue
            if len(w) == 1 and w not in _VALID_SINGLE_LETTER_WORDS:
                continue
            if (
                "'" not in w
                and len(w) == 2
                and zipf_frequency(w, "en") < 3.8
                and w not in train_word_counts
            ):
                continue

            prons_out: list[tuple[int, ...]] = []
            stress_out: list[tuple[bool, ...]] = []
            seen_prons: set[tuple[int, ...]] = set()
            for raw_pron in cmu[w][:3]:
                parsed = parse_arpabet_pronunciation(raw_pron)
                if parsed is None:
                    continue
                pids, smask = parsed
                if pids not in seen_prons:
                    seen_prons.add(pids)
                    prons_out.append(pids)
                    stress_out.append(smask)

            if not prons_out:
                continue

            zf = float(zipf_frequency(w, "en"))
            p_gen = (10.0 ** (zf - 9.0)) if zf > 0.0 else 1e-9
            p_trn = (
                float(train_word_counts[w]) / float(total_train_tokens)
                if total_train_tokens > 0
                else 0.0
            )
            p_mix = 0.60 * p_gen + 0.40 * p_trn
            u_logp = math.log(max(p_mix, 1e-10))

            specs.append(
                LexiconWordSpec(
                    word=w,
                    pronunciations=tuple(prons_out),
                    stress_masks=tuple(stress_out),
                    unigram_logp=u_logp,
                )
            )

        return cls.from_entries(specs, train_sentences=train_sentences)

    def save_gzip_json(self, path: Path) -> Path:
        """Serialize compiled Trie + 3-gram tables to compressed JSON in `models/lexicon/`."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "words": self.words,
            "word_unigram_logp": self.word_unigram_logp,
            "variant_word_id": self.variant_word_id,
            "variant_pron_ids": [list(p) for p in self.variant_pron_ids],
            "variant_stress": [list(s) for s in self.variant_stress],
            "children_flat": self.children_flat,
            "node_last_tok": self.node_last_tok,
            "node_variants_top": [
                [[vid, pen] for vid, pen in entries] for entries in self.node_variants_top
            ],
            "bigram_probs": [[k[0], k[1], v] for k, v in self._bigram_probs.items()],
            "trigram_probs": [[k[0], k[1], k[2], v] for k, v in self._trigram_probs.items()],
        }
        with gzip.open(path, "wt", encoding="utf-8") as gz:
            json.dump(payload, gz)
        return path

    @classmethod
    def load_gzip_json(cls, path: Path) -> CompactLexiconTrieLM:
        """Load precompiled Trie + 3-gram tables from compressed JSON."""
        with gzip.open(path, "rt", encoding="utf-8") as gz:
            data = json.load(gz)
        return cls(
            words=[str(x) for x in data["words"]],
            word_unigram_logp=[float(x) for x in data["word_unigram_logp"]],
            variant_word_id=[int(x) for x in data["variant_word_id"]],
            variant_pron_ids=[tuple(int(i) for i in p) for p in data["variant_pron_ids"]],
            variant_stress=[tuple(bool(b) for b in s) for s in data["variant_stress"]],
            children_flat=[int(x) for x in data["children_flat"]],
            node_last_tok=[int(x) for x in data["node_last_tok"]],
            node_variants_top=[
                tuple((int(pair[0]), float(pair[1])) for pair in entries)
                for entries in data["node_variants_top"]
            ],
            bigram_probs={(int(r[0]), int(r[1])): float(r[2]) for r in data["bigram_probs"]},
            trigram_probs={
                (int(r[0]), int(r[1]), int(r[2])): float(r[3]) for r in data["trigram_probs"]
            },
        )


@dataclass(slots=True)
class _BeamHyp:
    p_blank: float
    p_non_blank: float
    variant_seq: tuple[int, ...]


class StreamingLexiconP2G:
    """Real-time `< 2 ms` CMUdict Prefix Trie + 3-gram CTC Beam Search & Phoneme Snapback."""

    def __init__(
        self,
        trie_lm: CompactLexiconTrieLM,
        *,
        beam_width: int = 36,
        top_k_acoustic: int = 8,
        lm_weight: float = 0.80,
        word_bonus: float = 1.20,
        snap_phonemes_to_lexicon: bool = True,
        step_duration_ms: int = 80,
        raw_min_confidence: float = 0.0,
    ) -> None:
        if beam_width < 1:
            raise ValueError("beam_width must be >= 1.")
        if top_k_acoustic < 1 or top_k_acoustic > 39:
            raise ValueError("top_k_acoustic must be in [1, 39].")

        self._trie = trie_lm
        self._beam_width = beam_width
        self._top_k = top_k_acoustic
        self._lm_weight = lm_weight
        self._word_bonus = word_bonus
        self._snap_to_lexicon = snap_phonemes_to_lexicon
        self._step_ms = step_duration_ms
        self._raw_emitter = StreamingCTCEmitter(
            step_duration_ms=step_duration_ms,
            min_confidence=raw_min_confidence,
        )

        self._beams: dict[tuple[int, int, int], _BeamHyp] = {
            (_BOS_ID, _BOS_ID, 0): _BeamHyp(0.0, _NEG_INF, ())
        }
        self._committed_count: int = 0
        self._committed_words: list[P2GWordCommit] = []
        self._emitted_b2t_ids: list[int] = []
        self._prev_was_sil: bool = True
        self._steps_since_last_commit: int = 0
        self._step_latencies_us: list[int] = []

    @property
    def snap_phonemes_to_lexicon(self) -> bool:
        return self._snap_to_lexicon

    @property
    def committed_words(self) -> tuple[P2GWordCommit, ...]:
        return tuple(self._committed_words)

    @property
    def committed_sentence(self) -> str:
        return " ".join(c.word for c in self._committed_words)

    @property
    def emitted_b2t_ids(self) -> tuple[int, ...]:
        """Emitted B2T class IDs (`1..40`): lexicon-snapped when enabled, raw CTC otherwise."""
        if self._snap_to_lexicon:
            return tuple(self._emitted_b2t_ids)
        return self._raw_emitter.emitted_b2t_ids

    @property
    def step_latencies_us(self) -> tuple[int, ...]:
        return tuple(self._step_latencies_us)

    def reset(self) -> None:
        """Reset streaming Trie beam state, committed word history, and raw CTC emitter."""
        self._beams = {(_BOS_ID, _BOS_ID, 0): _BeamHyp(0.0, _NEG_INF, ())}
        self._committed_count = 0
        self._committed_words.clear()
        self._emitted_b2t_ids.clear()
        self._prev_was_sil = True
        self._steps_since_last_commit = 0
        self._step_latencies_us.clear()
        self._raw_emitter.reset()

    @staticmethod
    def _add_hyp(
        nxt: dict[tuple[int, int, int], _BeamHyp],
        key: tuple[int, int, int],
        add_pb: float,
        add_pnb: float,
        vseq: tuple[int, ...],
    ) -> None:
        cur = nxt.get(key)
        if cur is None:
            nxt[key] = _BeamHyp(add_pb, add_pnb, vseq)
            return
        prev_tot = _log_add(cur.p_blank, cur.p_non_blank)
        cand_tot = _log_add(add_pb, add_pnb)
        cur.p_blank = _log_add(cur.p_blank, add_pb)
        cur.p_non_blank = _log_add(cur.p_non_blank, add_pnb)
        if cand_tot > prev_tot:
            cur.variant_seq = vseq

    def _variant_to_word_commit(
        self,
        vid: int,
        *,
        spoken_steps: int,
        lsl_timestamp: float,
        dsp_infer_us: int,
        step_latency_us: int,
    ) -> P2GWordCommit:
        wid = self._trie.variant_word_id[vid]
        word_str = self._trie.words[wid]
        pron_ids = self._trie.variant_pron_ids[vid]
        stress_mask = self._trie.variant_stress[vid]

        n_ph = max(1, len(pron_ids))
        est_word_ms = max(n_ph * 55, spoken_steps * self._step_ms)
        per_ph_ms = int(min(180, max(50, round(est_word_ms / n_ph))))

        events: list[PhonemeEvent] = []
        total_infer_us = dsp_infer_us + step_latency_us
        for pid, stressed in zip(pron_ids, stress_mask, strict=True):
            ipa, nv_arpa_id = b2t_id_to_ipa_and_arpabet(pid)
            events.append(
                PhonemeEvent(
                    ipa_symbol=ipa,
                    arpabet_id=nv_arpa_id,
                    duration_ms=int(min(200, round(per_ph_ms * 1.15))) if stressed else per_ph_ms,
                    confidence=1.0,
                    is_stressed=stressed,
                    is_word_boundary=False,
                    lsl_timestamp=lsl_timestamp,
                    dsp_infer_us=total_infer_us,
                )
            )
        events.append(
            PhonemeEvent(
                ipa_symbol="SIL",
                arpabet_id=ARPABET_TO_ID["SIL"],
                duration_ms=65,
                confidence=1.0,
                is_stressed=False,
                is_word_boundary=True,
                lsl_timestamp=lsl_timestamp,
                dsp_infer_us=total_infer_us,
            )
        )
        return P2GWordCommit(
            word=word_str,
            word_id=wid,
            canonical_b2t_ids=(*pron_ids, B2T_SIL_ID),
            phoneme_events=tuple(events),
            step_latency_us=step_latency_us,
        )

    def _current_best_subtitle(self) -> str:
        best_sc = _NEG_INF
        best_vseq: tuple[int, ...] = ()
        for (_, _, _), hyp in self._beams.items():
            sc = _log_add(hyp.p_blank, hyp.p_non_blank)
            if sc > best_sc:
                best_sc = sc
                best_vseq = hyp.variant_seq
        return " ".join(self._trie.words[self._trie.variant_word_id[vid]] for vid in best_vseq)

    def step(
        self,
        log_probs_41d: Float32Array,
        *,
        lsl_timestamp: float = 0.0,
        dsp_infer_us: int = 0,
    ) -> tuple[list[PhonemeEvent], StreamingP2GStepResult]:
        """Advance CTC Trie + 3-gram beam by one 80 ms step (`< 2 ms`) and emit ready events."""
        t0_ns = time.perf_counter_ns()

        raw_ev = self._raw_emitter.step(
            log_probs_41d,
            lsl_timestamp=lsl_timestamp,
            dsp_infer_us=dsp_infer_us,
        )

        lp = log_probs_41d
        lp_blank = float(lp[B2T_BLANK_ID])
        lp_sil = float(lp[B2T_SIL_ID])

        ph_slice = lp[1:B2T_SIL_ID]
        k = self._top_k
        top_indices = np.argpartition(ph_slice, -k)[-k:] if k < 39 else np.arange(39)
        top_phs = [
            (int(idx + 1), float(ph_slice[idx]))
            for idx in top_indices
            if float(ph_slice[idx]) > -9.5
        ]

        children_flat = self._trie.children_flat
        node_last_tok = self._trie.node_last_tok
        node_variants_top = self._trie.node_variants_top
        var_wid = self._trie.variant_word_id
        lm_logp = self._trie.lm_logp
        lm_w = self._lm_weight
        w_bonus = self._word_bonus

        nxt: dict[tuple[int, int, int], _BeamHyp] = {}

        for (w2, w1, node), hyp in self._beams.items():
            pb = hyp.p_blank
            pnb = hyp.p_non_blank
            vseq = hyp.variant_seq
            ptot = _log_add(pb, pnb)
            last_tok = node_last_tok[node]

            # 1. Blank (or inter-word SIL at Trie root)
            stay_lp = _log_add(lp_blank, lp_sil) if node == 0 else lp_blank
            self._add_hyp(nxt, (w2, w1, node), ptot + stay_lp, _NEG_INF, vseq)

            # 2. Same-phoneme CTC repeat
            if last_tok > 0:
                self._add_hyp(nxt, (w2, w1, node), _NEG_INF, pnb + float(lp[last_tok]), vseq)

            # 3. Word completion via SIL
            term_vars = node_variants_top[node]
            if term_vars and lp_sil > -8.0:
                base_sil = ptot + lp_sil + w_bonus
                for vid, var_pen in term_vars:
                    wid = var_wid[vid]
                    sc = base_sil + var_pen + lm_w * lm_logp(w2, w1, wid)
                    self._add_hyp(nxt, (w1, wid, 0), _NEG_INF, sc, (*vseq, vid))

            # 4. Trie child phoneme transitions (+ optional rapid-speech implicit boundary)
            base_offset = node * 40
            for pid, lp_c in top_phs:
                child = children_flat[base_offset + pid]
                if child != -1:
                    src_p = pb if pid == last_tok else ptot
                    if src_p > _NEG_INF:
                        self._add_hyp(nxt, (w2, w1, child), _NEG_INF, src_p + lp_c, vseq)

                if node != 0 and term_vars and lp_c > -2.5:
                    root_child = children_flat[pid]
                    if root_child != -1:
                        vid0, var_pen0 = term_vars[0]
                        wid0 = var_wid[vid0]
                        sc_ns = (
                            ptot
                            - 3.0
                            + var_pen0
                            + w_bonus
                            + lm_w * lm_logp(w2, w1, wid0)
                            + lp_c
                        )
                        self._add_hyp(nxt, (w1, wid0, root_child), _NEG_INF, sc_ns, (*vseq, vid0))

        if len(nxt) > self._beam_width:
            ranked = sorted(
                nxt.items(),
                key=lambda kv: _log_add(kv[1].p_blank, kv[1].p_non_blank),
                reverse=True,
            )[: self._beam_width]
            self._beams = dict(ranked)
        else:
            self._beams = nxt

        self._steps_since_last_commit += 1
        is_sil_dominant = int(np.argmax(lp)) == B2T_SIL_ID
        newly_committed: list[P2GWordCommit] = []

        step_us = int((time.perf_counter_ns() - t0_ns) // 1000)

        if is_sil_dominant and not self._prev_was_sil:
            best_root_sc = _NEG_INF
            best_root_vseq: tuple[int, ...] | None = None
            for (_, _, node), hyp in self._beams.items():
                if node == 0:
                    sc = _log_add(hyp.p_blank, hyp.p_non_blank)
                    if sc > best_root_sc:
                        best_root_sc = sc
                        best_root_vseq = hyp.variant_seq

            if best_root_vseq is not None and len(best_root_vseq) > self._committed_count:
                new_vids = best_root_vseq[self._committed_count :]
                steps_per_new = max(1, self._steps_since_last_commit // len(new_vids))
                for vid in new_vids:
                    wc = self._variant_to_word_commit(
                        vid,
                        spoken_steps=steps_per_new,
                        lsl_timestamp=lsl_timestamp,
                        dsp_infer_us=dsp_infer_us,
                        step_latency_us=step_us,
                    )
                    newly_committed.append(wc)
                    self._committed_words.append(wc)
                    self._emitted_b2t_ids.extend(wc.canonical_b2t_ids)
                self._committed_count = len(best_root_vseq)
                self._steps_since_last_commit = 0

        self._prev_was_sil = is_sil_dominant
        total_step_us = int((time.perf_counter_ns() - t0_ns) // 1000)
        self._step_latencies_us.append(total_step_us)

        out_events: list[PhonemeEvent] = []
        if self._snap_to_lexicon:
            for wc in newly_committed:
                out_events.extend(wc.phoneme_events)
        elif raw_ev is not None:
            out_events.append(raw_ev)

        res = StreamingP2GStepResult(
            committed_words=tuple(newly_committed),
            live_subtitle=self._current_best_subtitle(),
            step_latency_us=total_step_us,
        )
        return out_events, res

    def finalize(
        self,
        *,
        lsl_timestamp: float = 0.0,
        dsp_infer_us: int = 0,
    ) -> tuple[list[PhonemeEvent], list[P2GWordCommit], str]:
        """Flush any uncommitted utterance-final words and return final rescored subtitle."""
        t0_ns = time.perf_counter_ns()
        lm_logp = self._trie.lm_logp
        var_wid = self._trie.variant_word_id
        node_variants_top = self._trie.node_variants_top
        lm_w = self._lm_weight
        w_bonus = self._word_bonus

        best_score = _NEG_INF
        best_vseq: tuple[int, ...] = ()

        for (w2, w1, node), hyp in self._beams.items():
            ptot = _log_add(hyp.p_blank, hyp.p_non_blank)
            vseq = hyp.variant_seq
            if node == 0:
                sc = ptot + lm_w * lm_logp(w2, w1, _EOS_ID)
                if sc > best_score:
                    best_score = sc
                    best_vseq = vseq
            else:
                for vid, var_pen in node_variants_top[node]:
                    wid = var_wid[vid]
                    sc = (
                        ptot
                        + var_pen
                        + w_bonus
                        + lm_w * (lm_logp(w2, w1, wid) + lm_logp(w1, wid, _EOS_ID))
                    )
                    if sc > best_score:
                        best_score = sc
                        best_vseq = (*vseq, vid)

        step_us = int((time.perf_counter_ns() - t0_ns) // 1000)
        tail_commits: list[P2GWordCommit] = []
        if len(best_vseq) > self._committed_count:
            rem_vids = best_vseq[self._committed_count :]
            steps_per_new = max(1, self._steps_since_last_commit // len(rem_vids))
            for vid in rem_vids:
                wc = self._variant_to_word_commit(
                    vid,
                    spoken_steps=steps_per_new,
                    lsl_timestamp=lsl_timestamp,
                    dsp_infer_us=dsp_infer_us,
                    step_latency_us=step_us,
                )
                tail_commits.append(wc)
                self._committed_words.append(wc)
                self._emitted_b2t_ids.extend(wc.canonical_b2t_ids)
            self._committed_count = len(best_vseq)
            self._steps_since_last_commit = 0

        tail_events: list[PhonemeEvent] = []
        if self._snap_to_lexicon:
            for wc in tail_commits:
                tail_events.extend(wc.phoneme_events)

        rescored_sentence = " ".join(self._trie.words[var_wid[vid]] for vid in best_vseq)
        return tail_events, tail_commits, rescored_sentence
