"""Standard 41-token Brain-to-Text ARPAbet <-> IPA vocabulary and canonical tract targets."""

from __future__ import annotations

# 39 standard ARPAbet phonemes + SIL (39) + BLANK (40), matching Brain-to-Text '24/'25
ARPABET_VOCAB: tuple[str, ...] = (
    "AA",
    "AE",
    "AH",
    "AO",
    "AW",
    "AY",
    "B",
    "CH",
    "D",
    "DH",
    "EH",
    "ER",
    "EY",
    "F",
    "G",
    "HH",
    "IH",
    "IY",
    "JH",
    "K",
    "L",
    "M",
    "N",
    "NG",
    "OW",
    "OY",
    "P",
    "R",
    "S",
    "SH",
    "T",
    "TH",
    "UH",
    "UW",
    "V",
    "W",
    "Y",
    "Z",
    "ZH",
    "SIL",
    "BLANK",
)

SILENCE_ID: int = 39
BLANK_ID: int = 40

ARPABET_TO_ID: dict[str, int] = {tok: idx for idx, tok in enumerate(ARPABET_VOCAB)}

ARPABET_TO_IPA: dict[str, str] = {
    "AA": "ɑ",
    "AE": "æ",
    "AH": "ʌ",
    "AO": "ɔ",
    "AW": "aʊ",
    "AY": "aɪ",
    "B": "b",
    "CH": "tʃ",
    "D": "d",
    "DH": "ð",
    "EH": "ɛ",
    "ER": "ɝ",
    "EY": "eɪ",
    "F": "f",
    "G": "ɡ",
    "HH": "h",
    "IH": "ɪ",
    "IY": "i",
    "JH": "dʒ",
    "K": "k",
    "L": "l",
    "M": "m",
    "N": "n",
    "NG": "ŋ",
    "OW": "oʊ",
    "OY": "ɔɪ",
    "P": "p",
    "R": "ɹ",
    "S": "s",
    "SH": "ʃ",
    "T": "t",
    "TH": "θ",
    "UH": "ʊ",
    "UW": "u",
    "V": "v",
    "W": "w",
    "Y": "j",
    "Z": "z",
    "ZH": "ʒ",
    "SIL": "SIL",
    "BLANK": "",
}

IPA_TO_ARPABET_ID: dict[str, int] = {
    ipa: ARPABET_TO_ID[arpa] for arpa, ipa in ARPABET_TO_IPA.items() if ipa
}

# Canonical 8D physical targets:
# (tongue_x, tongue_y, tongue_tip, jaw_open, lip_aperture, velum, lung_pressure, vocal_fold_tension)
Tract8D = tuple[float, float, float, float, float, float, float, float]

_NEUTRAL_SILENCE_TRACT: Tract8D = (0.50, 0.45, 0.25, 0.15, 0.35, 0.02, 0.00, 0.40)

IPA_TO_DEFAULT_TRACT_8D: dict[str, Tract8D] = {
    "SIL": _NEUTRAL_SILENCE_TRACT,
    "ɑ": (0.25, 0.20, 0.15, 0.78, 0.75, 0.02, 0.72, 0.50),
    "æ": (0.65, 0.28, 0.25, 0.72, 0.72, 0.02, 0.70, 0.52),
    "ʌ": (0.45, 0.40, 0.22, 0.52, 0.55, 0.02, 0.68, 0.50),
    "ɔ": (0.22, 0.35, 0.15, 0.60, 0.35, 0.02, 0.70, 0.48),
    "aʊ": (0.30, 0.32, 0.18, 0.62, 0.42, 0.02, 0.72, 0.52),
    "aɪ": (0.52, 0.42, 0.30, 0.60, 0.62, 0.02, 0.72, 0.54),
    "ɛ": (0.68, 0.52, 0.32, 0.50, 0.60, 0.02, 0.68, 0.52),
    "ɝ": (0.48, 0.58, 0.65, 0.38, 0.40, 0.02, 0.68, 0.50),
    "eɪ": (0.75, 0.68, 0.38, 0.38, 0.58, 0.02, 0.70, 0.55),
    "ɪ": (0.74, 0.72, 0.40, 0.30, 0.55, 0.02, 0.66, 0.54),
    "i": (0.86, 0.88, 0.48, 0.18, 0.58, 0.02, 0.68, 0.58),
    "oʊ": (0.20, 0.58, 0.15, 0.38, 0.25, 0.02, 0.70, 0.50),
    "ɔɪ": (0.48, 0.52, 0.28, 0.48, 0.38, 0.02, 0.70, 0.52),
    "ʊ": (0.26, 0.68, 0.18, 0.28, 0.26, 0.02, 0.66, 0.50),
    "u": (0.16, 0.85, 0.15, 0.16, 0.16, 0.02, 0.68, 0.54),
    # Bilabials
    "p": (0.50, 0.45, 0.25, 0.18, 0.00, 0.01, 0.82, 0.12),
    "b": (0.50, 0.45, 0.25, 0.18, 0.00, 0.01, 0.68, 0.48),
    "m": (0.50, 0.45, 0.25, 0.18, 0.00, 0.88, 0.62, 0.50),
    # Labiodentals & dentals
    "f": (0.50, 0.45, 0.25, 0.20, 0.10, 0.01, 0.78, 0.12),
    "v": (0.50, 0.45, 0.25, 0.20, 0.10, 0.01, 0.68, 0.48),
    "θ": (0.62, 0.50, 0.85, 0.22, 0.38, 0.01, 0.76, 0.12),
    "ð": (0.62, 0.50, 0.85, 0.22, 0.38, 0.01, 0.66, 0.48),
    # Alveolars & postalveolars
    "t": (0.65, 0.60, 0.98, 0.20, 0.45, 0.01, 0.82, 0.12),
    "d": (0.65, 0.60, 0.98, 0.20, 0.45, 0.01, 0.68, 0.48),
    "n": (0.65, 0.60, 0.96, 0.22, 0.45, 0.88, 0.62, 0.50),
    "s": (0.68, 0.64, 0.90, 0.16, 0.42, 0.01, 0.80, 0.10),
    "z": (0.68, 0.64, 0.90, 0.16, 0.42, 0.01, 0.70, 0.48),
    "ʃ": (0.62, 0.72, 0.82, 0.20, 0.30, 0.01, 0.80, 0.10),
    "ʒ": (0.62, 0.72, 0.82, 0.20, 0.30, 0.01, 0.70, 0.48),
    "tʃ": (0.64, 0.74, 0.94, 0.18, 0.30, 0.01, 0.82, 0.10),
    "dʒ": (0.64, 0.74, 0.94, 0.18, 0.30, 0.01, 0.70, 0.48),
    "l": (0.60, 0.55, 0.92, 0.32, 0.50, 0.02, 0.65, 0.50),
    "ɹ": (0.46, 0.62, 0.72, 0.32, 0.34, 0.02, 0.65, 0.50),
    # Velars, glottals & glides
    "k": (0.24, 0.95, 0.20, 0.26, 0.48, 0.01, 0.82, 0.12),
    "ɡ": (0.24, 0.95, 0.20, 0.26, 0.48, 0.01, 0.68, 0.48),
    "ŋ": (0.24, 0.94, 0.20, 0.26, 0.48, 0.88, 0.62, 0.50),
    "h": (0.50, 0.48, 0.25, 0.42, 0.52, 0.02, 0.75, 0.15),
    "w": (0.18, 0.82, 0.15, 0.18, 0.14, 0.02, 0.65, 0.52),
    "j": (0.84, 0.86, 0.45, 0.18, 0.55, 0.02, 0.65, 0.54),
}


def arpabet_to_ipa(arpabet: str) -> str:
    """Convert an ARPAbet token (strip stress digits like 'AH0' -> 'AH') to IPA."""
    cleaned = arpabet.strip().upper().rstrip("012")
    if cleaned not in ARPABET_TO_IPA:
        raise KeyError(f"Unknown ARPAbet phoneme token: {arpabet!r}")
    return ARPABET_TO_IPA[cleaned]


def ipa_to_tract_target(ipa_symbol: str) -> Tract8D:
    """Return canonical 8D articulatory target for an IPA symbol or neutral rest."""
    return IPA_TO_DEFAULT_TRACT_8D.get(ipa_symbol, _NEUTRAL_SILENCE_TRACT)


__all__ = [
    "ARPABET_TO_ID",
    "ARPABET_TO_IPA",
    "ARPABET_VOCAB",
    "BLANK_ID",
    "IPA_TO_ARPABET_ID",
    "IPA_TO_DEFAULT_TRACT_8D",
    "SILENCE_ID",
    "Tract8D",
    "arpabet_to_ipa",
    "ipa_to_tract_target",
]
