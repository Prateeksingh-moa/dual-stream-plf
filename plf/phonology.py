"""English (ARPAbet; default) or Dutch (PLF_LANG=nl, see phonology_nl.py) phone set, the 21 phonological features (PLFs) of
Thienpondt et al. (ICASSP 2025, Fig. 2), and the PLF-to-phone matrix M.

M[p, f] in [-1, 1]: 1 = feature expected active, -1 = expected inactive,
0 = irrelevant. Fractional positive values in the two grouped vowel-position
attributes (horizontal: front/central/back, vertical: high/mid/low) express
partial / transitional positions (e.g. diphthongs).
"""
import os

import numpy as np

LANG = os.environ.get("PLF_LANG", "en")

PLFS = ["speech", "voiced", "nasal", "rounded", "vowel", "front", "central",
        "back", "high", "mid", "low", "diphthong", "turbulent", "plosive",
        "fricative", "sonorant", "lateral", "labial", "coronal", "alveolar",
        "dorsal"]
F = len(PLFS)
HORIZ = ["front", "central", "back"]
VERT = ["high", "mid", "low"]

VOWELS = ["IY", "IH", "EH", "AE", "AH", "ER", "AA", "AO", "UH", "UW",
          "AY", "AW", "EY", "OW", "OY"]
CONSONANTS = ["P", "B", "T", "D", "K", "G", "CH", "JH", "F", "V", "TH", "DH",
              "S", "Z", "SH", "ZH", "HH", "M", "N", "NG", "L", "R", "W", "Y"]
SIL = "SIL"

# vowel: (horizontal positions, vertical positions, rounded, diphthong)
_VOWEL_DEF = {
    "IY": ({"front": 1}, {"high": 1}, -1, -1),
    "IH": ({"front": 1}, {"high": .75, "mid": .25}, -1, -1),
    "EH": ({"front": 1}, {"mid": 1}, -1, -1),
    "AE": ({"front": 1}, {"low": 1}, -1, -1),
    "AH": ({"central": 1}, {"mid": .5, "low": .5}, -1, -1),
    "ER": ({"central": 1}, {"mid": 1}, -1, -1),
    "AA": ({"back": 1}, {"low": 1}, -1, -1),
    "AO": ({"back": 1}, {"mid": .5, "low": .5}, 1, -1),
    "UH": ({"back": 1}, {"high": .75, "mid": .25}, 1, -1),
    "UW": ({"back": 1}, {"high": 1}, 1, -1),
    "AY": ({"central": .5, "front": .5}, {"low": .5, "high": .5}, -1, 1),
    "AW": ({"central": .5, "back": .5}, {"low": .5, "high": .5}, 0, 1),
    "EY": ({"front": 1}, {"mid": .5, "high": .5}, -1, 1),
    "OW": ({"back": 1}, {"mid": .5, "high": .5}, 1, 1),
    "OY": ({"back": .5, "front": .5}, {"mid": .5, "high": .5}, 0, 1),
}

# consonant feature sets (features listed are active; place features may be 0)
_C = {
    "P": "plosive labial", "B": "voiced plosive labial",
    "T": "plosive coronal alveolar", "D": "voiced plosive coronal alveolar",
    "K": "plosive dorsal", "G": "voiced plosive dorsal",
    "CH": "turbulent plosive fricative coronal",
    "JH": "voiced turbulent plosive fricative coronal",
    "F": "turbulent fricative labial", "V": "voiced turbulent fricative labial",
    "TH": "turbulent fricative coronal", "DH": "voiced turbulent fricative coronal",
    "S": "turbulent fricative coronal alveolar",
    "Z": "voiced turbulent fricative coronal alveolar",
    "SH": "turbulent fricative coronal", "ZH": "voiced turbulent fricative coronal",
    "HH": "turbulent fricative",
    "M": "voiced nasal sonorant labial",
    "N": "voiced nasal sonorant coronal alveolar",
    "NG": "voiced nasal sonorant dorsal",
    "L": "voiced sonorant lateral coronal alveolar",
    "R": "voiced sonorant coronal",
    "W": "voiced sonorant rounded labial dorsal",
    "Y": "voiced sonorant dorsal",
}
# partially / ambiguously present features -> 0 (irrelevant)
_C_ZERO = {
    "R": ["rounded", "alveolar"], "SH": ["rounded", "alveolar"],
    "ZH": ["rounded", "alveolar"], "CH": ["rounded", "alveolar"],
    "JH": ["rounded", "alveolar"], "HH": ["labial", "coronal", "alveolar", "dorsal"],
    "Y": ["coronal"], "P": ["turbulent"], "B": ["turbulent"], "T": ["turbulent"],
    "D": ["turbulent"], "K": ["turbulent"], "G": ["turbulent"],
}

if LANG == "nl":
    from .phonology_nl import CONS_DEF as _C, CONS_ZERO as _C_ZERO, CONSONANTS, VOWEL_DEF as _VOWEL_DEF, VOWELS  # noqa: F811
elif LANG != "en":
    raise ValueError(f"PLF_LANG={LANG}")
PHONES = [SIL] + VOWELS + CONSONANTS
P = len(PHONES)
PHONE2ID = {p: i for i, p in enumerate(PHONES)}


def build_matrix():
    M = np.zeros((P, F), dtype=np.float32)
    fi = {f: i for i, f in enumerate(PLFS)}
    M[PHONE2ID[SIL], fi["speech"]] = -1
    for v, (hz, vt, rnd, diph) in _VOWEL_DEF.items():
        r = M[PHONE2ID[v]]
        for f in PLFS:
            r[fi[f]] = -1
        for f in ["speech", "voiced", "vowel", "sonorant"]:
            r[fi[f]] = 1
        for f in ["labial", "coronal", "alveolar", "dorsal"]:
            r[fi[f]] = 0
        for grp, pos in ((HORIZ, hz), (VERT, vt)):
            for f in grp:
                r[fi[f]] = pos.get(f, -1)
        r[fi["rounded"]] = rnd
        r[fi["diphthong"]] = diph
    for c, feats in _C.items():
        r = M[PHONE2ID[c]]
        for f in PLFS:
            r[fi[f]] = -1
        for f in HORIZ + VERT:
            r[fi[f]] = 0
        r[fi["speech"]] = 1
        for f in feats.split():
            r[fi[f]] = 1
        for f in _C_ZERO.get(c, []):
            r[fi[f]] = 0
    return M


M_MATRIX = build_matrix()

# MFA / CMUdict phone label -> our phone id (stress removed); None = ignore
def map_phone(lab):
    if LANG == "nl":   # Dutch alignments already use our phone names
        return PHONE2ID[SIL] if lab in ("", "SIL") else PHONE2ID.get(lab)
    lab = lab.strip().upper().strip("[]")
    if lab in ("", "SIL", "SP", "<EPS>"):
        return PHONE2ID[SIL]
    if lab in ("SPN", "UNK"):
        return None
    lab = lab.rstrip("012")
    if lab == "AX":
        lab = "AH"
    return PHONE2ID.get(lab)
