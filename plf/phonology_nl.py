"""Dutch phone set (CGN-style SAMPA names) and its PLF definitions, used when
PLF_LANG=nl (see phonology.py). Same 21 PLFs and the same conventions as the
English set: fractional horizontal / vertical positions for diphthongs, 0 for
partially present / variable features.

espeak-ng ('nl') IPA output is mapped onto these phones by IPA2NL; diphthongs
ending in a glide that CGN writes as two phones (ieuw, uw, eeuw) and palatalised
or affricate loans are expanded into phone sequences.
"""

VOWELS = ["i", "I", "e", "E", "a", "A", "@", "O", "o", "u", "y", "Y", "2",
          "Ei", "9y", "Au"]
CONSONANTS = ["p", "b", "t", "d", "k", "g", "f", "v", "s", "z", "x", "G", "h",
              "m", "n", "N", "l", "r", "w", "j", "S", "Z"]

# vowel: (horizontal positions, vertical positions, rounded, diphthong)
VOWEL_DEF = {
    "i": ({"front": 1}, {"high": 1}, -1, -1),
    "I": ({"front": 1}, {"high": .75, "mid": .25}, -1, -1),
    "e": ({"front": 1}, {"mid": 1}, -1, -1),
    "E": ({"front": 1}, {"mid": .5, "low": .5}, -1, -1),
    "a": ({"central": 1}, {"low": 1}, -1, -1),
    "A": ({"back": 1}, {"low": 1}, -1, -1),
    "@": ({"central": 1}, {"mid": 1}, -1, -1),
    "O": ({"back": 1}, {"mid": .5, "low": .5}, 1, -1),
    "o": ({"back": 1}, {"mid": 1}, 1, -1),
    "u": ({"back": 1}, {"high": 1}, 1, -1),
    "y": ({"front": 1}, {"high": 1}, 1, -1),
    "Y": ({"front": .5, "central": .5}, {"high": .75, "mid": .25}, 1, -1),
    "2": ({"front": 1}, {"mid": 1}, 1, -1),
    "Ei": ({"front": 1}, {"mid": .5, "high": .5}, -1, 1),
    "9y": ({"front": 1}, {"mid": .5, "high": .5}, 1, 1),
    "Au": ({"central": .5, "back": .5}, {"mid": .5, "high": .5}, 0, 1),
}

CONS_DEF = {
    "p": "plosive labial", "b": "voiced plosive labial",
    "t": "plosive coronal alveolar", "d": "voiced plosive coronal alveolar",
    "k": "plosive dorsal", "g": "voiced plosive dorsal",
    "f": "turbulent fricative labial", "v": "voiced turbulent fricative labial",
    "s": "turbulent fricative coronal alveolar",
    "z": "voiced turbulent fricative coronal alveolar",
    "x": "turbulent fricative dorsal", "G": "voiced turbulent fricative dorsal",
    "h": "turbulent fricative",
    "m": "voiced nasal sonorant labial",
    "n": "voiced nasal sonorant coronal alveolar",
    "N": "voiced nasal sonorant dorsal",
    "l": "voiced sonorant lateral coronal alveolar",
    "r": "voiced sonorant coronal",          # alveolar or uvular across speakers
    "w": "voiced sonorant labial",           # labiodental approximant
    "j": "voiced sonorant dorsal",
    "S": "turbulent fricative coronal", "Z": "voiced turbulent fricative coronal",
}
CONS_ZERO = {
    "r": ["alveolar", "dorsal"], "S": ["rounded", "alveolar"], "Z": ["rounded", "alveolar"],
    "h": ["labial", "coronal", "alveolar", "dorsal", "voiced"], "j": ["coronal"],
    "w": ["rounded"], "G": ["voiced"], "v": ["voiced"], "z": ["voiced"],  # partial devoicing (NL)
    "p": ["turbulent"], "b": ["turbulent"], "t": ["turbulent"],
    "d": ["turbulent"], "k": ["turbulent"], "g": ["turbulent"],
}

# espeak-ng nl IPA -> phone sequence
IPA2NL = {
    "i": ["i"], "iː": ["i"], "ɪ": ["I"], "eː": ["e"], "e": ["e"], "ɛ": ["E"], "ɛː": ["E"],
    "aː": ["a"], "a": ["a"], "ɑ": ["A"], "ɑː": ["a"], "ə": ["@"], "ɐ": ["@"], "ɜː": ["@"],
    "ɔ": ["O"], "ɔː": ["O"], "oː": ["o"], "o": ["o"], "u": ["u"], "uː": ["u"], "ʊ": ["u"],
    "y": ["y"], "yː": ["y"], "ʏ": ["Y"], "ɵ": ["Y"], "øː": ["2"], "ø": ["2"], "œ": ["Y"], "œː": ["2"],
    "ɛɪ": ["Ei"], "ɛi": ["Ei"], "œy": ["9y"], "ʌʊ": ["Au"], "ɑu": ["Au"], "ʌu": ["Au"],
    "aɪ": ["A", "j"], "ɔɪ": ["O", "j"], "oːɪ": ["o", "j"], "aːɪ": ["a", "j"], "ui": ["u", "j"],
    "eʊ": ["e", "w"], "iʊ": ["i", "w"], "yʊ": ["y", "w"],
    "p": ["p"], "b": ["b"], "t": ["t"], "d": ["d"], "k": ["k"], "ɡ": ["g"], "g": ["g"],
    "f": ["f"], "v": ["v"], "s": ["s"], "z": ["z"], "x": ["x"], "χ": ["x"], "ɣ": ["G"],
    "h": ["h"], "ɦ": ["h"], "m": ["m"], "n": ["n"], "ŋ": ["N"], "ɲ": ["n", "j"], "l": ["l"],
    "r": ["r"], "ɾ": ["r"], "ʁ": ["r"], "ʋ": ["w"], "w": ["w"], "j": ["j"], "ʃ": ["S"], "ʒ": ["Z"],
    "tʲ": ["t", "j"], "c": ["t", "j"], "tʃ": ["t", "S"], "dʒ": ["d", "Z"], "ts": ["t", "s"],
    "ʔ": [],
}


def ipa_to_nl(tok):
    """One espeak IPA phone -> list of Dutch phones (None if unknown)."""
    tok = tok.replace("̃", "").replace("ˑ", "")   # nasalised / half-long loans
    if tok in IPA2NL:
        return IPA2NL[tok]
    if tok.endswith("ː") and tok[:-1] in IPA2NL:
        return IPA2NL[tok[:-1]]
    return None
