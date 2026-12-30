"""Lightweight lexical semantics used by the claim verifier (no model, no downloads).

* ``lemma`` - crude plural / -ing / -ed normalisation.
* synonym groups and a small hypernym table (used to *broaden* claims that cannot be confirmed).
* :class:`TextMatcher` - does a model's free-text answer agree with a claimed value?
* colour naming from pixels (HSV rules) - model-free evidence for colour claims.

LIMITS (documented, not hidden): the lexicon is small and English-only; it is a matching aid, not a
semantic model. Unknown words fall back to exact-lemma matching. Extend ``SYNONYM_GROUPS`` /
``HYPERNYMS`` for your domain.
"""
from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np
from PIL import Image

STOP: Set[str] = set("""a an the of in on at to for with and or but is are was were be been being it its this that these those
there here by from as up down out over under into onto near next some very two three four one while his her their them they
he she we you i my our your has have had do does did not no than then so just also can could would should will which who
whose what image picture photo photograph shows showing visible appears appear seems seem looks look""".split())

_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def tokens(text: str) -> List[str]:
    return _TOKEN.findall(str(text).lower())


def visual_evidence_is_nontrivial(claim_text: str, evidence_text: str) -> bool:
    """Reject a target assessment that merely repeats the claim as evidence.

    This is a narrow anti-tautology check, not a semantic evidence validator.
    At least one content token must add an observation beyond the claim. Keep
    explicit polarity terms because "no object is visible" can be an
    informative observation for an existence claim.
    """
    claim_tokens = {lemma(token) for token in tokens(claim_text)}
    evidence_tokens = {lemma(token) for token in tokens(evidence_text)}
    function_words = STOP - {"no", "not", "without", "none"}
    return bool(evidence_tokens - claim_tokens - function_words)


_KNOWN: Set[str] = set()          # filled below with the lexicon's words (used to restore a dropped final 'e')

_IRREGULAR = {"men": "man", "women": "woman", "children": "child", "people": "person", "mice": "mouse",
              "feet": "foot", "teeth": "tooth", "geese": "goose", "knives": "knife", "wolves": "wolf",
              "ran": "run", "stood": "stand", "sat": "sit", "slept": "sleep", "spoke": "speak",
              "held": "hold", "wore": "wear", "ate": "eat", "went": "go", "came": "come",
              "fell": "fall", "rose": "rise", "saw": "see", "told": "tell"}
_RESTORE_E = {"feature", "raise", "surprise", "smile", "shine", "move", "close", "pose", "use", "dance", "indicate",
              "love", "live", "wave", "drive", "ride", "write"}


def lemma(w: str) -> str:
    w = w.lower().strip("'")
    if w in _IRREGULAR:
        return _IRREGULAR[w]
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith(("ches", "shes", "sses", "xes")):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    if len(w) > 5 and w.endswith("ing"):
        base = w[:-3]
        if len(base) > 2 and base[-1] == base[-2] and base[-1] not in "aeiou":      # running -> run
            base = base[:-1]
        elif base + "e" in (_KNOWN | _RESTORE_E):                                   # featuring -> feature; smiling -> smile
            base = base + "e"
        return base
    if len(w) > 4 and w.endswith("ed"):
        if w.endswith("ied"):
            return w[:-3] + "y"
        base = w[:-2]
        if len(base) > 3 and base[-1] == base[-2] and base[-1] not in "aeiou":
            base = base[:-1]
        if base + "e" in (_KNOWN | _RESTORE_E):                                   # raised -> raise; featured -> feature
            return base + "e"
        return base
    return w


def canonical_endpoint_text(text: str) -> str:
    """Normalize an endpoint noun phrase without dropping semantic modifiers.

    Case, punctuation and whitespace are normalized consistently with Claim's
    canonical text fields. Each retained token is then passed through the
    existing English lemma rule, so ``cars``/``car`` and ``people``/``person``
    compare consistently. Unlike ``content_lemmas``, this helper does not
    remove stop words or modifiers; ``sports car`` therefore remains distinct
    from ``car``.
    """
    if not isinstance(text, str):
        return ""
    canonical = re.sub(r"[^\w]+", " ", text.casefold(), flags=re.UNICODE)
    return " ".join(lemma(token) for token in canonical.split())


def content_lemmas(text: str) -> List[str]:
    return [lemma(t) for t in tokens(text) if t not in STOP and len(t) > 1]


SYNONYM_GROUPS: List[Set[str]] = [
    {"man", "guy", "male", "gentleman"}, {"woman", "lady", "female"},
    {"person", "human", "individual", "figure", "character", "someone"},
    {"child", "kid", "toddler", "youngster"},
    {"phone", "cellphone", "smartphone", "mobile", "handset", "telephone", "cell"},
    {"laptop", "notebook", "macbook"}, {"tv", "television", "screen"},
    {"car", "automobile"}, {"bike", "bicycle", "cycle"},
    {"motorbike", "motorcycle", "scooter"}, {"truck", "lorry", "pickup"},
    {"sword", "longsword"}, {"saber", "sabre"},
    {"dog", "canine", "hound"}, {"cat", "feline"},
    {"couch", "sofa"}, {"photo", "photograph", "picture", "image"},
    {"cup", "teacup"}, {"bag", "handbag", "purse"},
    {"ocean", "sea"}, {"mountain", "peak"}, {"street", "road", "avenue"},
    {"building", "structure"}, {"flower", "blossom", "bloom"},
    {"dark", "dim", "shadowy", "gloomy", "unlit", "low-light", "night", "nighttime"},
    {"bright", "sunny", "well-lit", "illuminated", "light"},
    {"hold", "grip", "grasp", "clutch", "carry", "clasp", "hand"},
    {"stand", "stood", "upright"}, {"sit", "seat", "seated", "perch"},
    {"run", "sprint", "jog", "race"}, {"walk", "stroll", "step"}, {"jump", "leap", "hop"},
    {"look", "gaze", "stare", "watch"}, {"smile", "grin", "laugh"}, {"ride", "riding", "rider"},
    {"wear", "dressed", "clothed"}, {"play", "playing"}, {"eat", "eating", "consume"},
    {"red", "crimson", "scarlet"}, {"blue", "navy", "azure", "cyan", "teal", "turquoise"},
    {"green", "emerald"}, {"yellow", "golden", "gold"}, {"white", "ivory"}, {"black", "ebony"},
    {"gray", "grey", "silver", "silvery"}, {"brown", "tan", "chestnut"}, {"purple", "violet", "lavender"},
    {"pink", "magenta", "rose"}, {"orange", "amber"},
    {"metal", "metallic", "steel", "iron", "chrome"}, {"wood", "wooden", "timber"},
    {"anime", "manga", "cartoon", "animated", "illustrated", "illustration"},
]
_SYN: Dict[str, Set[str]] = {}
for _g in SYNONYM_GROUPS:           # raw words first, so lemma() can restore a dropped 'e' (riding -> ride)
    _KNOWN.update(w for w in _g if not w.endswith('ing'))
for _g in SYNONYM_GROUPS:
    _lg = {lemma(x) for x in _g} | _g
    for _w in _lg:
        _SYN.setdefault(_w, set()).update(_lg)


_KNOWN.update(k for k in _SYN if not k.endswith('ing'))


def synonyms(word: str) -> Set[str]:
    l = lemma(word)
    return {l} | _SYN.get(l, set()) | _SYN.get(word.lower(), set())


# child -> broader categories (nearest first)
HYPERNYMS: Dict[str, List[str]] = {
    "katana": ["sword", "blade", "weapon"], "sword": ["blade", "weapon", "object"], "blade": ["weapon", "tool", "object"],
    "dagger": ["blade", "weapon"], "rapier": ["sword", "blade", "weapon"], "saber": ["sword", "blade", "weapon"],
    "suv": ["car", "vehicle"], "kitten": ["cat", "animal"], "tower": ["building", "structure"], "backpack": ["bag"], "satchel": ["bag"],
    "mug": ["cup", "container"], "glass": ["container", "object"], "hill": ["landform"], "axe": ["tool", "weapon"], "gun": ["weapon"], "rifle": ["gun", "weapon"],
    "smartphone": ["phone", "electronic device", "device"], "phone": ["electronic device", "device", "object"],
    "laptop": ["computer", "electronic device"], "tablet": ["electronic device", "device"],
    "camera": ["electronic device", "device"], "television": ["electronic device", "screen"],
    "poodle": ["dog", "animal"], "husky": ["dog", "animal"], "labrador": ["dog", "animal"], "puppy": ["dog", "animal"],
    "dog": ["animal", "pet"], "cat": ["animal", "pet"], "horse": ["animal"], "bird": ["animal"], "eagle": ["bird", "animal"],
    "sparrow": ["bird", "animal"], "parrot": ["bird", "animal"], "shark": ["fish", "animal"], "fish": ["animal"],
    "sedan": ["car", "vehicle"], "taxi": ["car", "vehicle"], "car": ["vehicle"], "truck": ["vehicle"], "bus": ["vehicle"],
    "motorcycle": ["vehicle"], "bicycle": ["vehicle"], "boat": ["vehicle"], "ship": ["boat", "vehicle"], "airplane": ["vehicle", "aircraft"],
    "rose": ["flower", "plant"], "tulip": ["flower", "plant"], "daisy": ["flower", "plant"], "flower": ["plant"], "oak": ["tree", "plant"],
    "tree": ["plant"], "cactus": ["plant"], "sofa": ["furniture", "seat"], "couch": ["sofa", "furniture"], "chair": ["furniture", "seat"],
    "table": ["furniture"], "bed": ["furniture"], "guitar": ["musical instrument", "instrument"], "violin": ["musical instrument", "instrument"],
    "piano": ["musical instrument", "instrument"], "cup": ["container", "object"],
    "bottle": ["container", "object"], "bowl": ["container", "object"], "pizza": ["food"], "burger": ["food"], "apple": ["fruit", "food"],
    "banana": ["fruit", "food"], "sandwich": ["food"], "cake": ["food", "dessert"], "man": ["person"], "woman": ["person"],
    "boy": ["child", "person"], "girl": ["child", "person"], "child": ["person"], "character": ["figure", "person"],
    "cottage": ["house", "building"], "house": ["building"], "skyscraper": ["building"], "cathedral": ["building"],
    "microscope": ["scientific instrument", "instrument", "device"], "oscilloscope": ["electronic device", "instrument"],
    "resistor": ["electronic component", "component"], "capacitor": ["electronic component", "component"],
    "gear": ["mechanical part", "machine part"], "engine": ["machine"], "robot": ["machine"],
}


def hypernym_chain(word: str) -> List[str]:
    out: List[str] = []
    frontier = [lemma(word)]
    while frontier and len(out) < 8:
        w = frontier.pop(0)
        for h in HYPERNYMS.get(w, []) + HYPERNYMS.get(word.lower(), []):
            if h not in out:
                out.append(h)
                frontier.append(h)
    return out


_UNCLEAR = re.compile(r"\b(unclear|cannot tell|can't tell|cannot determine|not sure|unsure|unable to|hard to tell|"
                      r"not visible|not clear|indistinct|ambiguous|can not tell|no .* visible|nothing)\b", re.I)


def answers_unclear(text: str) -> bool:
    return bool(_UNCLEAR.search(text or "")) or not (text or "").strip()


_PREP_STOP = {"with", "of", "in", "on", "at", "that", "which", "who", "holding", "wearing", "and", "next", "near", "from", "for"}


def head_noun(phrase: str) -> str:
    """Head of a short noun phrase: the last content word before the first preposition/participle ('a red sword with ...' -> 'sword')."""
    toks = [t for t in tokens(phrase)]
    seg: List[str] = []
    for t in toks:
        if t in _PREP_STOP and seg:
            break
        if t not in STOP:
            seg.append(t)
    return lemma(seg[-1]) if seg else ""


class TextMatcher:
    """Does a free-text answer agree with a claimed value?

    Returns a graded agreement: 1.0 exact lemma, 0.9 synonym, 0.5 the answer is a *broader* term for the
    value (e.g. claim 'katana', answer 'weapon': consistent, but it does not confirm the specific word), 0.9 the claim is
    broader than the answer (answer more specific, e.g. claim 'sword', answer 'katana': the answer entails the claim),
    0.0 otherwise.
    """

    def agreement(self, value: str, answer: str) -> float:
        vals = [lemma(t) for t in tokens(value) if t not in STOP]
        ans = set(content_lemmas(answer))
        if not vals or not ans:
            return 0.0
        head = vals[-1]
        full_hit = all(v in ans for v in vals)
        if full_hit:
            return 1.0
        syn_all = all(any(s in ans for s in synonyms(v)) for v in vals)
        if syn_all:
            return 0.9
        if head in ans or any(s in ans for s in synonyms(head)):
            return 0.8 if len(vals) > 1 else 0.9          # head matches, a modifier does not
        if any(h in ans or any(s in ans for s in synonyms(h)) for h in hypernym_chain(head)):
            return 0.5
        for a in ans:                                      # claim is broader than something the answer says
            if head in hypernym_chain(a) or any(s in hypernym_chain(a) for s in synonyms(head)):
                return 0.9
        return 0.0

    def conflicts(self, value: str, answer_phrase: str) -> bool:
        """True when ``answer_phrase`` (a short answer naming the object) names a *different* thing."""
        if answers_unclear(answer_phrase):
            return False
        h = head_noun(answer_phrase)
        if not h:
            return False
        vals = [lemma(t) for t in tokens(value) if t not in STOP]
        return bool(vals) and self.agreement(value, answer_phrase) == 0.0 and self.agreement(h, value) == 0.0


# --------------------------------------------------------------------------- #
# Colour naming (pixel evidence)
# --------------------------------------------------------------------------- #
COLOR_WORDS = {"red", "orange", "yellow", "green", "blue", "cyan", "purple", "pink", "brown", "white", "gray", "grey",
               "black", "silver", "gold", "golden", "beige", "teal", "turquoise", "navy", "crimson", "violet", "magenta"}
_COLOR_FAMILY = {"grey": "gray", "silver": "gray", "gold": "yellow", "golden": "yellow", "teal": "cyan", "turquoise": "cyan",
                 "navy": "blue", "crimson": "red", "violet": "purple", "magenta": "pink", "beige": "brown"}


def color_family(word: str) -> Optional[str]:
    w = word.lower()
    if w not in COLOR_WORDS:
        return None
    return _COLOR_FAMILY.get(w, w)


def color_shares(img: Image.Image) -> Dict[str, float]:
    """Fraction of pixels per colour family, via HSV rules on a downsampled copy."""
    a = np.asarray(img.convert("RGB").resize((64, 64), Image.BILINEAR))
    hsv = cv2.cvtColor(a, cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(np.int32)
    H, S, V = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    names = np.empty(len(H), dtype=object)
    names[:] = "gray"
    black = V < 55
    white = (S < 35) & (V > 190)
    gray = (S < 45) & ~black & ~white
    chroma = ~(black | white | gray)
    names[black], names[white], names[gray] = "black", "white", "gray"
    hue = {"red": (H < 8) | (H >= 170), "orange": (H >= 8) & (H < 22), "yellow": (H >= 22) & (H < 36),
           "green": (H >= 36) & (H < 86), "cyan": (H >= 86) & (H < 100), "blue": (H >= 100) & (H < 131),
           "purple": (H >= 131) & (H < 156), "pink": (H >= 156) & (H < 170)}
    for name, m in hue.items():
        names[chroma & m] = name
    brownish = chroma & (H >= 5) & (H < 25) & (V < 170)
    names[brownish] = "brown"
    out: Dict[str, float] = {}
    for n in names:
        out[n] = out.get(n, 0.0) + 1.0
    total = float(len(names))
    return {k: v / total for k, v in sorted(out.items(), key=lambda kv: -kv[1])}
